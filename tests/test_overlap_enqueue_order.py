"""`_forward_overlap` must enqueue decode before prefill.

The host is SERIAL. Whichever half is enqueued first reaches the GPU first; the
other is not even submitted until the first has finished its host time.

Measured on H100 2026-08-04 with prefill enqueued first:

    pf_enqueue 18.45 ms | dec_enqueue 3.20 ms | sync_materialize 187.12 ms

so the latency-critical decode half did not reach the GPU until t = 18.45 ms of
every MIXED step, while stream concurrency measured 5.5%. The code's own comment
claimed decode was enqueued "while the side stream is still computing" -- true,
but it does not follow that decode is SUBMITTED early.

These tests pin the ORDER and the profile-field semantics without a GPU: the
real `_forward_overlap` is driven with both halves stubbed out. The same driver
pins that a split step keeps requested logprobs in row order
`SplitStepKeepsLogprobs`).
"""
import types
import unittest
from unittest import mock

import numpy as np


class _Recorder:
    """Stands in for the two `_forward_impl` halves and records call order."""

    def __init__(self):
        self.calls = []

    def __call__(self, batch, sampling_params, oti, materialize=True):
        # decode sub-batch has num_prefills == 0; prefill sub-batch has
        # num_decodes == 0. That is how _batch_slice_* build them.
        kind = "decode" if int(batch.get("num_prefills", 0)) == 0 else "prefill"
        self.calls.append(kind)
        return {
            "req_ids": [], "req_indices": [],
            "tokens": _FakeTensor(), "finished": _FakeTensor(),
        }


class _FakeTensor:
    def cpu(self):
        return self

    def numpy(self):
        import numpy as np
        return np.zeros(0, dtype="int32")

    def astype(self, *_a, **_k):
        import numpy as np
        return np.zeros(0, dtype="int32")


def _order_for(decode_first: str):
    """Run the real _forward_overlap with both halves stubbed; return call order."""
    rec = _Recorder()
    _drive_overlap(decode_first, rec)
    return rec.calls


def _drive_overlap(decode_first: str, half, real_cat=None, materialize=True,
                   sampling_params=None):
    """Run the real _forward_overlap with ``half`` standing in for both
    `_forward_impl` halves; return its result. ``real_cat``: the real
    ``torch.cat``, for halves that return real CPU tensors.

    torch is patched at the MODULE attribute (`MR.torch`), not in sys.modules --
    patching sys.modules forces numpy to re-import and raises
    "cannot load module more than once per process".
    """
    from tnd import model_runner as MR

    fake_torch = mock.MagicMock()
    fake_torch.cuda.Stream.return_value = mock.MagicMock()
    fake_torch.cuda.current_stream.return_value = mock.MagicMock()
    if real_cat is None:
        fake_torch.cat.return_value = _FakeTensor()
    else:
        fake_torch.cat.side_effect = real_cat

    rec = half
    self = types.SimpleNamespace(
        device="cuda:0",
        _prefill_stream=mock.MagicMock(),
        _decode_stream=None,
        _overlap_decode_priority=False,
        _overlap_decode_first=(decode_first == "1"),
        _prefill_graph_runner=None,
        _ovl_prof=False,
        _ovl_stats={"n": 0, "pf_enq": 0.0, "dec_enq": 0.0,
                    "sync": 0.0, "pf_graph_hits": 0},
        _forward_impl=rec,
        # Torch-profile seam (model_runner.py:303). With TND_TORCH_PROFILE
        # unset the real runner initialises these to (0, 0) and the block is
        # inert, so the stub mirrors the disabled state rather than the flag.
        _tp_skip=0,
        _tp_count=0,
        _tp_step=0,
        _tp=None,
        # no graph plan (the runner sets it per step; `_forward_overlap` reads it)
        _step_plan=None,
        # the join of the two halves (`_join_unmaterialised`, perf/mtp's split with verify rows)
        _join_unmaterialised=MR.GenerationModelRunner._join_unmaterialised,
    )
    self._batch_slice_decode_only = (
        lambda b: MR.GenerationModelRunner._batch_slice_decode_only(self, b))
    self._batch_slice_prefill_only = (
        lambda b: MR.GenerationModelRunner._batch_slice_prefill_only(self, b))

    nd, npf, nt = 4, 2, 24
    batch = {
        "num_decodes": nd, "num_reqs": nd + npf, "num_tokens": nt,
        "num_prefills": npf,
        "token_ids": np.zeros(nt, np.int32),
        "positions": np.zeros(nt, np.int32),
        "slot_mapping": np.zeros(nt, np.int32),
        "block_table": np.zeros((nd + npf, 4), np.int32),
        "seq_lens": np.full(nd + npf, 10, np.int32),
        "query_start_loc": np.array([0, 1, 2, 3, 4, 14, 24], np.int32),
        "req_ids": np.arange(nd + npf, dtype=np.uint64),
        "req_indices": np.arange(nd + npf, dtype=np.int32),
        "max_seq_len": 10,
    }
    if sampling_params is None:
        sampling_params = types.SimpleNamespace(temperature=0.0, ignore_eos=False)
    with mock.patch.object(MR, "torch", fake_torch):
        return MR.GenerationModelRunner._forward_overlap(
            self, batch, sampling_params, None, materialize=materialize)


class OverlapEnqueueOrder(unittest.TestCase):
    def test_decode_is_enqueued_first_by_default(self):
        self.assertEqual(
            _order_for("1")[:2], ["decode", "prefill"],
            "decode must reach the GPU before prefill's ~18 ms host enqueue")

    def test_flag_restores_the_old_order_for_ab(self):
        self.assertEqual(_order_for("0")[:2], ["prefill", "decode"])

    def test_both_halves_are_still_enqueued_exactly_once(self):
        for flag in ("0", "1"):
            calls = _order_for(flag)
            self.assertEqual(sorted(calls), ["decode", "prefill"], flag)


class _LogprobHalves:
    """Both halves of a step whose request asks for logprobs (k = 2), as real CPU
    tensors. Like `_forward_impl(materialize=False)`, a half returns the logprob
    arrays only under ``keep_logprobs``; it records the flag it got. Row r of the
    step (decode rows 0-3, then prompt rows 4-5) gets token 100 + r and logprob
    arrays that carry r, so a row out of place shows."""

    def __init__(self):
        self.keep = []

    def __call__(self, batch, sampling_params, oti, materialize=True, keep_logprobs=False):
        import torch
        self.keep.append(keep_logprobs)
        n = int(batch["num_reqs"])
        first = 0 if int(batch.get("num_prefills", 0)) == 0 else 4
        rows = torch.arange(first, first + n, dtype=torch.int32)
        out = {
            "req_ids": np.asarray(batch["req_ids"]).astype(np.uint64),
            "req_indices": np.asarray(batch["req_indices"]).astype(np.int32),
            "tokens": 100 + rows,
            "finished": torch.zeros(n, dtype=torch.bool),
        }
        if keep_logprobs:
            out.update({
                "logprob_token_ids": torch.stack([100 + rows, rows, rows], dim=1),
                "logprobs": -rows.to(torch.float32).unsqueeze(1).repeat(1, 3),
                "logprob_ranks": 1 + rows,
            })
        return out


class SplitStepKeepsLogprobs(unittest.TestCase):
    """a split mixed step returns the logprob arrays of both halves,
    decode rows first, row-aligned with ``tokens``. Before the fix the halves
    returned none and the join dropped the keys (23 of 24 probe rows on an RTX
    4090)."""

    def _check_rows(self, out, host):
        import torch
        get = (lambda v: v) if host else (lambda v: v.numpy())
        if not host:
            for k in ("logprob_token_ids", "logprobs", "logprob_ranks"):
                self.assertTrue(torch.is_tensor(out[k]), k)
        tokens = np.asarray(get(out["tokens"]))
        np.testing.assert_array_equal(tokens, 100 + np.arange(6))
        ids = np.asarray(get(out["logprob_token_ids"]))
        self.assertEqual(ids.shape, (6, 3))
        # column 0 is the sampled token (`Sampler.compute_logprobs`), so it equals `tokens`
        np.testing.assert_array_equal(ids[:, 0], tokens)
        np.testing.assert_array_equal(ids[:, 1], np.arange(6))
        np.testing.assert_array_equal(np.asarray(get(out["logprobs"]))[:, 2], -np.arange(6.0))
        np.testing.assert_array_equal(np.asarray(get(out["logprob_ranks"])), 1 + np.arange(6))

    def test_the_materialised_split_step_copies_them_out_in_row_order(self):
        import torch
        sp = types.SimpleNamespace(temperature=0.0, ignore_eos=False, logprobs=2)
        for flag in ("0", "1"):
            halves = _LogprobHalves()
            out = _drive_overlap(flag, halves, real_cat=torch.cat, sampling_params=sp)
            self.assertEqual(halves.keep, [True, True], flag)
            self.assertIsInstance(out["logprob_token_ids"], np.ndarray, flag)
            self._check_rows(out, host=True)

    def test_the_async_loops_split_step_computes_none(self):
        # `forward_launch` (outer materialize=False) reads no logprobs, so the halves are
        # not asked for them and the result has no logprob keys.
        import torch
        sp = types.SimpleNamespace(temperature=0.0, ignore_eos=False, logprobs=2)
        for flag in ("0", "1"):
            halves = _LogprobHalves()
            out = _drive_overlap(flag, halves, real_cat=torch.cat, materialize=False,
                                 sampling_params=sp)
            self.assertEqual(halves.keep, [False, False], flag)
            for k in ("logprob_token_ids", "logprobs", "logprob_ranks"):
                self.assertNotIn(k, out, flag)

    def test_the_deferred_join_keeps_them_on_the_device_in_row_order(self):
        import torch
        from tnd import model_runner as MR
        halves = _LogprobHalves()
        dec = halves({"num_reqs": 4, "num_prefills": 0, "req_ids": np.arange(4),
                      "req_indices": np.arange(4)}, None, None, keep_logprobs=True)
        pf = halves({"num_reqs": 2, "num_prefills": 2, "req_ids": np.arange(4, 6),
                     "req_indices": np.arange(4, 6)}, None, None, keep_logprobs=True)
        sampled = (torch.cat([dec["tokens"], pf["tokens"]]),
                   torch.cat([dec["finished"], pf["finished"]]))
        out = MR.GenerationModelRunner._join_unmaterialised(dec, pf, sampled, False,
                                                            logprobs=True)
        self._check_rows(out, host=False)
        # one half without them is refused, not joined out of line
        del pf["logprobs"]
        with self.assertRaises(RuntimeError):
            MR.GenerationModelRunner._join_unmaterialised(dec, pf, sampled, False,
                                                          logprobs=True)

    def test_a_split_step_that_asks_for_no_logprobs_joins_none(self):
        # Review of #1392: a step without logprobs (every step of the async loop, and a
        # materialised step whose requests set none) skips `join_logprobs` entirely.
        import torch
        from tnd import model_runner as MR
        sp = types.SimpleNamespace(temperature=0.0, ignore_eos=False, logprobs=None)
        never = mock.Mock(side_effect=AssertionError("join_logprobs ran on a step without logprobs"))
        with mock.patch.object(MR, "join_logprobs", never):
            for materialize in (True, False):
                for flag in ("0", "1"):
                    halves = _LogprobHalves()
                    out = _drive_overlap(flag, halves, real_cat=torch.cat,
                                         materialize=materialize, sampling_params=sp)
                    self.assertEqual(halves.keep, [False, False], (materialize, flag))
                    for k in ("logprob_token_ids", "logprobs", "logprob_ranks"):
                        self.assertNotIn(k, out, (materialize, flag))
        never.assert_not_called()

    def test_device_logprobs_reads_the_runners_row_chunks(self):
        # Lane integration with the runner passes its own `Sampler`, so the fp32
        # [rows, vocab] log-softmax runs in the row chunks start-up measured; the values match.
        import torch
        from tnd import model_runner as MR
        from tnd.sampler import Sampler
        logits = torch.randn(5, 11)
        tok = logits.argmax(-1)
        rows = []
        real = torch.Tensor.log_softmax

        def spy(t, *a, **kw):
            rows.append(int(t.shape[0]))
            return real(t, *a, **kw)

        with mock.patch.object(torch.Tensor, "log_softmax", spy):
            whole = MR.device_logprobs(logits, tok, 2)
            parts = MR.device_logprobs(logits, tok, 2, Sampler(chunk_rows=2))
        self.assertEqual(rows, [5, 2, 2, 1])
        for k in MR.LOGPROB_KEYS:
            torch.testing.assert_close(parts[k], whole[k])


if __name__ == "__main__":
    unittest.main()
