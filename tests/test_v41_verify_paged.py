"""DeepSeek-V4.1 speculative verify rows and ratio-2 ``pend`` shadow/rollback (DSpark plan D2).

What is pinned (CPU, tiny V4.1 model from ``tests/test_deepseek_v41_model.py``):
1. ``test_verify_equals_sequential_decodes``: verifying K in {1, 3, 5} draft tokens
   (and K=7, which hits ``S == window_size`` and ``_compress_chunk``) in a single
   forward produces bit-exact target logits for all K+1 positions compared with
   K+1 sequential 1-token decodes, from both even and odd starting positions and
   under both ``TND_V41_ONE_FORWARD=0`` and ``1``.
2. ``test_partial_accept_restores_pend``: verifying K=4 from even (24), odd (25),
   and block-boundary (15, 16) positions, accepting ``acc in {-1, 0, 1, 2, 3, 4}``,
   and calling ``commit_verify_accepted`` restores ratio-2 ``pend`` so 4 subsequent
   1-token decodes match an exact oracle that never saw rejected tokens. Also
   covers ``includes_bonus=True``, consecutive verify->partial-accept->decode
   steps, explicit ``snapshot_pend`` and ``K=0`` verify through ``_compress_decode``.
   ``test_skipping_the_rollback_corrupts_the_next_entry`` is its control: without the
   rollback the next compressed entry is wrong.
3. ``test_mixed_verify_and_decode_batch``: decode + verify + prefill rows in one
   step with both ``sample_indices=None`` and ``LogitRows.gather``, under both
   ``TND_V41_ONE_FORWARD=0`` and ``1``; distinct/skipped ``spec_slots``; and loud
   ``ValueError`` checks for missing verify positions or mismatched metadata.
4. ``test_serve_model_verify_flag_gate``: serving refuses verify rows
   (`tnd.config.v41_spec_verify_decision`: the pend rollback has no serving caller).
   Unset and ``TND_V41_SPEC_VERIFY=0`` keep ``NotImplementedError`` matching
   ``(DSpark drafting) are not built``, ``handles_spec_verify=False`` and 0 shadow
   bytes; ``=1`` raises ``ValueError`` at load; invalid values raise ``ValueError``.
   Every other test runs the library road (`V41PagedRunner.enable_spec_verify`).



    python3 -m pytest tests/test_v41_verify_paged.py -v
"""
from __future__ import annotations

import contextlib
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 16
_ROW_EINSUMS = frozenset({
    "bsgd,grd->bsgr",
    "bshd,btd->bsht",
    "bmhd,bmkd->bmhk",
    "bmhk,bmkd->bmhd",
})


@contextlib.contextmanager
def _rowwise_cpu_gemms():
    """Run CPU ``F.linear`` and sequence-batched V4.1 ``torch.einsum`` contractions
    one query row at a time so x86 BLAS row-count rounding does not mask exact
    addressing, masking, or ``pend`` rollback parity against 1-token decodes."""
    orig_linear = torch.nn.functional.linear
    orig_einsum = torch.einsum
    orig_topk = torch.Tensor.topk

    def _stable_topk(self, k, dim=-1, largest=True, sorted=True):
        if self.device.type != "cpu" or self.shape[dim] <= 1:
            return orig_topk(self, k, dim=dim, largest=largest, sorted=sorted)
        key = self.float() if self.is_floating_point() else self
        idx = torch.sort(key, dim=dim, descending=largest, stable=True).indices.narrow(dim, 0, k)
        vals = torch.gather(self, dim, idx)
        return torch.return_types.topk((vals, idx))

    def _linear(x, weight, bias=None):
        if x.device.type != "cpu" or x.dim() < 2:
            return orig_linear(x, weight, bias)
        x2 = x.reshape(-1, x.shape[-1])
        if x2.shape[0] == 0:
            return orig_linear(x, weight, bias)
        if x2.shape[0] == 1:
            return orig_linear(x2, weight, bias).reshape(*x.shape[:-1], weight.shape[0])
        return torch.cat(
            [orig_linear(x2[i:i + 1], weight, bias) for i in range(x2.shape[0])],
            dim=0,
        ).reshape(*x.shape[:-1], weight.shape[0])

    def _einsum(eq, *ops):
        if (eq not in _ROW_EINSUMS or len(ops) != 2
                or not all(torch.is_tensor(t) for t in ops)
                or ops[0].device.type != "cpu"):
            return orig_einsum(eq, *ops)
        a, b = ops
        if a.shape[0] == 0 or a.shape[1] == 0:
            return orig_einsum(eq, a, b)
        if eq == "bsgd,grd->bsgr":
            return torch.cat([
                torch.cat([
                    orig_einsum(eq, a[bi:bi + 1, si:si + 1], b)
                    for si in range(a.shape[1])
                ], dim=1)
                for bi in range(a.shape[0])
            ], dim=0)
        if eq == "bshd,btd->bsht":
            if b.shape[1] == 0:
                return orig_einsum(eq, a, b)
            return torch.cat([
                torch.cat([
                    torch.cat([
                        orig_einsum(eq, a[bi:bi + 1, si:si + 1], b[bi:bi + 1, ti:ti + 1])
                        for ti in range(b.shape[1])
                    ], dim=3)
                    for si in range(a.shape[1])
                ], dim=1)
                for bi in range(a.shape[0])
            ], dim=0)
        return torch.cat([
            torch.cat([
                orig_einsum(eq, a[bi:bi + 1, mi:mi + 1], b[bi:bi + 1, mi:mi + 1])
                for mi in range(a.shape[1])
            ], dim=1)
            for bi in range(a.shape[0])
        ], dim=0)

    with mock.patch.object(torch.nn.functional, "linear", _linear), \
            mock.patch.object(torch, "einsum", _einsum), \
            mock.patch.object(torch.Tensor, "topk", _stable_topk):
        yield


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions], dtype=torch.long)


def _clone_runner_state(src, dst):
    """Copy every arena tensor (and ``pend_shadow`` if allocated) from ``src`` to ``dst``."""
    dst.window.vals.copy_(src.window.vals)
    dst.window.scales.copy_(src.window.scales)
    for k, t in src.comp.items():
        dst.comp[k].copy_(t)
    for k, t in src.keys.items():
        dst.keys[k].copy_(t)
    for k, (pk, ps) in src.pend.items():
        dst.pend[k][0].copy_(pk)
        dst.pend[k][1].copy_(ps)
    dst.tokens.copy_(src.tokens)
    if src.pend_shadow:
        dst.alloc_pend_shadow(src._pend_shadow_slots, max_gamma=src._pend_shadow_gamma)
        for k, (sk, ss, sb) in src.pend_shadow.items():
            dst.pend_shadow[k][0].copy_(sk)
            dst.pend_shadow[k][1].copy_(ss)
            dst.pend_shadow[k][2].copy_(sb)


@unittest.skipIf(torch is None, "torch not installed")
class V41VerifyPaged(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        # Use top-2 of 8 candidate slots (matching real V4.1-Flash's 512 of 16,384)
        # so odd lengths do not leave half-full blocks with -inf topk ties.
        _, self.args, _, self.eager = _pair(index_topk=2, candidate_topk_blocks=4)
        def make(num_blocks=48):
            r = V41PagedRunner(self.eager, num_blocks=num_blocks, block_size=BS)
            r.enable_spec_verify()      # the library road; serving refuses verify rows
            return r
        self.make = make
        self.g = torch.Generator().manual_seed(101)

    def _run_one(self, r, toks, start, bt, *, verify=False, spec_slot=None, sample_indices=None):
        n = toks.numel()
        kw = {}
        if verify:
            kw["spec_verify_mask"] = torch.tensor([True])
            kw["num_verify"] = 1
            if spec_slot is not None:
                kw["spec_slots"] = torch.tensor([spec_slot], dtype=torch.int64)
        if sample_indices is not None:
            kw["sample_indices"] = sample_indices
        return r(toks, torch.arange(start, start + n),
                 slot_mapping=_slots(bt[0], range(start, start + n)),
                 block_table=bt, query_start_loc=torch.tensor([0, n]), **kw)

    def _prefill(self, r, prompt, bt):
        with torch.inference_mode():
            return self._run_one(r, prompt, 0, bt)[-1]

    def _seq_decodes(self, r, toks, start, bt):
        out = []
        with torch.inference_mode():
            for i in range(toks.numel()):
                out.append(self._run_one(r, toks[i:i + 1], start + i, bt)[0].clone())
        return torch.stack(out, dim=0)

    def test_verify_equals_sequential_decodes(self):
        bt = torch.tensor([[5, 9, 2, 7, 11, 13]], dtype=torch.int32)
        V = self.args.vocab_size
        # K=7 yields S=8 == TINY window_size, exercising _attention_chunk / _compress_chunk.
        with _rowwise_cpu_gemms():
            for one_fwd in ("0", "1"):
                for start in (24, 25):  # even and odd starting positions
                    prompt = torch.randint(0, V, (start,), generator=self.g)
                    base = self.make()
                    self._prefill(base, prompt, bt)
                    for K in (1, 3, 5, 7):
                        draft = torch.randint(0, V, (K + 1,), generator=self.g)
                        oracle = self.make()
                        cand = self.make()
                        _clone_runner_state(base, oracle)
                        _clone_runner_state(base, cand)
                        with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD": one_fwd}):
                            want = self._seq_decodes(oracle, draft, start, bt)
                        with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD": one_fwd}), \
                                torch.inference_mode():
                            got = self._run_one(cand, draft, start, bt, verify=True, spec_slot=0)
                        self.assertEqual(got.shape, (K + 1, V))
                        self.assertTrue(
                            torch.equal(got, want),
                            f"one_fwd={one_fwd} start={start} K={K}: "
                            f"max_abs={(got - want).abs().max().item():.6g}",
                        )

    def test_skipping_the_rollback_corrupts_the_next_entry(self):
        """The control for the rollback tests: verify 5 tokens from an even start, accept the
        first, and omit ``commit_verify_accepted``. The next token closes its ratio-2 group with
        a rejected token's pending row, so the compressed entry is wrong for every prompt. The
        logits differ only when the top-k selection reads that entry, so they are checked over
        several prompts (macOS arm64, 2026-12-29: 5 of 6 differ; one fixed prompt did not)."""
        bt = torch.tensor([[4, 12, 6, 15, 2, 9]], dtype=torch.int32)
        V, start = self.args.vocab_size, 24
        logits_differ = 0
        with _rowwise_cpu_gemms():
            for _ in range(6):
                prompt = torch.randint(0, V, (start,), generator=self.g)
                verify_toks = torch.randint(0, V, (5,), generator=self.g)
                cont_toks = torch.randint(0, V, (8,), generator=self.g)
                base, oracle, corrupted = self.make(), self.make(), self.make()
                self._prefill(base, prompt, bt)
                _clone_runner_state(base, oracle)
                _clone_runner_state(base, corrupted)
                self._seq_decodes(oracle, verify_toks[:1], start, bt)
                with torch.inference_mode():
                    self._run_one(corrupted, verify_toks, start, bt, verify=True, spec_slot=3)
                # Deliberately no commit_verify_accepted.
                want = self._seq_decodes(oracle, cont_toks, start + 1, bt)
                got = self._seq_decodes(corrupted, cont_toks, start + 1, bt)
                self.assertTrue(
                    any(not torch.equal(corrupted.comp[k], oracle.comp[k]) for k in oracle.pend),
                    "without commit_verify_accepted the next ratio-2 entry must be wrong")
                logits_differ += int(not torch.equal(got, want))
        self.assertGreater(logits_differ, 0,
                           "without commit_verify_accepted, stale ratio-2 pend should diverge")

    def test_partial_accept_restores_pend(self):
        bt = torch.tensor([[4, 12, 6, 15, 2, 9]], dtype=torch.int32)
        V = self.args.vocab_size
        K = 4
        with _rowwise_cpu_gemms():
            # Cover even (24), odd (25), block-boundary odd (15), and block-boundary even (16).
            for start in (24, 25, 15, 16):
                prompt = torch.randint(0, V, (start,), generator=self.g)
                verify_toks = torch.randint(0, V, (K + 1,), generator=self.g)
                cont_toks = torch.randint(0, V, (4,), generator=self.g)
                base = self.make()
                self._prefill(base, prompt, bt)

                for acc in (-1, 0, 1, 2, 3, 4):
                    kept = acc + 1
                    oracle = self.make()
                    cand = self.make()
                    _clone_runner_state(base, oracle)
                    _clone_runner_state(base, cand)
                    with mock.patch.dict(os.environ, {}):
                        if kept > 0:
                            self._seq_decodes(oracle, verify_toks[:kept], start, bt)
                        want = self._seq_decodes(oracle, cont_toks, start + kept, bt)
                    with torch.inference_mode():
                        cand.set_spec_slot_space(8, max_gamma=5)
                        self._run_one(cand, verify_toks, start, bt, verify=True, spec_slot=3)
                        cand.commit_verify_accepted([3], [acc])
                        got = self._seq_decodes(cand, cont_toks, start + kept, bt)
                    self.assertTrue(
                        torch.equal(got, want),
                        f"start={start} acc={acc}: max_abs={(got - want).abs().max().item():.6g}",
                    )

            # includes_bonus=True matches model_runner.spec_accept_outputs["accepted_counts"]
            start = 24
            prompt = torch.randint(0, V, (start,), generator=self.g)
            verify_toks = torch.randint(0, V, (K + 1,), generator=self.g)
            cont_toks = torch.randint(0, V, (4,), generator=self.g)
            base = self.make()
            self._prefill(base, prompt, bt)
            oracle = self.make()
            cand = self.make()
            _clone_runner_state(base, oracle)
            _clone_runner_state(base, cand)
            with mock.patch.dict(os.environ, {}):
                self._seq_decodes(oracle, verify_toks[:3], start, bt)
                want = self._seq_decodes(oracle, cont_toks, start + 3, bt)
            with mock.patch.dict(os.environ, {}), torch.inference_mode():
                self._run_one(cand, verify_toks, start, bt, verify=True, spec_slot=2)
                cand.commit_verify_accepted(torch.tensor([2]), torch.tensor([3]), includes_bonus=True)
                got = self._seq_decodes(cand, cont_toks, start + 3, bt)
            self.assertTrue(torch.equal(got, want))

            # Consecutive verify -> partial-accept -> decode steps on the same slot (even & odd).
            oracle = self.make()
            cand = self.make()
            init_prompt = torch.randint(0, V, (19,), generator=self.g)
            self._prefill(oracle, init_prompt, bt)
            self._prefill(cand, init_prompt, bt)
            pos = 19
            plan = [(3, 0), (2, 1), (4, 2), (0, 0), (3, 3)]  # (K, acc); includes K=0 (_compress_decode)
            with mock.patch.dict(os.environ, {}), torch.inference_mode():
                for step_i, (k_step, acc_step) in enumerate(plan):
                    vt = torch.randint(0, V, (k_step + 1,), generator=self.g)
                    want_v = self._seq_decodes(oracle, vt[:acc_step + 1], pos, bt)
                    got_v = self._run_one(cand, vt, pos, bt, verify=True, spec_slot=1)
                    self.assertTrue(torch.equal(got_v[:acc_step + 1], want_v),
                                    f"chain step {step_i} verify")
                    cand.restore_pend_after_accept([1], [acc_step])
                    pos += acc_step + 1
                    dec_tok = torch.randint(0, V, (1,), generator=self.g)
                    want_d = self._seq_decodes(oracle, dec_tok, pos, bt)
                    got_d = self._seq_decodes(cand, dec_tok, pos, bt)
                    self.assertTrue(torch.equal(got_d, want_d), f"chain step {step_i} decode")
                    pos += 1

            # Explicit snapshot_pend helper + restore(-1) restores pre-step odd pend row.
            odd_r = self.make()
            p_odd = torch.randint(0, V, (21,), generator=self.g)
            self._prefill(odd_r, p_odd, bt)
            snap_before = {l: (pk.clone(), ps.clone()) for l, (pk, ps) in odd_r.pend.items()}
            with torch.inference_mode():
                odd_r.snapshot_pend([0], bt, [21], max_gamma=4)
                for pk, ps in odd_r.pend.values():
                    pk.fill_(99.0)
                    ps.fill_(-99.0)
                odd_r.restore_pend_after_accept([0], [-1])
            blk_21 = int(bt[0, 21 // BS])
            for l, (pk_want, ps_want) in snap_before.items():
                self.assertTrue(torch.equal(odd_r.pend[l][0][blk_21], pk_want[blk_21]))
                self.assertTrue(torch.equal(odd_r.pend[l][1][blk_21], ps_want[blk_21]))

    def test_the_no_sync_road_records_the_rollback(self):
        """A verify row on the no-sync one-forward road (PR #1419) takes `_compress_chunk`
        from `_attention`. Its rollback (PR #1417) must leave the same pending rows and the
        same next tokens as one-token decodes."""
        bt = torch.tensor([[4, 12, 6, 15, 2, 9]], dtype=torch.int32)
        V = self.args.vocab_size
        with _rowwise_cpu_gemms():
            for start in (24, 25):
                prompt = torch.randint(0, V, (start,), generator=self.g)
                verify_toks = torch.randint(0, V, (5,), generator=self.g)
                cont_toks = torch.randint(0, V, (3,), generator=self.g)
                base = self.make()
                self._prefill(base, prompt, bt)
                for acc in (0, 1, 2):
                    oracle = self.make()
                    with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD_NOSYNC": "1"}):
                        cand = self.make()
                    self.assertTrue(cand._nosync)
                    _clone_runner_state(base, oracle)
                    _clone_runner_state(base, cand)
                    self._seq_decodes(oracle, verify_toks[:acc + 1], start, bt)
                    with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD": "1"}), \
                            torch.inference_mode():
                        self._run_one(cand, verify_toks, start, bt, verify=True, spec_slot=3)
                        cand.commit_verify_accepted([3], [acc])
                    want = self._seq_decodes(oracle, cont_toks, start + acc + 1, bt)
                    got = self._seq_decodes(cand, cont_toks, start + acc + 1, bt)
                    self.assertTrue(
                        torch.equal(got, want),
                        f"start={start} acc={acc}: max_abs={(got - want).abs().max().item():.6g}")

    def test_mixed_verify_and_decode_batch(self):
        from tnd.model_runner import LogitRows
        V = self.args.vocab_size
        bt = torch.tensor([
            [2, 3, 4, 5],       # row 0: decode (len 1, start=19)
            [6, 7, 8, 9],       # row 1: verify (K=3, len 4, start=24)
            [10, 11, 12, 13],   # row 2: prefill (len 5, start=0)
            [14, 15, 16, 17],   # row 3: verify with skipped slot -1 (K=1, len 2, start=15)
        ], dtype=torch.int32)
        p0 = torch.randint(0, V, (19,), generator=self.g)
        p1 = torch.randint(0, V, (24,), generator=self.g)
        p3 = torch.randint(0, V, (15,), generator=self.g)
        t0 = torch.randint(0, V, (1,), generator=self.g)
        t1 = torch.randint(0, V, (4,), generator=self.g)
        t2 = torch.randint(0, V, (5,), generator=self.g)
        t3 = torch.randint(0, V, (2,), generator=self.g)

        with _rowwise_cpu_gemms():
            base = self.make(num_blocks=64)
            self._prefill(base, p0, bt[0:1])
            self._prefill(base, p1, bt[1:2])
            self._prefill(base, p3, bt[3:4])

            # Reference: each row run alone.
            lone = self.make(num_blocks=64)
            _clone_runner_state(base, lone)
            with mock.patch.dict(os.environ, {}), torch.inference_mode():
                want0 = self._run_one(lone, t0, 19, bt[0:1])                      # [1, V]
                want1 = self._run_one(lone, t1, 24, bt[1:2], verify=True, spec_slot=5)  # [4, V]
                want2 = self._run_one(lone, t2, 0, bt[2:3])[-1:]                  # [1, V]
                want3 = self._run_one(lone, t3, 15, bt[3:4], verify=True, spec_slot=6)  # [2, V]

            toks = torch.cat([t0, t1, t2, t3])
            pos = torch.cat([
                torch.tensor([19]),
                torch.arange(24, 28),
                torch.arange(0, 5),
                torch.arange(15, 17),
            ])
            sm = torch.cat([
                _slots(bt[0], [19]),
                _slots(bt[1], range(24, 28)),
                _slots(bt[2], range(0, 5)),
                _slots(bt[3], range(15, 17)),
            ])
            qsl = torch.tensor([0, 1, 5, 10, 12])
            vmask = torch.tensor([False, True, False, True])
            vslots = torch.tensor([-1, 5, -1, -1], dtype=torch.int64)
            last_si = torch.tensor([0, 4, 9, 11])
            plan = LogitRows(last_si.numpy(), qsl.numpy(), vmask.numpy())
            gather = torch.tensor(plan.gather, dtype=torch.long)

            for one_fwd in ("0", "1"):
                for use_gather in (False, True):
                    r = self.make(num_blocks=64)
                    _clone_runner_state(base, r)
                    with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD": one_fwd}), \
                            torch.inference_mode():
                        got = r(toks, pos, slot_mapping=sm, block_table=bt, query_start_loc=qsl,
                                num_decodes=1, num_prefills=3, max_seq_len=28,
                                sample_indices=gather if use_gather else None,
                                spec_verify_mask=vmask, num_verify=2, spec_slots=vslots)
                    tag = f"one_fwd={one_fwd} gather={use_gather}"
                    if use_gather:
                        self.assertEqual(got.shape, (gather.numel(), V), tag)
                        self.assertTrue(torch.equal(got[0:1], want0), tag + " row0")
                        self.assertTrue(torch.equal(got[1:5], want1), tag + " row1")
                        self.assertTrue(torch.equal(got[5:6], want2), tag + " row2")
                        self.assertTrue(torch.equal(got[6:8], want3), tag + " row3")
                    else:
                        self.assertEqual(got.shape, (toks.numel(), V), tag)
                        self.assertTrue(torch.equal(got[0:1], want0), tag + " row0")
                        self.assertTrue(torch.equal(got[1:5], want1), tag + " row1")
                        # Non-verify prefill interior rows must stay exact zeros.
                        self.assertEqual(got[5:9].abs().max().item(), 0.0, tag + " row2 interior")
                        self.assertTrue(torch.equal(got[9:10], want2), tag + " row2 last")
                        self.assertTrue(torch.equal(got[10:12], want3), tag + " row3")
                    # Slot 5 was recorded; skipped row (-1) neither allocates slot 6 nor touches 0..4.
                    self.assertEqual(r._pend_shadow_slots, 6)
                    for layer, (_, _, sb) in r.pend_shadow.items():
                        self.assertTrue(bool((sb[5] >= 0).any()), f"layer {layer} active slot empty")
                        for slot in range(r._pend_shadow_slots):
                            if slot != 5:
                                self.assertTrue(bool((sb[slot] == -1).all()),
                                                f"layer {layer} unused slot {slot} touched")

        # Loud validation checks for malformed verify metadata.
        r_err = self.make(num_blocks=64)
        with mock.patch.dict(os.environ, {}), torch.inference_mode():
            with self.assertRaisesRegex(ValueError, "missing verify token positions"):
                r_err(toks, pos, slot_mapping=sm, block_table=bt, query_start_loc=qsl,
                      sample_indices=last_si, spec_verify_mask=vmask, num_verify=2)
            with self.assertRaisesRegex(ValueError, "does not match spec_verify_mask"):
                r_err(toks, pos, slot_mapping=sm, block_table=bt, query_start_loc=qsl,
                      spec_verify_mask=vmask, num_verify=1)
            with self.assertRaisesRegex(ValueError, "spec_slots has"):
                r_err(toks, pos, slot_mapping=sm, block_table=bt, query_start_loc=qsl,
                      spec_verify_mask=vmask, num_verify=2,
                      spec_slots=torch.tensor([0, 1], dtype=torch.int64))
            with self.assertRaisesRegex(ValueError, "requires spec_verify_mask"):
                r_err(toks, pos, slot_mapping=sm, block_table=bt, query_start_loc=qsl,
                      num_verify=1)

    def test_serve_model_verify_flag_gate(self):
        from tnd.config import v41_spec_max_k_decision, v41_spec_verify_decision
        from tnd.models.deepseek_v41_serve import V41ServeModel

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V41_SPEC_VERIFY", None)
            on, why = v41_spec_verify_decision()
            self.assertFalse(on)
            self.assertIn("no serving caller", why)
        # An explicit TND_V41_SPEC_VERIFY=1 is refused at load, never served wrong.
        with mock.patch.dict(os.environ, {"TND_V41_SPEC_VERIFY": "1"}):
            with self.assertRaisesRegex(ValueError, "no serving caller"):
                V41ServeModel(self.eager)
        with mock.patch.dict(os.environ, {"TND_V41_SPEC_VERIFY": "maybe"}), \
                self.assertRaises(ValueError):
            v41_spec_verify_decision()
        with mock.patch.dict(os.environ, {"TND_V41_SPEC_MAX_K": "7"}):
            self.assertEqual(v41_spec_max_k_decision(0)[0], 7)
        with mock.patch.dict(os.environ, {"TND_V41_SPEC_MAX_K": "-1"}), \
                self.assertRaises(ValueError):
            v41_spec_max_k_decision(0)

        pool = types.SimpleNamespace(num_blocks=32, block_size=BS)
        bt = torch.tensor([[3, 7, 11, 15]], dtype=torch.int32)
        V = self.args.vocab_size
        verify_toks = torch.randint(0, V, (4,), generator=self.g)
        for value in (None, "0"):
            with mock.patch.dict(os.environ, {}):
                os.environ.pop("TND_V41_SPEC_VERIFY", None)
                if value is not None:
                    os.environ["TND_V41_SPEC_VERIFY"] = value
                serve_off = V41ServeModel(self.eager)
                self.assertFalse(serve_off.handles_spec_verify)
                serve_off.set_spec_slot_space(4, max_gamma=5)
                runner_off = serve_off._runner_for(pool)
                self.assertFalse(runner_off.spec_verify)
                self.assertEqual(runner_off.pend_shadow_bytes(), 0)
                with self.assertRaisesRegex(NotImplementedError,
                                            r"\(DSpark drafting\) are not built"):
                    serve_off(verify_toks, torch.arange(20, 24), kv_cache=pool,
                              slot_mapping=_slots(bt[0], range(20, 24)), block_table=bt,
                              query_start_loc=torch.tensor([0, 4]),
                              spec_verify_mask=torch.tensor([True]), num_verify=1)
        # The library road sizes its shadow from the slot space once enabled.
        runner_lib = self.make(num_blocks=32)
        self.assertEqual(runner_lib.pend_shadow_bytes(), 0)
        with torch.inference_mode():
            self._prefill(runner_lib, torch.randint(0, V, (20,), generator=self.g), bt)
        runner_lib.set_spec_slot_space(4, max_gamma=5)
        self.assertEqual(runner_lib.pend_shadow_bytes(),
                         4 * runner_lib.pend_shadow_bytes_per_slot(max_gamma=5))


if __name__ == "__main__":
    unittest.main()
