"""DeepSeek-V4.1, one forward per step (``TND_V41_ONE_FORWARD=1``; serving plan Phase D).

The per-row path runs one 40-layer forward per multi-token row plus one for the 1-token
rows. The one-forward path runs ONE layer loop over every token of the step: Engram, the
mHC mixes, the norms and the MoE once over the packed tokens, and attention per
sequence inside the loop.

Pinned (CPU, the tiny model of ``test_deepseek_v41_model``):
1. Over prompts of two lengths, a mixed step (a new prompt beside two decode rows) and
   three decode steps, the one-forward path's logits equal the per-row path's bit for
   bit on CPU (the plan's Phase D gate). On a GPU, packing changes GEMM row counts,
   which can move the last bits; it changes no addressing.
2. The layer loop runs once per step: the MoE of each layer is called once, against
   ``1 + multi-token rows`` times on the per-row path.
3. Off by default.

    PYTHONPATH=python python3.11 -m pytest tests/test_deepseek_v41_one_forward.py -v
"""
from __future__ import annotations

import os
import sys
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


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


@unittest.skipIf(torch is None, "torch not installed")
class OneForward(unittest.TestCase):
    def _steps(self, one_forward: bool):
        """Runs the same five steps; returns (per-step logits of each row's last token,
        per-step count of MoE calls)."""
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair()
        r = V41PagedRunner(eager, num_blocks=40, block_size=BS)
        V = args.vocab_size
        g = torch.Generator().manual_seed(21)
        a, b, c = (torch.randint(0, V, (n,), generator=g) for n in (23, 17, 9))
        bt = torch.tensor([[6, 7, 8, 9], [12, 3, 14, 15], [20, 21, 22, 23]], dtype=torch.int32)
        moe_calls = []
        n_calls = [0]
        ffn_types = {type(blk.ffn) for blk in eager.layers}
        origs = {t: t.forward for t in ffn_types}

        def counting(orig):
            def f(self_, *a_, **k_):
                n_calls[0] += 1
                return orig(self_, *a_, **k_)
            return f

        patches = [mock.patch.object(t, "forward", counting(origs[t])) for t in ffn_types]
        env = {"TND_V41_ONE_FORWARD": "1" if one_forward else "0"}
        out = []

        def call(toks, pos, slots, rows, qsl):
            n_calls[0] = 0
            lg = r(toks, pos, slot_mapping=slots, block_table=bt[rows], query_start_loc=qsl)
            moe_calls.append(n_calls[0])
            return lg

        with mock.patch.dict(os.environ, env), torch.inference_mode():
            for p in patches:
                p.start()
            try:
                # step 1: two prompts of different lengths (two multi-token rows)
                lg = call(torch.cat([a, b]), torch.cat([torch.arange(23), torch.arange(17)]),
                          torch.cat([_slots(bt[0], range(23)), _slots(bt[1], range(17))]),
                          [0, 1], torch.tensor([0, 23, 40]))
                out.append(torch.stack([lg[22], lg[39]]))
                na, nb = lg[22].argmax().view(1), lg[39].argmax().view(1)
                # step 2: a new prompt beside two decode rows
                lg = call(torch.cat([c, na, nb]),
                          torch.cat([torch.arange(9), torch.tensor([23, 17])]),
                          torch.cat([_slots(bt[2], range(9)), _slots(bt[0], [23]), _slots(bt[1], [17])]),
                          [2, 0, 1], torch.tensor([0, 9, 10, 11]))
                out.append(torch.stack([lg[8], lg[9], lg[10]]))
                cur = torch.stack([lg[8].argmax(), lg[9].argmax(), lg[10].argmax()])
                # steps 3-5: decode all three
                pos = torch.tensor([9, 24, 18])
                for _ in range(3):
                    lg = call(cur, pos, torch.cat([_slots(bt[2], [int(pos[0])]),
                                                   _slots(bt[0], [int(pos[1])]),
                                                   _slots(bt[1], [int(pos[2])])]),
                              [2, 0, 1], torch.arange(4))
                    out.append(lg.clone())
                    cur, pos = lg.argmax(-1), pos + 1
            finally:
                for p in patches:
                    p.stop()
        return out, moe_calls, len(eager.layers)

    def test_same_tokens_and_logits_as_the_per_row_path(self):
        rows, _, _ = self._steps(one_forward=False)
        one, _, _ = self._steps(one_forward=True)
        for k, (x, y) in enumerate(zip(rows, one)):
            self.assertTrue(torch.equal(x, y), f"step {k}: logits differ")

    def test_the_layer_loop_runs_once_per_step(self):
        _, per_row, L = self._steps(one_forward=False)
        _, one, _ = self._steps(one_forward=True)
        # per-row: step 1 two prompts; step 2 one prompt + the decode batch; steps 3-5 decodes
        self.assertEqual(per_row, [2 * L, 2 * L, L, L, L])
        self.assertEqual(one, [L] * 5)

    def test_off_by_default(self):
        from tnd.models.deepseek_v41_paged import _one_forward
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V41_ONE_FORWARD", None)
            self.assertFalse(_one_forward())

    def test_default_road_keeps_each_groups_own_width(self):
        """Off the no-sync road (the default), each group of a one-forward step takes its own
        longest row as its indexer width, as develop does. The no-sync road gives every group
        the step's ``max_seq_len`` (64 here), which widens the decode rows beside a prompt."""
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair()
        g = torch.Generator().manual_seed(31)
        p0, p1 = (torch.randint(0, args.vocab_size, (n,), generator=g) for n in (5, 13))
        bt = torch.tensor([[2, 3, 4, 5], [10, 11, 12, 13]], dtype=torch.int32)
        widths = []
        real = V41PagedRunner._layers_packed

        def spy(runner, G, *a, **k):
            out = real(runner, G, *a, **k)
            widths.append([gr["ctx"]["widths"].get("len") for gr in G])
            return out
        # The 6-token prompt row is shorter than the window: develop's road sizes it from its
        # entry counts and never sets a width (None).
        for nosync, want in (("", [14, None]), ("1", [64, 64])):
            widths.clear()
            with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD": "1",
                                              "TND_V41_ONE_FORWARD_NOSYNC": nosync}), \
                    mock.patch.object(V41PagedRunner, "_layers_packed", spy), torch.inference_mode():
                r = V41PagedRunner(eager, num_blocks=40, block_size=BS)
                r(torch.cat([p0, p1]), torch.cat([torch.arange(5), torch.arange(13)]),
                  slot_mapping=torch.cat([_slots(bt[0], range(5)), _slots(bt[1], range(13))]),
                  block_table=bt, query_start_loc=torch.tensor([0, 5, 18]), num_prefills=2)
                # Two decode rows (positions 5 and 13) beside a 6-token prompt row.
                bt3 = torch.cat([bt, torch.tensor([[20, 21, 22, 23]], dtype=torch.int32)])
                r(torch.cat([torch.tensor([1, 2]), p0[:6].repeat(2)[:6]]),
                  torch.cat([torch.tensor([5, 13]), torch.arange(6)]),
                  slot_mapping=torch.cat([_slots(bt[0], [5]), _slots(bt[1], [13]),
                                          _slots(bt3[2], range(6))]),
                  block_table=bt3, query_start_loc=torch.tensor([0, 1, 2, 8]),
                  num_decodes=2, num_prefills=1, max_seq_len=64)
            self.assertEqual(widths[-1], want, f"nosync={nosync!r}")

    def test_one_forward_no_host_reads_in_layer_loop(self):
        """Step 2 of zero tensor->host reads inside
        ``_layers_packed`` (and across ``forward`` when ``qsl_host``/``lens_host`` and
        ``max_seq_len > 0`` are supplied), covering short prompts (S < window_size),
        mixed steps, decode steps, and both ``fast`` and ``reference`` decode roads.
        The no-sync road is off by default (`tnd.config.v41_one_forward_nosync_decision`);
        the runners under test turn it on with its A/B override."""
        from test_deepseek_v41_decode_road import _no_host_reads, _topk_per_row
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner

        _, args, _, eager = _pair()
        V = args.vocab_size
        g = torch.Generator().manual_seed(31)
        p0 = torch.randint(0, V, (5,), generator=g)    # shorter than window_size=8
        p1 = torch.randint(0, V, (13,), generator=g)   # longer than window_size=8
        p2 = torch.randint(0, V, (6,), generator=g)    # short mixed prompt
        bt = torch.tensor(
            [[2, 3, 4, 5], [10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32
        )

        def nosync_runner():
            with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD_NOSYNC": "1"}):
                r = V41PagedRunner(eager, num_blocks=40, block_size=BS)
            self.assertTrue(r._nosync)
            return r

        for road in ("fast", "reference"):
            for max_seq_len in (0, 64):
                with self.subTest(road=road, max_seq_len=max_seq_len):
                    r_one = nosync_runner()
                    r_ref = V41PagedRunner(eager, num_blocks=40, block_size=BS)
                    orig_layers = V41PagedRunner._layers_packed

                    def guarded_layers(self_, *a_, **k_):
                        with _no_host_reads(self_.model):
                            return orig_layers(self_, *a_, **k_)

                    def run(r, env, guard_all=False, guard_layers=False):
                        def call(toks, pos, slots, rows, qsl_list, n_dec, n_pre):
                            qsl_t = torch.tensor(qsl_list)
                            lens = [qsl_list[i + 1] - qsl_list[i] for i in range(len(qsl_list) - 1)]
                            kw = {"qsl_host": qsl_list, "lens_host": lens} if guard_all else {}
                            if guard_all and max_seq_len > 0:
                                with _no_host_reads(eager):
                                    return r(
                                        toks, pos, slot_mapping=slots, block_table=bt[rows],
                                        query_start_loc=qsl_t, num_decodes=n_dec,
                                        num_prefills=n_pre, max_seq_len=max_seq_len, **kw,
                                    )
                            return r(
                                toks, pos, slot_mapping=slots, block_table=bt[rows],
                                query_start_loc=qsl_t, num_decodes=n_dec,
                                num_prefills=n_pre, max_seq_len=max_seq_len, **kw,
                            )

                        # When max_seq_len == 0, _pass_packed resolves int(starts.max()) + S
                        # before entering _layers_packed, so guard _layers_packed itself.
                        use_layer_guard = guard_layers or (guard_all and max_seq_len == 0)
                        ctx = (mock.patch.object(V41PagedRunner, "_layers_packed", guarded_layers)
                               if use_layer_guard else mock.patch.dict(os.environ, {}))
                        out = []
                        with mock.patch.dict(os.environ, env), ctx, torch.inference_mode():
                            # Step 1: short prompt + long prompt
                            lg = call(
                                torch.cat([p0, p1]),
                                torch.cat([torch.arange(5), torch.arange(13)]),
                                torch.cat([_slots(bt[0], range(5)), _slots(bt[1], range(13))]),
                                [0, 1], [0, 5, 18], 0, 2,
                            )
                            out.append(torch.stack([lg[4], lg[17]]))
                            n0, n1 = lg[4].argmax().view(1), lg[17].argmax().view(1)
                            # Step 2: short prompt beside two decode rows
                            lg = call(
                                torch.cat([p2, n0, n1]),
                                torch.cat([torch.arange(6), torch.tensor([5, 13])]),
                                torch.cat([_slots(bt[2], range(6)), _slots(bt[0], [5]), _slots(bt[1], [13])]),
                                [2, 0, 1], [0, 6, 7, 8], 2, 1,
                            )
                            out.append(torch.stack([lg[5], lg[6], lg[7]]))
                            cur = out[-1].argmax(-1)
                            pos = torch.tensor([6, 6, 14])
                            # Step 3: pure decode step
                            lg = call(
                                cur, pos,
                                torch.cat([_slots(bt[2], [6]), _slots(bt[0], [6]), _slots(bt[1], [14])]),
                                [2, 0, 1], [0, 1, 2, 3], 3, 0,
                            )
                            out.append(lg)
                        return out

                    env_one = {"TND_V41_ONE_FORWARD": "1", "TND_V41_DECODE_ROAD": road}
                    env_ref = {"TND_V41_ONE_FORWARD": "0", "TND_V41_DECODE_ROAD": road}
                    got_layers = run(r_one, env_one, guard_layers=True)
                    if max_seq_len == 0:
                        ref = run(r_ref, env_ref)
                        if road == "reference":
                            # On the tiny config (candidate_topk_blocks=2, block_size=2,
                            # index_topk=4), step 3 at pos=6 has only 3 finite entries in
                            # kept candidate blocks; _select breaks the 4th -inf tie over
                            # n_ent while nosync _topk_entries breaks it over width. Match
                            # test_deepseek_v41_decode_road: verify bit-exactness with
                            # per-row top-k on a separate runner while got_layers above
                            # verified zero host reads with the real _topk_entries.
                            r_exact = nosync_runner()
                            with mock.patch.object(
                                V41PagedRunner, "_topk_entries", staticmethod(_topk_per_row)
                            ):
                                got_cmp = run(r_exact, env_one)
                        else:
                            got_cmp = got_layers
                        # The no-sync road is not bit-equal to the per-row road on every
                        # CPU: a 6-token prompt goes through `_compress_chunk`/`_select_chunk`
                        # and a padded window list, so its sums run in another order. Apple
                        # M-series, torch 2.15, 2026-12-29: steps 1-2 differ by at most 0.0065
                        # in a logit, greedy tokens equal (PR #1419's x86 Docker run was
                        # bit-equal). This is one reason the road is off by default.
                        for step, (a, b) in enumerate(zip(ref, got_cmp)):
                            self.assertTrue(
                                torch.equal(a.argmax(-1), b.argmax(-1)),
                                f"step {step}: greedy tokens differ (road={road}, max_seq_len=0)",
                            )
                            self.assertLess(
                                (a - b).abs().max().item(), 1e-2,
                                f"step {step} logits drift (road={road}, max_seq_len=0)",
                            )
                    # Whole-forward no-host-read check when caller supplies qsl_host/lens_host
                    r_full = nosync_runner()
                    got_full = run(r_full, env_one, guard_all=True)
                    for step, (a, b) in enumerate(zip(got_layers, got_full)):
                        self.assertTrue(torch.equal(a, b), f"step {step} qsl_host mismatch")


if __name__ == "__main__":
    unittest.main()
