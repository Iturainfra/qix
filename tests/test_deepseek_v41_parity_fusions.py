"""Parity and graph-safety tests for DeepSeek-V4.1 parity kernels & fusions
(D3, D1). C1 (the one-pass mHC form) is in
``test_v4_mhc_fused_preflight.py`` and D2-rem / C3 (the addressing glue kernels) in
``test_deepseek_v41_decode_glue_triton.py``: each file is named after its kernel module so
the pre-flight runs it, and both import their helpers from here.

Every path is off by default: each is an auto-config decision in `tnd.config`
(``v41_*_decision``) whose environment variable is its A/B override, read once when the model,
the runner or the first MoE dispatch is built.

1. D3: joined dense projections (`TND_V41_FUSE_DENSE=1`) for `wq_a + wkv` and
   `attn.wq_b + indexer.wq_b` on both bf16 `nn.Linear` and `Fp8BlockLinear(block=32)` in
   `V41Model` and `V41PagedRunner`, unchanged `state_dict()` keys, zero duplication when off,
   and a pair that cannot join tried once and never inside a capture.
2. `select_candidate_blocks_with_ids` and candidate-only prefill indexer
   (`TND_V41_PREFILL_CAND_FIRST=1`) bit-equality on multi-block sequences, bucket widths
   under `_no_host_reads`, and `select_fusable` guard on default `TINY`.
3. D1: `EngramExchange.launch_async` / `wait_and_get` double-consume guard, 3-rank
   `ThreadTransport` convoy lockstep with `TND_V41_ENGRAM_OVERLAP=1` for both
   `TND_V41_ONE_FORWARD=0` and `1`, `ep_exchange_plan` vs actual order via `ExchangeLedger`,
   and the `TND_V41_A2A_SKIP_SANITIZE` signature probe.

    python3 -m pytest tests/test_deepseek_v41_parity_fusions.py -v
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

try:
    import triton
    HAVE_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    HAVE_TRITON = False

_INTERP = HAVE_TRITON and os.environ.get("TRITON_INTERPRET") == "1"
BS = 16


def _mhc_inputs(B: int, D: int, seed: int = 0, device: str = "cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g).to(device)  # noqa: E731
    hc, mix, eps = 4, 24, 1e-6
    return (
        r(B, 1, D).to(torch.bfloat16),
        r(B, 1, hc, D).to(torch.bfloat16),
        torch.rand(B, 1, hc, generator=g).to(device) * 2.0,
        torch.softmax(r(B, 1, hc, hc), dim=-1),
        (r(mix, hc * D) * 0.02).contiguous(),
        torch.rand(3, generator=g).to(device) + 0.5,
        r(mix) * 0.1,
        torch.rand(D, generator=g).to(device) + 0.5,
        torch.sigmoid(r(B, 1, hc)) + eps,
    )


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


def _ulp_frac(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
    return ((a - b).abs() > ulp).float().mean().item()


@unittest.skipIf(torch is None, "torch not installed")
class D3FuseDense(unittest.TestCase):
    def test_flag_default_off_and_no_joined_attrs_when_off(self):
        from test_deepseek_v41_model import _pair
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V41_FUSE_DENSE", None)
            _, args, _, mine = _pair()
            self.assertFalse(mine.fuse_dense)
            self.assertIn("UNMEASURED", mine.fuse_dense_reason)
            x = torch.randint(0, args.vocab_size, (1, 20), generator=torch.Generator().manual_seed(1))
            with torch.inference_mode():
                mine(x, 0)
            for blk in mine.layers:
                self.assertFalse(hasattr(blk.attn, "_wqa_wkv_joined"))
                self.assertFalse(hasattr(blk.attn, "_wqb_ix_wqb_joined"))

    def test_bf16_model_and_paged_runner_parity_and_state_dict(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "0"}):
            _, args, _, m_off = _pair()
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "1"}):
            _, _, _, m_on = _pair()
        self.assertEqual((m_off.fuse_dense, m_on.fuse_dense), (False, True))
        sd_keys_before = list(m_on.state_dict().keys())
        x = torch.randint(0, args.vocab_size, (1, 24), generator=torch.Generator().manual_seed(5))
        nxt = torch.randint(0, args.vocab_size, (1, 1), generator=torch.Generator().manual_seed(6))
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "0"}), torch.inference_mode():
            p0 = m_off(x, 0)
            d0 = m_off(nxt, 24)
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "1"}), torch.inference_mode():
            p1 = m_on(x, 0)
            first_j1 = m_on.layers[0].attn._wqa_wkv_joined
            d1 = m_on(nxt, 24)
            self.assertIs(m_on.layers[0].attn._wqa_wkv_joined, first_j1)
            self.assertIsNotNone(m_on.layers[1].attn._wqb_ix_wqb_joined)
        self.assertEqual(list(m_on.state_dict().keys()), sd_keys_before)
        torch.testing.assert_close(p1, p0, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(d1, d0, atol=1e-2, rtol=1e-2)
        self.assertTrue(torch.equal(p1.argmax(-1), p0.argmax(-1)))
        self.assertTrue(torch.equal(d1.argmax(-1), d0.argmax(-1)))

        bt = torch.tensor([[2, 4, 6]], dtype=torch.int32)
        r_off = V41PagedRunner(m_off, num_blocks=12, block_size=BS)
        r_on = V41PagedRunner(m_on, num_blocks=12, block_size=BS)
        toks = x[0]
        sm = _slots(bt[0], range(24))
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "0"}), torch.inference_mode():
            rp0 = r_off(toks, torch.arange(24), slot_mapping=sm, block_table=bt,
                        query_start_loc=torch.tensor([0, 24]))[-1]
            rd0 = r_off(nxt[0], torch.tensor([24]), slot_mapping=_slots(bt[0], [24]),
                        block_table=bt, query_start_loc=torch.tensor([0, 1]),
                        num_decodes=1, num_prefills=0, max_seq_len=25)[0]
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "1"}), torch.inference_mode():
            rp1 = r_on(toks, torch.arange(24), slot_mapping=sm, block_table=bt,
                       query_start_loc=torch.tensor([0, 24]))[-1]
            rd1 = r_on(nxt[0], torch.tensor([24]), slot_mapping=_slots(bt[0], [24]),
                       block_table=bt, query_start_loc=torch.tensor([0, 1]),
                       num_decodes=1, num_prefills=0, max_seq_len=25)[0]
        torch.testing.assert_close(rp1, rp0, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(rd1, rd0, atol=1e-2, rtol=1e-2)

    def test_a_pair_that_cannot_join_is_tried_once_and_never_in_a_capture(self):
        """A failed join is recorded: the pair runs as two GEMMs and the join is not tried
        again. Inside a CUDA-graph capture an unbuilt pair runs as two GEMMs, with no raise
        and nothing recorded, so the next eager call still builds it."""
        import tnd.models.deepseek_v41_model as M
        from test_deepseek_v41_model import _pair
        _, _, _, mine = _pair()
        attn = mine.layers[0].attn
        calls = []

        def never(a, b):
            calls.append(1)
            return None
        with mock.patch.object(M, "_join_dense_pair", never), \
                self.assertLogs(M.__name__, level="INFO") as cm:
            self.assertIsNone(attn._wqa_wkv())
            self.assertIsNone(attn._wqa_wkv())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(cm.output), 1)
        self.assertIs(attn._wqa_wkv_joined, M._JOIN_FAILED)

        attn2 = mine.layers[1].attn
        with mock.patch.object(M.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(M.torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertIsNone(attn2._wqa_wkv())
        self.assertFalse(hasattr(attn2, "_wqa_wkv_joined"))
        self.assertIsNotNone(attn2._wqa_wkv())

    def test_fp8_block32_joined_bit_equal_in_model_and_paged_runner(self):
        from deepseek_v41_reference import tiny_hf_config
        from tnd.kernels.v4_decode_fused import concat_fp8_linears
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear

        # Direct concat_fp8_linears bit-equality
        g = torch.Generator().manual_seed(9)
        a = Fp8BlockLinear(64, 96, block=32, gemm="triton")
        b = Fp8BlockLinear(64, 32, block=32, gemm="triton")
        a.load_dense(torch.randn(96, 64, generator=g))
        b.load_dense(torch.randn(32, 64, generator=g))
        x_in = torch.randn(4, 64, generator=g).to(torch.bfloat16)
        want_a, want_b = a(x_in), b(x_in)
        joined = concat_fp8_linears([a, b])
        self.assertIsNotNone(joined)
        got_a, got_b = joined(x_in).split([96, 32], dim=-1)
        self.assertTrue(torch.equal(got_a, want_a))
        self.assertTrue(torch.equal(got_b, want_b))

        # Full V41Model + V41PagedRunner with dense_fp8=True
        cfg = V41Config.from_dict(tiny_hf_config())
        hasher = NgramHasher(EngramLayout.from_config(cfg), list(range(cfg.vocab_size)),
                             2, cfg.vocab_size)
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "0"}):
            m_off = V41Model(cfg, hasher, 2, 64, dense_fp8=True)
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "1"}):
            m_on = V41Model(cfg, hasher, 2, 64, dense_fp8=True)
        for mod in m_off.modules():
            if isinstance(mod, Fp8BlockLinear):
                mod.load_dense(torch.randn(mod.out_features, mod.in_features, generator=g) * 0.05)
        m_on.load_state_dict(m_off.state_dict())
        sd_keys = list(m_on.state_dict().keys())

        x = torch.randint(0, cfg.vocab_size, (1, 20), generator=g)
        nxt = torch.randint(0, cfg.vocab_size, (1, 1), generator=g)
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "0"}), torch.inference_mode():
            p0 = m_off(x, 0)
            d0 = m_off(nxt, 20)
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "1"}), torch.inference_mode():
            p1 = m_on(x, 0)
            d1 = m_on(nxt, 20)
        self.assertEqual(list(m_on.state_dict().keys()), sd_keys)
        self.assertTrue(torch.equal(p1, p0))
        self.assertTrue(torch.equal(d1, d0))

        bt = torch.tensor([[1, 3, 5]], dtype=torch.int32)
        r_off = V41PagedRunner(m_off, num_blocks=10, block_size=BS)
        r_on = V41PagedRunner(m_on, num_blocks=10, block_size=BS)
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "0"}), torch.inference_mode():
            rp0 = r_off(x[0], torch.arange(20), slot_mapping=_slots(bt[0], range(20)),
                        block_table=bt, query_start_loc=torch.tensor([0, 20]))[-1]
        with mock.patch.dict(os.environ, {"TND_V41_FUSE_DENSE": "1"}), torch.inference_mode():
            rp1 = r_on(x[0], torch.arange(20), slot_mapping=_slots(bt[0], range(20)),
                       block_table=bt, query_start_loc=torch.tensor([0, 20]))[-1]
        self.assertTrue(torch.equal(rp1, rp0))


@unittest.skipIf(torch is None, "torch not installed")
class CandidateFirstSampling(unittest.TestCase):
    def test_flag_default_off_and_select_with_ids(self):
        from tnd.models.deepseek_v41_layers import (
            select_candidate_blocks,
            select_candidate_blocks_with_ids,
        )
        from tnd.config import v41_prefill_cand_first_decision
        self.assertFalse(v41_prefill_cand_first_decision({})[0])
        self.assertTrue(v41_prefill_cand_first_decision({"TND_V41_PREFILL_CAND_FIRST": "1"})[0])
        g = torch.Generator().manual_seed(17)
        logits = torch.randn(2, 5, 19, generator=g)
        lens = torch.tensor([1, 5, 10, 15, 19]).view(1, 5, 1).expand(2, 5, 1)
        inside = torch.arange(19) < lens
        logits = logits.masked_fill(~inside, float("-inf"))
        want_m = select_candidate_blocks(logits, lens, 3, 4)
        got_m, ids = select_candidate_blocks_with_ids(logits, lens, 3, 4)
        self.assertTrue(torch.equal(got_m, want_m))
        self.assertEqual(ids.dtype, torch.int32)
        for b in range(2):
            for s in range(5):
                valid = ids[b, s][ids[b, s] >= 0].tolist()
                self.assertEqual(valid, sorted(set(valid)))
                self.assertEqual(set(valid), set(torch.nonzero(want_m[b, s]).flatten().tolist()))

    def test_paged_chunk_and_bucket_under_no_host_reads(self):
        from test_deepseek_v41_decode_road import _no_host_reads
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair(index_topk=2, candidate_topk_blocks=4)
        g = torch.Generator().manual_seed(31)
        toks = torch.randint(0, args.vocab_size, (40,), generator=g)
        bt = torch.tensor([[5, 9, 2, 7, 11, 13]], dtype=torch.int32)
        sm = _slots(bt[0], range(40))
        qsl = torch.tensor([0, 40])
        hits = []
        real = V41PagedRunner._select_cand_first

        def spy(self, *a, **k):
            hits.append(a[7])
            return real(self, *a, **k)

        with mock.patch.dict(os.environ, {"TND_V41_PREFILL_CAND_FIRST": "0",
                                          "TND_V41_DECODE_ROAD": "fast"}), torch.inference_mode():
            r0 = V41PagedRunner(eager, num_blocks=24, block_size=BS)
            want = r0(toks, torch.arange(40), slot_mapping=sm, block_table=bt,
                      query_start_loc=qsl)[-1]
        with mock.patch.dict(os.environ, {"TND_V41_PREFILL_CAND_FIRST": "1",
                                          "TND_V41_DECODE_ROAD": "fast"}), \
                mock.patch.object(V41PagedRunner, "_select_cand_first", spy), \
                torch.inference_mode():
            r1 = V41PagedRunner(eager, num_blocks=24, block_size=BS)
            got = r1(toks, torch.arange(40), slot_mapping=sm, block_table=bt,
                     query_start_loc=qsl)[-1]
        self.assertTrue(hits, "_select_cand_first did not execute")
        self.assertTrue(all(w > 8 for w in hits))
        self.assertTrue(torch.equal(got, want))

        # Bucket width under _no_host_reads
        hits.clear()
        with mock.patch.dict(os.environ, {"TND_V41_PREFILL_CAND_FIRST": "1",
                                          "TND_V41_DECODE_ROAD": "fast"}), \
                mock.patch.object(V41PagedRunner, "_select_cand_first", spy), \
                torch.inference_mode():
            rb = V41PagedRunner(eager, num_blocks=24, block_size=BS)
            rb._decode_max_len = 64
            try:
                with _no_host_reads(eager):
                    wide = rb._pass(toks.view(1, 40), torch.tensor([0]), bt, sm.view(1, 40))[0]
            finally:
                rb._decode_max_len = 0
        self.assertTrue(hits)
        self.assertTrue(torch.equal(wide.argmax(-1), want.argmax(-1)))

    def test_default_tiny_not_fusable_stays_bit_equal(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair()
        toks = torch.randint(0, args.vocab_size, (40,), generator=torch.Generator().manual_seed(3))
        bt = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        sm = _slots(bt[0], range(40))
        qsl = torch.tensor([0, 40])
        hits = []
        real = V41PagedRunner._select_cand_first

        def spy(self, *a, **k):
            hits.append(1)
            return real(self, *a, **k)

        with mock.patch.dict(os.environ, {"TND_V41_PREFILL_CAND_FIRST": "0"}), torch.inference_mode():
            want = V41PagedRunner(eager, num_blocks=16, block_size=BS)(
                toks, torch.arange(40), slot_mapping=sm, block_table=bt, query_start_loc=qsl)[-1]
        with mock.patch.dict(os.environ, {"TND_V41_PREFILL_CAND_FIRST": "1"}), \
                mock.patch.object(V41PagedRunner, "_select_cand_first", spy), \
                torch.inference_mode():
            got = V41PagedRunner(eager, num_blocks=16, block_size=BS)(
                toks, torch.arange(40), slot_mapping=sm, block_table=bt, query_start_loc=qsl)[-1]
        self.assertEqual(hits, [])
        self.assertTrue(torch.equal(got, want))

    def test_reference_road_equal_n_ent_runs_cand_first(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair(index_topk=2, candidate_topk_blocks=4)
        toks = torch.randint(0, args.vocab_size, (32,), generator=torch.Generator().manual_seed(8))
        bt = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
        sm = torch.cat([_slots(bt[0], range(16)), _slots(bt[1], range(16))])
        pos = torch.cat([torch.arange(16), torch.arange(16)])
        qsl = torch.tensor([0, 16, 32])
        hits = []
        real = V41PagedRunner._select_cand_first

        def spy(self, *a, **k):
            hits.append(a[7])
            return real(self, *a, **k)

        with mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "reference",
                                          "TND_V41_PREFILL_CAND_FIRST": "0"}), torch.inference_mode():
            want = V41PagedRunner(eager, num_blocks=16, block_size=BS)(
                toks, pos, slot_mapping=sm, block_table=bt, query_start_loc=qsl)
        with mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "reference",
                                          "TND_V41_PREFILL_CAND_FIRST": "1"}), \
                mock.patch.object(V41PagedRunner, "_select_cand_first", spy), \
                torch.inference_mode():
            got = V41PagedRunner(eager, num_blocks=16, block_size=BS)(
                toks, pos, slot_mapping=sm, block_table=bt, query_start_loc=qsl)
        self.assertTrue(hits)
        self.assertTrue(torch.equal(got, want))

    def test_kernel_road_with_two_candidate_layers_and_with_packed_stores(self):
        """The road a GPU takes, with torch stand-ins for its kernels. V4.1-Flash has four
        candidate layers at ratio 1, and all of them read one address list per pass; the tiny
        model has one, so this one gets a second. A packed FP4 store has no bf16 view: the glue
        and the fused score must gather it, never address it by flat id."""
        import tnd.kernels.v4_index_score as index_score
        import tnd.models.deepseek_v41_paged as paged
        from test_deepseek_v41_model import _pair
        from tnd.kernels.v41_decode_glue_triton import build_entry_flat_ids_torch
        _, args, _, eager = _pair(index_topk=2, candidate_topk_blocks=4,
                                  index_source_layers=(1, 3, 4, 5))
        x = torch.randint(0, args.vocab_size, (41,), generator=torch.Generator().manual_seed(31))
        bt = torch.tensor([[5, 9, 2, 7, 11, 13]], dtype=torch.int32)
        real, scored, firsts = paged.V41PagedRunner._select_cand_first, [], []

        def score(q, arena, ids, w, round_bf16=False):
            scored.append(ids.shape)
            sc = torch.einsum("shd,skd->shk", q, arena[ids.clamp(min=0)])
            return (sc.relu() * w.unsqueeze(-1)).sum(dim=1)

        def cand_first(runner, *a, **k):
            firsts.append(1)
            with mock.patch.object(paged, "index_fused", lambda q: True):
                return real(runner, *a, **k)

        def run(env):
            with mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "fast", **env}), \
                    torch.inference_mode():
                r = paged.V41PagedRunner(eager, num_blocks=24, block_size=BS)
                chunk = r(x[:40], torch.arange(40), slot_mapping=_slots(bt[0], range(40)),
                          block_table=bt, query_start_loc=torch.tensor([0, 40]))[-1]
                dec = r(x[40:], torch.tensor([40]), slot_mapping=_slots(bt[0], [40]),
                        block_table=bt, query_start_loc=torch.tensor([0, 1]), num_decodes=1,
                        num_prefills=0, max_seq_len=41)[0]
            return chunk, dec

        for packed in ("0", "1"):
            want = run({"TND_V41_KV_FP4": packed})
            scored.clear(), firsts.clear()
            with mock.patch.object(index_score, "index_score_gathered", score), \
                    mock.patch.object(paged.V41PagedRunner, "_select_cand_first", cand_first), \
                    mock.patch.object(paged, "glue_fused", lambda t, on: on), \
                    mock.patch.object(paged, "build_entry_flat_ids_triton",
                                      build_entry_flat_ids_torch):
                got = run({"TND_V41_KV_FP4": packed, "TND_V41_PREFILL_CAND_FIRST": "1",
                           "TND_V41_GLUE_FUSED": "1"})
            self.assertEqual(len(firsts), 2)                       # both candidate layers
            self.assertEqual(len(scored), 0 if packed == "1" else 2)
            self.assertTrue(torch.equal(got[0], want[0]), f"chunk, packed={packed}")
            self.assertTrue(torch.equal(got[1], want[1]), f"decode, packed={packed}")


@unittest.skipIf(torch is None, "torch not installed")
class D1EngramOverlapAndA2AProbe(unittest.TestCase):
    def test_flag_default_off_and_double_consume_raises(self):
        from tnd.config import v41_engram_overlap_decision
        from tnd.models.deepseek_v41_engram_ep import EngramExchange, EngramPrefetchHandle
        from tnd.models.deepseek_v41_layers import EngramTable

        self.assertFalse(v41_engram_overlap_decision({})[0])
        self.assertTrue(v41_engram_overlap_decision({"TND_V41_ENGRAM_OVERLAP": "1"})[0])

        class _T:
            world = 1
            rank = 0
            def exchange(self, send):
                return send

        ex = EngramExchange(_T(), EngramTable(16, 32), capacity=16)
        h = EngramPrefetchHandle(torch.zeros(1, 2, 32))
        ex.wait_and_get(h)
        with self.assertRaises(RuntimeError):
            ex.wait_and_get(h)

    def test_three_rank_lockstep_overlap_per_row_and_one_forward(self):
        from test_ep_v41_lockstep import Lockstep
        for one_fwd in (False, True):
            ls = Lockstep("test_one_forward_per_step_makes_one_dispatch_per_layer")
            ls.setUp()
            try:
                env_off = {"TND_V41_ONE_FORWARD": "1" if one_fwd else "0",
                           "TND_V41_ENGRAM_OVERLAP": "0"}
                env_on = {"TND_V41_ONE_FORWARD": "1" if one_fwd else "0",
                          "TND_V41_ENGRAM_OVERLAP": "1"}
                with mock.patch.dict(os.environ, env_off):
                    calls0, runners0, want0, got0 = ls._scenario(one_forward=one_fwd)
                with mock.patch.dict(os.environ, env_on):
                    calls1, runners1, _want1, got1 = ls._scenario(one_forward=one_fwd)
                self.assertEqual(calls0, calls1, f"one_fwd={one_fwd}")
                ex0 = [sum(e.calls for e in runners0[r].model.engram_lookup.values()) for r in range(3)]
                ex1 = [sum(e.calls for e in runners1[r].model.engram_lookup.values()) for r in range(3)]
                self.assertEqual(ex0, ex1)
                self.assertEqual(len(set(ex1)), 1)
                for r in want0:
                    self.assertTrue(torch.equal(got0[r][0][0], got1[r][0][0]))
                    self.assertTrue(torch.equal(got0[r][1][0], got1[r][1][0]))
            finally:
                ls.doCleanups()

    def test_exchange_ledger_order_matches_overlap_schedule(self):
        from tnd._ep_ledger import COMPLETE, ExchangeLedger
        from tnd._ep_runner import EpLockstepPlan
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        from test_ep_v41_lockstep import Lockstep
        ls = Lockstep("test_one_forward_per_step_makes_one_dispatch_per_layer")
        ls.setUp()
        try:
            tree = ls._tree((0, 1))
            dummy_ex = mock.MagicMock()
            dummy_ex.ledger_unit = dummy_ex
            tree.engram_lookup = {1: dummy_ex}
            plan = EpLockstepPlan(2, 0, True, False, frozenset())
            with mock.patch.dict(os.environ, {"TND_V41_ENGRAM_OVERLAP": "1",
                                              "TND_V41_ONE_FORWARD": "1"}):
                runner = V41PagedRunner(tree, num_blocks=16, block_size=BS)
                units, segs = runner.ep_exchange_plan(plan, {})
            self.assertIs(units[0], dummy_ex)
            ledger = ExchangeLedger()
            ledger.step_begin(True)
            ledger.plan(units, segs)
            for u in units:
                ledger.opened(u)
                ledger.closed(u)
            ledger.complete()
            self.assertEqual(ledger.state, COMPLETE)
            self.assertEqual(ledger.distrust, "")
        finally:
            ls.doCleanups()

    def test_a2a_skip_sanitize_probe(self):
        import tnd.models.deepseek_v4_moe as moe

        class _HasSanitize:
            def dispatch(self, ids, payloads, sanitize_expert_ids=True):
                return ids

        class _HasSkip:
            def dispatch(self, ids, payloads, skip_sanitize=False):
                return ids

        class _HasNeither:
            def dispatch(self, ids, payloads):
                return ids

        saved_cache = dict(moe._A2A_SANITIZE_SIG_CACHE)
        saved_warned = set(moe._A2A_SANITIZE_WARNED)
        try:
            moe._A2A_SANITIZE_SIG_CACHE.clear()
            moe._A2A_SANITIZE_WARNED.clear()
            from tnd.config import v41_a2a_skip_sanitize_decision
            self.assertFalse(v41_a2a_skip_sanitize_decision({})[0])
            self.assertEqual(moe._a2a_sanitize_kwarg(_HasSanitize(), False), {})
            self.assertEqual(moe._a2a_sanitize_kwarg(_HasSanitize(), True),
                             {"sanitize_expert_ids": False})
            self.assertEqual(moe._a2a_sanitize_kwarg(_HasSkip(), True),
                             {"skip_sanitize": True})
            with self.assertLogs(moe.__name__, level="WARNING") as cm:
                self.assertEqual(moe._a2a_sanitize_kwarg(_HasNeither(), True), {})
                self.assertEqual(moe._a2a_sanitize_kwarg(_HasNeither(), True), {})
            self.assertEqual(len(cm.output), 1)
        finally:
            moe._A2A_SANITIZE_SIG_CACHE.clear()
            moe._A2A_SANITIZE_SIG_CACHE.update(saved_cache)
            moe._A2A_SANITIZE_WARNED.clear()
            moe._A2A_SANITIZE_WARNED.update(saved_warned)


if __name__ == "__main__":
    unittest.main()
