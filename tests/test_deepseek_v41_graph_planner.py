"""DeepSeek-V4.1 auto-derived context bucket ladder and C++ GraphPlanner integration (CPU).

Tests:
1. ``auto_ctx_buckets`` across 32k, 64k, 128k, 256k, 1M contexts, ``kv_pool_tokens``
   clamping, tight vs ample VRAM budgets (B200 vs B300), evenness, monotonicity, and
   invalid-input refusal.
2. The auto-config decisions (`tnd.config.v41_graph_ctx_decision`,
   `v41_graph_budget_frac_decision`, `v41_graph_planner_decision`): develop's ladder and no
   planner by default, each env var an explicit A/B override; the fit check's reserve and the
   capture take the same bounded ladder, priced from the cache spec.
3. ``V41DecodeGraphs.register``, ``V41ChunkGraphs.register``, and
   ``V41ServeModel.register_graph_families(host)`` against a stub ``PlannerHost``:
   flag off vs flag on, single-GPU priced vs unpriced, EP bookkeeping-only (unpriced),
   idempotency, per-(D_b, ctx) chunk family separation, and fail-closed resilience.
4. ``V41PagedRunner._forward_decode`` planner routing: flag off parity, single-piece
   plan replay, eager plan (``explore`` / ``priced_eager``), mismatched/split fallback
   releasing the ring slot, and EP bypass.
5. Replay bit-equality at 65,536-token context using the CPU decode-graph test seam.

    python3 -m pytest tests/test_deepseek_v41_graph_planner.py -v
"""
from __future__ import annotations

import json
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

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41", "config.json")


class _StubPlanner:
    """Minimal stand-in for ``tnd._paged_core.GraphPlanner``."""

    def __init__(self, *, fail_add_family_at: set[int] | None = None,
                 fail_add_recording_at: set[int] | None = None):
        self.families: list[dict] = []
        self.recordings: dict[int, list[dict]] = {}
        self.seeds: list[tuple] = []
        self._fail_add_family_at = set(fail_add_family_at or ())
        self._fail_add_recording_at = set(fail_add_recording_at or ())
        self._family_calls = 0

    def add_family(self, kind: str, ctx_limit: int, quantum: int, max_rows: int, **kw) -> int:
        idx = self._family_calls
        self._family_calls += 1
        if idx in self._fail_add_family_at:
            raise RuntimeError(f"stub add_family failure at {idx}")
        fam = len(self.families)
        self.families.append({
            "fam": fam, "kind": kind, "ctx_limit": int(ctx_limit),
            "quantum": int(quantum), "max_rows": int(max_rows), **kw,
        })
        self.recordings[fam] = []
        return fam

    def add_recording(self, fam: int, rows: int, capture_ms: float = 0.0,
                      warm_ms: float = 0.0, nbytes: int = 0) -> int:
        if fam in self._fail_add_recording_at:
            raise RuntimeError(f"stub add_recording failure for fam {fam}")
        recs = self.recordings[fam]
        slot = len(recs)
        recs.append({
            "slot": slot, "rows": int(rows), "capture_ms": float(capture_ms),
            "warm_ms": float(warm_ms), "bytes": int(nbytes),
        })
        return slot

    def seed(self, fam: int, slots, real_rows: int, ms: float) -> None:
        self.seeds.append((int(fam), list(slots), int(real_rows), float(ms)))


class _StubHost:
    """Minimal stand-in for ``tnd.graph_family.PlannerHost``."""

    def __init__(self, *, max_rows: int = 128, group=None,
                 fail_add_family_at: set[int] | None = None,
                 fail_add_recording_at: set[int] | None = None):
        self.planner = _StubPlanner(
            fail_add_family_at=fail_add_family_at,
            fail_add_recording_at=fail_add_recording_at,
        )
        self.max_rows = int(max_rows)
        self.group = group
        self.executors: dict = {}
        self.names: dict = {}

    def add_family(self, executor, name: str, kind: str, ctx_limit: int, quantum: int,
                   max_rows: int, **kw) -> int:
        fam = self.planner.add_family(kind, ctx_limit, quantum, max_rows, **kw)
        self.executors[fam] = executor
        self.names[fam] = name
        return fam


class _FakeStepPlan:
    """Minimal stand-in for ``tnd.graph_family.StepPlan``."""

    def __init__(self, decode_fam: int, decode_n: int, pieces: tuple, flags: int = 0):
        self.decode_fam = decode_fam
        self.decode_n = decode_n
        self._pieces = tuple(pieces)
        self.flags = flags
        self.begins = 0
        self.ends: list[tuple] = []

    def decode_pieces(self) -> tuple:
        return self._pieces

    def begin_decode(self) -> None:
        self.begins += 1

    def end_decode(self, clean: bool = True, route: int | None = -1) -> None:
        self.ends.append((clean, route))


def _clean_env(**over):
    env = dict(os.environ)
    for k in ("TND_V41_GRAPH_CTX", "TND_V41_GRAPH_BUDGET_FRAC",
              "TND_V41_GRAPH_PLANNER", "TND_EP_WORLD_SIZE"):
        env.pop(k, None)
    env.update(over)
    return mock.patch.dict(os.environ, env, clear=True)


@unittest.skipIf(torch is None, "torch not installed")
class AutoCtxBucketsTest(unittest.TestCase):
    def test_power_of_two_ladder_across_context_sizes(self):
        from tnd.models.deepseek_v41_graphs import auto_ctx_buckets
        cases = (
            (32768, (4096, 8192, 16384, 32768)),
            (65536, (4096, 8192, 16384, 32768, 65536)),
            (131072, (4096, 8192, 16384, 32768, 65536, 131072)),
            (262144, (4096, 8192, 16384, 32768, 65536, 131072, 262144)),
            (1048576, (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)),
        )
        for max_len, want in cases:
            got = auto_ctx_buckets(max_len, 128)
            self.assertEqual(got, want)
            self.assertTrue(all(b > 0 and b % 2 == 0 for b in got))
            self.assertEqual(got, tuple(sorted(set(got))))

    def test_clamps_to_kv_pool_tokens_and_rounds_tiny_cap_even(self):
        from tnd.models.deepseek_v41_graphs import auto_ctx_buckets
        self.assertEqual(auto_ctx_buckets(1048576, 128, kv_pool_tokens=98304),
                         (4096, 8192, 16384, 32768, 65536))
        self.assertEqual(auto_ctx_buckets(257, 4), (256,))
        self.assertEqual(auto_ctx_buckets(100000, 128, kv_pool_tokens=199), (198,))

    def test_budget_bounds_b200_vs_b300(self):
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_budget import (
            DECODE_GRAPH_BYTES_PER_ROW_TOKEN, decode_graph_pool_bytes,
            graph_budget_bytes, rank_budget, runtime_reserve_bytes,
        )
        from tnd.models.deepseek_v41_graphs import auto_ctx_buckets, estimate_decode_graph_bytes

        with open(_FIX) as fh:
            cfg = V41Config.from_dict(json.load(fh))

        # Tight B200 (180 GB, EP4, util=0.90, no planes): ~8.4 GB KV -> 10% budget ~0.84 GB.
        base_res = runtime_reserve_bytes(2048)["total"]
        b200 = rank_budget(cfg, 4, int(180e9 * 0.90), max_tokens=8192, reserve_bytes=base_res)
        b200_budget = graph_budget_bytes(b200.kv, frac=0.10)
        b200_ctx = auto_ctx_buckets(1048576, 128, b200_budget, kv_pool_tokens=b200.kv_tokens)
        self.assertLessEqual(max(b200_ctx), 32768)
        self.assertLessEqual(estimate_decode_graph_bytes(128, b200_ctx), b200_budget)

        # Ample B300 (267.69 GiB, EP4, util=0.91, no planes): ~112 GB KV -> 10% budget ~11.2 GB.
        b300 = rank_budget(cfg, 4, int(267.69 * (1 << 30) * 0.91), max_tokens=8192,
                           reserve_bytes=base_res)
        b300_budget = graph_budget_bytes(b300.kv, frac=0.10)
        b300_ctx = auto_ctx_buckets(1048576, 128, b300_budget, kv_pool_tokens=b300.kv_tokens)
        self.assertGreaterEqual(max(b300_ctx), 131072)
        self.assertGreater(max(b300_ctx), max(b200_ctx))
        self.assertLessEqual(estimate_decode_graph_bytes(128, b300_ctx), b300_budget)
        self.assertEqual(decode_graph_pool_bytes(128, 32768), int(1178e6))
        self.assertAlmostEqual(DECODE_GRAPH_BYTES_PER_ROW_TOKEN, 1178e6 / (128 * 32768), places=9)

    def test_floor_bucket_kept_when_budget_is_tiny(self):
        from tnd.models.deepseek_v41_graphs import auto_ctx_buckets
        self.assertEqual(auto_ctx_buckets(262144, 128, budget_bytes=1), (4096,))

    def test_invalid_inputs_raise(self):
        from tnd.models.deepseek_v41_graphs import auto_ctx_buckets
        for args, kw in (
            ((0, 128), {}),
            ((8192, 0), {}),
            ((8192, 128), {"min_ctx": 4095}),
            ((8192, 128), {"base_step": 1}),
            ((8192, 128), {"budget_bytes": -1}),
            ((8192, 128), {"kv_pool_tokens": 0}),
            ((1, 4), {}),
        ):
            with self.assertRaises(ValueError):
                auto_ctx_buckets(*args, **kw)


@unittest.skipIf(torch is None, "torch not installed")
class EnvParsingTest(unittest.TestCase):
    def test_defaults_keep_develops_ladder_and_no_planner(self):
        from tnd.config import (v41_graph_budget_frac_decision, v41_graph_ctx_decision,
                                v41_graph_planner_decision)
        from tnd.models import deepseek_v41_graphs as G
        with _clean_env():
            self.assertFalse(G.ctx_buckets_is_auto())
            self.assertFalse(G.graph_planner_on())
            self.assertEqual(G.ctx_buckets(), (4096, 8192, 16384, 32768))
            self.assertEqual(G.ctx_floor(), 4096)
            for _, why in (v41_graph_ctx_decision(), v41_graph_planner_decision(),
                           v41_graph_budget_frac_decision()):
                self.assertIn("UNMEASURED", why)

    def test_each_env_var_is_an_explicit_override(self):
        from tnd.config import v41_graph_budget_frac_decision, v41_graph_planner_decision
        from tnd.models import deepseek_v41_graphs as G
        with _clean_env(TND_V41_GRAPH_CTX="AUTO"):
            self.assertTrue(G.ctx_buckets_is_auto())
            self.assertIn("explicit A/B override", G.ctx_ladder_mode()[1])
            self.assertEqual(G.ctx_floor(), 4096)
            # No unbounded ladder: with none recorded, the reserve prices the fixed one.
            with mock.patch.dict(G._PLANNED, {}, clear=True):
                self.assertEqual(G.ctx_buckets(), (4096, 8192, 16384, 32768))
        with _clean_env(TND_V41_GRAPH_CTX="64,128"):
            self.assertFalse(G.ctx_buckets_is_auto())
            self.assertEqual(G.ctx_buckets(), (64, 128))
        with _clean_env(TND_V41_GRAPH_CTX=""), self.assertRaises(ValueError):
            G.ctx_buckets()
        with _clean_env(TND_V41_GRAPH_BUDGET_FRAC="0.2"):
            frac, why = v41_graph_budget_frac_decision()
            self.assertEqual(frac, 0.2)
            self.assertIn("explicit A/B override", why)
        for bad in ("0", "1.5", "bad"):
            with _clean_env(TND_V41_GRAPH_BUDGET_FRAC=bad), self.assertRaises(ValueError):
                G.graph_budget_frac()
        with _clean_env(TND_V41_GRAPH_PLANNER="1"):
            self.assertEqual(v41_graph_planner_decision()[0], True)
        with _clean_env(TND_V41_GRAPH_PLANNER="maybe"), self.assertRaises(ValueError):
            G.graph_planner_on()


@unittest.skipIf(torch is None, "torch not installed")
class ReserveAndCaptureLadderTest(unittest.TestCase):
    """The start-up reserve and the capture price one ladder."""

    def _cfg(self):
        from tnd.models.deepseek_v41 import V41Config
        with open(_FIX) as fh:
            return V41Config.from_dict(json.load(fh))

    def test_auto_reserve_is_bounded_and_the_capture_takes_the_recorded_ladder(self):
        import argparse

        from tnd import serve
        from tnd.models import deepseek_v41_graphs as G
        from tnd.models.deepseek_v41_budget import decode_graph_pool_bytes, v41_cache_spec
        from tnd.models.deepseek_v41_serve import V41ServeModel
        cfg = self._cfg()
        args = argparse.Namespace(max_num_batched_tokens=8192, max_prefill_tokens=2048)
        kw = dict(world=4, block_size=128, max_blocks_per_seq=8192, rows=128)
        with _clean_env(TND_V41_GRAPH_CTX="auto"), mock.patch.dict(G._PLANNED, {}, clear=True):
            # Nothing recorded: the reserve prices the fixed ladder, not one to 262,144.
            self.assertEqual(G.ctx_buckets(), (4096, 8192, 16384, 32768))
            self.assertEqual(serve._v41_runtime_reserve(args, **kw)["decode_graphs"],
                             decode_graph_pool_bytes(128, 32768))
            G.set_planned_ctx_buckets((4096, 8192, 16384, 32768, 65536), "test plan")
            self.assertEqual(G.ctx_buckets()[-1], 65536)
            self.assertEqual(serve._v41_runtime_reserve(args, **kw)["decode_graphs"],
                             decode_graph_pool_bytes(128, 65536))
            host = types.SimpleNamespace(
                _ctx_ladder=None, _graph_buckets=[1, 2, 4, 128],
                model=types.SimpleNamespace(cfg=cfg),
                kv_cache_spec=lambda bs: v41_cache_spec(cfg))
            r = types.SimpleNamespace(block_size=128, num_blocks=8192)
            got, got_why = V41ServeModel._decode_ctx_ladder(host, r, 8192)
            self.assertEqual(got, (4096, 8192, 16384, 32768, 65536))
            self.assertIn("test plan", got_why)

    def test_without_a_fit_check_the_budget_comes_from_the_cache_spec(self):
        from tnd.models import deepseek_v41_graphs as G
        from tnd.models.deepseek_v41_serve import V41ServeModel

        class _Spec:
            def __init__(self, per_block):
                self.per_block = per_block

            def bytes_per_block(self, block_size):
                return self.per_block

        def ladder(per_block):
            host = types.SimpleNamespace(
                _ctx_ladder=None, _graph_buckets=[128], model=types.SimpleNamespace(),
                kv_cache_spec=lambda bs: _Spec(per_block))
            r = types.SimpleNamespace(block_size=128, num_blocks=8192)
            return V41ServeModel._decode_ctx_ladder(host, r, 8192)[0]

        with _clean_env(TND_V41_GRAPH_CTX="auto"), mock.patch.dict(G._PLANNED, {}, clear=True):
            wide = ladder(1_500_000)
            narrow = ladder(1_500_000 * 10 // 33)      # a KV format ~3.3x smaller
        self.assertLess(max(narrow), max(wide))


@unittest.skipIf(torch is None, "torch not installed")
class GraphPlannerRegistrationTest(unittest.TestCase):
    def _make_banks(self, *, ep: bool = False):
        from tnd.models.deepseek_v41_graphs import V41ChunkGraphs, V41DecodeGraphs
        runner = types.SimpleNamespace(
            cfg=types.SimpleNamespace(window_size=128, vocab_size=512),
            block_size=128,
            trash_block=0,
            _ep_moes=(lambda: [object()] if ep else []),
        )
        bt = torch.zeros((1, 1024), dtype=torch.int32)
        dg = V41DecodeGraphs(runner, (4, 8), (4096, 65536))
        for Bb, ctx in ((4, 4096), (8, 4096), (4, 65536), (8, 65536)):
            k = dg.key(Bb, ctx, bt)
            dg._graphs[k] = ("rec", ctx)
            dg.capture_ms_at[k] = 10.0 + Bb
            dg.warm_ms_at[k] = 5.0
            dg.bytes_at[k] = 1024 * ctx
            dg.price_at[k] = (1.5, 2.5)
        dg.eager_at[4096] = [(4, 8.0), (8, 12.0)]

        cg = V41ChunkGraphs(runner, (8, 32), (512, 1024), (4096, 65536))
        for d, s, ctx in ((8, 512, 4096), (8, 1024, 4096), (32, 512, 4096), (32, 1024, 65536)):
            k = cg.key(d, s, ctx, bt)
            cg._graphs[k] = "rec"
            cg.capture_ms_at[k] = 20.0
            cg.warm_ms_at[k] = 10.0
            cg.bytes_at[k] = 4096
        runner.graphs = dg
        runner.chunk_graphs = cg
        model = types.SimpleNamespace(_runner=runner)
        return model, runner, dg, cg

    def test_flag_off_registers_nothing(self):
        from tnd.models.deepseek_v41_serve import V41ServeModel
        model, _, dg, cg = self._make_banks()
        host = _StubHost()
        with _clean_env(TND_V41_GRAPH_PLANNER="0"):
            V41ServeModel.register_graph_families(model, host)
        self.assertEqual(host.planner.families, [])
        self.assertEqual(dg.families, {})
        self.assertEqual(cg.families, {})

    def test_single_gpu_registers_decode_and_chunk_and_seeds_prices(self):
        from tnd.models.deepseek_v41_serve import V41ServeModel
        model, _, dg, cg = self._make_banks(ep=False)
        host = _StubHost(max_rows=128)
        with _clean_env(TND_V41_GRAPH_PLANNER="1"):
            V41ServeModel.register_graph_families(model, host)
            # Idempotent second call
            V41ServeModel.register_graph_families(model, host)

        decode_fams = [f for f in host.planner.families if f["kind"] == "decode"]
        chunk_fams = [f for f in host.planner.families if f["kind"] == "chunk"]
        self.assertEqual([f["ctx_limit"] for f in decode_fams], [4096, 65536])
        self.assertTrue(all(not f["adapt"] and not f["split_ok"] for f in host.planner.families))
        # Decode family 0 (ctx 4096): 2 recordings, 2 pad + 2 real + 2 eager seeds.
        self.assertEqual([r["rows"] for r in host.planner.recordings[0]], [4, 8])
        self.assertEqual(len([s for s in host.planner.seeds if s[0] == 0]), 6)
        # Decode family 1 (ctx 65536): 2 recordings, 2 pad + 2 real seeds.
        self.assertEqual([r["rows"] for r in host.planner.recordings[1]], [4, 8])
        self.assertEqual(len([s for s in host.planner.seeds if s[0] == 1]), 4)
        # Chunk families split per (D_b, ctx) so row counts inside each family are distinct.
        self.assertEqual(len(chunk_fams), 3)
        for cf in chunk_fams:
            rows = [r["rows"] for r in host.planner.recordings[cf["fam"]]]
            self.assertEqual(len(rows), len(set(rows)))
            self.assertEqual(cf["min_start"], 128)
        # Non-adaptive executors refuse capture/drop.
        with self.assertRaises(RuntimeError):
            host.executors[0].capture(0, 4, 0)
        with self.assertRaises(RuntimeError):
            host.executors[0].drop(0)

    def test_ep_registers_unpriced_bookkeeping_only(self):
        from tnd.models.deepseek_v41_serve import V41ServeModel
        model, _, dg, cg = self._make_banks(ep=True)
        host = _StubHost(max_rows=128, group=object())
        with _clean_env(TND_V41_GRAPH_PLANNER="1", TND_EP_WORLD_SIZE="4"):
            V41ServeModel.register_graph_families(model, host)
        self.assertEqual(len(dg.families), 2)
        self.assertEqual(len(cg.families), 3)
        self.assertEqual(host.planner.seeds, [])

    def test_fail_closed_on_host_and_recording_errors(self):
        from tnd.models.deepseek_v41_serve import V41ServeModel
        model, _, dg, cg = self._make_banks(ep=False)
        # Fail first decode add_family and second family's add_recording; remaining families still register.
        host = _StubHost(max_rows=128, fail_add_family_at={0}, fail_add_recording_at={0})
        with _clean_env(TND_V41_GRAPH_PLANNER="1"), \
                self.assertLogs("tnd.models.deepseek_v41_graphs", level="WARNING"):
            V41ServeModel.register_graph_families(model, host)
        self.assertEqual(dg.families, {})
        self.assertEqual(len(cg.families), 3)
        # Missing runner / None host are silent no-ops.
        with _clean_env(TND_V41_GRAPH_PLANNER="1"):
            V41ServeModel.register_graph_families(types.SimpleNamespace(_runner=None), host)
            V41ServeModel.register_graph_families(model, None)


@unittest.skipIf(torch is None, "torch not installed")
class PlannerRoutingAndLongCtxTest(unittest.TestCase):
    def _tiny_v41_model(self, *, max_seq_len: int, original_seq_len: int, rope_factor: int):
        from deepseek_v41_reference import tiny_hf_config
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        from tnd.models.deepseek_v41_model import V41Model

        raw = tiny_hf_config(
            max_seq_len=max_seq_len, original_seq_len=original_seq_len,
            rope_factor=rope_factor, index_topk=2, candidate_topk_blocks=4,
        )
        cfg = V41Config.from_dict(raw)
        hasher = NgramHasher(EngramLayout.from_config(cfg), list(range(cfg.vocab_size)),
                             cfg.engram_pad_id, cfg.engram_compressed_vocab_size)
        torch.manual_seed(7)
        m = V41Model(cfg, hasher, max_batch_size=1, max_seq_len=max_seq_len, eager_caches=False)
        for p in m.parameters():
            if p.dtype in (torch.bfloat16, torch.float32):
                torch.nn.init.normal_(p, std=0.05)
        m.eval()
        return cfg, m

    def _cpu_bank(self, runner, batch_buckets, ctx_buckets_, bt):
        from tnd.models.deepseek_v41_graphs import V41DecodeGraphs

        class _CpuBank(V41DecodeGraphs):
            @staticmethod
            def can_replay(ids):
                return True

            def _warm(self, buf, ctx):
                self._run_static(buf, ctx)

            def _record(self, key, buf, ctx):
                buf["out"] = self._run_static(buf, ctx)
                self._graphs[key] = ("recorded", ctx)

            def _replay(self, key):
                buf = self._buf[key]
                buf["out"] = self._run_static(buf, self._graphs[key][1])

        g = _CpuBank(runner, batch_buckets, ctx_buckets_)
        g.capture_all(g.keys(bt.shape[1], runner.block_size), bt[:1])
        return g

    def test_forward_decode_executes_planner_decision_and_falls_back_cleanly(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner

        bs = 16
        _, args, _, eager = _pair()
        bt = torch.tensor([[5, 9, 2, 7, 11, 13], [1, 3, 14, 4, 6, 8]], dtype=torch.int32)
        gen = torch.Generator().manual_seed(13)
        p0 = torch.randint(0, args.vocab_size, (32,), generator=gen)
        p1 = torch.randint(0, args.vocab_size, (20,), generator=gen)

        def setup():
            r = V41PagedRunner(eager, num_blocks=24, block_size=bs)
            for i, x in enumerate((p0, p1)):
                n = x.numel()
                sm_p = torch.tensor([int(bt[i, k // bs]) * bs + k % bs for k in range(n)])
                r(x, torch.arange(n), slot_mapping=sm_p, block_table=bt[i:i + 1],
                  query_start_loc=torch.tensor([0, n]))
            g = self._cpu_bank(r, (2, 4), (64,), bt)
            r.graphs = g
            return r, g

        toks = torch.tensor([3, 7])
        pos = torch.tensor([32, 20])
        sm = torch.tensor([int(bt[0, 32 // bs]) * bs + 32 % bs,
                           int(bt[1, 20 // bs]) * bs + 20 % bs])

        with torch.inference_mode(), _clean_env(TND_V41_GRAPH_PLANNER="1",
                                                TND_V41_DECODE_ROAD="fast"):
            r_ref, _ = setup()
            want_bucket = r_ref._decode_at(toks, pos, sm.long(), bt, 64)
            r_ref_exact, _ = setup()
            want_exact = r_ref_exact._decode_at(toks, pos, sm.long(), bt, 33)
            r_slot4, g_slot4 = setup()
            want_slot4 = g_slot4.run(g_slot4.key(4, 64, bt), 2, toks, pos, sm.long(), bt)

            r_plan, g_plan = setup()
            host = _StubHost(max_rows=4)
            g_plan.register(eager, host)
            fam_id = next(iter(g_plan.families))
            # Slot 1 is bucket 4 (forces planner's chosen bucket over smallest 2).
            sp = _FakeStepPlan(fam_id, 2, (1,))
            r_plan._step_plan = sp
            with mock.patch.object(g_plan, "run", wraps=g_plan.run) as mock_run:
                got = r_plan(toks, pos, slot_mapping=sm, block_table=bt,
                             num_decodes=2, num_prefills=0, max_seq_len=33)
            self.assertEqual(sp.begins, 1)
            self.assertEqual(sp.ends, [(True, -1)])
            self.assertEqual(r_plan.graph_replays, 1)
            mock_run.assert_called_once()
            self.assertEqual(mock_run.call_args.args[0], g_plan.key(4, 64, bt))
            # Bit-exact against the same padded bucket (Bb=4); close + same argmax vs B=2
            # because x86 torch 2.8+cpu bf16 GEMMs are not bit-invariant across batch sizes.
            self.assertTrue(torch.equal(got, want_slot4),
                            f"max abs diff vs Bb=4: {(got - want_slot4).abs().max().item()}")
            torch.testing.assert_close(got, want_bucket, atol=1e-3, rtol=1e-3)
            self.assertTrue(torch.equal(got.argmax(-1), want_bucket.argmax(-1)))

            # Eager plan (explore flag set) runs _decode_at at exact max_seq_len.
            r_eager, g_eager = setup()
            host_e = _StubHost(max_rows=4)
            g_eager.register(eager, host_e)
            sp_e = _FakeStepPlan(next(iter(g_eager.families)), 2, (), flags=2)
            r_eager._step_plan = sp_e
            got_e = r_eager(toks, pos, slot_mapping=sm, block_table=bt,
                            num_decodes=2, num_prefills=0, max_seq_len=33)
            self.assertEqual(sp_e.begins, 1)
            self.assertEqual(sp_e.ends, [(True, -1)])
            self.assertEqual(r_eager.graph_replays, 0)
            self.assertEqual(r_eager._graph_eager, {"explore": 1})
            self.assertTrue(torch.equal(got_e, want_exact))

            # Split plan (unsupported by V4.1) releases ring slot and falls back to g.select.
            r_fb, g_fb = setup()
            host_fb = _StubHost(max_rows=4)
            g_fb.register(eager, host_fb)
            sp_fb = _FakeStepPlan(next(iter(g_fb.families)), 2, (0, 0))
            r_fb._step_plan = sp_fb
            got_fb = r_fb(toks, pos, slot_mapping=sm, block_table=bt,
                          num_decodes=2, num_prefills=0, max_seq_len=33)
            self.assertEqual(sp_fb.begins, 0)
            self.assertEqual(sp_fb.ends, [(True, None)])
            self.assertEqual(r_fb.graph_replays, 1)
            self.assertTrue(torch.equal(got_fb, want_bucket))

            # Under EP, planner is bypassed cleanly.
            r_ep, g_ep = setup()
            host_ep = _StubHost(max_rows=4, group=object())
            g_ep.register(eager, host_ep)
            sp_ep = _FakeStepPlan(next(iter(g_ep.families)), 2, (0,))
            r_ep._step_plan = sp_ep
            r_ep.set_ep_lockstep(types.SimpleNamespace(
                tokens=2, multi_rows=0, has_single=True, has_prefill=False, pad_rows=frozenset(),
            ))
            r_ep(toks, pos, slot_mapping=sm, block_table=bt,
                 num_decodes=2, num_prefills=0, max_seq_len=33)
            self.assertEqual(sp_ep.begins, 0)
            self.assertEqual(sp_ep.ends, [])

        # Flag off ignores _step_plan completely.
        with torch.inference_mode(), _clean_env(TND_V41_GRAPH_PLANNER="0",
                                                TND_V41_DECODE_ROAD="fast"):
            r_off, g_off = setup()
            sp_off = _FakeStepPlan(0, 2, (), flags=2)
            r_off._step_plan = sp_off
            r_off(toks, pos, slot_mapping=sm, block_table=bt,
                  num_decodes=2, num_prefills=0, max_seq_len=33)
            self.assertEqual(sp_off.begins, 0)
            self.assertEqual(r_off.graph_replays, 1)

    def test_replay_bit_equality_at_64k_context(self):
        from tnd.models.deepseek_v41_graphs import auto_ctx_buckets
        from tnd.models.deepseek_v41_paged import V41PagedRunner

        bs = 128
        cols = 513                      # 513 * 128 = 65,664 reachable tokens (> 65,536)
        max_len = cols * bs
        cfg, model = self._tiny_v41_model(
            max_seq_len=max_len, original_seq_len=32768, rope_factor=4,
        )
        bt = torch.arange(cols, dtype=torch.int32).unsqueeze(0)
        prompt = torch.randint(0, cfg.vocab_size, (40,), generator=torch.Generator().manual_seed(9))
        sm_p = torch.arange(40)
        tok = torch.tensor([5])
        pos = torch.tensor([40])
        sm = torch.tensor([40])

        buckets = auto_ctx_buckets(65536, 4)
        self.assertIn(65536, buckets)

        with torch.inference_mode(), _clean_env(TND_V41_DECODE_ROAD="fast",
                                                TND_V41_GRAPH_CTX="auto"):
            r_eager = V41PagedRunner(model, num_blocks=cols + 1, block_size=bs)
            r_eager(prompt, torch.arange(40), slot_mapping=sm_p, block_table=bt,
                    query_start_loc=torch.tensor([0, 40]))
            want = r_eager._decode_at(tok, pos, sm.long(), bt, 65536)

            r_graph = V41PagedRunner(model, num_blocks=cols + 1, block_size=bs)
            r_graph(prompt, torch.arange(40), slot_mapping=sm_p, block_table=bt,
                    query_start_loc=torch.tensor([0, 40]))
            g = self._cpu_bank(r_graph, (1,), (32768, 65536), bt)
            r_graph.graphs = g
            key, why = g.select(1, 40000, bt, ep=False)
            self.assertEqual(why, "")
            self.assertEqual(key, (1, 65536, cols, torch.int32))
            got = r_graph(tok, pos, slot_mapping=sm, block_table=bt,
                          num_decodes=1, num_prefills=0, max_seq_len=40000)

        self.assertEqual(r_graph.graph_replays, 1)
        self.assertTrue(torch.equal(want, got), f"max abs diff: {(want - got).abs().max().item()}")


if __name__ == "__main__":
    unittest.main()
