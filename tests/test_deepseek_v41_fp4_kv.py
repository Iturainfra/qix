"""Tests for DeepSeek-V4.1 packed FP4 KV stores and fused Triton kernels (TND_V41_KV_FP4=1).

Covers:
1. Bit-exact round-trip parity of ``pack/unpack_fp4_e4m3_{torch,triton}`` (group 16, E4M3 scale)
   and ``pack/unpack_mxfp4_keys_{torch,triton}`` (group 32, UE8M0 scale) on quantized inputs and
   edge cases, including Triton kernels under ``TRITON_INTERPRET=1`` (or CUDA).
2. Gather-unpack ``-1`` -> zero masking, ``dst < 0`` scatter skip, ``out_dtype=torch.float32``,
   empty index/row shapes, and validation checks.
3. ``V41Fp4EntryStore`` (288 B/entry at D=512) and ``V41Fp4IndexKeyStore`` (68 B/entry at D=128).
4. End-to-end ``V41PagedRunner`` parity: ``TND_V41_KV_FP4=1`` matches ``0`` (bf16) bit-exactly
   on prefill, chunked prefill, decode, batched decode, and prefix-cache hit, across
   ``window_planes in (0, 32)``, ``TND_V41_DECODE_ROAD in ("fast", "reference")``, and
   ``TND_V41_ONE_FORWARD in ("0", "1")``.
5. ``V41ServeModel.kv_bytes_per_block`` exact equality and ``host_tier_spec`` layout.
6. Real V4.1-Flash config budget (``tests/fixtures/deepseek_v41/config.json``):
   compressed + index_keys == 890.0 B/tok, non-window == 994.0 B/tok (< 1,000),
   ``FP4_E4M3`` / ``MXFP4`` cache spec lanes, and >3.3x non-window capacity on B300.

    PYTHONPATH=python:tests TRITON_INTERPRET=1 python3 -m pytest tests/test_deepseek_v41_fp4_kv.py -v
"""
from __future__ import annotations

import contextlib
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

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41")


def _real_cfg():
    from tnd.models.deepseek_v41 import V41Config
    with open(os.path.join(_FIX, "config.json")) as fh:
        return V41Config.from_dict(json.load(fh))


def _slots(bt_row, positions, bs: int):
    return torch.tensor([int(bt_row[p // bs]) * bs + p % bs for p in positions])


def _triton_active() -> bool:
    from tnd.kernels.v41_fp4_kv_triton import HAVE_TRITON
    return HAVE_TRITON and (
        os.environ.get("TRITON_INTERPRET") == "1"
        or (torch is not None and torch.cuda.is_available())
    )


def _dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@unittest.skipIf(torch is None, "torch not installed")
class PackUnpackParity(unittest.TestCase):
    def test_fp4_e4m3_round_trip_torch_and_triton(self):
        from tnd.kernels.v41_fp4_kv_triton import (
            pack_fp4_e4m3_torch,
            pack_fp4_e4m3_triton,
            unpack_fp4_e4m3_torch,
            unpack_fp4_e4m3_triton,
        )
        from tnd.models.deepseek_v4_quant import fp4_act_quant_e4m3

        dev = _dev()
        g = torch.Generator(device="cpu").manual_seed(101)
        for D in (512, 64, 48):
            raw = (torch.randn(19, D, generator=g) * 3.0).to(dtype=torch.bfloat16, device=dev)
            q = fp4_act_quant_e4m3(raw, 16)
            codes, scales = pack_fp4_e4m3_torch(q)
            self.assertEqual(tuple(codes.shape), (19, D // 2))
            self.assertEqual(tuple(scales.shape), (19, D // 16))
            self.assertEqual(codes.dtype, torch.uint8)
            self.assertEqual(scales.dtype, torch.uint8)
            got = unpack_fp4_e4m3_torch(codes, scales)
            self.assertEqual(got.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(got, q), f"FP4_E4M3 torch round-trip mismatch at D={D}")

            if _triton_active():
                tc, ts = pack_fp4_e4m3_triton(q)
                self.assertTrue(torch.equal(tc, codes), f"codes mismatch at D={D}")
                self.assertTrue(torch.equal(ts, scales), f"scales mismatch at D={D}")
                tg = unpack_fp4_e4m3_triton(tc, ts)
                self.assertTrue(torch.equal(tg, q), f"FP4_E4M3 triton round-trip mismatch at D={D}")

    def test_fp4_e4m3_edge_cases(self):
        from tnd.kernels.v41_fp4_kv_triton import (
            pack_fp4_e4m3_torch,
            pack_fp4_e4m3_triton,
            unpack_fp4_e4m3_torch,
            unpack_fp4_e4m3_triton,
        )
        from tnd.models.deepseek_v4_quant import fp4_act_quant_e4m3

        dev = _dev()
        floor_amax = 6.0 * (2.0 ** -9)
        # Every group's amax stays at or below 6 x 448 = 2,688, the largest scale e4m3 holds:
        # `fp4_act_quant_e4m3` does not clamp amax (develop's and the reference's rounding),
        # so past it the scale is whatever torch's e4m3 cast gives (448 in torch 2.15, NaN
        # in releases whose cast does not saturate).
        rows = torch.tensor(
            [
                [0.0] * 32,
                [floor_amax] * 16 + [-floor_amax] * 16,
                [6.0 * 448.0, -6.0 * 448.0] * 8 + [1.0e-7, -1.0e-7] * 8,
                [1.0e-20, -1.0e-20, 0.0, 6.0, -6.0, 3.0, -3.0, 0.5] * 4,
                [2000.0, -2000.0, 448.0, -448.0, 0.25, 0.75, 1.25, 1.75] * 4,
            ],
            dtype=torch.bfloat16,
            device=dev,
        )
        q = fp4_act_quant_e4m3(rows, 16)
        c, s = pack_fp4_e4m3_torch(q)
        out = unpack_fp4_e4m3_torch(c, s)
        self.assertTrue(torch.equal(out, q))
        self.assertTrue(torch.equal(out[0], torch.zeros_like(out[0])))

        if _triton_active():
            tc, ts = pack_fp4_e4m3_triton(q)
            self.assertTrue(torch.equal(tc, c))
            self.assertTrue(torch.equal(ts, s))
            self.assertTrue(torch.equal(unpack_fp4_e4m3_triton(tc, ts), q))

    def test_mxfp4_round_trip_torch_and_triton(self):
        from tnd.kernels.v41_fp4_kv_triton import (
            pack_mxfp4_keys_torch,
            pack_mxfp4_keys_triton,
            unpack_mxfp4_keys_torch,
            unpack_mxfp4_keys_triton,
        )
        from tnd.models.deepseek_v4_quant import fp4_act_quant

        dev = _dev()
        g = torch.Generator(device="cpu").manual_seed(202)
        for D in (128, 32, 96):
            raw = (torch.randn(17, D, generator=g) * 2.5).to(dtype=torch.bfloat16, device=dev)
            q = fp4_act_quant(raw, 32)
            codes, scales = pack_mxfp4_keys_torch(q)
            self.assertEqual(tuple(codes.shape), (17, D // 2))
            self.assertEqual(tuple(scales.shape), (17, D // 32))
            self.assertEqual(codes.dtype, torch.uint8)
            self.assertEqual(scales.dtype, torch.uint8)
            got = unpack_mxfp4_keys_torch(codes, scales)
            self.assertEqual(got.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(got, q), f"MXFP4 torch round-trip mismatch at D={D}")

            if _triton_active():
                tc, ts = pack_mxfp4_keys_triton(q)
                self.assertTrue(torch.equal(tc, codes), f"MXFP4 codes mismatch at D={D}")
                self.assertTrue(torch.equal(ts, scales), f"MXFP4 scales mismatch at D={D}")
                tg = unpack_mxfp4_keys_triton(tc, ts)
                self.assertTrue(torch.equal(tg, q), f"MXFP4 triton round-trip mismatch at D={D}")

    def test_mxfp4_edge_cases_and_zero_scale(self):
        from tnd.kernels.v41_fp4_kv_triton import (
            pack_mxfp4_keys_torch,
            pack_mxfp4_keys_triton,
            unpack_mxfp4_keys_torch,
            unpack_mxfp4_keys_triton,
        )
        from tnd.models.deepseek_v4_quant import fp4_act_quant

        dev = _dev()
        rows = torch.tensor(
            [
                [0.0] * 32,
                [3.0] * 16 + [-3.0] * 16,      # max rounds to 3 -> half-scale re-pack exact
                [6.0, -6.0, 4.0, -4.0, 1.5, -1.5, 0.5, -0.5] * 4,
                [2.0 ** -126] * 32,
                [2.0 ** 20, -(2.0 ** 20)] * 16,
            ],
            dtype=torch.bfloat16,
            device=dev,
        )
        q = fp4_act_quant(rows, 32)
        c, s = pack_mxfp4_keys_torch(q)
        out = unpack_mxfp4_keys_torch(c, s)
        self.assertTrue(torch.equal(out, q))

        # Byte 0 scale decodes to exact 0.0 regardless of nibble codes.
        nz_codes = torch.full((2, 16), 0x77, dtype=torch.uint8, device=dev)
        z_scales = torch.zeros((2, 1), dtype=torch.uint8, device=dev)
        z_out = unpack_mxfp4_keys_torch(nz_codes, z_scales)
        self.assertTrue(torch.equal(z_out, torch.zeros(2, 32, dtype=torch.bfloat16, device=dev)))

        if _triton_active():
            tc, ts = pack_mxfp4_keys_triton(q)
            self.assertTrue(torch.equal(tc, c))
            self.assertTrue(torch.equal(ts, s))
            self.assertTrue(torch.equal(unpack_mxfp4_keys_triton(tc, ts), q))
            self.assertTrue(torch.equal(unpack_mxfp4_keys_triton(nz_codes, z_scales), z_out))

    def test_gather_unpack_minus_one_dst_skip_and_out_dtype(self):
        from tnd.kernels.v41_fp4_kv_triton import (
            pack_fp4_e4m3_torch,
            pack_fp4_e4m3_triton,
            pack_mxfp4_keys_torch,
            pack_mxfp4_keys_triton,
            unpack_fp4_e4m3_torch,
            unpack_fp4_e4m3_triton,
            unpack_mxfp4_keys_torch,
            unpack_mxfp4_keys_triton,
        )
        from tnd.models.deepseek_v4_quant import fp4_act_quant, fp4_act_quant_e4m3

        dev = _dev()
        g = torch.Generator(device="cpu").manual_seed(303)
        q_kv = fp4_act_quant_e4m3(torch.randn(10, 64, generator=g).to(torch.bfloat16), 16).to(dev)
        q_ix = fp4_act_quant(torch.randn(10, 32, generator=g).to(torch.bfloat16), 32).to(dev)
        idx = torch.tensor([[0, -1, 5, 9], [-1, 3, -1, 2]], dtype=torch.int32, device=dev)
        empty_idx = torch.empty((2, 0), dtype=torch.int32, device=dev)

        for pack_fn, unpack_fn, q, grp in (
            (pack_fp4_e4m3_torch, unpack_fp4_e4m3_torch, q_kv, 16),
            (pack_mxfp4_keys_torch, unpack_mxfp4_keys_torch, q_ix, 32),
            *((
                (pack_fp4_e4m3_triton, unpack_fp4_e4m3_triton, q_kv, 16),
                (pack_mxfp4_keys_triton, unpack_mxfp4_keys_triton, q_ix, 32),
            ) if _triton_active() else ()),
        ):
            D = q.shape[1]
            c_buf = torch.full((12, D // 2), 0xAB, dtype=torch.uint8, device=dev)
            s_buf = torch.full((12, D // grp), 0x3C, dtype=torch.uint8, device=dev)
            dst = torch.tensor([2, -1, 7, 11, -1, 0, 4, 8, -1, 1], dtype=torch.int64, device=dev)
            # Test non-contiguous input rows via slicing transpose copy view
            q_nc = q.t().contiguous().t()
            pack_fn(q_nc, codes_out=c_buf, scales_out=s_buf, dst=dst)
            # Untouched sentinel rows: 3, 5, 6, 9, 10
            for untouched in (3, 5, 6, 9, 10):
                self.assertTrue(torch.all(c_buf[untouched] == 0xAB))
                self.assertTrue(torch.all(s_buf[untouched] == 0x3C))

            # Gather-unpack with -1 -> zero row and fp32 out
            g_idx = torch.tensor([[2, -1, 7, 1], [11, 0, 4, -1]], dtype=torch.int32, device=dev)
            out_buf = torch.empty((2, 4, D), dtype=torch.float32, device=dev)
            got = unpack_fn(c_buf, s_buf, idx=g_idx, out=out_buf, out_dtype=torch.float32)
            self.assertIs(got, out_buf)
            self.assertTrue(torch.equal(got[0, 0], q[0].float()))
            self.assertTrue(torch.equal(got[0, 1], torch.zeros(D, dtype=torch.float32, device=dev)))
            self.assertTrue(torch.equal(got[0, 2], q[2].float()))
            self.assertTrue(torch.equal(got[0, 3], q[9].float()))
            self.assertTrue(torch.equal(got[1, 0], q[3].float()))
            self.assertTrue(torch.equal(got[1, 3], torch.zeros(D, dtype=torch.float32, device=dev)))

            # Empty K
            eg = unpack_fn(c_buf, s_buf, idx=empty_idx)
            self.assertEqual(tuple(eg.shape), (2, 0, D))

        # Verify idx works on standard packed buffers too
        ck, sk = pack_fp4_e4m3_torch(q_kv)
        g_std = unpack_fp4_e4m3_torch(ck, sk, idx=idx)
        self.assertTrue(torch.equal(g_std[0, 1], torch.zeros(64, dtype=torch.bfloat16, device=dev)))
        self.assertTrue(torch.equal(g_std[0, 2], q_kv[5]))

    def test_store_validation_errors(self):
        from tnd.models.deepseek_v41_fp4_kv import V41Fp4EntryStore, V41Fp4IndexKeyStore

        with self.assertRaises(ValueError):
            V41Fp4EntryStore(2, 4, 24)        # not multiple of 16
        with self.assertRaises(ValueError):
            V41Fp4IndexKeyStore(2, 4, 48)     # not multiple of 32


@unittest.skipIf(torch is None, "torch not installed")
class Fp4Stores(unittest.TestCase):
    def test_store_bytes_and_gather_rows(self):
        from tnd.kv_spec import FP4_E4M3, MXFP4
        from tnd.models.deepseek_v41_fp4_kv import V41Fp4EntryStore, V41Fp4IndexKeyStore
        from tnd.models.deepseek_v4_quant import fp4_act_quant, fp4_act_quant_e4m3

        dev = _dev()
        es = V41Fp4EntryStore(8, 64, 512, device=dev)
        ks = V41Fp4IndexKeyStore(8, 64, 128, device=dev)
        self.assertEqual(es.format, FP4_E4M3)
        self.assertEqual(ks.format, MXFP4)
        self.assertEqual(es.bytes_per_entry, 288)
        self.assertEqual(es.nbytes, 8 * 64 * 288)
        self.assertEqual(ks.bytes_per_entry, 68)
        self.assertEqual(ks.nbytes, 8 * 64 * 68)
        self.assertEqual(len(es.tensors), 2)
        self.assertEqual(len(ks.tensors), 2)

        g = torch.Generator(device="cpu").manual_seed(404)
        rows_kv = fp4_act_quant_e4m3(torch.randn(3, 512, generator=g).to(torch.bfloat16), 16).to(dev)
        dst = torch.tensor([5, -1, 130], dtype=torch.int64, device=dev)
        es.write_flat(dst, rows_kv)

        blk = torch.tensor([[0, 2, 1]], dtype=torch.int64, device=dev)
        off = torch.tensor([[5, 2, 0]], dtype=torch.int64, device=dev)
        keep_2d = torch.tensor([[True, True, False]], dtype=torch.bool, device=dev)
        keep_3d = keep_2d.unsqueeze(-1)
        got2 = es.gather_rows(blk, off, keep_2d)
        got3 = es.gather_rows(blk, off, keep_3d)
        self.assertTrue(torch.equal(got2, got3))
        self.assertTrue(torch.equal(got2[0, 0], rows_kv[0]))
        self.assertTrue(torch.equal(got2[0, 1], rows_kv[2]))
        self.assertTrue(torch.equal(got2[0, 2], torch.zeros(512, dtype=torch.bfloat16, device=dev)))

        rows_ix = fp4_act_quant(torch.randn(2, 128, generator=g).to(torch.bfloat16), 32).to(dev)
        ks.write_flat(torch.tensor([1, 65], dtype=torch.int64, device=dev), rows_ix)
        gf = ks.gather_flat(torch.tensor([[1, -1, 65]], dtype=torch.int32, device=dev))
        self.assertTrue(torch.equal(gf[0, 0], rows_ix[0]))
        self.assertTrue(torch.equal(gf[0, 1], torch.zeros(128, dtype=torch.bfloat16, device=dev)))
        self.assertTrue(torch.equal(gf[0, 2], rows_ix[1]))


@unittest.skipIf(torch is None, "torch not installed")
class PagedRunnerFp4Parity(unittest.TestCase):
    def test_kv_fp4_env_default_off(self):
        from tnd.models.deepseek_v41 import KV_FP4_ENV, kv_fp4_enabled

        self.assertFalse(kv_fp4_enabled({}))
        self.assertFalse(kv_fp4_enabled({KV_FP4_ENV: "0"}))
        self.assertTrue(kv_fp4_enabled({KV_FP4_ENV: "1"}))
        with self.assertRaises(ValueError):
            kv_fp4_enabled({KV_FP4_ENV: "maybe"})

    def _run_sequence(self, kv_fp4: bool, window_planes: int, road: str, one_forward: bool):
        from test_deepseek_v41_model import _pair
        from test_deepseek_v41_window_planes import Book
        from tnd.models.deepseek_v41_paged import V41PagedRunner

        _, args, _, eager = _pair()
        bs = int(args.window_size) if window_planes else 16
        r = V41PagedRunner(eager, num_blocks=40, block_size=bs, window_planes=window_planes)
        self.assertEqual(r.kv_fp4, kv_fp4)
        book = Book(window=bs) if window_planes else None

        V = args.vocab_size
        g = torch.Generator().manual_seed(77)
        p0 = torch.randint(0, V, (21,), generator=g)
        p1 = torch.randint(0, V, (15,), generator=g)
        b0 = [2, 3, 4, 5, 6, 7]
        b1 = [10, 11, 12, 13, 14]
        width = max(len(b0), len(b1))

        def call(rows):
            toks, pos, sm, bts, pts, lens = [], [], [], [], [], []
            for t, start, blocks in rows:
                n = t.numel()
                if book is not None:
                    book.step(blocks, start, n)
                    pts.append(torch.tensor(book.row(blocks, width), dtype=torch.int32))
                toks.append(t)
                pos.append(torch.arange(start, start + n))
                sm.append(_slots(blocks, range(start, start + n), bs))
                bts.append(torch.tensor(blocks + [-1] * (width - len(blocks)), dtype=torch.int32))
                lens.append(n)
            qsl = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()))
            kw = {"window_plane_table": torch.stack(pts)} if book is not None else {}
            n_dec = sum(1 for n in lens if n == 1)
            n_pre = sum(1 for n in lens if n > 1)
            lg = r(
                torch.cat(toks),
                torch.cat(pos),
                slot_mapping=torch.cat(sm),
                block_table=torch.stack(bts),
                query_start_loc=qsl,
                num_decodes=n_dec,
                num_prefills=n_pre,
                **kw,
            )
            return lg[(qsl[1:] - 1)]

        env = {
            "TND_V41_KV_FP4": "1" if kv_fp4 else "0",
            "TND_V41_DECODE_ROAD": road,
            "TND_V41_ONE_FORWARD": "1" if one_forward else "0",
        }
        out = []
        with mock.patch.dict(os.environ, env), torch.inference_mode():
            # 1) Chunked prefill of p0 (odd split across block & ratio-2 boundaries)
            out.append(call([(p0[:11], 0, b0)]))
            out.append(call([(p0[11:], 11, b0)]))
            # 2) Mixed step: prefill p1 + 1-token decode on p0
            tok0 = out[-1][0].argmax().view(1)
            lg = call([(p1, 0, b1), (tok0, 21, b0)])
            out.append(lg)
            # 3) Two batched decode steps
            cur = lg.argmax(-1)
            pos = [15, 22]
            for _ in range(2):
                lg = call([(cur[0].view(1), pos[0], b1), (cur[1].view(1), pos[1], b0)])
                out.append(lg)
                cur = lg.argmax(-1)
                pos = [p + 1 for p in pos]
            # 4) Prefix-cache hit reusing p0's first block (position 0..bs-1) + suffix
            hit_start = bs
            suffix_b = b0[:1] + [20, 21, 22, 23]
            out.append(call([(p0[hit_start:], hit_start, suffix_b)]))
        return out

    def test_runner_parity_bf16_vs_fp4(self):
        # On CPU under TRITON_INTERPRET=1, running all 8 end-to-end configs through
        # the row-wise Python Triton interpreter exceeds 300s. PackUnpackParity and
        # Fp4Stores already verify the Triton kernels bit-exactly against the torch
        # twins; on CUDA every config runs directly through Triton.
        with contextlib.ExitStack() as stack:
            if not torch.cuda.is_available():
                from tnd.kernels.v41_fp4_kv_triton import (
                    pack_fp4_e4m3_torch,
                    pack_mxfp4_keys_torch,
                    unpack_fp4_e4m3_torch,
                    unpack_mxfp4_keys_torch,
                )
                from tnd.models.deepseek_v41_fp4_kv import (
                    V41Fp4EntryStore,
                    V41Fp4IndexKeyStore,
                )
                stack.enter_context(mock.patch.object(
                    V41Fp4EntryStore, "_pack", staticmethod(pack_fp4_e4m3_torch)))
                stack.enter_context(mock.patch.object(
                    V41Fp4EntryStore, "_unpack", staticmethod(unpack_fp4_e4m3_torch)))
                stack.enter_context(mock.patch.object(
                    V41Fp4IndexKeyStore, "_pack", staticmethod(pack_mxfp4_keys_torch)))
                stack.enter_context(mock.patch.object(
                    V41Fp4IndexKeyStore, "_unpack", staticmethod(unpack_mxfp4_keys_torch)))
            for wp in (0, 32):
                for road in ("fast", "reference"):
                    for one_fwd in (False, True):
                        with self.subTest(window_planes=wp, road=road, one_forward=one_fwd):
                            with mock.patch.dict(os.environ, {"TND_V41_KV_FP4": "0"}):
                                ref = self._run_sequence(False, wp, road, one_fwd)
                            with mock.patch.dict(os.environ, {"TND_V41_KV_FP4": "1"}):
                                got = self._run_sequence(True, wp, road, one_fwd)
                            for idx, (a, b) in enumerate(zip(ref, got)):
                                self.assertTrue(
                                    torch.equal(a, b),
                                    f"step {idx} mismatch (wp={wp}, road={road}, one={one_fwd}): "
                                    f"max_abs={(a - b).abs().max().item()}",
                                )

    def test_serve_model_bytes_per_block_and_host_tier_spec(self):
        from test_deepseek_v41_serve_wiring import BS, _tiny
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_serve import V41ServeModel

        _, cfg, hasher = _tiny()
        with mock.patch.dict(os.environ, {"TND_V41_KV_FP4": "1"}):
            m = V41ServeModel(V41Model(cfg, hasher, max_batch_size=1, max_seq_len=256,
                                       eager_caches=False))
            pool = types.SimpleNamespace(num_blocks=8, block_size=BS)
            runner = m._runner_for(pool)
            total = runner.tokens.numel() * runner.tokens.element_size()
            for store in list(runner.comp.values()) + list(runner.keys.values()):
                total += store.nbytes
            for v in runner.pend.values():
                total += sum(t.numel() * t.element_size() for t in v)
            win = runner.window
            total += win.vals.numel() * win.vals.element_size()
            total += win.scales.numel() * win.scales.element_size()
            trash_slot = win.bytes_per_slot(win.n_layers, win.width)
            self.assertEqual(total, m.kv_bytes_per_block(BS) * (pool.num_blocks + 1) + trash_slot)

            spec = m.host_tier_spec()
            names = [pt.name for pt in spec.spaces["blocks"]]
            for li in runner.comp:
                self.assertIn(f"comp[{li}].codes", names)
                self.assertIn(f"comp[{li}].scales", names)
            for li in runner.keys:
                self.assertIn(f"keys[{li}].codes", names)
                self.assertIn(f"keys[{li}].scales", names)
            self.assertEqual(spec.logical_gpu_blocks, pool.num_blocks)


@unittest.skipIf(torch is None, "torch not installed")
class BudgetRealConfig(unittest.TestCase):
    def test_real_v41_fp4_budget_and_spec(self):
        from tnd.kv_spec import FP4_E4M3, MXFP4
        from tnd.models.deepseek_v41_budget import kv_bytes_per_token, rank_budget, v41_cache_spec

        cfg = _real_cfg()
        bf = kv_bytes_per_token(cfg, 128, kv_fp4=False)
        fp = kv_bytes_per_token(cfg, 128, kv_fp4=True)
        self.assertEqual(bf["compressed"], 2560.0)
        self.assertEqual(bf["index_keys"], 640.0)
        self.assertEqual(bf["total"] - bf["window"], 3304.0)
        self.assertEqual(bf["total"], 24424.0)

        self.assertEqual(fp["compressed"], 720.0)
        self.assertEqual(fp["index_keys"], 170.0)
        self.assertEqual(fp["compressed"] + fp["index_keys"], 890.0)
        non_win_fp = fp["total"] - fp["window"]
        self.assertEqual(non_win_fp, 994.0)
        self.assertLess(non_win_fp, 1000.0)
        self.assertEqual(fp["total"], 22114.0)

        spec = v41_cache_spec(cfg, kv_fp4=True)
        by_name = {lane.name: lane for lane in spec.lanes}
        for name, lane in by_name.items():
            if name.startswith("entries_r"):
                self.assertEqual(lane.format, FP4_E4M3)
            elif name.startswith("index_keys_r"):
                self.assertEqual(lane.format, MXFP4)

        b300_bytes = int(267.7 * (1 << 30))
        b_bf = rank_budget(cfg, world=8, usable_bytes=b300_bytes, window_planes=64, kv_fp4=False)
        b_fp = rank_budget(cfg, world=8, usable_bytes=b300_bytes, window_planes=64, kv_fp4=True)
        ratio = b_fp.kv_tokens / b_bf.kv_tokens
        self.assertGreater(ratio, 3.3)
        self.assertLess(ratio, 3.35)


if __name__ == "__main__":
    unittest.main()
