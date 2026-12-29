"""C1 of the one-pass mHC form at width 5,120
(`tnd.kernels.v4_mhc_fused`), its CPU twin, and its Triton forms under the interpreter.

Named after the kernel module so ``preflight_runner.py`` runs these tests for it. The
shared helpers live in ``test_deepseek_v41_parity_fusions``.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from test_deepseek_v41_parity_fusions import (  # noqa: E402  (helpers only: no TestCase)
    BS, HAVE_TRITON, _INTERP, _mhc_inputs, _ulp_frac, torch, triton)


@unittest.skipIf(torch is None, "torch not installed")
class C1MhcOnePass(unittest.TestCase):
    def test_flag_default_off_and_nsplit_leaves_4096_untouched(self):
        """The decision is off by default; the kernels read no environment: only the
        runner's explicit ``onepass=True`` (at width 5,120) takes 5 splits."""
        from test_deepseek_v41_model import _pair
        from tnd.config import v41_mhc_onepass_decision
        from tnd.kernels.v4_mhc_fused import _resolve_onepass, nsplit_for
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        self.assertFalse(v41_mhc_onepass_decision({})[0])
        self.assertTrue(v41_mhc_onepass_decision({"TND_V41_MHC_ONEPASS": "1"})[0])
        with mock.patch.dict(os.environ, {"TND_V41_MHC_ONEPASS": "1"}):
            self.assertEqual(nsplit_for(5120), 10)
            self.assertEqual(nsplit_for(4096), 8)
            self.assertFalse(_resolve_onepass(5120, None))
            self.assertTrue(_resolve_onepass(5120, True))
            _, _, _, eager = _pair()
            r = V41PagedRunner(eager, num_blocks=4, block_size=BS)
        self.assertTrue(r._mhc_onepass)
        self.assertIsNone(r._mhc_step().onepass)        # the tiny model is not 5,120 wide
        r.cfg = dataclasses.replace(r.cfg, dim=5120)
        self.assertTrue(r._mhc_step().onepass)

    def test_torch_twin_onepass_matches_default(self):
        from tnd.kernels.v4_mhc_fused import hc_step_chained_torch
        for D, batches in ((160, (1, 4, 33)), (5120, (1, 4, 65))):
            for B in batches:
                x, res, post, comb, fn, sc, base, nw, pre_in = _mhc_inputs(B, D, seed=D + B)
                ref = hc_step_chained_torch(
                    x, res, post, comb, fn, sc, base, 4, 20, 1e-6, 1e-6, nw, pre_in,
                    block_m=16, block_k=32 if D == 160 else 64, onepass=False)
                got = hc_step_chained_torch(
                    x, res, post, comb, fn, sc, base, 4, 20, 1e-6, 1e-6, nw, pre_in,
                    block_m=16, block_k=32 if D == 160 else 64, onepass=True)
                self.assertTrue(torch.equal(got[0], ref[0]), f"stream D={D} B={B}")
                for idx in (1, 2, 3, 4):
                    self.assertTrue(torch.isfinite(got[idx]).all(), f"finite idx={idx} D={D} B={B}")
                    torch.testing.assert_close(got[idx], ref[idx], atol=2e-2, rtol=2e-2)

    def test_onepass_kernel_do_not_specialize_n_rows(self):
        if not HAVE_TRITON:
            self.skipTest("triton not installed")
        from tnd.kernels import v4_mhc_fused
        from tnd.kernels.v4_mhc_fused import _hc_reduce_norm_onepass_5_kernel
        dns = getattr(_hc_reduce_norm_onepass_5_kernel, "do_not_specialize", ())
        names = list(getattr(_hc_reduce_norm_onepass_5_kernel, "arg_names", ()))
        resolved = {names[i] if isinstance(i, int) else i for i in dns}
        if not resolved:
            resolved = {p.name for p in getattr(_hc_reduce_norm_onepass_5_kernel, "params", ())
                        if getattr(p, "do_not_specialize", False)}
        if not resolved and type(_hc_reduce_norm_onepass_5_kernel).__name__ == "InterpretedFunction":
            fn = getattr(_hc_reduce_norm_onepass_5_kernel, "fn", None)
            src_file = (inspect.getsourcefile(fn) if fn is not None else None) or v4_mhc_fused.__file__
            target_name = getattr(fn, "__name__", "_hc_reduce_norm_onepass_5_kernel")
            with open(src_file, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=src_file)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == target_name:
                    for dec in node.decorator_list:
                        if not isinstance(dec, ast.Call):
                            continue
                        target = dec.func
                        is_jit = ((isinstance(target, ast.Attribute) and target.attr == "jit")
                                  or (isinstance(target, ast.Name) and target.id == "jit"))
                        if not is_jit:
                            continue
                        for kw in dec.keywords:
                            if kw.arg == "do_not_specialize" and isinstance(
                                kw.value, (ast.List, ast.Tuple, ast.Set)
                            ):
                                resolved = set(ast.literal_eval(kw.value))
                                break
        self.assertIn("n_rows", resolved)
        self.assertIn("nsplit", resolved)

    @unittest.skipUnless(_INTERP, "requires TRITON_INTERPRET=1")
    def test_triton_interpret_row_and_onepass_forms(self):
        from tnd.kernels.v4_mhc_fused import (
            _hc_post_pre_kernel,
            _hc_reduce_norm_onepass_5_kernel,
            hc_step_chained_torch,
        )
        for D, B in ((160, 3), (5120, 2)):
            nsplit, bd = 5, D // 5
            x, res, post, comb, fn, sc, base, nw, pre_in = _mhc_inputs(B, D, seed=100 + D)
            res2 = res.reshape(B, 4, D).contiguous()
            x2 = x.reshape(B, D).contiguous()
            post2_in = post.reshape(B, 4).contiguous()
            comb2_in = comb.reshape(B, 4, 4).contiguous()
            pre_in2 = pre_in.reshape(B, 4).contiguous()

            for form in ("post_pre", "pre_only", "post_only"):
                do_post = form != "pre_only"
                do_pre = form != "post_only"
                stream = torch.empty_like(res2) if do_post else res2.contiguous()
                pmix = torch.empty(B, nsplit, 24, dtype=torch.float32)
                psq = torch.empty(B, nsplit, dtype=torch.float32)
                _hc_post_pre_kernel[(B, nsplit)](
                    x2 if do_post else stream, res2,
                    post2_in if do_post else stream, comb2_in if do_post else stream,
                    fn if do_pre else stream, stream,
                    pmix if do_pre else stream, psq if do_pre else stream,
                    B, D=D, HC=4, MIX=24, BLOCK_D=bd, SUB_D=min(bd, 512),
                    POST=do_post, PRE=do_pre, MIX_P2=32, num_warps=4,
                )
                ref = hc_step_chained_torch(
                    x if do_post else None, res, post, comb, fn if do_pre else None,
                    sc, base, 4, 20, 1e-6, 1e-6, nw, pre_in,
                    nsplit=nsplit, block_m=16, block_k=bd, block_dr=bd, onepass=True)
                if do_post:
                    self.assertLess(_ulp_frac(stream.reshape(res.shape), ref[0]), 1e-4, f"{form} D={D}")
                else:
                    self.assertTrue(torch.equal(stream.reshape(res.shape), ref[0]), f"{form} D={D}")
                if not do_pre:
                    continue
                out = torch.empty(B, D, dtype=torch.bfloat16)
                po = torch.empty(B, 4, dtype=torch.float32)
                co = torch.empty(B, 4, 4, dtype=torch.float32)
                pr = torch.empty(B, 4, dtype=torch.float32)
                _hc_reduce_norm_onepass_5_kernel[(B,)](
                    stream, pmix, psq, sc, base, nw, pre_in2, out, po, co, pr,
                    B, nsplit, D=D, HC=4, MIX=24, NSPLIT_P2=8, ITERS=20,
                    NORM_EPS=1e-6, HC_EPS=1e-6, MIX_P2=32, CHUNK=bd,
                    PRE_IN=True, num_warps=4,
                )
                ref_same = (
                    hc_step_chained_torch(
                        None, stream.reshape(res.shape), post, comb, fn,
                        sc, base, 4, 20, 1e-6, 1e-6, nw, pre_in,
                        nsplit=nsplit, block_m=16, block_k=bd, block_dr=bd, onepass=True)
                    if do_post else ref
                )
                torch.testing.assert_close(out.reshape(B, 1, D), ref[1], atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(po.reshape(B, 1, 4), ref_same[2], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(co.reshape(B, 1, 4, 4), ref_same[3], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(pr.reshape(B, 1, 4), ref_same[4], atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(_INTERP, "requires TRITON_INTERPRET=1")
    def test_triton_interpret_tiled_post_pre_with_onepass_reduce(self):
        from tnd.kernels.v4_mhc_fused import (
            _hc_post_pre_tiled_kernel,
            _hc_reduce_norm_onepass_5_kernel,
            hc_step_chained_torch,
        )
        B, D, nsplit, bd, bm, bk = 16, 160, 5, 32, 16, 32
        x, res, post, comb, fn, sc, base, nw, pre_in = _mhc_inputs(B, D, seed=7)
        res2 = res.reshape(B, 4, D).contiguous()
        stream = torch.empty_like(res2)
        pmix = torch.empty(B, nsplit, 24, dtype=torch.float32)
        psq = torch.empty(B, nsplit, dtype=torch.float32)
        _hc_post_pre_tiled_kernel[(triton.cdiv(B, bm), nsplit)](
            x.reshape(B, D).contiguous(), res2, post.reshape(B, 4).contiguous(),
            comb.reshape(B, 4, 4).contiguous(), fn, stream, pmix, psq, B, 1.0,
            D=D, HC=4, MIX=24, BLOCK_D=bd, POST=True, PRE=True, MIX_P2=32,
            BLOCK_M=bm, BLOCK_K=bk, DOT=0, num_warps=4,
        )
        out = torch.empty(B, D, dtype=torch.bfloat16)
        po = torch.empty(B, 4, dtype=torch.float32)
        co = torch.empty(B, 4, 4, dtype=torch.float32)
        pr = torch.empty(B, 4, dtype=torch.float32)
        _hc_reduce_norm_onepass_5_kernel[(B,)](
            stream, pmix, psq, sc, base, nw, pre_in.reshape(B, 4).contiguous(),
            out, po, co, pr, B, nsplit, D=D, HC=4, MIX=24, NSPLIT_P2=8,
            ITERS=20, NORM_EPS=1e-6, HC_EPS=1e-6, MIX_P2=32, CHUNK=bd,
            PRE_IN=True, num_warps=4,
        )
        ref = hc_step_chained_torch(
            x, res, post, comb, fn, sc, base, 4, 20, 1e-6, 1e-6, nw, pre_in,
            nsplit=nsplit, block_m=bm, block_k=bk, block_dr=bd, onepass=True)
        self.assertLess(_ulp_frac(stream.reshape(res.shape), ref[0]), 1e-4)
        ref_same = hc_step_chained_torch(
            None, stream.reshape(res.shape), post, comb, fn, sc, base, 4, 20, 1e-6, 1e-6, nw, pre_in,
            nsplit=nsplit, block_m=bm, block_k=bk, block_dr=bd, onepass=True)
        torch.testing.assert_close(out.reshape(B, 1, D), ref[1], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(po.reshape(B, 1, 4), ref_same[2], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(co.reshape(B, 1, 4, 4), ref_same[3], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pr.reshape(B, 1, 4), ref_same[4], atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(HAVE_TRITON and torch is not None and torch.cuda.is_available(),
                         "requires CUDA + Triton")
    def test_cuda_onepass_5120_matches_torch_twin(self):
        from tnd.kernels.v4_mhc_fused import hc_step_chained, hc_step_chained_torch
        for B in (1, 16, 65):
            x, res, post, comb, fn, sc, base, nw, pre_in = _mhc_inputs(B, 5120, seed=B, device="cuda")
            got = hc_step_chained(x, res, post, comb, fn, sc, base, 4, 20, 1e-6, 1e-6, nw,
                                  pre_in, onepass=True)
            ref = hc_step_chained_torch(x, res, post, comb, fn, sc, base, 4, 20, 1e-6, 1e-6, nw,
                                        pre_in, onepass=True)
            self.assertTrue(torch.equal(got[0], ref[0]))
            torch.testing.assert_close(got[1], ref[1], atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
