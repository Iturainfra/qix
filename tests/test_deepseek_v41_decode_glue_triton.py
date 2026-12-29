"""D2-rem and C3 of the V4.1 decode and chunk addressing glue
kernels (`tnd.kernels.v41_decode_glue_triton`) against their torch twins and the runner's
own addressing.

Named after the kernel module so ``preflight_runner.py`` runs these tests for it. The
shared helpers live in ``test_deepseek_v41_parity_fusions``.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from test_deepseek_v41_parity_fusions import (  # noqa: E402  (helpers only: no TestCase)
    BS, HAVE_TRITON, _INTERP, torch, triton)


@unittest.skipIf(torch is None, "torch not installed")
class D2C3DecodeGlue(unittest.TestCase):
    def test_flag_default_off(self):
        from tnd.config import v41_glue_fused_decision
        from tnd.kernels.v41_decode_glue_triton import glue_fused
        self.assertFalse(v41_glue_fused_decision({})[0])
        self.assertTrue(v41_glue_fused_decision({"TND_V41_GLUE_FUSED": "1"})[0])
        self.assertFalse(glue_fused(torch.empty(1), False))
        self.assertFalse(glue_fused(torch.empty(1), True))   # CPU: the torch chain

    def test_entry_flat_ids_torch_matches_runner(self):
        from test_deepseek_v41_model import _pair
        from tnd.kernels.v41_decode_glue_triton import build_entry_flat_ids_torch
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, _, _, eager = _pair()
        runner = V41PagedRunner(eager, num_blocks=32, block_size=BS)
        cases = [
            (torch.tensor([[5, -1, 2, 7], [3, 4, -1, 1]], dtype=torch.int32),
             torch.tensor([32, 0]), 32, 1, None),
            (torch.tensor([[9, 10]], dtype=torch.int32),
             torch.tensor([40]), 24, 2, 12),
            (torch.tensor([[6]], dtype=torch.int32),
             torch.tensor([10]), 16, 1, None),
            (torch.tensor([[0, 1, 2]], dtype=torch.int32),
             torch.tensor([5]), 0, 1, None),
        ]
        for bt, n_ent, width, ratio, pb in cases:
            per_blk = (BS // ratio) if pb is None else pb
            want_f = runner._index_flat_ids(bt, n_ent, width, ratio, per_blk)
            want_v = want_f >= 0
            got_f, got_v = build_entry_flat_ids_torch(
                bt, n_ent, width, ratio, BS, runner.trash_block, per_block=pb)
            self.assertTrue(torch.equal(got_f, want_f))
            self.assertTrue(torch.equal(got_v, want_v))

    def test_window_widx_torch_matches_inline_formula(self):
        from tnd.kernels.v41_decode_glue_triton import build_window_widx_torch
        for win in (8, 128, 300):
            starts = torch.tensor([-1, 0, 1, win - 1, win, 1000], dtype=torch.int64)
            B = starts.numel()
            n_win = (starts + 1).clamp(min=0, max=win).view(B, 1)
            j = torch.arange(win).view(1, win)
            base = (torch.arange(B) * win).view(B, 1)
            want = torch.where(j < n_win, base + (win - n_win) + j, torch.full_like(j, -1)).int()
            got = build_window_widx_torch(starts, win)
            self.assertTrue(torch.equal(got, want))

    @unittest.skipUnless(_INTERP, "requires TRITON_INTERPRET=1")
    def test_triton_interpret_glue_kernels(self):
        from tnd.kernels.v41_decode_glue_triton import (
            _BLOCK_K,
            _BLOCK_W,
            _build_entry_flat_ids_kernel,
            _build_window_widx_kernel,
            build_entry_flat_ids_torch,
            build_window_widx_torch,
        )
        bt = torch.tensor([[5, -1, 2, 7, 11, 13], [3, 4, 8, -1, 1, 9]], dtype=torch.int32)
        n_ent = torch.tensor([300, 17], dtype=torch.int64)
        width, ratio, bs, trash, pb = 300, 1, 64, 99, 64
        flat = torch.empty((2, width), dtype=torch.int64)
        valid = torch.empty((2, width), dtype=torch.bool)
        _build_entry_flat_ids_kernel[(2, triton.cdiv(width, _BLOCK_K))](
            bt, n_ent, flat, valid.view(torch.uint8),
            2, width, bt.shape[1], bs // ratio, pb, trash,
            bt.stride(0), n_ent.stride(0), flat.stride(0), valid.stride(0),
            BLOCK_K=_BLOCK_K, num_warps=4,
        )
        want_f, want_v = build_entry_flat_ids_torch(bt, n_ent, width, ratio, bs, trash, per_block=pb)
        self.assertTrue(torch.equal(flat, want_f))
        self.assertTrue(torch.equal(valid, want_v))

        starts = torch.tensor([-1, 0, 1, 299, 300, 1000], dtype=torch.int64)
        win = 300
        out = torch.empty((starts.numel(), win), dtype=torch.int32)
        _build_window_widx_kernel[(starts.numel(), triton.cdiv(win, _BLOCK_W))](
            starts, out, starts.numel(), win, starts.stride(0), out.stride(0),
            BLOCK_W=_BLOCK_W, num_warps=4,
        )
        self.assertTrue(torch.equal(out, build_window_widx_torch(starts, win)))

    @unittest.skipUnless(HAVE_TRITON and torch is not None and torch.cuda.is_available(),
                         "requires CUDA + Triton")
    def test_cuda_glue_wrappers_match_torch_twins(self):
        from tnd.kernels.v41_decode_glue_triton import (
            build_entry_flat_ids_torch,
            build_entry_flat_ids_triton,
            build_window_widx_torch,
            build_window_widx_triton,
        )
        bt = torch.tensor([[5, -1, 2, 7, 11, 13], [3, 4, 8, -1, 1, 9]], dtype=torch.int32, device="cuda")
        n_ent = torch.tensor([300, 17], dtype=torch.int64, device="cuda")
        f_cu, v_cu = build_entry_flat_ids_triton(bt, n_ent, 300, 1, 64, 99)
        f_ref, v_ref = build_entry_flat_ids_torch(bt.cpu(), n_ent.cpu(), 300, 1, 64, 99)
        self.assertTrue(torch.equal(f_cu.cpu(), f_ref))
        self.assertTrue(torch.equal(v_cu.cpu(), v_ref))
        starts = torch.tensor([-1, 0, 1, 299, 300, 1000], dtype=torch.int64, device="cuda")
        self.assertTrue(torch.equal(
            build_window_widx_triton(starts, 300).cpu(),
            build_window_widx_torch(starts.cpu(), 300),
        ))


if __name__ == "__main__":
    unittest.main()
