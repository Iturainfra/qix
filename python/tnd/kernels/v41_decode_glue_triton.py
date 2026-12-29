"""DeepSeek-V4.1 decode & chunk addressing glue kernels (D2-rem + C3).

Two small torch chains run on every decode/chunk step of `V41PagedRunner`:

* **Flat entry ids + valid mask** (`_index_flat_ids` + `ids >= 0`, `_gather_entries`
  addressing): `arange + expand + where + clamp + div + gather + where + mul + add + ge`
  (~10 launches) -> ONE launch (`build_entry_flat_ids_triton`), producing both
  `flat_ids [B, width]` int64 (-1 past a row's end) and `valid [B, width]` bool.
* **Window index list** (`_decode_attend_cuda`'s `widx`):
  `add + clamp + arange + arange + mul + sub + add + lt + full_like + where + to`
  (~11 launches) -> ONE launch (`build_window_widx_triton`), producing
  `widx [B, win]` int32 (-1 on empty leading slots).

Both kernels are graph-capturable (zero `.item()`, zero host sync, `do_not_specialize`
on per-step runtime scalar ints and strides so no compile fires mid-serving) and ship
bit-exact CPU twins (`build_entry_flat_ids_torch`, `build_window_widx_torch`).

The runner takes them when `tnd.config.v41_glue_fused_decision` is on (off until a GPU A/B
measures them; ``TND_V41_GLUE_FUSED=1`` is its A/B override), decided once per runner.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

__all__ = [
    "HAVE_TRITON",
    "build_entry_flat_ids_torch",
    "build_entry_flat_ids_triton",
    "build_window_widx_torch",
    "build_window_widx_triton",
    "glue_fused",
]

_BLOCK_K = 256
_BLOCK_W = 256


def glue_fused(x: torch.Tensor, on: bool) -> bool:
    """Whether `V41PagedRunner` takes the fused decode/chunk addressing glue kernels for
    tensors on ``x``'s device: ``on`` is the runner's decision
    (`tnd.config.v41_glue_fused_decision`), and the kernels need Triton and CUDA."""
    return on and HAVE_TRITON and x.is_cuda


def build_entry_flat_ids_torch(
    bt: torch.Tensor,
    n_ent: torch.Tensor,
    width: int,
    ratio: int,
    block_size: int,
    trash_block: int,
    per_block: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact CPU twin of `build_entry_flat_ids_triton`: matches
    ``V41PagedRunner._index_flat_ids`` and its ``ids >= 0`` mask.

    Returns ``(flat_ids [B, width] int64, valid [B, width] bool)``.
    """
    if block_size % ratio:
        raise ValueError(f"block_size {block_size} is not divisible by ratio {ratio}")
    per = block_size // ratio
    pb = per if per_block is None else int(per_block)
    B = int(n_ent.numel())
    width = int(width)
    if B == 0 or width == 0:
        return (torch.empty((B, width), dtype=torch.int64, device=bt.device),
                torch.empty((B, width), dtype=torch.bool, device=bt.device))
    if bt.shape[1] == 0:
        raise ValueError("block_table must have at least 1 column")
    e = torch.arange(width, device=bt.device).expand(B, width)
    in_range = e < n_ent.reshape(B, 1)
    e_masked = torch.where(in_range, e, torch.full_like(e, -1))
    e_clamped = e_masked.clamp(min=0)
    col = (e_clamped // per).clamp(max=bt.shape[1] - 1)
    blk = torch.gather(bt.long(), 1, col)
    blk = torch.where(in_range & (blk >= 0), blk, torch.full_like(blk, int(trash_block)))
    flat = torch.where(in_range, blk * pb + (e_clamped % per), torch.full_like(blk, -1))
    return flat, in_range


def build_window_widx_torch(starts: torch.Tensor, win: int) -> torch.Tensor:
    """Bit-exact CPU twin of `build_window_widx_triton`: matches
    ``V41PagedRunner._decode_attend_cuda``'s left-packed window index list.

    Returns ``widx [B, win] int32`` (-1 on empty leading slots).
    """
    B = int(starts.numel())
    win = int(win)
    if B == 0 or win == 0:
        return torch.empty((B, win), dtype=torch.int32, device=starts.device)
    n_win = (starts.reshape(B, 1).long() + 1).clamp(min=0, max=win)
    j = torch.arange(win, device=starts.device, dtype=torch.int64).view(1, win)
    base = (torch.arange(B, device=starts.device, dtype=torch.int64) * win).view(B, 1)
    return torch.where(j < n_win, base + (win - n_win) + j,
                       torch.full_like(j, -1)).to(torch.int32)


if HAVE_TRITON:

    @triton.jit(do_not_specialize=[
        "B", "width", "n_cols", "per", "per_block", "trash_block",
        "stride_bb", "stride_ne", "stride_fb", "stride_vb",
    ])
    def _build_entry_flat_ids_kernel(
        bt_ptr, n_ent_ptr, flat_ptr, valid_ptr,
        B, width, n_cols, per, per_block, trash_block,
        stride_bb, stride_ne, stride_fb, stride_vb,
        BLOCK_K: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1)
        if b >= B:
            return
        zero64 = tl.full([], 0, tl.int64)
        width64 = zero64 + width
        n_cols64 = zero64 + n_cols
        per64 = zero64 + per
        pb64 = zero64 + per_block
        trash64 = zero64 + trash_block
        j = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        m = j < width64
        ne = tl.load(n_ent_ptr + b * stride_ne).to(tl.int64)
        in_range = m & (j < ne)
        col = tl.minimum(j // per64, n_cols64 - 1)
        neg1_vec = tl.full([BLOCK_K], -1, tl.int64)
        blk = tl.load(bt_ptr + b * stride_bb + col, mask=in_range, other=-1).to(tl.int64)
        blk = tl.where(blk >= zero64, blk, trash64)
        off = j % per64
        flat = tl.where(j < ne, blk * pb64 + off, neg1_vec)
        tl.store(flat_ptr + b * stride_fb + j, flat, mask=m)
        tl.store(valid_ptr + b * stride_vb + j, (j < ne).to(tl.uint8), mask=m)

    @triton.jit(do_not_specialize=["B", "win", "stride_s", "stride_ob"])
    def _build_window_widx_kernel(
        starts_ptr, out_ptr,
        B, win, stride_s, stride_ob,
        BLOCK_W: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_w = tl.program_id(1)
        if b >= B:
            return
        zero64 = tl.full([], 0, tl.int64)
        win64 = zero64 + win
        j = (pid_w * BLOCK_W + tl.arange(0, BLOCK_W)).to(tl.int64)
        m = j < win64
        st = tl.load(starts_ptr + b * stride_s).to(tl.int64)
        n_win = tl.minimum(tl.maximum(st + 1, zero64), win64)
        neg1_vec = tl.full([BLOCK_W], -1, tl.int64)
        val = tl.where(j < n_win, b * win64 + (win64 - n_win) + j, neg1_vec)
        tl.store(out_ptr + b * stride_ob + j, val.to(tl.int32), mask=m)


def build_entry_flat_ids_triton(
    bt: torch.Tensor,
    n_ent: torch.Tensor,
    width: int,
    ratio: int,
    block_size: int,
    trash_block: int,
    per_block: int | None = None,
    *,
    flat_out: torch.Tensor | None = None,
    valid_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-launch flat entry address + valid mask builder. Off CUDA or without
    Triton, runs the bit-exact twin `build_entry_flat_ids_torch`."""
    if not (HAVE_TRITON and bt.is_cuda):
        return build_entry_flat_ids_torch(bt, n_ent, width, ratio, block_size,
                                          trash_block, per_block=per_block)
    if block_size % ratio:
        raise ValueError(f"block_size {block_size} is not divisible by ratio {ratio}")
    per = block_size // ratio
    pb = per if per_block is None else int(per_block)
    B = int(n_ent.numel())
    width = int(width)
    if bt.shape[1] == 0 and B and width:
        raise ValueError("block_table must have at least 1 column")
    bt2 = bt if bt.stride(-1) == 1 else bt.contiguous()
    ne = n_ent.reshape(B)
    flat = (torch.empty((B, width), dtype=torch.int64, device=bt.device)
            if flat_out is None else flat_out)
    valid = (torch.empty((B, width), dtype=torch.bool, device=bt.device)
             if valid_out is None else valid_out)
    if flat.shape != (B, width) or flat.dtype != torch.int64:
        raise ValueError(f"flat_out must be int64 ({B}, {width})")
    if valid.shape != (B, width) or valid.dtype != torch.bool:
        raise ValueError(f"valid_out must be bool ({B}, {width})")
    if B == 0 or width == 0:
        return flat, valid
    grid = (B, triton.cdiv(width, _BLOCK_K))
    _build_entry_flat_ids_kernel[grid](
        bt2, ne, flat, valid.view(torch.uint8),
        B, width, int(bt2.shape[1]), per, pb, int(trash_block),
        bt2.stride(0), ne.stride(0), flat.stride(0), valid.stride(0),
        BLOCK_K=_BLOCK_K, num_warps=4,
    )
    return flat, valid


def build_window_widx_triton(
    starts: torch.Tensor,
    win: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """One-launch decode window index list builder. Off CUDA or without Triton,
    runs the bit-exact twin `build_window_widx_torch`."""
    if not (HAVE_TRITON and starts.is_cuda):
        return build_window_widx_torch(starts, win)
    B = int(starts.numel())
    win = int(win)
    st = starts.reshape(B)
    res = (torch.empty((B, win), dtype=torch.int32, device=starts.device)
           if out is None else out)
    if res.shape != (B, win) or res.dtype != torch.int32:
        raise ValueError(f"out must be int32 ({B}, {win})")
    if B == 0 or win == 0:
        return res
    grid = (B, triton.cdiv(win, _BLOCK_W))
    _build_window_widx_kernel[grid](
        st, res, B, win, st.stride(0), res.stride(0),
        BLOCK_W=_BLOCK_W, num_warps=4,
    )
    return res
