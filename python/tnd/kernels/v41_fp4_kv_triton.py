"""DeepSeek-V4.1 packed FP4 KV caches: ``FP4_E4M3`` compressed entries and ``MXFP4`` index keys.

Two storage codecs with graph-capturable Triton kernels and bit-exact PyTorch CPU twins:

* ``FP4_E4M3`` (group 16, compressed KV entries):
  - ``codes``: ``[N, D // 2]`` ``uint8`` (two E2M1 4-bit codes per byte, even lane in low nibble).
  - ``scales``: ``[N, D // 16]`` ``uint8`` (raw ``float8_e4m3fn`` scale byte per 16 values).
  - For ``D = 512``: ``256 + 32 = 288`` B/entry (vs 1,024 B bf16, 3.56x smaller).
  - Round-trips outputs of ``tnd.models.deepseek_v4_quant.fp4_act_quant_e4m3`` bit-exactly.

* ``MXFP4`` (group 32, index keys):
  - ``codes``: ``[N, D_idx // 2]`` ``uint8`` (two E2M1 4-bit codes per byte, even lane in low nibble).
  - ``scales``: ``[N, D_idx // 32]`` ``uint8`` (UE8M0 exponent byte ``e + 127`` per 32 values;
    byte ``0`` decodes to ``0.0``, matching ``deepseek_v4_quant.e8m0_to_scale``).
  - For ``D_idx = 128``: ``64 + 4 = 68`` B/entry (vs 256 B bf16, 3.76x smaller).
  - Round-trips outputs of ``tnd.models.deepseek_v4_quant.fp4_act_quant`` bit-exactly.

Design rules:
- Pure Triton arithmetic (zero inline PTX, zero ``libdevice`` calls under ``TRITON_INTERPRET=1``)
  so every kernel runs under Triton 3.4's CPU interpreter as well as sm_90/sm_100/sm_103.
- ``do_not_specialize`` on runtime row counts and strides so no compile fires mid-serving.
- ``tl.int64`` row offsets so multi-GB arenas never overflow ``int32``.
- Zero host syncs (no ``.item()``, ``.tolist()``, or bounds checks), safe for CUDA graph capture.
- Optional ``dst`` scatter on pack (negative rows skipped) and ``idx`` gather on unpack (``-1`` -> zeros).
"""
from __future__ import annotations

import os

import torch

from tnd.models.deepseek_v4_quant import E2M1_VALUES, FP4_MAX

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

__all__ = [
    "HAVE_TRITON",
    "FP4_E4M3_GROUP",
    "MXFP4_GROUP",
    "pack_fp4_e4m3_torch",
    "unpack_fp4_e4m3_torch",
    "pack_fp4_e4m3_triton",
    "unpack_fp4_e4m3_triton",
    "pack_mxfp4_keys_torch",
    "unpack_mxfp4_keys_torch",
    "pack_mxfp4_keys_triton",
    "unpack_mxfp4_keys_triton",
]

FP4_E4M3_GROUP = 16
MXFP4_GROUP = 32
_E4M3_MIN_AMAX = FP4_MAX * (2.0 ** -9)       # 6 * 2^-9  (exact in fp32)
_E4M3_MAX_AMAX = FP4_MAX * 448.0             # 6 * 448   (exact in fp32)
_MXFP4_MIN_AMAX = FP4_MAX * (2.0 ** -126)    # 6 * 2^-126

_INTERP = os.environ.get("TRITON_INTERPRET") == "1"

# Per-device lookup tables for the PyTorch twins (built once, no H2D copy per call).
_SIGNED_E2M1_CACHE: dict[torch.device, torch.Tensor] = {}
_MIDS_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_TIE_CODES = (0, 2, 2, 4, 4, 6, 6)


def _signed_e2m1_table(device: torch.device) -> torch.Tensor:
    tbl = _SIGNED_E2M1_CACHE.get(device)
    if tbl is None:
        pos = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
        tbl = torch.cat([pos, -pos])
        _SIGNED_E2M1_CACHE[device] = tbl
    return tbl


def _e2m1_mid_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pair = _MIDS_CACHE.get(device)
    if pair is None:
        mids = torch.tensor(_E2M1_MIDS, dtype=torch.float32, device=device)
        tie = torch.tensor(_E2M1_TIE_CODES, dtype=torch.long, device=device)
        pair = (mids, tie)
        _MIDS_CACHE[device] = pair
    return pair


def _check_width(width: int, group: int, name: str) -> None:
    if width <= 0 or width % group:
        raise ValueError(f"{name}: width {width} must be a positive multiple of {group}")


def _use_triton(x: torch.Tensor) -> bool:
    return HAVE_TRITON and (x.is_cuda or _INTERP)


def _pack_e2m1_torch(v: torch.Tensor) -> torch.Tensor:
    """Scaled fp32 tensor ``[..., G]`` -> packed ``uint8`` ``[..., G // 2]`` (low nibble first).

    Nearest E2M1 code with exact midpoint ties broken to the even code (0, 2, 4, 6).
    """
    vc = v.clamp(-FP4_MAX, FP4_MAX)
    mag = vc.abs()
    mids, tie = _e2m1_mid_tables(vc.device)
    code = torch.bucketize(mag, mids, right=True)
    left = torch.bucketize(mag, mids, right=False)
    on_mid = code != left
    code = torch.where(on_mid, tie[left.clamp(max=len(_E2M1_MIDS) - 1)], code).clamp(max=7)
    sign = torch.where((vc < 0.0) & (code != 0), 8, 0)
    full = (code | sign).to(torch.uint8)
    lo = full[..., 0::2]
    hi = full[..., 1::2]
    return lo | (hi << 4)


def _unpack_e2m1_torch(codes: torch.Tensor) -> torch.Tensor:
    """Packed ``uint8`` ``[..., G // 2]`` -> fp32 values ``[..., G]``."""
    b = codes.view(torch.uint8)
    table = _signed_e2m1_table(b.device)
    lo = table[(b & 0x0F).to(torch.long)]
    hi = table[((b >> 4) & 0x0F).to(torch.long)]
    return torch.stack([lo, hi], dim=-1).reshape(*b.shape[:-1], b.shape[-1] * 2)


def _validate_out(
    codes_out: torch.Tensor | None,
    scales_out: torch.Tensor | None,
    dst: torch.Tensor | None,
    n_rows: int,
    width: int,
    group: int,
    name: str,
) -> None:
    if (codes_out is None) != (scales_out is None):
        raise ValueError(f"{name}: pass both codes_out and scales_out, or neither")
    if dst is not None and codes_out is None:
        raise ValueError(f"{name}: dst scatter requires pre-allocated codes_out and scales_out")
    if codes_out is not None:
        if codes_out.dtype != torch.uint8 or scales_out.dtype != torch.uint8:
            raise ValueError(f"{name}: codes_out and scales_out must be uint8")
        if codes_out.dim() != 2 or scales_out.dim() != 2:
            raise ValueError(f"{name}: codes_out and scales_out must be 2-D")
        if codes_out.shape[1] != width // 2 or scales_out.shape[1] != width // group:
            raise ValueError(
                f"{name}: output widths ({codes_out.shape[1]}, {scales_out.shape[1]}) "
                f"do not match width {width} / group {group}"
            )
        if codes_out.shape[0] != scales_out.shape[0]:
            raise ValueError(f"{name}: codes_out and scales_out row counts disagree")
        if not codes_out.is_contiguous() or not scales_out.is_contiguous():
            raise ValueError(f"{name}: codes_out and scales_out must be contiguous")
        if dst is None and codes_out.shape[0] != n_rows:
            raise ValueError(f"{name}: expected {n_rows} output rows, got {codes_out.shape[0]}")
    if dst is not None and dst.reshape(-1).shape[0] != n_rows:
        raise ValueError(f"{name}: dst has {dst.reshape(-1).shape[0]} rows, expected {n_rows}")


def _validate_unpack_args(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group: int,
    name: str,
) -> tuple[int, int]:
    if codes.dim() != 2 or scales.dim() != 2:
        raise ValueError(f"{name}: codes and scales must be 2-D [M, ...]")
    width = codes.shape[1] * 2
    _check_width(width, group, name)
    if codes.shape[0] != scales.shape[0] or scales.shape[1] != width // group:
        raise ValueError(
            f"{name}: scales {tuple(scales.shape)} do not match codes {tuple(codes.shape)} "
            f"for group {group}"
        )
    if codes.dtype != torch.uint8:
        raise ValueError(f"{name}: codes must be uint8, got {codes.dtype}")
    return codes.shape[0], width


def _validate_out_dtype(out_dtype: torch.dtype, name: str) -> None:
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{name}: out_dtype must be bfloat16 or float32, got {out_dtype}")


def _pack_torch_common(
    x: torch.Tensor,
    group: int,
    is_e4m3: bool,
    codes_out: torch.Tensor | None,
    scales_out: torch.Tensor | None,
    dst: torch.Tensor | None,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = x.shape[-1]
    _check_width(width, group, name)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, width)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    n_rows = x2.shape[0]
    _validate_out(codes_out, scales_out, dst, n_rows, width, group, name)

    if n_rows == 0:
        if codes_out is not None:
            return codes_out, scales_out
        return (
            torch.empty((*lead, width // 2), dtype=torch.uint8, device=x.device),
            torch.empty((*lead, width // group), dtype=torch.uint8, device=x.device),
        )

    xf = x2.float().reshape(n_rows, width // group, group)
    if is_e4m3:
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=_E4M3_MIN_AMAX, max=_E4M3_MAX_AMAX)
        sc_f8 = (amax / FP4_MAX).to(torch.float8_e4m3fn)
        sc_u8 = sc_f8.view(torch.uint8).squeeze(-1)
        sc_f32 = sc_f8.float()
    else:
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=_MXFP4_MIN_AMAX)
        bits = amax.view(torch.int32)
        ex = ((bits >> 23) & 0xFF) - 127
        ex = torch.where((bits & 0x7FFFFF) <= 0x400000, ex - 2, ex - 1).clamp(-126, 127)
        sc_u8 = (ex + 127).to(torch.uint8).squeeze(-1)
        sc_f32 = ((ex + 127) << 23).view(torch.float32)

    packed = _pack_e2m1_torch(xf / sc_f32).reshape(n_rows, width // 2)
    if codes_out is None:
        return packed.reshape(*lead, width // 2), sc_u8.reshape(*lead, width // group)
    if dst is None:
        codes_out.copy_(packed)
        scales_out.copy_(sc_u8)
        return codes_out, scales_out
    if codes_out.device.type == "cuda":
        raise RuntimeError(f"{name}: scatter write on CUDA requires Triton")
    d = dst.reshape(-1).long()
    keep = d >= 0
    idx_k = d[keep]
    codes_out[idx_k] = packed[keep]
    scales_out[idx_k] = sc_u8[keep]
    return codes_out, scales_out


def _unpack_torch_common(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group: int,
    is_e4m3: bool,
    idx: torch.Tensor | None,
    out: torch.Tensor | None,
    out_dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    _validate_out_dtype(out_dtype, name)
    _, width = _validate_unpack_args(codes, scales, group, name)
    sc_u8 = scales.view(torch.uint8)
    if idx is None:
        idx_shape = (codes.shape[0],)
        c_sel = codes
        s_sel = sc_u8
        valid = None
    else:
        idx_shape = tuple(idx.shape)
        flat = idx.reshape(-1).long()
        if flat.numel() == 0:
            res = torch.empty((*idx_shape, width), dtype=out_dtype, device=codes.device)
            if out is not None:
                return out
            return res
        valid = flat >= 0
        safe = flat.clamp(min=0)
        c_sel = codes[safe]
        s_sel = sc_u8[safe]

    if c_sel.shape[0] == 0:
        res = torch.empty((*idx_shape, width), dtype=out_dtype, device=codes.device)
        if out is not None:
            return out
        return res

    vals = _unpack_e2m1_torch(c_sel).reshape(c_sel.shape[0], width // group, group)
    if is_e4m3:
        sc_f32 = s_sel.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    else:
        sb = s_sel.to(torch.int32)
        sc_f32 = torch.where(sb == 0, torch.zeros_like(sb, dtype=torch.float32), (sb << 23).view(torch.float32))
        sc_f32 = sc_f32.unsqueeze(-1)

    res = (vals * sc_f32).reshape(c_sel.shape[0], width)
    if valid is not None:
        res = torch.where(valid.unsqueeze(-1), res, torch.zeros_like(res))
    res = res.to(out_dtype).reshape(*idx_shape, width)
    if out is not None:
        out.copy_(res)
        return out
    return res


def pack_fp4_e4m3_torch(
    x: torch.Tensor,
    codes_out: torch.Tensor | None = None,
    scales_out: torch.Tensor | None = None,
    dst: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch CPU twin for packing ``FP4_E4M3`` compressed KV rows (group 16)."""
    return _pack_torch_common(
        x, FP4_E4M3_GROUP, True, codes_out, scales_out, dst, "pack_fp4_e4m3"
    )


def unpack_fp4_e4m3_torch(
    codes: torch.Tensor,
    scales: torch.Tensor,
    idx: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """PyTorch CPU twin for unpacking / gather-unpacking ``FP4_E4M3`` rows (``-1`` -> zeros)."""
    return _unpack_torch_common(
        codes, scales, FP4_E4M3_GROUP, True, idx, out, out_dtype, "unpack_fp4_e4m3"
    )


def pack_mxfp4_keys_torch(
    x: torch.Tensor,
    codes_out: torch.Tensor | None = None,
    scales_out: torch.Tensor | None = None,
    dst: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch CPU twin for packing ``MXFP4`` index key rows (E8M0 scale per 32)."""
    return _pack_torch_common(
        x, MXFP4_GROUP, False, codes_out, scales_out, dst, "pack_mxfp4_keys"
    )


def unpack_mxfp4_keys_torch(
    codes: torch.Tensor,
    scales: torch.Tensor,
    idx: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """PyTorch CPU twin for unpacking / gather-unpacking ``MXFP4`` key rows (``-1`` -> zeros)."""
    return _unpack_torch_common(
        codes, scales, MXFP4_GROUP, False, idx, out, out_dtype, "unpack_mxfp4_keys"
    )


if HAVE_TRITON:

    @triton.jit
    def _div_rn(a, b, INTERP: tl.constexpr):
        if INTERP:
            return a / b
        return tl.math.div_rn(a, b)

    @triton.jit
    def _f32_to_e4m3_u8(x):
        """Non-negative fp32 -> float8_e4m3fn byte (uint8), RNE, saturated to 448.0.

        Used under ``TRITON_INTERPRET=1`` because Triton 3.4's CPU interpreter
        mis-encodes ``fp32 -> tl.float8e4nv`` (carries, ties-to-even, subnormals).
        """
        xc = tl.minimum(tl.maximum(x, 0.0), 448.0)
        bits = xc.to(tl.int32, bitcast=True)
        e_unb = ((bits >> 23) & 0xFF) - 127
        m23 = bits & 0x7FFFFF
        # Normal range (xc >= 2^-6): bias 7, 3 mantissa bits, carry on mant_r == 8.
        e_f8 = e_unb + 7
        mant = m23 >> 20
        rem = m23 & 0xFFFFF
        inc = (rem > 0x80000) | ((rem == 0x80000) & ((mant & 1) != 0))
        mant_r = mant + inc.to(tl.int32)
        carry = mant_r == 8
        mant_r = tl.where(carry, 0, mant_r)
        e_f8 = tl.where(carry, e_f8 + 1, e_f8)
        norm = tl.minimum((e_f8 << 3) | mant_r, 0x7E)
        # Subnormal range (0 <= xc < 2^-6): step is 2^-9; sub == 8 encodes 2^-6 == 0x08.
        scaled = xc * 512.0
        fl = scaled.to(tl.int32)
        frac = scaled - fl.to(tl.float32)
        inc_s = (frac > 0.5) | ((frac == 0.5) & ((fl & 1) != 0))
        sub = fl + inc_s.to(tl.int32)
        return tl.where(e_unb >= -6, norm, sub).to(tl.uint8)

    @triton.jit
    def _e4m3_u8_to_f32(b):
        """Finite float8_e4m3fn byte (int32, 0x00..0x7E or 0x80..0xFE) -> fp32."""
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        sub_v = mant.to(tl.float32) * 0.001953125
        norm_bits = ((exp + 120) << 23) | (mant << 20)
        norm_v = norm_bits.to(tl.float32, bitcast=True)
        val = tl.where(exp == 0, sub_v, norm_v)
        return tl.where((b & 0x80) != 0, -val, val)

    @triton.jit
    def _e2m1_code_from_scaled(v):
        """Scaled fp32 ``v`` -> 4-bit E2M1 code (int32, 0..15), ties to even code."""
        vc = tl.minimum(tl.maximum(v, -6.0), 6.0)
        mag = tl.abs(vc)
        code = tl.where(mag < 0.25, 0,
               tl.where(mag < 0.75, 1,
               tl.where(mag < 1.25, 2,
               tl.where(mag < 1.75, 3,
               tl.where(mag < 2.5, 4,
               tl.where(mag < 3.5, 5,
               tl.where(mag < 5.0, 6, 7)))))))
        code = tl.where(mag == 0.25, 0, code)
        code = tl.where(mag == 0.75, 2, code)
        code = tl.where(mag == 1.25, 2, code)
        code = tl.where(mag == 1.75, 4, code)
        code = tl.where(mag == 2.5, 4, code)
        code = tl.where(mag == 3.5, 6, code)
        code = tl.where(mag == 5.0, 6, code)
        sign = tl.where((vc < 0.0) & (code != 0), 8, 0)
        return code | sign

    @triton.jit
    def _e2m1_val_from_code(c):
        """4-bit E2M1 code (int32, 0..15) -> fp32 magnitude and sign."""
        mc = c & 7
        val = tl.where(mc == 0, 0.0,
              tl.where(mc == 1, 0.5,
              tl.where(mc == 2, 1.0,
              tl.where(mc == 3, 1.5,
              tl.where(mc == 4, 2.0,
              tl.where(mc == 5, 3.0,
              tl.where(mc == 6, 4.0, 6.0)))))))
        return tl.where((c & 8) != 0, -val, val)

    @triton.jit(do_not_specialize=["N", "stride_xn", "stride_cn", "stride_sn", "stride_dn"])
    def _pack_fp4_e4m3_kernel(
        x_ptr, codes_ptr, scales_ptr, dst_ptr,
        N, stride_xn, stride_cn, stride_sn, stride_dn,
        D: tl.constexpr, GROUP: tl.constexpr, BLOCK_NG: tl.constexpr,
        HAS_DST: tl.constexpr, INTERP: tl.constexpr,
    ):
        n = tl.program_id(0)
        if n >= N:
            return
        if HAS_DST:
            dst_row = tl.load(dst_ptr + n.to(tl.int64) * stride_dn).to(tl.int64)
            active = dst_row >= 0
            if INTERP:
                dst_row = tl.where(active, dst_row, dst_row - dst_row)
            else:
                if dst_row < 0:
                    return
        else:
            active = True
            dst_row = n.to(tl.int64)

        HALF_G: tl.constexpr = GROUP // 2
        NG: tl.constexpr = D // GROUP
        g = tl.arange(0, BLOCK_NG)
        gm = g < NG
        gm_2d = tl.broadcast_to(gm[:, None], (BLOCK_NG, HALF_G))
        j = tl.arange(0, HALF_G)
        xb = x_ptr + n.to(tl.int64) * stride_xn
        col_lo = g[:, None] * GROUP + 2 * j[None, :]
        lo_x = tl.load(xb + col_lo, mask=gm_2d, other=0.0).to(tl.float32)
        hi_x = tl.load(xb + col_lo + 1, mask=gm_2d, other=0.0).to(tl.float32)

        amax = tl.max(tl.maximum(tl.abs(lo_x), tl.abs(hi_x)), axis=1)
        amax = tl.minimum(tl.maximum(amax, 6.0 * 0.001953125), 6.0 * 448.0)  # [6*2^-9, 6*448]
        six = tl.full(amax.shape, 6.0, tl.float32)
        if INTERP:
            sc_byte = _f32_to_e4m3_u8(_div_rn(amax, six, INTERP))
            sc_f32 = _e4m3_u8_to_f32(sc_byte.to(tl.int32))
        else:
            sc_f8 = _div_rn(amax, six, INTERP).to(tl.float8e4nv)
            sc_byte = sc_f8.to(tl.uint8, bitcast=True)
            sc_f32 = sc_f8.to(tl.float32)
        sc_2d = tl.broadcast_to(sc_f32[:, None], (BLOCK_NG, HALF_G))

        lo_c = _e2m1_code_from_scaled(_div_rn(lo_x, sc_2d, INTERP))
        hi_c = _e2m1_code_from_scaled(_div_rn(hi_x, sc_2d, INTERP))
        packed = (lo_c | (hi_c << 4)).to(tl.uint8)

        if HAS_DST and INTERP:
            tl.store(
                codes_ptr + dst_row * stride_cn + g[:, None] * HALF_G + j[None, :],
                packed, mask=gm_2d & active,
            )
            tl.store(scales_ptr + dst_row * stride_sn + g, sc_byte, mask=gm & active)
        else:
            tl.store(
                codes_ptr + dst_row * stride_cn + g[:, None] * HALF_G + j[None, :],
                packed, mask=gm_2d,
            )
            tl.store(scales_ptr + dst_row * stride_sn + g, sc_byte, mask=gm)

    @triton.jit(do_not_specialize=[
        "total_rows", "K", "stride_cn", "stride_sn",
        "stride_ib", "stride_ik", "stride_ob", "stride_ok",
    ])
    def _unpack_fp4_e4m3_kernel(
        codes_ptr, scales_ptr, idx_ptr, out_ptr,
        total_rows, K, stride_cn, stride_sn,
        stride_ib, stride_ik, stride_ob, stride_ok,
        D: tl.constexpr, GROUP: tl.constexpr, BLOCK_NG: tl.constexpr,
        HAS_IDX: tl.constexpr, OUT_FP32: tl.constexpr,
        INTERP: tl.constexpr = False,
    ):
        flat = tl.program_id(0)
        if flat >= total_rows:
            return
        b = flat // K
        k_pos = flat % K
        HALF_G: tl.constexpr = GROUP // 2
        NG: tl.constexpr = D // GROUP
        g = tl.arange(0, BLOCK_NG)
        gm = g < NG
        gm_2d = tl.broadcast_to(gm[:, None], (BLOCK_NG, HALF_G))
        j = tl.arange(0, HALF_G)
        if HAS_IDX:
            row = tl.load(
                idx_ptr + b.to(tl.int64) * stride_ib + k_pos.to(tl.int64) * stride_ik
            ).to(tl.int64)
            valid = row >= 0
            safe_row = tl.where(valid, row, row - row)
            byte = tl.load(
                codes_ptr + safe_row * stride_cn + g[:, None] * HALF_G + j[None, :],
                mask=gm_2d & valid, other=0,
            ).to(tl.int32)
            sc_u8 = tl.load(scales_ptr + safe_row * stride_sn + g, mask=gm & valid, other=0)
        else:
            safe_row = flat.to(tl.int64)
            byte = tl.load(
                codes_ptr + safe_row * stride_cn + g[:, None] * HALF_G + j[None, :],
                mask=gm_2d, other=0,
            ).to(tl.int32)
            sc_u8 = tl.load(scales_ptr + safe_row * stride_sn + g, mask=gm, other=0)

        if INTERP:
            sc_f32 = _e4m3_u8_to_f32(sc_u8.to(tl.int32))[:, None]
        else:
            sc_f32 = sc_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)[:, None]
        lo_v = _e2m1_val_from_code(byte & 0x0F) * sc_f32
        hi_v = _e2m1_val_from_code((byte >> 4) & 0x0F) * sc_f32
        if HAS_IDX:
            lo_v = tl.where(valid, lo_v, 0.0)
            hi_v = tl.where(valid, hi_v, 0.0)
        ob = out_ptr + b.to(tl.int64) * stride_ob + k_pos.to(tl.int64) * stride_ok
        col_lo = g[:, None] * GROUP + 2 * j[None, :]
        if OUT_FP32:
            tl.store(ob + col_lo, lo_v.to(tl.float32), mask=gm_2d)
            tl.store(ob + col_lo + 1, hi_v.to(tl.float32), mask=gm_2d)
        else:
            tl.store(ob + col_lo, lo_v.to(tl.bfloat16), mask=gm_2d)
            tl.store(ob + col_lo + 1, hi_v.to(tl.bfloat16), mask=gm_2d)

    @triton.jit(do_not_specialize=["N", "stride_xn", "stride_cn", "stride_sn", "stride_dn"])
    def _pack_mxfp4_keys_kernel(
        x_ptr, codes_ptr, scales_ptr, dst_ptr,
        N, stride_xn, stride_cn, stride_sn, stride_dn,
        D: tl.constexpr, GROUP: tl.constexpr, BLOCK_NG: tl.constexpr,
        HAS_DST: tl.constexpr, INTERP: tl.constexpr,
    ):
        n = tl.program_id(0)
        if n >= N:
            return
        if HAS_DST:
            dst_row = tl.load(dst_ptr + n.to(tl.int64) * stride_dn).to(tl.int64)
            active = dst_row >= 0
            if INTERP:
                dst_row = tl.where(active, dst_row, dst_row - dst_row)
            else:
                if dst_row < 0:
                    return
        else:
            active = True
            dst_row = n.to(tl.int64)

        HALF_G: tl.constexpr = GROUP // 2
        NG: tl.constexpr = D // GROUP
        g = tl.arange(0, BLOCK_NG)
        gm = g < NG
        gm_2d = tl.broadcast_to(gm[:, None], (BLOCK_NG, HALF_G))
        j = tl.arange(0, HALF_G)
        xb = x_ptr + n.to(tl.int64) * stride_xn
        col_lo = g[:, None] * GROUP + 2 * j[None, :]
        lo_x = tl.load(xb + col_lo, mask=gm_2d, other=0.0).to(tl.float32)
        hi_x = tl.load(xb + col_lo + 1, mask=gm_2d, other=0.0).to(tl.float32)

        amax = tl.max(tl.maximum(tl.abs(lo_x), tl.abs(hi_x)), axis=1)
        amax = tl.maximum(amax, 6.0 * 1.1754943508222875e-38)             # 6 * 2^-126
        bits = amax.to(tl.int32, bitcast=True)
        ex = ((bits >> 23) & 0xFF) - 127
        ex = tl.where((bits & 0x7FFFFF) <= 0x400000, ex - 2, ex - 1)
        ex = tl.minimum(tl.maximum(ex, -126), 127)
        sc_byte = (ex + 127).to(tl.uint8)
        sc_f32 = ((ex + 127) << 23).to(tl.float32, bitcast=True)
        sc_2d = tl.broadcast_to(sc_f32[:, None], (BLOCK_NG, HALF_G))

        lo_c = _e2m1_code_from_scaled(_div_rn(lo_x, sc_2d, INTERP))
        hi_c = _e2m1_code_from_scaled(_div_rn(hi_x, sc_2d, INTERP))
        packed = (lo_c | (hi_c << 4)).to(tl.uint8)

        if HAS_DST and INTERP:
            tl.store(
                codes_ptr + dst_row * stride_cn + g[:, None] * HALF_G + j[None, :],
                packed, mask=gm_2d & active,
            )
            tl.store(scales_ptr + dst_row * stride_sn + g, sc_byte, mask=gm & active)
        else:
            tl.store(
                codes_ptr + dst_row * stride_cn + g[:, None] * HALF_G + j[None, :],
                packed, mask=gm_2d,
            )
            tl.store(scales_ptr + dst_row * stride_sn + g, sc_byte, mask=gm)

    @triton.jit(do_not_specialize=[
        "total_rows", "K", "stride_cn", "stride_sn",
        "stride_ib", "stride_ik", "stride_ob", "stride_ok",
    ])
    def _unpack_mxfp4_keys_kernel(
        codes_ptr, scales_ptr, idx_ptr, out_ptr,
        total_rows, K, stride_cn, stride_sn,
        stride_ib, stride_ik, stride_ob, stride_ok,
        D: tl.constexpr, GROUP: tl.constexpr, BLOCK_NG: tl.constexpr,
        HAS_IDX: tl.constexpr, OUT_FP32: tl.constexpr,
    ):
        flat = tl.program_id(0)
        if flat >= total_rows:
            return
        b = flat // K
        k_pos = flat % K
        HALF_G: tl.constexpr = GROUP // 2
        NG: tl.constexpr = D // GROUP
        g = tl.arange(0, BLOCK_NG)
        gm = g < NG
        gm_2d = tl.broadcast_to(gm[:, None], (BLOCK_NG, HALF_G))
        j = tl.arange(0, HALF_G)
        if HAS_IDX:
            row = tl.load(
                idx_ptr + b.to(tl.int64) * stride_ib + k_pos.to(tl.int64) * stride_ik
            ).to(tl.int64)
            valid = row >= 0
            safe_row = tl.where(valid, row, row - row)
            byte = tl.load(
                codes_ptr + safe_row * stride_cn + g[:, None] * HALF_G + j[None, :],
                mask=gm_2d & valid, other=0,
            ).to(tl.int32)
            sc_u8 = tl.load(
                scales_ptr + safe_row * stride_sn + g, mask=gm & valid, other=0
            ).to(tl.int32)
        else:
            safe_row = flat.to(tl.int64)
            byte = tl.load(
                codes_ptr + safe_row * stride_cn + g[:, None] * HALF_G + j[None, :],
                mask=gm_2d, other=0,
            ).to(tl.int32)
            sc_u8 = tl.load(scales_ptr + safe_row * stride_sn + g, mask=gm, other=0).to(tl.int32)

        sc_f32 = tl.where(
            sc_u8 == 0, 0.0, (sc_u8 << 23).to(tl.float32, bitcast=True)
        )[:, None]
        lo_v = _e2m1_val_from_code(byte & 0x0F) * sc_f32
        hi_v = _e2m1_val_from_code((byte >> 4) & 0x0F) * sc_f32
        if HAS_IDX:
            lo_v = tl.where(valid, lo_v, 0.0)
            hi_v = tl.where(valid, hi_v, 0.0)
        ob = out_ptr + b.to(tl.int64) * stride_ob + k_pos.to(tl.int64) * stride_ok
        col_lo = g[:, None] * GROUP + 2 * j[None, :]
        if OUT_FP32:
            tl.store(ob + col_lo, lo_v.to(tl.float32), mask=gm_2d)
            tl.store(ob + col_lo + 1, hi_v.to(tl.float32), mask=gm_2d)
        else:
            tl.store(ob + col_lo, lo_v.to(tl.bfloat16), mask=gm_2d)
            tl.store(ob + col_lo + 1, hi_v.to(tl.bfloat16), mask=gm_2d)


def _num_warps_for(block_elems: int) -> int:
    # Small rows (tiny tests, D_idx=128) fit cleanly in 2-4 warps; D=512 uses 4.
    return 4 if block_elems >= 256 else 2


def _pack_triton_common(
    x: torch.Tensor,
    group: int,
    is_e4m3: bool,
    codes_out: torch.Tensor | None,
    scales_out: torch.Tensor | None,
    dst: torch.Tensor | None,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _use_triton(x):
        return _pack_torch_common(x, group, is_e4m3, codes_out, scales_out, dst, name)
    width = x.shape[-1]
    _check_width(width, group, name)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, width)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    n_rows = x2.shape[0]
    _validate_out(codes_out, scales_out, dst, n_rows, width, group, name)

    alloc = codes_out is None
    if alloc:
        codes_buf = torch.empty((n_rows, width // 2), dtype=torch.uint8, device=x.device)
        scales_buf = torch.empty((n_rows, width // group), dtype=torch.uint8, device=x.device)
    else:
        codes_buf, scales_buf = codes_out, scales_out

    if n_rows == 0:
        if alloc:
            return codes_buf.reshape(*lead, width // 2), scales_buf.reshape(*lead, width // group)
        return codes_buf, scales_buf

    if dst is not None:
        dst1 = dst.reshape(-1)
        if dst1.dtype not in (torch.int32, torch.int64):
            dst1 = dst1.long()
        stride_dn = dst1.stride(0)
        dst_arg = dst1
        has_dst = True
    else:
        dst_arg = codes_buf  # unused pointer
        stride_dn = 0
        has_dst = False

    block_ng = triton.next_power_of_2(width // group)
    kernel = _pack_fp4_e4m3_kernel if is_e4m3 else _pack_mxfp4_keys_kernel
    kernel[(n_rows,)](
        x2, codes_buf, scales_buf, dst_arg,
        n_rows, x2.stride(0), codes_buf.stride(0), scales_buf.stride(0), stride_dn,
        D=width, GROUP=group, BLOCK_NG=block_ng,
        HAS_DST=has_dst, INTERP=_INTERP,
        num_warps=_num_warps_for(block_ng * group),
    )
    if alloc:
        return codes_buf.reshape(*lead, width // 2), scales_buf.reshape(*lead, width // group)
    return codes_buf, scales_buf


def _unpack_triton_common(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group: int,
    is_e4m3: bool,
    idx: torch.Tensor | None,
    out: torch.Tensor | None,
    out_dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    if not _use_triton(codes):
        return _unpack_torch_common(codes, scales, group, is_e4m3, idx, out, out_dtype, name)
    _validate_out_dtype(out_dtype, name)
    n_rows, width = _validate_unpack_args(codes, scales, group, name)
    c2 = codes if codes.stride(-1) == 1 else codes.contiguous()
    s2 = scales.view(torch.uint8)
    s2 = s2 if s2.stride(-1) == 1 else s2.contiguous()

    if idx is None:
        idx_shape = (n_rows,)
        B, K = n_rows, 1
        total_rows = n_rows
        idx_arg = c2  # unused pointer
        stride_ib = stride_ik = 0
        has_idx = False
    else:
        idx_shape = tuple(idx.shape)
        total_rows = idx.numel()
        K = idx_shape[-1] if idx.dim() >= 1 else 1
        if total_rows > 0:
            idx2 = idx.reshape(-1, K)
            if idx2.dtype not in (torch.int32, torch.int64):
                idx2 = idx2.long()
            B = idx2.shape[0]
            stride_ib, stride_ik = idx2.stride(0), idx2.stride(1)
            idx_arg = idx2
        else:
            B = 0
            stride_ib = stride_ik = 0
            idx_arg = c2
        has_idx = True

    if out is None:
        out_buf = torch.empty((*idx_shape, width), dtype=out_dtype, device=codes.device)
    else:
        if tuple(out.shape) != (*idx_shape, width) or out.dtype != out_dtype:
            raise ValueError(
                f"{name}: out must be {(*idx_shape, width)} {out_dtype}, "
                f"got {tuple(out.shape)} {out.dtype}"
            )
        if not out.is_contiguous():
            raise ValueError(f"{name}: out must be contiguous")
        out_buf = out

    if total_rows == 0:
        return out_buf

    out2 = out_buf.view(B, K, width)
    block_ng = triton.next_power_of_2(width // group)
    kernel = _unpack_fp4_e4m3_kernel if is_e4m3 else _unpack_mxfp4_keys_kernel
    interp_kw = {"INTERP": _INTERP} if is_e4m3 else {}
    kernel[(total_rows,)](
        c2, s2, idx_arg, out2,
        total_rows, K, c2.stride(0), s2.stride(0),
        stride_ib, stride_ik, out2.stride(0), out2.stride(1),
        D=width, GROUP=group, BLOCK_NG=block_ng,
        HAS_IDX=has_idx, OUT_FP32=(out_dtype == torch.float32),
        num_warps=_num_warps_for(block_ng * group),
        **interp_kw,
    )
    return out_buf


def pack_fp4_e4m3_triton(
    x: torch.Tensor,
    codes_out: torch.Tensor | None = None,
    scales_out: torch.Tensor | None = None,
    dst: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[..., D]`` (rounded by ``fp4_act_quant_e4m3``) into ``FP4_E4M3`` bytes.

    Runs the Triton kernel on CUDA (and CPU when ``TRITON_INTERPRET=1``), otherwise
    falls back to ``pack_fp4_e4m3_torch``. Optional ``dst`` scatters rows in place
    (negative indices skipped, zero host sync).
    """
    return _pack_triton_common(
        x, FP4_E4M3_GROUP, True, codes_out, scales_out, dst, "pack_fp4_e4m3"
    )


def unpack_fp4_e4m3_triton(
    codes: torch.Tensor,
    scales: torch.Tensor,
    idx: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack or gather-unpack ``FP4_E4M3`` rows into ``[*idx.shape, D]`` (``-1`` -> zeros)."""
    return _unpack_triton_common(
        codes, scales, FP4_E4M3_GROUP, True, idx, out, out_dtype, "unpack_fp4_e4m3"
    )


def pack_mxfp4_keys_triton(
    x: torch.Tensor,
    codes_out: torch.Tensor | None = None,
    scales_out: torch.Tensor | None = None,
    dst: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[..., D_idx]`` (rounded by ``fp4_act_quant``) into ``MXFP4`` bytes.

    Runs the Triton kernel on CUDA (and CPU when ``TRITON_INTERPRET=1``), otherwise
    falls back to ``pack_mxfp4_keys_torch``. Optional ``dst`` scatters rows in place
    (negative indices skipped, zero host sync).
    """
    return _pack_triton_common(
        x, MXFP4_GROUP, False, codes_out, scales_out, dst, "pack_mxfp4_keys"
    )


def unpack_mxfp4_keys_triton(
    codes: torch.Tensor,
    scales: torch.Tensor,
    idx: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack or gather-unpack ``MXFP4`` key rows into ``[*idx.shape, D_idx]`` (``-1`` -> zeros)."""
    return _unpack_triton_common(
        codes, scales, MXFP4_GROUP, False, idx, out, out_dtype, "unpack_mxfp4_keys"
    )
