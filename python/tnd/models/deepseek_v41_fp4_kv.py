"""DeepSeek-V4.1 packed FP4 paged KV stores (opt-in behind ``TND_V41_KV_FP4=1``).

Replaces the bf16 ``comp[src]`` and ``keys[owner]`` tensors in ``V41PagedRunner`` with
packed 4-bit arenas backed by ``tnd.kernels.v41_fp4_kv_triton``:

* ``V41Fp4EntryStore`` (``FP4_E4M3``): E2M1 nibbles + one E4M3 scale byte per 16 values.
  At ``D = 512``: ``256 + 32 = 288`` B/entry vs 1,024 B bf16 (3.56x smaller).
* ``V41Fp4IndexKeyStore`` (``MXFP4``): E2M1 nibbles + one UE8M0 scale byte per 32 values.
  At ``D_idx = 128``: ``64 + 4 = 68`` B/entry vs 256 B bf16 (3.76x smaller).

On DeepSeek-V4.1-Flash (ratio-1 layer 20 + three ratio-2 sources 2, 8, 14):
  compressed = 288 + 3 * 288 / 2 = 720 B/tok
  index_keys =  68 + 3 *  68 / 2 = 170 B/tok
  total      = 890 B/tok (matches the checkpoint model card).

Values entering both stores are already rounded by ``fp4_act_quant_e4m3`` (compressed KV)
and ``fp4_act_quant`` (index keys), so round-tripping through either store is lossless.
"""
from __future__ import annotations

import torch

from tnd.kernels.v41_fp4_kv_triton import (
    FP4_E4M3_GROUP,
    MXFP4_GROUP,
    pack_fp4_e4m3_triton,
    pack_mxfp4_keys_triton,
    unpack_fp4_e4m3_triton,
    unpack_mxfp4_keys_triton,
)
from tnd.kv_spec import FP4_E4M3, MXFP4
from tnd.models.deepseek_v41 import KV_FP4_ENV, kv_fp4_enabled

__all__ = [
    "KV_FP4_ENV",
    "V41Fp4EntryStore",
    "V41Fp4IndexKeyStore",
    "kv_fp4_enabled",
]


class _PackedFp4Store:
    """Block-indexed packed FP4 arena: ``codes [nb, per_block, D/2]`` and ``scales [nb, per_block, D/G]``."""

    format: str = ""
    group: int = 0
    _pack = staticmethod(pack_fp4_e4m3_triton)
    _unpack = staticmethod(unpack_fp4_e4m3_triton)

    def __init__(self, num_blocks: int, per_block: int, width: int, device=None):
        if width <= 0 or width % self.group:
            raise ValueError(
                f"{type(self).__name__}: width {width} must be a positive multiple of {self.group}"
            )
        if num_blocks < 0 or per_block < 0:
            raise ValueError(
                f"{type(self).__name__}: num_blocks ({num_blocks}) and per_block ({per_block}) "
                "must be non-negative"
            )
        self.num_blocks = int(num_blocks)
        self.per_block = int(per_block)
        self.width = int(width)
        self.dtype = torch.bfloat16
        self.shape = (self.num_blocks, self.per_block, self.width)
        self.codes = torch.zeros(
            self.num_blocks, self.per_block, self.width // 2, dtype=torch.uint8, device=device
        )
        self.scales = torch.zeros(
            self.num_blocks, self.per_block, self.width // self.group,
            dtype=torch.uint8, device=device,
        )

    @property
    def device(self) -> torch.device:
        return self.codes.device

    @property
    def bytes_per_entry(self) -> int:
        return self.width // 2 + self.width // self.group

    @classmethod
    def entry_bytes(cls, width: int) -> int:
        if width <= 0 or width % cls.group:
            raise ValueError(f"{cls.__name__}: width {width} is not a multiple of {cls.group}")
        return width // 2 + width // cls.group

    @property
    def nbytes(self) -> int:
        return (
            self.codes.numel() * self.codes.element_size()
            + self.scales.numel() * self.scales.element_size()
        )

    @property
    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.codes, self.scales)

    def write_flat(self, dst: torch.Tensor, rows: torch.Tensor) -> None:
        """Pack and scatter ``rows [M, D]`` into flat arena rows ``dst [M]`` (``< 0`` skipped)."""
        flat_dst = dst.reshape(-1)
        if flat_dst.numel() == 0:
            return
        rows_2d = rows.reshape(-1, self.width)
        self._pack(
            rows_2d,
            codes_out=self.codes.view(-1, self.width // 2),
            scales_out=self.scales.view(-1, self.width // self.group),
            dst=flat_dst,
        )

    def gather_flat(self, flat_ids: torch.Tensor) -> torch.Tensor:
        """Gather-unpack flat arena ids ``[..., K]`` into ``[..., K, D]`` bf16 (``-1`` -> zeros)."""
        return self._unpack(
            self.codes.view(-1, self.width // 2),
            self.scales.view(-1, self.width // self.group),
            idx=flat_ids,
            out_dtype=torch.bfloat16,
        )

    def gather_rows(
        self, blk: torch.Tensor, off: torch.Tensor, keep: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Gather-unpack entries at ``(blk, off)`` into ``[*blk.shape, D]`` bf16 (``~keep`` -> zeros)."""
        flat = blk.long() * self.per_block + off.long()
        if keep is not None:
            k = keep.squeeze(-1) if keep.shape == (*blk.shape, 1) else keep.reshape(blk.shape)
            flat = torch.where(k, flat, torch.full_like(flat, -1))
        return self.gather_flat(flat)


class V41Fp4EntryStore(_PackedFp4Store):
    """Compressed KV arena in ``FP4_E4M3`` format (288 B/entry at ``D = 512``)."""

    format = FP4_E4M3
    group = FP4_E4M3_GROUP
    _pack = staticmethod(pack_fp4_e4m3_triton)
    _unpack = staticmethod(unpack_fp4_e4m3_triton)


class V41Fp4IndexKeyStore(_PackedFp4Store):
    """Index-key arena in ``MXFP4`` format (68 B/entry at ``D_idx = 128``)."""

    format = MXFP4
    group = MXFP4_GROUP
    _pack = staticmethod(pack_mxfp4_keys_triton)
    _unpack = staticmethod(unpack_mxfp4_keys_triton)
