"""DeepSeek-V4.1-Flash DSpark draft module (D3).

Implements the checkpoint's ``mtp.*`` draft stages (3 stages on V4.1-Flash):
- ``DraftRing``: per-stage window K/V ring ``[stage, slot, win + gamma + 1, D]``
  with the same modulo addressing as ``V41WindowStore`` and the reference's
  ``window_kv_cache``.
- ``DSparkAttention``: ratio-0 sliding-window attention attending the ring's
  valid window slots plus all ``dspark_block_size`` draft block positions.
- ``DSparkMarkovHead``: sequential low-rank Markov logit bias (``dspark_markov_rank``).
- ``DSparkConfidenceHead``: per-draft fp32 confidence score from un-normed
  ``hc_pre`` hidden state concatenated with the Markov embedding.
- ``DSparkDraftStage``: one draft block (``mtp.0..N-1``) with replicated experts
  so drafting requires no EP all-to-all.
- ``DSparkDraftModel(nn.ModuleList)``: subclasses ``nn.ModuleList`` directly so
  parameter names are exactly ``mtp.0.*``, ``mtp.1.*``, ``mtp.2.*`` with zero
  extra wrapper prefix and no duplicate ``embed`` / ``head`` parameters.

Off in serving (`tnd.config.v41_dspark_decision`: no serving caller, and the fit check
does not count the stages); a library caller passes ``V41Model(load_dspark=True)``.
Matches ``tests/reference/deepseek_v41/model.py`` (``DSparkBlock`` /
``forward_spec``) line-by-line on CPU.

Part of DSpark D3.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.models.deepseek_v41 import LayerRole, V41Config
from tnd.models.deepseek_v41_layers import V41RMSNorm, rope

__all__ = [
    "DSparkAttention",
    "DSparkConfidenceHead",
    "DSparkDraftModel",
    "DSparkDraftStage",
    "DSparkMarkovHead",
    "DraftRing",
    "get_dspark_topk_idxs",
    "make_identity_pre_mix",
]


def _rope_tail(x: torch.Tensor, rd: int, freqs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    return torch.cat([x[..., :-rd], rope(x[..., -rd:], freqs, inverse)], dim=-1)


def _sample_token(
    logits: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Reference Gumbel-max sampling matching ``tests/reference/deepseek_v41/model.py:sample``."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    scaled = logits / max(float(temperature), 1e-5)
    probs = torch.softmax(scaled, dim=-1, dtype=torch.float32)
    exp = torch.empty_like(probs).exponential_(1.0, generator=generator)
    return probs.div_(exp).argmax(dim=-1)


def make_identity_pre_mix(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """Initial one-hot hyper-connection mix ``[B, S, hc_mult]`` fp32."""
    pre_mix = x.new_zeros(x.size(0), x.size(1), hc_mult, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


def get_dspark_topk_idxs(
    window_size: int,
    bsz: int,
    block_size: int,
    start_pos: int | torch.Tensor,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build attention index matrix ``[bsz, block_size, K]`` int32 for DSpark.

    For scalar ``start_pos > 0`` this emits the exact reference layout:
    ``[0 .. min(window_size, start_pos + 1) - 1, window_size .. window_size + block_size - 1]``.

    For a 1-D device tensor ``start_pos [bsz]`` (graph-capturable, zero host
    syncs), unfilled ring slots (``slot > start_pos[b]``) are filled with ``-1``.
    """
    if isinstance(start_pos, torch.Tensor):
        dev = start_pos.device if device is None else torch.device(device)
        win_cols = torch.arange(window_size, device=dev, dtype=torch.int64).unsqueeze(0)
        valid_win = win_cols <= start_pos.to(device=dev, dtype=torch.int64).unsqueeze(1)
        win_ids = torch.where(valid_win, win_cols, torch.full_like(win_cols, -1))
        blk_ids = (window_size + torch.arange(block_size, device=dev, dtype=torch.int64)).unsqueeze(0)
        blk_ids = blk_ids.expand(bsz, -1)
        return torch.cat([win_ids, blk_ids], dim=1).int().unsqueeze(1).expand(bsz, block_size, -1).contiguous()

    if start_pos <= 0:
        raise ValueError(f"get_dspark_topk_idxs requires start_pos > 0, got {start_pos}")
    dev = device
    matrix = torch.cat(
        [
            torch.arange(min(window_size, start_pos + 1), device=dev),
            window_size + torch.arange(block_size, device=dev),
        ]
    )
    return matrix.int().view(1, 1, -1).expand(bsz, block_size, -1).contiguous()


class DraftRing:
    """Per-stage window K/V ring ``[stage, slot, win + gamma + 1, head_dim]``.

    Slot addressing inside ``[0 .. win - 1]`` is modulo ``window_size`` (matching
    ``V41WindowStore`` and the reference ``window_kv_cache``). Positions
    ``[win .. win + gamma - 1]`` hold the active step's draft block K/V; slot
    ``win + gamma`` is reserved as a spare staging/trash column.
    """

    def __init__(
        self,
        n_stages: int,
        num_slots: int,
        window_size: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ):
        self.n_stages = int(n_stages)
        self.num_slots = int(num_slots)
        self.window_size = int(window_size)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.width = self.window_size + self.block_size + 1
        self.dtype = dtype
        self.data = torch.zeros(
            (self.n_stages, self.num_slots, self.width, self.head_dim),
            dtype=dtype,
            device=device,
        )

    @staticmethod
    def bytes_for(
        n_stages: int,
        num_slots: int,
        window_size: int,
        block_size: int,
        head_dim: int,
        dtype_bytes: int = 2,
    ) -> int:
        """Exact buffer footprint in bytes for ``[stage, slot, win + gamma + 1, D]``."""
        return int(n_stages) * int(num_slots) * (int(window_size) + int(block_size) + 1) * int(head_dim) * int(dtype_bytes)

    def bytes_total(self) -> int:
        return int(self.data.numel() * self.data.element_size())

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> "DraftRing":
        self.data = self.data.to(device=device, dtype=dtype)
        if dtype is not None:
            self.dtype = dtype
        return self

    def _slots(self, bsz: int, slot_ids: torch.Tensor | None) -> torch.Tensor:
        if slot_ids is None:
            return torch.arange(bsz, device=self.data.device, dtype=torch.int64)
        return slot_ids.to(device=self.data.device, dtype=torch.int64)

    def reset_slot(self, slot: int) -> None:
        self.data[:, int(slot)].zero_()

    def seed_prefill(self, stage: int, main_kv: torch.Tensor, slot_ids: torch.Tensor | None = None) -> None:
        """Seed circular window ``[0..win-1]`` from prefill ``main_kv [B, seqlen, D]``."""
        bsz, seqlen, _ = main_kv.shape
        win = self.window_size
        kv = main_kv.to(dtype=self.data.dtype)
        if slot_ids is None:
            dst = self.data[stage, :bsz]
            if seqlen <= win:
                dst[:, :seqlen] = kv
            else:
                cutoff = seqlen % win
                dst[:, cutoff:win], dst[:, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
            return
        slots = self._slots(bsz, slot_ids)
        if seqlen <= win:
            self.data[stage, slots, :seqlen] = kv
        else:
            cutoff = seqlen % win
            tail_a, tail_b = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
            self.data[stage, slots, cutoff:win] = tail_a
            self.data[stage, slots, :cutoff] = tail_b

    def write_step_main(
        self,
        stage: int,
        pos: int | torch.Tensor,
        main_kv: torch.Tensor,
        slot_ids: torch.Tensor | None = None,
    ) -> None:
        """Write one committed token's K/V ``[B, 1, D]`` (or ``[B, D]``) into the ring."""
        kv = main_kv.squeeze(1) if main_kv.ndim == 3 else main_kv
        kv = kv.to(dtype=self.data.dtype)
        bsz = kv.size(0)
        win = self.window_size
        if isinstance(pos, torch.Tensor):
            slots = self._slots(bsz, slot_ids)
            wpos = torch.remainder(pos.to(device=self.data.device, dtype=torch.int64), win)
            self.data[stage, slots, wpos] = kv
            return
        wpos = int(pos) % win
        if slot_ids is None:
            self.data[stage, :bsz, wpos] = kv
        else:
            slots = self._slots(bsz, slot_ids)
            self.data[stage, slots, wpos] = kv

    def write_block(
        self,
        stage: int,
        block_kv: torch.Tensor,
        slot_ids: torch.Tensor | None = None,
    ) -> None:
        """Write draft block K/V ``[B, block_size, D]`` into ``[win .. win + block_size - 1]``."""
        bsz, blk, _ = block_kv.shape
        win = self.window_size
        kv = block_kv.to(dtype=self.data.dtype)
        if slot_ids is None:
            self.data[stage, :bsz, win : win + blk] = kv
        else:
            slots = self._slots(bsz, slot_ids)
            self.data[stage, slots, win : win + blk] = kv

    def read_window_and_block(
        self,
        stage: int,
        bsz: int,
        block_size: int,
        slot_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``[B, win + block_size, D]`` combining ring window and draft block."""
        end = self.window_size + block_size
        if slot_ids is None:
            return self.data[stage, :bsz, :end]
        slots = self._slots(bsz, slot_ids)
        return self.data[stage, slots, :end]

    def window_view(self, stage: int, bsz: int, slot_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Return ``[B, win, D]`` view (or gathered copy when ``slot_ids`` is given)."""
        if slot_ids is None:
            return self.data[stage, :bsz, : self.window_size]
        slots = self._slots(bsz, slot_ids)
        return self.data[stage, slots, : self.window_size]


class DSparkAttention(nn.Module):
    """Ratio-0 sliding-window attention for a DSpark draft stage."""

    def __init__(self, cfg: V41Config, device=None, dense_fp8: bool = False):
        super().__init__()
        d, H, D = cfg.dim, cfg.n_heads, cfg.head_dim
        self.n_heads = H
        self.head_dim = D
        self.rd = cfg.rope_head_dim
        self.n_groups = cfg.o_groups
        self.o_lora_rank = cfg.o_lora_rank
        self.window_size = cfg.window_size
        self.softmax_scale = D ** -0.5
        bf = dict(bias=False, dtype=torch.bfloat16, device=device)
        if dense_fp8:
            from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
            from tnd.models.deepseek_v41_layers import FP8_BLOCK
            lin = lambda i, o: Fp8BlockLinear(i, o, block=FP8_BLOCK, device=device)
        else:
            lin = lambda i, o: nn.Linear(i, o, **bf)
        self.attn_sink = nn.Parameter(torch.zeros(H, device=device))
        self.wq_a = lin(d, cfg.q_lora_rank)
        self.q_norm = V41RMSNorm(cfg.q_lora_rank, cfg.norm_eps, device=device)
        self.wq_b = lin(cfg.q_lora_rank, H * D)
        self.wkv = lin(d, D)
        self.kv_norm = V41RMSNorm(D, cfg.norm_eps, device=device)
        self.wo_a = nn.Linear(H * D // cfg.o_groups, cfg.o_groups * cfg.o_lora_rank, **bf)
        self.wo_b = lin(cfg.o_groups * cfg.o_lora_rank, d)

    def _window_kv(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        kv = _rope_tail(self.kv_norm(self.wkv(x)), self.rd, freqs)
        return fp8_round_trip(kv, 32)

    def _attend(self, q: torch.Tensor, kv: torch.Tensor, idxs: torch.Tensor) -> torch.Tensor:
        if q.is_cuda:
            from tnd.models.deepseek_v41_model import _attend_cuda
            o = _attend_cuda(q, kv, idxs, self.attn_sink, self.softmax_scale)
            if o is not None:
                return o
        from tnd.kernels.v4_sparse_attn import sparse_attn
        return sparse_attn(q, kv, self.attn_sink, idxs.to(torch.int64), self.softmax_scale, check=False)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int | torch.Tensor,
        main_x: torch.Tensor,
        freqs_plain: torch.Tensor,
        ring: DraftRing,
        stage_idx: int,
        slot_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = main_x.size()
        is_tensor_pos = isinstance(start_pos, torch.Tensor)
        if is_tensor_pos:
            pos_i64 = start_pos.to(device=x.device, dtype=torch.int64)
            main_freqs_cis = freqs_plain[pos_i64].unsqueeze(1)  # [B, 1, rd/2]
        else:
            main_freqs_cis = freqs_plain[start_pos : start_pos + seqlen]

        main_kv = self._window_kv(main_x, main_freqs_cis)

        if not is_tensor_pos and start_pos == 0:
            ring.seed_prefill(stage_idx, main_kv, slot_ids=slot_ids)
            return x

        bsz, block_size, _ = x.size()
        if is_tensor_pos:
            offsets = torch.arange(seqlen, seqlen + block_size, device=x.device, dtype=torch.int64)
            block_freqs_cis = freqs_plain[pos_i64.unsqueeze(1) + offsets.unsqueeze(0)]  # [B, blk, rd/2]
        else:
            block_freqs_cis = freqs_plain[start_pos + seqlen : start_pos + seqlen + block_size]

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = _rope_tail(q, self.rd, block_freqs_cis)
        kv_block = self._window_kv(x, block_freqs_cis)

        ring.write_step_main(stage_idx, start_pos, main_kv, slot_ids=slot_ids)
        ring.write_block(stage_idx, kv_block, slot_ids=slot_ids)
        kv = ring.read_window_and_block(stage_idx, bsz, block_size, slot_ids=slot_ids)

        topk_idxs = get_dspark_topk_idxs(self.window_size, bsz, block_size, start_pos, device=x.device)
        o = self._attend(q, kv, topk_idxs)
        o = _rope_tail(o, self.rd, block_freqs_cis, inverse=True)

        o = o.view(bsz, block_size, self.n_groups, -1)
        wo_a = self.wo_a.weight.view(self.n_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        return self.wo_b(o.flatten(2))


class DSparkMarkovHead(nn.Module):
    """Sequential low-rank Markov bias head (checkpoint ``markov_head.*``)."""

    def __init__(self, vocab_size: int, markov_rank: int, device=None):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        self.embed = nn.Embedding(vocab_size, markov_rank, dtype=torch.bfloat16, device=device)
        self.head = nn.Module()
        # BF16 in the checkpoint, kept fp32 so logits come out fp32 directly
        # (matching reference ParallelHead and V41Model.head).
        self.head.weight = nn.Parameter(torch.zeros(vocab_size, markov_rank, dtype=torch.float32, device=device))

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(token_ids)
        logits = F.linear(emb.float(), self.head.weight)
        return logits, emb


class DSparkConfidenceHead(nn.Module):
    """Per-draft confidence projection (checkpoint ``confidence_head.proj``)."""

    def __init__(self, input_dim: int, device=None):
        super().__init__()
        # BF16 in checkpoint, kept fp32 for fp32 confidence logits.
        self.proj = nn.Linear(input_dim, 1, bias=False, dtype=torch.float32, device=device)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([hidden, markov_embed], dim=-1)
        return self.proj(cat.float()).squeeze(-1)


class DSparkDraftStage(nn.Module):
    """One DSpark draft block stored under ``mtp.<stage_id>.*``."""

    def __init__(
        self,
        cfg: V41Config,
        role: LayerRole,
        stage_id: int,
        *,
        device=None,
        stacked_experts: bool = False,
        dense_fp8: bool = False,
        replicated_experts: bool = True,
    ):
        super().__init__()
        if role.ratio != 0:
            raise ValueError(f"DSpark stage {stage_id} must have ratio 0, got {role.ratio}")
        from tnd.config import ep_shard_scope
        from tnd.models.deepseek_v4_moe import V4MoE

        self.role = role
        self.stage_id = int(stage_id)
        self.hc = cfg.hc_mult
        self.hc_mult = cfg.hc_mult
        self.iters = cfg.hc_sinkhorn_iters
        self.norm_eps = cfg.norm_eps
        self.hc_eps = cfg.hc_eps
        self.block_size = cfg.dspark_block_size
        self.noise_token_id = cfg.dspark_noise_token_id

        self.attn = DSparkAttention(cfg, device=device, dense_fp8=dense_fp8)
        n_exp = cfg.dspark_n_routed_experts or cfg.n_routed_experts
        n_act = cfg.dspark_n_activated_experts or cfg.n_activated_experts
        # Every EP rank holds all draft experts, so drafting needs no all-to-all: V4MoE sizes
        # its experts from `ep_expert_shard`, which answers (1, 0) inside this scope.
        ctx = ep_shard_scope(1, 0) if replicated_experts else contextlib.nullcontext()
        with ctx:
            self.ffn = V4MoE(
                role.layer,
                cfg.dim,
                cfg.moe_inter_dim,
                n_exp,
                n_act,
                cfg.vocab_size,
                num_hash_layers=0,
                n_shared_experts=cfg.n_shared_experts,
                score_func=cfg.score_func,
                route_scale=cfg.route_scale,
                swiglu_limit=cfg.swiglu_limit,
                dtype=torch.bfloat16,
                packed_experts=stacked_experts,
                stacked_experts=stacked_experts,
                dense_fp8=False,
            )
        self.attn_norm = V41RMSNorm(cfg.dim, cfg.norm_eps, device=device)
        self.ffn_norm = V41RMSNorm(cfg.dim, cfg.norm_eps, device=device)
        mix = (2 + cfg.hc_mult) * cfg.hc_mult
        f32 = dict(dtype=torch.float32, device=device)
        self.hc_attn_fn = nn.Parameter(torch.zeros(mix, cfg.hc_mult * cfg.dim, **f32))
        self.hc_ffn_fn = nn.Parameter(torch.zeros(mix, cfg.hc_mult * cfg.dim, **f32))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix, **f32))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix, **f32))
        self.hc_attn_scale = nn.Parameter(torch.zeros(3, **f32))
        self.hc_ffn_scale = nn.Parameter(torch.zeros(3, **f32))

        if stage_id == 0:
            if not cfg.dspark_target_layer_ids:
                raise ValueError("DSpark requires non-empty dspark_target_layer_ids")
            if dense_fp8:
                from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
                from tnd.models.deepseek_v41_layers import FP8_BLOCK
                self.main_proj = Fp8BlockLinear(
                    cfg.dim * len(cfg.dspark_target_layer_ids),
                    cfg.dim,
                    block=FP8_BLOCK,
                    device=device,
                )
            else:
                self.main_proj = nn.Linear(
                    cfg.dim * len(cfg.dspark_target_layer_ids),
                    cfg.dim,
                    bias=False,
                    dtype=torch.bfloat16,
                    device=device,
                )
            self.main_norm = V41RMSNorm(cfg.dim, cfg.norm_eps, device=device)

        if stage_id == cfg.n_mtp_layers - 1:
            self.norm = V41RMSNorm(cfg.dim, cfg.norm_eps, device=device)
            self.markov_head = DSparkMarkovHead(cfg.vocab_size, cfg.dspark_markov_rank, device=device)
            self.confidence_head = DSparkConfidenceHead(cfg.dim + cfg.dspark_markov_rank, device=device)

    def hc_mixes(self, x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor):
        from tnd.kernels.v4_sinkhorn import hc_split_sinkhorn_fused
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, fn) * rsqrt
        return hc_split_sinkhorn_fused(mixes, scale, base, self.hc, self.iters, self.hc_eps)

    @staticmethod
    def hc_pre(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(
            comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2
        )
        return y.type_as(x)

    def forward_embed(
        self,
        main_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        embed: nn.Embedding,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if main_hidden.ndim == 2:
            main_hidden = main_hidden.unsqueeze(1)
        if input_ids.ndim == 2:
            input_ids = input_ids[:, -1]
        in_dtype = torch.bfloat16 if getattr(self.main_proj.weight, "dtype", torch.bfloat16) == torch.uint8 else self.main_proj.weight.dtype
        main_x = self.main_norm(self.main_proj(main_hidden.to(in_dtype)))
        draft_input_ids = input_ids.new_full((input_ids.size(0), self.block_size), self.noise_token_id)
        draft_input_ids[:, 0] = input_ids
        x = embed(draft_input_ids)
        x = x.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        return x, main_x

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int | torch.Tensor,
        pre_mix: torch.Tensor,
        main_x: torch.Tensor,
        freqs_plain: torch.Tensor,
        ring: DraftRing,
        stage_idx: int,
        slot_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(start_pos, torch.Tensor) and start_pos == 0:
            self.attn(x, start_pos, main_x, freqs_plain, ring, stage_idx, slot_ids=slot_ids)
            return x, pre_mix
        residual = x
        a_pre, a_post, a_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        h = self.attn_norm(self.hc_pre(x, pre_mix))
        h = self.attn(h, start_pos, main_x, freqs_plain, ring, stage_idx, slot_ids=slot_ids)
        x = self.hc_post(h, residual, a_post, a_comb)

        residual = x
        f_pre, f_post, f_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        h = self.ffn(self.ffn_norm(self.hc_pre(x, a_pre)))
        x = self.hc_post(h, residual, f_post, f_comb)
        return x, f_pre

    def forward_head(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        input_ids: torch.Tensor,
        head: nn.Module,
        *,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
        return_probs: bool = False,
    ):
        if input_ids.ndim == 2:
            input_ids = input_ids[:, -1]
        # Reference DSparkBlock.forward_head passes un-normed hc_pre(x, pre_mix)
        # to confidence_head and normed self.norm(x) to head.
        x = self.hc_pre(x, pre_mix)
        logits = F.linear(self.norm(x).float(), head.weight)
        output_ids = input_ids.new_empty(input_ids.size(0), self.block_size + 1)
        output_ids[:, 0] = input_ids
        markov_embeds = []
        draft_probs = [] if return_probs else None
        for i in range(self.block_size):
            logits_bias, markov_embed = self.markov_head(output_ids[:, i])
            logits[:, i].add_(logits_bias)
            markov_embeds.append(markov_embed)
            tok = _sample_token(logits[:, i], temperature, generator=generator)
            output_ids[:, i + 1] = tok
            if return_probs:
                if temperature == 0:
                    q = F.one_hot(tok.long(), num_classes=logits.size(-1)).to(torch.bfloat16)
                else:
                    q = torch.softmax(logits[:, i] / max(float(temperature), 1e-5), dim=-1, dtype=torch.float32).to(torch.bfloat16)
                draft_probs.append(q)
        markov_embed = torch.stack(markov_embeds, dim=1)
        confidence = self.confidence_head(x, markov_embed)
        if return_probs:
            return output_ids, logits, confidence, torch.stack(draft_probs, dim=1)
        return output_ids, logits, confidence


class DSparkDraftModel(nn.ModuleList):
    """All DSpark draft stages (``mtp.0..n_mtp_layers-1``) as an ``nn.ModuleList``.

    Subclassing ``nn.ModuleList`` keeps checkpoint parameter names identical
    (``mtp.0.*``, ``mtp.1.*``, ``mtp.2.*``) with no extra wrapper namespace.
    ``DraftRing`` is stored outside ``_modules``/``_buffers`` so
    ``rank_weight_bytes`` counts weights only.
    """

    def __init__(
        self,
        cfg: V41Config,
        draft_roles: list[LayerRole],
        *,
        max_batch_size: int = 1,
        device=None,
        stacked_experts: bool = False,
        dense_fp8: bool = False,
        replicated_experts: bool = True,
        alloc_ring: bool = True,
    ):
        if not draft_roles:
            raise ValueError("DSparkDraftModel requires at least one draft layer role")
        if cfg.dspark_block_size <= 0:
            raise ValueError(f"DSparkDraftModel requires dspark_block_size > 0, got {cfg.dspark_block_size}")
        stages = [
            DSparkDraftStage(
                cfg,
                r,
                stage_id,
                device=device,
                stacked_experts=stacked_experts,
                dense_fp8=dense_fp8,
                replicated_experts=replicated_experts,
            )
            for stage_id, r in enumerate(draft_roles)
        ]
        super().__init__(stages)
        object.__setattr__(self, "cfg", cfg)
        object.__setattr__(self, "hc_mult", cfg.hc_mult)
        object.__setattr__(self, "block_size", cfg.dspark_block_size)
        object.__setattr__(self, "noise_token_id", cfg.dspark_noise_token_id)
        object.__setattr__(self, "target_layer_ids", cfg.dspark_target_layer_ids)
        object.__setattr__(self, "n_stages", len(stages))
        ring = (
            DraftRing(
                n_stages=len(stages),
                num_slots=max_batch_size,
                window_size=cfg.window_size,
                block_size=cfg.dspark_block_size,
                head_dim=cfg.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            if alloc_ring
            else None
        )
        object.__setattr__(self, "ring", ring)

    def reset_ring(self, max_batch_size: int | None = None, device=None) -> DraftRing:
        """Allocate or re-allocate the per-stage ``DraftRing``."""
        cfg = self.cfg
        slots = self.ring.num_slots if (max_batch_size is None and self.ring is not None) else int(max_batch_size or 1)
        dev = device if device is not None else (self[0].attn.attn_sink.device)
        ring = DraftRing(
            n_stages=len(self),
            num_slots=slots,
            window_size=cfg.window_size,
            block_size=cfg.dspark_block_size,
            head_dim=cfg.head_dim,
            dtype=torch.bfloat16,
            device=dev,
        )
        object.__setattr__(self, "ring", ring)
        return ring

    def seed_ring(
        self,
        input_ids: torch.Tensor,
        main_hidden: torch.Tensor,
        embed: nn.Embedding,
        freqs_plain: torch.Tensor,
        *,
        slot_ids: torch.Tensor | None = None,
        ring: DraftRing | None = None,
    ) -> None:
        """Seed all draft stages' window rings from prefill ``main_hidden``."""
        self.forward_spec(
            input_ids,
            main_hidden,
            start_pos=0,
            embed=embed,
            head=None,
            freqs_plain=freqs_plain,
            slot_ids=slot_ids,
            ring=ring,
        )

    @torch.inference_mode()
    def forward_spec(
        self,
        input_ids: torch.Tensor,
        main_hidden: torch.Tensor,
        start_pos: int | torch.Tensor = 0,
        *,
        embed: nn.Embedding,
        head: nn.Module | None,
        freqs_plain: torch.Tensor,
        slot_ids: torch.Tensor | None = None,
        ring: DraftRing | None = None,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
        return_probs: bool = False,
    ):
        """Run DSpark prefill ring seeding (``start_pos == 0``) or block drafting.

        Matches ``tests/reference/deepseek_v41/model.py:Transformer.forward_spec``:
        - When scalar ``start_pos == 0``, seeds every stage's ``DraftRing`` and
          returns ``None``.
        - Otherwise returns ``(output_ids, logits, confidence)`` where:
          ``output_ids`` is ``[B, block_size + 1]`` (column 0 is ``input_ids``),
          ``logits`` is ``[B, block_size, vocab]`` fp32 (with Markov bias added),
          ``confidence`` is ``[B, block_size]`` fp32.
        - With ``return_probs=True``, appends ``draft_probs`` ``[B, block_size, vocab]`` bf16.
        """
        active_ring = self.ring if ring is None else ring
        if active_ring is None:
            raise RuntimeError("DSparkDraftModel has no DraftRing; call reset_ring() or pass ring=")
        h, main_x = self[0].forward_embed(main_hidden, input_ids, embed)
        pre_mix = make_identity_pre_mix(h, self.hc_mult)
        for stage_idx, stage in enumerate(self):
            h, pre_mix = stage(
                h,
                start_pos,
                pre_mix,
                main_x,
                freqs_plain=freqs_plain,
                ring=active_ring,
                stage_idx=stage_idx,
                slot_ids=slot_ids,
            )
        if not isinstance(start_pos, torch.Tensor) and start_pos == 0:
            return None
        if head is None:
            raise ValueError("forward_spec requires `head` when start_pos > 0")
        return self[-1].forward_head(
            h,
            pre_mix,
            input_ids,
            head,
            temperature=temperature,
            generator=generator,
            return_probs=return_probs,
        )
