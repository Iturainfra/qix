"""GPU per-row speculative acceptance (DSpark D4).

Pure device tensor ops — zero ``.item()``, ``.cpu()``, ``.tolist()``,
``.numpy()``, or ``torch.nonzero()`` host syncs inside the forward.

Supports:
- Greedy mode (``temperature == 0``): longest draft prefix matching
  ``argmax(target_logits)``.
- Sampled mode (``temperature > 0``): lossless rejection sampling (accept draft
  ``d_j`` while ``u < p_j(d_j) / q_j(d_j)``, else sample from
  ``norm(max(0, p_j - q_j))``), using deterministic ``_murmur_hash32(seed, pos)``
  uniforms from ``tnd.sampler`` for reproducible graph-capturable execution.
- Optional FlashInfer ``chain_speculative_sampling`` fast-path on CUDA when
  explicitly enabled (``use_flashinfer=True``, or
  `tnd.config.dspark_flashinfer_accept_decision`, read once per process) and
  available.
- Mixed batches combining greedy rows, sampled rows with distinct
  ``(temperature, top_p, top_k, min_p)``, and ``spec_k == 0`` plain-decode rows
  in the same step.
- On-device EOS truncation respecting per-row ``ignore_eos``, plus bonus /
  correction token emission.

Part of DSpark D4.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

from tnd.sampler import _U32, _murmur_hash32, row_filtered_probs

__all__ = [
    "SpecAcceptResult",
    "accept_speculative_batch",
    "flashinfer_accept_available",
]

_FI_DEFAULT: list = []     # [(on, reason)]: `dspark_flashinfer_accept_decision`, read once


def _flashinfer_default() -> bool:
    """The FlashInfer fast-path default when the caller passes no ``use_flashinfer``."""
    if not _FI_DEFAULT:
        from tnd.config import dspark_flashinfer_accept_decision
        on, why = dspark_flashinfer_accept_decision()
        logging.getLogger(__name__).info("DSpark FlashInfer chain accept: %s (%s)",
                                         "on" if on else "off", why)
        _FI_DEFAULT.append((on, why))
    return _FI_DEFAULT[0][0]


# Distinct domain tags passed as `col` to `_murmur_hash32` so accept/reject
# uniforms and residual/bonus categorical draws use independent RNG streams.
_TAG_ACCEPT = 0
_TAG_SAMPLE = 1


class SpecAcceptResult(NamedTuple):
    """On-device acceptance result for one speculative verify batch.

    Attributes:
        accepted_counts: ``[B] int32`` total tokens emitted per row (accepted
            drafts plus bonus/correction token, clamped at first EOS inclusive
            when ``ignore_eos`` is False). Always in ``[1, spec_k + 1]``.
        emitted_tokens: ``[B, gamma + 1] int64`` emitted token ids per row,
            left-aligned; unused tail positions are filled with ``-1``.
        accepted_drafts: ``[B] int32`` count of draft tokens accepted and
            emitted per row (excludes the bonus/correction token, and excludes
            any draft truncated past an earlier EOS token).
        hit_eos: ``[B] bool`` True iff an active emitted token matched
            ``eos_token_ids`` and ``ignore_eos`` was False for that row.
    """

    accepted_counts: torch.Tensor
    emitted_tokens: torch.Tensor
    accepted_drafts: torch.Tensor
    hit_eos: torch.Tensor


def flashinfer_accept_available() -> bool:
    """True when ``flashinfer.sampling.chain_speculative_sampling`` is importable."""
    try:
        from flashinfer.sampling import chain_speculative_sampling  # noqa: F401
        return True
    except Exception:
        return False


def _deterministic_uniform(
    seeds: torch.Tensor,
    positions: torch.Tensor,
    tag: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate independent midpoint-centered ``float64`` uniforms strictly in ``(0, 1)``.

    Args:
        seeds: ``[N] int64`` per-element seed.
        positions: ``[N] int64`` per-element position.
        tag: integer domain selector passed as the column index to ``_murmur_hash32``.

    Returns:
        ``[N] float64`` strictly in ``(0, 1)``.
    """
    col = torch.tensor([tag], device=device, dtype=torch.int64)
    h = _murmur_hash32(seeds.to(device=device, dtype=torch.int64),
                       positions.to(device=device, dtype=torch.int64),
                       col).squeeze(1)
    return (h.to(torch.float64) + 0.5) / float(_U32 + 1)


def _inverse_cdf_sample(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Sample categorical indices from ``probs [..., V]`` using uniforms ``u [...]``.

    Uses ``float64`` cumulative sum for precision across large vocabularies and
    guarantees zero-probability tokens are never selected (``cdf < u`` skips
    every zero-mass prefix and plateau).
    """
    vocab = probs.shape[-1]
    pf = probs.to(torch.float64)
    denom = pf.sum(dim=-1, keepdim=True)
    safe = torch.where(denom > 0, pf / torch.where(denom > 0, denom, torch.ones_like(denom)),
                       torch.full_like(pf, 1.0 / float(vocab)))
    cdf = torch.cumsum(safe, dim=-1)
    return (cdf < u.unsqueeze(-1)).sum(dim=-1).clamp_max(vocab - 1)


def _try_flashinfer_chain_accept(
    draft_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    seeds: torch.Tensor | None,
    uniform_samples: torch.Tensor,
    bonus_uniform: torch.Tensor,
    uniform_spec_k: int | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Optional CUDA fast-path via FlashInfer ``chain_speculative_sampling``.

    Only engages when ``draft_ids``/``target_probs`` are on CUDA, all rows in
    the call share the same ``spec_k == gamma`` tier (avoiding any host sync
    from per-tier ``.unique()``), and FlashInfer exposes the op.
    """
    if not target_probs.is_cuda or uniform_spec_k is None or uniform_spec_k <= 0:
        return None
    if uniform_spec_k != draft_ids.size(1):
        return None
    try:
        from flashinfer.sampling import chain_speculative_sampling
    except Exception:
        return None
    # Note: FlashInfer's signature expects draft_token_ids [B, gamma] int32,
    # draft_probs [B, gamma, V] fp32, target_probs [B, gamma+1, V] fp32,
    # uniform_samples [B, gamma] fp32. Wrap defensively if versions differ.
    try:
        kwargs = dict(
            draft_token_ids=draft_ids.to(torch.int32).contiguous(),
            draft_probs=draft_probs.to(torch.float32).contiguous(),
            target_probs=target_probs.to(torch.float32).contiguous(),
            uniform_samples=uniform_samples.to(torch.float32).contiguous(),
        )
        if seeds is not None:
            kwargs["seed"] = 0
        out = chain_speculative_sampling(**kwargs)
        # FlashInfer returns (output_token_ids, output_accepted_token_num, output_emitted_draft_token_num)
        output_tokens = out[0].to(torch.int64)
        emitted_count = out[1].to(torch.int32)
        del bonus_uniform
        return output_tokens, emitted_count
    except Exception:
        return None


@torch.inference_mode()
def accept_speculative_batch(
    draft_ids: torch.Tensor,
    draft_probs: torch.Tensor | None,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor | None = None,
    top_k: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    eos_token_ids: torch.Tensor | None = None,
    ignore_eos: torch.Tensor | None = None,
    spec_k: torch.Tensor | None = None,
    *,
    min_p: torch.Tensor | None = None,
    use_flashinfer: bool | None = None,
    uniform_spec_k: int | None = None,
) -> SpecAcceptResult:
    """Verify and accept a batch of speculative draft blocks entirely on-device.

    Args:
        draft_ids: ``[B, gamma]`` int64/int32 drafted token ids (dummy entries
            ignored where column ``j >= spec_k[b]``).
        draft_probs: ``[B, gamma, V]`` floating draft probabilities ``q`` for
            sampled rows (may be ``None`` when every row has ``temperature == 0``
            or ``spec_k == 0``).
        target_logits: ``[B, gamma + 1, V]`` target logits for verify positions
            ``0 .. gamma``.
        temperatures: ``[B]`` float32 per-row temperature (``0`` = greedy,
            ``> 0`` = lossless rejection sampling).
        top_p: optional ``[B]`` float32 nucleus threshold (default ``1.0``).
        top_k: optional ``[B]`` int64 top-k limit (default ``-1`` = disabled).
        seeds: optional ``[B]`` int64 per-row seed. When provided, all uniforms
            come from ``tnd.sampler._murmur_hash32(seed, pos)`` (deterministic,
            graph-capturable, independent of global RNG state).
        positions: optional ``[B]`` int64 starting token position of each row's
            first verify logit (default ``0``).
        eos_token_ids: optional 1-D tensor of EOS token ids to truncate on.
        ignore_eos: optional ``[B]`` bool tensor; True disables EOS truncation.
        spec_k: optional ``[B]`` int32/int64 active draft count per row in
            ``[0, gamma]`` (default all ``gamma``).
        min_p: optional ``[B]`` float32 relative nucleus filter (default ``0.0``).
        use_flashinfer: optional override for FlashInfer
            ``chain_speculative_sampling`` fast-path (default:
            `tnd.config.dspark_flashinfer_accept_decision`, read once).
        uniform_spec_k: optional host integer when the caller already knows
            every row shares ``spec_k == uniform_spec_k`` (enables the
            sync-free FlashInfer fast-path on CUDA).

    Returns:
        ``SpecAcceptResult(accepted_counts, emitted_tokens, accepted_drafts, hit_eos)``.
    """
    dev = target_logits.device
    B, G1, V = target_logits.shape
    gamma = G1 - 1
    if gamma < 0:
        raise ValueError(f"target_logits must have at least 1 position on dim 1, got {G1}")

    if B == 0:
        return SpecAcceptResult(
            accepted_counts=torch.empty((0,), dtype=torch.int32, device=dev),
            emitted_tokens=torch.empty((0, G1), dtype=torch.int64, device=dev),
            accepted_drafts=torch.empty((0,), dtype=torch.int32, device=dev),
            hit_eos=torch.empty((0,), dtype=torch.bool, device=dev),
        )

    draft_ids_i64 = draft_ids.to(device=dev, dtype=torch.int64)
    temps_f32 = temperatures.to(device=dev, dtype=torch.float32)
    is_greedy = temps_f32 == 0.0

    top_p_f32 = torch.ones(B, dtype=torch.float32, device=dev) if top_p is None else top_p.to(device=dev, dtype=torch.float32)
    top_k_i64 = torch.full((B,), -1, dtype=torch.int64, device=dev) if top_k is None else top_k.to(device=dev, dtype=torch.int64)
    min_p_f32 = torch.zeros(B, dtype=torch.float32, device=dev) if min_p is None else min_p.to(device=dev, dtype=torch.float32)
    ignore_eos_b = torch.zeros(B, dtype=torch.bool, device=dev) if ignore_eos is None else ignore_eos.to(device=dev, dtype=torch.bool)
    spec_k_i64 = (
        torch.full((B,), gamma, dtype=torch.int64, device=dev)
        if spec_k is None
        else spec_k.to(device=dev, dtype=torch.int64).clamp(min=0, max=gamma)
    )
    pos_i64 = torch.zeros(B, dtype=torch.int64, device=dev) if positions is None else positions.to(device=dev, dtype=torch.int64)

    # Sanitize target logits without any host sync (matches Sampler.sample).
    logits_f32 = torch.nan_to_num(target_logits.to(torch.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    target_argmax = logits_f32.argmax(dim=-1)  # [B, gamma + 1]

    # Filtered target probabilities p for all [B, gamma + 1, V] positions.
    # For greedy rows temperature==0 is unscaled by row_filtered_probs and their
    # output is overridden with target_argmax below, keeping zero host branches.
    flat_logits = logits_f32.reshape(B * G1, V)
    flat_probs = row_filtered_probs(
        flat_logits,
        temps_f32.repeat_interleave(G1),
        top_p_f32.repeat_interleave(G1),
        top_k_i64.repeat_interleave(G1),
        min_p_f32.repeat_interleave(G1),
    )
    target_probs = flat_probs.view(B, G1, V)

    # Deterministic uniforms for accept/reject and residual/bonus draws.
    if seeds is not None:
        seeds_i64 = seeds.to(device=dev, dtype=torch.int64)
        step_offsets = torch.arange(G1, device=dev, dtype=torch.int64).unsqueeze(0)  # [1, G1]
        pos_grid = (pos_i64.unsqueeze(1) + step_offsets).reshape(B * G1)
        seed_grid = seeds_i64.unsqueeze(1).expand(B, G1).reshape(B * G1)
        u_sample_all = _deterministic_uniform(seed_grid, pos_grid, _TAG_SAMPLE, dev).view(B, G1)
        if gamma > 0:
            pos_draft = (pos_i64.unsqueeze(1) + step_offsets[:, :gamma]).reshape(B * gamma)
            seed_draft = seeds_i64.unsqueeze(1).expand(B, gamma).reshape(B * gamma)
            u_accept = _deterministic_uniform(seed_draft, pos_draft, _TAG_ACCEPT, dev).view(B, gamma)
        else:
            u_accept = torch.empty((B, 0), dtype=torch.float64, device=dev)
    else:
        u_sample_all = torch.rand((B, G1), dtype=torch.float64, device=dev).clamp(1e-12, 1.0 - 1e-12)
        u_accept = torch.rand((B, gamma), dtype=torch.float64, device=dev).clamp(1e-12, 1.0 - 1e-12)

    fi_on = _flashinfer_default() if use_flashinfer is None else bool(use_flashinfer)
    fi_out = None
    if fi_on and draft_probs is not None and gamma > 0:
        fi_out = _try_flashinfer_chain_accept(
            draft_ids_i64,
            draft_probs,
            target_probs,
            seeds,
            u_accept,
            u_sample_all[:, gamma],
            uniform_spec_k,
        )

    if fi_out is not None:
        # Still honor greedy rows and EOS truncation purely on device.
        fi_tokens, fi_counts = fi_out
        fi_a = (fi_counts.to(torch.int64) - 1).clamp(min=0, max=gamma)
        # Reconstruct pure greedy fallback for any greedy rows in mixed batch.
        greedy_match = (draft_ids_i64 == target_argmax[:, :gamma]) & (
            torch.arange(gamma, device=dev, dtype=torch.int64).unsqueeze(0) < spec_k_i64.unsqueeze(1)
        )
        greedy_a = torch.cumprod(greedy_match.to(torch.int32), dim=1).sum(dim=1).to(torch.int64)
        a = torch.where(is_greedy, greedy_a, fi_a)
        col_g1 = torch.arange(G1, device=dev, dtype=torch.int64).unsqueeze(0)
        greedy_next = target_argmax.gather(1, greedy_a.unsqueeze(1)).squeeze(1)
        greedy_emitted = torch.where(
            col_g1 < greedy_a.unsqueeze(1),
            torch.cat([draft_ids_i64, torch.zeros((B, 1), dtype=torch.int64, device=dev)], dim=1),
            torch.where(col_g1 == greedy_a.unsqueeze(1), greedy_next.unsqueeze(1), torch.full((B, G1), -1, dtype=torch.int64, device=dev)),
        )
        sampled_emitted = torch.where(col_g1 < fi_counts.to(torch.int64).unsqueeze(1), fi_tokens, torch.full((B, G1), -1, dtype=torch.int64, device=dev))
        emitted = torch.where(is_greedy.unsqueeze(1), greedy_emitted, sampled_emitted)
    else:
        col_g1 = torch.arange(G1, device=dev, dtype=torch.int64).unsqueeze(0)  # [1, G1]
        if gamma > 0:
            col_g = col_g1[:, :gamma]  # [1, gamma]
            valid_draft = col_g < spec_k_i64.unsqueeze(1)  # [B, gamma]
            greedy_match = (draft_ids_i64 == target_argmax[:, :gamma]) & valid_draft

            if draft_probs is not None:
                q_f32 = torch.nan_to_num(draft_probs.to(device=dev, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
                q_sum = q_f32.sum(dim=-1, keepdim=True)
                q_norm = torch.where(q_sum > 0, q_f32 / torch.where(q_sum > 0, q_sum, torch.ones_like(q_sum)), q_f32)
                idx = draft_ids_i64.clamp(min=0, max=V - 1).unsqueeze(-1)
                p_d = target_probs[:, :gamma, :].gather(-1, idx).squeeze(-1).to(torch.float64)
                q_d = q_norm.gather(-1, idx).squeeze(-1).to(torch.float64)
                q_safe = torch.where(q_d > 0, q_d, torch.ones_like(q_d))
                accept_prob = torch.where(
                    q_d > 0,
                    (p_d / q_safe).clamp(0.0, 1.0),
                    torch.where(p_d > 0, torch.ones_like(p_d), torch.zeros_like(p_d)),
                )
                sampled_match = (u_accept < accept_prob) & valid_draft

                # Residual distribution norm(max(0, p - q)), falling back to p
                # only if rounding leaves zero residual mass.
                resid = (target_probs[:, :gamma, :].to(torch.float64) - q_norm.to(torch.float64)).clamp_min(0.0)
                resid_sum = resid.sum(dim=-1, keepdim=True)
                resid_safe = torch.where(
                    resid_sum > 0,
                    resid / torch.where(resid_sum > 0, resid_sum, torch.ones_like(resid_sum)),
                    target_probs[:, :gamma, :].to(torch.float64),
                )
                resid_sample = _inverse_cdf_sample(resid_safe, u_sample_all[:, :gamma])  # [B, gamma]
            else:
                sampled_match = torch.zeros((B, gamma), dtype=torch.bool, device=dev)
                resid_sample = _inverse_cdf_sample(target_probs[:, :gamma, :], u_sample_all[:, :gamma])

            accept_j = torch.where(is_greedy.unsqueeze(1), greedy_match, sampled_match)
            # Longest prefix of accepted drafts: cumprod stops at first False.
            prefix_ok = torch.cumprod(accept_j.to(torch.int32), dim=1)
            a = prefix_ok.sum(dim=1).to(torch.int64)  # [B] in [0, spec_k]

            # Sampled correction/bonus token: residual at rejected position `a < spec_k`,
            # or target p at bonus position `a == spec_k`.
            a_draft_clamped = a.clamp_max(gamma - 1).unsqueeze(1)
            resid_at_a = resid_sample.gather(1, a_draft_clamped).squeeze(1)
            bonus_sample = _inverse_cdf_sample(target_probs, u_sample_all)  # [B, gamma + 1]
            bonus_at_a = bonus_sample.gather(1, a.unsqueeze(1)).squeeze(1)
            sampled_next = torch.where(a < spec_k_i64, resid_at_a, bonus_at_a)
            greedy_next = target_argmax.gather(1, a.unsqueeze(1)).squeeze(1)
            next_tok = torch.where(is_greedy, greedy_next, sampled_next)

            drafts_padded = torch.cat([draft_ids_i64, torch.zeros((B, 1), dtype=torch.int64, device=dev)], dim=1)
            emitted = torch.where(
                col_g1 < a.unsqueeze(1),
                drafts_padded,
                torch.where(
                    col_g1 == a.unsqueeze(1),
                    next_tok.unsqueeze(1),
                    torch.full((B, G1), -1, dtype=torch.int64, device=dev),
                ),
            )
        else:
            a = torch.zeros(B, dtype=torch.int64, device=dev)
            bonus_sample = _inverse_cdf_sample(target_probs[:, :1, :], u_sample_all[:, :1]).squeeze(1)
            next_tok = torch.where(is_greedy, target_argmax[:, 0], bonus_sample)
            emitted = next_tok.unsqueeze(1)

    emitted_count = a + 1  # [B] int64 in [1, spec_k + 1]
    hit_eos = torch.zeros(B, dtype=torch.bool, device=dev)

    if eos_token_ids is not None and eos_token_ids.numel() > 0:
        eos_vec = eos_token_ids.to(device=dev, dtype=torch.int64).reshape(1, 1, -1)
        is_eos = (emitted.unsqueeze(-1) == eos_vec).any(dim=-1)  # [B, G1]
        active = (col_g1 < emitted_count.unsqueeze(1)) & (~ignore_eos_b.unsqueeze(1))
        active_eos = is_eos & active
        hit_eos = active_eos.any(dim=1)
        sentinel = torch.full((B, G1), G1, dtype=torch.int64, device=dev)
        first_eos = torch.where(active_eos, col_g1.expand(B, G1), sentinel).amin(dim=1)
        emitted_count = torch.where(hit_eos, (first_eos + 1).clamp_max(emitted_count), emitted_count)
        emitted = torch.where(col_g1 < emitted_count.unsqueeze(1), emitted, torch.full((B, G1), -1, dtype=torch.int64, device=dev))

    accepted_drafts = torch.minimum(a, emitted_count).to(torch.int32)
    return SpecAcceptResult(
        accepted_counts=emitted_count.to(torch.int32),
        emitted_tokens=emitted,
        accepted_drafts=accepted_drafts,
        hit_eos=hit_eos,
    )
