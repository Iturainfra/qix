"""Configuration dataclasses for the paged attention engine."""

import contextlib
import contextvars
import functools
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Literal, Optional

logger = logging.getLogger(__name__)


_OVERLAP_DEFAULT = "1"
"""Default value of ``TND_OVERLAP_MODE``. L1-C dual-stream prefill/decode
overlap is the optimal config (v59: ~5.8× TTFT P50 collapse at the saturation
knee, ITL down ~16%, throughput-neutral, zero errors / no OOM) — so it is ON by
default. Set ``TND_OVERLAP_MODE=0`` to opt out (A/B benching, fallback). The
gates in ``GenerationModelRunner.__init__`` still fence it off when CUDA graphs
are disabled, MLA is active, or no FlashInfer prefill runner attached, so the
embedding / non-CUDA / graphs-off paths are unaffected even with the default
flipped on."""


def overlap_enabled() -> bool:
    """True when L1-C dual-stream overlap is requested (default ON).

    Single source of truth for reading ``TND_OVERLAP_MODE`` so the KV-pool
    auto-sizer (headroom reservation), the FlashInfer prefill workspace
    allocation in ``model_runner_base``, and the dispatch gate in
    ``model_runner`` all agree. Opt out with ``TND_OVERLAP_MODE=0``."""
    return os.environ.get("TND_OVERLAP_MODE", _OVERLAP_DEFAULT) in (
        "1", "true", "True",
    )


def set_mtp_env(environ=None) -> None:
    """Called where DeepSeek-V4 MTP is switched on (`tnd.serve`, `LLM`), before
    the runner is built: ask for the MTP block (``TND_V4_MTP=1`` unless set).

    It leaves ``TND_OVERLAP_MODE`` alone. That variable gates the runner's
    two-stream split of a mixed step, and a step with verify rows takes the
    split by the same rule as a step without them
    (`GenerationModelRunner._splits_mixed_step`)."""
    environ = os.environ if environ is None else environ
    environ.setdefault("TND_V4_MTP", "1")


#: The entries that can build DeepSeek-V4's MTP block (`mtp_under_ep_refusal`).
MTP_ENTRIES = ("serve", "llm")


def mtp_under_ep_refusal(entry: str, mtp_on: bool, ep_world: int, built: bool,
                         ragged_off: Optional[str] = None) -> Optional[str]:
    """Why this process must not serve with DeepSeek-V4's MTP block under expert
    parallelism with peers (EP world above 1), or None. Pure: the caller raises.

    Under EP the MTP block's experts are split across the ranks, so every MTP pass is one
    more exchange, and every rank must make it in the same step at the same width. Only
    the convoy's MTP step does that (`V4ForCausalLM._lockstep_mtp_step`, plan
    2026-12-03 MTP under EP, E3), and only with the assembler's pad mode on and the ragged
    forward on. The model runner asks this AFTER the EP ranks agreed ``built``,
    ``mtp_on`` and the ragged forward at load (`GenerationModelRunner._agree_ep_start`),
    so every rank gets the same answer and stops at the same point: a refusal never
    leaves a peer waiting in a collective. Refused:

    - ``entry == "llm"`` (`tnd.LLM`) with the block built: it runs no convoy, so its
      steps are not agreed between the ranks;
    - ``entry == "serve"`` with the block built by a bare ``TND_V4_MTP=1`` while
      ``--mtp-speculative`` resolved to off: nothing drafts and no pad mode is set, but the
      block's exchanges still run;
    - ``entry == "serve"`` with ``--mtp-speculative on`` and the ragged forward off
      (``ragged_off``, `deepseek_v4_runner.ragged_off_by`: ``TND_V4_RAGGED`` or
      ``TND_V4_FEED_FUSED`` not ``1``): a prompt-bearing MTP convoy step has no
      one-forward road then (the engineer's decision of 2026-12-03, "refuse at start").

    ``built``: the MTP block is in the model (`spec_active`); ``mtp_on``: the entry asked
    for MTP. A world of 1 has no peer, and a model without the block has nothing to
    refuse."""
    if entry not in MTP_ENTRIES:
        raise ValueError(f"mtp_under_ep_refusal: entry {entry!r} is not one of {MTP_ENTRIES}")
    if int(ep_world) <= 1 or not built:
        return None
    if entry == "llm":
        return (f"DeepSeek-V4 MTP under expert parallelism (EP world {int(ep_world)}) runs "
                "only through tnd-serve: the LLM API runs no EP convoy, so its steps are "
                "not agreed between the ranks and the MTP block's exchange would run at "
                "each rank's own rows. Serve it with tnd-serve --mtp-speculative on, or drop "
                "mtp_speculative here and unset TND_V4_MTP (DeepSeek-V4's MTP-block switch)")
    if not mtp_on:
        return ("TND_V4_MTP=1 builds DeepSeek-V4's MTP block (the variable belongs to "
                f"DeepSeek-V4's MTP) under expert parallelism (EP world {int(ep_world)}), but "
                "--mtp-speculative is not on: no pad mode is set and nothing drafts, while the "
                "block's exchanges still run in every step. Pass --mtp-speculative on, or "
                "unset TND_V4_MTP in every rank's environment")
    if ragged_off is not None:
        name = ragged_off.split("=", 1)[0]
        return (f"--mtp-speculative on under expert parallelism needs the ragged forward, "
                f"and {ragged_off} turns it off: every prompt-bearing MTP convoy step is one "
                "ragged forward per rank, and no other road keeps the ranks' exchanges equal. "
                f"Unset {name}, or drop --mtp-speculative")
    return None


_V41_SPEC_VERIFY_NO_CALLER = (
    "the ratio-2 compressor pend rollback (`V41ServeModel.commit_verify_accepted`) has no "
    "serving caller: after a partial accept the rejected draft tokens stay in the pending "
    "rows and the next tokens are wrong (tests/test_v41_verify_paged.py shows the divergence)")


def v41_spec_verify_decision() -> tuple[bool, str]:
    """``(on, reason)``: whether `V41ServeModel` accepts speculative verify rows (DSpark plan
    D2, PR #1417). Read once when the model is built, never per step.

    Always off in serving: the pend rollback has no serving caller. ``TND_V41_SPEC_VERIFY=1``
    is refused at start with ``ValueError`` rather than served wrong; ``0`` or unset keeps
    develop's refusal of verify rows. The verify forward itself is a library path
    (`V41PagedRunner.enable_spec_verify`) for the CPU oracle tests and
    ``benchmarks/bench_v41_spec_verify.py``. It flips to a measured rule once
    ``model_runner`` calls ``commit_verify_accepted`` after every accept and the per-row host
    reads (``.tolist()``, ``int()``) leave the step."""
    raw = os.environ.get("TND_V41_SPEC_VERIFY", "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"TND_V41_SPEC_VERIFY={raw!r}; expected '0' or '1'")
    if raw == "1":
        raise ValueError(f"TND_V41_SPEC_VERIFY=1 is refused: {_V41_SPEC_VERIFY_NO_CALLER}. "
                         "Unset it to serve DeepSeek-V4.1 without speculative verify rows")
    return False, f"off: {_V41_SPEC_VERIFY_NO_CALLER}"


def v41_dspark_decision() -> tuple[bool, str]:
    """``(on, reason)``: whether `V41Model` builds the DSpark draft stages (``mtp.*``) when
    the caller passes no ``load_dspark`` (DSpark plan D3, PR #1418). The serve loader
    (`load_v41_for_serving`) reads it once, before the fit check and before any weight.

    Off: no serving caller drafts with the stages, and the launcher's fit check
    (``serve._v41_rank_budget``) does not pass ``rank_budget(dspark=True)``, so their 8.56 GB
    per rank (V4.1-Flash at EP8, `rank_weight_bytes(dspark=True)`) would come out of the KV pool
    unpriced. ``TND_DSPARK=1`` is refused with ``ValueError``; a library caller passes
    ``load_dspark=True``."""
    raw = os.environ.get("TND_DSPARK", "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"TND_DSPARK={raw!r}; expected '0' or '1'")
    why = ("no serving caller drafts with DSpark, and the serve fit check does not count the "
           "draft stages' 8.56 GB per rank")
    if raw == "1":
        raise ValueError(f"TND_DSPARK=1 is refused: {why}. Unset it; a library caller passes "
                         "V41Model(load_dspark=True)")
    return False, f"off: {why}"


def dspark_flashinfer_accept_decision() -> tuple[bool, str]:
    """``(on, reason)``: whether `tnd.spec_accept.accept_speculative_batch` tries FlashInfer's
    ``chain_speculative_sampling`` when the caller passes no ``use_flashinfer`` (DSpark plan
    D4, PR #1418). Read once per process (`tnd.spec_accept`), never per step.

    ``TND_DSPARK_FLASHINFER_ACCEPT`` (``0``/``1``) is the explicit A/B override. Otherwise
    off: no serving caller runs the acceptance, and FlashInfer's chain accept against the
    torch road is UNMEASURED (a B200 A/B of accept ms per step would flip it)."""
    raw = os.environ.get("TND_DSPARK_FLASHINFER_ACCEPT", "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"TND_DSPARK_FLASHINFER_ACCEPT={raw!r}; expected '0' or '1'")
    if raw:
        return raw == "1", "TND_DSPARK_FLASHINFER_ACCEPT (explicit A/B override)"
    return False, ("off: no serving caller; FlashInfer chain accept against the torch road "
                   "is UNMEASURED")


_V41_SPEC_MAX_K_FLOOR_UNMEASURED = 5
"""Smallest draft length the pend shadow is sized for when the checkpoint's
``dspark_block_size`` is smaller (PR #1417). UNMEASURED: no acceptance-length
measurement on V4.1 sets it; a DSpark or n-gram acceptance histogram would."""


def v41_spec_max_k_decision(dspark_block_size: int) -> tuple[int, str]:
    """``(max_k, reason)``: the longest draft the V4.1 pend shadow is sized for when the caller
    gives no ``max_gamma`` (`V41PagedRunner.alloc_pend_shadow`). Read once per runner.

    ``TND_V41_SPEC_MAX_K`` (a non-negative integer) is the explicit A/B override. Otherwise the
    checkpoint's ``dspark_block_size``, at least ``_V41_SPEC_MAX_K_FLOOR_UNMEASURED``."""
    raw = os.environ.get("TND_V41_SPEC_MAX_K", "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError:
            raise ValueError(f"TND_V41_SPEC_MAX_K={raw!r}; expected a non-negative integer") from None
        if val < 0:
            raise ValueError(f"TND_V41_SPEC_MAX_K={val} must be non-negative")
        return val, "TND_V41_SPEC_MAX_K (explicit A/B override)"
    k = max(int(dspark_block_size or 0), _V41_SPEC_MAX_K_FLOOR_UNMEASURED)
    return k, (f"dspark_block_size {int(dspark_block_size or 0)}, at least "
               f"{_V41_SPEC_MAX_K_FLOOR_UNMEASURED} (UNMEASURED floor: an acceptance-length "
               f"histogram on V4.1 would set it)")


_OVERLAP_DECODE_PRIORITY_DEFAULT = "0"
"""Default value of ``TND_OVERLAP_DECODE_PRIORITY``. In the L1-C MIXED-step
overlap path the decode graph can replay on a dedicated CUDA stream at HIGH
priority (``priority=-1``) so its CTAs win SM arbitration at grid boundaries
while the concurrent side-stream prefill (default priority 0 — CUDA's lowest,
cannot be demoted further) backfills the idle capacity. The mechanism is kept
but **OFF by default**: the A100/Qwen2.5-1.5B A/B (continuous 500/500, v59
protocol, 2026-07-09) measured ITL and throughput flat (±1%) and TTFT p50
**+16% worse at the R=12 knee** — decode CTAs winning SM arbitration delays
prefill admission with no decode-side gain, because the shipped single-prefill
CUDA graph already interleaves without starving decode at default priority.
Set ``TND_OVERLAP_DECODE_PRIORITY=1`` to re-enable (the A/B lever). Inert unless
``TND_OVERLAP_MODE`` is also on — only ``_forward_overlap`` reads it. Retained
as an opt-in experiment for the L1-C P2 driver work: multi-prefill pressure may
change the contention regime and warrant a re-test."""


def overlap_decode_priority_enabled() -> bool:
    """True when the L1-C decode graph should replay on a dedicated
    high-priority CUDA stream (**default OFF**).

    Single source of truth for reading ``TND_OVERLAP_DECODE_PRIORITY`` so the
    overlap dispatch in ``model_runner`` reads it once. Default OFF: the
    2026-07-09 A100/Qwen2.5-1.5B A/B measured it neutral on ITL/throughput and
    +16% worse on TTFT p50 at the R=12 knee on the shipped single-prefill graph
    path. Opt in with ``TND_OVERLAP_DECODE_PRIORITY=1`` (kept as an A/B lever for
    P2-driver-era re-testing)."""
    return os.environ.get(
        "TND_OVERLAP_DECODE_PRIORITY", _OVERLAP_DECODE_PRIORITY_DEFAULT
    ) in ("1", "true", "True")


_EP_WORLD_SIZE_DEFAULT = "1"
"""Default value of ``TND_EP_WORLD_SIZE``. EP (expert parallelism) is OFF by
default: every rank holds all routed experts and the MoE path is byte-identical
to pre-EP. Set ``TND_EP_WORLD_SIZE=N`` (>1) together with ``TND_EP_RANK=r`` to
shard each MoE layer's experts across N ranks (EP Phase 0, the expert dispatcher)."""


_EP_RANK_DEFAULT = "0"
"""Default value of ``TND_EP_RANK`` — the rank this process plays in the EP
group. Meaningful only when ``TND_EP_WORLD_SIZE`` > 1."""


def ep_world_size() -> int:
    """Expert-parallel world size N from ``TND_EP_WORLD_SIZE`` (default 1 = off).

    Single source of truth so the model build (``DeepseekMoE`` expert shard),
    the loader (non-local expert-key skip), and the runner's dispatcher init
    all agree on the same N."""
    return int(os.environ.get("TND_EP_WORLD_SIZE", _EP_WORLD_SIZE_DEFAULT))


def ep_rank() -> int:
    """This process's rank in the EP group from ``TND_EP_RANK`` (default 0)."""
    return int(os.environ.get("TND_EP_RANK", _EP_RANK_DEFAULT))


_EP_SHARD_SCOPE: contextvars.ContextVar = contextvars.ContextVar(
    "tnd_ep_shard_scope", default=None)     # (world, rank) while `ep_shard_scope` is open


@contextlib.contextmanager
def ep_shard_scope(world: int, rank: int):
    """Inside the block `ep_expert_shard` answers for ``(world, rank)`` instead of the
    environment, in the calling thread only. For a module whose experts shard differently
    from the process: the DSpark draft stages hold every expert on every EP rank
    (`tnd.models.deepseek_v41_dspark`), ``ep_shard_scope(1, 0)``. ``os.environ`` is not
    written, so another thread and a child process still read the process's own shard."""
    token = _EP_SHARD_SCOPE.set((int(world), int(rank)))
    try:
        yield
    finally:
        _EP_SHARD_SCOPE.reset(token)


def ep_expert_shard(n_routed_experts: int) -> tuple[int, int, int]:
    """Resolve the EP expert shard ``(world, rank, n_local)`` for one MoE layer.

    Deduced purely from ``TND_EP_WORLD_SIZE`` / ``TND_EP_RANK`` (or an open
    `ep_shard_scope`) and the model's
    expert count (deduce, don't store); the global offset of the local shard is
    ``rank * n_local``. ``world=1`` (the default) yields
    ``(1, 0, n_routed_experts)`` — the full expert set, today's behavior.

    Aborts loudly on any misconfiguration — a partial shard never runs
    (``E % N != 0``), and neither does an out-of-range rank or world < 1.
    """
    scope = _EP_SHARD_SCOPE.get()
    world, rank = (ep_world_size(), ep_rank()) if scope is None else scope
    if world < 1:
        raise RuntimeError(
            f"TND_EP_WORLD_SIZE={world} is invalid: must be >= 1."
        )
    if not 0 <= rank < world:
        raise RuntimeError(
            f"TND_EP_RANK={rank} is invalid for TND_EP_WORLD_SIZE={world}: "
            f"rank must be in [0, {world})."
        )
    if n_routed_experts % world != 0:
        raise RuntimeError(
            f"EP expert shard requires n_routed_experts "
            f"({n_routed_experts}) divisible by TND_EP_WORLD_SIZE ({world}); "
            f"{n_routed_experts} % {world} = {n_routed_experts % world}. "
            "Refusing to run a partial expert shard."
        )
    return world, rank, n_routed_experts // world


_MLA_CHUNK_PREFILL_DEFAULT = "1"
"""Default value of ``TND_MLA_CHUNK_PREFILL``. When ``1``, the MLA prefill
path materializes K/V from the compressed latent in fixed-size chunks instead
of all at once, reducing peak activation memory for long-context prefills.
Decode stays fully absorbed.

DEFAULT FLIPPED ON 2026-08-23. It was OFF "until GPU parity-validated", and the
two tests that were supposed to validate it compared bf16 tensors against a
5e-3 ABSOLUTE tolerance -- tighter than one bf16 ulp at |x|>=1.28, so they could
never pass and the flag could never flip. Meanwhile the unchunked path is
`F.scaled_dot_product_attention` at qk head dim 192, which falls off the flash
backend onto math and materialises the whole [H,s,s] score matrix: run
32588335436 died on `Tried to allocate 160.62 GiB` for one 32.5k prompt, and
every MLA long-context row -- GLM-5.2, DeepSeek-V4-Pro, the whole family -- was
unmeasurable.

What the rewritten `tests/test_mla_chunk_prefill.py` establishes:
  * fp64 parity 9e-16 and fp32 parity 5e-7 against the unchunked path;
  * the answer is invariant to chunk size (1..256 agree to 1e-16 in fp64), a
    property no tolerance choice can fake;
  * in bf16 the chunked path is now EXACTLY as accurate as unchunked against an
    fp64 reference (7.7381e-3 both) -- it was 2.28x WORSE until the
    online-softmax accumulators were moved to fp32;
  * peak intermediate memory grows 2x per context doubling versus the unchunked
    path's 4x, measured with a TorchDispatchMode rather than asserted.

NOT ESTABLISHED: throughput. There is no GPU in the environment this was
validated in, so the server benchmark matrix has not been run and no claim is
made about tok/s either way. The default moves on the correctness argument
alone -- a path that OOMs above ~16k context is not a defensible default
whatever its speed -- and the ladder row says so. Set
``TND_MLA_CHUNK_PREFILL=0`` to restore the old path for an A/B."""


def mla_chunk_prefill() -> bool:
    """True when chunked MLA prefill absorption is requested (default OFF)."""
    return os.environ.get(
        "TND_MLA_CHUNK_PREFILL", _MLA_CHUNK_PREFILL_DEFAULT
    ) in ("1", "true", "True")


_MLA_PAGED_PREFILL_DEFAULT = "auto"
"""Default value of ``TND_MLA_PAGED_PREFILL``.

Selects how MLA prefill rows are attended:

``auto`` (default)
    Use the absorbed paged-MLA wrapper only for a step where some prefill row
    carries context it did not bring itself (``kv_len > q_len`` — a prefix-cache
    hit or a resumed chunk). Those rows are unattendable by the materialized
    SDPA arms, which see this step's tokens alone. A cold prefill keeps SDPA,
    so the no-cache path is unchanged.
``always``
    Plan the paged wrapper for every prefill step. For A/B measurement, and for
    a deployment whose hit rate is high enough that the branch is pure overhead.
``never``
    Never plan it. Restores the pre-2026-09-01 behaviour, which means a cached
    prefix is silently dropped — only for bisecting a regression.
"""


def mla_paged_prefill_mode() -> str:
    """``auto`` | ``always`` | ``never`` — how MLA prefill attends the cache.

    An unrecognised value falls back to ``auto`` with a warning rather than
    guessing, because the wrong answer here is a silently wrong logit, not a
    crash.
    """
    raw = os.environ.get("TND_MLA_PAGED_PREFILL", _MLA_PAGED_PREFILL_DEFAULT)
    mode = str(raw).strip().lower()
    if mode not in ("auto", "always", "never"):
        import warnings

        warnings.warn(
            f"TND_MLA_PAGED_PREFILL={raw!r} is not one of "
            "auto/always/never; using 'auto'",
            RuntimeWarning,
            stacklevel=2,
        )
        return "auto"
    return mode


_MOE_EP_HYBRID_DEFAULT = "0"
"""Default value of ``TND_MOE_EP_HYBRID``. When ``1``, the DeepSeek/GLM-5.2
MoE layer composes tensor-parallel attention/dense-FFN with expert-parallel
routed experts: attention stays TP-sharded, routed experts are index-sharded
across the same rank grid, and shared experts stay replicated. Default OFF
until the 2×GPU parity gate passes."""


def moe_ep_hybrid() -> bool:
    """True when the TP+EP hybrid composition is requested (default OFF)."""
    return os.environ.get(
        "TND_MOE_EP_HYBRID", _MOE_EP_HYBRID_DEFAULT
    ) in ("1", "true", "True")


_DENSE_FP8_RESIDENT_DEFAULT = "0"
"""Default value of ``TND_DENSE_FP8_RESIDENT``. FP8-resident DENSE linears are
OFF by default: flag off ⇒ the load is byte-identical to today.

The sibling of ``TND_EXPERT_FP8_RESIDENT`` for the other half of a block-FP8
checkpoint. With it set, a dense ``nn.Linear`` whose checkpoint weight arrived
block-quantized keeps the e4m3 payload and its fp32 ``[N/128, K/128]`` grid and
serves through ``kernels/fp8_linear_triton.blockfp8_linear`` (W8A16), instead of
being dequantized to bf16 by ``_materialize_weight``.

On GLM-5.2 that is the MLA projections -- ``q_a_proj``, ``q_b_proj``,
``kv_a_proj_with_mqa``, ``kv_b_proj``, ``o_proj`` -- plus the dense MLP of the
non-MoE layers. FUSED roles (gate_up, qkv) are NOT covered: the fusion buffer
concatenates materialized tensors, and fusing e4m3 payloads with their separate
scale grids is a different problem.

OFF by default because the numerics differ from the dequantized path (W8A16 vs
bf16) and no parity run exists yet."""


def dense_fp8_resident() -> bool:
    """True when FP8-resident dense linears are requested (default OFF)."""
    return os.environ.get(
        "TND_DENSE_FP8_RESIDENT", _DENSE_FP8_RESIDENT_DEFAULT
    ) in ("1", "true", "True")


_EXPERT_FP8_BLOCK = 128
"""Block edge of the FP8-resident expert format (``kernels/fp8_moe_quant.FP8_MOE_BLOCK``).
Repeated here because ``config`` must not import a kernel module."""


def expert_fp8_resident_env() -> bool | None:
    """The explicit ``TND_EXPERT_FP8_RESIDENT`` setting, or None when unset.

    ``1``/``true``/``True`` -> True. Any other non-empty value (``0``, ``false``)
    -> False. Unset or empty -> None: auto-config decides (``expert_fp8_resident_for``).
    The variable is the A/B override; it is not needed to get the fastest run."""
    raw = os.environ.get("TND_EXPERT_FP8_RESIDENT")
    if raw is None or raw == "":
        return None
    return raw in ("1", "true", "True")


def expert_fp8_resident_for(fp8q) -> tuple[bool, str]:
    """Decide whether routed-expert weights load FP8-resident, with the reason.

    ``fp8q`` is the parsed block-FP8 ``quantization_config``
    (``model_loader._Fp8BlockQuant``: ``block_rows``, ``block_cols``, ``fmt``),
    or None for a checkpoint that is not block-FP8.

    Order of rules:
      1. ``TND_EXPERT_FP8_RESIDENT`` set to 0/1: that value wins (A/B override).
      2. A native block-FP8 checkpoint with a 128x128 grid and ``fmt`` e4m3: True.
         The expert payload then stays e4m3 plus fp32 block scales. Dequantizing
         it to BF16 doubles the experts' memory: ``tnd_serve`` carried 176 GiB/GPU
         on GLM-5.2-FP8 where vLLM carried 88 (model_loader.py, GLM-5.2 8xB300
         diagnosis). Qwen3.6-35B-A3B is 71.9 GB in BF16 (35.95 B params x 2 B)
         against 37.5 GB for the FP8 checkpoint (34.45 B e4m3 + 1.50 B bf16;
         Hugging Face safetensors metadata, read 2026-12-15). The tokens/s effect
         of the fp8 expert GEMM arm against BF16 is UNMEASURED.
      3. Anything else (BF16 checkpoint, another block grid, another fmt): False.
         A BF16 checkpoint quantizes at load only when the variable is ``1``.

    The model-shape check (expert dims tile the grid, a routed MoE exists) is in
    ``model_loader._expert_fp8_residency_decision``; it needs the built model.
    """
    explicit = expert_fp8_resident_env()
    if explicit is not None:
        return explicit, (
            f"TND_EXPERT_FP8_RESIDENT={'1' if explicit else '0'} "
            "(explicit A/B override)"
        )
    if fp8q is None:
        return False, "not a block-FP8 checkpoint"
    grid = (getattr(fp8q, "block_rows", None), getattr(fp8q, "block_cols", None))
    if grid != (_EXPERT_FP8_BLOCK, _EXPERT_FP8_BLOCK):
        return False, (
            f"block grid {grid[0]}x{grid[1]} is not the "
            f"{_EXPERT_FP8_BLOCK}x{_EXPERT_FP8_BLOCK} expert format"
        )
    if getattr(fp8q, "fmt", None) != "e4m3":
        return False, (
            f"fmt {getattr(fp8q, 'fmt', None)!r} is not e4m3 (expert format is e4m3)"
        )
    if getattr(fp8q, "scale_fmt", None) not in (None, "", "float32"):
        # DeepSeek-V4: ue8m0 scales named `.scale`; the resident builder reads only
        # fp32, bf16 or fp16 `weight_scale_inv` (cast to fp32 on load), so it would
        # refuse the first expert fragment.
        return False, (
            f"scale_fmt {getattr(fp8q, 'scale_fmt', None)!r} is not the fp32, bf16 "
            "or fp16 (cast to fp32 on load) weight_scale_inv the resident expert "
            "format reads"
        )
    return True, (
        "auto: native block-FP8 [128,128] e4m3 checkpoint; "
        "FP8-resident experts hold ~half the BF16 bytes (GLM-5.2: 88 vs 176 GiB/GPU; "
        "Qwen3.6-35B-A3B: 37.5 vs 71.9 GB); speed effect UNMEASURED"
    )


@functools.lru_cache(maxsize=1)
def _auto_expert_act_fp8() -> tuple[bool, str]:
    """The W8A8 choice when ``TND_MOE_ACT_FP8`` is not set, with its reason. Cached per process.

    On for compute capability 9.0 (H100, H200) only: that is where it is measured.
    """
    import torch

    cap = tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    if cap == (9, 0):
        return True, (
            "auto: sm_90; W8A8 against W8A16 on 1x H100, Qwen3.6-35B-A3B-FP8, 2026-12-23: expert layer "
            "885 -> 319 us at 64 tokens, served output +44 to +56 % at 16-128 users"
        )
    if cap is None:
        return False, "auto: no CUDA device"
    return False, f"auto: W8A8 is UNMEASURED on sm_{cap[0]}{cap[1]}"


def expert_act_fp8_decision() -> tuple[bool, str]:
    """Whether FP8 experts take FP8 activations (W8A8) or bf16 ones (W8A16), and why.

    W8A8 changes numerics: activations are quantized to e4m3 per 128-group, as stock SGLang and
    vLLM do for block-FP8 MoE. A set ``TND_MOE_ACT_FP8`` wins (``1`` is on, anything else off).
    """
    raw = os.environ.get("TND_MOE_ACT_FP8", "")
    if raw:
        return raw == "1", f"TND_MOE_ACT_FP8={raw} (explicit A/B override)"
    return _auto_expert_act_fp8()


@functools.lru_cache(maxsize=1)
def v4_flashmla_fp8_out_decision() -> tuple[bool, str]:
    """Whether FlashMLA's V4 sparse prefill writes `wo_a`'s FP8 input itself, and why.

    On: the head-64 kernel's fp8 epilogue (``sparse_prefill(rope_fp8=)``) de-rotates dims
    448..511, quantises O to e4m3 with E8M0 scales, and the o path skips `heads_rope_fp8_dg`.
    Off: the kernel writes bf16 O and `heads_rope_fp8_dg` runs after it. The caller
    (`V4Attention._o_fp8_rope`) also needs an op built with the epilogue, the DeepGEMM `wo_a`
    route, all 64 heads on the rank and known row positions.

    1. A set ``TND_V4_FLASHMLA_FP8_OUT`` wins: ``1`` is on, any other value off.
    2. Otherwise off, which is develop's behaviour. No run has timed either epilogue version
       (v2 in warpgroup 0, v3 on warps 10-11) against bf16 O + `heads_rope_fp8_dg`.

    Read once per process (cached) and logged once, so no prefill call reads the environment.
    """
    raw = os.environ.get("TND_V4_FLASHMLA_FP8_OUT", "")
    if raw:
        on, reason = raw == "1", f"TND_V4_FLASHMLA_FP8_OUT={raw} (explicit A/B override)"
    else:
        on, reason = False, (
            "auto: off, develop's default. UNMEASURED: V4 prompt time with the FlashMLA fp8 "
            "epilogue against bf16 O + heads_rope_fp8_dg on B200/B300 over the prefill matrix"
        )
    logger.info("V4 FlashMLA fp8 epilogue: %s (%s)", "on" if on else "off", reason)
    return on, reason


def expert_fp8_resident() -> bool:
    """True when the environment explicitly requests FP8-resident experts.

    Env-only view of ``TND_EXPERT_FP8_RESIDENT`` (unset -> False). It does NOT
    include the auto rule; the loader and every other reader that has the
    checkpoint config MUST call ``expert_fp8_resident_for``. Independent of the
    row-scaled W8A8 ``quantization == "fp8_e4m3fn"`` contract — a sibling, never
    collapsed (docs/quant/ARCHITECTURE.md §2's non-collapse clause)."""
    return bool(expert_fp8_resident_env())


_TP_WORLD_SIZE_DEFAULT = "1"
"""Default value of ``TND_TP_WORLD_SIZE``. TP (tensor parallelism) is OFF by
default: every rank holds every weight and the dense path is byte-identical to
pre-TP. Set ``TND_TP_WORLD_SIZE=N`` together with ``TND_TP_RANK=r`` to shard
each dense Linear across N ranks (TP Phase 0, dense tensor parallelism).

Setting it to ``1`` explicitly is NOT the same as leaving it unset: ``=1`` runs
the TP code path with world=1 (collectives degenerate to local copies — the
degenerate leg the parity rig gates on), while absence means no ``TpGroup`` is
attached at all. One code path, never a runtime branch (plan rule 2)."""


_TP_RANK_DEFAULT = "0"
"""Default value of ``TND_TP_RANK`` — the rank this process plays in the TP
group. Meaningful only when ``TND_TP_WORLD_SIZE`` is set."""


def _tp_env_int(tnd_name: str, launcher_name: str, default: str) -> int:
    """Read a TP topology value, accepting the launcher's env as a fallback.

    ``TND_TP_*`` is authoritative whenever it is set; the torchrun-style
    ``WORLD_SIZE`` / ``RANK`` are read only in its absence, so the parity rig
    and any torchrun launch work without exporting a second pair of variables.

    Deliberately NOT cross-checked against each other: the launcher's world is
    the GLOBAL process count, while this is the TP subgroup's. They coincide
    for a TP-only run and diverge the moment TP composes with EP (Phase 2,
    world = TP x EP), so an equality check would abort exactly the topology the
    parent plan is heading for."""
    tnd_val = os.environ.get(tnd_name)
    if tnd_val is not None:
        return int(tnd_val)
    return int(os.environ.get(launcher_name, default))


def tp_world_size() -> int:
    """Tensor-parallel world size N from ``TND_TP_WORLD_SIZE`` (default 1).

    Falls back to the launcher's ``WORLD_SIZE``. Single source of truth so the
    model build (sharded module dims), the loader (``shard_tensor``), the
    KV-pool sizing, and the runner's group init all agree on the same N."""
    return _tp_env_int("TND_TP_WORLD_SIZE", "WORLD_SIZE", _TP_WORLD_SIZE_DEFAULT)


def tp_rank() -> int:
    """This process's rank in the TP group from ``TND_TP_RANK`` (default 0),
    falling back to the launcher's ``RANK``."""
    return _tp_env_int("TND_TP_RANK", "RANK", _TP_RANK_DEFAULT)


def tp_wiring_requested() -> bool:
    """True when ``TND_TP_WORLD_SIZE`` is explicitly set (including ``=1``).

    Env *presence* is the trigger, not the value — the runner attaches a
    ``TpGroup`` iff this is true, so world=1 exercises the same code path with
    degenerate collectives. Mirrors ``_ep_runner.ep_wiring_requested``."""
    return "TND_TP_WORLD_SIZE" in os.environ


@dataclass(frozen=True)
class TpShard:
    """Deduced per-rank geometry of one TP group (plan rule 5: deduce, don't store).

    Every field is derived from the model config plus ``(N, r)``; nothing is
    read from a file and nothing is stored twice. ``world=1`` reproduces the
    unsharded dims exactly, so the TP path at world=1 is the pre-TP model.
    """

    world: int
    rank: int
    hidden_size: int
    head_dim: int
    num_heads: int
    """Rank-local query heads (``H / N``)."""
    num_kv_heads: int
    """Rank-local KV heads: ``H_kv / N``, or 1 when ``N > H_kv`` (KV-head replication, see
    ``kv_head_lo``) — the KV cache shards with them."""
    intermediate_size: int
    """Rank-local DENSE MLP intermediate (``I / N``)."""
    vocab_size: int
    """Rank-local vocab rows (``vocab_padded / N``)."""
    vocab_padded: int
    """Global vocab padded up to a multiple of ``N``.

    ``shard_tensor`` appends the zero pad rows at the TAIL of the padded vocab
    before row-slicing, so after the rank-ordered all-gather the pad columns are
    the trailing ones and ``compute_logits`` narrows them off. Trimming (rather
    than writing ``-inf``) is exact under this layout — every real token id
    keeps its own index — and keeps ``-inf`` out of downstream fp32 softmax and
    logit processors. A per-rank interleaved padding layout would need the
    ``-inf`` mask instead; the loader never produces one."""
    vocab_unpadded: int
    """The checkpoint's real vocab size — the width the sampler sees."""

    # OPTIONAL, AND LAST, so every existing TpShard(...) keeps working. Adding
    # them as required fields broke all six construction sites -- including
    # model_loader's MLA rebuild -- and the stale build/ shadow hid it from the
    # suite.
    moe_intermediate_size: int | None = None
    """Rank-local ROUTED-EXPERT intermediate (``moe_I / N``), or None on a dense
    config.

    A MoE checkpoint's experts are ``moe_intermediate_size`` wide, not
    ``intermediate_size``, and the two differ by 6x on GLM-5.2 (2048 vs 12288).
    Sharding an expert against the dense width is how ``shard_tensor`` came to
    report "expected 12288 columns ... checkpoint has 2048". None means "this
    config has no experts", and the dense width is used."""
    shared_expert_intermediate_size: int | None = None
    """Rank-local SHARED-EXPERT intermediate (``moe_I * n_shared / N``), or None.

    A third width, because ``DeepseekV2MLP(config, intermediate_size=moe_inter *
    n_shared)`` is how the shared expert is built (models/deepseek.py). It
    coincides with the routed width only when ``n_shared_experts == 1``, which is
    true of GLM-5.2 and is not a rule."""

    qk_nope_head_dim: int | None = None
    """MLA's non-RoPE query/key head width (``P``), or None on a non-MLA model.

    Needed because ``kv_b_proj`` is the one attention weight whose per-head
    output is neither ``head_dim`` nor ``kv_size``: it projects the latent to
    ``P + V`` per head. See ``v_head_dim``."""
    qk_rope_head_dim: int | None = None
    """MLA's ROTARY per-head slice (``R``), or None on a non-MLA config.

    The third MLA per-head width. ``q_b_proj`` is
    ``nn.Linear(q_lora_rank, H * (P + R))`` while ``kv_b_proj`` is
    ``nn.Linear(kv_lora_rank, H * (P + V))`` -- they share ``P`` and differ in
    the second term, so neither can be derived from the other. Carrying only
    ``qk_nope_head_dim``/``v_head_dim`` covered ``kv_b_proj`` and left
    ``q_b_proj`` with no rule at all."""
    num_kv_heads_global: int | None = None
    """The model's KV heads before the shard, or None where the geometry is not a dense
    decoder's (DeepSeek-V4, whose latent KV has no head axis). ``shard_tensor`` reads it to
    check a k/v tensor's full extent."""

    v_head_dim: int | None = None
    """MLA's value head width (``V``), or None on a non-MLA model.

    STORED EVEN THOUGH ``head_dim`` ALREADY EQUALS IT on the branch that sets
    both. ``_tp_shard_for_loader`` overwrites ``head_dim`` with ``v_head_dim``
    as a targeted hack so ``o_proj`` shards correctly, and that override is
    documented as being for ``o_proj`` and runner geometry. A second consumer
    quietly depending on it would make the hack load-bearing in a way its own
    comment denies, so ``kv_b_proj`` reads the honest config value instead."""

    @property
    def kv_replicated(self) -> bool:
        """``N > H_kv``: each rank holds one KV head and ``N / H_kv`` ranks share each one."""
        return (self.num_kv_heads_global is not None
                and self.world > self.num_kv_heads_global)

    @property
    def kv_head_lo(self) -> int:
        """The first global KV head this rank holds. Split: ``rank * H_kv / N``. Replicated:
        ``rank * H_kv // N``, vLLM's scheme (``num_kv_head_replicas = N / H_kv``, head
        ``rank // replicas``), which is the head every one of this rank's query heads groups
        with: rank ``r`` holds query heads ``[r * H / N, (r + 1) * H / N)``, and they fall in
        GQA group ``r * H_kv // N`` because ``N`` divides ``H``."""
        if self.kv_replicated:
            return self.rank * self.num_kv_heads_global // self.world
        return self.rank * self.num_kv_heads

    @property
    def q_size(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_kv_heads * self.head_dim


def global_num_attention_heads(config) -> int:
    """The PRE-TP head count, stamped on first read.

    TWO CONSUMERS DIVIDE BY THE WORLD -- `tp_shard_dims` here, and
    `DeepseekV2Model.shard_for_tp` -- and `shard_for_tp` also writes the
    rank-local result back onto `config.num_attention_heads` so runners size
    correctly. Whichever consumer runs second therefore divided an
    ALREADY-LOCAL number. Run 32682539770 (GLM-5.2-FP8, world 8) logged both
    derivations two lines apart:

        TP dense sharding: world=8 rank=0 -- heads 8 ...   (64 // 8, right)
        TP dense sharding: world=8 rank=0 -- heads 1 ...   (8 // 8,  wrong)

    and the weight walk used the second, so every head-width check was 8x too
    small: `kv_b_proj` was rejected against `1 local heads x world 8`.

    Stamping on first READ rather than at the mutation site keeps one copy of
    the rule. Two call sites each remembering to preserve the value is the
    shape that produced the bug.
    """
    stamped = getattr(config, "_tnd_global_num_attention_heads", None)
    if stamped is None:
        stamped = config.num_attention_heads
        try:
            config._tnd_global_num_attention_heads = stamped
        except (AttributeError, TypeError):
            # A frozen or slotted config cannot be stamped. Returning the
            # current value is exactly the old behaviour, so nothing that
            # works today breaks; only the idempotency is lost.
            pass
    return stamped


@dataclass(frozen=True)
class V4TpShard:
    """This rank's slice of a DeepSeek-V4 model under tensor parallelism.

    V4's attention has ONE latent KV head (``num_key_value_heads=1``, no head
    axis in the window or the compressed entries), so the KV arenas, the
    compressors, the indexer, the gate, the mHC mixers, the embedding and the
    LM head are REPLICATED on every rank. What shards:

    * the query heads (``wq_b`` rows, ``attn_sink``), in whole output groups so
      the grouped low-rank output projection stays local: rank ``r`` holds
      groups ``[group_lo, group_lo + o_groups_local)`` = heads
      ``[head_lo, head_lo + n_heads_local)``; ``wo_a`` rows and ``wo_b`` input
      columns follow; the ``wo_b`` output is a partial sum -> one all-reduce;
    * the routed experts by INDEX (expert ``e`` lives on rank ``e // n_local``,
      the same split EP uses) and the shared expert by intermediate width; the
      MoE output is a partial sum -> one all-reduce.

    Deduced from the config and ``(TND_TP_WORLD_SIZE, TND_TP_RANK)``; nothing
    is stored twice. ``world=1`` is the unsharded model.
    """

    world: int
    rank: int
    hidden_size: int
    head_dim: int
    o_lora_rank: int
    n_heads_global: int
    n_heads_local: int
    head_lo: int
    o_groups_global: int
    o_groups_local: int
    group_lo: int
    n_routed_global: int
    n_routed_local: int
    expert_lo: int
    shared_inter_global: int
    shared_inter_local: int
    inter_lo: int
    quant_block: int | None
    # The lightning indexer's heads (the P4 layout of V4 tensor parallelism):
    # its score is a sum over heads, so rank ``r`` holds heads
    # ``[index_head_lo, index_head_lo + index_heads_local)`` of ``wq_b`` and
    # ``weights_proj``, scores its share, and one all-reduce of the ``[rows, Kc]``
    # score per CSA layer precedes the top-k. 0 = the model has no indexer.
    index_heads_global: int = 0
    index_heads_local: int = 0
    index_head_lo: int = 0
    index_head_dim: int = 0
    """``quantization_config.weight_block_size[0]`` when the checkpoint is
    block-FP8 (128 on V4-Flash); every sharded width must be a multiple of it
    so a block-scale grid slices on a block boundary. None = not block-quantised."""

    @property
    def active(self) -> bool:
        return self.world > 1

    @property
    def dp_attention(self) -> bool:
        """The attention is whole on every rank and runs on the rank's rows
        (A1, data-parallel attention): no head is sharded."""
        return self.world > 1 and self.n_heads_local == self.n_heads_global

    @property
    def index_sharded(self) -> bool:
        """Whether the indexer's heads are split over the ranks (P4 of
        plan-2026-10-19, ``TND_V4_TP_INDEX_HEADS=1``). Off, the default since
        P1 of plan-2026-10-26: every rank holds all the heads and scores its
        own ROWS, so no ``[rows, Kc]`` score ever crosses the group."""
        return 0 < self.index_heads_local < self.index_heads_global


def tp_dp_attention() -> bool:
    """``TND_V4_TP_DPA=1``: data-parallel attention under tensor parallelism
    (A1 of V4 tensor parallelism). The attention is whole on every rank
    (all heads, all output groups, full `wq_a / wq_b / wo_a / wo_b / wkv`) and
    runs on the rank's ROWS; only the routed experts and the shared expert stay
    sharded. Default off until measured."""
    return os.environ.get("TND_V4_TP_DPA", "0") == "1"


def tp_index_heads_sharded() -> bool:
    """``TND_V4_TP_INDEX_HEADS=1``: shard the lightning indexer's heads over the
    TP ranks and all-reduce its ``[rows, Kc]`` fp32 score before every top-k
    (the P4 layout of V4 tensor parallelism). Default off since
    2026-10-26 (P1 of the V4 TP prefill/decode schedule): the
    indexer stays whole on every rank, each rank scores its own rows with all
    the heads, and only the ``[rows/N, k]`` int32 ids are all-gathered. The
    head layout is kept for the A/B."""
    return os.environ.get("TND_V4_TP_INDEX_HEADS", "0") == "1"


def v4_tp_shard(config) -> Optional[V4TpShard]:
    """The V4 TP geometry for ``config``, or None when ``config`` is not V4.

    Refuses (never shards partially) when the world does not divide the
    output groups, the routed experts or the shared-expert width, or when a
    sharded width would cut a block-FP8 scale grid mid-block.
    """
    if _v4_ratios(config) is None:
        return None
    world = tp_world_size()
    rank = tp_rank()
    g = lambda k, d=None: getattr(config, k, d)  # noqa: E731
    n_heads = int(g("num_attention_heads"))
    head_dim = int(g("head_dim"))
    o_groups = int(g("o_groups"))
    o_lora_rank = int(g("o_lora_rank"))
    n_routed = int(g("n_routed_experts"))
    moe_inter = int(g("moe_intermediate_size"))
    n_shared = int(g("n_shared_experts", 1) or 1)
    shared_inter = moe_inter * n_shared
    qc = g("quantization_config") or {}
    wbs = qc.get("weight_block_size") if isinstance(qc, dict) else None
    block = int(wbs[0]) if wbs else None
    idx_heads = int(g("index_n_heads", 0) or 0)
    idx_dim = int(g("index_head_dim", 0) or 0)

    def refuse(what: str) -> None:
        raise RuntimeError(
            f"DeepSeek-V4 tensor parallelism: TND_TP_WORLD_SIZE={world} {what}. "
            "A partial shard never runs; pick a world that divides the model "
            "(V4-Flash: 64 heads in 8 output groups, 256 routed experts, "
            "shared expert 2048 wide, block-FP8 128).")

    # The indexer: whole on every rank (rows mode, the default) or split by
    # head (`tp_index_heads_sharded`). Only the head layout has widths to check.
    idx_by_head = tp_index_heads_sharded() and idx_heads > 0 and world > 1
    # Data-parallel attention (A1 of V4 tensor parallelism): the
    # attention is not sharded at all; its rows are. The head and group
    # divisibility rules and the attention's block-FP8 rule then do not apply.
    dpa = tp_dp_attention() and world > 1
    if world > 1:
        if not dpa and o_groups % world:
            refuse(f"does not divide o_groups={o_groups}")
        if not dpa and n_heads % world:
            refuse(f"does not divide num_attention_heads={n_heads}")
        # Heads per output group is n_heads / o_groups on every rank, so a
        # rank's head range is exactly its groups' heads once both divide.
        if n_routed % world:
            refuse(f"does not divide n_routed_experts={n_routed}")
        if shared_inter % world:
            refuse(f"does not divide the shared expert width {shared_inter}")
        if idx_by_head and idx_heads % world:
            refuse(f"does not divide index_n_heads={idx_heads}")
        if block:
            for name, width in (("wq_b rows", 0 if dpa else n_heads // world * head_dim),
                                ("wo_b columns", 0 if dpa else o_groups // world * o_lora_rank),
                                ("shared-expert width", shared_inter // world),
                                ("indexer wq_b rows",
                                 idx_heads // world * idx_dim if idx_by_head else 0)):
                if width == 0:
                    continue
                if width % block:
                    refuse(f"cuts the block-FP8 scale grid: {name} = {width} "
                           f"per rank, not a multiple of {block}")
    return V4TpShard(
        world=world, rank=rank, hidden_size=int(g("hidden_size")),
        head_dim=head_dim, o_lora_rank=o_lora_rank,
        n_heads_global=n_heads, n_heads_local=n_heads if dpa else n_heads // world,
        head_lo=0 if dpa else rank * (n_heads // world),
        o_groups_global=o_groups, o_groups_local=o_groups if dpa else o_groups // world,
        group_lo=0 if dpa else rank * (o_groups // world),
        n_routed_global=n_routed, n_routed_local=n_routed // world,
        expert_lo=rank * (n_routed // world),
        shared_inter_global=shared_inter, shared_inter_local=shared_inter // world,
        inter_lo=rank * (shared_inter // world),
        quant_block=block,
        index_heads_global=idx_heads,
        index_heads_local=idx_heads // world if idx_by_head else idx_heads,
        index_head_lo=rank * (idx_heads // world) if idx_by_head else 0,
        index_head_dim=idx_dim,
    )


# ---- DeepSeek-V4.1 hot-path decisions --------------------------------------------------
# Each returns ``(value, reason)``. A set environment variable is the A/B override. Without
# one, the GPU or the model decides; a case with no measurement keeps develop's path and its
# reason says UNMEASURED. The runner (`deepseek_v41_paged.V41PagedRunner`) calls each once at
# construction and logs the value and the reason; nothing here is read per step.

_V41_SELECT_ENV = "TND_V41_SELECT_MB"
_V41_SELECT_B200_MIB = 4096
"""The chunk-road selection budget measured on 4x B200 (sm_100), PR #1407, 2026-12-28.
With it, ``tnd-serve --max-prefill-tokens 4096`` starts (the start-up memory probe ran out of
GPU memory without it) and served +9 to +19 % total tok/s per GPU at 16-64 users against
2,048-token slices (short runs, not the full matrix). It holds the largest table a recorded
chunk graph builds (8,192 queries x 32,768 entries x 12 bytes = 3.2 GB), so a captured step
does not split. It also lowers the probe's peak: the KV pool at the default 2,048-token
slices grew from 1,753 to 5,077 blocks per rank on that box."""


def v41_select_budget_decision(capability) -> tuple[int, str]:
    """Bytes of index scores and masks `V41PagedRunner._select_chunk` holds at once for one
    prompt slice, and why. ``0`` builds the whole table in one go (develop's behaviour).

    ``capability`` is the device's ``(major, minor)``, or None without CUDA.

    Order of rules:
      1. ``TND_V41_SELECT_MB`` set to a size in MiB: that size (A/B override; 0 never splits).
      2. sm_100 (B200): ``_V41_SELECT_B200_MIB``, the measured value.
      3. Any other device: the whole table, as develop. UNMEASURED there: a start-up with
         slices above 2,048 tokens and the KV pool the split sizes.
    """
    raw = os.environ.get(_V41_SELECT_ENV, "").strip()
    if raw:
        if not raw.isdigit():
            raise ValueError(f"{_V41_SELECT_ENV}={raw!r} is not a size in MiB")
        return int(raw) * 2 ** 20, f"{_V41_SELECT_ENV}={raw} (explicit A/B override)"
    cap = tuple(capability) if capability is not None else None
    if cap == (10, 0):
        return _V41_SELECT_B200_MIB * 2 ** 20, (
            f"auto: sm_100; {_V41_SELECT_B200_MIB} MiB measured on 4x B200, PR #1407, 2026-12-28: "
            "starts with 4,096-token slices, +9 to +19 % tok/s/GPU at 16-64 users (short runs); "
            "KV pool at 2,048-token slices 1,753 -> 5,077 blocks/rank; full matrix UNMEASURED")
    where = "no CUDA device" if cap is None else f"sm_{cap[0]}{cap[1]}"
    return 0, (f"auto: whole table (develop) on {where}; UNMEASURED: a start-up with slices "
               "above 2,048 tokens and the KV pool the split sizes on this GPU")


def _v41_switch_decision(env: str, unmeasured: str, environ=None) -> tuple[bool, str]:
    """An on/off V4.1 path with no measurement behind it: ``env`` set to ``0``/``1`` wins
    (A/B override); unset or empty keeps develop's path (off), and the reason names the
    measurement that would turn it on. Any other value is refused."""
    raw = (os.environ if environ is None else environ).get(env, "").strip()
    if raw:
        if raw not in ("0", "1"):
            raise ValueError(f"{env}={raw!r}; expected '0' or '1'")
        return raw == "1", f"{env}={raw} (explicit A/B override)"
    return False, f"auto: off (develop's path); UNMEASURED: {unmeasured}"


def v41_kv_fp4_decision(environ=None) -> tuple[bool, str]:
    """Whether V4.1's compressed-KV and index-key arenas store packed FP4 (FP4_E4M3 entries,
    MXFP4 keys; `deepseek_v41_fp4_kv`), and why. Off: bf16 arenas, as develop. The 3.32x
    capacity of PR #1419 (890 against 3,200 B/token) is CPU arithmetic."""
    return _v41_switch_decision(
        "TND_V41_KV_FP4",
        "tokens/s and accuracy of packed FP4 arenas on a GPU (PR #1419 measured bytes on CPU only)",
        environ)


def v41_one_forward_nosync_decision(environ=None) -> tuple[bool, str]:
    """Whether a one-forward step (``TND_V41_ONE_FORWARD=1``) takes the no-host-read road
    of PR #1419 (`V41PagedRunner._pass_packed`), and why. Off: each group's indexer width
    is its own longest row (develop). On: every group takes the step's longest row, and a
    short-prompt or reference-road decode row picks entries with `_topk_entries`, which
    breaks -inf ties over the padded width where develop breaks them over the row's entries."""
    return _v41_switch_decision(
        "TND_V41_ONE_FORWARD_NOSYNC",
        "step time on a GPU, and greedy parity where the padded top-k breaks ties differently",
        environ)


# PR #1420's six V4.1 parity paths. Each one was CPU-tested and
# none was measured on a GPU, so each keeps develop's path until a GPU A/B turns it on.
def v41_fuse_dense_decision(environ=None) -> tuple[bool, str]:
    """Whether V4.1 attention runs ``wq_a | wkv`` (and, on an index source layer,
    ``wq_b | indexer.wq_b``) as one joined GEMM (D3), and why. Read once per `V41Model`."""
    return _v41_switch_decision(
        "TND_V41_FUSE_DENSE",
        "tokens/s with the joined GEMMs against the separate ones on a GPU (PR #1420: CPU parity only)",
        environ)


def v41_glue_fused_decision(environ=None) -> tuple[bool, str]:
    """Whether the V4.1 paged runner builds its entry flat ids and window index lists with
    one Triton launch each (`kernels/v41_decode_glue_triton.py`, D2-rem and C3) instead of the
    torch chain, and why. Read once per `V41PagedRunner`."""
    return _v41_switch_decision(
        "TND_V41_GLUE_FUSED",
        "decode step time with the two glue kernels on a GPU (PR #1420: interpreter parity only)",
        environ)


def v41_mhc_onepass_decision(environ=None) -> tuple[bool, str]:
    """Whether V4.1's mHC step at width 5,120 runs 5 splits of 1,024 columns and the one-pass
    reduce (`v4_mhc_fused._hc_reduce_norm_onepass_5_kernel`, C1), and why. V4's width 4,096
    never takes it. Read once per `V41PagedRunner`."""
    return _v41_switch_decision(
        "TND_V41_MHC_ONEPASS",
        "mHC kernel time at width 5,120 against 10 x 512 on a GPU (PR #1420: CPU twin only)",
        environ)


def v41_engram_overlap_decision(environ=None) -> tuple[bool, str]:
    """Whether each Engram layer's row exchange is issued one layer early on a side stream
    (`EngramExchange.launch_async`, D1), and why. Read once per `V41PagedRunner`."""
    return _v41_switch_decision(
        "TND_V41_ENGRAM_OVERLAP",
        "step time on 4x B200 with the exchange overlapped (PR #1420: CPU lockstep only)",
        environ)


def v41_prefill_cand_first_decision(environ=None) -> tuple[bool, str]:
    """Whether a candidate-reading V4.1 indexer scores only its candidate entries on a prompt
    and why. Read once per `V41PagedRunner`."""
    return _v41_switch_decision(
        "TND_V41_PREFILL_CAND_FIRST",
        "prompt time on a GPU where candidates are fewer than the entries (PR #1420: CPU parity only)",
        environ)


def v41_a2a_skip_sanitize_decision(environ=None) -> tuple[bool, str]:
    """Whether the MoE all-to-all dispatch asks FlashInfer to skip its expert-id check,
    when the installed `MoeAlltoAll.dispatch` takes such an argument (D1), and why."""
    return _v41_switch_decision(
        "TND_V41_A2A_SKIP_SANITIZE",
        "dispatch time on a multi-GPU node with a FlashInfer build that exposes the argument",
        environ)


def tp_width_blocker(num_heads: int, num_kv_heads: int, intermediate: int, world: int) -> str:
    """Why ``world`` ranks cannot split a dense decoder, or ``""`` when they can.

    The same rule as ``csrc/serve_auto/serving_profile.cpp:tp_width_blocker``, which picks the
    width before a rank starts: the query heads and the MLP intermediate must divide by the
    world, and the KV heads must divide by it or divide it (KV-head replication, vLLM's rule:
    it refuses TP=3 for a 32-head model too). A 3-wide group therefore splits no Qwen3 or
    Llama-3 (32 heads, 8 KV heads) and no Qwen2.5-7B (28 heads)."""
    if world < 2:
        return ""
    if num_heads % world:
        return (f"num_attention_heads ({num_heads}) is not divisible by {world}; "
                f"{num_heads} % {world} = {num_heads % world}")
    if num_kv_heads % world and world % num_kv_heads:
        return (f"num_key_value_heads ({num_kv_heads}) neither divides by {world} nor divides "
                f"it, so the KV heads can be neither split nor replicated whole")
    if intermediate % world:
        return (f"intermediate_size ({intermediate}) is not divisible by {world}; "
                f"{intermediate} % {world} = {intermediate % world}")
    return ""


def largest_tensor_parallel_size(gpus: int, num_heads: int, num_kv_heads: int,
                                 intermediate: int) -> int:
    """The widest TP world ``<= gpus`` that splits the model (``tp_width_blocker``), else 1.

    What ``--tensor-parallel-size auto`` resolves to (audit RT-5): it took every visible GPU,
    so a 3-GPU node refused every supported dense model. ``csrc/serve_auto``'s
    ``largest_tp_width`` is the launcher's copy."""
    for world in range(int(gpus or 0), 1, -1):
        if not tp_width_blocker(num_heads, num_kv_heads, intermediate, world):
            return world
    return 1


def tp_shard_dims(config) -> TpShard:
    """Resolve this rank's dense-shard geometry for a decoder config.

    Deduced purely from ``TND_TP_WORLD_SIZE`` / ``TND_TP_RANK`` and the model's
    own dims. Aborts loudly rather than shard partially (Law 1): a world that
    does not divide the query heads, the KV heads, or the MLP intermediate
    would silently change the model, so it is refused at init.

    Vocab is the one dimension that is *padded* instead of refused — Megatron
    vocab-parallel embedding is defined for a padded vocab, and the pad rows
    are made unselectable rather than approximated.
    """
    world = tp_world_size()
    rank = tp_rank()
    if world < 1:
        raise RuntimeError(
            f"TND_TP_WORLD_SIZE={world} is invalid: must be >= 1."
        )
    if not 0 <= rank < world:
        raise RuntimeError(
            f"TND_TP_RANK={rank} is invalid for TND_TP_WORLD_SIZE={world}: "
            f"rank must be in [0, {world})."
        )

    # DeepSeek-V4 (CSA/HCA compressed latent attention): the KV cache has no
    # KV-head axis, so it is REPLICATED per rank and only the query heads, the
    # grouped output projection, the shared expert and the routed-expert INDEX
    # shard. `v4_tp_shard` owns that geometry; this generic shard carries the
    # fields the runner logs and the group factory reads (world, rank, hidden).
    v4 = v4_tp_shard(config)
    if v4 is not None:
        vocab = int(config.vocab_size)
        return TpShard(
            world=world, rank=rank, hidden_size=int(config.hidden_size),
            head_dim=v4.head_dim, num_heads=v4.n_heads_local,
            num_kv_heads=1, intermediate_size=v4.shared_inter_local,
            vocab_size=vocab, vocab_padded=vocab, vocab_unpadded=vocab,
            moe_intermediate_size=v4.shared_inter_global,
            shared_expert_intermediate_size=v4.shared_inter_local,
        )

    hidden_size = config.hidden_size
    # THE GLOBAL COUNT, NOT WHATEVER IS ON THE CONFIG RIGHT NOW -- see
    # `global_num_attention_heads` for why they differ after a TP shard.
    num_heads = global_num_attention_heads(config)
    head_dim = getattr(config, "head_dim", hidden_size // num_heads)
    num_kv_heads = getattr(config, "num_key_value_heads", num_heads)
    intermediate = config.intermediate_size
    vocab = config.vocab_size

    if num_heads % world != 0:
        raise RuntimeError(
            f"TP shard requires num_attention_heads ({num_heads}) divisible by "
            f"TND_TP_WORLD_SIZE ({world}); {num_heads} % {world} = "
            f"{num_heads % world}. Refusing to run a partial head shard."
        )
    # KV heads split when the world divides them. When the world is a multiple of them, each
    # rank holds one whole KV head and world / kv ranks share it (KV-head replication, vLLM's
    # scheme; audit MC-2 / RT-6: Qwen2.5-3B's 2 KV heads at TP 4). Anything else would cut a
    # head, which never runs.
    if num_kv_heads % world != 0 and world % num_kv_heads != 0:
        raise RuntimeError(
            f"TP shard requires num_key_value_heads ({num_kv_heads}) divisible "
            f"by TND_TP_WORLD_SIZE ({world}), or {world} divisible by it (each rank "
            f"then holds one replicated KV head); {num_kv_heads} % {world} = "
            f"{num_kv_heads % world} and {world} % {num_kv_heads} = "
            f"{world % num_kv_heads}. Refusing to split a KV head "
            "— the KV cache shards by KV head."
        )
    if intermediate % world != 0:
        raise RuntimeError(
            f"TP shard requires intermediate_size ({intermediate}) divisible by "
            f"TND_TP_WORLD_SIZE ({world}); {intermediate} % {world} = "
            f"{intermediate % world}. Refusing to run a partial MLP shard."
        )

    # MoE widths. Absent on a dense config, where they fall back to the dense
    # intermediate and are never read. Refused rather than partially sharded, for
    # the same reason as every dimension above: a mis-sliced expert is a wrong
    # model, not a slow one. models/deepseek.py applies the identical checks on
    # the module side; these keep the LOADER from disagreeing with it.
    moe_intermediate = getattr(config, "moe_intermediate_size", None) or None
    n_shared = getattr(config, "n_shared_experts", 0) or 0
    shared_intermediate = (
        moe_intermediate * n_shared if (moe_intermediate and n_shared > 0) else None
    )
    if moe_intermediate is not None and moe_intermediate % world != 0:
        raise RuntimeError(
            f"TP shard requires moe_intermediate_size ({moe_intermediate}) "
            f"divisible by TND_TP_WORLD_SIZE ({world}); {moe_intermediate} % "
            f"{world} = {moe_intermediate % world}. Refusing to run a partial "
            "expert shard."
        )
    if shared_intermediate is not None and shared_intermediate % world != 0:
        raise RuntimeError(
            f"TP shard requires the shared-expert intermediate "
            f"({shared_intermediate} = moe_intermediate_size {moe_intermediate} "
            f"x n_shared_experts {n_shared}) divisible by TND_TP_WORLD_SIZE "
            f"({world}); remainder {shared_intermediate % world}. Refusing to "
            "run a partial shared-expert shard."
        )

    vocab_padded = ((vocab + world - 1) // world) * world

    return TpShard(
        world=world,
        rank=rank,
        hidden_size=hidden_size,
        head_dim=head_dim,
        num_heads=num_heads // world,
        num_kv_heads=max(1, num_kv_heads // world),
        num_kv_heads_global=num_kv_heads,
        intermediate_size=intermediate // world,
        moe_intermediate_size=(moe_intermediate // world) if moe_intermediate else None,
        shared_expert_intermediate_size=(
            (shared_intermediate // world) if shared_intermediate else None),
        vocab_size=vocab_padded // world,
        vocab_padded=vocab_padded,
        vocab_unpadded=vocab,
    )


_DEFAULT_MAX_BLOCKS_PER_SEQ_CEILING = 16384
"""Safety ceiling on the auto-derived per-seq block budget.

Past ~16k blocks (= ~256k tokens at block_size=16), the FlashInfer plan
workspace and the per-step CSR block_table tensor grow large enough to be a
real cost. Models with million-token context windows therefore need an
explicit ``max_blocks_per_seq`` from the caller; the auto-derive caps at
this ceiling silently.
"""

_DEFAULT_MAX_BLOCKS_PER_SEQ_FALLBACK = 128
"""Used when the model config doesn't expose ``max_position_embeddings``.
Matches the prior hardcoded default so unknown-architecture models retain
the old behavior (which is wrong but documented in the v25.8 audit)."""


_FI_WORKSPACE_BYTES_PER_SLOT = 128
"""Empirical: FlashInfer's batch-prefill plan (`batch_prefill_tmp_v` scratch)
demands ~66 bytes per (seq, page) slot at runtime. Use 128 for 2× headroom
since the workspace is used by both the captured-graph decode wrappers and
the eager template — different shapes can land different ratios on top of the
base figure. Hardcoded magic constant; bump if FlashInfer changes its plan
layout and ``Buffer overflow when allocating memory for batch_prefill_tmp_v``
reappears.
"""

_FI_WORKSPACE_BYTES_FLOOR = 64 * 1024 * 1024
"""Lower bound on the FlashInfer workspace. Small configs do not actually
need 64 MB but the prior code allocated exactly this much for every model, so
keeping a 64 MB floor preserves the old behaviour for unchanged configs."""


_FI_PREFILL_WORKSPACE_BYTES_PER_TOKEN = 49152
"""FlashInfer's paged-prefill plan (``batch_prefill_tmp_v`` scratch) scales
with the TOTAL number of query tokens in one prefill call, NOT with
``max_blocks_per_seq``. Observed data point (A100, c=16 coalesced admit burst):
the planner demanded 75497472 bytes (~72 MB) for a single prefill of ~2048
tokens — exactly 36864 B/token (36 KB). A coalesced admit burst at the engine's
per-step prefill cap (``max_num_batched_tokens``, default 8192) therefore needs
8192 * 36 KB ≈ 288 MB, which blows past the old 64 MB workspace and crashes the
server (``Buffer overflow when allocating memory for batch_prefill_tmp_v``).
Use 48 KB/token for ~1.3× headroom over the measured 36 KB ratio, since the
exact ratio shifts with head count / dtype / page layout."""


_FI_PREFILL_WORKSPACE_BYTES_FLOOR = 256 * 1024 * 1024
"""Lower bound on the FlashInfer workspace when a paged-prefill runner is in
play. A few hundred MB of workspace is negligible on a 40 GB-class GPU and
guarantees a full ``max_num_batched_tokens`` prefill batch never overflows even
for small token caps. ``max(floor, computed)`` so large caps scale past it."""


def _fi_workspace_bytes(
    max_batch_size: int,
    max_blocks_per_seq: int,
    max_num_batched_tokens: int = 0,
) -> int:
    """FlashInfer plan workspace size in bytes.

    Two independent demands drive the workspace, and the larger wins:

    1. **Decode/plan per-(seq, page) state** — scales with
       ``max_batch_size * max_blocks_per_seq`` (FlashInfer's planner allocates
       per-(seq, page) state). The old hardcoded 64 MB sufficed when
       ``max_blocks_per_seq`` defaulted to ~128-256, but the 2026-05-25
       auto-derive lifts it to 2048 for Qwen2.5; combined with
       ``max_num_seqs=512`` the demand crosses 64 MB and FlashInfer aborts
       captured-graph replay (``Buffer overflow ... 69107712 vs 67108864``).

    2. **Paged-prefill ``batch_prefill_tmp_v`` scratch** — scales with the
       TOTAL query tokens in one prefill call (``max_num_batched_tokens``, the
       engine's per-step prefill cap), NOT with ``max_blocks_per_seq``. When
       the server coalesces a concurrent admit burst (c>=16) into ONE
       paged-prefill call, this term dominates: ~36 KB/token observed, so an
       8192-token batch needs ~288 MB. Pass ``max_num_batched_tokens > 0`` to
       size for it; floored at 256 MB so even small caps can't overflow.

    Floored at 64 MB for backward-compat with small decode-only configs; when
    ``max_num_batched_tokens`` is given, additionally floored at 256 MB.
    """
    slots = max_batch_size * max_blocks_per_seq
    decode_bytes = max(
        _FI_WORKSPACE_BYTES_FLOOR, slots * _FI_WORKSPACE_BYTES_PER_SLOT
    )
    if max_num_batched_tokens and max_num_batched_tokens > 0:
        prefill_bytes = max(
            _FI_PREFILL_WORKSPACE_BYTES_FLOOR,
            max_num_batched_tokens * _FI_PREFILL_WORKSPACE_BYTES_PER_TOKEN,
        )
        return max(decode_bytes, prefill_bytes)
    return decode_bytes


def _fi_graph_plan_bytes(
    rows: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_sms: int = 0,
) -> int:
    """Bytes FlashInfer's planner takes from the workspace for one CUDA-graph decode bucket.

    A graph-mode plan pads the batch and splits the KV, so it carves two scratch buffers from the
    float workspace (FlashInfer ``scheduler.cuh``, ``PrefillPlanImpl`` and ``PrefillSplitQOKVIndptr``):

    - ``padded = max(2 * num_sms // num_kv_heads, ceil(rows * gqa / cta_tile_q) + rows - 1)``
      (2 CTAs per SM, ``enable_cuda_graph`` branch, query length 1 per row);
    - ``partial_rows = padded * cta_tile_q``;
    - ``batch_prefill_tmp_v`` = ``num_qo_heads * partial_rows * head_dim * 4`` B (fp32);
    - ``batch_prefill_tmp_s`` = ``num_qo_heads * partial_rows * 4`` B (fp32).

    Checked against (Qwen3-30B-A3B, 1x H200, FlashInfer
    0.6.18): 1024 rows, 32 query heads, 4 KV heads, head_dim 128 give ``cta_tile_q`` 16, padded 1535,
    ``tmp_v`` 402,391,040 B and ``tmp_s`` 3,143,680 B, the sizes FlashInfer logged. The workspace was
    402,653,184 B, so ``tmp_s`` overflowed and the 1024-row bucket never captured.

    ``cta_tile_q`` follows FlashInfer's ``FA2DetermineCtaTileQ``: 16 at a packed query length of 16 or
    less (measured above); 64 up to 64 and 128 above (UNMEASURED in TND). ``num_sms`` 0 drops the SM
    term, which binds only below ``2 * num_sms / num_kv_heads`` rows.
    """
    if rows <= 0 or num_qo_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        return 0
    gqa = max(1, num_qo_heads // num_kv_heads)
    cta_tile_q = 16 if gqa <= 16 else (64 if gqa <= 64 else 128)
    tiles_q = -(-rows * gqa // cta_tile_q) + rows - 1
    padded = max(2 * max(0, num_sms) // num_kv_heads, tiles_q)
    partial_rows = padded * cta_tile_q
    return num_qo_heads * partial_rows * (head_dim * 4 + 4)


def _validate_request_size(
    num_prompt_tokens: int,
    max_new_tokens: int,
    max_blocks_per_seq: int,
    block_size: int,
) -> None:
    """Raise ``ValueError`` if ``num_prompt_tokens + max_new_tokens`` exceeds
    the per-sequence capacity ``max_blocks_per_seq * block_size``.

    Called from ``LLM.generate``, ``LLM.embed``, and
    ``InferenceWorker._admit_submission`` so every submission path catches
    the overflow before the C++ engine accepts the request. Without this
    guard, the engine admits a request whose context will exceed
    ``max_blocks_per_seq`` blocks; ``BlockManager`` allocates blocks past
    that limit; ``write_block_table_row`` truncates the per-seq row to
    ``max_blocks_per_seq`` entries; and the attention kernel reads
    ``block_table[i]`` past the truncation — CUDA illegal memory access. See
    the 2026-05-25 regression audit.
    """
    total = num_prompt_tokens + max_new_tokens
    cap = max_blocks_per_seq * block_size
    if total > cap:
        raise ValueError(
            f"Request size {total} tokens "
            f"(prompt={num_prompt_tokens} + max_new_tokens={max_new_tokens}) "
            f"exceeds per-sequence capacity {cap} = "
            f"max_blocks_per_seq({max_blocks_per_seq}) * "
            f"block_size({block_size}). "
            f"Increase max_blocks_per_seq when constructing LLM, or reduce "
            f"max_new_tokens. The default auto-derives from "
            f"model.config.max_position_embeddings // block_size."
        )


def _declared_context_window(hf_config) -> int | None:
    """The context window a checkpoint declares, in tokens, or None when it declares none.

    A text-only config holds ``max_position_embeddings`` itself. A multimodal wrapper config
    (Qwen3.6's ``Qwen3_5MoeForConditionalGeneration``) holds it only in ``text_config``, so
    a read of the wrapper alone finds nothing: on 2026-12-14 that left the per-sequence cap
    at the 128-block fallback (2,048 tokens) while the checkpoint declares 262,144."""
    for cfg in (hf_config, getattr(hf_config, "text_config", None)):
        if cfg is None:
            continue
        value = (cfg.get("max_position_embeddings") if isinstance(cfg, dict)
                 else getattr(cfg, "max_position_embeddings", None))
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _default_max_blocks_per_seq(
    hf_config,
    block_size: int,
    ceiling: int = _DEFAULT_MAX_BLOCKS_PER_SEQ_CEILING,
    pool_tokens: int | None = None,
) -> int:
    """Derive the per-sequence block budget from the model's context window and
    from the KV pool that will hold it.

    ``max_blocks_per_seq * block_size`` is the hard cap on how long any one
    sequence can grow inside the engine — the C++ scheduler truncates the
    per-seq ``block_table`` to that many entries, and the attention kernel
    crashes on OOB reads past that point. The right default is therefore the
    model's actual context capability, not a hardcoded magic number.

    Two bounds, both derived, neither a constant:

    * ``ceil(max_position_embeddings / block_size)`` — what the checkpoint
      declares it can attend. The upper bound.
    * ``pool_tokens // block_size`` when the caller knows the KV pool it is
      sizing — **a sequence longer than the whole pool can never be served**, so
      a cap above it buys nothing and costs the per-seq shapes that follow it
      (the ``block_table`` width, the CSR per-step tensor, the chunk-graph
      context ladder, and the reserve ``_v41_runtime_reserve`` prices off
      ``max_blocks_per_seq * block_size``).

    Falls back to a conservative constant if the config declares no context
    window, and caps at ``ceiling`` either way.

    UNMEASURED, and the reason the autobench contracts still pass the flag by
    hand: a third bound belongs here, on what the graph reserve the
    cap buys is worth against the KV pool it takes. DeepSeek-V4-Flash declares
    ``max_position_embeddings = 1048576``, so it derives 8,192 blocks at
    block 128 where the contracts pin 2,126, and spent
    3,286 MiB per GPU on a chunk-graph family capped at 272,128 tokens. Which
    of the two serves more tokens per second has never been run. Until that A/B
    exists this function must not invent the threshold.
    """
    max_pos = _declared_context_window(hf_config)
    if max_pos is None:
        return _DEFAULT_MAX_BLOCKS_PER_SEQ_FALLBACK
    blocks = math.ceil(max_pos / block_size)
    if isinstance(pool_tokens, int) and pool_tokens > 0:
        blocks = min(blocks, max(1, pool_tokens // block_size))
    return min(blocks, ceiling)


_DEFAULT_GPU_MEMORY_UTILIZATION = 0.85
"""Fraction of *total* GPU memory used when the card's size is unknown (no CUDA,
or a caller without a memory probe). With a probe, `default_gpu_memory_utilization`
picks the fraction from the card's size."""


def default_gpu_memory_utilization(total_bytes: int) -> float:
    """The fraction of total GPU memory TND fills when ``--gpu-memory-utilization``
    is not set: weights, KV pool, workspace and graph pool together.

    The rest stays free for what startup cannot measure: the CUDA context, NCCL
    and library workspaces allocated later, allocator fragmentation. Most of that
    does not grow with the card, so a bigger card keeps a smaller share free:
    ``free share = 0.324 / GiB ** 0.25``. That gives 0.85 on a 24 GB L4, 0.89 on an
    80 GB H100, 0.91 on a B200 and 0.92 on a B300, vLLM's setting in the V4
    benchmark. Clamped to [0.5, 0.95]."""
    gib = total_bytes / 2**30
    if gib <= 0:
        return _DEFAULT_GPU_MEMORY_UTILIZATION
    return round(min(0.95, max(0.5, 1.0 - 0.324 / gib ** 0.25)), 3)


_AUTO_BLOCKS_FALLBACK = 4096
"""Static block count used when auto-sizing is requested but cannot run — no
CUDA, ``torch.cuda.mem_get_info`` raises, or the probe returns nonsense. Equals
the prior hardcoded default so CPU-only tests and probe failures keep the old
behaviour instead of crashing."""


_AUTO_BLOCKS_FLOOR = 512
"""Lower clamp on the auto-derived block count. Below this the pool is too
small to admit a useful concurrency under the server's ``max_num_seqs``; if the
formula yields fewer (tiny card, huge model, huge workspace) the pool is raised
to this floor. The floor does NOT make the allocator fail: the raised pool fits
in whatever memory is free (``compute_auto_num_gpu_blocks`` logs a WARNING), so
the server boots with a small pool. ``TND_REQUIRE_KV_POOL=1`` turns that into an
error.

One exception, at start-up (`start_pool_refusal`): when no share of the card is kept
and even the whole card cannot pay for the floor beside the measured reserves, the
runner refuses instead. That is the test the pre-load fit check makes
(``csrc/serve_auto/serving_profile.cpp:check_fit``), so the two agree."""


def util_share_starves_pool(*, total_bytes: int, used_bytes: int, reserve_bytes: int,
                            per_block_bytes: int, util: float,
                            floor: int = _AUTO_BLOCKS_FLOOR) -> bool:
    """Whether the budget ``total * util - used - reserve`` pays for fewer than ``floor``
    blocks of ``per_block_bytes``: the case where `compute_auto_num_gpu_blocks` would raise
    the pool to the floor. Pure arithmetic, the same terms that function uses."""
    if per_block_bytes <= 0:
        return False
    for_kv = int(total_bytes * util) - int(used_bytes) - int(reserve_bytes)
    return for_kv < int(floor) * int(per_block_bytes)


def start_pool_refusal(*, total_bytes: int, used_bytes: int, reserve_bytes: int,
                       per_block_bytes: int, block_size: int, keeps_util_share: bool,
                       floor: int = _AUTO_BLOCKS_FLOOR) -> str | None:
    """The reason the runner stops at start-up, or None when it starts.

    It stops when no share of the card is kept (`kv_growth.kv_growth_keeps_util_share`
    False: one GPU, no operator ``--gpu-memory-utilization``) and the whole card, less what
    is in use and the measured reserves, cannot hold ``floor`` blocks. The pre-load fit
    check (``check_fit``) refuses on the same terms, with estimates instead of measurements.

    Before this, such a start raised the pool to the floor anyway and mapped it over the
    memory the graph captures needed. Qwen3-4B on one 12 GB RTX 5070 (2026-12-17)
    showed what that costs: the decode graphs
    ran out of memory, 0 of 2,029 decode steps replayed a graph, and c1 ran at 12.5 tok/s
    against 41.6 on a 16 GB RTX 5080. (That card had room at the whole card: the refusal
    did not fire; `start_pool_utilization` fixes it.) A kept share keeps the old floor
    contract: the operator chose the share, and ``TND_REQUIRE_KV_POOL=1`` is the switch."""
    if keeps_util_share or per_block_bytes <= 0:
        return None
    if not util_share_starves_pool(total_bytes=total_bytes, used_bytes=used_bytes,
                                   reserve_bytes=reserve_bytes, per_block_bytes=per_block_bytes,
                                   util=1.0, floor=floor):
        return None
    gib = 1024 ** 3
    left = int(total_bytes) - int(used_bytes) - int(reserve_bytes)
    return (f"the model does not fit this GPU with a usable KV pool: the whole card "
            f"{total_bytes / gib:.2f} GiB - in use {used_bytes / gib:.2f} GiB (weights and "
            f"start-up state) - measured reserves {reserve_bytes / gib:.2f} GiB (graph captures, "
            f"attention workspaces, one prompt step) leaves {left / gib:.2f} GiB, below the "
            f"smallest pool the engine starts with: {floor} blocks x {block_size} tokens = "
            f"{floor * per_block_bytes / gib:.2f} GiB. Use more GPUs (tensor parallelism), a "
            f"GPU with more memory, or a smaller model.")


def start_pool_utilization(util: float, *, holds_request_state: bool,
                           keeps_util_share: bool, util_starves: bool = False) -> float:
    """The utilization the start-up pool is priced at (`compute_auto_num_gpu_blocks`).

    ``util`` unchanged, except for a model that holds a fixed state per request slot
    outside the KV blocks (Qwen3.5/3.6-MoE linear attention, ``holds_request_state``)
    when the GPU share outside ``util`` is not kept (``keeps_util_share`` False,
    `kv_growth.kv_growth_keeps_util_share`): then 1.0.

    Why: the state is allocated before the pool is priced, so ``used_bytes`` holds
    weights AND state, and ``default_gpu_memory_utilization`` never priced that state.
    Qwen3.6-35B-A3B on one 80 GB H100 (build 48673281227, BF16): 65.39 GiB of weights
    plus 6.47 GiB of state is 77.2e9 B against a budget of 0.89 x 85.0e9 = 75.7e9 B,
    so the pool started at the floor of 512 blocks while 7.8e9 B were free, and
    `Grower.settle` later grew it to 18,408 free blocks. With the share not kept,
    `Grower` takes every free byte beyond one prompt step anyway
    (`kv_growth.measured_growth_bytes`), so the cap only decides the first map. At 1.0
    the budget is the card, and the pool is ``free - reserve``: never beyond free memory.
    A kept share (an operator's util, EP, TP) is a cap and stays.

    The same holds for any model when ``util_starves`` (`util_share_starves_pool`): the
    util budget pays for fewer than the floor's blocks, so the floor would be mapped over
    the captures' memory. Qwen3-4B on one 12 GB RTX 5070 (2026-12-17): budget 9.5 GiB
    (11.5 x 0.82) - used 9.3 GiB - reserves 0.8 GiB = -0.6 GiB, so the pool went to the
    floor of 512 blocks, the decode graphs then ran out of memory, and 0 of 2,029 decode
    steps replayed a graph. At 1.0 the same numbers price about 650 blocks. A model with
    no request state whose util budget pays the floor keeps ``util``: its start-up pool is
    unchanged."""
    if (holds_request_state or util_starves) and not keeps_util_share:
        return 1.0
    return util


def first_map_keeps_captures(util: float, pool_util: float, keeps_util_share: bool) -> bool:
    """Whether the first KV map leaves the graph captures' price unmapped
    (`kv_growth.first_map_blocks`, its ``keep_util_share`` argument).

    True under a kept GPU share, and True when `start_pool_utilization` lifted the pool
    from ``util`` to 1.0. A lifted pool takes every free byte beyond the probe's reserve
    (`setup` + prompt step). Qwen3.6-35B-A3B on one 80 GB H100 (2026-12-11, build commit
    1abb5a0b2, BF16): the pool mapped 13,396 blocks (4.09 GiB) and left 1.43 GiB free. The
    captures priced at 1.99 GiB and the FlashInfer prefill workspace then ran out of
    memory, and start-up ended in `_measure_serve_step`. The captures took more than their
    price, as they did on 4x B300 EP4 (`first_map_blocks`). Leaving the price unmapped
    first lets `Grower.settle` map the rest after the last capture."""
    return bool(keeps_util_share) or pool_util != util


class KVPoolStarved(RuntimeError):
    """The KV pool is smaller than the operator required (``TND_REQUIRE_KV_POOL=1``
    or ``TND_MIN_KV_POOL_TOKENS``)."""


_AUTO_CUDA_GRAPH_POOL_BYTES = 512 * 1024 * 1024
"""Headroom reserve for the decode CUDA-graph shared memory pool. The captured
graphs (buckets [1,2,4,8,16,32,64,128]) replay against persistent static input
buffers + the per-bucket captured activations; the pool peaks at a few hundred
MB for a 1.5B-class model. 512 MB is a measured-safe reserve on A100 for
Qwen2.5-1.5B with all buckets captured. Folded into the safety headroom so the
auto pool never collides with graph capture."""


_AUTO_ACTIVATION_HEADROOM_BYTES = 1024 * 1024 * 1024
"""Headroom reserve for transient peak activations during a full
``max_num_batched_tokens`` prefill (the hidden-state + MLP intermediate tensors
the forward allocates and frees each step, not captured by a steady-state mem
probe taken right after weight load). 1 GB is measured-safe on A100 for a
1.5B model at max_num_batched_tokens=8192 with c=64 concurrent decode. This is
the term that, if under-budgeted, OOMs at c=64/in=500/out=500 once graphs are
captured AND a coalesced prefill burst lands on top."""


def _prompt_graph_reserve_bytes(max_blocks_per_seq: int, max_num_batched_tokens: int) -> int:
    """Bytes the prompt CUDA graph holds when L1-C dual-stream overlap is on
    (``PrefillCUDAGraphRunner``, plan W2.5), predicted from the same inputs the runner sizes
    itself from:

      * its own FlashInfer workspace: `_fi_workspace_bytes` for ``PROMPT_GRAPH_ROWS + 1`` rows
        and the top token bucket (the step's prompt budget, ``max_num_batched_tokens``);
      * its graph pool, which keeps the transients of one forward at the top bucket: the same
        bytes `_AUTO_ACTIVATION_HEADROOM_BYTES` reserves for a full prompt step.

    It replaces a fixed 768 MB, measured on A100 for Qwen2.5-1.5B with the old single-row graph
    (buckets up to 2,048 tokens, a fixed 512 MB workspace). The new graph's buckets reach the
    whole prompt budget, so that figure no longer describes it. UNMEASURED: the memory probe
    (`GenerationModelRunner._measure_memory`) measures the real pool on CUDA; this prediction
    serves the analytic sizers only (`compute_auto_num_gpu_blocks`, `tnd.harness.sizing`)."""
    from tnd.prefill_cuda_graph import PROMPT_GRAPH_ROWS
    return (_fi_workspace_bytes(PROMPT_GRAPH_ROWS + 1, max_blocks_per_seq, max_num_batched_tokens)
            + _AUTO_ACTIVATION_HEADROOM_BYTES)


_V41_GRAPH_BUDGET_FRAC_UNMEASURED = 0.10
"""Share of DeepSeek-V4.1's KV pool bytes that the auto decode-graph context ladder may hold.
UNMEASURED: PR #1416 (2026-12-28) chose it from CPU arithmetic only. A B200 and B300 sweep of
``benchmarks/bench_v41_graph_ctx.py`` (decode ms/step and KV slots per rank) would set it."""


def v41_graph_ctx_decision() -> tuple[str, str]:
    """How DeepSeek-V4.1's decode-graph context buckets are chosen, and why.

    ``"fixed"``: develop's list ``4096,8192,16384,32768``, or an explicit
    ``TND_V41_GRAPH_CTX`` list. Past the largest bucket a decode step runs eager.
    ``"auto"``: power-of-2 buckets past 32,768, bounded by the KV pool
    (`deepseek_v41_graphs.auto_ctx_buckets`). Only ``TND_V41_GRAPH_CTX=auto`` selects it."""
    raw = os.environ.get("TND_V41_GRAPH_CTX")
    if raw is not None and raw.strip().lower() == "auto":
        return "auto", "TND_V41_GRAPH_CTX=auto (explicit A/B override)"
    if raw is not None:
        return "fixed", f"TND_V41_GRAPH_CTX={raw} (explicit A/B override)"
    return "fixed", ("UNMEASURED: the auto ladder past 32,768 tokens has CPU tests only (PR #1416, "
                     "2026-12-28); a B200/B300 A/B of decode ms/step at >32k contexts against "
                     "4096..32768 (bench_v41_graph_ctx.py, full matrix) would flip it")


def v41_graph_budget_frac_decision() -> tuple[float, str]:
    """The share of the KV pool bytes the auto ladder's decode-graph pool may take, and why.

    A set ``TND_V41_GRAPH_BUDGET_FRAC`` wins; it must be a float in ``(0, 1]``."""
    raw = os.environ.get("TND_V41_GRAPH_BUDGET_FRAC", "").strip()
    if raw:
        try:
            frac = float(raw)
        except ValueError as exc:
            raise ValueError(f"TND_V41_GRAPH_BUDGET_FRAC={raw!r}; expected a float in (0, 1]") from exc
        if not math.isfinite(frac) or frac <= 0.0 or frac > 1.0:
            raise ValueError(f"TND_V41_GRAPH_BUDGET_FRAC={raw!r}; expected a float in (0, 1]")
        return frac, f"TND_V41_GRAPH_BUDGET_FRAC={raw} (explicit A/B override)"
    return _V41_GRAPH_BUDGET_FRAC_UNMEASURED, (
        f"UNMEASURED: {_V41_GRAPH_BUDGET_FRAC_UNMEASURED} of the KV pool is PR #1416's CPU-arithmetic "
        "choice (2026-12-28); a B200/B300 sweep of graph pool against KV slots would set it")


def v41_graph_planner_decision() -> tuple[bool, str]:
    """Whether DeepSeek-V4.1's decode and chunk graph banks register with the C++ GraphPlanner
    (`tnd.graph_family.PlannerHost`), and why. A set ``TND_V41_GRAPH_PLANNER`` (``0`` or ``1``)
    wins. Read once at load, never per step."""
    raw = os.environ.get("TND_V41_GRAPH_PLANNER", "")
    if raw:
        if raw not in ("0", "1"):
            raise ValueError(f"TND_V41_GRAPH_PLANNER={raw!r}; expected '0' or '1'")
        return raw == "1", f"TND_V41_GRAPH_PLANNER={raw} (explicit A/B override)"
    return False, ("UNMEASURED: V4.1 decode through the GraphPlanner has CPU tests only (PR #1416, "
                   "2026-12-28); a one-GPU and EP4 A/B of decode ms/step with and without it "
                   "would flip it")


def _resolve_compute_dtype_size(dtype: "object") -> int:
    """Bytes per element for the resolved compute dtype. fp16/bf16 = 2, fp32 = 4.

    Accepts a ``torch.dtype``, a dtype-like with ``.itemsize``, or a string
    ('float16'/'fp16'/'half', 'bfloat16'/'bf16', 'float32'/'fp32'/'float').
    Falls back to 2 (the bf16/fp16 default the engine runs in) for anything
    unrecognised so the formula never divides by an absurd element size.
    """
    itemsize = getattr(dtype, "itemsize", None)
    if isinstance(itemsize, int) and itemsize > 0:
        return itemsize
    s = str(dtype).lower()
    if "32" in s or s in ("float", "fp32"):
        return 4
    return 2  # fp16 / bf16 / half / anything else


def _v4_ratios(hf_config) -> Optional[list]:
    """DeepSeek-V4 per-layer ``compress_ratios`` for ``hf_config``, or ``None``.

    Thin alias over the ONE canonical helper, :func:`tnd.kv_cache.v4_ratios_sliced`
    (which recovers the field from ``config.json`` when the HF config class
    dropped it, and slices to ``num_hidden_layers`` so the trailing MTP entry
    cannot over-charge the pool budget by ~11.9%). ``tnd.kv_cache`` imports
    only torch at module scope, so this lazy import cannot cycle.
    """
    from tnd.kv_cache import v4_ratios_sliced
    return v4_ratios_sliced(hf_config)


def _v4_window_row_bytes(head_dim: int, rope_head_dim: int, dtype_size: int) -> int:
    """Bytes one V4 window slot costs. The twin of
    `V4ForCausalLM._window_row_bytes`, through the same format
    (`tnd.kv_spec.format_entry_bytes`); `tests/test_config_v4_budget.py` pins
    them together."""
    from tnd.kv_spec import FP8_SPLIT, NATIVE, format_entry_bytes
    from tnd.models.deepseek_v4_paged_window import window_fp8_enabled
    dt = _dtype_of_size(dtype_size)
    fmt = FP8_SPLIT if window_fp8_enabled() else NATIVE
    return int(format_entry_bytes(fmt, head_dim, dtype=dt, rope=int(rope_head_dim or 0)))


def _dtype_of_size(dtype_size: int):
    import torch
    return {1: torch.float8_e4m3fn, 2: torch.bfloat16, 4: torch.float32}[int(dtype_size)]


def _config_cache_spec(hf_config, dtype_size: int, mla=None):
    """The cache spec (`tnd.kv_spec`) an HF config describes, before any model
    exists: DeepSeek-V4 (``compress_ratios``), MLA (``kv_lora_rank``), or dense.

    V4 here is the RIG layout this function has always priced: the window for
    ``num_hidden_layers`` rows (no MTP row), every ratio's fp32 softmax state per
    block, no MXFP4 copies. A server sizes V4 from `V4ForCausalLM.kv_cache_spec`
    or `v4_cache_spec_from_config` instead, which know the request slots."""
    from tnd.kv_spec import (NATIVE, FP8_SPLIT, dense_cache_spec_from_config,
                             mla_cache_spec_from_config, v4_cache_spec)
    dt = _dtype_of_size(dtype_size)
    num_layers = hf_config.num_hidden_layers
    ratios = _v4_ratios(hf_config)
    if ratios:
        from tnd.models.deepseek_v4_paged_window import window_fp8_enabled
        head_dim = getattr(hf_config, "head_dim", None) or (
            hf_config.hidden_size // hf_config.num_attention_heads)
        index_head_dim = int(getattr(hf_config, "index_head_dim", 128) or 128)
        rope_head_dim = int(getattr(hf_config, "qk_rope_head_dim", 0) or 0)
        counts: dict[int, int] = {}
        for r in ratios:
            if r > 0:
                counts[r] = counts.get(r, 0) + 1
        return v4_cache_spec(
            n_window_rows=num_layers, head_dim=head_dim, rope_dim=rope_head_dim,
            ratio_counts=counts, index_head_dims={4: index_head_dim} if 4 in counts else {},
            dtype=dt, window_format=FP8_SPLIT if window_fp8_enabled() else NATIVE,
            hca_state_in_blocks=True)
    if mla is not None and getattr(mla, "kv_lora_rank", 0):
        return mla_cache_spec_from_config(hf_config, dtype=dt, kv_lora_rank=mla.kv_lora_rank,
                                          qk_rope_head_dim=mla.qk_rope_head_dim)
    if (getattr(hf_config, "kv_lora_rank", 0) or 0) > 0:
        return mla_cache_spec_from_config(hf_config, dtype=dt)
    # gpt-oss's window ring: the block pool holds the full layers only; the window
    # layers' KV sits in a fixed pool per request outside the blocks
    # (`tnd.kv_spec.window_ring_cache_spec`).
    from tnd.kv_spec import window_ring_cache_spec, window_ring_layout
    ring = window_ring_layout(hf_config)
    if ring is not None:
        return window_ring_cache_spec(
            ring, num_kv_heads=getattr(hf_config, "num_key_value_heads",
                                       hf_config.num_attention_heads),
            head_dim=getattr(hf_config, "head_dim",
                             hf_config.hidden_size // hf_config.num_attention_heads),
            dtype=dt)
    return dense_cache_spec_from_config(hf_config, dtype=dt)


def _per_block_kv_bytes(
    hf_config,
    block_size: int,
    dtype_size: int,
    mla=None,
) -> int:
    """Bytes one KV block consumes across all layers: the bytes per block of the
    cache spec the config describes (`_config_cache_spec`).

    Standard GQA/MHA::

        num_hidden_layers * 2 (K&V) * num_key_value_heads * head_dim
            * block_size * dtype_size

    gpt-oss with its window ring (`tnd.kv_spec.window_ring_layout`): the same,
    over the full-attention layers only; the window layers' ring pool is a fixed
    store outside the blocks.

    MLA (DeepSeek-V2/V3 latent KV — a *single* latent per token, NOT a K/V
    pair)::

        num_hidden_layers * (kv_lora_rank + qk_rope_head_dim)
            * block_size * dtype_size

    DeepSeek-V4 (per-layer CSA/HCA compression — ``compress_ratios``)::

        per token (pools + indexer arena):
            sum over layers with ratio r>0 of
                head_dim * dtype_size // r            (compressed-KV pool entry)
                + index_head_dim * dtype_size // 4    (ratio-4 indexer arena)
        per block (capacity-scaled, NOT per-token):
            + num_hidden_layers * block_size * head_dim * dtype_size
                                                   (V4PagedWindow arena)
            + sum over ratios of n_at_ratio * coff * head_dim * 3 * 4
                                                   (fp32 m/l/acc ring; 3 bufs
                                                    x 4 B; coff=2 on ratio 4)
            + n_csa * 2 * index_head_dim * 3 * 4     (indexer-lane m/l/acc ring)

    ``head_dim`` falls back to ``hidden_size // num_attention_heads`` and
    ``num_key_value_heads`` to ``num_attention_heads`` exactly as
    ``BaseModelRunner.__init__`` resolves them, so the budgeted per-block bytes
    match the tensor ``PagedKVCache`` / ``MLAPagedKVCache`` actually allocate.
    """
    return _config_cache_spec(hf_config, dtype_size, mla=mla).bytes_per_block(block_size)


def _auto_safety_headroom_bytes(
    max_batch_size: int,
    max_blocks_per_seq: int,
    max_num_batched_tokens: int,
) -> int:
    """Bytes to hold back from the KV pool for everything that is NOT KV cache
    but lives in the same util budget after weights load:

      * the FlashInfer plan + paged-prefill ``batch_prefill_tmp_v`` workspace
        (``_fi_workspace_bytes``; floors at 256 MB when a prefill cap is given,
        scales with ``max_num_batched_tokens``),
      * the decode CUDA-graph shared memory pool (all buckets captured),
      * transient peak activations during a full prefill.

    Summed (not max'd): all three are live simultaneously at the worst moment —
    a coalesced prefill burst running while the graph pool is resident and the
    workspace is planned. This is the term TUNED on the real A100 so the auto
    pool does not OOM at c=64 / in=500 / out=500 with all CUDA-graph buckets
    captured.
    """
    fi_workspace = _fi_workspace_bytes(
        max_batch_size, max_blocks_per_seq, max_num_batched_tokens,
    )
    total = (
        fi_workspace
        + _AUTO_CUDA_GRAPH_POOL_BYTES
        + _AUTO_ACTIVATION_HEADROOM_BYTES
    )
    # L1-C dual-stream overlap (default ON) adds a SECOND FlashInfer prefill
    # workspace (the prefill runner no longer shares the decode runner's
    # workspace — see model_runner_base.py) plus the per-bucket prefill
    # CUDA-graph pool. Reserve both so the auto-sized KV pool leaves room and
    # does not OOM with overlap on by default. Opt out (TND_OVERLAP_MODE=0)
    # removes both terms, restoring the baseline (larger) KV pool.
    if overlap_enabled():
        total += fi_workspace  # prefill runner's own workspace
        total += _prompt_graph_reserve_bytes(max_blocks_per_seq, max_num_batched_tokens)
    return total


def compute_auto_num_gpu_blocks(
    hf_config,
    block_size: int,
    dtype,
    free_bytes: int,
    total_bytes: int,
    used_bytes: int,
    *,
    gpu_memory_utilization: float | None = None,
    max_batch_size: int = 64,
    max_blocks_per_seq: int = 128,
    max_num_batched_tokens: int = 0,
    mla=None,
    floor: int = _AUTO_BLOCKS_FLOOR,
    ceiling: int | None = None,
    per_block_bytes: int | None = None,
    require_pool: bool | None = None,
    min_pool_tokens: int | None = None,
    reserve_bytes: int | None = None,
) -> int:
    """vLLM/SGLang-style KV-pool auto-sizer.

    ``reserve_bytes`` replaces the safety headroom with what the runner measured
    at startup (``tnd.memory_probe``): the prefill transient plus everything the
    graph captures and attention runners hold. ``used_bytes`` is then the device
    memory in use once the probe released its pool.

    ``per_block_bytes`` replaces the HF-config formula when the model owns its
    own KV arenas (DeepSeek-V4: window pool + compressor accumulators + entries,
    reported by ``model.kv_bytes_per_block(block_size)``); the generic formula
    would size the pool for a cache the model never reads.

    Given a *post-weight-load* memory probe (``torch.cuda.mem_get_info`` ->
    ``(free, total)``; ``used = total - free`` already includes model weights),
    return how many KV blocks fit inside the utilization budget::

        budget   = total_bytes * gpu_memory_utilization
        for_kv   = budget - used_bytes - safety_headroom
        n_blocks = floor(for_kv / per_block_kv_bytes)

    clamped to ``[floor, ceiling]``. ``used_bytes`` must be measured *after* the
    model weights are resident so the budget already accounts for them; the
    safety headroom (``_auto_safety_headroom_bytes``) then covers the
    FlashInfer workspace, the CUDA-graph pool, and peak activations on top.

    Returns ``floor`` (not a crash) when the budget is exhausted: the pool is
    raised to ``floor`` and the server boots with it, after a WARNING.

    Two opt-in guards raise ``KVPoolStarved`` instead (the arguments default to
    the env vars, so a contract sets them without a code change):

    * ``require_pool`` / ``TND_REQUIRE_KV_POOL=1``: raise when the budget did not
      pay for ``floor`` blocks.
    * ``min_pool_tokens`` / ``TND_MIN_KV_POOL_TOKENS=N``: raise when the final
      pool holds fewer than N token slots.

    Neither is on by default: a pool smaller than the model's maximum context is
    normal (DeepSeek-V4-Flash at 0.85 holds about 810k tokens of a 1M context).
    """
    dtype_size = _resolve_compute_dtype_size(dtype)
    if per_block_bytes is not None:
        per_block = int(per_block_bytes)
    else:
        per_block = _per_block_kv_bytes(hf_config, block_size, dtype_size, mla=mla)
    if per_block <= 0:
        return floor

    if gpu_memory_utilization is None:
        gpu_memory_utilization = default_gpu_memory_utilization(total_bytes)
    budget = int(total_bytes * gpu_memory_utilization)
    headroom = (int(reserve_bytes) if reserve_bytes is not None else
                _auto_safety_headroom_bytes(
                    max_batch_size, max_blocks_per_seq, max_num_batched_tokens))
    # No V4-specific reserve: every storage the V4 serving path allocates —
    # per-token pools + indexer arena, the block-addressed V4PagedWindow
    # arena, and the fp32 compressor m/l/acc rings — is priced INSIDE
    # ``per_block`` (see ``_per_block_kv_bytes``). The old
    # ``num_hidden_layers * window * head_dim * dtype_size * max_batch_size``
    # subtraction modeled a per-sequence sliding-window ring that the serving
    # path never allocates (the live window IS the block-addressed arena), so
    # it was double-counting nothing real and is gone.
    for_kv = budget - used_bytes - headroom

    if require_pool is None:
        require_pool = os.environ.get("TND_REQUIRE_KV_POOL", "0") == "1"
    if min_pool_tokens is None:
        raw_min = os.environ.get("TND_MIN_KV_POOL_TOKENS", "").strip()
        if raw_min and not raw_min.isdigit():
            raise ValueError(f"TND_MIN_KV_POOL_TOKENS={raw_min!r} is not a token count")
        min_pool_tokens = int(raw_min) if raw_min else 0

    def _warn_floor(fits: int) -> None:
        # The floor keeps a starved server running, but the budget did not pay
        # for it: one benchmark run served 4 SWE-bench prompts at a
        # time from 512 blocks with 94.6 GiB of the GPU free, and nothing said
        # so. The benchmark contract asserts this line is absent.
        logger.warning(
            "KV pool at the floor: the budget fits %d blocks, raised to the "
            "floor of %d (%d tokens). budget %.1f GiB (total %.1f GiB x util "
            "%.2f) - used %.1f GiB (weights and model reserves) - headroom "
            "%.1f GiB = %.1f GiB for KV at %.2f MiB per block. With "
            "--gpu-memory-utilization set by hand, raise it: the runner's "
            "'the floor wins' line names the value that pays for the floor. "
            "Otherwise this is an engine defect, not a setting to raise: "
            "auto-config sizes the budget, so find what holds 'used'. A [TND-MEM] line whose 'reserved' far "
            "exceeds 'torch' is memory the allocator holds and cannot return "
            "(a gpt-oss run: 12.29 GiB from repacking experts on "
            "the GPU).",
            fits, floor, floor * block_size, budget / 2**30,
            total_bytes / 2**30, gpu_memory_utilization, used_bytes / 2**30,
            headroom / 2**30, for_kv / 2**30, per_block / 2**20,
        )
        if require_pool:
            raise KVPoolStarved(
                f"TND_REQUIRE_KV_POOL=1: the budget fits {fits} blocks, below the "
                f"floor of {floor} ({floor * block_size} tokens). Raise "
                f"--gpu-memory-utilization, lower --max-num-batched-tokens, or "
                f"add GPUs.")

    def _check_min_tokens(blocks: int) -> int:
        if min_pool_tokens and blocks * block_size < min_pool_tokens:
            raise KVPoolStarved(
                f"TND_MIN_KV_POOL_TOKENS={min_pool_tokens}: the pool holds "
                f"{blocks * block_size} tokens ({blocks} blocks of {block_size}). "
                f"Raise --gpu-memory-utilization, lower --max-num-batched-tokens, "
                f"or add GPUs.")
        return int(blocks)

    if for_kv <= 0:
        _warn_floor(0)
        return _check_min_tokens(floor)

    n_blocks = for_kv // per_block
    if n_blocks < floor:
        _warn_floor(n_blocks)
        n_blocks = floor
    if ceiling is not None and n_blocks > ceiling:
        n_blocks = ceiling
    return _check_min_tokens(n_blocks)


@dataclass
class CacheConfig:
    """KV cache configuration."""
    # ``None`` (or ``0``) => AUTO: size the pool to ``gpu_memory_utilization``
    # of total GPU memory after the model weights load (vLLM/SGLang style — see
    # ``compute_auto_num_gpu_blocks``). A positive int forces a static pool.
    # The library default is AUTO; falls back to ``_AUTO_BLOCKS_FALLBACK`` when
    # no CUDA / the mem probe fails, so CPU-only tests keep working.
    num_gpu_blocks: Optional[int] = None
    block_size: int = 16
    enable_prefix_caching: bool = True
    sliding_window: int = 0  # 0 = disabled; >0 = window size in tokens
    # KV cache storage dtype.
    #  - "auto"        : follow the model compute dtype (today's behavior; bit-identical).
    #  - "fp8_e4m3fn"  : pack K/V as float8_e4m3fn (halves memory_bytes()). P1 ships the
    #                    config + alloc scaffold ONLY — kernel quantize-on-write and
    #                    fp8 decode are P2/P3.
    kv_cache_dtype: Literal["auto", "fp8_e4m3fn"] = "auto"

    # Auto-sizing target: fraction of total GPU memory for weights + KV pool +
    # workspace + graph pool. Ignored when ``num_gpu_blocks`` is an explicit int.
    # ``None`` => `default_gpu_memory_utilization` of the card's size.
    gpu_memory_utilization: Optional[float] = None


@dataclass
class SchedulerConfig:
    """Scheduler configuration."""
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    scheduling_policy: str = "fcfs"  # "fcfs" or "priority"
    # Chunked prefill: per-STEP budget for prefill-class tokens. 0 = off.
    # Default OFF, matching the tnd-serve path. This was 8192 while the
    # pybind setter was a no-op stub, i.e. the value never reached the
    # scheduler; it is live as of the chunked-prefill-for-GENERATE work, and
    # the H100 sweep measured every budget (512/1024/2048) BELOW unchunked
    # (chunked-prefill review, 2026-07-29).
    # At 8192 it was non-binding only because max_num_batched_tokens is also
    # 8192; raising that (the high-concurrency bench uses 16384) would have
    # silently enabled a measured-negative configuration.
    max_prefill_tokens: int = 0
    # Prefill-admission cap: at most this many requests in their prompt phase
    # at once (chunked continuations included); the rest wait in arrival
    # order. 0 = off. Measured need on DeepSeek-V4-Flash with 14k-token
    # prompts (the V4 long-prompt study, 2026-10-12): a 512-block pool
    # completed 25/25/28 requests at c16/c32/c64, an 8,354-block pool 31/14/0,
    # because the pool size was the only admission limit.
    max_prefill_seqs: int = 0
    eviction_policy: str = "lru"  # "lru", "lrfu", "newest", "priority", "largest"
    # LRFU only:
    # half-life in scheduler steps, and whether the key adds log2(1 + 1/depth).
    eviction_half_life: float = 4096.0
    eviction_depth: bool = True
    # KV admission (the C++ ServeLoop's admission policy).
    # enable_lpm_scheduling = longest-prefix-match admission: Phase 1.5 reorders the
    #   waiting queue so requests with the most cached blocks run first;
    # kv_fit_cap = admit while the running requests' reserved blocks fit the pool;
    # kv_fit_cap_linger_steps = steps a finished request's cached blocks stay counted
    #   in the cap;
    # None = auto (resolve_kv_admission): LPM + fit cap + linger 1 when prefix
    # caching is on and this engine owns its KV and its queue alone (no
    # TND_TP_WORLD_SIZE / TND_EP_WORLD_SIZE above 1); all off otherwise. The same
    # rule as tnd.serve (serve.resolve_kv_admission_auto) and the C++ ServeLoop
    # (kv_admission_auto_on). An explicit True/False/int always wins.
    # lpm_age_steps = steps after which a waiting request goes ahead of every LPM hit;
    # lpm_hold = a waiting request holds the cached blocks its LPM probe found. Both off.
    enable_lpm_scheduling: Optional[bool] = None
    kv_fit_cap: Optional[bool] = None
    kv_fit_cap_linger_steps: Optional[int] = None
    lpm_age_steps: int = 0
    lpm_hold: bool = False
    # Stay set: None = on
    # whenever LPM and the fit cap are on. kv_stay_rounds = the rotation bound in
    # rounds (0 = no rotation, the measured default).
    kv_stay_set: Optional[bool] = None
    kv_stay_rounds: float = 0.0
    # Scheduler policies of §19 and the adaptive LRFU
    # half-life. None = the decision functions below decide (off until a GPU A/B
    # measures them); an explicit True/False wins.
    # lpm_linear_aging = Phase 1.5 ages a waiting request's LPM key linearly
    #   instead of the one step at lpm_age_steps (needs LPM);
    # kv_gpu_fit_arrival_order = arrival order when row-bound and the demand fits
    #   the GPU pool alone (needs the fit cap, caching, and LPM or the stay set);
    # kv_row_bound_aging = the fair-share bound counts min(m_kv, max_num_seqs)
    #   residents (needs the fit cap, caching and LPM);
    # eviction_adaptive_half_life = LRFU derives H from returning conversations.
    lpm_linear_aging: Optional[bool] = None
    kv_gpu_fit_arrival_order: Optional[bool] = None
    kv_row_bound_aging: Optional[bool] = None
    eviction_adaptive_half_life: Optional[bool] = None


KV_ADMISSION_AUTO_LINGER_STEPS = 1


def _world_from_env(name: str) -> int:
    try:
        return int(os.environ.get(name, "1") or 1)
    except ValueError:
        return 1


def resolve_kv_admission(scheduler: "SchedulerConfig", enable_prefix_caching: bool,
                         single_engine: Optional[bool] = None) -> tuple:
    """(lpm, fit_cap, linger_steps) for the in-process engine.

    A field left None takes the auto value: on (linger 1) when prefix caching is
    on and one engine owns its KV and its queue; off otherwise. ``single_engine``
    None reads TND_TP_WORLD_SIZE / TND_EP_WORLD_SIZE (> 1 = not single)."""
    if single_engine is None:
        # The same three conditions as tnd.serve's kv_admission_layout_reason and
        # the C++ ServeLoop's kv_admission_auto_on: no TP, no EP, no EP convoy
        # (a world of 1 attaches it only with TND_EP_WORLD1=1).
        convoy_of_one = (os.environ.get("TND_EP_WORLD_SIZE", "").strip() == "1"
                         and os.environ.get("TND_EP_WORLD1") == "1")
        single_engine = (_world_from_env("TND_TP_WORLD_SIZE") <= 1
                         and _world_from_env("TND_EP_WORLD_SIZE") <= 1
                         and not convoy_of_one)
    auto = bool(enable_prefix_caching) and bool(single_engine)
    lpm = auto if scheduler.enable_lpm_scheduling is None else bool(scheduler.enable_lpm_scheduling)
    fit = auto if scheduler.kv_fit_cap is None else bool(scheduler.kv_fit_cap)
    if scheduler.kv_fit_cap_linger_steps is None:
        linger = KV_ADMISSION_AUTO_LINGER_STEPS if (auto and fit) else 0
    else:
        linger = max(0, int(scheduler.kv_fit_cap_linger_steps))
    return lpm, fit, linger


_SECTION_19_UNMEASURED = (
    "UNMEASURED on a GPU: the CPU replay of 256 sessions on 128 rows cut the wait p99 "
    "from 450.7 to 77.7 steps; a GPU A/B over the "
    "full matrix on a develop DEB would turn it on"
)


def _scheduler_policy_decision(configured: Optional[bool], field_name: str,
                               env_name: str, environ=None) -> tuple[bool, str]:
    """One opt-in scheduler policy of §19, with its reason.

    Order: an explicit ``SchedulerConfig`` field wins; then ``env_name`` set to ``1``
    (on) or any other non-empty value (off), the A/B override; else off, as on develop,
    because no GPU run measured it. The C++ ServeLoop reads the same variable.
    ``environ`` defaults to ``os.environ``."""
    if configured is not None:
        return bool(configured), f"SchedulerConfig.{field_name}={bool(configured)} (explicit)"
    raw = (os.environ if environ is None else environ).get(env_name, "")
    if raw:
        return raw == "1", f"{env_name}={raw} (explicit A/B override)"
    return False, f"off, as on develop. {_SECTION_19_UNMEASURED}"


def lpm_linear_aging_decision(configured: Optional[bool] = None,
                              environ=None) -> tuple[bool, str]:
    """Whether Phase 1.5 ages LPM keys linearly (``TND_LPM_LINEAR_AGING``), and why."""
    return _scheduler_policy_decision(configured, "lpm_linear_aging", "TND_LPM_LINEAR_AGING",
                                      environ)


def kv_gpu_fit_arrival_order_decision(configured: Optional[bool] = None,
                                      environ=None) -> tuple[bool, str]:
    """Whether a row-bound queue whose demand fits the GPU pool seats in arrival order
    (``TND_KV_GPU_FIT_ARRIVAL_ORDER``), and why."""
    return _scheduler_policy_decision(configured, "kv_gpu_fit_arrival_order",
                                      "TND_KV_GPU_FIT_ARRIVAL_ORDER", environ)


def kv_row_bound_aging_decision(configured: Optional[bool] = None,
                                environ=None) -> tuple[bool, str]:
    """Whether the fair-share bound caps its residents at max_num_seqs
    (``TND_KV_ROW_BOUND_AGING``), and why."""
    return _scheduler_policy_decision(configured, "kv_row_bound_aging", "TND_KV_ROW_BOUND_AGING",
                                      environ)


def eviction_adaptive_half_life_decision(configured: Optional[bool] = None,
                                         environ=None) -> tuple[bool, str]:
    """Whether LRFU derives its half-life H from returning conversations, and why.

    An explicit ``SchedulerConfig.eviction_adaptive_half_life`` wins; then
    ``TND_KV_EVICTION_HALF_LIFE=adaptive`` is the A/B override (a number there is the
    C++ ServeLoop's fixed H; the in-process engine takes H from
    ``SchedulerConfig.eviction_half_life``). Else off, as on develop. With it on, H is
    the configured value until the first update, which sets
    ``BlockManager::kAdaptiveColdHalfLife`` (``KvDemand::kMinHorizon``) steps until
    enough returning turns are counted."""
    if configured is not None:
        return bool(configured), (
            f"SchedulerConfig.eviction_adaptive_half_life={bool(configured)} (explicit)")
    raw = (os.environ if environ is None else environ).get("TND_KV_EVICTION_HALF_LIFE", "")
    if raw == "adaptive":
        return True, "TND_KV_EVICTION_HALF_LIFE=adaptive (explicit A/B override)"
    return False, (
        "fixed H, as on develop. UNMEASURED: no GPU run compared the adaptive half-life "
        "with a fixed one; a multi-turn "
        "LRFU A/B that wins on requests and output per minute would turn it on")


@dataclass
class ModelConfig:
    """Model configuration for inference."""
    model_name_or_path: str = ""
    dtype: str = "auto"  # "float16", "bfloat16", "float32", "auto"
    device: str = "cuda"
    max_model_len: int = 4096
    trust_remote_code: bool = False
    # Weight/activation quantization for the decoder Linear projections.
    #  - None          : full-precision weights (today's behavior; bit-identical).
    #  - "fp8_e4m3fn"  : W8A8 FP8 GEMM (per-channel weight scale, per-token dynamic
    #                    activation quant). Compute win requires SM89+/SM90 FP8
    #                    tensor cores (torch._scaled_mm); on SM80 it dequant-falls
    #                    back to fp16 GEMM (weight-storage win only). See
    #                    specs/DESIGN_FP8_W8A8_WEIGHTS.md.
    quantization: Optional[Literal["fp8_e4m3fn"]] = None


@dataclass
class PoolingConfig:
    """Configuration for the embedding pooling head.

    Attached to ``EngineConfig.pooling`` to override the default pooling
    strategy chosen by ``tnd.embedding.registry`` for the loaded model.
    """
    strategy: Literal["last_token", "mean", "cls", "weighted_mean"] = "last_token"
    normalize: bool = True
    # Path to a torch state_dict containing a single key "weight" shaped
    # [out_features, in_features]. When set, ``embed_dim`` is required and
    # must equal that linear layer's out_features.
    projection_path: Optional[str] = None
    embed_dim: Optional[int] = None
    dtype: Literal["fp16", "fp32"] = "fp16"


@dataclass
class MLAConfig:
    """Multi-head Latent Attention (MLA) configuration.

    Matches the DeepSeek-V2/V3 attention architecture dimensions.  All fields
    default to 0/None so that an unset ``MLAConfig`` is distinguishable from a
    misconfigured one.  ``kv_lora_rank > 0`` is the canonical "MLA is active"
    signal used by the runner and cache builder.

    Typical values for DeepSeek-V2-Lite / V3:
        kv_lora_rank=512  (Lkv — latent KV width)
        qk_rope_head_dim=64  (R — rotary-only slice per head)
        qk_nope_head_dim=128  (P — non-rotary slice per head; P+R = q_head_dim)
        v_head_dim=128  (V — value head dim after W_UV absorption)
        q_lora_rank=None  (V2-Lite: direct q_proj; V2/V3: 512 with q_a/b path)
    """
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    qk_nope_head_dim: int = 0
    v_head_dim: int = 0
    q_lora_rank: Optional[int] = None


@dataclass
class EngineConfig:
    """Top-level engine configuration."""
    cache: CacheConfig = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    max_blocks_per_seq: int = 256
    vocab_size: int = 0
    # None = look up the default for ``model.model_name_or_path`` in the
    # pooling registry. Required if the model is unknown to the registry.
    pooling: Optional[PoolingConfig] = None
    # None = standard GQA/MHA; set to an MLAConfig for DeepSeek-V2/V3 MLA.
    mla: Optional[MLAConfig] = None
