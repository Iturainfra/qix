"""DeepSeek-V4.1 decode CUDA graphs: one captured decode step per (batch bucket,
context bucket), replayed in place of the eager step.

Part of running V4.1 on V4's kernels, step D.

WHY. The eager V4.1 decode step is ~30,000 PyTorch launches at ~8 µs each
(236 ms on a 4x B200, 2026-10-21, the same at 1 row and at 4 rows per rank:
the GPU waits for the CPU). A captured graph replays the step with one launch.

WHAT IS CAPTURED. ``V41PagedRunner._decode_at``: the tokens-arena write and one
``_pass`` over ``Bb`` one-token rows at a fixed context bucket. The bucket fixes
every shape the eager step took from the host ``max_seq_len``: each indexer's
gather width is ``bucket // ratio`` (`_decode_width`), rows with fewer entries
mask the rest (`_select_decode`). Static inputs per key, as V4's
``_SelectGraphs``: ``ids / pos / sl [Bb]`` and ``bt [Bb, cols]``; rows past the
real B are dummies (slot -1, block table = the trash block), so every write
they make lands where nothing reads (`_steer_pads`).

WHEN A STEP REPLAYS (`V41PagedRunner.forward`). A pure-decode step (every row
one token) whose context fits a captured bucket. Under expert parallelism the
convoy has already padded the batch to a graph bucket (T_group,
``csrc/distributed/convoy_coordinator.h``), so ``Bb == B`` and every rank's
replay dispatches the rows every other rank's does; a step that does not fit
runs eagerly, as before. Steps where any rank prefills run eagerly (the runner's
gate, `tnd._ep_runner.group_prefills`).

WHEN THEY ARE CAPTURED. At load, every key in the same order on every rank
(`V41ServeModel.capture_select_graphs`, called by the model runner after its
own decode graphs): a capture's two warm-ups enter the MoE all-to-all and the
Engram exchange, and under EP the other ranks must be in the same collective.
No lazy capture under EP. The model runner's own decode graphs (contexts up to
``graph_ctx_limit`` = the smallest bucket) are captured by it through the same
`_decode_at` at that bucket.

Env: ``TND_V41_DECODE_GRAPHS=0`` turns the family off (default on);
``TND_V41_GRAPH_CTX`` the context buckets (default ``4096,8192,16384,32768``). Three
choices are auto-config decisions in ``tnd.config``, each read once at load and logged
with its reason: the ladder mode (`v41_graph_ctx_decision`: ``TND_V41_GRAPH_CTX=auto``
is the A/B override for power-of-2 buckets past 32k, bounded by the KV pool), the share
of the KV pool the auto ladder's graph pool may take (`v41_graph_budget_frac_decision`,
``TND_V41_GRAPH_BUDGET_FRAC``) and the GraphPlanner registration
(`v41_graph_planner_decision`, ``TND_V41_GRAPH_PLANNER``). With none of them set, the
engine keeps develop's fixed ladder and no planner: the auto paths are UNMEASURED on a GPU.

`can_replay`, `_warm`, `_record` and `_replay` are the CUDA steps; the CPU tests
replace them with eager runs over the same static buffers
(``tests/test_deepseek_v41_decode_graphs.py``), as V4's do.
"""

from __future__ import annotations

import logging
import os
import time

import torch

from tnd._ep_ledger import LEDGER as _LEDGER
from tnd.models.deepseek_v41_budget import (DECODE_GRAPH_BYTES_PER_ROW_TOKEN,
                                            decode_graph_pool_bytes)

__all__ = ["AUTO_MIN_CTX", "CTX_ENV", "DEFAULT_CTX",
           "V41ChunkGraphs", "V41DecodeGraphs", "_V41ChunkFamily", "_V41DecodeFamily",
           "auto_ctx_buckets", "bucket_for", "chunk_dec_buckets", "chunk_graphs_on",
           "chunk_row_buckets", "ctx_bucket_for", "ctx_buckets", "ctx_buckets_is_auto",
           "ctx_floor", "ctx_ladder_mode", "estimate_decode_graph_bytes", "graph_budget_frac",
           "graph_planner_on", "graphs_on", "planned_ctx_buckets", "set_planned_ctx_buckets"]

logger = logging.getLogger(__name__)

ENV = "TND_V41_DECODE_GRAPHS"
CTX_ENV = "TND_V41_GRAPH_CTX"
DEFAULT_CTX = "4096,8192,16384,32768"
# The auto ladder starts at the fixed ladder's smallest bucket, so `graph_ctx_limit` (the
# width of the model runner's own decode graph) is the same in both modes.
AUTO_MIN_CTX = int(DEFAULT_CTX.split(",")[0])
CHUNK_ENV = "TND_V41_CHUNK_GRAPHS"
CHUNK_ROWS_ENV = "TND_V41_CHUNK_GRAPH_ROWS"
DEFAULT_CHUNK_ROWS = "512,1024,2048"
CHUNK_DEC_ENV = "TND_V41_CHUNK_GRAPH_DEC"
DEFAULT_CHUNK_DEC = "8,32"


def graphs_on() -> bool:
    """``TND_V41_DECODE_GRAPHS`` (default on)."""
    v = os.environ.get(ENV, "1")
    if v not in ("0", "1"):
        raise ValueError(f"{ENV}={v!r}; expected '0' or '1'")
    return v == "1"


def ctx_ladder_mode() -> tuple[str, str]:
    """``("fixed" | "auto", reason)``: `tnd.config.v41_graph_ctx_decision`."""
    from tnd.config import v41_graph_ctx_decision
    return v41_graph_ctx_decision()


def ctx_buckets_is_auto() -> bool:
    """True when the context ladder is the auto one (``TND_V41_GRAPH_CTX=auto``)."""
    return ctx_ladder_mode()[0] == "auto"


def graph_planner_on() -> bool:
    """Whether the banks register with the C++ GraphPlanner
    (`tnd.config.v41_graph_planner_decision`). Called at load only: the decode step reads
    ``V41DecodeGraphs.families``, which only a registration fills."""
    from tnd.config import v41_graph_planner_decision
    return v41_graph_planner_decision()[0]


def graph_budget_frac() -> float:
    """The share of the KV pool bytes the auto ladder's decode-graph pool may take
    (`tnd.config.v41_graph_budget_frac_decision`)."""
    from tnd.config import v41_graph_budget_frac_decision
    return v41_graph_budget_frac_decision()[0]


# The auto ladder a start-up budget held room for, before the load. `ctx_buckets` hands
# it to the reserve and `V41ServeModel._decode_ctx_ladder` captures it, so both price one
# ladder. Empty when nothing recorded one: the LLM API, tests, and `serve._v41_check_fit`
# today, which does not derive an auto ladder yet (lane blocker, PR #1416 audit).
_PLANNED: dict = {}


def set_planned_ctx_buckets(buckets, reason: str) -> None:
    """Record the auto ladder a start-up budget reserved."""
    out = tuple(sorted({int(b) for b in buckets}))
    if not out or min(out) <= 0 or any(b % 2 for b in out):
        raise ValueError(f"planned context buckets {buckets!r}: expected positive even numbers")
    _PLANNED.clear()
    _PLANNED.update(buckets=out, reason=str(reason))


def planned_ctx_buckets() -> tuple[tuple[int, ...], str] | None:
    """``(buckets, reason)`` recorded by `set_planned_ctx_buckets`, or None."""
    if not _PLANNED:
        return None
    return _PLANNED["buckets"], _PLANNED["reason"]


def estimate_decode_graph_bytes(max_batch: int, buckets) -> int:
    """Estimated VRAM pool bytes for a decode-graph bank covering ``max_batch`` rows and
    the largest bucket in ``buckets`` (using ``DECODE_GRAPH_BYTES_PER_ROW_TOKEN``)."""
    seq = tuple(int(b) for b in buckets)
    if not seq or int(max_batch) <= 0:
        return 0
    return decode_graph_pool_bytes(int(max_batch), max(seq))


def auto_ctx_buckets(max_model_len: int, max_batch: int, budget_bytes: int | None = None, *,
                     min_ctx: int = AUTO_MIN_CTX, base_step: int = 2,
                     kv_pool_tokens: int | None = None) -> tuple[int, ...]:
    """Derive ascending even power-of-2 context buckets (e.g. 4k, 8k, 16k, 32k, 64k, ...)
    up to ``min(max_model_len, kv_pool_tokens)`` while keeping the decode-graph pool
    estimate (``DECODE_GRAPH_BYTES_PER_ROW_TOKEN * max_batch * bucket``, since one pool
    is sized by its largest graph) within ``budget_bytes``.

    Every returned bucket is positive, even (divisible by V4.1's compression ratio 2),
    and strictly ascending. When ``max_model_len`` (or ``kv_pool_tokens``) is smaller
    than ``min_ctx``, the cap rounded down to an even number is returned so tiny test
    configs remain valid. When ``budget_bytes`` is tighter than even ``min_ctx``, the
    single floor bucket ``min_ctx`` is retained so ``graph_ctx_limit`` stays defined."""
    cap = int(max_model_len)
    if cap <= 0:
        raise ValueError(f"max_model_len must be positive, got {max_model_len!r}")
    batch = int(max_batch)
    if batch <= 0:
        raise ValueError(f"max_batch must be positive, got {max_batch!r}")
    lo = int(min_ctx)
    if lo <= 0 or lo % 2:
        raise ValueError(f"min_ctx must be a positive even integer, got {min_ctx!r}")
    step = int(base_step)
    if step < 2:
        raise ValueError(f"base_step must be >= 2, got {base_step!r}")
    if budget_bytes is not None and int(budget_bytes) < 0:
        raise ValueError(f"budget_bytes must be non-negative, got {budget_bytes!r}")
    if kv_pool_tokens is not None:
        pool_toks = int(kv_pool_tokens)
        if pool_toks <= 0:
            raise ValueError(f"kv_pool_tokens must be positive, got {kv_pool_tokens!r}")
        cap = min(cap, pool_toks)
    cap_even = cap - (cap % 2)
    if cap_even < 2:
        raise ValueError(f"effective context cap {cap} yields no positive even bucket")
    if cap_even < lo:
        return (cap_even,)
    limit = None if budget_bytes is None else int(budget_bytes)
    out: list[int] = []
    c = lo
    while c <= cap_even:
        if c % 2:
            raise ValueError(f"derived context bucket {c} is not even")
        if limit is not None and out and int(DECODE_GRAPH_BYTES_PER_ROW_TOKEN * batch * c) > limit:
            break
        out.append(c)
        c *= step
    return tuple(out)


def ctx_buckets() -> tuple[int, ...]:
    """The context buckets (tokens) the start-up reserve prices, ascending
    (``serve._v41_runtime_reserve``): ``TND_V41_GRAPH_CTX`` or ``4096,8192,16384,32768``.
    Every bucket must be a multiple of every compression ratio (2 on V4.1-Flash), so a
    bucket's entry width is whole. Read per call so a test can set the env.

    Under ``TND_V41_GRAPH_CTX=auto`` the ladder depends on the KV pool, which is unknown
    here. This returns the recorded ladder (`set_planned_ctx_buckets`) when there is one,
    else the fixed default. Before, it returned a ladder up to 262,144 tokens with no
    pool bound, and the reserve priced a 9.4 GB graph pool at 128 rows."""
    raw = os.environ.get(CTX_ENV, DEFAULT_CTX)
    if raw.strip().lower() == "auto":
        planned = planned_ctx_buckets()
        if planned is not None:
            return planned[0]
        raw = DEFAULT_CTX
    out = tuple(sorted({int(v) for v in raw.split(",") if v.strip()}))
    for b in out:
        if b <= 0 or b % 2:
            raise ValueError(f"{CTX_ENV}: bucket {b} is not a positive even number")
    if not out:
        raise ValueError(f"{CTX_ENV} names no bucket")
    return out


def ctx_floor() -> int:
    """The smallest context bucket in either mode: the width of the model runner's own
    decode graph (`V41ServeModel.graph_ctx_limit`)."""
    return AUTO_MIN_CTX if ctx_buckets_is_auto() else ctx_buckets()[0]


def _on(env: str) -> bool:
    v = os.environ.get(env, "1")
    if v not in ("0", "1"):
        raise ValueError(f"{env}={v!r}; expected '0' or '1'")
    return v == "1"


def _ints(env: str, default: str) -> tuple[int, ...]:
    out = tuple(sorted({int(v) for v in os.environ.get(env, default).split(",") if v.strip()}))
    if not out or min(out) <= 0:
        raise ValueError(f"{env}: expected positive integers, got {os.environ.get(env, default)!r}")
    return out


def chunk_graphs_on() -> bool:
    """``TND_V41_CHUNK_GRAPHS`` (default on): captured prefill-bearing convoy steps."""
    return _on(CHUNK_ENV)


def chunk_row_buckets() -> tuple[int, ...]:
    """The chunk-row token buckets a chunk graph is captured for (default 512,
    1024, 2048: a row of S tokens pads up to the smallest that holds it)."""
    return _ints(CHUNK_ROWS_ENV, DEFAULT_CHUNK_ROWS)


def chunk_dec_buckets() -> tuple[int, ...]:
    """The decode-row buckets packed with a chunk (default 8, 32): the
    prompt-reading rank's own 1-token rows, padded up with dummies."""
    return _ints(CHUNK_DEC_ENV, DEFAULT_CHUNK_DEC)


def ctx_bucket_for(max_seq_len: int, buckets) -> int | None:
    """The smallest bucket that holds a context of ``max_seq_len`` tokens, or None."""
    n = int(max_seq_len)
    for b in buckets:
        if b >= n:
            return int(b)
    return None


def bucket_for(B: int, buckets) -> int | None:
    """The smallest batch bucket that holds ``B`` rows, or None."""
    for b in buckets:
        if b >= B:
            return int(b)
    return None


class _V41DecodeFamily:
    """One context bucket of ``V41DecodeGraphs`` as a ``tnd.graph_family.PlannerHost``
    executor: maps planner slots to batch buckets. Registered with ``adapt=False`` and
    ``split_ok=False`` so V4.1 never records mid-serving or splits a convoy batch."""

    def __init__(self, graphs, model, ctx: int, cols: int, bt_dtype):
        self.graphs = graphs
        self.model = model
        self.ctx = int(ctx)
        self.cols = int(cols)
        self.bt_dtype = bt_dtype
        self.fam = -1
        self.slots: dict[int, int] = {}

    def capture(self, slot: int, rows: int, warm: int):
        raise RuntimeError("V4.1 decode graphs do not record while serving")

    def drop(self, slot: int) -> None:
        raise RuntimeError("V4.1 decode graphs do not record while serving")


class _V41ChunkFamily:
    """One ``(decode_bucket, context_bucket)`` slice of ``V41ChunkGraphs`` as a
    ``tnd.graph_family.PlannerHost`` executor: maps planner slots to chunk-row buckets."""

    def __init__(self, chunk_graphs, model, dec_bucket: int, ctx: int, cols: int, bt_dtype):
        self.chunk_graphs = chunk_graphs
        self.model = model
        self.dec_bucket = int(dec_bucket)
        self.ctx = int(ctx)
        self.cols = int(cols)
        self.bt_dtype = bt_dtype
        self.fam = -1
        self.slots: dict[int, int] = {}

    def capture(self, slot: int, rows: int, warm: int):
        raise RuntimeError("V4.1 chunk graphs do not record while serving")

    def drop(self, slot: int) -> None:
        raise RuntimeError("V4.1 chunk graphs do not record while serving")


class V41DecodeGraphs:
    """The bank of captured decode steps of one `V41PagedRunner` (module docstring)."""

    def __init__(self, runner, batch_buckets, ctx_buckets_):
        self.r = runner
        self.buckets = sorted({int(b) for b in batch_buckets})
        self.ctx = tuple(sorted({int(c) for c in ctx_buckets_}))
        self._graphs: dict[tuple, object] = {}
        self._buf: dict[tuple, dict] = {}
        self._pool = None
        self._stream = None
        self.replays = 0
        self.capture_ms_at: dict = {}
        self.warm_ms_at: dict = {}
        self.bytes_at: dict = {}
        # Optional load-time replay / eager prices for GraphPlanner (single-GPU only).
        self.price_at: dict = {}
        self.eager_at: dict = {}
        self.families: dict = {}

    def _is_collective(self, host=None) -> bool:
        if host is not None and getattr(host, "group", None) is not None:
            return True
        ep_moes = getattr(self.r, "_ep_moes", None)
        if callable(ep_moes) and ep_moes():
            return True
        try:
            return int(os.environ.get("TND_EP_WORLD_SIZE", "1") or 1) > 1
        except ValueError:
            return False

    # ---- keys ------------------------------------------------------------------
    def keys(self, cols: int, block_size: int) -> list:
        """Every ``(Bb, ctx)`` this bank captures for a block table of ``cols``
        blocks, largest first: the context buckets up to the first that holds
        ``cols * block_size`` tokens (a wider one is unreachable). Pure arithmetic
        over static values, so every EP rank computes the same list."""
        max_ctx = int(cols) * int(block_size)
        ctxs = []
        for c in self.ctx:
            ctxs.append(c)
            if c >= max_ctx:
                break
        return [(Bb, c) for Bb in sorted(self.buckets, reverse=True)
                for c in sorted(ctxs, reverse=True)]

    @staticmethod
    def key(Bb: int, ctx: int, bt: torch.Tensor) -> tuple:
        return (int(Bb), int(ctx), int(bt.shape[1]), bt.dtype)

    def has(self, key) -> bool:
        return key in self._graphs

    def select(self, B: int, max_seq_len: int, bt: torch.Tensor, ep: bool):
        """The key a step of ``B`` one-token rows at ``max_seq_len`` replays, or
        ``(None, why)``. Under EP the batch is already the convoy's bucket, and a
        replay must dispatch exactly its rows (``Bb == B``)."""
        if int(max_seq_len) <= 0:
            return None, "no max_seq_len"
        Bb = bucket_for(int(B), self.buckets)
        if Bb is None:
            return None, "batch past the largest bucket"
        if ep and Bb != int(B):
            return None, "EP: batch is not a graph bucket"
        c = ctx_bucket_for(max_seq_len, self.ctx)
        if c is None:
            return None, "context past the largest bucket"
        key = self.key(Bb, c, bt)
        if key not in self._graphs:
            return None, "key not captured"
        return key, ""

    # ---- the CUDA steps (the CPU tests override these) ---------------------------
    @staticmethod
    def can_replay(ids: torch.Tensor) -> bool:
        """A graph replays on a CUDA batch outside another capture. The device
        check comes first: the capture query raises on a CPU-only build."""
        return ids.is_cuda and not torch.cuda.is_current_stream_capturing()

    def _alloc(self, Bb: int, cols: int, bt_dtype, device) -> dict:
        return {
            "ids": torch.zeros(Bb, dtype=torch.long, device=device),
            "pos": torch.zeros(Bb, dtype=torch.long, device=device),
            "sl": torch.full((Bb,), -1, dtype=torch.long, device=device),
            "bt": torch.full((Bb, cols), self.r.trash_block, dtype=bt_dtype, device=device),
        }

    def _run_static(self, buf: dict, ctx: int) -> torch.Tensor:
        """The captured region: the decode step over the static buffers."""
        return self.r._decode_at(buf["ids"], buf["pos"], buf["sl"], buf["bt"], int(ctx))

    def _warm(self, buf: dict, ctx: int) -> None:
        """Two eager runs on the capture stream, so JIT and allocation happen
        before the capture. Under EP each enters the collectives, which the
        other ranks' warm-ups of the same key join."""
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):              # dummies only: every write lands in the trash
                self._run_static(buf, ctx)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

    def _record(self, key, buf: dict, ctx: int) -> None:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool, stream=self._stream):
            buf["out"] = self._run_static(buf, ctx)
        self._graphs[key] = g

    def _replay(self, key) -> None:
        self._graphs[key].replay()
        _LEDGER.replayed()      # one pass's exchanges, all at once

    # ---- capture and replay ------------------------------------------------------
    def _capture(self, key, Bb: int, ctx: int, like_bt: torch.Tensor) -> None:
        t0 = time.perf_counter()
        dev = like_bt.device
        r0 = torch.cuda.memory_reserved(dev) if like_bt.is_cuda else 0
        buf = self._alloc(Bb, int(like_bt.shape[1]), like_bt.dtype, dev)
        self._warm(buf, ctx)
        t1 = time.perf_counter()
        self._record(key, buf, ctx)
        self._buf[key] = buf
        self.capture_ms_at[key] = (time.perf_counter() - t0) * 1e3
        self.warm_ms_at[key] = (t1 - t0) * 1e3
        if like_bt.is_cuda:
            self.bytes_at[key] = max(0, torch.cuda.memory_reserved(dev) - r0)
        logger.info("DeepSeek-V4.1 decode graph captured: batch %d, context <= %d, block table "
                    "%s, %.0f ms (%.0f warm-up), %.0f MB", Bb, ctx, tuple(buf["bt"].shape),
                    self.capture_ms_at[key], self.warm_ms_at[key],
                    self.bytes_at.get(key, 0) / 2**20)

    def capture_all(self, keys, like_bt: torch.Tensor) -> None:
        """Capture every ``(Bb, ctx)`` of ``keys`` in the order given. Under EP every
        rank passes the same list (`keys`), so one key's warm-ups meet in the
        collectives on every rank."""
        t0 = time.perf_counter()
        n = 0
        for Bb, c in keys:
            key = self.key(Bb, c, like_bt)
            if key not in self._graphs:
                self._capture(key, int(Bb), int(c), like_bt)
                n += 1
        if like_bt.is_cuda:
            torch.cuda.empty_cache()
        logger.info("DeepSeek-V4.1 decode graphs captured at load: %d in %.1f s -- batch "
                    "buckets %s, context buckets %s, block table [%d] %s, %.0f MB", n,
                    time.perf_counter() - t0, sorted({int(b) for b, _ in keys}),
                    sorted({int(c) for _, c in keys}), int(like_bt.shape[1]), like_bt.dtype,
                    sum(self.bytes_at.values()) / 2**20)

    def run(self, key, B: int, ids, pos, sl, bt) -> torch.Tensor:
        """Replay ``key`` for ``B`` real rows: the real rows into the static
        buffers, the tail reset to dummies, one replay, the logits ``[B, vocab]``."""
        buf = self._buf[key]
        Bb = key[0]
        buf["ids"][:B].copy_(ids.view(-1))
        buf["pos"][:B].copy_(pos.view(-1))
        buf["sl"][:B].copy_(sl.view(-1))
        buf["bt"][:B].copy_(bt)
        if Bb > B:
            buf["ids"][B:].zero_()
            buf["pos"][B:].zero_()
            buf["sl"][B:].fill_(-1)
            buf["bt"][B:].fill_(self.r.trash_block)
        self._replay(key)
        self.replays += 1
        # A copy: the next replay of this key overwrites `out` in place.
        return buf["out"][:B].clone()

    # ---- graph planner (csrc/core/graph_planner.h) -----------------------------
    def measure(self, like_bt: torch.Tensor) -> None:
        """Measure dummy-row (pad) and real-looking replay times for each captured key on
        single-GPU CUDA to seed ``GraphPlanner``. Never called under EP: a timed replay
        enters MoE collectives and retries across ranks can deadlock NVLink barriers."""
        if self._is_collective() or not like_bt.is_cuda or not self._graphs:
            return
        from tnd.graph_fit import time_replays
        dev = like_bt.device
        vocab = int(getattr(self.r.cfg, "vocab_size", 1) or 1)
        t0 = time.perf_counter()
        measured = 0
        for key in sorted(self._graphs):
            Bb, ctx, cols, bt_dtype = key
            ids = torch.zeros(Bb, dtype=torch.long, device=dev)
            pos = torch.zeros(Bb, dtype=torch.long, device=dev)
            sl = torch.full((Bb,), -1, dtype=torch.long, device=dev)
            bt = torch.full((Bb, cols), self.r.trash_block, dtype=bt_dtype, device=dev)
            try:
                pad_ms = time_replays(lambda: self.run(key, Bb, ids, pos, sl, bt), gpu=True)
                g = torch.Generator(device=dev).manual_seed(0)
                ids.random_(0, vocab, generator=g)
                pos.fill_(max(0, min(int(ctx), int(cols) * int(self.r.block_size)) - 1))
                real_ms = time_replays(lambda: self.run(key, Bb, ids, pos, sl, bt), gpu=True)
                self.price_at[key] = (float(pad_ms), float(real_ms))
                measured += 1
            except Exception as e:  # noqa: BLE001 -- leave key unpriced, keep recording
                logger.warning("DeepSeek-V4.1 decode graph %s: replay pricing failed (%s); "
                               "leaving unpriced", key[:2], e)
        self.replays = 0
        logger.info("DeepSeek-V4.1 decode graphs: replay prices measured for %d/%d keys in "
                    "%.1f s", measured, len(self._graphs), time.perf_counter() - t0)

    def register(self, model, host) -> None:
        """Register one ``PlannerHost`` decode family per ``(ctx, cols, bt_dtype)`` bucket.
        Idempotent; fails closed per family so a planner limit or error never crashes
        start-up. Under EP (where the convoy decides ``T_group``), recordings register
        unpriced for bookkeeping only; off EP, measured ``price_at`` / ``eager_at`` entries
        seed the planner."""
        if not self._graphs or host is None:
            return
        collective = self._is_collective(host)
        slices = sorted({(int(k[1]), int(k[2]), k[3]) for k in self._graphs},
                        key=lambda s: (s[0], s[1]))
        existing = {(f.ctx, f.cols, f.bt_dtype) for f in self.families.values()}
        keys_n, priced_n, added_fams = 0, 0, 0
        max_rows = max(int(getattr(host, "max_rows", 1) or 1),
                       max(self.buckets) if self.buckets else 1)
        try:
            for ctx, cols, bt_dtype in slices:
                if (ctx, cols, bt_dtype) in existing:
                    continue
                fam_exec = _V41DecodeFamily(self, model, ctx, cols, bt_dtype)
                name = f"v41 decode ctx {ctx}"
                try:
                    fam_id = host.add_family(
                        fam_exec, name, "decode", int(ctx), 1, max_rows,
                        split_ok=False, adapt=False,
                    )
                    fam_exec.fam = fam_id
                except Exception as e:  # noqa: BLE001 -- fail closed on family limit / error
                    logger.warning("graph planner: %s not registered (%s: %s); decode steps "
                                   "at context <= %d keep direct bank selection",
                                   name, type(e).__name__, e, ctx)
                    continue
                try:
                    fam_keys = sorted(
                        k for k in self._graphs
                        if int(k[1]) == ctx and int(k[2]) == cols and k[3] == bt_dtype
                    )
                    for key in fam_keys:
                        Bb = int(key[0])
                        slot = host.planner.add_recording(
                            fam_id, Bb,
                            float(self.capture_ms_at.get(key, 0.0)),
                            float(self.warm_ms_at.get(key, 0.0)),
                            int(self.bytes_at.get(key, 0)),
                        )
                        fam_exec.slots[slot] = Bb
                        keys_n += 1
                        if not collective and key in self.price_at:
                            pad_ms, real_ms = self.price_at[key]
                            host.planner.seed(fam_id, [slot], 0, float(pad_ms))
                            host.planner.seed(fam_id, [slot], Bb, float(real_ms))
                            priced_n += 1
                    if not collective:
                        eager_pts = (self.eager_at.get((ctx, cols, bt_dtype))
                                     or self.eager_at.get(ctx) or ())
                        for rows, ms in eager_pts:
                            host.planner.seed(fam_id, [], int(rows), float(ms))
                except Exception as e:  # noqa: BLE001 -- fail closed per family
                    logger.warning("graph planner: %s failed while registering recordings "
                                   "(%s: %s); keeping direct bank selection",
                                   name, type(e).__name__, e)
                    continue
                self.families[fam_id] = fam_exec
                added_fams += 1
        finally:
            if keys_n or added_fams:
                unpriced = keys_n - priced_n
                (logger.info if (collective or unpriced == 0) else logger.warning)(
                    "DeepSeek-V4.1 decode graphs: %d recordings registered in %d planner "
                    "families (%d seeded, %d unpriced%s)",
                    keys_n, added_fams, priced_n, unpriced,
                    "; EP bookkeeping only" if collective else "",
                )


class V41ChunkGraphs:
    """Captured prefill-bearing convoy steps of the prompt-reading rank: one
    chunk row of ``S_b`` tokens packed with ``D_b`` one-token rows, at a context
    bucket, with the MoE exchange's row bound baked in.

    On such a step the rank reading the prompt is the convoy's critical path
    (2026-10-25: 417 ms a step against 26 ms for a pure decode, ~10% of steps and
    ~60% of the time at c32). Its packed pass (`V41PagedRunner._pass_packed`:
    the decode rows as one group, the chunk as another) is captured here as
    `V41PagedRunner._chunk_at` at fixed shapes: ``(D_b, S_b, ctx)``. A real step
    with ``D <= D_b`` decode rows and a chunk of ``S <= S_b`` tokens pads up:
    dummy decode rows (slot -1, trash block) and pad tokens at the end of the
    chunk (slot -1; the row's real length ``n`` is a device scalar the pass reads,
    so no pad token writes an entry or a key, and the row's logits come from
    token ``n - 1``). Every rank's exchange on such a step is bounded by one
    value (`V41PagedRunner._ep_bound`), replay or eager, so the convoy agrees.

    Same CUDA steps and CPU test seams as `V41DecodeGraphs`.
    """

    def __init__(self, runner, dec_buckets, row_buckets, ctx_buckets_):
        self.r = runner
        self.dec = tuple(sorted({int(b) for b in dec_buckets}))
        self.rows = tuple(sorted({int(b) for b in row_buckets}))
        self.ctx = tuple(sorted({int(c) for c in ctx_buckets_}))
        self._graphs: dict[tuple, object] = {}
        self._buf: dict[tuple, dict] = {}
        self._pool = None
        self._stream = None
        self.replays = 0
        self.capture_ms_at: dict = {}
        self.warm_ms_at: dict = {}
        self.bytes_at: dict = {}
        self.families: dict = {}

    def keys(self, cols: int, block_size: int) -> list:
        """Every ``(D_b, S_b, ctx)`` for a block table of ``cols`` blocks, largest
        first; context buckets up to the first that holds ``cols * block_size``."""
        max_ctx = int(cols) * int(block_size)
        ctxs = []
        for c in self.ctx:
            ctxs.append(c)
            if c >= max_ctx:
                break
        return [(d, s_, c) for d in sorted(self.dec, reverse=True)
                for s_ in sorted(self.rows, reverse=True) for c in sorted(ctxs, reverse=True)]

    @staticmethod
    def key(D_b: int, S_b: int, ctx: int, bt: torch.Tensor) -> tuple:
        return (int(D_b), int(S_b), int(ctx), int(bt.shape[1]), bt.dtype)

    def has(self, key) -> bool:
        return key in self._graphs

    def select(self, D: int, S: int, max_seq_len: int, bt: torch.Tensor):
        """The key a step with ``D`` decode rows and one chunk of ``S`` tokens at
        ``max_seq_len`` replays, or ``(None, why)``."""
        if int(max_seq_len) <= 0:
            return None, "no max_seq_len"
        if int(S) < self.r.cfg.window_size:
            return None, "chunk shorter than the window"
        D_b = bucket_for(int(D), self.dec)
        if D_b is None:
            return None, "decode rows past the largest bucket"
        S_b = bucket_for(int(S), self.rows)
        if S_b is None:
            return None, "chunk past the largest bucket"
        c = ctx_bucket_for(max_seq_len, self.ctx)
        if c is None:
            return None, "context past the largest bucket"
        key = self.key(D_b, S_b, c, bt)
        if key not in self._graphs:
            return None, "key not captured"
        return key, ""

    # ---- the CUDA steps (the CPU tests override these) ---------------------------
    can_replay = staticmethod(V41DecodeGraphs.can_replay)

    def _alloc(self, D_b: int, S_b: int, cols: int, bt_dtype, device) -> dict:
        T = D_b + S_b
        return {
            "ids": torch.zeros(T, dtype=torch.long, device=device),
            "pos": torch.zeros(T, dtype=torch.long, device=device),
            "sl": torch.full((T,), -1, dtype=torch.long, device=device),
            "bt": torch.full((D_b + 1, cols), self.r.trash_block, dtype=bt_dtype, device=device),
            "n": torch.full((), S_b, dtype=torch.long, device=device),
        }

    def _run_static(self, buf: dict, key) -> tuple:
        D_b, S_b, ctx = key[0], key[1], key[2]
        return self.r._chunk_at(buf["ids"], buf["pos"], buf["sl"], buf["bt"], D_b, S_b,
                                buf["n"], ctx)

    def _warm(self, buf: dict, key) -> None:
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run_static(buf, key)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

    def _record(self, key, buf: dict) -> None:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool, stream=self._stream):
            buf["out"] = self._run_static(buf, key)
        self._graphs[key] = g

    def _replay(self, key) -> None:
        self._graphs[key].replay()
        _LEDGER.replayed()      # one pass's exchanges, all at once

    def _capture(self, key, like_bt: torch.Tensor) -> None:
        t0 = time.perf_counter()
        dev = like_bt.device
        r0 = torch.cuda.memory_reserved(dev) if like_bt.is_cuda else 0
        buf = self._alloc(key[0], key[1], int(like_bt.shape[1]), like_bt.dtype, dev)
        self._warm(buf, key)
        t1 = time.perf_counter()
        self._record(key, buf)
        self._buf[key] = buf
        self.capture_ms_at[key] = (time.perf_counter() - t0) * 1e3
        self.warm_ms_at[key] = (t1 - t0) * 1e3
        if like_bt.is_cuda:
            self.bytes_at[key] = max(0, torch.cuda.memory_reserved(dev) - r0)
        logger.info("DeepSeek-V4.1 chunk graph captured: %d decode rows + a %d-token chunk, "
                    "context <= %d, %.0f ms, %.0f MB", key[0], key[1], key[2],
                    self.capture_ms_at[key], self.bytes_at.get(key, 0) / 2**20)

    def capture_all(self, keys, like_bt: torch.Tensor) -> None:
        t0 = time.perf_counter()
        n = 0
        for D_b, S_b, c in keys:
            key = self.key(D_b, S_b, c, like_bt)
            if key not in self._graphs:
                self._capture(key, like_bt)
                n += 1
        if like_bt.is_cuda:
            torch.cuda.empty_cache()
        logger.info("DeepSeek-V4.1 chunk graphs captured at load: %d in %.1f s -- decode-row "
                    "buckets %s, chunk buckets %s, context buckets %s, %.0f MB", n,
                    time.perf_counter() - t0, self.dec, self.rows,
                    sorted({int(c) for _, _, c in keys}), sum(self.bytes_at.values()) / 2**20)

    def run(self, key, dec, chunk) -> tuple:
        """Replay ``key`` for ``dec = (ids [D], pos [D], sl [D], bt [D, cols])`` and
        ``chunk = (ids [S], pos [S], sl [S], bt [1, cols])``. Returns the decode
        rows' logits ``[D, vocab]`` and the chunk's ``[1, vocab]``."""
        D_b, S_b = key[0], key[1]
        buf = self._buf[key]
        ids_d, pos_d, sl_d, bt_d = dec
        ids_c, pos_c, sl_c, bt_c = chunk
        D, S = int(ids_d.shape[0]), int(ids_c.shape[0])
        buf["ids"][:D].copy_(ids_d); buf["pos"][:D].copy_(pos_d); buf["sl"][:D].copy_(sl_d)
        buf["bt"][:D].copy_(bt_d)
        if D_b > D:
            buf["ids"][D:D_b].zero_(); buf["pos"][D:D_b].zero_(); buf["sl"][D:D_b].fill_(-1)
            buf["bt"][D:D_b].fill_(self.r.trash_block)
        buf["ids"][D_b:D_b + S].copy_(ids_c)
        buf["sl"][D_b:D_b + S].copy_(sl_c)
        # positions continue past the real tokens: the pads sit after the row
        buf["pos"][D_b:] = pos_c[0] + torch.arange(S_b, device=pos_c.device)
        if S_b > S:
            buf["ids"][D_b + S:].zero_(); buf["sl"][D_b + S:].fill_(-1)
        buf["bt"][D_b].copy_(bt_c[0])
        buf["n"].fill_(S)
        self._replay(key)
        self.replays += 1
        out_d, out_c = buf["out"]
        return out_d[:D].clone(), out_c.clone()

    def register(self, model, host) -> None:
        """Register one ``PlannerHost`` chunk family per ``(D_b, ctx, cols, bt_dtype)``
        bucket so every recording slot inside a family has a distinct chunk-row count ``S_b``.
        Bookkeeping only (unpriced, ``adapt=False``, ``split_ok=False``); fails closed on
        exception so planner limits or errors never crash start-up."""
        if not self._graphs or host is None:
            return
        slices = sorted({(int(k[0]), int(k[2]), int(k[3]), k[4]) for k in self._graphs},
                        key=lambda s: (s[1], s[0], s[2]))
        existing = {(f.dec_bucket, f.ctx, f.cols, f.bt_dtype) for f in self.families.values()}
        keys_n, added_fams = 0, 0
        max_rows = max(self.rows) if self.rows else 1
        min_start = int(getattr(getattr(self.r, "cfg", None), "window_size", 0) or 0)
        try:
            for D_b, ctx, cols, bt_dtype in slices:
                if (D_b, ctx, cols, bt_dtype) in existing:
                    continue
                fam_exec = _V41ChunkFamily(self, model, D_b, ctx, cols, bt_dtype)
                name = f"v41 chunk dec {D_b} ctx {ctx}"
                try:
                    fam_id = host.add_family(
                        fam_exec, name, "chunk", int(ctx), 1, max_rows,
                        split_ok=False, adapt=False, min_start=min_start,
                    )
                    fam_exec.fam = fam_id
                except Exception as e:  # noqa: BLE001 -- fail closed on family limit / error
                    logger.warning("graph planner: %s not registered (%s: %s); chunk steps "
                                   "keep direct bank selection",
                                   name, type(e).__name__, e)
                    continue
                try:
                    fam_keys = sorted(
                        (k for k in self._graphs
                         if int(k[0]) == D_b and int(k[2]) == ctx
                         and int(k[3]) == cols and k[4] == bt_dtype),
                        key=lambda k: int(k[1]),
                    )
                    for key in fam_keys:
                        S_b = int(key[1])
                        slot = host.planner.add_recording(
                            fam_id, S_b,
                            float(self.capture_ms_at.get(key, 0.0)),
                            float(self.warm_ms_at.get(key, 0.0)),
                            int(self.bytes_at.get(key, 0)),
                        )
                        fam_exec.slots[slot] = S_b
                        keys_n += 1
                except Exception as e:  # noqa: BLE001 -- fail closed per family
                    logger.warning("graph planner: %s failed while registering recordings "
                                   "(%s: %s); keeping direct bank selection",
                                   name, type(e).__name__, e)
                    continue
                self.families[fam_id] = fam_exec
                added_fams += 1
        finally:
            if keys_n or added_fams:
                logger.info("DeepSeek-V4.1 chunk graphs: %d recordings registered in %d "
                            "planner families (bookkeeping, unpriced)", keys_n, added_fams)
