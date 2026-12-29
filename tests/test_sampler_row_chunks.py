"""A step's sampling stays inside the memory start-up kept for it.

One A100-PCIE-40GB, Qwen/Qwen3-0.6B (vocab 151,669 served, bf16), develop f19f20d, 2026-12-26:
start-up measured the default request's draw (temperature 1, no filter) at 267 rows, 0.53 GiB,
and the KV pool grew into everything beyond 0.54 GiB. The checkpoint's generation_config makes
the served default temperature 0.6, top-k 20, top-p 0.95, and that draw sorts [rows, vocab]. A
burst of 128 requests formed steps of 70 to 87 rows; each held 0.43 to 0.65 GiB beyond what stays
allocated and failed on an 82 to 154 MiB allocation. 70 of 128 requests got HTTP 503.

The fix measures the filtered draw at start and draws a larger step in row chunks
(`Sampler.chunk_rows`, `memory_probe.sampler_chunk_rows`). These tests check, on the CPU, the
arithmetic with that start's numbers and that a chunked draw picks the same tokens.

    PYTHONPATH=python python3 -m pytest tests/test_sampler_row_chunks.py -q
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

torch = pytest.importorskip("torch")
from tnd import memory_probe as mp  # noqa: E402
import numpy as np  # noqa: E402
from tnd.sampler import PenaltyState, RowSampling, Sampler, SamplingParams  # noqa: E402
from tnd.sampler import penalty_step  # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2
VOCAB = 151_669          # Qwen3-0.6B as served (the probe line of the failed start)
ROWS = 267               # auto-config's row cap on the A100-40
KEPT = int(0.53 * GIB)   # "eager sampler peak 0.53 GiB" at 267 rows, the logits included
BF16 = 2


#: The sampler these tests draw with, as a model runner holds one: its row-chunk settings
#: belong to this object (`Sampler.chunk_rows`), not to the class.
S = Sampler()


@pytest.fixture(autouse=True)
def _chunks_off():
    S.chunk_rows = 0
    S.penalised_step_kept = False
    yield
    S.chunk_rows = 0
    S.penalised_step_kept = False


def _filtered_peak(rows: int, per_row: int) -> int:
    """What the start-up probe would read: the logits plus the draw's own buffers."""
    return rows * VOCAB * BF16 + rows * per_row


def test_the_largest_step_drawn_in_chunks_fits_what_start_up_kept():
    # A failed step of 70 rows held 0.55 GiB before the 126 MiB allocation that failed:
    # 8 MiB per row, nearly 10 with that allocation. The test takes 8; the server measures
    # its own number at start. The probe reads it at the row cap over 8.
    probe = mp.sampler_probe_rows(ROWS)
    assert probe == ROWS // mp.SAMPLER_FILTER_PROBE_DIVISOR == 33
    per_row = 8 * MIB
    chunk = mp.sampler_chunk_rows(KEPT, ROWS, VOCAB, BF16, _filtered_peak(probe, per_row), probe)
    # Fewer rows at once than the 70 that failed, and more than one.
    assert 1 < chunk < 70
    # The reserve covers the largest step the scheduler can form: its logits (rows x vocab)
    # plus one chunk's buffers. One more row per chunk would not fit.
    logits = ROWS * VOCAB * BF16
    assert logits + chunk * per_row <= KEPT
    assert logits + (chunk + 1) * per_row > KEPT
    # The same holds for every smaller step: its logits are smaller, the chunk is the same.
    for rows in (70, 86, 128, 256):
        assert rows * VOCAB * BF16 + min(rows, chunk) * per_row <= KEPT


def test_a_draw_that_fits_at_the_row_cap_is_not_chunked():
    # The default draw itself: its buffers per row are what was kept, so nothing is chunked
    # and the sampler takes its old path.
    default_per_row = (KEPT - ROWS * VOCAB * BF16) // ROWS
    probe = mp.sampler_probe_rows(ROWS)
    assert mp.sampler_chunk_rows(KEPT, ROWS, VOCAB, BF16,
                                 _filtered_peak(probe, default_per_row), probe) == 0
    # Nothing measured, or nothing to draw: off.
    assert mp.sampler_chunk_rows(KEPT, 0, VOCAB, BF16, 0, 0) == 0
    assert mp.sampler_chunk_rows(KEPT, ROWS, VOCAB, BF16, 0, probe) == 0
    # Kept memory below even the logits: one row at a time, never zero rows.
    assert mp.sampler_chunk_rows(MIB, ROWS, VOCAB, BF16, _filtered_peak(probe, 8 * MIB), probe) == 1


def _logits(rows: int = 10, vocab: int = 97) -> "torch.Tensor":
    g = torch.Generator().manual_seed(2915)
    return (torch.randn(rows, vocab, generator=g) * 3).to(torch.bfloat16)


def test_a_chunked_draw_picks_the_token_of_the_whole_draw():
    logits = _logits()
    n = logits.size(0)
    seeds = torch.arange(100, 100 + n, dtype=torch.int64)
    positions = torch.arange(7, 7 + n, dtype=torch.int64)
    params = SamplingParams(temperature=0.6, top_k=20, top_p=0.95)   # Qwen3's generation_config
    each = RowSampling(torch.full((n,), 0.6), torch.full((n,), 0.95),
                       torch.full((n,), 20, dtype=torch.int64), torch.zeros(n), all_greedy=False)
    each.temperature[3] = 0.0                                        # one greedy row in the mix

    whole, whole_fin = S.sample(logits, params, seeds=seeds, positions=positions)
    whole_rows, _ = S.sample_rows(logits, each, seeds=seeds, positions=positions)
    S.chunk_rows = 3                                           # 10 rows: 3 + 3 + 3 + 1
    got, got_fin = S.sample(logits, params, seeds=seeds, positions=positions)
    got_rows, _ = S.sample_rows(logits, each, seeds=seeds, positions=positions)

    assert got.tolist() == whole.tolist()
    assert got_fin.tolist() == whole_fin.tolist()
    assert got_rows.tolist() == whole_rows.tolist()
    assert int(got_rows[3]) == int(logits[3].float().argmax())

    # Unseeded: the draw differs by the random stream, but every row stays inside its top-k.
    top = torch.topk(logits.float(), 20, dim=-1).indices
    drawn, fin = S.sample(logits, params)
    assert drawn.shape == (n,) and fin.shape == (n,)
    assert all(int(drawn[i]) in top[i].tolist() for i in range(n))


def test_only_a_filtered_draw_with_more_rows_than_the_chunk_is_split(monkeypatch):
    calls = []
    real = Sampler._draw

    def counting(logits, *a, **k):
        calls.append(int(logits.size(0)))
        return real(logits, *a, **k)

    monkeypatch.setattr(Sampler, "_draw", staticmethod(counting))
    logits = _logits()
    S.chunk_rows = 4
    S.sample(logits, SamplingParams(temperature=1.0))           # the default request
    assert calls == [10], "a draw with no filter is the one start-up kept memory for"
    calls.clear()
    S.sample(logits[:4], SamplingParams(temperature=0.6, top_p=0.9))
    assert calls == [4], "a step that fits in one chunk takes the old path"
    calls.clear()
    S.sample(logits, SamplingParams(temperature=0.6, top_p=0.9))
    assert calls == [4, 4, 2]
    calls.clear()
    S.sample(logits, SamplingParams(temperature=0.0, top_p=0.9))   # greedy: an argmax
    assert calls == []


# --- the rest of the sampling step: penalties and logprobs (review of PR #1385) ---------
#
# With penalties the fp32 copy, the NaN guard, PenaltyState.apply and the temperature divide
# ran on every row and only the draw was chunked: at 267 rows that is 155 to 310 MiB the
# chunk size did not count. Now the whole chain runs per chunk.

PV = 97                   # the vocabulary of `_logits`


def _penalty(n: int, neutral=()):
    """A fresh state with a history per slot, and the step for ``n`` rows (row r uses
    slot r; the rows in ``neutral`` carry no penalty)."""
    st = PenaltyState(PV, "cpu", n)
    lens = [3 + r % 4 for r in range(n)]
    toks = [(7 * r + 3 * i) % PV for r in range(n) for i in range(lens[r])]
    offs = np.concatenate([[0], np.cumsum(lens)])
    st.seed(np.arange(n), np.full(n, 2), offs, np.array(toks, dtype=np.int32))
    slots = np.arange(n, dtype=np.int32)
    for r in neutral:
        slots[r] = -1
    step = penalty_step({"penalty_slots": slots,
                         "repetition_penalty": np.full(n, 1.3, dtype=np.float32),
                         "frequency_penalty": np.full(n, 0.4, dtype=np.float32),
                         "presence_penalty": np.full(n, 0.2, dtype=np.float32)}, n, "cpu")
    return st, step


@pytest.mark.parametrize("neutral", [(), (9,), (0, 1, 2, 5)], ids=["every", "one-off", "chunk-off"])
def test_a_penalised_step_in_chunks_picks_the_same_tokens_and_counts_them(neutral):
    logits = _logits()
    n = logits.size(0)
    seeds = torch.arange(100, 100 + n, dtype=torch.int64)
    positions = torch.arange(7, 7 + n, dtype=torch.int64)
    each = RowSampling(torch.full((n,), 0.6), torch.full((n,), 0.95),
                       torch.full((n,), 20, dtype=torch.int64), torch.zeros(n), all_greedy=False)
    greedy = RowSampling(torch.zeros(n), torch.ones(n), torch.zeros(n, dtype=torch.int64),
                         torch.zeros(n), all_greedy=True)
    cases = [
        ("filtered", lambda pen: S.sample(
            logits, SamplingParams(temperature=0.6, top_k=20, top_p=0.95),
            seeds=seeds, positions=positions, penalty=pen)),
        ("no filter", lambda pen: S.sample(
            logits, SamplingParams(temperature=0.8), seeds=seeds, positions=positions,
            penalty=pen)),
        ("greedy", lambda pen: S.sample(
            logits, SamplingParams(temperature=0.0), penalty=pen)),
        ("per row", lambda pen: S.sample_rows(
            logits, each, seeds=seeds, positions=positions, penalty=pen)),
        ("per row greedy", lambda pen: S.sample_rows(logits, greedy, penalty=pen)),
    ]
    for name, run in cases:
        S.chunk_rows = 0
        st_whole, step = _penalty(n, neutral)
        whole, _ = run((st_whole, step))
        S.chunk_rows = 3                                       # 10 rows: 3 + 3 + 3 + 1
        st_parts, step = _penalty(n, neutral)
        got, _ = run((st_parts, step))
        assert got.tolist() == whole.tolist(), name
        assert torch.equal(st_parts.count, st_whole.count), name
    # The penalties are not a no-op here: a token differs from the unpenalised draw's.
    S.chunk_rows = 0
    st, step = _penalty(n, neutral)
    with_pen, _ = S.sample(logits, SamplingParams(temperature=0.0), penalty=(st, step))
    without, _ = S.sample(logits, SamplingParams(temperature=0.0))
    assert with_pen.tolist() != without.tolist()


def test_a_penalised_step_never_holds_an_fp32_copy_of_more_rows_than_the_chunk(monkeypatch):
    seen = []
    real = PenaltyState.apply

    def counting(self, logits, step, chunk_rows=0):
        seen.append(int(logits.size(0)))
        return real(self, logits, step, chunk_rows)

    monkeypatch.setattr(PenaltyState, "apply", counting)
    logits = _logits()
    n = logits.size(0)
    each = RowSampling(torch.full((n,), 0.6), torch.full((n,), 0.95),
                       torch.full((n,), 20, dtype=torch.int64), torch.zeros(n), all_greedy=False)
    S.chunk_rows = 4
    for params in (SamplingParams(temperature=0.6, top_p=0.9),      # filtered
                   SamplingParams(temperature=1.0),                 # the default draw
                   SamplingParams(temperature=0.0)):                # greedy
        seen.clear()
        S.sample(logits, params, penalty=_penalty(n, (9,)))
        assert seen == [4, 4, 2], params
    seen.clear()
    S.sample_rows(logits, each, penalty=_penalty(n, (9,)))
    assert seen == [4, 4, 2]

    # A server with default penalties measured the penalised step at the row cap and kept
    # its peak: a step whose draw does not filter runs whole, as before. A filtered draw is
    # more than that measurement and still goes in chunks.
    S.penalised_step_kept = True
    seen.clear()
    S.sample(logits, SamplingParams(temperature=1.0), penalty=_penalty(n, (9,)))
    assert seen == [10]
    seen.clear()
    S.sample(logits, SamplingParams(temperature=0.6, top_p=0.9), penalty=_penalty(n, (9,)))
    assert seen == [4, 4, 2]


def test_penalties_applied_outside_the_sampler_take_their_rows_in_chunks(monkeypatch):
    # The repick after a decode graph and `greedy_pick`'s grammar rows call
    # PenaltyState.apply on every row of the step. Its [P, vocab] buffers then cover
    # `chunk_rows` penalised rows at a time, and the result is the same.
    logits = _logits()
    n = logits.size(0)
    for neutral in ((), (2, 9)):
        st, step = _penalty(n, neutral)
        whole = st.apply(logits, step)
        sizes = []
        real = PenaltyState._penalise

        def counting(self, out, step, w, part, _real=real, _sizes=sizes):
            _sizes.append(n - len(neutral) if part is None
                          else len(range(*part.indices(n - len(neutral)))))
            return _real(self, out, step, w, part)

        monkeypatch.setattr(PenaltyState, "_penalise", counting)
        S.chunk_rows = 3
        got = st.apply(logits, step, chunk_rows=S.penalty_chunk_rows)
        assert torch.equal(got, whole)
        assert max(sizes) == 3 and sum(sizes) == n - len(neutral)
        sizes.clear()
        S.penalised_step_kept = True                          # its peak was kept: whole
        assert torch.equal(st.apply(logits, step, chunk_rows=S.penalty_chunk_rows), whole)
        assert sizes == [n - len(neutral)]
        S.penalised_step_kept = False
        S.chunk_rows = 0
        monkeypatch.setattr(PenaltyState, "_penalise", real)


def test_a_penalty_step_part_holds_that_parts_rows():
    _, step = _penalty(10, (0, 1, 2, 5))               # penalised rows 3 4 6 7 8 9
    assert step.rows.tolist() == [3, 4, 6, 7, 8, 9]
    for a, b, rows, slots in ((0, 3, [], []), (3, 6, [0, 1], [3, 4]),
                              (6, 9, [0, 1, 2], [6, 7, 8]), (9, 12, [0], [9])):
        for part in (step.rows_slice(a, b),
                     step._replace(host_rows=None).rows_slice(a, b)):   # read from the device
            assert part.rows.tolist() == rows
            assert part.slots.tolist() == slots
            assert part.rep.shape == (len(rows), 1)
    _, every = _penalty(10)                             # every row penalised: rows is None
    part = every.rows_slice(3, 6)
    assert part.rows is None and part.slots.tolist() == [3, 4, 5]


def test_logprobs_in_chunks_are_the_logprobs_of_the_whole_step(monkeypatch):
    logits = _logits()
    n = logits.size(0)
    sampled = torch.arange(n) * 5 % PV
    for k in (0, 5):
        whole = S.compute_logprobs(logits, sampled, k)
        S.chunk_rows = 3
        got = S.compute_logprobs(logits, sampled, k)
        S.chunk_rows = 0
        for w, g in zip(whole, got):
            assert g.dtype == w.dtype and torch.equal(g, w)
    # No [rows, vocab] fp32 tensor of more rows than the chunk.
    rows_seen = []
    real = torch.Tensor.log_softmax

    def counting(self, *a, **kw):
        rows_seen.append(int(self.size(0)))
        return real(self, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "log_softmax", counting)
    S.chunk_rows = 4
    S.compute_logprobs(logits, sampled, 5)
    assert rows_seen == [4, 4, 2]


# --- GPU check of 2026-12-26 (PR #1385): no 503, but the row cap did the work ----------
#
# 1x A100-40, Qwen3-0.6B: growth kept 0.54 GiB, the peak of a step with the default
# request's sampling (temperature 1, no filter). The first burst used the served default
# (temperature 0.6, top-k 20, top-p 0.95): the sampling graphs were dropped and captured
# again while serving, and a 192-row step ran out of memory. Bursts with a penalty, with
# logprobs and with seeds ran out at 48, 26 and 29 rows. The serving-step measurement now
# runs its row-cap steps with those kinds of request before the pool grows.

QWEN3 = (0.6, 0.95, 20, 0.0)         # the served default of that start
KV_BYTES_PER_TOKEN = 114_688         # "kv=114688 B/token" in its auto-config line


def test_the_measured_kinds_of_request_end_with_the_served_default():
    cases = mp.sampling_step_cases(QWEN3)
    assert [extra for _, _, extra in cases] == ["logprobs", "penalties", "seeds", ""]
    # every kind runs with the served filters, and the plain served default runs last, so
    # the server starts with its sampling graphs captured
    assert all(params == QWEN3 for _, params, _ in cases)
    assert cases[-1][0] == "the served default"

    # no served default (the request protocol's own): the probe's filter set stands in
    cases = mp.sampling_step_cases(None)
    assert all(params == mp.SAMPLING_CASE_FILTERS for _, params, _ in cases)
    assert cases[-1][0] == "filters"

    # a served default that does not filter (temperature only): filters are still measured,
    # because a request may send them, and the served default still runs last
    cases = mp.sampling_step_cases((0.7, 1.0, -1, 0.0))
    assert [name for name, _, _ in cases][-2:] == ["filters", "the served default"]
    assert cases[-1][1] == (0.7, 1.0, -1, 0.0)
    assert cases[0][1] == mp.SAMPLING_CASE_FILTERS


def test_a_step_of_each_kind_carries_the_rows_keys_the_bridge_sends():
    batch = {"num_reqs": 5, "token_ids": np.arange(5, dtype=np.int32)}
    pen = mp.sampling_case_batch(batch, "penalties")
    assert pen["penalty_slots"].tolist() == [0, 1, 2, 3, 4]
    assert pen["repetition_penalty"].dtype == np.float32 and (pen["repetition_penalty"] != 1).all()
    assert (pen["frequency_penalty"] != 0).all() and (pen["presence_penalty"] != 0).all()
    # the runner reads them as a penalised step
    step = penalty_step(pen, 5, "cpu")
    assert step.rows is None and step.use_rep and step.use_freq and step.use_pres

    seeds = mp.sampling_case_batch(batch, "seeds")["seeds"]
    assert seeds.dtype == np.int64 and seeds.tolist() == [1000, -1, 1002, -1, 1004]

    assert mp.sampling_case_batch(batch, "logprobs") is batch
    assert mp.sampling_case_batch(batch, "") is batch
    assert "penalty_slots" not in batch and "seeds" not in batch     # the original is not written


def test_growth_keeps_the_largest_measured_step_and_the_line_says_what_is_left():
    # The default request's steps measured 0.54 GiB. Say a step of another kind measures
    # 0.85 GiB (an assumption for the arithmetic: the server measures its own number).
    default = [(int(0.03 * GIB), 0), (int(0.54 * GIB), 0)]
    kinds = [(int(0.85 * GIB), 0), (int(0.60 * GIB), 0)]
    keep, transient, persistent = mp.serve_margin(int(0.12 * GIB), default + kinds)
    assert keep == transient == int(0.85 * GIB) and persistent == 0
    more = keep - mp.serve_margin(int(0.12 * GIB), default)[0]
    # What that costs the pool of that start (327,440 tokens): under 1 %.
    tokens = more // KV_BYTES_PER_TOKEN
    assert 2_800 < tokens < 3_000 and tokens / 327_440 < 0.01
    # The penalty tables (3 bytes x vocab x 2 x 267 slots), allocated at start now: 0.23 GiB.
    tables = 3 * VOCAB * 2 * ROWS
    assert tables == 242_973_738 and 2_100 < tables // KV_BYTES_PER_TOKEN < 2_200

    line = mp.headroom_line(int(0.87 * GIB), keep, transient,
                            "267 one-token prompts [penalties]", KV_BYTES_PER_TOKEN)
    assert line.startswith("step headroom: 0.87 GiB free after the pool grew; the worst "
                           "measured step takes 0.85 GiB (267 one-token prompts [penalties]); "
                           "0.02 GiB to spare")
    assert "tokens of KV" in line
    # The start of 2026-12-26 would have read: 0.56 GiB free, and a real step that needed more.
    short = mp.headroom_line(int(0.56 * GIB), int(0.54 * GIB), int(0.85 * GIB), "x")
    assert "0.29 GiB SHORT" in short and "tokens of KV" not in short


def test_the_server_tells_the_runner_its_default_sampling():
    from tnd.serve import served_default_sampling
    assert served_default_sampling({}) is None
    assert served_default_sampling({"default_repetition_penalty": 1.1}) is None
    assert served_default_sampling({"default_temperature": 0.6, "default_top_k": 20,
                                    "default_top_p": 0.95}) == QWEN3
    assert served_default_sampling({"default_temperature": 0.7}) == (0.7, 1.0, -1, 0.0)


def test_the_penalty_tables_exist_before_the_pool_on_a_served_runner_only():
    # A server without default penalties allocated them at the first request with a penalty,
    # from the memory kept for a step. Start-up now allocates them on a runner `tnd.serve`
    # built; any other runner never receives a penalty slot and keeps the memory.
    import types
    from tnd.model_runner import GenerationModelRunner
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    r.device, r.dtype, r.sampler = "cpu", torch.bfloat16, Sampler()
    r.config, r._engine_vocab_size = types.SimpleNamespace(vocab_size=4096), None
    slots = mp.penalty_table_slots(8)
    assert slots == 16                        # 2 x max_num_seqs: the async loop's count
    assert r._allocate_penalty_tables(slots) == 0 and r._penalty_state.slots == 16
    assert mp.penalty_tables_at_start("serve")[0] is True
    for entry in ("llm", None):
        allocate, why = mp.penalty_tables_at_start(entry)
        assert allocate is False and "forward_bridge.cpp" in why
    # This start's tables: 3 B x 151,669 vocab x 534 slots, 2,118 tokens of its KV pool.
    table = mp.penalty_table_bytes(VOCAB, mp.penalty_table_slots(ROWS))
    assert table == 242_973_738
    line = mp.penalty_tables_line(534, VOCAB, table, KV_BYTES_PER_TOKEN, "why")
    assert "0.23 GiB taken from the KV pool, 2,118 tokens of KV (why)" in line


def test_each_sampler_keeps_its_own_row_chunks(monkeypatch):
    # Two runners in one process (a target and its draft) measure their own chunk.
    calls = []
    real = Sampler._draw

    def counting(logits, *a, **k):
        calls.append(int(logits.size(0)))
        return real(logits, *a, **k)

    monkeypatch.setattr(Sampler, "_draw", staticmethod(counting))
    logits = _logits()
    params = SamplingParams(temperature=0.6, top_p=0.9)
    a, b = Sampler(chunk_rows=4), Sampler(chunk_rows=3)
    a.sample(logits, params)
    assert calls == [4, 4, 2]
    calls.clear()
    b.sample(logits, params)
    assert calls == [3, 3, 3, 1]
    calls.clear()
    # A call on the class (tests, tools) draws every row at once, whatever a runner measured.
    Sampler.sample(logits, params)
    assert calls == [10]
    assert Sampler.UNCHUNKED.chunk_rows == 0 and a.penalty_chunk_rows == 4
    a.penalised_step_kept = True
    assert a.penalty_chunk_rows == 0
