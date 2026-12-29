"""The decode-graph gate is no stricter than what the eager sampler applies.

`decode_graph_cohort` decides whether a decode step replays the captured
greedy graph, a captured sampling-cohort graph, or runs eager. Since
`--generation-config auto` (#664), tnd_serve fills omitted request fields from
the checkpoint. For Qwen2.5 a `temperature=0` request then carries top_p=0.8,
top_k=20 and repetition_penalty=1.05. The old gate sent that to eager decode on
every step (c1 ITL 17.1 ms against 7.5 ms graphed, H100), although:

- at temperature 0 the sampler takes the argmax, so top_p/top_k/min_p cannot
  change the token;
- the sampler applies penalties only when `output_token_ids` is given, and the
  C++ server passes None, so the penalty changed nothing either.

CPU only: the gate is a pure function, and the sampler checks run on CPU logits.
"""
import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
if torch is not None:
    from tnd.cuda_graph import CUDAGraphRunner, canonical_sampling_cohort
    from tnd.model_runner import decode_graph_cohort
    from tnd.sampler import Sampler, SamplingParams

QWEN25 = dict(temperature=0.0, top_p=0.8, top_k=20, repetition_penalty=1.05)


@unittest.skipIf(torch is None, "needs torch")
class DecodeGraphCohortTest(unittest.TestCase):
    def test_qwen_defaults_from_the_server_take_the_greedy_graph(self):
        sp = SamplingParams(**QWEN25)
        self.assertEqual(decode_graph_cohort(sp, None), (True, None))

    def test_top_p_top_k_min_p_do_not_block_greedy(self):
        sp = SamplingParams(temperature=0.0, top_p=0.5, top_k=5, min_p=0.1)
        self.assertEqual(decode_graph_cohort(sp, [[1, 2]]), (True, None))

    def test_a_penalty_with_history_still_runs_eager(self):
        # LLM.generate / worker.py pass history, so the penalty is real there.
        sp = SamplingParams(**QWEN25)
        self.assertEqual(decode_graph_cohort(sp, [[1, 2]]), (False, None))
        sp = SamplingParams(temperature=0.7, frequency_penalty=0.5)
        self.assertEqual(decode_graph_cohort(sp, [[1]]), (False, None))

    def test_sampling_cohort_key(self):
        sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, min_p=0.05,
                            repetition_penalty=1.05)
        # The key holds the float32 values the captured graph samples with.
        f32 = lambda x: float(np.float32(x))  # noqa: E731
        self.assertEqual(decode_graph_cohort(sp, None),
                         (False, (f32(0.7), f32(0.8), 20, f32(0.05))))

    def test_default_greedy_unchanged(self):
        self.assertEqual(decode_graph_cohort(SamplingParams(temperature=0.0), None),
                         (True, None))

    def test_negative_temperature_never_forms_a_cohort(self):
        # The eager sampler guards scaling with `temperature > 0` and the
        # captured graph divides logits by the temperature, so a negative
        # temperature must run eager: a captured cohort would sample from
        # the sign-inverted distribution.
        sp = SamplingParams(temperature=-1.0, top_p=0.8, top_k=20)
        self.assertEqual(decode_graph_cohort(sp, None), (False, None))
        self.assertEqual(decode_graph_cohort(sp, [[1]]), (False, None))



@unittest.skipIf(torch is None, "needs torch")
class EagerSamplerAgreesTest(unittest.TestCase):
    """The premises: what the eager path would have produced is the argmax."""

    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.logits = torch.randn(4, 64, generator=g)
        self.argmax = self.logits.argmax(dim=-1)

    def test_greedy_ignores_top_p_top_k_min_p(self):
        sp = SamplingParams(temperature=0.0, top_p=0.1, top_k=1, min_p=0.9)
        tok, _ = Sampler.sample(self.logits, sp)
        self.assertTrue(torch.equal(tok, self.argmax))

    def test_penalty_without_history_is_not_applied(self):
        sp = SamplingParams(temperature=0.0, repetition_penalty=50.0)
        tok, _ = Sampler.sample(self.logits, sp, None)
        self.assertTrue(torch.equal(tok, self.argmax))
        # With history the same penalty does move the argmax, so the eager
        # path in that case is load-bearing.
        hist = [[int(t)] for t in self.argmax]
        tok, _ = Sampler.sample(self.logits, sp, hist)
        self.assertFalse(torch.equal(tok, self.argmax))


# 1x A100-40, Qwen3-0.6B: the serve log showed
#   Sampling cohort changed (0.6, 0.95, 20, 0.0) -> (0.6000000238418579,
#   0.949999988079071, 20, 0.0); dropping captured graphs
# The first tuple is the served default (Python floats); the second is the
# same setting read back at float32. They are one cohort.
SERVED_DEFAULT = (0.6, 0.95, 20, 0.0)
READ_BACK_F32 = (0.6000000238418579, 0.949999988079071, 20, 0.0)


class _Captured(Exception):
    pass


def _runner(cohort):
    """A CPU CUDAGraphRunner that reaches run()'s cohort check and records drops."""
    r = CUDAGraphRunner.__new__(CUDAGraphRunner)
    r.max_batch_size = 16
    r.buckets = [1, 2, 4, 8, 16]
    r._fi_is_fp8_kv = False
    r._collective_forward = False
    r._sampling_cohort = cohort
    r._sampling_graphs, r._sampling_graphs_fi = {}, {}
    r.drops = 0

    def drop():
        r.drops += 1
        r._sampling_cohort = None
    r._drop_sampling_graphs = drop

    def capture(bucket, t, tp, tk, mp):
        r.captured = (t, tp, tk, mp)
        raise _Captured()
    r._capture_sampling = capture
    r._capture_sampling_fi = capture
    return r


def _run(r, cohort):
    B = 16
    z = np.zeros(B, dtype=np.int32)
    with unittest.TestCase().assertRaises(_Captured):
        r.run(token_ids_cpu=z, positions_cpu=z, slot_mapping_cpu=z,
              block_table_cpu=np.zeros((B, 4), dtype=np.int32),
              seq_lens_cpu=z + 1, query_start_loc_cpu=np.arange(B + 1, dtype=np.int32),
              sample_indices_cpu=np.arange(B, dtype=np.int32),
              sampling_cohort=cohort)


@unittest.skipIf(torch is None, "needs torch")
class Float32CohortTest(unittest.TestCase):
    def test_float64_and_float32_forms_are_one_cohort(self):
        self.assertEqual(canonical_sampling_cohort(SERVED_DEFAULT),
                         canonical_sampling_cohort(READ_BACK_F32))

    def test_a_real_change_is_still_a_new_cohort(self):
        self.assertNotEqual(canonical_sampling_cohort((0.6, 0.95, 20, 0.0)),
                            canonical_sampling_cohort((0.7, 0.95, 20, 0.0)))
        self.assertNotEqual(canonical_sampling_cohort((0.6, 0.95, 20, 0.0)),
                            canonical_sampling_cohort((0.6, 0.95, 20, 0.05)))

    def test_none_and_row_cohort_pass_through(self):
        from tnd.cuda_graph import ROW_SAMPLING_COHORT
        self.assertIsNone(canonical_sampling_cohort(None))
        self.assertEqual(canonical_sampling_cohort(ROW_SAMPLING_COHORT), ROW_SAMPLING_COHORT)

    def test_decode_graph_cohort_agrees_across_precisions(self):
        a = decode_graph_cohort(SamplingParams(temperature=0.6, top_p=0.95, top_k=20), None)
        b = decode_graph_cohort(SamplingParams(temperature=float(np.float32(0.6)),
                                               top_p=float(np.float32(0.95)), top_k=20), None)
        self.assertEqual(a, b)

    def test_the_entry_key_is_already_canonical(self):
        # `run` does not round the key again: `decode_graph_cohort` is where the
        # settings enter, and its key must already be the float32 form.
        for cohort in (SERVED_DEFAULT, READ_BACK_F32, (0.7, 0.8, 20, 0.05)):
            key = _entry_key(cohort)
            self.assertEqual(canonical_sampling_cohort(key), key)

    def test_run_keeps_the_graphs_when_only_the_precision_changes(self):
        # The cohort the runner holds after capturing for the served default.
        r = _runner(_entry_key(SERVED_DEFAULT))
        _run(r, _entry_key(READ_BACK_F32))
        self.assertEqual(r.drops, 0)
        # The other order: the runner holds the read-back, the default arrives.
        r = _runner(_entry_key(READ_BACK_F32))
        _run(r, _entry_key(SERVED_DEFAULT))
        self.assertEqual(r.drops, 0)
        # The graph is captured with the float32 values its buffers hold.
        self.assertEqual(r.captured, canonical_sampling_cohort(SERVED_DEFAULT))

    def test_run_drops_the_graphs_on_a_real_change(self):
        r = _runner(_entry_key(SERVED_DEFAULT))
        _run(r, _entry_key((0.7, 0.95, 20, 0.0)))
        self.assertEqual(r.drops, 1)


def _entry_key(cohort):
    """The key `decode_graph_cohort` hands `run` for these settings."""
    t, tp, tk, mp = cohort
    return decode_graph_cohort(
        SamplingParams(temperature=t, top_p=tp, top_k=tk, min_p=mp), None)[1]


if __name__ == "__main__":
    unittest.main()
