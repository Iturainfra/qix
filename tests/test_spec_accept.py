"""Tests for GPU per-row speculative acceptance (DSpark D4: ``tnd.spec_accept``).

Covers:
- ``test_greedy_matches_verify_greedy`` (prefixes 0..gamma, spec_k caps)
- ``test_rejection_preserves_distribution`` (chi^2 goodness-of-fit at temp=1.0, top_p=0.95)
- ``test_mixed_rows`` (greedy + sampled + distinct filters + spec_k=0 in one batch)
- ``test_seeded_determinism`` (same seed/pos bit-identical; different seed/pos distinct)
- ``test_eos_trunc`` (draft 0, mid draft, bonus, rejected draft ignored, ignore_eos=True)
- ``test_no_host_sync_in_forward`` (forbids .item(), .cpu(), .tolist(), .numpy(), nonzero)
- ``test_flashinfer_default_is_decided_once`` (off unless overridden; no env read per step)

    python3 -m pytest tests/test_spec_accept.py -v
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _chi2_sf(x: float, df: int) -> float:
    """Upper-tail survival function P(Chi2(df) >= x) without scipy.

    Uses regularized upper incomplete gamma Q(df/2, x/2) via series expansion
    for small x and Lentz continued fraction for large x.
    """
    if df <= 0:
        raise ValueError("df must be positive")
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    z = 0.5 * x
    gln = math.lgamma(a)
    if z < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p = total * math.exp(-z + a * math.log(z) - gln)
        return max(0.0, min(1.0, 1.0 - p))
    b = z + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / max(b, 1e-300)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(-z + a * math.log(z) - gln) * h
    return max(0.0, min(1.0, q))


@unittest.skipIf(torch is None, "torch not installed")
class SpecAcceptTest(unittest.TestCase):
    def test_greedy_matches_verify_greedy(self):
        from tnd.spec_accept import accept_speculative_batch

        gamma, vocab = 5, 32
        # Row 0..5 accept 0..5 drafts respectively;
        # Row 6 has spec_k=0; Row 7 matches all 5 drafts but is capped at spec_k=2.
        B = 8
        target_logits = torch.full((B, gamma + 1, vocab), -10.0, dtype=torch.float32)
        expected_targets = torch.arange(gamma + 1, dtype=torch.int64).unsqueeze(0).expand(B, -1) + 3
        for b in range(B):
            for j in range(gamma + 1):
                target_logits[b, j, expected_targets[b, j]] = 20.0

        draft_ids = expected_targets[:, :gamma].clone()
        for b in range(6):
            if b < gamma:
                draft_ids[b, b] = (draft_ids[b, b] + 1) % vocab
        draft_ids[6, :] = 0  # ignored since spec_k=0

        spec_k = torch.tensor([5, 5, 5, 5, 5, 5, 0, 2], dtype=torch.int32)
        temps = torch.zeros(B, dtype=torch.float32)
        res = accept_speculative_batch(
            draft_ids=draft_ids,
            draft_probs=None,
            target_logits=target_logits,
            temperatures=temps,
            spec_k=spec_k,
        )

        want_a = [0, 1, 2, 3, 4, 5, 0, 2]
        self.assertEqual(res.accepted_drafts.tolist(), want_a)
        self.assertEqual(res.accepted_counts.tolist(), [a + 1 for a in want_a])
        self.assertEqual(res.hit_eos.tolist(), [False] * B)
        for b, a in enumerate(want_a):
            want_row = expected_targets[b, : a + 1].tolist() + [-1] * (gamma - a)
            self.assertEqual(res.emitted_tokens[b].tolist(), want_row, f"row {b}")

    def test_rejection_preserves_distribution(self):
        from tnd.sampler import row_filtered_probs
        from tnd.spec_accept import accept_speculative_batch

        B, V = 40000, 16
        g = torch.Generator().manual_seed(20261228)

        # Skewed target logits so top_p=0.95 genuinely truncates the tail.
        base_logits = torch.tensor(
            [2.8, 2.3, 1.9, 1.5, 1.2, 0.9, 0.5, 0.1, -0.4, -0.9, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0],
            dtype=torch.float32,
        )
        temp_s = torch.ones(B, dtype=torch.float32)
        top_p_s = torch.full((B,), 0.95, dtype=torch.float32)
        top_k_s = torch.full((B,), -1, dtype=torch.int64)
        min_p_s = torch.zeros(B, dtype=torch.float32)

        p_ref = row_filtered_probs(
            base_logits.unsqueeze(0),
            torch.tensor([1.0]),
            torch.tensor([0.95]),
            torch.tensor([-1], dtype=torch.int64),
            torch.tensor([0.0]),
        ).squeeze(0).to(torch.float64)
        # Confirm top_p=0.95 actually dropped tail tokens.
        self.assertTrue((p_ref == 0).any(), "expected top_p=0.95 to mask tail tokens")

        # Deliberately mismatched proposal q, including a zero-prob entry on a
        # token inside the target nucleus to exercise q_d == 0, p_d > 0 too.
        q_raw = torch.tensor(
            [0.08, 0.04, 0.0, 0.16, 0.12, 0.10, 0.08, 0.06, 0.06, 0.05, 0.05, 0.05, 0.04, 0.04, 0.04, 0.03],
            dtype=torch.float32,
        )
        q_ref = q_raw / q_raw.sum()
        draft_ids = torch.multinomial(q_ref.expand(B, -1), num_samples=1, generator=g)  # [B, 1]

        target_logits = base_logits.view(1, 1, V).expand(B, 2, V).contiguous()
        draft_probs = q_ref.view(1, 1, V).expand(B, 1, V).contiguous()
        seeds = torch.arange(B, dtype=torch.int64) * 131 + 17
        positions = torch.zeros(B, dtype=torch.int64)

        res = accept_speculative_batch(
            draft_ids=draft_ids,
            draft_probs=draft_probs,
            target_logits=target_logits,
            temperatures=temp_s,
            top_p=top_p_s,
            top_k=top_k_s,
            seeds=seeds,
            positions=positions,
            min_p=min_p_s,
            use_flashinfer=False,
        )

        # First emitted token must be distributed exactly as p_ref.
        first_tok = res.emitted_tokens[:, 0]
        counts = torch.bincount(first_tok, minlength=V).to(torch.float64)
        expected = p_ref * float(B)

        # Zero mass may ever land on tokens filtered out by top_p=0.95.
        masked = p_ref == 0
        self.assertEqual(int(counts[masked].sum().item()), 0)

        keep = expected >= 5.0
        chi2 = float(((counts[keep] - expected[keep]) ** 2 / expected[keep]).sum().item())
        df = int(keep.sum().item()) - 1
        self.assertGreaterEqual(df, 4)
        pval = _chi2_sf(chi2, df)
        self.assertGreater(pval, 0.001, f"chi2={chi2:.3f} df={df} p={pval:.6g}")

    def test_mixed_rows(self):
        from tnd.spec_accept import accept_speculative_batch

        B, gamma, V = 5, 4, 24
        g = torch.Generator().manual_seed(99)
        target_logits = torch.randn((B, gamma + 1, V), generator=g, dtype=torch.float32)
        draft_ids = torch.randint(0, V, (B, gamma), generator=g, dtype=torch.int64)
        # Force row 0 (greedy) to match first 2 drafts.
        draft_ids[0, :2] = target_logits[0, :2].argmax(dim=-1)
        draft_ids[0, 2] = (target_logits[0, 2].argmax(dim=-1) + 1) % V
        draft_probs = torch.softmax(torch.randn((B, gamma, V), generator=g, dtype=torch.float32), dim=-1)

        temps = torch.tensor([0.0, 0.0, 0.7, 1.3, 1.0], dtype=torch.float32)
        top_p = torch.tensor([1.0, 1.0, 0.9, 0.95, 1.0], dtype=torch.float32)
        top_k = torch.tensor([-1, -1, 8, -1, 5], dtype=torch.int64)
        seeds = torch.tensor([101, 202, 303, 404, 505], dtype=torch.int64)
        positions = torch.tensor([5, 12, 33, 7, 99], dtype=torch.int64)
        spec_k = torch.tensor([4, 0, 4, 2, 0], dtype=torch.int32)

        batched = accept_speculative_batch(
            draft_ids=draft_ids,
            draft_probs=draft_probs,
            target_logits=target_logits,
            temperatures=temps,
            top_p=top_p,
            top_k=top_k,
            seeds=seeds,
            positions=positions,
            spec_k=spec_k,
            use_flashinfer=False,
        )

        # Row 0 greedy prefix length is 2 -> emits 3 tokens.
        self.assertEqual(int(batched.accepted_drafts[0]), 2)
        self.assertEqual(int(batched.accepted_counts[0]), 3)
        # spec_k == 0 rows emit exactly 1 token and 0 accepted drafts.
        self.assertEqual(int(batched.accepted_counts[1]), 1)
        self.assertEqual(int(batched.accepted_drafts[1]), 0)
        self.assertEqual(int(batched.accepted_counts[4]), 1)
        self.assertEqual(int(batched.accepted_drafts[4]), 0)

        for b in range(B):
            solo = accept_speculative_batch(
                draft_ids=draft_ids[b : b + 1],
                draft_probs=draft_probs[b : b + 1],
                target_logits=target_logits[b : b + 1],
                temperatures=temps[b : b + 1],
                top_p=top_p[b : b + 1],
                top_k=top_k[b : b + 1],
                seeds=seeds[b : b + 1],
                positions=positions[b : b + 1],
                spec_k=spec_k[b : b + 1],
                use_flashinfer=False,
            )
            self.assertTrue(torch.equal(batched.accepted_counts[b : b + 1], solo.accepted_counts), f"row {b}")
            self.assertTrue(torch.equal(batched.emitted_tokens[b : b + 1], solo.emitted_tokens), f"row {b}")
            self.assertTrue(torch.equal(batched.accepted_drafts[b : b + 1], solo.accepted_drafts), f"row {b}")
            self.assertTrue(torch.equal(batched.hit_eos[b : b + 1], solo.hit_eos), f"row {b}")

    def test_seeded_determinism(self):
        from tnd.spec_accept import accept_speculative_batch

        B, gamma, V = 32, 4, 20
        g = torch.Generator().manual_seed(77)
        target_logits = torch.randn((B, gamma + 1, V), generator=g, dtype=torch.float32)
        draft_ids = torch.randint(0, V, (B, gamma), generator=g, dtype=torch.int64)
        draft_probs = torch.softmax(torch.randn((B, gamma, V), generator=g, dtype=torch.float32), dim=-1)
        temps = torch.full((B,), 1.0, dtype=torch.float32)
        seeds = torch.arange(B, dtype=torch.int64) + 1000
        positions = torch.arange(B, dtype=torch.int64) + 50

        r1 = accept_speculative_batch(draft_ids, draft_probs, target_logits, temps, seeds=seeds, positions=positions)
        r2 = accept_speculative_batch(draft_ids, draft_probs, target_logits, temps, seeds=seeds, positions=positions)
        self.assertTrue(torch.equal(r1.accepted_counts, r2.accepted_counts))
        self.assertTrue(torch.equal(r1.emitted_tokens, r2.emitted_tokens))
        self.assertTrue(torch.equal(r1.accepted_drafts, r2.accepted_drafts))

        r_seed = accept_speculative_batch(
            draft_ids, draft_probs, target_logits, temps, seeds=seeds + 777, positions=positions
        )
        r_pos = accept_speculative_batch(
            draft_ids, draft_probs, target_logits, temps, seeds=seeds, positions=positions + 13
        )
        self.assertFalse(torch.equal(r1.emitted_tokens, r_seed.emitted_tokens))
        self.assertFalse(torch.equal(r1.emitted_tokens, r_pos.emitted_tokens))

    def test_eos_trunc(self):
        from tnd.spec_accept import accept_speculative_batch

        EOS = 9
        gamma, V = 4, 16
        B = 6
        target_logits = torch.full((B, gamma + 1, V), -10.0, dtype=torch.float32)
        # Default target sequence: [3, 4, 5, 6, 7]
        seq = torch.tensor([3, 4, 5, 6, 7], dtype=torch.int64).unsqueeze(0).repeat(B, 1)
        # Row 0: EOS at draft 0
        seq[0, 0] = EOS
        # Row 1: EOS at draft 2 (mid draft)
        seq[1, 2] = EOS
        # Row 2: EOS at bonus position (after accepting 2 drafts -> reject at 2)
        seq[2, 2] = EOS
        # Row 3: rejected draft 2 equals EOS, accepted draft 0..1, next token at 1 != EOS
        # (handled in draft_ids below)
        # Row 4: EOS at draft 1, ignore_eos=True
        seq[4, 1] = EOS
        # Row 5: spec_k=0 and position 0 is EOS
        seq[5, 0] = EOS

        for b in range(B):
            for j in range(gamma + 1):
                target_logits[b, j, seq[b, j]] = 20.0

        draft_ids = seq[:, :gamma].clone()
        # Row 2 rejects draft 2 so EOS arrives as correction/bonus token at idx 2.
        draft_ids[2, 2] = 1
        # Row 3 rejects draft 1, while draft 2 happens to be EOS (must NOT trigger EOS).
        draft_ids[3, 1] = 1
        draft_ids[3, 2] = EOS

        ignore_eos = torch.tensor([False, False, False, False, True, False], dtype=torch.bool)
        spec_k = torch.tensor([4, 4, 4, 4, 4, 0], dtype=torch.int32)
        res = accept_speculative_batch(
            draft_ids=draft_ids,
            draft_probs=None,
            target_logits=target_logits,
            temperatures=torch.zeros(B, dtype=torch.float32),
            eos_token_ids=torch.tensor([EOS], dtype=torch.int64),
            ignore_eos=ignore_eos,
            spec_k=spec_k,
        )

        # Row 0: EOS at draft 0 -> count=1, accepted_drafts=1, hit_eos=True
        self.assertEqual(int(res.accepted_counts[0]), 1)
        self.assertEqual(int(res.accepted_drafts[0]), 1)
        self.assertTrue(bool(res.hit_eos[0]))
        self.assertEqual(res.emitted_tokens[0].tolist(), [EOS, -1, -1, -1, -1])

        # Row 1: EOS at draft 2 -> count=3, accepted_drafts=3, hit_eos=True
        self.assertEqual(int(res.accepted_counts[1]), 3)
        self.assertEqual(int(res.accepted_drafts[1]), 3)
        self.assertTrue(bool(res.hit_eos[1]))
        self.assertEqual(res.emitted_tokens[1].tolist(), [3, 4, EOS, -1, -1])

        # Row 2: drafts 0..1 accepted, correction at 2 is EOS -> count=3, accepted_drafts=2, hit_eos=True
        self.assertEqual(int(res.accepted_counts[2]), 3)
        self.assertEqual(int(res.accepted_drafts[2]), 2)
        self.assertTrue(bool(res.hit_eos[2]))
        self.assertEqual(res.emitted_tokens[2].tolist(), [3, 4, EOS, -1, -1])

        # Row 3: draft 0 accepted, rejected at 1 (emits target[1]=4); rejected draft 2==EOS ignored
        self.assertEqual(int(res.accepted_counts[3]), 2)
        self.assertEqual(int(res.accepted_drafts[3]), 1)
        self.assertFalse(bool(res.hit_eos[3]))
        self.assertEqual(res.emitted_tokens[3].tolist(), [3, 4, -1, -1, -1])

        # Row 4: ignore_eos=True -> all 4 drafts + bonus emitted, hit_eos=False
        self.assertEqual(int(res.accepted_counts[4]), 5)
        self.assertEqual(int(res.accepted_drafts[4]), 4)
        self.assertFalse(bool(res.hit_eos[4]))
        self.assertEqual(res.emitted_tokens[4].tolist(), [3, EOS, 5, 6, 7])

        # Row 5: spec_k=0 emitting EOS -> count=1, accepted_drafts=0, hit_eos=True
        self.assertEqual(int(res.accepted_counts[5]), 1)
        self.assertEqual(int(res.accepted_drafts[5]), 0)
        self.assertTrue(bool(res.hit_eos[5]))
        self.assertEqual(res.emitted_tokens[5].tolist(), [EOS, -1, -1, -1, -1])

    def test_flashinfer_default_is_decided_once(self):
        from tnd import spec_accept
        from tnd.config import dspark_flashinfer_accept_decision

        env = "TND_DSPARK_FLASHINFER_ACCEPT"
        with mock.patch.dict(os.environ), mock.patch.object(spec_accept, "_FI_DEFAULT", []):
            os.environ.pop(env, None)
            on, why = dspark_flashinfer_accept_decision()
            self.assertFalse(on)
            self.assertIn("UNMEASURED", why)
            self.assertFalse(spec_accept._flashinfer_default())
            os.environ[env] = "1"
            self.assertEqual(dspark_flashinfer_accept_decision(),
                             (True, f"{env} (explicit A/B override)"))
            self.assertFalse(spec_accept._flashinfer_default())   # the first read stands
            os.environ[env] = "yes"
            with self.assertRaises(ValueError):
                dspark_flashinfer_accept_decision()

    def test_no_host_sync_in_forward(self):
        from tnd.spec_accept import accept_speculative_batch

        B, gamma, V = 6, 4, 16
        g = torch.Generator().manual_seed(7)
        target_logits = torch.randn((B, gamma + 1, V), generator=g, dtype=torch.float32)
        draft_ids = torch.randint(0, V, (B, gamma), generator=g, dtype=torch.int64)
        draft_probs = torch.softmax(torch.randn((B, gamma, V), generator=g, dtype=torch.float32), dim=-1)
        temps = torch.tensor([0.0, 1.0, 0.8, 0.0, 1.2, 1.0], dtype=torch.float32)
        top_p = torch.tensor([1.0, 0.95, 0.9, 1.0, 1.0, 0.85], dtype=torch.float32)
        top_k = torch.tensor([-1, 10, -1, -1, 6, -1], dtype=torch.int64)
        seeds = torch.arange(B, dtype=torch.int64) + 11
        positions = torch.arange(B, dtype=torch.int64) + 3
        eos_ids = torch.tensor([0, 2], dtype=torch.int64)
        ignore_eos = torch.tensor([False, False, True, False, False, False], dtype=torch.bool)
        spec_k = torch.tensor([4, 4, 2, 0, 3, 0], dtype=torch.int32)

        def _forbid(*_args, **_kwargs):
            raise AssertionError("host sync forbidden in accept_speculative_batch")

        with (
            mock.patch.object(torch.Tensor, "item", _forbid),
            mock.patch.object(torch.Tensor, "cpu", _forbid),
            mock.patch.object(torch.Tensor, "tolist", _forbid),
            mock.patch.object(torch.Tensor, "numpy", _forbid),
            mock.patch.object(torch, "nonzero", _forbid),
        ):
            res = accept_speculative_batch(
                draft_ids=draft_ids,
                draft_probs=draft_probs,
                target_logits=target_logits,
                temperatures=temps,
                top_p=top_p,
                top_k=top_k,
                seeds=seeds,
                positions=positions,
                eos_token_ids=eos_ids,
                ignore_eos=ignore_eos,
                spec_k=spec_k,
                use_flashinfer=False,
            )
            # Also confirm use_flashinfer=True on CPU falls back with zero host sync.
            res_fi = accept_speculative_batch(
                draft_ids=draft_ids,
                draft_probs=draft_probs,
                target_logits=target_logits,
                temperatures=temps,
                top_p=top_p,
                top_k=top_k,
                seeds=seeds,
                positions=positions,
                eos_token_ids=eos_ids,
                ignore_eos=ignore_eos,
                spec_k=spec_k,
                use_flashinfer=True,
                uniform_spec_k=gamma,
            )

        self.assertEqual(tuple(res.accepted_counts.shape), (B,))
        self.assertEqual(tuple(res.emitted_tokens.shape), (B, gamma + 1))
        self.assertEqual(tuple(res_fi.accepted_counts.shape), (B,))


if __name__ == "__main__":
    unittest.main()
