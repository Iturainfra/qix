"""DeepSeek-V4.1 on TND's paged cache (``tnd.models.deepseek_v41_paged.V41PagedRunner``)
against TND's eager V4.1 model, which equals DeepSeek's reference
(``tests/test_deepseek_v41_model.py``).

The runner keeps every byte of history in block arenas addressed by the server's
block table. Blocks are scattered and out of order here, as a real allocator
hands them out.

What is pinned:
1. One sequence: a prefill plus 10 decode steps equal the eager model bit for bit.
2. A prompt in two chunks (25 + 15 tokens, so a ratio-2 group is split across the
   two calls) equals one prefill, and so do the decode steps after it.
3. A prefix-cache hit: a second sequence points its block table at the first
   one's two full blocks and computes only its last 8 tokens. Its logits equal a
   full prefill of its own 40 tokens.
4. Two copies of one sequence, in different blocks, decoded as one batch, stay
   bit-identical to each other: no row reads another row's arena.
5. Three sequences of different lengths, decoded as one batch, produce the same
   tokens as each sequence alone. Logits match within GEMM rounding on the first
   step. Later steps are not bit-equal: a GEMM over more rows rounds
   differently, the stored KV inherits that, and a near-tied bf16 top-k pick can
   flip. That is batch variance, not addressing (point 4 rules that out).

    python3 -m pytest tests/test_deepseek_v41_paged.py -v
"""
from __future__ import annotations

import contextlib
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 16
_ROW_EINSUMS = frozenset({
    "bsgd,grd->bsgr",
    "bshd,btd->bsht",
    "bmhd,bmkd->bmhk",
    "bmhk,bmkd->bmhd",
})


@contextlib.contextmanager
def _rowwise_cpu_gemms():
    """Run CPU ``F.linear`` and sequence-batched V4.1 ``torch.einsum`` contractions
    one query row at a time so batch row-count rounding does not mask addressing
    differences against ``B=1`` eager steps."""
    orig_linear = torch.nn.functional.linear
    orig_einsum = torch.einsum

    def _linear(x, weight, bias=None):
        if x.device.type != "cpu" or x.dim() < 2:
            return orig_linear(x, weight, bias)
        x2 = x.reshape(-1, x.shape[-1])
        if x2.shape[0] == 0:
            return orig_linear(x, weight, bias)
        if x2.shape[0] == 1:
            return orig_linear(x2, weight, bias).reshape(*x.shape[:-1], weight.shape[0])
        return torch.cat(
            [orig_linear(x2[i:i + 1], weight, bias) for i in range(x2.shape[0])],
            dim=0,
        ).reshape(*x.shape[:-1], weight.shape[0])

    def _einsum(eq, *ops):
        if (eq not in _ROW_EINSUMS or len(ops) != 2
                or not all(torch.is_tensor(t) for t in ops)
                or ops[0].device.type != "cpu"):
            return orig_einsum(eq, *ops)
        a, b = ops
        if a.shape[0] == 0 or a.shape[1] == 0:
            return orig_einsum(eq, a, b)
        if eq == "bsgd,grd->bsgr":
            return torch.cat([
                torch.cat([
                    orig_einsum(eq, a[bi:bi + 1, si:si + 1], b)
                    for si in range(a.shape[1])
                ], dim=1)
                for bi in range(a.shape[0])
            ], dim=0)
        if eq == "bshd,btd->bsht":
            if b.shape[1] == 0:
                return orig_einsum(eq, a, b)
            return torch.cat([
                torch.cat([
                    torch.cat([
                        orig_einsum(eq, a[bi:bi + 1, si:si + 1], b[bi:bi + 1, ti:ti + 1])
                        for ti in range(b.shape[1])
                    ], dim=3)
                    for si in range(a.shape[1])
                ], dim=1)
                for bi in range(a.shape[0])
            ], dim=0)
        return torch.cat([
            torch.cat([
                orig_einsum(eq, a[bi:bi + 1, mi:mi + 1], b[bi:bi + 1, mi:mi + 1])
                for mi in range(a.shape[1])
            ], dim=1)
            for bi in range(a.shape[0])
        ], dim=0)

    with mock.patch.object(torch.nn.functional, "linear", _linear), \
            mock.patch.object(torch, "einsum", _einsum):
        yield


def _topk_per_row(s, n_ent, k):
    """Per-row top-k over each sequence's own entries (avoids padded -inf ties)."""
    out = torch.full((s.shape[0], k), 10 ** 9, dtype=torch.long, device=s.device)
    for b in range(s.shape[0]):
        n = int(n_ent[b])
        kk = min(k, n)
        if kk:
            out[b, :kk] = s[b, :n].topk(kk, sorted=False).indices.sort().values
    return out


def _candidate_blocks_per_row(s, lens, topk_blocks, block_size):
    """`select_candidate_blocks` at decode, each row at its own width. Where two blocks score
    the same, ``topk`` picks by width, and a batch pads a short row to the longest one."""
    from tnd.models.deepseek_v41_layers import select_candidate_blocks
    if s.shape[1] != 1:                                    # a prompt: its own width already
        return select_candidate_blocks(s, lens, topk_blocks, block_size)
    out = torch.zeros_like(s, dtype=torch.bool)
    for b in range(s.shape[0]):
        n = int(lens[b])
        if n:
            out[b:b + 1, :, :n] = select_candidate_blocks(s[b:b + 1, :, :n], lens[b:b + 1],
                                                          topk_blocks, block_size)
    return out


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


@unittest.skipIf(torch is None, "torch not installed")
class PagedRunner(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, self.args, _, self.eager = _pair()
        self.make = lambda: V41PagedRunner(self.eager, num_blocks=32, block_size=BS)
        self.g = torch.Generator().manual_seed(7)

    def _eager(self, ids, n_dec, tokens=None):
        """Eager logits for a prefill of ``ids`` then ``n_dec`` greedy steps
        (or the given ``tokens``)."""
        self.eager.reset_caches()
        with torch.inference_mode():
            out = [self.eager(ids.unsqueeze(0), 0)[0]]
            for k in range(n_dec):
                t = (out[-1].argmax(-1, keepdim=True) if tokens is None
                     else torch.tensor([tokens[k]]))
                out.append(self.eager(t.unsqueeze(0), ids.numel() + k)[0])
        return out

    def _run(self, r, toks, start, bt):
        """One sequence, tokens ``toks`` at positions ``start ..``, one call."""
        n = toks.numel()
        return r(toks, torch.arange(start, start + n), slot_mapping=_slots(bt[0], range(start, start + n)),
                 block_table=bt, query_start_loc=torch.tensor([0, n]))

    def test_one_sequence_equals_the_eager_model(self):
        x = torch.randint(0, self.args.vocab_size, (40,), generator=self.g)
        bt = torch.tensor([[5, 9, 2, 7, 11, 13, 1, 3]], dtype=torch.int32)
        want = self._eager(x, 10)
        r = self.make()
        with torch.inference_mode():
            got = [self._run(r, x, 0, bt)[-1]]
            for k in range(10):
                got.append(self._run(r, got[-1].argmax().view(1), 40 + k, bt)[0])
        for k, (a, b) in enumerate(zip(got, want)):
            self.assertTrue(torch.equal(a, b), f"step {k}")

    def test_a_chunked_prompt_equals_one_prefill(self):
        x = torch.randint(0, self.args.vocab_size, (40,), generator=self.g)
        bt = torch.tensor([[3, 5, 7, 9]], dtype=torch.int32)
        want = self._eager(x, 3)
        r = self.make()
        with torch.inference_mode():
            self._run(r, x[:25], 0, bt)                    # ends inside a ratio-2 group
            got = [self._run(r, x[25:], 25, bt)[-1]]
            for k in range(3):
                got.append(self._run(r, got[-1].argmax().view(1), 40 + k, bt)[0])
        for k, (a, b) in enumerate(zip(got, want)):
            self.assertTrue(torch.equal(a, b), f"step {k}")

    def test_a_prefix_cache_hit_reads_the_cached_blocks(self):
        a = torch.randint(0, self.args.vocab_size, (40,), generator=self.g)
        b = torch.cat([a[:32], torch.randint(0, self.args.vocab_size, (8,), generator=self.g)])
        bt_a = torch.tensor([[5, 9, 2]], dtype=torch.int32)
        bt_b = torch.tensor([[5, 9, 20]], dtype=torch.int32)    # blocks 5, 9 shared
        r = self.make()
        with torch.inference_mode():
            self._run(r, a, 0, bt_a)
            got = self._run(r, b[32:], 32, bt_b)[-1]
        self.assertTrue(torch.equal(got, self._eager(b, 0)[0]))

    def test_twin_rows_in_different_blocks_stay_identical(self):
        x = torch.randint(0, self.args.vocab_size, (23,), generator=self.g)
        bt = torch.tensor([[6, 7, 8], [12, 3, 14]], dtype=torch.int32)
        r = self.make()
        with torch.inference_mode():
            lg = r(torch.cat([x, x]), torch.cat([torch.arange(23)] * 2),
                   slot_mapping=torch.cat([_slots(bt[0], range(23)), _slots(bt[1], range(23))]),
                   block_table=bt, query_start_loc=torch.tensor([0, 23, 46]))
            self.assertTrue(torch.equal(lg[22], lg[45]))
            cur = torch.stack([lg[22].argmax(), lg[45].argmax()])
            for k in range(10):
                p = 23 + k
                lg = r(cur, torch.tensor([p, p]),
                       slot_mapping=torch.cat([_slots(bt[0], [p]), _slots(bt[1], [p])]),
                       block_table=bt, query_start_loc=torch.arange(3))
                self.assertTrue(torch.equal(lg[0], lg[1]), f"decode step {k}")
                cur = lg.argmax(-1)

    def test_a_batch_decodes_the_tokens_each_sequence_decodes_alone(self):
        lens = [40, 23, 9]                                  # two end inside a ratio-2 group
        seqs = [torch.randint(0, self.args.vocab_size, (n,), generator=self.g) for n in lens]
        bt = torch.tensor([[1, 2, 3, 4], [6, 7, 8, 0], [10, 11, 0, 0]], dtype=torch.int32)
        r = self.make()
        steps = 8
        with torch.inference_mode():
            qsl = [0, 40, 63, 72]
            lg = r(torch.cat(seqs), torch.cat([torch.arange(n) for n in lens]),
                   slot_mapping=torch.cat([_slots(bt[b], range(n)) for b, n in enumerate(lens)]),
                   block_table=bt, query_start_loc=torch.tensor(qsl))
            got = [[lg[qsl[b + 1] - 1]] for b in range(3)]
            for k in range(steps):
                cur = torch.stack([got[b][-1].argmax() for b in range(3)])
                p = [lens[b] + k for b in range(3)]
                lg = r(cur, torch.tensor(p),
                       slot_mapping=torch.cat([_slots(bt[b], [p[b]]) for b in range(3)]),
                       block_table=bt, query_start_loc=torch.arange(4))
                for b in range(3):
                    got[b].append(lg[b])
        for b in range(3):
            want = self._eager(seqs[b], steps)
            self.assertTrue(torch.equal(got[b][0], want[0]), f"seq {b} prefill")
            torch.testing.assert_close(got[b][1], want[1], rtol=0, atol=1e-5)
            self.assertEqual([int(t.argmax()) for t in got[b]],
                             [int(t.argmax()) for t in want], f"seq {b} tokens")

    def test_a_batch_equals_each_sequence_bit_for_bit_with_per_row_arithmetic(self):
        # Row-wise GEMMs and per-row picks take out batch rounding and top-k ties, the two
        # ways a batch differs from one sequence without an addressing error. Without the
        # per-row block pick, sequence 1 differs at step 7 on macOS arm64: blocks 0 and 2
        # both score 0.0, and width 47 keeps another one than width 30.
        import tnd.models.deepseek_v41_paged as paged
        lens = [40, 23, 9]
        seqs = [torch.randint(0, self.args.vocab_size, (n,), generator=self.g) for n in lens]
        bt = torch.tensor([[1, 2, 3, 4], [6, 7, 8, 0], [10, 11, 0, 0]], dtype=torch.int32)
        steps = 8
        r_exact = self.make()
        with _rowwise_cpu_gemms(), torch.inference_mode():
            with mock.patch.object(paged.V41PagedRunner, "_topk_entries",
                                   staticmethod(_topk_per_row)), \
                    mock.patch.object(paged, "select_candidate_blocks", _candidate_blocks_per_row):
                qsl = [0, 40, 63, 72]
                lg = r_exact(torch.cat(seqs), torch.cat([torch.arange(n) for n in lens]),
                             slot_mapping=torch.cat([_slots(bt[b], range(n)) for b, n in enumerate(lens)]),
                             block_table=bt, query_start_loc=torch.tensor(qsl))
                got_exact = [[lg[qsl[b + 1] - 1]] for b in range(3)]
                for k in range(steps):
                    cur = torch.stack([got_exact[b][-1].argmax() for b in range(3)])
                    p = [lens[b] + k for b in range(3)]
                    lg = r_exact(cur, torch.tensor(p),
                                 slot_mapping=torch.cat([_slots(bt[b], [p[b]]) for b in range(3)]),
                                 block_table=bt, query_start_loc=torch.arange(4))
                    for b in range(3):
                        got_exact[b].append(lg[b])
            for b in range(3):
                want_exact = self._eager(seqs[b], steps)
                for k, (a, w) in enumerate(zip(got_exact[b], want_exact)):
                    self.assertTrue(torch.equal(a, w), f"seq {b} step {k}")

    def test_a_block_size_that_splits_a_group_is_refused(self):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        with self.assertRaisesRegex(ValueError, "straddle"):
            V41PagedRunner(self.eager, num_blocks=4, block_size=15)


if __name__ == "__main__":
    unittest.main()
