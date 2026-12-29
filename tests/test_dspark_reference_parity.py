"""Parity and contract tests for DeepSeek-V4.1 DSpark draft module (D3).

Compares ``DSparkDraftModel`` and ``V41Model(load_dspark=True)`` against the
vendored unmodified reference (``tests/reference/deepseek_v41/model.py``) on CPU:
1. Single-stage parity (prefill returns None, ring matches ``window_kv_cache``
   for both ``seqlen <= win`` and ``seqlen > win``, 15 decode steps match
   ``output_ids``, ``logits``, and ``confidence``).
2. 3-stage parity (``n_mtp_layers=3``, ``dspark_block_size=5``,
   ``dspark_target_layer_ids=(3, 4, 5)``).
3. Markov head bias and un-normed ``hc_pre`` input to ``confidence_head``.
4. Batched tensor ``start_pos`` matches scalar ``start_pos`` with zero host syncs.
5. Default OFF (``self.mtp is None``); ``TND_DSPARK=1`` is refused; ``load_dspark=True`` builds ``mtp``.
6. ``load_v41_state`` loads flat and stacked ``mtp.*`` weights with zero false
   ``SKIP_DRAFT`` counts on ``.scale`` partners, and skips ``mtp.*`` when absent.
7. ``rank_weight_bytes(..., dspark=True)`` counts ``dspark_draft`` (~6.7-7.2 GB
   per rank on V4.1-Flash) while ``dspark=False`` leaves backbone lines intact.
8. Replicated draft experts under ``TND_EP_WORLD_SIZE=8, TND_EP_RANK=3``:
   backbone holds local shard, every ``mtp.*`` stage holds all draft experts,
   and `tnd.config.ep_shard_scope` writes no environment variable.
9. The serve loader refuses ``TND_DSPARK=1`` before the fit check and any weight.

    python3 -m pytest tests/test_dspark_reference_parity.py -v
"""

from __future__ import annotations

import contextlib
import json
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

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41")


def _pair_dspark(seed: int = 0, **over):
    from deepseek_v41_reference import tiny_hf_config, tiny_reference
    from tnd.models.deepseek_v41 import V41Config
    from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
    from tnd.models.deepseek_v41_model import V41Model

    model, args, tr = tiny_reference(seed=seed, **over)
    cfg = V41Config.from_dict(tiny_hf_config(**over))
    hasher = NgramHasher(
        EngramLayout.from_config(cfg),
        list(range(args.vocab_size)),
        args.engram_pad_id,
        args.engram_compressed_vocab_size,
    )
    tr_sd = tr.state_dict()
    mine = V41Model(cfg, hasher, args.max_batch_size, args.max_seq_len, load_dspark=True)
    res = mine.load_state_dict(tr_sd, strict=False)
    assert res.missing_keys == [], res.missing_keys
    # The reference assigns self.mtp[i].embed = self.embed and .head = self.head
    # (tests/reference/deepseek_v41/model.py:1191-1192); checkpoints and TND's
    # DSparkDraftModel do not duplicate those tied backbone weights under mtp.*.
    expected_unexpected = sorted(
        f"mtp.{i}.{attr}.weight"
        for i in range(args.n_mtp_layers)
        for attr in ("embed", "head")
    )
    assert sorted(res.unexpected_keys) == expected_unexpected, res.unexpected_keys
    for i in range(args.n_mtp_layers):
        for attr in ("embed", "head"):
            k = f"mtp.{i}.{attr}.weight"
            assert torch.equal(tr_sd[k], tr_sd[f"{attr}.weight"]), k
    return model, args, cfg, tr, mine


@unittest.skipIf(torch is None, "torch not installed")
class DSparkReferenceParityTest(unittest.TestCase):
    def test_single_stage_prefill_ring_and_decode_parity(self):
        # seqlen <= win case (seqlen=5, win=8).
        _model, args, _cfg, tr, mine = _pair_dspark(seed=1)
        x_short = torch.randint(0, args.vocab_size, (2, 5), generator=torch.Generator().manual_seed(10))
        with torch.inference_mode():
            tok_r, _lr, mh_r = tr(x_short, 0)
            tok_m_lg, mh_m = mine(x_short, 0, return_main_hidden=True)
            self.assertTrue(torch.equal(mh_m, mh_r))
            self.assertTrue(torch.equal(tok_m_lg.argmax(dim=-1), tok_r))
            self.assertIsNone(tr.forward_spec(tok_r, mh_r, 0))
            self.assertIsNone(mine.forward_spec(tok_r, mh_m, 0))
            self.assertTrue(
                torch.equal(
                    mine.mtp.ring.window_view(0, 2)[:, :5],
                    tr.mtp[0].attn.window_kv_cache[:2, :5],
                )
            )

        # seqlen > win case (seqlen=19, win=8) + 15 decode steps.
        _model, args, _cfg, tr, mine = _pair_dspark(seed=2)
        x = torch.randint(0, args.vocab_size, (2, 19), generator=torch.Generator().manual_seed(11))
        with torch.inference_mode():
            tok_r, _lr, mh_r = tr(x, 0)
            _lm, mh_m = mine(x, 0, return_main_hidden=True)
            self.assertTrue(torch.equal(mh_m, mh_r))
            self.assertIsNone(tr.forward_spec(tok_r, mh_r, 0))
            self.assertIsNone(mine.forward_spec(tok_r, mh_m, 0))
            self.assertTrue(
                torch.equal(
                    mine.mtp.ring.window_view(0, 2),
                    tr.mtp[0].attn.window_kv_cache[:2],
                )
            )
            mh_r = mh_r[:, -1:, :]
            mh_m = mh_m[:, -1:, :]
            for p in range(19, 34):
                out_r, lg_r, cf_r = tr.forward_spec(tok_r, mh_r, p)
                out_m, lg_m, cf_m = mine.forward_spec(tok_r, mh_m, p)
                self.assertTrue(torch.equal(out_m, out_r), f"output_ids step {p}")
                self.assertTrue(torch.equal(lg_m, lg_r), f"logits step {p}")
                self.assertTrue(torch.equal(cf_m, cf_r), f"confidence step {p}")
                # Advance both with fresh deterministic synthetic hidden state & token.
                tok_r = out_r[:, 1]
                mh_r = torch.randn_like(mh_r[:, :1, :])
                mh_m = mh_r.clone()

    def test_three_stage_parity(self):
        over = dict(
            n_mtp_layers=3,
            compress_ratios=(0, 2, 2, 1, 1, 1, 0, 0, 0),
            dspark_block_size=5,
            dspark_target_layer_ids=(3, 4, 5),
        )
        _model, args, _cfg, tr, mine = _pair_dspark(seed=3, **over)
        self.assertEqual(len(mine.mtp), 3)
        x = torch.randint(0, args.vocab_size, (2, 17), generator=torch.Generator().manual_seed(12))
        with torch.inference_mode():
            tok_r, _lr, mh_r = tr(x, 0)
            _lm, mh_m = mine(x, 0, return_main_hidden=True)
            self.assertIsNone(tr.forward_spec(tok_r, mh_r, 0))
            self.assertIsNone(mine.forward_spec(tok_r, mh_m, 0))
            for st in range(3):
                self.assertTrue(
                    torch.equal(
                        mine.mtp.ring.window_view(st, 2),
                        tr.mtp[st].attn.window_kv_cache[:2],
                    ),
                    f"stage {st} ring mismatch",
                )
            mh_r = mh_r[:, -1:, :]
            mh_m = mh_m[:, -1:, :]
            for p in range(17, 23):
                out_r, lg_r, cf_r = tr.forward_spec(tok_r, mh_r, p)
                out_m, lg_m, cf_m = mine.forward_spec(tok_r, mh_m, p)
                self.assertTrue(torch.equal(out_m, out_r), f"3-stage output_ids step {p}")
                self.assertTrue(torch.equal(lg_m, lg_r), f"3-stage logits step {p}")
                self.assertTrue(torch.equal(cf_m, cf_r), f"3-stage confidence step {p}")
                # Check return_probs shapes and dtype.
                out_p, _lg_p, _cf_p, probs = mine.forward_spec(
                    tok_r, mh_m, p, return_probs=True
                ) if p == 22 else (out_m, lg_m, cf_m, None)
                if probs is not None:
                    self.assertTrue(torch.equal(out_p, out_m))
                    self.assertEqual(tuple(probs.shape), (2, 5, args.vocab_size))
                    self.assertEqual(probs.dtype, torch.bfloat16)
                tok_r = out_r[:, 1]
                mh_r = torch.randn_like(mh_r[:, :1, :])
                mh_m = mh_r.clone()

    def test_markov_bias_and_unnormed_confidence_input(self):
        _model, args, _cfg, tr, mine = _pair_dspark(seed=4)
        B = 2
        x_in = torch.randn(B, args.dspark_block_size, args.hc_mult, args.dim, dtype=torch.bfloat16)
        pre_mix = torch.zeros(B, args.dspark_block_size, args.hc_mult, dtype=torch.float32)
        pre_mix[..., 0] = 1.0
        toks = torch.randint(0, args.vocab_size, (B,), dtype=torch.int64)
        with torch.inference_mode():
            out_r, lg_r, cf_r = tr.mtp[-1].forward_head(x_in, pre_mix, toks)
            out_m, lg_m, cf_m = mine.mtp[-1].forward_head(x_in, pre_mix, toks, mine.head)
            self.assertTrue(torch.equal(out_m, out_r))
            self.assertTrue(torch.equal(lg_m, lg_r))
            self.assertTrue(torch.equal(cf_m, cf_r))

            # Confirm confidence_head reads un-normed hc_pre(x, pre_mix), not norm(x).
            x_pre = mine.mtp[-1].hc_pre(x_in, pre_mix)
            x_norm = mine.mtp[-1].norm(x_pre)
            markov_embs = torch.stack(
                [mine.mtp[-1].markov_head(out_m[:, i])[1] for i in range(args.dspark_block_size)],
                dim=1,
            )
            cf_unnorm = mine.mtp[-1].confidence_head(x_pre, markov_embs)
            cf_norm = mine.mtp[-1].confidence_head(x_norm, markov_embs)
            self.assertTrue(torch.equal(cf_m, cf_unnorm))
            self.assertFalse(torch.equal(cf_m, cf_norm))

    def test_batched_tensor_start_pos_matches_scalar_no_host_sync(self):
        _model, args, _cfg, _tr, mine = _pair_dspark(seed=5)
        x = torch.randint(0, args.vocab_size, (2, 12), generator=torch.Generator().manual_seed(13))
        with torch.inference_mode():
            _lg, mh = mine(x, 0, return_main_hidden=True)
            tok0 = x[:, -1]
            mine.forward_spec(tok0, mh, 0)
            mh_step = torch.randn((2, 1, mh.size(-1)), dtype=torch.bfloat16)
            ring_backup = mine.mtp.ring.data.clone()

            out_s, lg_s, cf_s = mine.forward_spec(tok0, mh_step, 12)
            mine.mtp.ring.data.copy_(ring_backup)

            pos_t = torch.tensor([12, 12], dtype=torch.int64)

            def _forbid(*_a, **_kw):
                raise AssertionError("host sync forbidden with tensor start_pos")

            orig_tolist = torch.Tensor.tolist

            def _wrap_unpacked_ffn(orig_fn):
                def _wrapped(*f_args, **f_kwargs):
                    # Unpacked CPU V4MoE.forward calls bincount(...).tolist()
                    # (deepseek_v4_moe.py:1019); production uses stacked_experts=True.
                    with mock.patch.object(torch.Tensor, "tolist", orig_tolist):
                        return orig_fn(*f_args, **f_kwargs)
                return _wrapped

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(torch.Tensor, "item", _forbid))
                stack.enter_context(mock.patch.object(torch.Tensor, "cpu", _forbid))
                stack.enter_context(mock.patch.object(torch.Tensor, "tolist", _forbid))
                stack.enter_context(mock.patch.object(torch.Tensor, "numpy", _forbid))
                stack.enter_context(mock.patch.object(torch, "nonzero", _forbid))
                for stage in mine.mtp:
                    if not stage.ffn.stacked:
                        stack.enter_context(
                            mock.patch.object(
                                stage.ffn, "forward", _wrap_unpacked_ffn(stage.ffn.forward)
                            )
                        )
                out_t, lg_t, cf_t = mine.forward_spec(tok0, mh_step, pos_t)

            self.assertTrue(torch.equal(out_t, out_s))
            self.assertTrue(torch.equal(lg_t, lg_s))
            self.assertTrue(torch.equal(cf_t, cf_s))

    def test_default_off_and_env_refused(self):
        from deepseek_v41_reference import tiny_hf_config
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        from tnd.models.deepseek_v41_model import V41Model

        cfg = V41Config.from_dict(tiny_hf_config())
        hasher = NgramHasher(
            EngramLayout.from_config(cfg), list(range(cfg.vocab_size)), 2, cfg.vocab_size
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_DSPARK", None)
            m_off = V41Model(cfg, hasher, 1, 64)
            self.assertIsNone(m_off.mtp)
            self.assertEqual(m_off.draft_roles, [])
            with self.assertRaisesRegex(RuntimeError, "DSpark draft stages are not loaded"):
                m_off.forward_spec(torch.zeros(1, dtype=torch.int64), torch.zeros(1, 1, cfg.dim * 2), 1)

        # TND_DSPARK=1 is refused at build: no serving caller, and the launcher's fit check
        # does not count the draft stages. The library road passes load_dspark=True.
        with mock.patch.dict(os.environ, {"TND_DSPARK": "1"}), \
                self.assertRaisesRegex(ValueError, "no serving caller"):
            V41Model(cfg, hasher, 1, 64)
        m_on = V41Model(cfg, hasher, 1, 64, load_dspark=True)
        self.assertIsNotNone(m_on.mtp)
        self.assertEqual(len(m_on.mtp), cfg.n_mtp_layers)
        # forward() stashes one step's main hidden for forward_spec, which drops it once read.
        toks = torch.randint(3, cfg.vocab_size, (1, 4))
        m_on(toks)
        self.assertIsNotNone(m_on._last_main_hidden)
        m_on.forward_spec(toks[:, -1], start_pos=0)
        self.assertIsNone(m_on._last_main_hidden)

    def test_serve_load_refuses_the_env_before_the_fit_check(self):
        from tnd.models import deepseek_v41_serve as v41s
        with open(os.path.join(_FIX, "config.json")) as fh:
            raw = json.load(fh)
        with (
            mock.patch.dict(os.environ, {"TND_V41_SERVE": "1", "TND_DSPARK": "1"}),
            mock.patch.object(v41s, "check_rank_fits") as fits,
            self.assertRaisesRegex(ValueError, "TND_DSPARK=1 is refused"),
        ):
            v41s.load_v41_for_serving("v41-fixture", raw, device="cpu")
        fits.assert_not_called()

    def test_weights_load_mtp_flat_and_stacked_and_skip_when_absent(self):
        from deepseek_v41_reference import tiny_hf_config
        from tnd.kernels.v4_fp8_linear import quantise_fp8_block
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_weights import SKIP_DRAFT, load_v41_state
        from tnd.models.deepseek_v4_quant import dequant_fp8_block_e8m0, dequant_mxfp4
        from test_deepseek_v41_weights import _pack_fp4

        cfg = V41Config.from_dict(tiny_hf_config())
        hasher = NgramHasher(
            EngramLayout.from_config(cfg), list(range(cfg.vocab_size)), 2, cfg.vocab_size
        )
        src = V41Model(cfg, hasher, 1, 64, load_dspark=True)
        g = torch.Generator().manual_seed(42)
        fp8_suffixes = (
            "attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight", "attn.wo_a.weight",
            "attn.wo_b.weight", "attn.indexer.wq_b.weight", "engram.wkv.weight",
            "ffn.shared_experts.w1.weight", "ffn.shared_experts.w2.weight",
            "ffn.shared_experts.w3.weight", "main_proj.weight",
        )
        ckpt, want = {}, {}
        for name, p in src.named_parameters():
            if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                v = (
                    (torch.randn(p.shape, generator=g) * 2).to(p.dtype)
                    if p.dtype == torch.float8_e4m3fn
                    else torch.randint(120, 134, p.shape, generator=g).to(torch.uint8).view(p.dtype)
                )
                ckpt[name] = v
                want[name] = v
            elif name.endswith(fp8_suffixes):
                q, s = quantise_fp8_block(torch.randn(p.shape, generator=g) * 0.1, 32)
                s = s.view(torch.float8_e8m0fnu)
                ckpt[name], ckpt[name[:-6] + "scale"] = q, s
                want[name] = dequant_fp8_block_e8m0(q, s, block=(32, 32), out_dtype=torch.float32).to(p.dtype)
            elif ".ffn.experts." in name:
                rows, cols = p.shape
                pk = _pack_fp4(torch.randint(0, 16, (rows, cols), generator=g))
                s = torch.randint(118, 128, (rows, cols // 32), generator=g).to(torch.uint8).view(torch.float8_e8m0fnu)
                ckpt[name], ckpt[name[:-6] + "scale"] = pk, s
                want[name] = dequant_mxfp4(pk, s, out_dtype=torch.float32).to(p.dtype)
            else:
                stored = torch.float32 if p.dtype == torch.float32 else torch.bfloat16
                v = (torch.randn(p.shape, generator=g) * 0.1).to(stored)
                ckpt[name] = v
                want[name] = v.to(p.dtype)

        # Flat load with mtp present: zero SKIP_DRAFT skips (including .scale partners).
        m_flat = V41Model(cfg, hasher, 1, 64, load_dspark=True)
        rep_flat = load_v41_state(m_flat, ckpt, ckpt.__getitem__)
        self.assertEqual(rep_flat["skipped"], {})
        for name, p in m_flat.named_parameters():
            if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                self.assertTrue(torch.equal(p.view(torch.uint8), want[name].view(torch.uint8)), name)
            else:
                self.assertTrue(torch.equal(p, want[name]), name)

        # Stacked load with mtp present: mtp experts load via widened _EXPERT regex.
        m_stk = V41Model(cfg, hasher, 1, 64, stacked_experts=True, load_dspark=True)
        rep_stk = load_v41_state(m_stk, ckpt, ckpt.__getitem__)
        self.assertEqual(rep_stk["skipped"], {})
        expected_exp = (cfg.n_layers * cfg.n_routed_experts + cfg.n_mtp_layers * cfg.dspark_n_routed_experts) * 3
        self.assertEqual(rep_stk["experts"], expected_exp)

        # Absent mtp: mtp.* keys are still skipped cleanly.
        m_off = V41Model(cfg, hasher, 1, 64, load_dspark=False)
        rep_off = load_v41_state(m_off, ckpt, ckpt.__getitem__)
        self.assertGreater(rep_off["skipped"].get(SKIP_DRAFT, 0), 0)

    def test_budget_and_replicated_experts(self):
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_budget import rank_budget, rank_weight_bytes
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        from tnd.models.deepseek_v41_model import V41Model

        with open(os.path.join(_FIX, "config.json")) as fh:
            real_cfg = V41Config.from_dict(json.load(fh))

        w_off = rank_weight_bytes(real_cfg, world=8, dspark=False)
        w_on = rank_weight_bytes(real_cfg, world=8, dspark=True)
        self.assertNotIn("dspark_draft", w_off)
        self.assertIn("dspark_draft", w_on)
        self.assertEqual(w_off["routed_experts"], w_on["routed_experts"])
        self.assertEqual(w_on["total"], sum(v for k, v in w_on.items() if k != "total"))
        self.assertEqual(w_on["total"] - w_off["total"], w_on["dspark_draft"])
        # Packed FP4 draft experts alone are 3 * 128 * 3 * (5120*2304/2 + 5120*2304/32) ~= 7.22 GB (~6.72 GiB).
        self.assertGreater(w_on["dspark_draft"] / 1e9, 7.0)
        self.assertLess(w_on["dspark_draft"] / 1e9, 9.0)

        b_off = rank_budget(real_cfg, 8, 268 * 10**9, dspark=False)
        b_on = rank_budget(real_cfg, 8, 268 * 10**9, dspark=True)
        self.assertEqual(b_on.weights - b_off.weights, w_on["dspark_draft"])

        # Replicated draft experts under EP world=8, rank=3.
        hasher = NgramHasher(
            EngramLayout.from_config(real_cfg),
            list(range(real_cfg.vocab_size)),
            real_cfg.engram_pad_id,
            max(real_cfg.engram_compressed_vocab_size, 1),
        )
        with (
            mock.patch.dict(os.environ, {"TND_EP_WORLD_SIZE": "8", "TND_EP_RANK": "3"}),
            torch.device("meta"),
        ):
            tree = V41Model(
                real_cfg,
                hasher,
                max_batch_size=1,
                max_seq_len=real_cfg.window_size * 2,
                stacked_experts=True,
                engram_shard=(3, 8),
                load_dspark=True,
            )
            # The draft stages' own shard never reaches os.environ or another thread.
            from concurrent.futures import ThreadPoolExecutor
            from tnd.config import ep_expert_shard, ep_shard_scope
            with ep_shard_scope(1, 0), ThreadPoolExecutor(1) as pool:
                self.assertEqual(ep_expert_shard(128), (1, 0, 128))
                self.assertEqual(os.environ["TND_EP_WORLD_SIZE"], "8")
                self.assertEqual(pool.submit(ep_expert_shard, 128).result(), (8, 3, 16))
            self.assertEqual(ep_expert_shard(128), (8, 3, 16))
        # Backbone shards 384 experts -> 48 per rank; draft stages keep all 128.
        self.assertEqual(tree.layers[0].ffn.n_routed_local, real_cfg.n_routed_experts // 8)
        self.assertEqual(tree.layers[0].ffn.ep_expert_offset, 3 * (real_cfg.n_routed_experts // 8))
        for stage in tree.mtp:
            self.assertEqual(stage.ffn.n_routed_local, real_cfg.dspark_n_routed_experts)
            self.assertEqual(stage.ffn.ep_expert_offset, 0)


if __name__ == "__main__":
    unittest.main()
