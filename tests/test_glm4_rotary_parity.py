"""GLM-4 (`GlmForCausalLM`) gives transformers' logits on a CPU.

GLM-4 rotates the pairs ``(2i, 2i + 1)`` of the first ``partial_rotary_factor`` of each head;
Llama rotates the pairs ``(i, i + head_dim / 2)`` of the whole head. TND ran GLM-4 through the
Llama class with the Llama rotation, so every position after the first was wrong: on the tiny
model below the logits differed from transformers by 2.99 where the largest logit is 3.14.

The fix builds no kernel. `load_model` reorders the rows of the q and k projections once
(`TndLlamaForCausalLM.finish_weight_load`), and the rotary table has frequency 0 for the part
of the head GLM-4 leaves alone (`tnd.rotary_embedding.PartialInterleavedRotaryEmbedding`).

Cases, CPU only:

  1. the rotation alone: TND's table applied to reordered q and k equals transformers'
     `apply_rotary_pos_emb`, reordered, for several head sizes and factors;
  2. the model: a tiny random checkpoint written by transformers and loaded by `load_model`
     gives transformers' logits for a prefill, and for a step that mixes one decode row (keys
     read back from the KV cache) with a new prefill row; factors 0.5, 0.75 and 1.0;
  3. a Llama model gets no row order, and a second reorder is refused.

    PYTHONPATH=python python -m pytest tests/test_glm4_rotary_parity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "GlmForCausalLM"):
    pytest.skip("this transformers has no GlmForCausalLM", allow_module_level=True)

from tnd.kv_cache import PagedKVCache  # noqa: E402
from tnd.model_loader import load_model  # noqa: E402
from tnd.rotary_embedding import (  # noqa: E402
    PartialInterleavedRotaryEmbedding, interleaved_row_order,
)

HIDDEN, HEADS, KV_HEADS, LAYERS, VOCAB, PAGE, BLOCKS = 32, 4, 2, 2, 64, 4, 8


# ----------------------------------------------------------------------------- 1. the rotation

@pytest.mark.parametrize("head_dim, factor", [(8, 1.0), (8, 0.5), (16, 0.5), (16, 0.75),
                                              (128, 0.5), (128, 1.0)])
def test_the_table_on_reordered_rows_is_transformers_rotation(head_dim, factor):
    from transformers.models.glm.modeling_glm import apply_rotary_pos_emb

    theta, n = 10000.0, 11
    rotary_dim = int(head_dim * factor)
    torch.manual_seed(0)
    q = torch.randn(n, HEADS, head_dim, dtype=torch.float64)
    k = torch.randn(n, KV_HEADS, head_dim, dtype=torch.float64)
    positions = torch.tensor([0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 63])

    # transformers: cos / sin over `rotary_dim`, as GlmRotaryEmbedding.forward builds them
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
    emb = torch.cat([positions[:, None] * inv_freq] * 2, dim=-1)
    want_q, want_k = apply_rotary_pos_emb(q[None].transpose(1, 2), k[None].transpose(1, 2),
                                          emb.cos()[None], emb.sin()[None])
    want_q, want_k = want_q[0].transpose(0, 1), want_k[0].transpose(0, 1)

    order = interleaved_row_order(head_dim, rotary_dim)
    assert sorted(order) == list(range(head_dim))
    rope = PartialInterleavedRotaryEmbedding(head_dim, 64, theta, rotary_dim=rotary_dim)
    got_q, got_k = rope(q[..., order].float(), k[..., order].float(), positions)

    torch.testing.assert_close(got_q, want_q[..., order].float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_k, want_k[..., order].float(), rtol=1e-5, atol=1e-5)


# ----------------------------------------------------------------------------- 2. the model

class Cache:
    """A CPU paged cache with one fixed block range per request."""

    def __init__(self, head_dim: int, n_requests: int):
        self.kv = PagedKVCache(num_layers=LAYERS, num_kv_heads=KV_HEADS, head_dim=head_dim,
                               num_blocks=n_requests * BLOCKS, block_size=PAGE,
                               dtype=torch.float32, device="cpu")
        self.kv._flashinfer_runner = None

    def step(self, model, rows):
        """`rows`: [(request, new_token_ids, tokens_already_cached)], decodes first."""
        tokens, positions, slots, qsl, lens, tables = [], [], [], [0], [], []
        for req, new, cached in rows:
            tokens += new
            positions += list(range(cached, cached + len(new)))
            slots += [req * BLOCKS * PAGE + p for p in range(cached, cached + len(new))]
            qsl.append(qsl[-1] + len(new))
            lens.append(cached + len(new))
            tables.append(list(range(req * BLOCKS, (req + 1) * BLOCKS)))
        n_dec = sum(1 for _, new, cached in rows if len(new) == 1 and cached > 0)
        with torch.no_grad():
            return model(torch.tensor(tokens), torch.tensor(positions), self.kv,
                         torch.tensor(slots), torch.tensor(tables), torch.tensor(lens),
                         torch.tensor(qsl), n_dec, len(rows) - n_dec, max(lens))


def _pair(tmp_path, arch: str, head_dim: int = 8, **extra):
    """(transformers model, TND model loaded from the checkpoint it wrote), float32, CPU."""
    cls = getattr(transformers, arch)
    cfg = cls.config_class(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64,
                           num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                           num_key_value_heads=KV_HEADS, head_dim=head_dim,
                           max_position_embeddings=64, pad_token_id=0, **extra)
    torch.manual_seed(0)
    hf = cls(cfg).float().eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            p.copy_(torch.rand_like(p) + 0.5) if "norm" in name else p.normal_(std=0.2)
    hf.save_pretrained(str(tmp_path))
    model, _ = load_model(str(tmp_path), dtype="float32", device="cpu")
    return hf, model


def _hf_logits(hf, ids):
    with torch.no_grad():
        return hf(torch.tensor([ids])).logits[0]


def _close(got, want):
    torch.testing.assert_close(got.reshape(want.shape), want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("head_dim, factor", [(8, 0.5), (8, 1.0), (16, 0.75)])
def test_glm4_logits_equal_transformers(tmp_path, head_dim, factor):
    hf, model = _pair(tmp_path, "GlmForCausalLM", head_dim, partial_rotary_factor=factor)
    assert model.rotary.rotary_dim == int(head_dim * factor)
    a, b = [5, 17, 3, 44, 41, 9, 60], [7, 21, 2, 33, 61]
    cache = Cache(head_dim, 2)

    _close(cache.step(model, [(0, a, 0)]), _hf_logits(hf, a))
    # request 0 decodes one token against its cached keys; request 1 prefills in the same step
    out = cache.step(model, [(0, [12], len(a)), (1, b, 0)])
    _close(out[:1], _hf_logits(hf, a + [12])[-1:])
    _close(out[1:], _hf_logits(hf, b))


def test_the_default_factor_of_a_glm4_config_is_one_half(tmp_path):
    hf, model = _pair(tmp_path, "GlmForCausalLM", 8)
    assert model.rotary.rotary_dim == 4
    ids = [5, 17, 3, 44, 41, 9, 60]
    _close(Cache(8, 1).step(model, [(0, ids, 0)]), _hf_logits(hf, ids))


# ----------------------------------------------------------------------------- 3. the others

def test_a_llama_model_is_not_reordered_and_still_equals_transformers(tmp_path):
    hf, model = _pair(tmp_path, "LlamaForCausalLM", 8)
    assert model._qk_row_order is None
    assert not getattr(model.layers[0].self_attn, "_qk_rows_reordered", False)
    ids = [5, 17, 3, 44, 41, 9, 60]
    _close(Cache(8, 1).step(model, [(0, ids, 0)]), _hf_logits(hf, ids))


def test_the_row_order_is_applied_once(tmp_path):
    _, model = _pair(tmp_path, "GlmForCausalLM", 8)
    attn = model.layers[0].self_attn
    assert attn._qk_rows_reordered
    with pytest.raises(RuntimeError, match="ran twice"):
        model.finish_weight_load()


def test_q_and_k_rows_move_and_v_rows_stay(tmp_path):
    from safetensors.torch import load_file

    _, model = _pair(tmp_path, "GlmForCausalLM", 8, partial_rotary_factor=0.5)
    ckpt = load_file(str(tmp_path / "model.safetensors"))
    order = interleaved_row_order(8, 4)
    assert order == [0, 2, 4, 5, 1, 3, 6, 7]
    attn = model.layers[1].self_attn
    q, k, v = attn.qkv_proj.weight.split([attn.q_size, attn.kv_size, attn.kv_size], dim=0)
    pre = "model.layers.1.self_attn."
    for got, name, heads in ((q, "q_proj", HEADS), (k, "k_proj", KV_HEADS)):
        want = ckpt[pre + name + ".weight"].view(heads, 8, HIDDEN)[:, order].reshape(-1, HIDDEN)
        assert torch.equal(got, want), name
    assert torch.equal(v, ckpt[pre + "v_proj.weight"])
    qb, kb, vb = attn.qkv_proj.bias.split([attn.q_size, attn.kv_size, attn.kv_size])
    assert torch.equal(qb, ckpt[pre + "q_proj.bias"].view(HEADS, 8)[:, order].reshape(-1))
    assert torch.equal(vb, ckpt[pre + "v_proj.bias"])
