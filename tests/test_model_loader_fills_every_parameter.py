"""Every parameter of every supported architecture gets a tensor from its checkpoint.

The bug this file pins: `_remap_key` matched `gate_proj.weight` / `up_proj.weight` as string
tails, so a GLM-4 (`GlmForCausalLM`) checkpoint's already-fused `mlp.gate_up_proj.weight` was
renamed to `mlp.gate_gate_up_proj.weight`, matched no parameter, and was dropped without a word.
`load_model` zero-fills what the walk leaves on the meta device, so the model loaded and every
MLP multiplied by zero.

Four groups, CPU only:

  1. `_remap_key` on names that are already fused (`gate_up_proj`, `qkv_proj`): unchanged, no
     fuse role. Names that arrive separately still fuse.
  2. GLM-4: a tiny random `GlmForCausalLM` written by transformers loads with `gate_up_proj`
     equal to the checkpoint tensor, bit for bit.
     The same checkpoint on two tensor-parallel ranks gives each rank its gate rows and its up
     rows.
  3. Every architecture in `SUPPORTED_ARCHITECTURES`: a tiny random checkpoint with the key
     names transformers writes loads with no parameter left without a tensor.
  4. A checkpoint tensor whose shape differs from its parameter stops a single-file load.

HOW "LEFT WITHOUT A TENSOR" IS MEASURED. `load_model` builds the model on the meta device and the
weight walk replaces a parameter when it assigns one. A parameter still on meta when
`_load_weights` returns received nothing; `load_model` then zero-fills it, which is why the
values afterwards cannot tell. `fill_report` wraps `_load_weights` and lists those names. It is
this file's own check and does not use the loader's reporting.

DeepSeek-V4 does not go through `_load_weights` (it has its own loader and its own unfilled
report), so its case builds the repository's dummy V4 checkpoint (`scripts/make_dummy_v4.py`) and
reads that report, as `tests/test_v4_dummy_model.py` does.

    PYTHONPATH=python python -m pytest tests/test_model_loader_fills_every_parameter.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "python"))
sys.path.insert(0, str(_REPO / "scripts"))

transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import tnd.model_loader as ml  # noqa: E402
from tnd.models import SUPPORTED_ARCHITECTURES  # noqa: E402


# ----------------------------------------------------------------------------- 1. the key map

@pytest.mark.parametrize("key, expected", [
    # already fused in the checkpoint: the name is kept and nothing is waiting for a second half
    ("model.layers.3.mlp.gate_up_proj.weight", ("layers.3.mlp.gate_up_proj.weight", None)),
    ("model.layers.3.self_attn.qkv_proj.weight", ("layers.3.self_attn.qkv_proj.weight", None)),
    ("model.layers.3.self_attn.qkv_proj.bias", ("layers.3.self_attn.qkv_proj.bias", None)),
    # separate in the checkpoint: fused, as before
    ("model.layers.3.mlp.gate_proj.weight", ("layers.3.mlp.gate_up_proj.weight", "gate")),
    ("model.layers.3.mlp.up_proj.weight", ("layers.3.mlp.gate_up_proj.weight", "up")),
    ("model.layers.3.mlp.experts.7.up_proj.weight",
     ("layers.3.mlp.experts.7.gate_up_proj.weight", "up")),
    ("model.layers.3.self_attn.v_proj.weight", ("layers.3.self_attn.qkv_proj.weight", "v")),
    ("model.layers.3.self_attn.k_proj.bias", ("layers.3.self_attn.qkv_proj.bias", "k")),
    # neighbours that must stay 1:1
    ("model.layers.3.mlp.down_proj.weight", ("layers.3.mlp.down_proj.weight", None)),
    ("model.layers.3.self_attn.o_proj.weight", ("layers.3.self_attn.o_proj.weight", None)),
    ("model.layers.3.self_attn.kv_b_proj.weight", ("layers.3.self_attn.kv_b_proj.weight", None)),
])
def test_remap_key_fuses_separate_names_and_keeps_fused_names(key, expected, monkeypatch):
    monkeypatch.delenv("TND_DISABLE_QKV_FUSION", raising=False)
    assert ml._remap_key(key) == expected


# ----------------------------------------------------------------------------- checkpoints

TINY = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            pad_token_id=0)
# The Qwen3.5/3.6 text and vision towers of tests/test_qwen3_x_moe_model.py.
QWEN36_TEXT = dict(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4,
                   linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                   linear_num_value_heads=4, moe_intermediate_size=32,
                   shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
                   layer_types=["linear_attention"] * 3 + ["full_attention"],
                   max_position_embeddings=4096)
QWEN36_VISION = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64,
                     out_hidden_size=64)
MOE = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32)
DEEPSEEK = dict(n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
                moe_intermediate_size=32, first_k_dense_replace=1, kv_lora_rank=16,
                q_lora_rank=24, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8,
                n_group=1, topk_group=1)

# architecture -> (transformers class that writes the checkpoint, its config arguments).
# An architecture transformers has no class for is written by the class whose key names its
# checkpoints use; `_write` then puts the architecture's own name in config.json.
WRITERS = {
    "LlamaForCausalLM": ("LlamaForCausalLM", TINY),
    "MistralForCausalLM": ("MistralForCausalLM", TINY),
    "CodeLlamaForCausalLM": ("LlamaForCausalLM", TINY),
    "Qwen2ForCausalLM": ("Qwen2ForCausalLM", TINY),
    "Qwen3ForCausalLM": ("Qwen3ForCausalLM", TINY),
    "Qwen3MoeForCausalLM": ("Qwen3MoeForCausalLM", {**TINY, **MOE}),
    "Qwen3_5MoeForCausalLM": ("Qwen3_5MoeForCausalLM", QWEN36_TEXT),
    "Qwen3_5MoeForConditionalGeneration": (
        "Qwen3_5MoeForConditionalGeneration",
        dict(text_config=QWEN36_TEXT, vision_config=QWEN36_VISION)),
    "DeepseekV2ForCausalLM": ("DeepseekV2ForCausalLM", {**TINY, **DEEPSEEK}),
    "DeepseekV3ForCausalLM": ("DeepseekV3ForCausalLM", {**TINY, **DEEPSEEK}),
    "GlmMoeDsaForCausalLM": ("GlmMoeDsaForCausalLM", {**TINY, **DEEPSEEK}),
    "GlmForCausalLM": ("GlmForCausalLM", {**TINY, "head_dim": 8}),
    "GptOssForCausalLM": ("GptOssForCausalLM", {**TINY, "num_local_experts": 4,
                                                "num_experts_per_tok": 2}),
    "BertModel": ("BertModel", TINY),
    "BertForMaskedLM": ("BertForMaskedLM", TINY),
    "RobertaModel": ("RobertaModel", TINY),
    "XLMRobertaModel": ("XLMRobertaModel", TINY),
    # The Kimi wrapper nests a DeepseekV3 text tower under `language_model.`.
    "KimiK25ForConditionalGeneration": ("DeepseekV3ForCausalLM", {**TINY, **DEEPSEEK}),
}
OWN_LOADER = {"DeepseekV4ForCausalLM"}
# The released bf16 Qwen3.5/3.6 checkpoint stores its routed experts stacked
# (`mlp.experts.gate_up_proj [E, 2I, H]`), which is also transformers' in-memory layout, and that
# is the layout `TndQwen3XMoeBlock` reads. `save_pretrained` writes one key set per expert
# instead; the model refuses that with an error when it processes its weights. So these two are
# written as a `state_dict()` dump, as tests/test_qwen3_x_moe_model.py writes them.
STACKED_AS_RELEASED = {"Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration"}

def _write(arch: str, out: Path) -> dict:
    """A tiny random checkpoint for ``arch`` in ``out``, written by transformers' own
    ``save_pretrained``; returns the tensors of the file.

    ``save_pretrained`` and not a dump of ``state_dict()``: for the routed experts of Qwen3-MoE and
    DeepSeek, transformers 5.x holds one stacked tensor in memory and writes one key set per
    expert, the layout of the released checkpoints. A raw ``state_dict()`` dump keeps the
    in-memory names, which the loader does not read. ``STACKED_AS_RELEASED`` is the exception.
    """
    from safetensors.torch import load_file, save_file

    writer, kwargs = WRITERS[arch]
    cls = getattr(transformers, writer, None)
    if cls is None:
        pytest.skip(f"this transformers ({transformers.__version__}) has no {writer}")
    torch.manual_seed(0)
    hf = cls(cls.config_class(**kwargs)).float().eval()
    with torch.no_grad():
        for p in hf.parameters():
            p.normal_(std=0.1)          # no parameter is left at an all-zero or all-one init
    hf.save_pretrained(str(out))
    weights, config = out / "model.safetensors", out / "config.json"
    if arch in STACKED_AS_RELEASED:
        save_file({k: v.detach().clone() for k, v in hf.state_dict().items()}, str(weights))
    tensors = load_file(str(weights))
    raw = json.loads(config.read_text())
    raw["architectures"] = [arch]
    if arch == "KimiK25ForConditionalGeneration":
        tensors = {f"language_model.{k}": v for k, v in tensors.items()}
        tensors["vision_tower.patch_embed.weight"] = torch.randn(4, 4)
        tensors["mm_projector.proj.weight"] = torch.randn(4, 4)
        save_file(tensors, str(weights))
        raw["architectures"] = ["DeepseekV3ForCausalLM"]
        raw = dict(architectures=[arch], model_type="kimi_k25", text_config=raw,
                   vision_config={"hidden_size": 4}, tie_word_embeddings=False)
    config.write_text(json.dumps(raw))
    return tensors


@pytest.fixture
def fill_report(monkeypatch):
    """Names of the parameters `_load_weights` left on the meta device, under ``"unfilled"``."""
    report: dict = {}
    real = ml._load_weights

    def spy(model, *args, **kwargs):
        real(model, *args, **kwargs)
        report["params"] = len(list(model.parameters()))
        report["unfilled"] = [n for n, p in model.named_parameters() if p.is_meta]

    monkeypatch.setattr(ml, "_load_weights", spy)
    return report


def _load(arch: str, path: Path, monkeypatch):
    if arch == "KimiK25ForConditionalGeneration":
        # transformers has no `kimi_k25` config class (the released checkpoint ships its own as
        # remote code), so hand `load_model` the wrapper config the way that class presents it.
        import types
        raw = json.loads((path / "config.json").read_text())
        text = transformers.DeepseekV3Config(**raw["text_config"])
        wrapper = types.SimpleNamespace(**{**raw, "text_config": text, "_name_or_path": str(path)})
        monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                            classmethod(lambda cls, *a, **k: wrapper))
    return ml.load_model(str(path), dtype="float32", device="cpu")


# ----------------------------------------------------------------------------- 2. GLM-4

def test_glm4_fused_mlp_weight_is_the_checkpoint_tensor(tmp_path, fill_report, monkeypatch):
    ckpt = _write("GlmForCausalLM", tmp_path)
    fused = [k for k in ckpt if k.endswith("mlp.gate_up_proj.weight")]
    assert len(fused) == TINY["num_hidden_layers"], "transformers no longer writes GLM-4 fused"
    assert not any(k.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight")) for k in ckpt)

    model, _ = _load("GlmForCausalLM", tmp_path, monkeypatch)

    assert fill_report["unfilled"] == []
    for i, layer in enumerate(model.layers):
        want = ckpt[f"model.layers.{i}.mlp.gate_up_proj.weight"]
        assert torch.equal(layer.mlp.gate_up_proj.weight, want), f"layer {i}"
        assert torch.equal(layer.mlp.down_proj.weight, ckpt[f"model.layers.{i}.mlp.down_proj.weight"])


@pytest.mark.parametrize("rank", [0, 1])
def test_glm4_on_two_tensor_parallel_ranks_gets_its_gate_rows_and_its_up_rows(
        rank, tmp_path, fill_report, monkeypatch):
    """At TP=2 each rank holds half of the MLP width: its gate rows, then its up rows. The fused
    checkpoint tensor has no fuse role, and had no slicing rule (`shard_tensor`)."""
    ckpt = _write("GlmForCausalLM", tmp_path)
    monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
    monkeypatch.setenv("TND_TP_RANK", str(rank))

    model, _ = _load("GlmForCausalLM", tmp_path, monkeypatch)

    assert fill_report["unfilled"] == []
    local = TINY["intermediate_size"] // 2
    rows = slice(rank * local, (rank + 1) * local)
    for i, layer in enumerate(model.layers):
        gate, up = ckpt[f"model.layers.{i}.mlp.gate_up_proj.weight"].chunk(2, dim=0)
        assert torch.equal(layer.mlp.gate_up_proj.weight, torch.cat([gate[rows], up[rows]]))
        down = ckpt[f"model.layers.{i}.mlp.down_proj.weight"]
        assert torch.equal(layer.mlp.down_proj.weight, down[:, rows])


# ----------------------------------------------------------------------------- 3. every architecture

def test_the_table_covers_every_supported_architecture():
    assert set(WRITERS) | OWN_LOADER == set(SUPPORTED_ARCHITECTURES)


@pytest.mark.parametrize("arch", sorted(WRITERS))
def test_every_parameter_receives_a_tensor(arch, tmp_path, fill_report, monkeypatch):
    monkeypatch.delenv("TND_DISABLE_QKV_FUSION", raising=False)
    ckpt = _write(arch, tmp_path)
    _, config = _load(arch, tmp_path, monkeypatch)

    unfilled = fill_report["unfilled"]
    if getattr(config, "tie_word_embeddings", False):
        # tied to embed_tokens after the walk; a tied checkpoint need not store it
        unfilled = [n for n in unfilled if n != "lm_head.weight"]
    if not any(k.endswith("self_attn.q_proj.bias") for k in ckpt):
        # The model built an attention bias the checkpoint does not have (Mistral's config has
        # no `attention_bias`); zero is its value.
        unfilled = [n for n in unfilled if not n.endswith("self_attn.qkv_proj.bias")]
    assert fill_report["params"] > 0
    assert unfilled == [], f"{arch}: {len(unfilled)} of {fill_report['params']} parameters got no tensor"


def test_deepseek_v4_dummy_checkpoint_leaves_nothing_unfilled(tmp_path):
    import make_dummy_v4 as dummy

    dummy.write(str(tmp_path))
    dummy.clear_engine_caches()
    _, report, _ = dummy.load(str(tmp_path), mtp=False)
    assert report["unfilled"] == []
    assert report["errors"] == []
    assert report["no_target"] == []


# ----------------------------------------------------------------------------- 4. a tensor that does not fit

def _glm_with_a_short_down_proj(tmp_path):
    from safetensors.torch import load_file, save_file
    _write("GlmForCausalLM", tmp_path)
    weights = tmp_path / "model.safetensors"
    tensors = load_file(str(weights))
    key = "model.layers.1.mlp.down_proj.weight"
    tensors[key] = tensors[key][:, :-1].contiguous()       # (32, 63) for a (32, 64) parameter
    save_file(tensors, str(weights))


def test_a_tensor_of_the_wrong_shape_stops_a_single_file_load(tmp_path, monkeypatch):
    """The single-file walk skipped such a tensor without a word and the parameter became zeros.
    The sharded walk already refused; now both do."""
    monkeypatch.delenv("TND_ALLOW_SHAPE_MISMATCH", raising=False)
    _glm_with_a_short_down_proj(tmp_path)
    with pytest.raises(RuntimeError, match=r"Shape mismatch for layers\.1\.mlp\.down_proj\.weight: "
                                          r"expected \(32, 64\), got \(32, 63\)"):
        _load("GlmForCausalLM", tmp_path, monkeypatch)


def test_the_debug_switch_turns_the_refusal_into_a_warning(tmp_path, fill_report, monkeypatch, caplog):
    monkeypatch.setenv("TND_ALLOW_SHAPE_MISMATCH", "1")
    _glm_with_a_short_down_proj(tmp_path)
    with caplog.at_level("WARNING", logger=ml.logger.name):
        _load("GlmForCausalLM", tmp_path, monkeypatch)
    assert fill_report["unfilled"] == ["layers.1.mlp.down_proj.weight"]
    assert any("Shape mismatch for layers.1.mlp.down_proj.weight" in r.getMessage()
               for r in caplog.records)
