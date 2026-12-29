"""An opted-in ``pytorch_model*.bin`` checkpoint loads through the engine's own walk.

A tiny random Llama checkpoint is written three ways: ``model.safetensors``, one
``pytorch_model.bin``, and two ``pytorch_model-0000x-of-00002.bin`` shards with their
index. Without the opt-in the pickle folders are refused in one line. With it they load
with ``accelerate`` unimportable and transformers' ``from_pretrained`` forbidden, and
every weight equals the safetensors load. The opt-in reads tensors only: a file that
needs code to load is refused. CPU only.
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

_PYTHON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python")
sys.path.insert(0, _PYTHON)

from tnd import load_policy  # noqa: E402


class _Odd(collections.UserDict):
    """An object `torch.load(..., weights_only=True)` refuses to rebuild."""


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """``{"safetensors" | "single" | "sharded": folder}`` holding the same random weights."""
    torch.manual_seed(2916)
    config = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=False, architectures=["LlamaForCausalLM"])
    state = {k: v.detach().clone().contiguous()
             for k, v in transformers.LlamaForCausalLM(config).state_dict().items()}
    folders = {}
    for kind in ("safetensors", "single", "sharded"):
        folder = tmp_path_factory.mktemp(kind)
        config.save_pretrained(folder)
        folders[kind] = str(folder)
    safetensors_torch.save_file(state, os.path.join(folders["safetensors"], "model.safetensors"))
    torch.save(state, os.path.join(folders["single"], "pytorch_model.bin"))
    names = sorted(state)
    shards = {"pytorch_model-00001-of-00002.bin": names[: len(names) // 2],
              "pytorch_model-00002-of-00002.bin": names[len(names) // 2:]}
    for shard, keys in shards.items():
        torch.save({k: state[k] for k in keys}, os.path.join(folders["sharded"], shard))
    with open(os.path.join(folders["sharded"], "pytorch_model.bin.index.json"), "w") as fh:
        json.dump({"metadata": {}, "weight_map": {k: s for s, keys in shards.items() for k in keys}}, fh)
    return folders


def _load(folder):
    from tnd.model_loader import load_model
    model, _ = load_model(folder, dtype="float32", device="cpu")
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.fixture
def no_accelerate_no_from_pretrained(monkeypatch):
    """``import accelerate`` fails, and building a transformers model from files fails."""
    for name in [n for n in sys.modules if n == "accelerate" or n.startswith("accelerate.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "accelerate", None)   # `import accelerate` raises ImportError
    with pytest.raises(ImportError):
        import accelerate  # noqa: F401

    def _forbidden(*args, **kwargs):
        raise AssertionError("the pickle opt-in must not go through from_pretrained")
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", _forbidden)


@pytest.mark.parametrize("kind", ["single", "sharded"])
def test_refused_without_the_opt_in(checkpoints, monkeypatch, kind):
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    with pytest.raises(load_policy.UnsafeFormatRefused) as err:
        _load(checkpoints[kind])
    text = str(err.value)
    assert checkpoints[kind] in text and ".bin" in text
    assert load_policy.ALLOW_PICKLE_FLAG in text and load_policy.ALLOW_PICKLE_ENV in text
    assert "\n" not in text


@pytest.mark.parametrize("kind", ["single", "sharded"])
def test_opt_in_loads_the_same_weights_as_safetensors(
        checkpoints, monkeypatch, no_accelerate_no_from_pretrained, kind):
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    expected = _load(checkpoints["safetensors"])
    monkeypatch.setattr(load_policy, "_READ", [])
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    got = _load(checkpoints[kind])
    assert got.keys() == expected.keys() and len(got) > 10
    for name, tensor in expected.items():
        assert torch.equal(got[name], tensor), name
    # Not the random initial values: the checkpoint's own tensors arrived.
    source = torch.load(os.path.join(checkpoints["single"], "pytorch_model.bin"), weights_only=True)
    embed = next(k for k in got if "embed" in k)
    assert torch.equal(got[embed], source["model.embed_tokens.weight"])
    # The start-up report names each pickle file that was read.
    read = load_policy.files_read()
    assert [r["format"] for r in read] == ["pickle"] * (1 if kind == "single" else 2)
    assert all(os.path.dirname(r["file"]) == checkpoints[kind] for r in read)
    assert sys.modules.get("accelerate") is None


class _Boom:
    """Pickles to a call that creates ``marker`` when the stream is fully unpickled."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _config_folder(checkpoints, tmp_path, name="folder"):
    """A new folder with the tiny model's config.json and no weight file."""
    import shutil
    folder = tmp_path / name
    folder.mkdir()
    shutil.copy(os.path.join(checkpoints["single"], "config.json"), folder / "config.json")
    return folder


def _source(checkpoints):
    return torch.load(os.path.join(checkpoints["single"], "pytorch_model.bin"), weights_only=True)


@pytest.mark.parametrize("content", ["needs code", "damaged"])
def test_the_opt_in_never_unpickles_in_full(checkpoints, tmp_path, monkeypatch, content):
    """The opt-in allows the format, read as tensors only. A file that needs code to
    load, or a damaged one, is refused by name in one line, and its code does not run."""
    folder = _config_folder(checkpoints, tmp_path)
    planted, marker = folder / "pytorch_model.bin", tmp_path / "ran"
    if content == "needs code":
        torch.save({"weight": torch.ones(2, 3), "extra": _Boom(str(marker))}, planted)
    else:
        planted.write_bytes(b"\x80\x02}q\x00X\x06\x00\x00\x00weightq\x01c_nothing\nhere\nq\x02s.")
    modes = []
    real = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: modes.append(k.get("weights_only")) or real(*a, **k))
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    with pytest.raises(load_policy.UnsafeFormatRefused) as err:
        _load(str(folder))
    text = str(err.value)
    assert modes and set(modes) == {True}
    assert not marker.exists()
    assert str(planted) in text and "\n" not in text
    assert "or needs to run code to load" in text and "was not loaded" in text
    assert load_policy.refusal_line(err.value).startswith(f"error: {planted}: ")


def test_a_refusal_with_line_breaks_in_it_is_still_one_line():
    exc = load_policy.UnsafeFormatRefused("org/name: no safetensors (OSError: first\nsecond\n\tthird).")
    assert load_policy.refusal_line(exc) == "error: org/name: no safetensors (OSError: first second third)."


def test_a_checkpoint_saved_from_the_base_model_loads_the_same_weights(
        checkpoints, tmp_path, monkeypatch, no_accelerate_no_from_pretrained):
    """Names without the ``model.`` prefix get it, as `from_pretrained` does. Before, every
    such tensor was skipped and the model was served as zeros."""
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    expected = _load(checkpoints["safetensors"])
    folder = _config_folder(checkpoints, tmp_path)
    bare = {k.removeprefix("model."): v for k, v in _source(checkpoints).items()}
    assert not any(k.startswith("model.") for k in bare) and "lm_head.weight" in bare
    torch.save(bare, folder / "pytorch_model.bin")
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    got = _load(str(folder))
    for name, tensor in expected.items():
        assert torch.equal(got[name], tensor), name


def test_a_parameter_with_no_tensor_stops_the_pickle_load_and_is_named(checkpoints, tmp_path, monkeypatch):
    """A name the loader cannot place (here an old-style name) must not load as zeros."""
    folder = _config_folder(checkpoints, tmp_path)
    state = _source(checkpoints)
    state["model.norm.gamma"] = state.pop("model.norm.weight")
    torch.save(state, folder / "pytorch_model.bin")
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    with pytest.raises(RuntimeError, match=r"1 parameter\(s\).*would be served as zeros: norm\.weight"):
        _load(str(folder))


def test_a_safetensors_load_warns_about_a_parameter_with_no_tensor(checkpoints, tmp_path, monkeypatch, caplog):
    import logging
    import tnd.model_loader as ml
    folder = _config_folder(checkpoints, tmp_path)
    state = _source(checkpoints)
    del state["model.norm.weight"]
    safetensors_torch.save_file(state, str(folder / "model.safetensors"))
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    with caplog.at_level(logging.WARNING, logger=ml.logger.name):
        got = _load(str(folder))
    assert "1 parameter(s) got no tensor from the checkpoint and will be zeros: norm.weight" in caplog.text
    assert torch.count_nonzero(got["norm.weight"]) == 0
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=ml.logger.name):
        _load(checkpoints["safetensors"])
    assert "got no tensor" not in caplog.text


def test_a_tied_checkpoint_without_lm_head_loads(checkpoints, tmp_path, monkeypatch):
    """`lm_head.weight` is tied after the walk, so its absence is not a missing parameter."""
    folder = tmp_path / "tied"
    config = transformers.LlamaConfig.from_pretrained(checkpoints["single"])
    config.tie_word_embeddings = True
    config.save_pretrained(folder)
    state = _source(checkpoints)
    del state["lm_head.weight"]
    torch.save(state, folder / "pytorch_model.bin")
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    got = _load(str(folder))
    assert torch.equal(got["lm_head.weight"], state["model.embed_tokens.weight"])


def _tiny(config_cls, model_cls, **kwargs):
    """``(config, state)`` of a tiny random transformers model of another family."""
    config = config_cls(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                        architectures=[model_cls.__name__], **kwargs)
    state = {k: v.detach().clone().contiguous() for k, v in model_cls(config).state_dict().items()
             if not (config.tie_word_embeddings and k == "lm_head.weight")}
    return config, state


def test_a_bias_the_model_builds_as_zero_on_purpose_is_not_a_missing_parameter(tmp_path, monkeypatch, caplog):
    """Mistral's config has no `attention_bias` key, so the model builds a q/k/v bias that no
    Mistral checkpoint carries. It stays zero by design: no refusal of the opted-in `.bin`,
    and no warning on the safetensors load."""
    import logging
    import tnd.model_loader as ml
    config, state = _tiny(transformers.MistralConfig, transformers.MistralForCausalLM)
    assert not hasattr(config, "attention_bias") and not any(k.endswith("_proj.bias") for k in state)
    st, pk = tmp_path / "st", tmp_path / "pk"
    for folder in (st, pk):
        config.save_pretrained(folder)
    safetensors_torch.save_file(state, str(st / "model.safetensors"))
    torch.save(state, pk / "pytorch_model.bin")
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    with caplog.at_level(logging.WARNING, logger=ml.logger.name):
        expected = _load(str(st))
        monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
        got = _load(str(pk))
    assert "got no tensor" not in caplog.text
    bias = [k for k in got if k.endswith("qkv_proj.bias")]
    assert len(bias) == 2 and all(torch.count_nonzero(got[k]) == 0 for k in bias)
    for name, tensor in expected.items():
        assert torch.equal(got[name], tensor), name
    assert torch.equal(got["norm.weight"], state["model.norm.weight"])
    # Only that bias is excused: a Mistral file that lacks a real weight still stops.
    del state["model.norm.weight"]
    torch.save(state, pk / "pytorch_model.bin")
    with pytest.raises(RuntimeError, match=r"1 parameter\(s\).*would be served as zeros: norm\.weight"):
        _load(str(pk))
    # And only Mistral: another family whose config lacks the key is not excused.
    import copy
    from tnd.models.llama import LlamaAttention
    assert LlamaAttention(config, 0).qkv_bias_zero_by_design
    other = copy.deepcopy(config)
    other.model_type = "mixtral"
    assert not LlamaAttention(other, 0).qkv_bias_zero_by_design


@pytest.mark.parametrize("family, kwargs, has_bias", [
    ("Llama", {"tie_word_embeddings": True}, False),
    ("Qwen2", {"tie_word_embeddings": True}, True),
    ("Qwen2", {"tie_word_embeddings": False}, True),
    ("Qwen3", {"tie_word_embeddings": True, "head_dim": 8}, False),
])
def test_other_families_load_clean_and_a_real_bias_is_still_required(
        tmp_path, monkeypatch, caplog, family, kwargs, has_bias):
    import logging
    import tnd.model_loader as ml
    config, state = _tiny(getattr(transformers, family + "Config"),
                          getattr(transformers, family + "ForCausalLM"), **kwargs)
    st, pk = tmp_path / "st", tmp_path / "pk"
    for folder in (st, pk):
        config.save_pretrained(folder)
    safetensors_torch.save_file(state, str(st / "model.safetensors"))
    torch.save(state, pk / "pytorch_model.bin")
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    with caplog.at_level(logging.WARNING, logger=ml.logger.name):
        expected = _load(str(st))
        monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
        got = _load(str(pk))
    assert "got no tensor" not in caplog.text
    for name, tensor in expected.items():
        assert torch.equal(got[name], tensor), name
    assert any(k.endswith("qkv_proj.bias") for k in got) is has_bias
    if has_bias:
        # Qwen2's bias is real: a file without it is not excused.
        torch.save({k: v for k, v in state.items() if not k.endswith("_proj.bias")}, pk / "pytorch_model.bin")
        with pytest.raises(RuntimeError, match=r"would be served as zeros: layers\.0\.self_attn\.qkv_proj\.bias"):
            _load(str(pk))


def test_a_weight_under_both_its_names_in_one_file_is_an_error(checkpoints, tmp_path, monkeypatch):
    folder = _config_folder(checkpoints, tmp_path)
    state = _source(checkpoints)
    state["norm.weight"] = torch.zeros_like(state["model.norm.weight"])
    torch.save(state, folder / "pytorch_model.bin")
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    with pytest.raises(RuntimeError, match=r"holds both 'model.norm.weight' and 'norm.weight'"):
        _load(str(folder))


def test_shards_are_read_one_at_a_time_and_released(checkpoints, monkeypatch):
    """When the second shard is opened, the first shard's tensors are gone."""
    import gc
    import weakref
    import tnd.model_loader as ml
    real = ml._read_pickle_state_dict
    earlier, alive_at_open = [], []

    def _spy(path, mmap=True):
        gc.collect()
        alive_at_open.append(sum(ref() is not None for ref in earlier))
        state = real(path, mmap=mmap)
        # A tensor the walk casts or copies, so the model keeps no reference to it.
        earlier.append(weakref.ref(next(v for k, v in state.items() if k.endswith("o_proj.weight"))))
        return state
    monkeypatch.setattr(ml, "_read_pickle_state_dict", _spy)
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    from tnd.model_loader import load_model
    load_model(checkpoints["sharded"], dtype="float16", device="cpu")
    assert alive_at_open == [0, 0]


def test_the_reader_maps_the_file_and_never_reads_an_old_format_file_in_full(tmp_path, monkeypatch):
    import tnd.model_loader as ml
    calls = []
    real = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: calls.append(dict(k)) or real(*a, **k))
    state = {"weight": torch.arange(6.0).reshape(2, 3)}
    torch.save(state, tmp_path / "new.bin")
    got = ml._read_pickle_state_dict(str(tmp_path / "new.bin"))
    assert torch.equal(got["weight"], state["weight"])
    assert calls == [{"map_location": "cpu", "weights_only": True, "mmap": True}]
    calls.clear()
    torch.save(state, tmp_path / "old.bin", _use_new_zipfile_serialization=False)
    # An old-format file cannot be mapped, so it is read whole. A torch that reads that
    # format only in full refuses it; either way it is never read with weights_only off.
    try:
        got = ml._read_pickle_state_dict(str(tmp_path / "old.bin"))
    except load_policy.UnsafeFormatRefused as exc:
        assert str(tmp_path / "old.bin") in str(exc) and "old torch file format" in str(exc)
    else:
        assert torch.equal(got["weight"], state["weight"])
    assert [c.get("mmap") for c in calls] == [True, None] and all(c["weights_only"] is True for c in calls)


@pytest.mark.parametrize("quant, kind", [
    ({"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {"group_0": {
        "weights": {"num_bits": 4, "group_size": 32, "symmetric": True, "strategy": "group"}}}},
     "compressed-tensors pack-quantized"),
    ({"quant_method": "fp8", "weight_block_size": [128, 128]}, "block-FP8"),
])
def test_a_quantized_bin_is_refused_by_name_and_not_opened(checkpoints, monkeypatch, quant, kind):
    import types
    import tnd.model_loader as ml
    assert (ml._pack_quantized_config(types.SimpleNamespace(quantization_config=quant)) is not None
            or ml._fp8_block_quant_config(types.SimpleNamespace(quantization_config=quant)) is not None)
    monkeypatch.setattr(ml, "_gpt_oss_mxfp4_residency", lambda *a, **k: None)
    monkeypatch.setattr(ml, "_read_pickle_state_dict",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("opened")))
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    folder = checkpoints["single"]
    # UnsafeFormatRefused, so `serve._serve_or_refuse` prints it as one line, not a traceback.
    with pytest.raises(load_policy.UnsafeFormatRefused) as err:
        ml._load_via_hf(None, folder, torch.float32, "cpu", False,
                        types.SimpleNamespace(quantization_config=quant), model_path=folder)
    assert f"a {kind} checkpoint loads from safetensors only" in str(err.value)
    assert os.path.join(folder, "pytorch_model.bin") in str(err.value)
    assert load_policy.refusal_line(err.value).startswith(
        f"error: {os.path.join(folder, 'pytorch_model.bin')}: a {kind} checkpoint")


def test_the_index_is_checked_before_any_weight_file_is_opened(checkpoints, tmp_path):
    import shutil
    import tnd.model_loader as ml
    index = "pytorch_model.bin.index.json"
    shard = "pytorch_model-00001-of-00002.bin"

    def _folder(name, index_json):
        folder = tmp_path / name
        shutil.copytree(checkpoints["sharded"], folder)
        (folder / index).write_text(json.dumps(index_json))
        return folder

    with pytest.raises(RuntimeError, match='has no "weight_map"'):
        ml._pickle_checkpoint_files(str(_folder("no_map", {"metadata": {}})))
    for i, name in enumerate(("training_args.bin", "../pytorch_model.bin", "sub/pytorch_model-1.bin",
                              "pytorch_model.pt")):
        with pytest.raises(RuntimeError, match=r"only pytorch_model\*\.bin files"):
            ml._pickle_checkpoint_files(str(_folder(f"other{i}", {"weight_map": {"a": name}})))
    # transformers' order: the single file is taken before the index.
    both = _folder("both", {"weight_map": {"a": shard}})
    shutil.copy(os.path.join(checkpoints["single"], "pytorch_model.bin"), both / "pytorch_model.bin")
    assert ml._pickle_checkpoint_files(str(both)) == [str(both / "pytorch_model.bin")]
    assert ml._pickle_checkpoint_files(checkpoints["sharded"]) == [
        os.path.join(checkpoints["sharded"], n) for n in (shard, "pytorch_model-00002-of-00002.bin")]
    assert ml._pickle_checkpoint_files(str(tmp_path)) == []


def test_a_weight_in_two_shards_is_an_error(checkpoints, tmp_path, monkeypatch):
    import shutil
    folder = tmp_path / "twice"
    shutil.copytree(checkpoints["sharded"], folder)
    second = folder / "pytorch_model-00002-of-00002.bin"
    state = torch.load(second, weights_only=True)
    state["lm_head.weight"] = torch.zeros(64, 32)
    torch.save(state, second)
    monkeypatch.setenv(load_policy.ALLOW_PICKLE_ENV, "1")
    with pytest.raises(RuntimeError, match=r"'lm_head.weight' is also in pytorch_model-00001-of-00002.bin"):
        _load(str(folder))


def test_a_shard_the_index_names_but_the_folder_lacks_fails_by_name(checkpoints, tmp_path):
    import shutil
    import tnd.model_loader as ml
    folder = tmp_path / "partial"
    shutil.copytree(checkpoints["sharded"], folder)
    os.remove(folder / "pytorch_model-00002-of-00002.bin")
    with pytest.raises(FileNotFoundError, match="pytorch_model-00002-of-00002.bin"):
        ml._pickle_checkpoint_files(str(folder))


def test_the_hugging_face_fallback_loads_without_accelerate(checkpoints, monkeypatch):
    """The Hugging Face arm (a hub repo with only `.bin` weights ends there) asks for no
    `device_map`, so the real `from_pretrained` loads with `accelerate` unimportable."""
    import tnd.model_loader as ml
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    model, config = ml.load_model(checkpoints["safetensors"], dtype="float32", device="cpu")
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    for name in [n for n in sys.modules if n == "accelerate" or n.startswith("accelerate.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "accelerate", None)
    seen = {}
    real = transformers.AutoModelForCausalLM.from_pretrained.__func__

    def _spy(cls, *args, **kwargs):
        seen.update(kwargs)
        return real(cls, *args, **kwargs)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(_spy))
    # Called directly: `_load_weights` reads this folder's model.safetensors itself.
    ml._load_via_hf(model, checkpoints["safetensors"], torch.float32, "cpu", False, config)
    assert "device_map" not in seen and seen["use_safetensors"] is True
    got = model.state_dict()
    for name, tensor in expected.items():
        assert torch.equal(got[name], tensor), name


def test_the_hugging_face_arm_goes_past_the_transformers_tnd_hook(checkpoints, monkeypatch):
    """The DEB installs the hook on `AutoModelForCausalLM.from_pretrained`. For a float16
    load of a decoder it supports it answers with a proxy that builds a `tnd.LLM`, which
    would come back to this loader. The loader calls transformers' own method."""
    import tnd.model_loader as ml
    integration = os.path.join(os.path.dirname(_PYTHON), "integrations", "transformers-tnd", "src")
    monkeypatch.syspath_prepend(integration)
    monkeypatch.delenv("TRANSFORMERS_TND_DISABLE", raising=False)
    monkeypatch.delenv(load_policy.ALLOW_PICKLE_ENV, raising=False)
    from transformers_tnd.decoder import eligibility, hook
    model, config = ml.load_model(checkpoints["safetensors"], dtype="float16", device="cpu")
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    asked = []
    real_decide = eligibility.decide

    def _decide(path, model_args, kwargs):
        asked.append(dict(kwargs))
        return real_decide(path, model_args, kwargs)
    monkeypatch.setattr(eligibility, "decide", _decide)
    handle = hook.install_transformers_tnd_decoder_hook()
    try:
        assert handle.installed
        # The probe: through the patched method, the load this loader makes is one the
        # hook takes for itself.
        kwargs = {"torch_dtype": torch.float16, "trust_remote_code": False, "revision": None,
                  "use_safetensors": True}
        assert real_decide(checkpoints["safetensors"], (), kwargs).decision == "proxy"
        ml._load_via_hf(model, checkpoints["safetensors"], torch.float16, "cpu", False, config)
    finally:
        handle.restore()
    assert asked == []
    got = model.state_dict()
    for name, tensor in expected.items():
        assert torch.equal(got[name], tensor), name


def test_the_refusal_is_one_line_and_a_non_zero_exit_not_a_traceback(checkpoints):
    """What `python -m tnd.serve` (and so each `tnd-serve` rank) prints when the loader refuses."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from tnd import load_policy, serve\n"
        "def _serve(args):\n"
        "    load_policy.refuse_pickle(sys.argv[2], env={})\n"
        "serve._serve_or_refuse(None, serve=_serve)\n"
    )
    planted = os.path.join(checkpoints["single"], "pytorch_model.bin")
    run = subprocess.run([sys.executable, "-c", code, _PYTHON, planted],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 1
    lines = run.stderr.strip().splitlines()
    assert len(lines) == 1, run.stderr
    assert lines[0].startswith(f"error: {planted}: this is a pickle file")
    assert load_policy.ALLOW_PICKLE_FLAG in lines[0]
    assert "Traceback" not in run.stderr and "UnsafeFormatRefused" not in run.stderr
