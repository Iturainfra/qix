"""The rank's side of the start-up report and the ready gate (posture.h).

``tnd._plugins.start`` deposits the rank's flag facts before ``tnd_ph_load``, so a
plugin's ready gate judges them at the end of the load. ``ready_gate`` deposits
the loading facts and runs the FINAL stage, and stops the process with exit 2 when
a gate refuses. With no plugin config both return at once.

CPU only. Two layers: a stand-in host that records the calls (no build tree), and,
when a build tree's core library is found, the real host through ctypes.
"""
import ctypes
import glob
import json
import os
import sys
import types

import pytest

REPO = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd import _plugins  # noqa: E402


class _RecordingHost:
    """Stands in for libtnd_paged_core's plugin-host C API and records each call."""

    def __init__(self, gate_rc=_plugins.OK):
        self.calls = []
        self.facts = {}
        self.gate_rc = gate_rc

    def tnd_ph_posture_fact(self, key, value):
        self.calls.append(("fact", key.decode()))
        self.facts[key.decode()] = json.loads(value.decode())
        return 1

    def tnd_ph_load(self, role, path, why, why_len):
        self.calls.append(("load", role))
        return _plugins.OK

    def tnd_ph_table(self, buf, n):
        return 0

    def tnd_ph_model_open(self, *a):
        return _plugins.OK

    def tnd_ph_ready_gate(self, why, why_len):
        self.calls.append(("ready_gate",))
        if self.gate_rc != _plugins.OK:
            why.value = b"plugins: the ready gate of policy refused start-up at the final stage"
        return self.gate_rc


def _args(**kw):
    a = types.SimpleNamespace(model=None, model_revision=None, plugin_config="", offline=True,
                              trust_remote_code=False, sleep_remote=False, host="127.0.0.1",
                              port=8000, tensor_parallel_size=1, expert_parallel_size=1)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(_plugins, "_started", False)
    monkeypatch.setattr(_plugins, "_opened_roots", {})
    monkeypatch.delenv("TND_PLUGIN_CONFIG", raising=False)
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)


def test_with_no_config_start_and_ready_gate_touch_nothing(monkeypatch):
    def _no_library():
        raise AssertionError("library() was called with no plugin config")

    monkeypatch.setattr(_plugins, "library", _no_library)
    built = []
    _plugins.start(_args())
    _plugins.ready_gate(_args(), lambda: built.append(1))
    assert built == [], "the loading report was built with no plugin config"


def test_flag_facts_go_in_before_the_load_and_loading_facts_before_final(tmp_path, monkeypatch):
    host = _RecordingHost()
    monkeypatch.setattr(_plugins, "_lib", host)
    monkeypatch.setenv("TND_PLUGIN_CONFIG", str(tmp_path / "plugins.json"))
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "4")
    _plugins.start(_args(sleep_remote=True))
    assert host.calls[:2] == [("fact", "flags"), ("load", _plugins.ROLE_RANK)]
    flags = host.facts["flags"]
    assert flags["sleep_remote"] is True
    assert flags["offline_flag"] is True
    assert flags["ep_size"] == 4
    assert flags["pickle_weights"] in ("refused", "allowed")
    _plugins.ready_gate(_args(), lambda: {"outbound": [], "pickle_weights": "refused"})
    assert host.calls[-1] == ("ready_gate",)
    assert host.facts["loading"] == {"outbound": [], "pickle_weights": "refused"}


def test_a_refusing_gate_ends_the_rank_with_exit_2(tmp_path, monkeypatch):
    host = _RecordingHost(gate_rc=_plugins.FATAL)
    monkeypatch.setattr(_plugins, "_lib", host)
    monkeypatch.setenv("TND_PLUGIN_CONFIG", str(tmp_path / "plugins.json"))
    _plugins.start(_args())
    with pytest.raises(SystemExit) as e:
        _plugins.ready_gate(_args(), None)
    assert e.value.code == 2


def _build_tree_core():
    for pat in ("build-core/libtnd_paged_core.*", "build/libtnd_paged_core.*"):
        for p in sorted(glob.glob(os.path.join(REPO, pat))):
            if p.endswith((".so", ".dylib")):
                return p
    return None


@pytest.mark.skipif(_build_tree_core() is None, reason="no build tree core library (CPU build needed)")
def test_a_deposited_fact_reads_back_in_the_real_report():
    lib = _plugins.bind(ctypes.CDLL(_build_tree_core()))
    lib.tnd_ph_reset_for_test()
    try:
        _plugins.deposit(lib, {"flags": {"offline": True, "tp_size": 2}})
        assert lib.tnd_ph_posture_fact(b"bad", b"{not json") == 0
        report = json.loads(_plugins.report(lib))
        assert report["schema"] == "tnd.posture.v0"
        assert report["facts"]["flags"] == {"offline": True, "tp_size": 2}
        assert "bad" not in report["facts"]
        why = ctypes.create_string_buffer(256)
        assert lib.tnd_ph_load(_plugins.ROLE_RANK, None, why, 256) == _plugins.OK
        assert lib.tnd_ph_ready_gate(why, 256) == _plugins.OK
        assert json.loads(_plugins.report(lib))["stage"] == "final"
    finally:
        lib.tnd_ph_reset_for_test()
