"""2-rank CPU rig verification for rank-failure fault injectors."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import sys
import threading
import time

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from tnd import _ep_runner  # noqa: E402
# Relative: pytest imports this file as ``fault.test_fault_injectors``.
from .comm_wrapper import (  # noqa: E402
    FaultCommConfig,
    FaultCommWrapper,
    free_loopback_port,
)
from .injector import (  # noqa: E402
    FaultSpec,
    fault_env,
    is_pid_alive,
    kill_rank_group,
    maybe_inject_fault,
    read_markers,
    reap_group,
    reset_fault_latch,
    resume_rank,
    stop_rank,
    wait_for_marker,
    wait_group_dead,
    wait_process_stopped,
)
from .rank_rig import TwoRankRig  # noqa: E402


def _wait_child_pid(rig: TwoRankRig, rank: int, timeout_s: float = 5.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        cp = rig.child_pid(rank)
        if cp is not None:
            return cp
        time.sleep(0.005)
    raise TimeoutError(f"rank {rank} did not publish child pid; log={rig.read_log(rank)}")


def test_disabled_by_default_zero_fires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The production module holds no fault hook: the rig fires every point.
    assert "TND_FAULT_" not in Path(_ep_runner.__file__).read_text(encoding="utf-8")
    monkeypatch.delenv("TND_FAULT_INJECT_TEST", raising=False)
    marker = tmp_path / "disabled.jsonl"
    monkeypatch.setenv("TND_FAULT_POINT", "after_ep_attach")
    monkeypatch.setenv("TND_FAULT_ACTION", "sigkill_pg")
    monkeypatch.setenv("TND_FAULT_MARKER_FILE", str(marker))
    reset_fault_latch()
    maybe_inject_fault("after_ep_attach", rank=0, step=0)
    assert not marker.exists()

    port = free_loopback_port()
    spec = FaultSpec(
        point="between_steps",
        action="sigkill_pg",
        marker_file=marker,
        enabled=False,
    )
    with TwoRankRig(
        tmp_path,
        port=port,
        steps=4,
        rank0_env=fault_env(spec),
        rank1_env=fault_env(spec),
    ) as rig:
        assert rig.procs[0].wait(timeout=10.0) == 0, rig.read_log(0)
        assert rig.procs[1].wait(timeout=10.0) == 0, rig.read_log(1)
    assert read_markers(marker) == []


@pytest.mark.parametrize(
    ("point", "step"),
    [
        ("between_steps", 1),
        ("before_exchange", 1),
        ("in_prefill", 0),
        ("after_ep_attach", 0),
    ],
)
def test_sigkill_rank1_process_group_at_point(
    tmp_path: Path, point: str, step: int
) -> None:
    marker = tmp_path / f"markers_{point}.jsonl"
    port = free_loopback_port()
    spec = FaultSpec(
        point=point,
        rank=1,
        step=step,
        action="ready_and_wait",
        pause_ms=15000,
        marker_file=marker,
    )
    with TwoRankRig(
        tmp_path,
        port=port,
        steps=5,
        accept_timeout_s=2.5,
        exchange_timeout_s=1.0,
        rank1_env=fault_env(spec),
        spawn_child_on=(1,),
    ) as rig:
        m = wait_for_marker(marker, point=point, rank=1, step=step, timeout_s=10.0)
        assert m["pid"] == rig.procs[1].pid
        assert m["pgid"] == rig.procs[1].pid
        child_pid = _wait_child_pid(rig, 1)
        assert is_pid_alive(child_pid)

        kill_rank_group(rig.procs[1].pid, signal.SIGKILL)
        assert wait_group_dead(rig.procs[1].pid, (rig.procs[1].pid, child_pid), timeout_s=3.0)
        assert rig.procs[1].wait(timeout=3.0) == -signal.SIGKILL
        assert rig.procs[0].wait(timeout=6.0) != 0, rig.read_log(0)
        assert not is_pid_alive(child_pid)
        assert not is_pid_alive(rig.procs[1].pid)


@pytest.mark.parametrize("point", ["between_steps", "before_exchange"])
def test_sigkill_rank0_aborts_rank1(tmp_path: Path, point: str) -> None:
    marker = tmp_path / f"markers_r0_{point}.jsonl"
    port = free_loopback_port()
    spec = FaultSpec(
        point=point,
        rank=0,
        step=1,
        action="ready_and_wait",
        pause_ms=15000,
        marker_file=marker,
    )
    with TwoRankRig(
        tmp_path,
        port=port,
        steps=5,
        accept_timeout_s=2.5,
        exchange_timeout_s=1.0,
        rank0_env=fault_env(spec),
        spawn_child_on=(0,),
    ) as rig:
        m = wait_for_marker(marker, point=point, rank=0, step=1, timeout_s=10.0)
        assert m["rank"] == 0
        child_pid = _wait_child_pid(rig, 0)
        assert is_pid_alive(child_pid)

        kill_rank_group(rig.procs[0].pid, signal.SIGKILL)
        assert wait_group_dead(rig.procs[0].pid, (rig.procs[0].pid, child_pid), timeout_s=3.0)
        assert rig.procs[0].wait(timeout=3.0) == -signal.SIGKILL
        assert rig.procs[1].wait(timeout=6.0) != 0, rig.read_log(1)
        assert not is_pid_alive(child_pid)


def test_in_prefill_skips_decode_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "prefill_once.jsonl"
    port = free_loopback_port()
    spec = FaultSpec(
        point="in_prefill",
        rank=1,
        step=1,  # prefill_steps=1 means only step 0 is prefill; steps 1..3 are decode
        action="sigkill_pg",
        marker_file=marker,
    )
    with TwoRankRig(
        tmp_path,
        port=port,
        steps=4,
        prefill_steps=1,
        rank1_env=fault_env(spec),
    ) as rig:
        assert rig.procs[0].wait(timeout=10.0) == 0, rig.read_log(0)
        assert rig.procs[1].wait(timeout=10.0) == 0, rig.read_log(1)
    assert read_markers(marker) == []
    monkeypatch.delenv("TND_FAULT_INJECT_TEST", raising=False)


def test_sigstop_rank1_detected_and_reaped(tmp_path: Path) -> None:
    marker = tmp_path / "sigstop.jsonl"
    port = free_loopback_port()
    spec = FaultSpec(
        point="before_exchange",
        rank=1,
        step=1,
        action="sigstop",
        marker_file=marker,
    )
    with TwoRankRig(
        tmp_path,
        port=port,
        steps=5,
        accept_timeout_s=2.5,
        exchange_timeout_s=0.6,
        rank1_env=fault_env(spec),
    ) as rig:
        wait_for_marker(marker, point="before_exchange", rank=1, step=1, timeout_s=10.0)
        assert wait_process_stopped(rig.procs[1].pid, timeout_s=5.0), rig.read_log(1)
        rc0 = rig.procs[0].wait(timeout=6.0)
        assert rc0 != 0, rig.read_log(0)
        log0 = rig.read_log(0)
        assert "FATAL" in log0 and ("Timeout" in log0 or "timed out" in log0.lower()), log0

        resume_rank(rig.procs[1].pid)
        assert reap_group(rig.procs[1], timeout_s=5.0) == []


def test_comm_wrapper_drop_delay_and_stuck() -> None:
    calls: list[int] = []
    wrapper = FaultCommWrapper(
        lambda val: (calls.append(val) or val * 2),
        FaultCommConfig(drop_peers=frozenset({1})),
    )
    with pytest.raises(TimeoutError, match="peer 1 dropped"):
        wrapper.call_peer(1, 10)
    assert calls == []
    assert wrapper.call_peer(0, 10) == 20
    assert calls == [10]

    wrapper.update(drop_peers=frozenset(), delay_ms=60, delay_peers=frozenset({1}))
    t0 = time.monotonic()
    assert wrapper(21, peer=1) == 42
    assert (time.monotonic() - t0) >= 0.05

    wrapper.update(delay_ms=0, stuck_peers=frozenset({1}), stuck_timeout_s=0.1)
    with pytest.raises(TimeoutError, match="collective stuck on peer 1"):
        wrapper.call_peer(1, 99)

    wrapper.update(stuck_peers=frozenset({1}), stuck_timeout_s=5.0)
    releaser = threading.Timer(0.05, wrapper.release)
    releaser.start()
    try:
        assert wrapper.call_peer(1, 7) == 14
    finally:
        releaser.cancel()
        releaser.join(timeout=1.0)

    kinds = [ev.kind for ev in wrapper.events]
    assert "drop" in kinds and "delay" in kinds and "stuck" in kinds and "pass" in kinds


def test_safety_guards_refuse_caller_pid_and_pgid() -> None:
    with pytest.raises(ValueError, match="Refusing to signal"):
        kill_rank_group(os.getpgrp(), signal.SIGKILL)
    with pytest.raises(ValueError, match="Refusing to SIGSTOP"):
        stop_rank(os.getpid())
    with pytest.raises(ValueError, match="Refusing to SIGCONT"):
        resume_rank(os.getpid())
