"""Stdlib-only process-group fault-injection helpers.

Test-only. Production modules hold no fault code and read no ``TND_FAULT_*``
variable: the Python rig (``rank_rig.py``) calls :func:`maybe_inject_fault`
around the real ``tnd._ep_runner`` calls it drives, and the C++ rig installs
``make_env_fault_hook`` (``fault_injector.h``) as ServeLoop's test-build hook.
"""
from __future__ import annotations

from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Iterable

# Where a fault can fire. "before_exchange": just before a rank exchange (the
# convoy rendezvous in C++, the ExpertLoadStats exchange in the Python rig).
# "after_ep_attach": right after maybe_attach_ep_dispatcher returns (Python).
FAULT_POINTS = (
    "between_steps",
    "before_exchange",
    "in_prefill",
    "after_ep_attach",
)


@dataclass(frozen=True)
class FaultSpec:
    """Configuration mapped to TND_FAULT_* env vars for one rank process."""

    point: str
    rank: int | None = None
    step: int = 0
    action: str = "ready_and_wait"
    once: bool = True
    pause_ms: int = 10000
    marker_file: str | os.PathLike[str] | None = None
    ack_file: str | os.PathLike[str] | None = None
    enabled: bool = True


def fault_env(spec: FaultSpec) -> dict[str, str]:
    """Build environment variables for ``spec``.

    When ``spec.enabled`` is False, ``TND_FAULT_INJECT_TEST`` is intentionally
    omitted so callers can prove the engine ignores ``TND_FAULT_POINT`` by
    default.
    """
    env: dict[str, str] = {
        "TND_FAULT_POINT": spec.point,
        "TND_FAULT_STEP": str(int(spec.step)),
        "TND_FAULT_ACTION": spec.action,
        "TND_FAULT_ONCE": "1" if spec.once else "0",
        "TND_FAULT_PAUSE_MS": str(int(spec.pause_ms)),
    }
    if spec.enabled:
        env["TND_FAULT_INJECT_TEST"] = "1"
    if spec.rank is not None:
        env["TND_FAULT_RANK"] = str(int(spec.rank))
    if spec.marker_file is not None:
        env["TND_FAULT_MARKER_FILE"] = str(spec.marker_file)
    if spec.ack_file is not None:
        env["TND_FAULT_ACK_FILE"] = str(spec.ack_file)
    return env


def read_markers(path: str | os.PathLike[str]) -> list[dict]:
    """Read complete JSONL fault-point markers written to ``path``."""
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("event") == "fault_point":
            out.append(obj)
    return out


def wait_for_marker(
    path: str | os.PathLike[str],
    *,
    point: str | None = None,
    rank: int | None = None,
    step: int | None = None,
    timeout_s: float = 10.0,
) -> dict:
    """Poll ``path`` until a matching fault-point marker appears."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for m in read_markers(path):
            if point is not None and m.get("point") != point:
                continue
            if rank is not None and m.get("rank") != rank:
                continue
            if step is not None and int(m.get("step", -1)) < step:
                continue
            return m
        time.sleep(0.005)
    raise TimeoutError(
        f"Timed out after {timeout_s:.1f}s waiting for marker "
        f"(point={point!r}, rank={rank!r}, step={step!r}) in {path}; "
        f"saw={read_markers(path)!r}"
    )


def write_ack(path: str | os.PathLike[str]) -> None:
    """Atomically create an ack file releasing a paused fault hook."""
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text("ok\n", encoding="utf-8")
    os.replace(tmp, p)


_FAULT_LOCK = threading.Lock()
_FAULT_FIRED = False


def reset_fault_latch() -> None:
    """Re-arm the one-shot latch of :func:`maybe_inject_fault`."""
    global _FAULT_FIRED
    with _FAULT_LOCK:
        _FAULT_FIRED = False


def maybe_inject_fault(point: str, *, rank: int | None = None, step: int = 0) -> None:
    """Run the ``TND_FAULT_*`` fault configured for ``point`` in this process.

    Does nothing unless ``TND_FAULT_INJECT_TEST=1`` and ``TND_FAULT_POINT`` names
    ``point``. Same actions and marker line as ``fault_injector.h``
    ``make_env_fault_hook``: ``sigkill_pg``, ``sigstop``, ``raise``,
    ``delay_ms:N``, default ``ready_and_wait``.
    """
    global _FAULT_FIRED
    if os.environ.get("TND_FAULT_INJECT_TEST") != "1":
        return
    if os.environ.get("TND_FAULT_POINT", "") != point:
        return
    raw_rank = os.environ.get("TND_FAULT_RANK")
    if raw_rank:
        if rank is None or int(raw_rank) != int(rank):
            return
    raw_step = os.environ.get("TND_FAULT_STEP")
    if raw_step and int(step) < int(raw_step):
        return
    if os.environ.get("TND_FAULT_ONCE", "1") != "0":
        with _FAULT_LOCK:
            if _FAULT_FIRED:
                return
            _FAULT_FIRED = True
    pid = os.getpid()
    pgid = os.getpgrp()
    line = json.dumps({
        "event": "fault_point",
        "point": point,
        "rank": rank,
        "step": int(step),
        "pid": pid,
        "pgid": pgid,
    }) + "\n"
    marker_file = os.environ.get("TND_FAULT_MARKER_FILE")
    if marker_file:
        fd = os.open(marker_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            data = line.encode("utf-8")
            sent = 0
            while sent < len(data):
                sent += os.write(fd, data[sent:])
        finally:
            os.close(fd)
    sys.stderr.write(line)
    sys.stderr.flush()
    action = os.environ.get("TND_FAULT_ACTION", "ready_and_wait") or "ready_and_wait"
    if action == "sigkill_pg":
        if pgid != pid and os.environ.get("TND_FAULT_ALLOW_SHARED_PG") != "1":
            raise RuntimeError(
                f"fault hook refused sigkill_pg: pgid {pgid} != pid {pid}"
            )
        os.killpg(pgid, signal.SIGKILL)
        os._exit(137)
    if action == "sigstop":
        os.kill(pid, signal.SIGSTOP)
        return
    if action == "raise":
        raise RuntimeError(f"fault hook point={point} rank={rank} step={step}")
    if action.startswith("delay_ms:"):
        ms = max(0, min(int(action.split(":", 1)[1]), 30000))
        time.sleep(ms / 1000.0)
        return
    pause_ms = max(0, min(int(os.environ.get("TND_FAULT_PAUSE_MS", "10000")), 30000))
    ack_file = os.environ.get("TND_FAULT_ACK_FILE")
    deadline = time.monotonic() + pause_ms / 1000.0
    while time.monotonic() < deadline:
        if ack_file and os.path.exists(ack_file):
            return
        time.sleep(0.005)


_HAS_PROC = sys.platform.startswith("linux") and os.path.isdir("/proc/self")


def _ps_rows(*args: str) -> list[list[str]] | None:
    """Rows of ``ps -o ...`` (macOS has no /proc), or None when ps cannot run."""
    try:
        out = subprocess.run(
            ["ps", *args], capture_output=True, text=True, timeout=5.0, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.split() for line in out.splitlines() if line.strip()]


def _proc_stat_state(pid: int) -> str | None:
    """State letter of ``pid`` ('R', 'S', 'T', 'Z', ...), or None when it is gone.

    Linux reads ``/proc/<pid>/stat``; elsewhere ``ps -o stat=``, whose column
    starts with the same letters."""
    if not _HAS_PROC:
        rows = _ps_rows("-o", "stat=", "-p", str(pid))
        return rows[0][0][0] if rows and rows[0] and rows[0][0] else None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    rp = raw.rfind(")")
    if rp < 0:
        return None
    rest = raw[rp + 1 :].lstrip()
    return rest[0] if rest else None


def is_pid_alive(pid: int) -> bool:
    """True if ``pid`` exists and is neither a zombie nor dead."""
    if pid <= 0:
        return False
    state = _proc_stat_state(pid)
    if state is not None:
        return state not in ("Z", "X")
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def is_process_stopped(pid: int) -> bool:
    """True if ``pid`` is in stopped state ('T' or 't')."""
    if pid <= 0:
        return False
    return _proc_stat_state(pid) in ("T", "t")


def wait_process_stopped(
    pid: int,
    *,
    timeout_s: float = 5.0,
) -> bool:
    """Wait until ``pid`` enters stopped state (SIGSTOP)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if is_process_stopped(pid):
            return True
        try:
            got, status = os.waitpid(pid, os.WNOHANG | os.WUNTRACED)
            if got == pid and os.WIFSTOPPED(status):
                return True
        except ChildProcessError:
            pass
        time.sleep(0.005)
    return is_process_stopped(pid)


def wait_group_dead(
    pgid: int,
    pids: Iterable[int] = (),
    *,
    timeout_s: float = 5.0,
    check_pgid_gone: bool = False,
) -> bool:
    """Wait until all ``pids`` are dead/zombie (and optionally ``pgid`` gone)."""
    tracked = [int(p) for p in pids if int(p) > 0]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        all_dead = all(not is_pid_alive(p) for p in tracked)
        pgid_gone = True
        if check_pgid_gone and pgid > 1:
            try:
                os.killpg(pgid, 0)
                pgid_gone = False
            except ProcessLookupError:
                pgid_gone = True
        if all_dead and pgid_gone:
            return True
        time.sleep(0.005)
    return False


def kill_rank_group(pgid: int, sig: int = signal.SIGKILL) -> None:
    """Signal a rank's isolated process group, refusing the caller's own group."""
    caller_pgid = os.getpgrp()
    if pgid <= 1 or pgid == caller_pgid:
        raise ValueError(
            f"Refusing to signal invalid or caller process group: pgid={pgid} "
            f"(caller_pgid={caller_pgid})"
        )
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def stop_rank(pid: int) -> None:
    """Send SIGSTOP to a target rank PID, refusing the caller's own PID."""
    caller_pid = os.getpid()
    if pid <= 1 or pid == caller_pid:
        raise ValueError(
            f"Refusing to SIGSTOP invalid or caller pid: pid={pid} "
            f"(caller_pid={caller_pid})"
        )
    try:
        os.kill(pid, signal.SIGSTOP)
    except ProcessLookupError:
        pass


def resume_rank(pid: int) -> None:
    """Send SIGCONT to a target rank PID, refusing the caller's own PID."""
    caller_pid = os.getpid()
    if pid <= 1 or pid == caller_pid:
        raise ValueError(
            f"Refusing to SIGCONT invalid or caller pid: pid={pid} "
            f"(caller_pid={caller_pid})"
        )
    try:
        os.kill(pid, signal.SIGCONT)
    except ProcessLookupError:
        pass


def _live_pids_in_pgid(pgid: int) -> list[int] | None:
    """Return live (non-zombie, non-dead) PIDs in ``pgid`` via /proc (ps on macOS).

    Returns ``None`` if neither can be read so callers can fall back to
    ``os.killpg(pgid, 0)``. Using ``/proc`` avoids treating reparented zombies
    in a container without an init reaper as surviving orphans.
    """
    if pgid <= 1:
        return []
    if not _HAS_PROC:
        rows = _ps_rows("-A", "-o", "pid=,pgid=,stat=")
        if rows is None:
            return None
        return [
            int(r[0])
            for r in rows
            if len(r) >= 3 and r[0].isdigit() and r[1] == str(pgid)
            and r[2][:1] not in ("Z", "X")
        ]
    try:
        entries = list(os.scandir("/proc"))
    except OSError:
        return None
    live: list[int] = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            raw = Path(entry.path, "stat").read_text(encoding="ascii", errors="replace")
        except OSError:
            continue
        rp = raw.rfind(")")
        if rp < 0:
            continue
        fields = raw[rp + 1 :].split()
        if len(fields) < 3:
            continue
        state = fields[0]
        try:
            proc_pgid = int(fields[2])
        except ValueError:
            continue
        if proc_pgid == pgid and state not in ("Z", "X"):
            live.append(int(entry.name))
    return live


def reap_group(
    proc: subprocess.Popen,
    *,
    extra_pids: Iterable[int] = (),
    timeout_s: float = 5.0,
) -> list[int]:
    """Terminate and reap a rank subprocess group, returning any surviving PIDs."""
    pgid = proc.pid
    caller_pgid = os.getpgrp()
    if pgid > 1 and pgid != caller_pgid:
        try:
            os.killpg(pgid, signal.SIGCONT)
        except ProcessLookupError:
            pass
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif proc.poll() is None:
        proc.kill()

    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=timeout_s)

    extras = [int(p) for p in extra_pids if int(p) > 1 and int(p) != os.getpid()]
    for p in extras:
        if is_pid_alive(p):
            try:
                os.kill(p, signal.SIGCONT)
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass

    deadline = time.monotonic() + timeout_s
    survivors: list[int] = []
    while time.monotonic() < deadline:
        survivors = [p for p in [proc.pid, *extras] if is_pid_alive(p)]
        if pgid > 1 and pgid != caller_pgid:
            pg_live = _live_pids_in_pgid(pgid)
            if pg_live is None:
                try:
                    os.killpg(pgid, 0)
                    if proc.pid not in survivors:
                        survivors.append(proc.pid)
                except OSError as exc:
                    if exc.errno != errno.ESRCH:
                        raise
            else:
                for p in pg_live:
                    if p not in survivors:
                        survivors.append(p)
        if not survivors:
            return []
        time.sleep(0.005)
    return survivors
