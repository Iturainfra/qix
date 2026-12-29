"""2-rank CPU subprocess rig around the real ``tnd._ep_runner`` EP calls.

The rig, not ``tnd._ep_runner``, fires each fault point (``injector.maybe_inject_fault``):
``after_ep_attach`` right after ``maybe_attach_ep_dispatcher`` returns,
``before_exchange`` before each ``_dispatcher_exchange`` call, ``between_steps``
and ``in_prefill`` in the step loop.

Invoked by ``tests/fault/test_fault_injectors.py`` with ``tests/`` on
``PYTHONPATH`` via::

    python3 -m fault.rank_rig --rank 0 --world 2 --port <port> ...
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Mapping

from .comm_wrapper import LoopbackExchange
from .injector import is_pid_alive, maybe_inject_fault, reap_group

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TESTS_DIR = _REPO_ROOT / "tests"
_PYTHON_DIR = _REPO_ROOT / "python"


class _FakeMoE:
    """Minimal sparse MoE attribute surface matching ``_ep_runner._moe_modules``."""

    def __init__(self, n_routed: int = 64, top_k: int = 6, hidden_size: int = 2048) -> None:
        self.n_routed = n_routed
        self.top_k = top_k
        self.hidden_size = hidden_size
        self._ep_dispatcher = None

    def attach_ep_dispatcher(self, dispatcher) -> None:
        self._ep_dispatcher = dispatcher


class _FakeModel:
    def __init__(self) -> None:
        self.moe = _FakeMoE()

    def modules(self):
        return [self.moe]


class _FakeDispatcher:
    def __init__(self, world_size: int, rank: int) -> None:
        self._world_size = world_size
        self._rank = rank

    def world_size(self) -> int:
        return self._world_size

    def rank(self) -> int:
        return self._rank


def _write_atomic(path: str, text: str) -> None:
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _make_exchange_hook(ep_runner, dispatcher, world: int):
    """Build a per-rank exchange callable reusing one ``_dispatcher_exchange`` closure.

    Each call fires ``before_exchange`` for this rank and step, then runs the
    real exchange over a loopback ``all_to_all_bytes`` (without torch: the fault
    point only).
    """
    try:
        import torch  # noqa: F401
    except ImportError:
        def _fallback(step: int) -> None:
            maybe_inject_fault("before_exchange", rank=dispatcher.rank(), step=step)
        return _fallback

    exch = ep_runner._dispatcher_exchange(dispatcher, world)

    def _run(step: int) -> None:
        maybe_inject_fault("before_exchange", rank=dispatcher.rank(), step=step)
        fake_ops = types.ModuleType("tnd._ep_ops")

        def _fake_all_to_all_bytes(_disp, send, recv) -> None:
            recv.copy_(send)

        fake_ops.all_to_all_bytes = _fake_all_to_all_bytes
        saved_mod = sys.modules.get("tnd._ep_ops")
        tnd_pkg = sys.modules.get("tnd")
        had_attr = tnd_pkg is not None and hasattr(tnd_pkg, "_ep_ops")
        saved_attr = getattr(tnd_pkg, "_ep_ops", None) if had_attr else None
        sys.modules["tnd._ep_ops"] = fake_ops
        if tnd_pkg is not None:
            tnd_pkg._ep_ops = fake_ops
        try:
            exch(torch.tensor([step], dtype=torch.int32))
        finally:
            if saved_mod is None:
                sys.modules.pop("tnd._ep_ops", None)
            else:
                sys.modules["tnd._ep_ops"] = saved_mod
            if tnd_pkg is not None:
                if had_attr:
                    tnd_pkg._ep_ops = saved_attr
                elif hasattr(tnd_pkg, "_ep_ops"):
                    delattr(tnd_pkg, "_ep_ops")

    return _run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world", type=int, default=2)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--spawn-child", action="store_true")
    parser.add_argument("--child-pid-file", default="")
    parser.add_argument("--accept-timeout-s", type=float, default=3.0)
    parser.add_argument("--exchange-timeout-s", type=float, default=1.0)
    parser.add_argument("--prefill-steps", type=int, default=1)
    args = parser.parse_args(argv)

    if str(_PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(_PYTHON_DIR))

    helper: subprocess.Popen | None = None
    if args.spawn_child:
        # Deliberately keep helper inside THIS rank's session/process group so
        # killpg(pgid, SIGKILL) tears down the entire group with zero orphans.
        helper = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"]
        )
        if args.child_pid_file:
            _write_atomic(args.child_pid_file, f"{helper.pid}\n")

    from tnd import _ep_runner

    os.environ["TND_EP_WORLD_SIZE"] = str(args.world)
    os.environ["TND_EP_RANK"] = str(args.rank)

    def _make_dispatcher(
        *, world_size: int, rank: int, n_experts: int, top_k: int,
        hidden: int, max_tokens: int,
    ) -> _FakeDispatcher:
        del n_experts, top_k, hidden, max_tokens
        return _FakeDispatcher(world_size, rank)

    try:
        # The real _ep_runner attach path, with the dispatcher factory injected.
        dispatcher = _ep_runner.maybe_attach_ep_dispatcher(
            _FakeModel(),
            max_batch_size=8,
            max_num_batched_tokens=64,
            make_dispatcher=_make_dispatcher,
        )
        maybe_inject_fault("after_ep_attach", rank=args.rank)
        # Build the exchange hook once before LoopbackExchange so torch import
        # finishes before exchange timeouts start ticking and fault_step advances.
        run_exchange_hook = _make_exchange_hook(_ep_runner, dispatcher, args.world)
        with LoopbackExchange(
            rank=args.rank,
            port=args.port,
            accept_timeout_s=args.accept_timeout_s,
            exchange_timeout_s=args.exchange_timeout_s,
        ) as exch:
            for step in range(args.steps):
                maybe_inject_fault("between_steps", rank=args.rank, step=step)
                if step < args.prefill_steps:
                    maybe_inject_fault("in_prefill", rank=args.rank, step=step)
                run_exchange_hook(step)
                peer_msg = exch.exchange({"rank": args.rank, "step": step})
                if peer_msg.get("step") != step:
                    raise RuntimeError(
                        f"rank {args.rank} desync at step {step}: got {peer_msg!r}"
                    )
        return 0
    except Exception as exc:  # noqa: BLE001 — loud failure expected under faults
        sys.stderr.write(f"FATAL rank {args.rank}: {type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        return 2
    finally:
        if helper is not None and helper.poll() is None:
            helper.kill()
            helper.wait(timeout=2.0)


class TwoRankRig:
    """Context manager launching two isolated rank subprocesses with cleanup."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        port: int,
        steps: int = 4,
        prefill_steps: int = 1,
        accept_timeout_s: float = 3.0,
        exchange_timeout_s: float = 1.0,
        rank0_env: Mapping[str, str] | None = None,
        rank1_env: Mapping[str, str] | None = None,
        spawn_child_on: tuple[int, ...] = (),
    ) -> None:
        self.tmp_path = tmp_path
        self.port = port
        self.steps = steps
        self.prefill_steps = prefill_steps
        self.accept_timeout_s = accept_timeout_s
        self.exchange_timeout_s = exchange_timeout_s
        self.rank_envs = {0: dict(rank0_env or {}), 1: dict(rank1_env or {})}
        self.spawn_child_on = set(spawn_child_on)
        self.procs: dict[int, subprocess.Popen] = {}
        self.log_paths: dict[int, Path] = {}
        self.child_pid_paths: dict[int, Path] = {}

    def _base_env(self, rank: int) -> dict[str, str]:
        env = os.environ.copy()
        for k in list(env):
            if k.startswith("TND_FAULT_"):
                env.pop(k, None)
        py_parts = [str(_TESTS_DIR), str(_PYTHON_DIR)]
        existing = env.get("PYTHONPATH")
        if existing:
            py_parts.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(py_parts)
        env.update(self.rank_envs[rank])
        return env

    def _spawn(self, rank: int) -> subprocess.Popen:
        log_path = self.tmp_path / f"rank{rank}.log"
        self.log_paths[rank] = log_path
        cmd = [
            sys.executable,
            "-m",
            "fault.rank_rig",
            "--rank",
            str(rank),
            "--world",
            "2",
            "--port",
            str(self.port),
            "--steps",
            str(self.steps),
            "--prefill-steps",
            str(self.prefill_steps),
            "--accept-timeout-s",
            str(self.accept_timeout_s),
            "--exchange-timeout-s",
            str(self.exchange_timeout_s),
        ]
        if rank in self.spawn_child_on:
            cp_path = self.tmp_path / f"rank{rank}_child.pid"
            self.child_pid_paths[rank] = cp_path
            cmd.extend(["--spawn-child", "--child-pid-file", str(cp_path)])
        log_f = log_path.open("w", encoding="utf-8")
        try:
            return subprocess.Popen(
                cmd,
                cwd=str(_REPO_ROOT),
                env=self._base_env(rank),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_f.close()

    def __enter__(self) -> "TwoRankRig":
        # Start rank 0 first so the loopback listener binds promptly.
        self.procs[0] = self._spawn(0)
        self.procs[1] = self._spawn(1)
        return self

    def child_pid(self, rank: int) -> int | None:
        p = self.child_pid_paths.get(rank)
        if p is None or not p.exists():
            return None
        raw = p.read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else None

    def read_log(self, rank: int) -> str:
        p = self.log_paths.get(rank)
        return p.read_text(encoding="utf-8", errors="replace") if p and p.exists() else ""

    def __exit__(self, *_exc: object) -> None:
        survivors: dict[int, list[int]] = {}
        for rank, proc in self.procs.items():
            extras = []
            cp = self.child_pid(rank)
            if cp is not None:
                extras.append(cp)
            rem = reap_group(proc, extra_pids=extras, timeout_s=5.0)
            if rem:
                survivors[rank] = rem
        if survivors:
            raise AssertionError(f"Orphan processes survived rig teardown: {survivors!r}")
        for rank, proc in self.procs.items():
            assert not is_pid_alive(proc.pid), f"rank {rank} pid {proc.pid} still alive"


if __name__ == "__main__":
    raise SystemExit(main())
