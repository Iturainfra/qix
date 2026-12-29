"""Test-only collective wrapper and 2-rank TCP loopback exchange."""
from __future__ import annotations

from dataclasses import dataclass
import json
import socket
import threading
import time
from typing import Any, Callable


@dataclass
class FaultCommConfig:
    """Fault policy applied by :class:`FaultCommWrapper`."""

    drop_peers: frozenset[int] = frozenset()
    delay_ms: int = 0
    delay_peers: frozenset[int] | None = None
    stuck_peers: frozenset[int] = frozenset()
    stuck_timeout_s: float = 1.0


@dataclass(frozen=True)
class CommFaultEvent:
    """One recorded fault or passthrough event from :class:`FaultCommWrapper`."""

    peer: int
    kind: str  # "drop" | "delay" | "stuck" | "pass"
    delay_ms: int = 0
    detail: str = ""


class FaultCommWrapper:
    """Wrap a collective/exchange callable to drop, delay, or stick one peer."""

    def __init__(
        self,
        exchange: Callable[..., Any],
        config: FaultCommConfig | None = None,
    ) -> None:
        self._exchange = exchange
        self._config = config or FaultCommConfig()
        self._lock = threading.Lock()
        self._release = threading.Event()
        self._events: list[CommFaultEvent] = []

    @property
    def events(self) -> list[CommFaultEvent]:
        with self._lock:
            return list(self._events)

    def update(
        self,
        *,
        drop_peers: frozenset[int] | None = None,
        delay_ms: int | None = None,
        delay_peers: frozenset[int] | None = None,
        stuck_peers: frozenset[int] | None = None,
        stuck_timeout_s: float | None = None,
    ) -> None:
        with self._lock:
            if drop_peers is not None:
                self._config.drop_peers = frozenset(drop_peers)
            if delay_ms is not None:
                self._config.delay_ms = max(0, int(delay_ms))
            if delay_peers is not None:
                self._config.delay_peers = frozenset(delay_peers)
            if stuck_peers is not None:
                self._config.stuck_peers = frozenset(stuck_peers)
                if stuck_peers:
                    self._release.clear()
                else:
                    self._release.set()
            if stuck_timeout_s is not None:
                self._config.stuck_timeout_s = max(0.001, float(stuck_timeout_s))

    def release(self) -> None:
        """Unblock any collective currently parked in stuck mode."""
        self._release.set()

    def _record(self, event: CommFaultEvent) -> None:
        with self._lock:
            self._events.append(event)

    def call_peer(self, peer: int, *args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped exchange for ``peer`` applying configured faults."""
        with self._lock:
            drop = peer in self._config.drop_peers
            stuck = peer in self._config.stuck_peers
            stuck_timeout_s = self._config.stuck_timeout_s
            delay_ms = self._config.delay_ms
            delay_match = (
                self._config.delay_peers is None or peer in self._config.delay_peers
            )

        if drop:
            self._record(CommFaultEvent(peer=peer, kind="drop", detail="peer dropped"))
            raise TimeoutError(f"peer {peer} dropped by FaultCommWrapper")

        if stuck:
            self._record(
                CommFaultEvent(
                    peer=peer,
                    kind="stuck",
                    detail=f"waiting up to {stuck_timeout_s:.3f}s",
                )
            )
            if not self._release.wait(timeout=stuck_timeout_s):
                raise TimeoutError(
                    f"collective stuck on peer {peer} after {stuck_timeout_s:.3f}s"
                )

        if delay_ms > 0 and delay_match:
            self._record(CommFaultEvent(peer=peer, kind="delay", delay_ms=delay_ms))
            time.sleep(delay_ms / 1000.0)
        elif not stuck:
            self._record(CommFaultEvent(peer=peer, kind="pass"))

        return self._exchange(*args, **kwargs)

    def __call__(self, *args: Any, peer: int = 1, **kwargs: Any) -> Any:
        """Drop-in callable form matching ``_ep_runner._dispatcher_exchange``."""
        return self.call_peer(peer, *args, **kwargs)


def free_loopback_port() -> int:
    """Return an ephemeral free TCP port on 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LoopbackExchange:
    """Minimal 2-rank TCP loopback exchange using newline-delimited JSON."""

    def __init__(
        self,
        *,
        rank: int,
        port: int,
        accept_timeout_s: float = 5.0,
        exchange_timeout_s: float = 1.0,
    ) -> None:
        self.rank = rank
        self.port = port
        self.accept_timeout_s = accept_timeout_s
        self.exchange_timeout_s = exchange_timeout_s
        self._listener: socket.socket | None = None
        self._sock: socket.socket | None = None
        self._buf = b""

    def connect(self) -> None:
        if self.rank == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", self.port))
            srv.listen(1)
            srv.settimeout(self.accept_timeout_s)
            self._listener = srv
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(self.exchange_timeout_s)
            self._sock = conn
        else:
            deadline = time.monotonic() + self.accept_timeout_s
            last_err: Exception | None = None
            while time.monotonic() < deadline:
                cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                cli.settimeout(self.exchange_timeout_s)
                try:
                    cli.connect(("127.0.0.1", self.port))
                    cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._sock = cli
                    return
                except OSError as exc:
                    cli.close()
                    last_err = exc
                    time.sleep(0.01)
            raise TimeoutError(
                f"rank {self.rank} could not connect to rank 0 port {self.port}: {last_err}"
            )

    def exchange(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._sock is None:
            raise RuntimeError("LoopbackExchange is not connected")
        wire = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self._sock.sendall(wire)
        while b"\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError(
                    f"rank {self.rank}: peer closed loopback exchange connection"
                )
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None

    def __enter__(self) -> "LoopbackExchange":
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
