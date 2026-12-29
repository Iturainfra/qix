"""Test-only rank-failure fault-injection harness.

Imports are relative: pytest imports this package as ``fault`` (``tests/`` has
no ``__init__.py``) and the rank rig runs as ``python -m fault.rank_rig`` with
``tests/`` on ``PYTHONPATH``, so no module needs ``tests`` to be importable.
"""

from .comm_wrapper import CommFaultEvent, FaultCommConfig, FaultCommWrapper, LoopbackExchange
from .injector import (
    FAULT_POINTS,
    FaultSpec,
    fault_env,
    is_pid_alive,
    is_process_stopped,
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
    write_ack,
)

__all__ = [
    "FAULT_POINTS",
    "CommFaultEvent",
    "FaultCommConfig",
    "FaultCommWrapper",
    "FaultSpec",
    "LoopbackExchange",
    "fault_env",
    "is_pid_alive",
    "is_process_stopped",
    "kill_rank_group",
    "maybe_inject_fault",
    "read_markers",
    "reap_group",
    "reset_fault_latch",
    "resume_rank",
    "stop_rank",
    "wait_for_marker",
    "wait_group_dead",
    "wait_process_stopped",
    "write_ack",
]
