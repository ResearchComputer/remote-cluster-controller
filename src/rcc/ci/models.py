"""Domain models for ``rcc ci``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ExecutionOutcome = Literal["completed", "failed", "aborted_busy", "timeout", "error"]


@dataclass(frozen=True)
class QueuedJob:
    """A GitHub Actions workflow job waiting in the queued state."""

    id: int
    run_id: int
    repo: str
    name: str
    labels: tuple[str, ...]
    html_url: str = ""
    created_at: str | None = None


@dataclass(frozen=True)
class JitRunnerConfig:
    """One-shot Just-In-Time runner configuration issued by GitHub."""

    runner_id: int
    runner_name: str
    encoded_jit_config: str
    scope: Literal["repo", "org"]
    repo: str | None = None
    org: str | None = None


@dataclass(frozen=True)
class GpuState:
    """Normalized state of a single GPU on a target host."""

    index: int
    uuid: str
    memory_used_mib: int | None
    compute_pids: tuple[int, ...] = ()
    locked: bool = False
    denied: bool = False
    vendor: str = "nvidia"
    claim: dict[str, Any] | None = None


@dataclass(frozen=True)
class HostLoad:
    """Snapshot of CPU load and optional pause-file state on a target host."""

    load_1m: float
    load_5m: float
    load_15m: float
    cpu_count: int
    pause_file_present: bool = False

    @property
    def load_per_cpu(self) -> float:
        return self.load_1m / max(self.cpu_count, 1)


@dataclass(frozen=True)
class HostSnapshot:
    """Combined probe result for a target host."""

    target: str
    reachable: bool
    gpus: tuple[GpuState, ...] = ()
    load: HostLoad | None = None
    error: str | None = None


@dataclass(frozen=True)
class IdleDecision:
    """Result of evaluating a target's idle policy against a host snapshot."""

    idle: bool
    reason: str
    selected_gpu_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of running a single job via an Executor."""

    outcome: ExecutionOutcome
    exit_code: int | None
    detail: str = ""
    runner_name: str | None = None


@dataclass(frozen=True)
class ReconcileSummary:
    """Summary returned by a single stateless reconcile tick."""

    queued_jobs: int = 0
    matched_targets: tuple[str, ...] = ()
    probed_targets: dict[str, IdleDecision] = field(default_factory=dict)
    dispatched: dict[str, int] = field(default_factory=dict)
    skipped_busy_targets: tuple[str, ...] = ()
    active_counts: dict[str, int] = field(default_factory=dict)
