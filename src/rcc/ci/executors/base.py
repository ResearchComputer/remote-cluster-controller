"""Abstract execution layer for ``rcc ci``.

Plug in new execution backends by subclassing :class:`Executor` without
modifying the scheduler or idle detector:

- ``ephemeral-jit`` (implemented): Mode A — generates a one-shot GitHub
  Actions JIT runner config and runs ``./run.sh --jitconfig`` remotely via
  :class:`rcc.ci.backend.RccBackend`.
- ``direct-rcc`` (future Mode B): executes CI scripts directly via ``rcc run``
  for air-gapped hosts and reports status via GitHub Checks API.
- ``slurm-pilot`` (future Mode C): submits CI jobs into an ``rcc pilot``
  allocation on Slurm clusters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from rcc.ci.config import TargetConfig
from rcc.ci.models import ExecutionResult, QueuedJob


@dataclass(frozen=True)
class ExecutionContext:
    job: QueuedJob
    target: TargetConfig
    selected_gpus: tuple[int, ...] = ()
    gpu_vendor: str = "auto"
    runner_version: str = "2.323.0"


class Executor(ABC):
    name: str

    @abstractmethod
    async def execute(self, ctx: ExecutionContext) -> ExecutionResult:
        """Execute ``ctx.job`` on ``ctx.target`` and return the outcome."""
