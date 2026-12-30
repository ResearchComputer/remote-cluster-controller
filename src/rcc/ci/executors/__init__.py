"""Executor registry for ``rcc ci``."""

from __future__ import annotations

from rcc.ci.backend import RccBackend
from rcc.ci.executors.base import ExecutionContext, Executor
from rcc.ci.executors.ephemeral_jit import EXIT_HOST_BUSY, EphemeralJitRunnerExecutor
from rcc.ci.github import JobSource
from rcc.errors import ConfigError

__all__ = [
    "EXIT_HOST_BUSY",
    "EphemeralJitRunnerExecutor",
    "ExecutionContext",
    "Executor",
    "build_executor",
]


def build_executor(name: str, *, backend: RccBackend, github: JobSource) -> Executor:
    if name == EphemeralJitRunnerExecutor.name:
        return EphemeralJitRunnerExecutor(backend=backend, github=github)
    raise ConfigError(
        f"unknown executor {name!r}; supported executors: {EphemeralJitRunnerExecutor.name}"
    )
