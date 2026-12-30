"""Stateless GitHub Actions CI controller integrated into ``rcc``.

Polls GitHub Actions REST API using only the Python standard library (zero
extra third-party dependencies), probes hosts on demand via :mod:`rcc.gpu`,
and dispatches ephemeral one-shot runners only while targets are idle.
"""

from rcc.ci.config import AppConfig, TargetConfig, load_config, parse_config
from rcc.ci.github import GitHubActionsClient, GitHubAuthError, GitHubError
from rcc.ci.idle import IdleGateTracker, evaluate_idle
from rcc.ci.scheduler import Scheduler

__all__ = [
    "AppConfig",
    "GitHubActionsClient",
    "GitHubAuthError",
    "GitHubError",
    "IdleGateTracker",
    "Scheduler",
    "TargetConfig",
    "evaluate_idle",
    "load_config",
    "parse_config",
]
