"""Build commands for GPU coordination on the SSH target."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Literal

from rcc import ssh
from rcc.config import DockerSpec, Profile
from rcc.errors import RemoteError
from rcc.ssh import (
    build_docker_invocation,
    raise_for_remote,
)


DEFAULT_LOCK = "/tmp/rcc-gpu{N}.lock"
DEFAULT_IDLE_CHECKS = 3
DEFAULT_IDLE_INTERVAL = 120.0
DEFAULT_IDLE_MEMORY_MIB = 256
VALID_VENDORS = ("auto", "nvidia", "amd")
DOCKER_ALL_DEVICES_TOKEN = "@@RCC_GPU_DEVICES@@"


def parse_indices(raw: str) -> list[int] | Literal["all"]:
    if raw.strip().lower() == "all":
        return "all"
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", raw):
        raise ValueError("--gpus expects comma-separated GPU indices, e.g. 0,1, or 'all'")
    indices = [int(part) for part in raw.split(",")]
    if len(set(indices)) != len(indices):
        raise ValueError("--gpus must list each GPU index once")
    return indices


def docker_devices(indices: list[int] | Literal["all"]) -> str:
    if indices == "all":
        return DOCKER_ALL_DEVICES_TOKEN
    devices = "device=" + ",".join(map(str, indices))
    # Docker parses this option as CSV, so the quotes must be in the argv token.
    return f'"{devices}"' if len(indices) > 1 else devices


def _remote_argv(mode: str, options: dict) -> list[str]:
    source = Path(__file__).with_name("_remote_gpu.py").read_text(encoding="utf-8")
    return ["python3", "-c", source, mode, json.dumps(options)]


def run_argv(
    profile: Profile,
    argv: list[str],
    *,
    script: str | None,
    work_dir: str,
    docker: DockerSpec | None,
    tty: bool,
    session: str | None,
    indices: list[int] | Literal["all"],
    lock: str,
    idle_checks: int,
    idle_interval: float,
    idle_memory_mib: int,
    deny_gpus: tuple[int, ...] = (),
    gpu_vendor: str = "auto",
    idle_max_load: float | None = None,
    idle_max_load_per_cpu: float | None = None,
    pause_file: str | None = None,
    fail_if_busy: bool = False,
    pass_stdin: bool = False,
    mount_remote_dir: bool = True,
) -> list[str]:
    if docker is not None:
        docker_argv = shlex.split(
            build_docker_invocation(
                profile.remote_dir,
                work_dir,
                docker,
                argv,
                script=script,
                tty=tty,
                mount_remote_dir=mount_remote_dir,
            )
        )
        # Separate create from start so the supervisor has the container ID before work begins.
        command = ["docker", "create", *docker_argv[2:]]
    else:
        command = ["bash", "-c", f"set -euo pipefail; {script}"] if script is not None else argv
    return _remote_argv(
        "run",
        {
            "command": command,
            "image": docker.image if docker else None,
            "tty": tty,
            "session": session,
            "indices": indices,
            "lock": lock,
            "vendor": gpu_vendor,
            "deny_gpus": list(deny_gpus),
            "idle_checks": idle_checks,
            "idle_interval": idle_interval,
            "idle_memory_mib": idle_memory_mib,
            "idle_max_load": idle_max_load,
            "idle_max_load_per_cpu": idle_max_load_per_cpu,
            "pause_file": pause_file,
            "fail_if_busy": fail_if_busy,
            "pass_stdin": pass_stdin,
        },
    )


def list_gpus(profile: Profile, lock: str, *, vendor: str = "auto") -> list[dict]:
    argv = _remote_argv("list", {"lock": lock, "deny_gpus": profile.deny_gpus, "vendor": vendor})
    result = ssh.run_remote_capture(profile, argv, cwd="/")
    raise_for_remote(
        profile,
        result,
        "python3 (the rcc GPU inventory)",
        default=f"GPU inventory failed on {profile.host}",
    )
    try:
        return json.loads(result.stdout)
    except ValueError as exc:
        raise RemoteError(f"invalid GPU inventory received from {profile.host}") from exc


def probe_host(
    profile: Profile,
    *,
    lock: str,
    vendor: str = "auto",
    pause_file: str | None = None,
    include_gpus: bool = True,
    allow_no_gpu: bool = True,
) -> dict:
    """Collect host load average, optional pause-file status, and GPU inventory in one SSH call."""
    argv = _remote_argv(
        "probe",
        {
            "lock": lock,
            "deny_gpus": profile.deny_gpus,
            "vendor": vendor,
            "pause_file": pause_file,
            "include_gpus": include_gpus,
            "allow_no_gpu": allow_no_gpu,
        },
    )
    result = ssh.run_remote_capture(profile, argv, cwd="/")
    raise_for_remote(
        profile,
        result,
        "python3 (the rcc host probe)",
        default=f"host probe failed on {profile.host}",
    )
    try:
        return json.loads(result.stdout)
    except ValueError as exc:
        raise RemoteError(f"invalid probe payload received from {profile.host}") from exc
