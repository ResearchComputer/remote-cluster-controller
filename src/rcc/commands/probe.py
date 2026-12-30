from __future__ import annotations

import json

import typer

from rcc import gpu
from rcc.config import validate_gpu_lock
from rcc.context import HostOpt, ProfileOpt, RemoteDirOpt, resolve_profile_cli


def probe(
    gpu_lock: str | None = typer.Option(
        None,
        "--gpu-lock",
        metavar="PATH",
        help="Shared remote lock path; {N} expands to each GPU index, a path without "
        "{N} is a host-wide lock.",
    ),
    vendor: str = typer.Option(
        "auto",
        "--vendor",
        metavar="auto|nvidia|amd",
        help="GPU management tool to use (auto-detects nvidia-smi, amd-smi, rocm-smi).",
    ),
    pause_file: str | None = typer.Option(
        None,
        "--pause-file",
        metavar="PATH",
        help="Check whether PATH exists on the remote host.",
    ),
    no_gpus: bool = typer.Option(False, "--no-gpus", help="Skip GPU inventory."),
    json_output: bool = typer.Option(False, "--json", help="Emit probe payload as JSON."),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Report host load average, CPU count, optional pause file, and GPU state in one SSH call."""
    if vendor not in gpu.VALID_VENDORS:
        raise typer.BadParameter(f"--vendor must be one of {', '.join(gpu.VALID_VENDORS)}")
    resolved = resolve_profile_cli(profile, host, remote_dir, require_remote_dir=False)
    lock = gpu_lock if gpu_lock is not None else resolved.gpu_lock or gpu.DEFAULT_LOCK
    try:
        validate_gpu_lock(lock)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    payload = gpu.probe_host(
        resolved,
        lock=lock,
        vendor=vendor,
        pause_file=pause_file,
        include_gpus=not no_gpus,
    )
    payload["host"] = resolved.host
    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo(
        f"Host {resolved.host}: load={payload['load_1m']:.2f} "
        f"{payload['load_5m']:.2f} {payload['load_15m']:.2f} "
        f"cpus={payload['cpu_count']} ({payload['load_per_cpu']:.2f}/cpu)"
    )
    if pause_file:
        state = "present" if payload["pause_file_present"] else "absent"
        typer.echo(f"Pause file ({pause_file}): {state}")
    gpus_rows = payload.get("gpus") or []
    if not gpus_rows:
        typer.echo("GPUs: none")
        return
    busy = sum(1 for row in gpus_rows if row["locked"] or row["compute_pids"])
    typer.echo(f"GPUs: {busy}/{len(gpus_rows)} busy or locked")
