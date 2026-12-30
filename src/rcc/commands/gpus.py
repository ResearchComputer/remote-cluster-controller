from __future__ import annotations

import json

import typer

from rcc import gpu
from rcc.config import validate_gpu_lock
from rcc.context import HostOpt, ProfileOpt, RemoteDirOpt, resolve_profile_cli
from rcc.errors import UsageError


def gpus(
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
    json_output: bool = typer.Option(False, "--json", help="Emit GPU state and ownership as JSON."),
    login_node: bool = typer.Option(
        False,
        "--login-node",
        help="On a Slurm profile (queue_backend = 'slurm'), explicitly inspect the SSH login "
        "host's GPUs instead of refusing.",
    ),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Show the host's GPUs (NVIDIA or AMD/ROCm), compute processes and active GPU claims."""
    if vendor not in gpu.VALID_VENDORS:
        raise typer.BadParameter(f"--vendor must be one of {', '.join(gpu.VALID_VENDORS)}")
    resolved = resolve_profile_cli(profile, host, remote_dir, require_remote_dir=False)
    if resolved.queue_backend == "slurm" and not login_node:
        raise UsageError(
            f"profile targets a Slurm cluster (queue_backend = 'slurm'): 'rcc gpus' only "
            f"inspects the SSH login host ({resolved.host}), whereas compute GPUs are only "
            "visible inside a Slurm allocation. Use 'rcc job partitions' or 'rcc ps' for "
            "cluster state, or pass --login-node to inspect the login host anyway."
        )
    lock = gpu_lock if gpu_lock is not None else resolved.gpu_lock or gpu.DEFAULT_LOCK
    try:
        validate_gpu_lock(lock)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    rows = gpu.list_gpus(resolved, lock, vendor=vendor)
    if resolved.queue_backend == "slurm" and login_node:
        typer.echo(
            f"note: showing login host {resolved.host} only (queue_backend = 'slurm'); "
            "compute GPUs are only visible inside a Slurm allocation.",
            err=True,
        )
    if json_output:
        typer.echo(json.dumps(rows, indent=2))
        return
    if not rows:
        typer.echo("No GPUs found.")
        return
    typer.echo(
        f"{'GPU':<5} {'VENDOR':<8} {'MEM (MiB)':<10} {'STATE':<8} {'OWNER':<12} {'SESSION':<20} "
        f"{'CONTAINER':<12} {'IMAGE':<22} {'STARTED':<25} COMPUTE PIDS"
    )
    for row in rows:
        claim = row["claim"] or {}
        state = "locked" if row["locked"] else "busy" if row["compute_pids"] else "free"
        memory = row["memory_used_mib"]
        owner = claim.get("owner") or ("unknown" if row["locked"] else "-")
        row_vendor = row.get("vendor") or "nvidia"
        typer.echo(
            f"{row['index']:<5} {row_vendor:<8} {str(memory) if memory is not None else '-':<10} "
            f"{state:<8} {owner:<12} {claim.get('session') or '-':<20} "
            f"{(claim.get('container') or '-')[:12]:<12} {claim.get('image') or '-':<22} "
            f"{claim.get('started_at') or '-':<25} "
            f"{','.join(map(str, row['compute_pids'])) or '-'}"
            + (" (reserved)" if row["denied"] else "")
        )
