"""CLI commands for ``rcc ci``: stateless GitHub Actions runner orchestration."""

from __future__ import annotations

import asyncio
import json
import logging
import signal
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from rcc.ci.backend import RccBackend
from rcc.ci.config import AppConfig, load_config
from rcc.ci.github import GitHubActionsClient, GitHubError
from rcc.ci.idle import evaluate_idle
from rcc.ci.scheduler import Scheduler

ConfigOpt = Annotated[
    Path,
    typer.Option("-c", "--config", help="Path to rcc ci TOML config."),
]
RequireDockerOpt = Annotated[
    bool,
    typer.Option(
        "--require-docker",
        help="Require every CI target to execute jobs inside a Docker image.",
    ),
]
_DEFAULT_CONFIG = Path("rcc-ci.toml")


def _load(config_path: Path) -> AppConfig:
    return load_config(config_path)


def validate(
    config: ConfigOpt = _DEFAULT_CONFIG,
    require_docker: RequireDockerOpt = False,
) -> None:
    """Validate an rcc ci TOML configuration file."""
    cfg = _load(config)
    enforce_docker = cfg.controller.require_docker or require_docker
    RccBackend(require_docker=enforce_docker).validate_config(cfg, require_docker=enforce_docker)
    typer.echo(f"Config OK: {config}")
    typer.echo(f"  repos:   {', '.join(cfg.github.repos)}")
    typer.echo(f"  targets: {', '.join(cfg.targets)}")
    if enforce_docker:
        typer.echo("  require_docker: true")


def probe(
    target_name: str | None = typer.Argument(None, help="Target name (default: all targets)."),
    config: ConfigOpt = _DEFAULT_CONFIG,
    json_output: bool = typer.Option(False, "--json", help="Emit probe results as JSON."),
) -> None:
    """Probe target host(s) via rcc and evaluate idle policy (GPU + CPU load)."""
    cfg = _load(config)
    if target_name is not None:
        if target_name not in cfg.targets:
            raise typer.BadParameter(f"unknown target {target_name!r}")
        selected = {target_name: cfg.targets[target_name]}
    else:
        selected = cfg.targets

    backend = RccBackend()

    async def _run() -> list[tuple[str, dict]]:
        snapshots = await asyncio.gather(*(backend.probe_host(t) for t in selected.values()))
        return [
            (
                t.name,
                {
                    "target": t.name,
                    "snapshot": asdict(snap),
                    "decision": asdict(evaluate_idle(t, snap)),
                },
            )
            for t, snap in zip(selected.values(), snapshots, strict=True)
        ]

    results = asyncio.run(_run())
    if json_output:
        typer.echo(json.dumps([payload for _, payload in results], indent=2))
        return

    table = Table(title="rcc ci target probes")
    table.add_column("TARGET", style="bold")
    table.add_column("REACHABLE")
    table.add_column("VENDOR")
    table.add_column("GPUS (BUSY/TOTAL)")
    table.add_column("LOAD1 / PER-CPU")
    table.add_column("IDLE")
    table.add_column("REASON")
    for name, payload in results:
        snap = payload["snapshot"]
        dec = payload["decision"]
        gpus = snap["gpus"]
        vendor = gpus[0]["vendor"] if gpus else selected[name].gpu_vendor
        busy_gpus = sum(
            1
            for row in gpus
            if row["locked"]
            or row["compute_pids"]
            or (
                row["memory_used_mib"] is not None
                and row["memory_used_mib"] > selected[name].idle.max_gpu_memory_mib
            )
        )
        gpu_col = f"{busy_gpus}/{len(gpus)}" if gpus else "-"
        load = snap["load"]
        if load is not None:
            per_cpu = load["load_1m"] / max(load["cpu_count"], 1)
            load_col = f"{load['load_1m']:.2f} ({per_cpu:.2f}/c)"
        else:
            load_col = "-"
        table.add_row(
            name,
            "yes" if snap["reachable"] else "no",
            vendor,
            gpu_col,
            load_col,
            "[green]yes[/green]" if dec["idle"] else "[yellow]no[/yellow]",
            dec["reason"],
        )
    Console().print(table)


def check_github(
    config: ConfigOpt = _DEFAULT_CONFIG,
    json_output: bool = typer.Option(False, "--json", help="Emit queued jobs as JSON."),
) -> None:
    """Poll GitHub once and show queued jobs and which targets match them."""
    cfg = _load(config)

    async def _run() -> list[dict]:
        gh = GitHubActionsClient(cfg.github)
        jobs = await gh.list_queued_jobs()
        return [
            {
                "id": job.id,
                "run_id": job.run_id,
                "repo": job.repo,
                "name": job.name,
                "labels": list(job.labels),
                "matched_targets": [
                    name for name, target in cfg.targets.items() if target.matches_job(job)
                ],
                "html_url": job.html_url,
            }
            for job in jobs
        ]

    try:
        rows = asyncio.run(_run())
    except GitHubError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(rows, indent=2))
        return
    if not rows:
        typer.echo("No queued GitHub Actions jobs found.")
        return

    table = Table(title="Queued GitHub Actions jobs")
    table.add_column("JOB ID")
    table.add_column("REPO")
    table.add_column("NAME")
    table.add_column("LABELS")
    table.add_column("MATCHED TARGETS")
    for row in rows:
        table.add_row(
            str(row["id"]),
            row["repo"],
            row["name"],
            ", ".join(row["labels"]),
            ", ".join(row["matched_targets"]) or "-",
        )
    Console().print(table)


def run(
    config: ConfigOpt = _DEFAULT_CONFIG,
    once: bool = typer.Option(False, "--once", help="Run a single reconcile tick and exit."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Poll and probe normally without launching runners."
    ),
    require_docker: RequireDockerOpt = False,
    verbose: bool = typer.Option(False, "-v", "--verbose", help="Enable debug logging."),
) -> None:
    """Run the stateless CI reconciliation loop."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = _load(config)
    enforce_docker = cfg.controller.require_docker or require_docker
    backend = RccBackend(require_docker=enforce_docker)
    backend.validate_config(cfg, require_docker=enforce_docker)

    async def _run() -> None:
        gh = GitHubActionsClient(cfg.github)
        scheduler = Scheduler(cfg, gh, backend)
        if once:
            summary = await scheduler.reconcile_once(dry_run=dry_run)
            typer.echo(
                json.dumps(
                    {
                        "queued_jobs": summary.queued_jobs,
                        "matched_targets": list(summary.matched_targets),
                        "probed_targets": {k: asdict(v) for k, v in summary.probed_targets.items()},
                        "dispatched": summary.dispatched,
                        "skipped_busy_targets": list(summary.skipped_busy_targets),
                    },
                    indent=2,
                )
            )
            return

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                pass
        await scheduler.run_forever(stop_event=stop_event, dry_run=dry_run)

    try:
        asyncio.run(_run())
    except GitHubError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
