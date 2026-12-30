"""Stateless reconciliation loop coordinating GitHub jobs, idle checks, and executors."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable

from rcc.ci.backend import RccBackend
from rcc.ci.config import AppConfig, TargetConfig
from rcc.ci.executors import ExecutionContext, Executor, build_executor
from rcc.ci.github import JobSource
from rcc.ci.idle import IdleGateTracker, evaluate_idle
from rcc.ci.models import ExecutionResult, HostSnapshot, IdleDecision, QueuedJob, ReconcileSummary

log = logging.getLogger(__name__)


class Scheduler:
    """Stateless CI controller: no DB, no remote daemon, all truth lives in GitHub & hosts."""

    def __init__(
        self,
        config: AppConfig,
        github: JobSource,
        backend: RccBackend,
        *,
        executors: dict[str, Executor] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.github = github
        self.backend = backend
        self._clock = clock
        self._idle_tracker = IdleGateTracker()
        self._active_tasks: dict[str, dict[int, asyncio.Task[ExecutionResult]]] = {
            name: {} for name in config.targets
        }
        self._in_flight_jobs: set[int] = set()
        self._probe_sem = asyncio.Semaphore(config.controller.max_concurrent_probes)
        self._executors: dict[str, Executor] = {}
        if executors is not None:
            self._executors = dict(executors)
        else:
            for target in config.targets.values():
                if target.executor not in self._executors:
                    self._executors[target.executor] = build_executor(
                        target.executor, backend=backend, github=github
                    )

    def _reap_finished(self) -> None:
        for target_name, tasks in self._active_tasks.items():
            done_ids = [job_id for job_id, task in tasks.items() if task.done()]
            for job_id in done_ids:
                task = tasks.pop(job_id)
                self._in_flight_jobs.discard(job_id)
                try:
                    result = task.result()
                    log.info(
                        "Target %s job %s finished: outcome=%s exit=%s detail=%s",
                        target_name,
                        job_id,
                        result.outcome,
                        result.exit_code,
                        result.detail,
                    )
                except asyncio.CancelledError:
                    log.info("Target %s job %s cancelled", target_name, job_id)
                except Exception:
                    log.exception("Target %s job %s crashed", target_name, job_id)

    def _group_jobs_by_target(self, jobs: list[QueuedJob]) -> dict[str, list[QueuedJob]]:
        grouped: dict[str, list[QueuedJob]] = {name: [] for name in self.config.targets}
        for job in jobs:
            if job.id in self._in_flight_jobs:
                continue
            for name, target in self.config.targets.items():
                if target.matches_job(job):
                    grouped[name].append(job)
        return grouped

    async def _bounded_probe(self, target: TargetConfig) -> HostSnapshot:
        async with self._probe_sem:
            return await self.backend.probe_host(target)

    def _detect_vendor(self, target: TargetConfig, snapshot: HostSnapshot) -> str:
        if target.gpu_vendor != "auto":
            return target.gpu_vendor
        for gpu_row in snapshot.gpus:
            if gpu_row.vendor:
                return gpu_row.vendor
        return "auto"

    async def _dispatch(
        self,
        target: TargetConfig,
        job: QueuedJob,
        decision: IdleDecision,
        snapshot: HostSnapshot,
    ) -> None:
        executor = self._executors[target.executor]
        ctx = ExecutionContext(
            job=job,
            target=target,
            selected_gpus=decision.selected_gpu_indices,
            gpu_vendor=self._detect_vendor(target, snapshot),
            runner_version=self.config.controller.runner_version,
        )
        self._in_flight_jobs.add(job.id)
        task = asyncio.create_task(executor.execute(ctx), name=f"rcc-ci-{target.name}-{job.id}")
        self._active_tasks[target.name][job.id] = task
        log.info(
            "Dispatched job %s (%s) to target %s (gpus=%s, executor=%s)",
            job.id,
            job.name,
            target.name,
            ",".join(map(str, ctx.selected_gpus)) or "none",
            executor.name,
        )

    async def reconcile_once(self, *, dry_run: bool = False) -> ReconcileSummary:
        self._reap_finished()
        queued = await self.github.list_queued_jobs()
        grouped = self._group_jobs_by_target(queued)

        matched_targets: list[str] = []
        probed_targets: dict[str, IdleDecision] = {}
        dispatched: dict[str, int] = {}
        skipped_busy: list[str] = []
        probe_candidates: list[TargetConfig] = []
        now = self._clock()

        for name, target in self.config.targets.items():
            if not grouped[name]:
                self._idle_tracker.reset(name)
                continue
            matched_targets.append(name)
            if len(self._active_tasks[name]) >= target.max_concurrent:
                skipped_busy.append(name)
                continue
            if self._idle_tracker.should_probe(target, now):
                probe_candidates.append(target)

        if probe_candidates:
            snapshots = await asyncio.gather(
                *(self._bounded_probe(target) for target in probe_candidates)
            )
            ready_targets: list[tuple[TargetConfig, HostSnapshot, IdleDecision]] = []
            for target, snapshot in zip(probe_candidates, snapshots, strict=True):
                decision = evaluate_idle(target, snapshot)
                probed_targets[target.name] = decision
                ready = self._idle_tracker.record(target, decision, now)
                st = self._idle_tracker.state(target.name)
                log.info(
                    "Probe %s: idle=%s (%d/%d) reason=%s",
                    target.name,
                    decision.idle,
                    st.consecutive_idle,
                    target.idle.consecutive_checks,
                    decision.reason,
                )
                if ready and not dry_run:
                    ready_targets.append((target, snapshot, decision))

            ready_targets.sort(
                key=lambda item: (
                    len(self._active_tasks[item[0].name]),
                    item[1].load.load_per_cpu if item[1].load is not None else 0.0,
                    item[0].name,
                )
            )
            for target, snapshot, decision in ready_targets:
                for candidate_job in grouped[target.name]:
                    if candidate_job.id in self._in_flight_jobs:
                        continue
                    if not await self.github.is_job_still_queued(candidate_job):
                        log.info("Skipping job %s: no longer queued on GitHub", candidate_job.id)
                        continue
                    self._idle_tracker.reset(target.name)
                    await self._dispatch(target, candidate_job, decision, snapshot)
                    dispatched[target.name] = candidate_job.id
                    break

        return ReconcileSummary(
            queued_jobs=len(queued),
            matched_targets=tuple(matched_targets),
            probed_targets=probed_targets,
            dispatched=dispatched,
            skipped_busy_targets=tuple(skipped_busy),
            active_counts={name: len(tasks) for name, tasks in self._active_tasks.items()},
        )

    async def shutdown(self) -> None:
        all_tasks = [
            task
            for tasks in self._active_tasks.values()
            for task in tasks.values()
            if not task.done()
        ]
        for task in all_tasks:
            task.cancel()
        if all_tasks:
            with contextlib.suppress(Exception):
                await asyncio.gather(*all_tasks, return_exceptions=True)

    async def run_forever(
        self,
        stop_event: asyncio.Event | None = None,
        *,
        dry_run: bool = False,
    ) -> None:
        stopper = stop_event or asyncio.Event()
        try:
            while not stopper.is_set():
                try:
                    await self.reconcile_once(dry_run=dry_run)
                except Exception:
                    log.exception("Reconcile cycle failed; will retry after poll interval")
                try:
                    await asyncio.wait_for(
                        stopper.wait(),
                        timeout=self.config.controller.poll_interval_sec,
                    )
                except TimeoutError:
                    continue
        finally:
            await self.shutdown()
