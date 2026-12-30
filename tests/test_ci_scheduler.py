from __future__ import annotations

import asyncio

from rcc.ci.config import AppConfig, ControllerConfig, GitHubConfig, IdlePolicy, TargetConfig
from rcc.ci.executors.base import ExecutionContext, Executor
from rcc.ci.models import ExecutionResult, GpuState, HostLoad, HostSnapshot, QueuedJob
from rcc.ci.scheduler import Scheduler


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _FakeGitHub:
    def __init__(self, jobs: list[QueuedJob]) -> None:
        self.jobs = jobs

    async def list_queued_jobs(self):
        return list(self.jobs)

    async def is_job_still_queued(self, job):
        return True

    async def generate_jit_config(self, job, *, runner_name, labels, work_folder):
        raise AssertionError("unused")

    async def delete_runner(self, jit):
        raise AssertionError("unused")


class _PoolBackend:
    def __init__(self, state: dict[str, tuple[bool, float]]) -> None:
        self.state = state
        self.probe_calls: list[str] = []

    async def probe_host(self, target: TargetConfig) -> HostSnapshot:
        self.probe_calls.append(target.name)
        idle, load1 = self.state[target.name]
        return HostSnapshot(
            target=target.name,
            reachable=True,
            gpus=(
                GpuState(
                    index=0,
                    uuid="amd-0",
                    memory_used_mib=0 if idle else 4096,
                    compute_pids=() if idle else (99,),
                    vendor="amd",
                ),
            ),
            load=HostLoad(load_1m=load1, load_5m=load1, load_15m=load1, cpu_count=64),
        )


class _BlockingExecutor(Executor):
    name = "ephemeral-jit"

    def __init__(self) -> None:
        self.started: list[ExecutionContext] = []
        self.release = asyncio.Event()

    async def execute(self, ctx: ExecutionContext) -> ExecutionResult:
        self.started.append(ctx)
        await self.release.wait()
        return ExecutionResult(outcome="completed", exit_code=0, runner_name="r")


def _pool_config(*, consecutive_checks: int = 1) -> AppConfig:
    names = ("sgs-amd-01", "sgs-amd-02", "sgs-amd-03", "sgs-amd-04")
    return AppConfig(
        controller=ControllerConfig(poll_interval_sec=1.0),
        github=GitHubConfig(repos=("org/repo",)),
        targets={
            n: TargetConfig(
                name=n,
                pool="sgs-amd",
                rcc_profile=n,
                labels=("rocm", "sgs-amd", n),
                gpu_vendor="amd",
                max_concurrent=1,
                idle=IdlePolicy(consecutive_checks=consecutive_checks, check_interval_sec=60.0),
            )
            for n in names
        },
    )


def test_scheduler_skips_probes_when_queue_empty():
    async def _run():
        backend = _PoolBackend({"sgs-amd-01": (True, 0.1)})
        sched = Scheduler(
            _pool_config(),
            _FakeGitHub([]),
            backend,  # type: ignore[arg-type]
            executors={"ephemeral-jit": _BlockingExecutor()},
            clock=_FakeClock(),
        )
        summary = await sched.reconcile_once()
        assert summary.queued_jobs == 0 and backend.probe_calls == []

    asyncio.run(_run())


def test_scheduler_load_balances_four_node_pool():
    state = {
        "sgs-amd-01": (False, 0.1),
        "sgs-amd-02": (True, 8.0),
        "sgs-amd-03": (True, 0.5),
        "sgs-amd-04": (True, 2.0),
    }

    async def _run():
        jobs = [
            QueuedJob(
                id=1, run_id=1, repo="org/repo", name="j1", labels=("self-hosted", "sgs-amd")
            ),
            QueuedJob(
                id=2, run_id=1, repo="org/repo", name="j2", labels=("self-hosted", "sgs-amd")
            ),
        ]
        backend = _PoolBackend(state)
        exe = _BlockingExecutor()
        sched = Scheduler(
            _pool_config(consecutive_checks=1),
            _FakeGitHub(jobs),
            backend,  # type: ignore[arg-type]
            executors={"ephemeral-jit": exe},
            clock=_FakeClock(),
        )
        summary = await sched.reconcile_once()
        assert summary.dispatched == {"sgs-amd-03": 1, "sgs-amd-04": 2}
        exe.release.set()
        await asyncio.sleep(0.01)
        await sched.shutdown()

    asyncio.run(_run())


def test_scheduler_consecutive_gate_and_pinned_node():
    async def _run():
        clock = _FakeClock()
        job = QueuedJob(
            id=5, run_id=1, repo="org/repo", name="pin", labels=("self-hosted", "sgs-amd-03")
        )
        backend = _PoolBackend({"sgs-amd-03": (True, 0.2)})
        exe = _BlockingExecutor()
        sched = Scheduler(
            _pool_config(consecutive_checks=2),
            _FakeGitHub([job]),
            backend,  # type: ignore[arg-type]
            executors={"ephemeral-jit": exe},
            clock=clock,
        )
        assert (await sched.reconcile_once()).dispatched == {}
        assert backend.probe_calls == ["sgs-amd-03"]

        clock.now += 60.0
        assert (await sched.reconcile_once()).dispatched == {"sgs-amd-03": 5}
        await asyncio.sleep(0)
        assert len(exe.started) == 1

        # In-flight job must not be double-dispatched on subsequent ticks.
        clock.now += 120.0
        assert (await sched.reconcile_once()).dispatched == {}
        assert len(backend.probe_calls) == 2

        exe.release.set()
        await asyncio.sleep(0.01)
        await sched.shutdown()

    asyncio.run(_run())
