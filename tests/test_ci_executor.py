from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

from rcc import _remote_gpu, gpu
from rcc.ci.backend import RccCommandResult
from rcc.ci.config import TargetConfig
from rcc.ci.executors import EXIT_HOST_BUSY, EphemeralJitRunnerExecutor, ExecutionContext
from rcc.ci.models import JitRunnerConfig, QueuedJob
from rcc.config import Profile


class _FakeGitHub:
    def __init__(self) -> None:
        self.deleted: list[JitRunnerConfig] = []

    async def list_queued_jobs(self):
        return []

    async def is_job_still_queued(self, job):
        return True

    async def generate_jit_config(self, job, *, runner_name, labels, work_folder):
        return JitRunnerConfig(
            runner_id=900,
            runner_name=runner_name,
            encoded_jit_config="SUPER_SECRET_JIT_TOKEN",
            scope="repo",
            repo=job.repo,
        )

    async def delete_runner(self, jit):
        self.deleted.append(jit)


class _FakeBackend:
    def __init__(self, result: RccCommandResult | Exception) -> None:
        self.result = result
        self.calls: list[dict] = []

    async def run_ephemeral(self, target, argv, **kwargs):
        self.calls.append({"target": target.name, "argv": argv, "kwargs": kwargs})
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _ctx() -> ExecutionContext:
    return ExecutionContext(
        job=QueuedJob(
            id=42, run_id=4, repo="org/repo", name="test", labels=("self-hosted", "rocm")
        ),
        target=TargetConfig(name="sgs-amd-01", rcc_profile="sgs-amd-01", labels=("rocm",)),
        selected_gpus=(0,),
        gpu_vendor="amd",
        runner_version="2.323.0",
    )


def test_ephemeral_jit_passes_token_only_via_stdin():
    gh = _FakeGitHub()
    backend = _FakeBackend(RccCommandResult(0, "", ""))
    exe = EphemeralJitRunnerExecutor(backend=backend, github=gh)  # type: ignore[arg-type]
    res = asyncio.run(exe.execute(_ctx()))
    assert res.outcome == "completed" and res.exit_code == 0
    assert gh.deleted == []
    call = backend.calls[0]
    assert call["kwargs"]["stdin_data"] == b"SUPER_SECRET_JIT_TOKEN\n"
    assert "SUPER_SECRET_JIT_TOKEN" not in " ".join(call["argv"])


def test_ephemeral_jit_cleans_up_on_busy_and_timeout():
    gh = _FakeGitHub()
    busy_backend = _FakeBackend(RccCommandResult(EXIT_HOST_BUSY, "", "target lock is already held"))
    res = asyncio.run(EphemeralJitRunnerExecutor(busy_backend, gh).execute(_ctx()))  # type: ignore[arg-type]
    assert res.outcome == "aborted_busy" and res.exit_code == EXIT_HOST_BUSY
    assert len(gh.deleted) == 1

    gh2 = _FakeGitHub()
    to_backend = _FakeBackend(TimeoutError("timed out"))
    res2 = asyncio.run(EphemeralJitRunnerExecutor(to_backend, gh2).execute(_ctx()))  # type: ignore[arg-type]
    assert res2.outcome == "timeout" and res2.exit_code == 124
    assert len(gh2.deleted) == 1


def test_remote_gpu_fail_if_busy_cpu_only_lock_and_stdin(tmp_path: Path):
    lock = str(tmp_path / "cpu-ci.lock")
    ready = tmp_path / "ready"
    done = tmp_path / "done"
    child = (
        "import pathlib, sys, time\n"
        f"pathlib.Path({str(ready)!r}).write_text(sys.stdin.readline().strip())\n"
        f"while not pathlib.Path({str(done)!r}).exists():\n"
        "    time.sleep(0.02)\n"
    )
    cmd = gpu.run_argv(
        Profile("h", str(tmp_path)),
        [sys.executable, "-c", child],
        script=None,
        work_dir=str(tmp_path),
        docker=None,
        tty=False,
        session="ci-cpu",
        indices=[],
        lock=lock,
        idle_checks=0,
        idle_interval=0.1,
        idle_memory_mib=0,
        fail_if_busy=True,
        pass_stdin=True,
    )
    holder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        assert holder.stdin is not None
        holder.stdin.write(b"stdin-secret\n")
        holder.stdin.flush()
        holder.stdin.close()
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.read_text() == "stdin-secret"

        competing_cmd = gpu.run_argv(
            Profile("h", str(tmp_path)),
            ["true"],
            script=None,
            work_dir=str(tmp_path),
            docker=None,
            tty=False,
            session="ci-cpu-2",
            indices=[],
            lock=lock,
            idle_checks=0,
            idle_interval=0.1,
            idle_memory_mib=0,
            fail_if_busy=True,
        )
        competing = subprocess.run(competing_cmd, capture_output=True, text=True, timeout=5)
        assert competing.returncode == EXIT_HOST_BUSY
    finally:
        done.touch()
        assert holder.wait(timeout=5) == 0


def test_docker_rewrite_adds_interactive_for_pass_stdin():
    rewritten = _remote_gpu._rewrite_docker_command(
        ["docker", "create", "--rm", "img", "bash"], [], pass_stdin=True
    )
    assert rewritten[:3] == ["docker", "create", "-i"]


def test_remote_gpu_fail_if_busy_exits_75_on_high_load(tmp_path: Path):
    cmd = gpu.run_argv(
        Profile("h", str(tmp_path)),
        ["true"],
        script=None,
        work_dir=str(tmp_path),
        docker=None,
        tty=False,
        session="ci-load",
        indices=[],
        lock=str(tmp_path / "load.lock"),
        idle_checks=0,
        idle_interval=0.1,
        idle_memory_mib=0,
        idle_max_load=0.0,
        fail_if_busy=True,
    )
    # Any live host has load_1m > 0.0; verify directly with _host_idle patched too.
    busy_load = {"load_1m": 5.0, "load_per_cpu": 0.5, "pause_file_present": False}
    with patch("rcc._remote_gpu._load_info", return_value=busy_load):
        assert _remote_gpu._run(json.loads(cmd[-1])) == EXIT_HOST_BUSY
