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


def _extract_remote_gpu_options(ssh_args: list[str]) -> dict:
    import shlex

    # ssh_args[-1] is: bash -lc '<remote_cmd>'
    bash_cmd = shlex.split(ssh_args[-1])[2]
    tokens = shlex.split(bash_cmd)
    # Find the JSON payload argument passed after "run" in python3 -c <src> run <json>
    for idx in range(len(tokens) - 1, -1, -1):
        try:
            data = json.loads(tokens[idx])
        except ValueError:
            continue
        if isinstance(data, dict) and "command" in data:
            return data
    raise AssertionError("could not find remote gpu options JSON in SSH args")


def test_ci_docker_no_implicit_root_mount_and_root_env(tmp_path: Path, monkeypatch):
    import pytest

    from rcc.ci.backend import RccBackend
    from rcc.ci.config import CONTAINER_RUNNER_CACHE_DIR
    from rcc.ci.executors.ephemeral_jit import build_remote_launcher_script

    monkeypatch.setenv("HOME", str(tmp_path))
    backend = RccBackend(start_dir=tmp_path, require_docker=True)

    # Host-only target with docker_image: NO implicit host '/' mount, RUNNER_ALLOW_RUNASROOT=1 set.
    target = TargetConfig(name="ci1", host="ci1.example.com", docker_image="rocm/pytorch:latest")
    ssh_args = backend.build_ephemeral_ssh_args(
        target,
        ["bash", "-lc", "echo hi"],
        selected_gpus=(0,),
        gpu_vendor="amd",
        session="ci-1",
        pass_stdin=True,
    )
    opts = _extract_remote_gpu_options(ssh_args)
    cmd = opts["command"]
    assert cmd[:3] == ["docker", "create", "--rm"]
    assert "--mount" not in cmd
    assert "RUNNER_ALLOW_RUNASROOT=1" in cmd
    assert opts["image"] == "rocm/pytorch:latest"

    # Explicit docker_user omits RUNNER_ALLOW_RUNASROOT and passes --user; cache dir mounts + mkdir.
    target_user = TargetConfig(
        name="ci2",
        host="ci2.example.com",
        docker_image="ubuntu:24.04",
        docker_workdir="/ci",
        docker_mounts=("/data:/data:ro",),
        docker_env={"CI_VAR": "1"},
        docker_shm_size="8g",
        docker_network="host",
        docker_args=("--ipc=host",),
        docker_user="1000:1000",
        docker_runner_cache_dir="/var/cache/rcc-ci-runner",
    )
    ssh_args2 = backend.build_ephemeral_ssh_args(
        target_user,
        ["bash", "-lc", "echo hi"],
        selected_gpus=(),
        gpu_vendor="auto",
        session="ci-2",
        pass_stdin=True,
    )
    assert "mkdir -p -- /var/cache/rcc-ci-runner;" in ssh_args2[-1]
    opts2 = _extract_remote_gpu_options(ssh_args2)
    cmd2 = opts2["command"]
    assert "--gpus" not in cmd2
    assert "--shm-size" in cmd2 and "8g" in cmd2
    assert "--network" in cmd2 and "host" in cmd2
    assert "--ipc=host" in cmd2
    assert "--user" in cmd2 and "1000:1000" in cmd2
    assert "RUNNER_ALLOW_RUNASROOT=1" not in cmd2
    assert "CI_VAR=1" in cmd2
    assert f"type=bind,src=/var/cache/rcc-ci-runner,dst={CONTAINER_RUNNER_CACHE_DIR}" in cmd2
    assert "type=bind,src=/data,dst=/data,readonly" in cmd2

    ctx = ExecutionContext(
        job=QueuedJob(id=1, run_id=1, repo="org/repo", name="j", labels=("self-hosted",)),
        target=target_user,
        selected_gpus=(),
        gpu_vendor="auto",
        runner_version="2.323.0",
    )
    script = build_remote_launcher_script(ctx, runner_name="r1")
    assert f"RUNNER_ROOT={CONTAINER_RUNNER_CACHE_DIR}" in script

    # docker_allow_root=False without docker_user omits RUNNER_ALLOW_RUNASROOT.
    target_noroot = TargetConfig(
        name="ci3", host="ci3.example.com", docker_image="ubuntu:24.04", docker_allow_root=False
    )
    opts3 = _extract_remote_gpu_options(
        backend.build_ephemeral_ssh_args(
            target_noroot,
            ["bash", "-lc", "echo hi"],
            selected_gpus=(),
            gpu_vendor="auto",
            session="ci-3",
            pass_stdin=True,
        )
    )
    assert "RUNNER_ALLOW_RUNASROOT=1" not in opts3["command"]

    # Inherit [docker].image from rcc_profile, and reject missing image or container target.
    from rcc.errors import ConfigError

    proj = tmp_path / "proj"
    (proj / ".rcc").mkdir(parents=True)
    (proj / ".rcc" / "config.toml").write_text(
        'default = "with_img"\n'
        "[profiles.with_img]\nhost = 'h1'\nremote_dir = '/r'\n"
        "[profiles.with_img.docker]\nimage = 'pytorch/pytorch:latest'\n"
        "[profiles.no_img]\nhost = 'h2'\nremote_dir = '/r'\n"
        "[profiles.with_ctr]\nhost = 'h3'\nremote_dir = '/r'\n"
        "[profiles.with_ctr.docker]\ncontainer = 'devbox'\n"
    )
    proj_backend = RccBackend(start_dir=proj, require_docker=True)
    spec = proj_backend.resolve_target_docker(TargetConfig(name="t1", rcc_profile="with_img"))
    assert spec is not None and spec.image == "pytorch/pytorch:latest"
    with pytest.raises(ConfigError, match="requires docker_image"):
        proj_backend.resolve_target_docker(TargetConfig(name="t2", rcc_profile="no_img"))
    with pytest.raises(ConfigError, match="not an existing container"):
        proj_backend.resolve_target_docker(TargetConfig(name="t3", rcc_profile="with_ctr"))
    with pytest.raises(ConfigError, match="docker = false is forbidden"):
        proj_backend.resolve_target_docker(
            TargetConfig(name="t4", rcc_profile="with_img", docker=False)
        )
