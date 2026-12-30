"""Direct internal adapter from ``rcc.ci`` to ``rcc.config``, ``rcc.gpu``, and ``rcc.ssh``."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from dataclasses import dataclass
from pathlib import Path

from rcc import gpu, ssh
from rcc.ci.config import TargetConfig
from rcc.ci.models import GpuState, HostLoad, HostSnapshot
from rcc.config import DockerSpec, Profile, resolve_profile


@dataclass(frozen=True)
class RccCommandResult:
    returncode: int
    stdout: str
    stderr: str


class RccBackend:
    """Runs single-round-trip host probes and ephemeral locked commands via ``rcc`` internals."""

    def __init__(self, start_dir: Path | None = None) -> None:
        self.start_dir = start_dir or Path.cwd()

    def resolve_target_profile(self, target: TargetConfig) -> Profile:
        if target.rcc_profile:
            profile = resolve_profile(
                self.start_dir,
                profile_name=target.rcc_profile,
                host_override=target.host,
                remote_dir_override=target.remote_dir,
                require_remote_dir=False,
            )
        else:
            assert target.host is not None
            profile = Profile(
                host=target.host,
                remote_dir=target.remote_dir or "/",
            )
        updates: dict = {}
        if target.gpu_lock is not None:
            updates["gpu_lock"] = target.gpu_lock
        if target.deny_gpus:
            updates["deny_gpus"] = target.deny_gpus
        if target.docker_image:
            base = profile.docker or DockerSpec()
            updates["docker"] = dataclasses.replace(base, image=target.docker_image, container=None)
        if updates:
            profile = dataclasses.replace(profile, **updates)
        return profile

    async def probe_host(self, target: TargetConfig) -> HostSnapshot:
        try:
            profile = self.resolve_target_profile(target)
            lock = profile.gpu_lock or target.effective_gpu_lock
            include_gpus = target.gpu_vendor != "none" and target.gpus.lower() != "none"
            payload = await asyncio.to_thread(
                gpu.probe_host,
                profile,
                lock=lock,
                vendor=target.gpu_vendor if include_gpus else "auto",
                pause_file=target.idle.pause_file,
                include_gpus=include_gpus,
                allow_no_gpu=True,
            )
            load = HostLoad(
                load_1m=float(payload["load_1m"]),
                load_5m=float(payload["load_5m"]),
                load_15m=float(payload["load_15m"]),
                cpu_count=int(payload["cpu_count"]),
                pause_file_present=bool(payload.get("pause_file_present", False)),
            )
            default_vendor = "nvidia" if target.gpu_vendor == "auto" else target.gpu_vendor
            gpus = tuple(
                GpuState(
                    index=int(row["index"]),
                    uuid=str(row.get("uuid") or f"{default_vendor}-{row['index']}"),
                    memory_used_mib=(
                        int(row["memory_used_mib"])
                        if row.get("memory_used_mib") is not None
                        else None
                    ),
                    compute_pids=tuple(int(pid) for pid in (row.get("compute_pids") or ())),
                    locked=bool(row.get("locked", False)),
                    denied=bool(row.get("denied", False)),
                    vendor=str(row.get("vendor") or default_vendor),
                    claim=row.get("claim") if isinstance(row.get("claim"), dict) else None,
                )
                for row in (payload.get("gpus") or ())
            )
            return HostSnapshot(target=target.name, reachable=True, gpus=gpus, load=load)
        except Exception as exc:
            return HostSnapshot(target=target.name, reachable=False, error=str(exc))

    def build_ephemeral_ssh_args(
        self,
        target: TargetConfig,
        argv: list[str],
        *,
        selected_gpus: tuple[int, ...],
        gpu_vendor: str,
        session: str,
        pass_stdin: bool,
    ) -> list[str]:
        profile = self.resolve_target_profile(target)
        docker_target: DockerSpec | None = None
        if target.docker or target.docker_image:
            base = profile.docker or DockerSpec()
            devices = gpu.docker_devices(list(selected_gpus)) if selected_gpus else None
            docker_target = dataclasses.replace(base, gpus=devices)
        lock = (
            profile.gpu_lock
            or target.gpu_lock
            or (gpu.DEFAULT_LOCK if selected_gpus else f"/tmp/rcc-ci-{target.name}.lock")
        )
        remote_argv = gpu.run_argv(
            profile,
            argv,
            script=None,
            work_dir=profile.remote_dir or "/",
            docker=docker_target,
            tty=False,
            session=session,
            indices=list(selected_gpus),
            lock=lock,
            idle_checks=0,
            idle_interval=1.0,
            idle_memory_mib=target.idle.max_gpu_memory_mib,
            deny_gpus=profile.deny_gpus,
            gpu_vendor=gpu_vendor,
            idle_max_load=target.idle.max_load_avg_1m,
            idle_max_load_per_cpu=target.idle.max_load_per_cpu,
            pause_file=target.idle.pause_file,
            fail_if_busy=True,
            pass_stdin=pass_stdin,
        )
        ssh._ensure_control_dir(profile)
        remote_cmd = ssh.build_remote_command("/", remote_argv, env=profile.env or None)
        return [*ssh.build_ssh_args(profile, mode="run", tty=False), ssh._bash_lc_arg(remote_cmd)]

    async def run_ephemeral(
        self,
        target: TargetConfig,
        argv: list[str],
        *,
        selected_gpus: tuple[int, ...] = (),
        gpu_vendor: str = "auto",
        session: str,
        stdin_data: bytes | None = None,
        timeout: float | None = None,
    ) -> RccCommandResult:
        full_args = self.build_ephemeral_ssh_args(
            target,
            argv,
            selected_gpus=selected_gpus,
            gpu_vendor=gpu_vendor,
            session=session,
            pass_stdin=stdin_data is not None,
        )
        proc = await asyncio.create_subprocess_exec(
            *full_args,
            stdin=asyncio.subprocess.PIPE if stdin_data is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=stdin_data),
                timeout=timeout,
            )
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
            raise
        return RccCommandResult(
            returncode=proc.returncode if proc.returncode is not None else 1,
            stdout=stdout_b.decode("utf-8", "replace"),
            stderr=stderr_b.decode("utf-8", "replace"),
        )
