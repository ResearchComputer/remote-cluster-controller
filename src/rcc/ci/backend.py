"""Direct internal adapter from ``rcc.ci`` to ``rcc.config``, ``rcc.gpu``, and ``rcc.ssh``."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import shlex
from dataclasses import dataclass
from pathlib import Path

from rcc import gpu, ssh
from rcc.ci.config import CONTAINER_RUNNER_CACHE_DIR, AppConfig, TargetConfig
from rcc.ci.models import GpuState, HostLoad, HostSnapshot
from rcc.config import DockerMount, DockerSpec, Profile, resolve_profile
from rcc.errors import ConfigError, UsageError
from rcc.runplan import parse_docker_mount_flag, validate_managed_docker_args


@dataclass(frozen=True)
class RccCommandResult:
    returncode: int
    stdout: str
    stderr: str


class RccBackend:
    """Runs single-round-trip host probes and ephemeral locked commands via ``rcc`` internals."""

    def __init__(self, start_dir: Path | None = None, *, require_docker: bool = False) -> None:
        self.start_dir = start_dir or Path.cwd()
        self.require_docker = require_docker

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

    def resolve_target_docker(
        self,
        target: TargetConfig,
        *,
        profile: Profile | None = None,
        require_docker: bool = False,
    ) -> DockerSpec | None:
        enforce = require_docker or self.require_docker
        if enforce and target.docker is False:
            raise ConfigError(
                f"target {target.name!r}: docker = false is forbidden when require_docker is enabled"
            )
        if not target.uses_docker(require_docker=enforce):
            return None
        resolved = profile if profile is not None else self.resolve_target_profile(target)
        base = resolved.docker or DockerSpec()
        image = target.docker_image if target.docker_image is not None else base.image
        container = None if target.docker_image is not None else base.container
        if container:
            raise ConfigError(
                f"target {target.name!r}: CI Docker mode requires a Docker image, "
                f"not an existing container ({container!r})"
            )
        if not image:
            raise ConfigError(
                f"target {target.name!r}: Docker mode requires docker_image "
                "(or [docker].image in rcc_profile)"
            )
        workdir = target.docker_workdir or base.workdir
        mounts = [*base.mounts, *(parse_docker_mount_flag(m) for m in target.docker_mounts)]
        if target.docker_runner_cache_dir:
            mounts.append(
                DockerMount(
                    source=target.docker_runner_cache_dir,
                    target=CONTAINER_RUNNER_CACHE_DIR,
                    mode="rw",
                )
            )
        env = {**resolved.env, **base.env, **target.docker_env}
        args = [*base.args, *target.docker_args]
        if target.docker_user:
            if not any(a in ("-u", "--user") or a.startswith("--user=") for a in args):
                args.extend(["--user", target.docker_user])
        elif target.docker_allow_root:
            env.setdefault("RUNNER_ALLOW_RUNASROOT", "1")
        try:
            validate_managed_docker_args(args)
        except UsageError as exc:
            raise ConfigError(f"target {target.name!r}: {exc}") from exc
        shm_size = target.docker_shm_size if target.docker_shm_size is not None else base.shm_size
        network = target.docker_network if target.docker_network is not None else base.network
        return DockerSpec(
            image=image,
            container=None,
            workdir=workdir,
            mounts=mounts,
            env=env,
            gpus=None,
            shm_size=shm_size,
            network=network,
            args=args,
            rm=True,
        )

    def validate_config(self, config: AppConfig, *, require_docker: bool = False) -> None:
        enforce = require_docker or self.require_docker or config.controller.require_docker
        for target in config.targets.values():
            if enforce and target.docker is False:
                raise ConfigError(
                    f"target {target.name!r}: docker = false is forbidden when "
                    "require_docker is enabled"
                )
            if not target.uses_docker(require_docker=enforce):
                continue
            if target.docker_image is not None and target.rcc_profile is None:
                self.resolve_target_docker(target, require_docker=enforce)
            elif target.docker_image is not None and target.rcc_profile is not None:
                try:
                    profile = self.resolve_target_profile(target)
                except ConfigError:
                    profile = Profile(
                        host=target.host or target.rcc_profile,
                        remote_dir=target.remote_dir or "/",
                    )
                self.resolve_target_docker(target, profile=profile, require_docker=enforce)
            else:
                self.resolve_target_docker(target, require_docker=enforce)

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
        docker_target = self.resolve_target_docker(
            target, profile=profile, require_docker=self.require_docker
        )
        if docker_target is not None:
            devices = gpu.docker_devices(list(selected_gpus)) if selected_gpus else None
            docker_target = dataclasses.replace(docker_target, gpus=devices)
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
            mount_remote_dir=False,
        )
        ssh._ensure_control_dir(profile)
        if docker_target is not None and target.docker_runner_cache_dir:
            mkdir_cmd = f"mkdir -p -- {shlex.quote(target.docker_runner_cache_dir)}; " + " ".join(
                shlex.quote(a) for a in remote_argv
            )
            remote_cmd = ssh.build_remote_shell_command("/", mkdir_cmd, env=profile.env or None)
        else:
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
