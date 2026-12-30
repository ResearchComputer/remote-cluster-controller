"""TOML configuration loading and validation for ``rcc ci``."""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rcc import gpu
from rcc.ci.models import QueuedJob
from rcc.config import validate_gpu_lock
from rcc.errors import ConfigError, UsageError
from rcc.runplan import parse_docker_mount_flag, validate_managed_docker_args

BUILTIN_LABELS = frozenset({"self-hosted", "linux", "x64", "arm64"})
VALID_ARCHS = frozenset({"x64", "arm64"})
VALID_GPU_VENDORS = frozenset({"auto", "nvidia", "amd", "none"})
CONTAINER_RUNNER_CACHE_DIR = "/opt/rcc-ci/actions-runner"


@dataclass(frozen=True)
class ControllerConfig:
    poll_interval_sec: float = 15.0
    runner_version: str = "2.323.0"
    max_concurrent_probes: int = 4
    require_docker: bool = False


@dataclass(frozen=True)
class GitHubConfig:
    token_env: str = "GITHUB_TOKEN"
    api_url: str = "https://api.github.com"
    repos: tuple[str, ...] = ()
    org: str | None = None
    runner_group_id: int = 1
    request_timeout_sec: float = 20.0


@dataclass(frozen=True)
class IdlePolicy:
    consecutive_checks: int = 3
    check_interval_sec: float = 60.0
    require_gpu_idle: bool = True
    max_gpu_memory_mib: int = 512
    require_no_gpu_procs: bool = True
    max_load_avg_1m: float | None = None
    max_load_per_cpu: float | None = 0.25
    pause_file: str | None = "/tmp/rcc-ci-pause"


@dataclass(frozen=True)
class TargetConfig:
    name: str
    pool: str | None = None
    rcc_profile: str | None = None
    host: str | None = None
    remote_dir: str | None = None
    labels: tuple[str, ...] = ()
    arch: str = "x64"
    auto_labels: bool = True
    require_custom_label: bool = True
    executor: str = "ephemeral-jit"
    max_concurrent: int = 1
    gpu_vendor: str = "auto"
    gpus: str = "all"
    gpu_lock: str | None = None
    deny_gpus: tuple[int, ...] = ()
    runner_dir: str = "~/.cache/rcc-ci/actions-runner"
    work_dir_base: str = "/tmp/rcc-ci-work"
    auto_install_runner: bool = True
    job_timeout_sec: int = 7200
    docker: bool | None = None
    docker_image: str | None = None
    docker_workdir: str | None = None
    docker_mounts: tuple[str, ...] = ()
    docker_env: dict[str, str] = field(default_factory=dict)
    docker_shm_size: str | None = None
    docker_network: str | None = None
    docker_args: tuple[str, ...] = ()
    docker_user: str | None = None
    docker_allow_root: bool = True
    docker_runner_cache_dir: str | None = None
    idle: IdlePolicy = field(default_factory=IdlePolicy)

    def uses_docker(self, *, require_docker: bool = False) -> bool:
        return bool(
            require_docker
            or self.docker is True
            or self.docker_image
            or self.docker_workdir
            or self.docker_mounts
            or self.docker_env
            or self.docker_shm_size
            or self.docker_network
            or self.docker_args
            or self.docker_user
            or self.docker_runner_cache_dir
        )

    @property
    def effective_gpu_lock(self) -> str:
        return self.gpu_lock or gpu.DEFAULT_LOCK

    def effective_labels(self) -> frozenset[str]:
        labels = {label.lower() for label in self.labels}
        if self.auto_labels:
            labels.update({"self-hosted", "linux", self.arch})
        return frozenset(labels)

    def custom_labels(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for label in self.labels:
            low = label.lower()
            if low in BUILTIN_LABELS or low in seen:
                continue
            seen.add(low)
            result.append(label)
        return result

    def jit_labels(self) -> list[str]:
        """Labels passed to GitHub generate-jitconfig (built-ins are added by GitHub)."""
        return self.custom_labels()

    def matches_job(self, job: QueuedJob) -> bool:
        """Return True iff this target satisfies all labels requested by ``job``."""
        if not job.labels:
            return False
        job_labels = {label.lower() for label in job.labels}
        if not job_labels.issubset(self.effective_labels()):
            return False
        custom = {label.lower() for label in self.custom_labels()}
        return not (self.require_custom_label and custom and not (job_labels & custom))


@dataclass(frozen=True)
class AppConfig:
    controller: ControllerConfig
    github: GitHubConfig
    targets: dict[str, TargetConfig]


def parse_gpu_request(raw: str) -> tuple[str, int | tuple[int, ...] | None]:
    """Validate and parse a target's ``gpus`` setting.

    Returns ``(mode, value)`` where mode is ``"all"``, ``"none"``, ``"any"``, or ``"indices"``.
    """
    text = raw.strip().lower()
    if text == "all":
        return ("all", None)
    if text == "none":
        return ("none", None)
    if text in ("any", "auto"):
        return ("any", 1)
    if text.startswith(("any:", "auto:")):
        _, _, tail = text.partition(":")
        if not tail.isdigit() or int(tail) < 1:
            raise ConfigError(f"invalid gpus value {raw!r}; expected any:N with N >= 1")
        return ("any", int(tail))
    if re.fullmatch(r"[0-9]+(?:,[0-9]+)*", text):
        indices = tuple(int(part) for part in text.split(","))
        if len(set(indices)) != len(indices):
            raise ConfigError(f"invalid gpus value {raw!r}; duplicate GPU indices")
        return ("indices", indices)
    raise ConfigError(
        f"invalid gpus value {raw!r}; expected 'all', 'none', 'any:N', or comma-separated indices"
    )


def load_config(path: Path | str) -> AppConfig:
    config_path = Path(path)
    try:
        with config_path.open("rb") as stream:
            raw = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {config_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{config_path}: malformed TOML: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"{config_path}: {exc}") from exc
    return parse_config(raw, source=str(config_path))


def parse_config(raw: dict[str, Any], *, source: str = "<config>") -> AppConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"{source}: root must be a TOML table")
    controller = _parse_controller(raw.get("controller"), source)
    github = _parse_github(raw.get("github"), source)
    targets = _parse_targets(raw.get("targets"), source, require_docker=controller.require_docker)
    return AppConfig(controller=controller, github=github, targets=targets)


def _check_unknown_keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown field(s): {', '.join(unknown)}")


def _positive_float(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ConfigError(f"{where} must be a finite positive number")
    return result


def _nonneg_float(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ConfigError(f"{where} must be a finite non-negative number")
    return result


def _positive_int(value: Any, where: str) -> int:
    if type(value) is not int or value < 1:
        raise ConfigError(f"{where} must be a positive integer")
    return value


def _nonneg_int(value: Any, where: str) -> int:
    if type(value) is not int or value < 0:
        raise ConfigError(f"{where} must be a non-negative integer")
    return value


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")
    return value


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where} must be a boolean")
    return value


def _str_list(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ConfigError(f"{where} must be an array of non-empty strings")
    return tuple(value)


def _dedup_labels(labels: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for label in labels:
        low = label.lower()
        if low in seen:
            continue
        seen.add(low)
        result.append(label)
    return tuple(result)


def _parse_docker_env(raw: Any, where: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a table")
    env: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            raise ConfigError(f"{where}: env key {key!r} must be a non-empty string")
        if isinstance(value, bool) or isinstance(value, (list, dict)):
            raise ConfigError(f"{where}: env entry {key!r} must be a string or number")
        env[key] = value if isinstance(value, str) else str(value)
    return env


def _parse_controller(raw: Any, source: str) -> ControllerConfig:
    if raw is None:
        return ControllerConfig()
    where = f"{source}: [controller]"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a table")
    _check_unknown_keys(
        raw,
        {"poll_interval_sec", "runner_version", "max_concurrent_probes", "require_docker"},
        where,
    )
    return ControllerConfig(
        poll_interval_sec=(
            _positive_float(raw["poll_interval_sec"], f"{where}.poll_interval_sec")
            if "poll_interval_sec" in raw
            else 15.0
        ),
        runner_version=(
            _nonempty_str(raw["runner_version"], f"{where}.runner_version")
            if "runner_version" in raw
            else "2.323.0"
        ),
        max_concurrent_probes=(
            _positive_int(raw["max_concurrent_probes"], f"{where}.max_concurrent_probes")
            if "max_concurrent_probes" in raw
            else 4
        ),
        require_docker=(
            _bool(raw["require_docker"], f"{where}.require_docker")
            if "require_docker" in raw
            else False
        ),
    )


def _parse_github(raw: Any, source: str) -> GitHubConfig:
    where = f"{source}: [github]"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} table is required")
    _check_unknown_keys(
        raw,
        {"token_env", "api_url", "repos", "org", "runner_group_id", "request_timeout_sec"},
        where,
    )
    repos = _str_list(raw.get("repos"), f"{where}.repos") if "repos" in raw else ()
    if not repos:
        raise ConfigError(f"{where}.repos must contain at least one 'owner/repo'")
    for repo in repos:
        parts = repo.split("/")
        if len(parts) != 2 or not all(parts):
            raise ConfigError(f"{where}.repos entry {repo!r} must be formatted as 'owner/repo'")
    org = _nonempty_str(raw["org"], f"{where}.org") if "org" in raw else None
    api_url = (
        _nonempty_str(raw["api_url"], f"{where}.api_url").rstrip("/")
        if "api_url" in raw
        else "https://api.github.com"
    )
    return GitHubConfig(
        token_env=(
            _nonempty_str(raw["token_env"], f"{where}.token_env")
            if "token_env" in raw
            else "GITHUB_TOKEN"
        ),
        api_url=api_url,
        repos=repos,
        org=org,
        runner_group_id=(
            _positive_int(raw["runner_group_id"], f"{where}.runner_group_id")
            if "runner_group_id" in raw
            else 1
        ),
        request_timeout_sec=(
            _positive_float(raw["request_timeout_sec"], f"{where}.request_timeout_sec")
            if "request_timeout_sec" in raw
            else 20.0
        ),
    )


def _parse_idle(raw: Any, where: str) -> IdlePolicy:
    if raw is None:
        return IdlePolicy()
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a table")
    _check_unknown_keys(
        raw,
        {
            "consecutive_checks",
            "check_interval_sec",
            "require_gpu_idle",
            "max_gpu_memory_mib",
            "require_no_gpu_procs",
            "max_load_avg_1m",
            "max_load_per_cpu",
            "pause_file",
        },
        where,
    )
    defaults = IdlePolicy()
    max_load_1m = (
        _nonneg_float(raw["max_load_avg_1m"], f"{where}.max_load_avg_1m")
        if "max_load_avg_1m" in raw
        else defaults.max_load_avg_1m
    )
    if "max_load_per_cpu" in raw:
        val = raw["max_load_per_cpu"]
        max_load_per_cpu = None if val == "" else _nonneg_float(val, f"{where}.max_load_per_cpu")
    else:
        max_load_per_cpu = defaults.max_load_per_cpu
    if "pause_file" in raw:
        val = raw["pause_file"]
        pause_file = (
            None if val == "" or val is False else _nonempty_str(val, f"{where}.pause_file")
        )
    else:
        pause_file = defaults.pause_file
    return IdlePolicy(
        consecutive_checks=(
            _positive_int(raw["consecutive_checks"], f"{where}.consecutive_checks")
            if "consecutive_checks" in raw
            else defaults.consecutive_checks
        ),
        check_interval_sec=(
            _positive_float(raw["check_interval_sec"], f"{where}.check_interval_sec")
            if "check_interval_sec" in raw
            else defaults.check_interval_sec
        ),
        require_gpu_idle=(
            _bool(raw["require_gpu_idle"], f"{where}.require_gpu_idle")
            if "require_gpu_idle" in raw
            else defaults.require_gpu_idle
        ),
        max_gpu_memory_mib=(
            _nonneg_int(raw["max_gpu_memory_mib"], f"{where}.max_gpu_memory_mib")
            if "max_gpu_memory_mib" in raw
            else defaults.max_gpu_memory_mib
        ),
        require_no_gpu_procs=(
            _bool(raw["require_no_gpu_procs"], f"{where}.require_no_gpu_procs")
            if "require_no_gpu_procs" in raw
            else defaults.require_no_gpu_procs
        ),
        max_load_avg_1m=max_load_1m,
        max_load_per_cpu=max_load_per_cpu,
        pause_file=pause_file,
    )


def _parse_targets(
    raw: Any, source: str, *, require_docker: bool = False
) -> dict[str, TargetConfig]:
    where = f"{source}: [targets]"
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(f"{where} must define at least one target")
    docker_opt_keys = {
        "docker_image",
        "docker_workdir",
        "docker_mounts",
        "docker_env",
        "docker_shm_size",
        "docker_network",
        "docker_args",
        "docker_user",
        "docker_allow_root",
        "docker_runner_cache_dir",
    }
    allowed_keys = {
        "rcc_profile",
        "rcc_profiles",
        "host",
        "hosts",
        "remote_dir",
        "labels",
        "arch",
        "auto_labels",
        "require_custom_label",
        "executor",
        "max_concurrent",
        "gpu_vendor",
        "gpus",
        "gpu_lock",
        "deny_gpus",
        "runner_dir",
        "work_dir_base",
        "auto_install_runner",
        "job_timeout_sec",
        "docker",
        "idle",
        *docker_opt_keys,
    }
    targets: dict[str, TargetConfig] = {}
    for name, body in raw.items():
        t_where = f"{source}: [targets.{name}]"
        if not isinstance(name, str) or not name or not isinstance(body, dict):
            raise ConfigError(f"{t_where} must be a table")
        _check_unknown_keys(body, allowed_keys, t_where)
        rcc_profile = (
            _nonempty_str(body["rcc_profile"], f"{t_where}.rcc_profile")
            if "rcc_profile" in body
            else None
        )
        host = _nonempty_str(body["host"], f"{t_where}.host") if "host" in body else None
        hosts_list = _str_list(body["hosts"], f"{t_where}.hosts") if "hosts" in body else None
        profiles_list = (
            _str_list(body["rcc_profiles"], f"{t_where}.rcc_profiles")
            if "rcc_profiles" in body
            else None
        )
        if hosts_list is not None and profiles_list is not None:
            raise ConfigError(f"{t_where}: 'hosts' and 'rcc_profiles' are mutually exclusive")
        if hosts_list is not None and host is not None:
            raise ConfigError(f"{t_where}: 'hosts' and 'host' are mutually exclusive")
        if profiles_list is not None and rcc_profile is not None:
            raise ConfigError(f"{t_where}: 'rcc_profiles' and 'rcc_profile' are mutually exclusive")
        if hosts_list is not None and len(hosts_list) == 0:
            raise ConfigError(f"{t_where}.hosts must not be empty")
        if profiles_list is not None and len(profiles_list) == 0:
            raise ConfigError(f"{t_where}.rcc_profiles must not be empty")
        if hosts_list is None and profiles_list is None and rcc_profile is None and host is None:
            raise ConfigError(
                f"{t_where} must define 'rcc_profile', 'host', 'rcc_profiles', or 'hosts'"
            )
        remote_dir = (
            _nonempty_str(body["remote_dir"], f"{t_where}.remote_dir")
            if "remote_dir" in body
            else None
        )
        arch = _nonempty_str(body["arch"], f"{t_where}.arch") if "arch" in body else "x64"
        if arch not in VALID_ARCHS:
            raise ConfigError(f"{t_where}.arch must be one of {sorted(VALID_ARCHS)}, got {arch!r}")
        gpu_vendor = (
            _nonempty_str(body["gpu_vendor"], f"{t_where}.gpu_vendor").lower()
            if "gpu_vendor" in body
            else "auto"
        )
        if gpu_vendor not in VALID_GPU_VENDORS:
            raise ConfigError(
                f"{t_where}.gpu_vendor must be one of {sorted(VALID_GPU_VENDORS)}, "
                f"got {gpu_vendor!r}"
            )
        gpus = _nonempty_str(body["gpus"], f"{t_where}.gpus") if "gpus" in body else "all"
        parse_gpu_request(gpus)
        gpu_lock = (
            _nonempty_str(body["gpu_lock"], f"{t_where}.gpu_lock") if "gpu_lock" in body else None
        )
        if gpu_lock is not None:
            try:
                validate_gpu_lock(gpu_lock)
            except ValueError as exc:
                raise ConfigError(f"{t_where}.gpu_lock: {exc}") from exc
        deny_raw = body.get("deny_gpus", [])
        if not isinstance(deny_raw, list) or any(
            type(idx) is not int or idx < 0 for idx in deny_raw
        ):
            raise ConfigError(f"{t_where}.deny_gpus must be an array of non-negative integers")
        labels = _str_list(body.get("labels", []), f"{t_where}.labels")
        docker = _bool(body["docker"], f"{t_where}.docker") if "docker" in body else None
        has_docker_opts = any(k in body for k in docker_opt_keys)
        if docker is False and require_docker:
            raise ConfigError(
                f"{t_where}: docker = false is forbidden when [controller].require_docker = true"
            )
        if docker is False and has_docker_opts:
            raise ConfigError(f"{t_where}: docker = false cannot be combined with docker_* options")
        docker_mounts = (
            _str_list(body["docker_mounts"], f"{t_where}.docker_mounts")
            if "docker_mounts" in body
            else ()
        )
        for mount in docker_mounts:
            try:
                parse_docker_mount_flag(mount)
            except UsageError as exc:
                raise ConfigError(f"{t_where}.docker_mounts: {exc}") from exc
        docker_env = _parse_docker_env(body.get("docker_env"), f"{t_where}.docker_env")
        docker_args = (
            _str_list(body["docker_args"], f"{t_where}.docker_args")
            if "docker_args" in body
            else ()
        )
        if docker_args:
            try:
                validate_managed_docker_args(list(docker_args))
            except UsageError as exc:
                raise ConfigError(f"{t_where}.docker_args: {exc}") from exc
        docker_runner_cache_dir = (
            _nonempty_str(body["docker_runner_cache_dir"], f"{t_where}.docker_runner_cache_dir")
            if "docker_runner_cache_dir" in body
            else None
        )
        if docker_runner_cache_dir is not None and (
            not docker_runner_cache_dir.startswith("/") or "\x00" in docker_runner_cache_dir
        ):
            raise ConfigError(
                f"{t_where}.docker_runner_cache_dir must be an absolute host path "
                f"(got {docker_runner_cache_dir!r})"
            )
        shared: dict[str, Any] = {
            "remote_dir": remote_dir,
            "arch": arch,
            "auto_labels": (
                _bool(body["auto_labels"], f"{t_where}.auto_labels")
                if "auto_labels" in body
                else True
            ),
            "require_custom_label": (
                _bool(body["require_custom_label"], f"{t_where}.require_custom_label")
                if "require_custom_label" in body
                else True
            ),
            "executor": (
                _nonempty_str(body["executor"], f"{t_where}.executor")
                if "executor" in body
                else "ephemeral-jit"
            ),
            "max_concurrent": (
                _positive_int(body["max_concurrent"], f"{t_where}.max_concurrent")
                if "max_concurrent" in body
                else 1
            ),
            "gpu_vendor": gpu_vendor,
            "gpus": gpus,
            "gpu_lock": gpu_lock,
            "deny_gpus": tuple(deny_raw),
            "runner_dir": (
                _nonempty_str(body["runner_dir"], f"{t_where}.runner_dir")
                if "runner_dir" in body
                else "~/.cache/rcc-ci/actions-runner"
            ),
            "work_dir_base": (
                _nonempty_str(body["work_dir_base"], f"{t_where}.work_dir_base")
                if "work_dir_base" in body
                else "/tmp/rcc-ci-work"
            ),
            "auto_install_runner": (
                _bool(body["auto_install_runner"], f"{t_where}.auto_install_runner")
                if "auto_install_runner" in body
                else True
            ),
            "job_timeout_sec": (
                _positive_int(body["job_timeout_sec"], f"{t_where}.job_timeout_sec")
                if "job_timeout_sec" in body
                else 7200
            ),
            "docker": docker,
            "docker_image": (
                _nonempty_str(body["docker_image"], f"{t_where}.docker_image")
                if "docker_image" in body
                else None
            ),
            "docker_workdir": (
                _nonempty_str(body["docker_workdir"], f"{t_where}.docker_workdir")
                if "docker_workdir" in body
                else None
            ),
            "docker_mounts": docker_mounts,
            "docker_env": docker_env,
            "docker_shm_size": (
                _nonempty_str(body["docker_shm_size"], f"{t_where}.docker_shm_size")
                if "docker_shm_size" in body
                else None
            ),
            "docker_network": (
                _nonempty_str(body["docker_network"], f"{t_where}.docker_network")
                if "docker_network" in body
                else None
            ),
            "docker_args": docker_args,
            "docker_user": (
                _nonempty_str(body["docker_user"], f"{t_where}.docker_user")
                if "docker_user" in body
                else None
            ),
            "docker_allow_root": (
                _bool(body["docker_allow_root"], f"{t_where}.docker_allow_root")
                if "docker_allow_root" in body
                else True
            ),
            "docker_runner_cache_dir": docker_runner_cache_dir,
            "idle": _parse_idle(body.get("idle"), f"{t_where}.idle"),
        }

        members = hosts_list if hosts_list is not None else profiles_list
        if members is None:
            if name in targets:
                raise ConfigError(f"{t_where}: duplicate target name {name!r}")
            target = TargetConfig(
                name=name,
                pool=None,
                rcc_profile=rcc_profile,
                host=host,
                labels=labels,
                **shared,
            )
            if (
                target.uses_docker(require_docker=require_docker)
                and target.docker_image is None
                and target.rcc_profile is None
            ):
                raise ConfigError(
                    f"{t_where}: Docker mode requires 'docker_image' "
                    "(or an 'rcc_profile' with [docker].image)"
                )
            targets[name] = target
            continue

        seen_members: set[str] = set()
        for member in members:
            if member in seen_members:
                raise ConfigError(f"{t_where}: duplicate member {member!r}")
            if member in targets:
                raise ConfigError(f"{t_where}: member {member!r} collides with existing target")
            seen_members.add(member)
            member_labels = _dedup_labels((*labels, name, member))
            if hosts_list is not None:
                target = TargetConfig(
                    name=member,
                    pool=name,
                    rcc_profile=rcc_profile,
                    host=member,
                    labels=member_labels,
                    **shared,
                )
            else:
                target = TargetConfig(
                    name=member,
                    pool=name,
                    rcc_profile=member,
                    host=None,
                    labels=member_labels,
                    **shared,
                )
            if (
                target.uses_docker(require_docker=require_docker)
                and target.docker_image is None
                and target.rcc_profile is None
            ):
                raise ConfigError(
                    f"{t_where}: Docker mode requires 'docker_image' "
                    "(or an 'rcc_profile' with [docker].image)"
                )
            targets[member] = target
    return targets
