"""Mode A executor: ephemeral one-shot GitHub Actions JIT runner via ``rcc``."""

from __future__ import annotations

import logging
import re
import shlex
import uuid

from rcc._remote_gpu import EXIT_HOST_BUSY
from rcc.ci.backend import RccBackend
from rcc.ci.config import CONTAINER_RUNNER_CACHE_DIR
from rcc.ci.executors.base import ExecutionContext, Executor
from rcc.ci.github import JobSource
from rcc.ci.models import ExecutionResult, JitRunnerConfig

log = logging.getLogger(__name__)


def make_runner_name(target_name: str, job_id: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", target_name).strip("-") or "target"
    suffix = uuid.uuid4().hex[:8]
    return f"rcc-ci-{slug[:24]}-{job_id}-{suffix}"[:64]


def _quote_path_expr(path: str) -> str:
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"' + shlex.quote(path[1:])
    return shlex.quote(path)


def build_remote_launcher_script(ctx: ExecutionContext, *, runner_name: str) -> str:
    """Build the remote bash script that runs a single ephemeral JIT runner.

    The encoded JIT config is read from stdin (never passed via CLI argv or
    environment variables of ``ssh`` or ``python3 -c``).
    """
    target = ctx.target
    effective_runner_dir = (
        CONTAINER_RUNNER_CACHE_DIR if target.docker_runner_cache_dir else target.runner_dir
    )
    runner_dir = _quote_path_expr(effective_runner_dir)
    work_base = _quote_path_expr(target.work_dir_base)
    version = shlex.quote(ctx.runner_version)
    arch = shlex.quote(target.arch)
    safe_name = shlex.quote(runner_name)
    auto_install = "1" if target.auto_install_runner else "0"

    return f"""set -euo pipefail
IFS= read -r ENCODED_JIT_CONFIG || true
if [ -z "${{ENCODED_JIT_CONFIG:-}}" ]; then
  echo "RCC-CI: empty JIT config on stdin" >&2
  exit 1
fi
RUNNER_ROOT={runner_dir}
VERSION={version}
ARCH={arch}
CACHE_DIR="$RUNNER_ROOT/$VERSION"
mkdir -p "$RUNNER_ROOT"
if [ ! -x "$CACHE_DIR/run.sh" ]; then
  if [ "{auto_install}" != "1" ]; then
    echo "RCC-CI: runner not installed at $CACHE_DIR and auto_install_runner=false" >&2
    exit 1
  fi
  exec 9>"$RUNNER_ROOT/.install.lock"
  flock -x 9
  if [ ! -x "$CACHE_DIR/run.sh" ]; then
    TMP_DIR="$(mktemp -d "$RUNNER_ROOT/.tmp.XXXXXX")"
    trap 'rm -rf "$TMP_DIR"' EXIT
    URL="https://github.com/actions/runner/releases/download"
    URL="${{URL}}/v${{VERSION}}/actions-runner-linux-${{ARCH}}-${{VERSION}}.tar.gz"
    if command -v curl >/dev/null 2>&1; then
      curl -fsSL "$URL" -o "$TMP_DIR/runner.tar.gz"
    else
      python3 -c 'import sys,urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
        "$URL" "$TMP_DIR/runner.tar.gz"
    fi
    mkdir -p "$TMP_DIR/extract"
    tar -xzf "$TMP_DIR/runner.tar.gz" -C "$TMP_DIR/extract"
    rm -f "$TMP_DIR/runner.tar.gz"
    mv "$TMP_DIR/extract" "$CACHE_DIR"
    rm -rf "$TMP_DIR"
    trap - EXIT
  fi
  exec 9>&-
fi
WORK_BASE={work_base}
mkdir -p "$WORK_BASE"
RUN_DIR="$WORK_BASE/{safe_name}"
rm -rf "$RUN_DIR"
cleanup() {{
  rm -rf "$RUN_DIR"
}}
trap cleanup EXIT
mkdir -p "$RUN_DIR"
if ! cp -al "$CACHE_DIR"/. "$RUN_DIR"/ 2>/dev/null; then
  rm -rf "$RUN_DIR"
  mkdir -p "$RUN_DIR"
  cp -a "$CACHE_DIR"/. "$RUN_DIR"/
fi
cd "$RUN_DIR"
exec "$RUN_DIR/run.sh" --jitconfig "$ENCODED_JIT_CONFIG"
"""


class EphemeralJitRunnerExecutor(Executor):
    """Spawns a single-use GitHub Actions JIT runner on the target via ``rcc``."""

    name = "ephemeral-jit"

    def __init__(self, backend: RccBackend, github: JobSource) -> None:
        self.backend = backend
        self.github = github

    async def _cleanup_jit(self, jit: JitRunnerConfig | None) -> None:
        if jit is None:
            return
        try:
            await self.github.delete_runner(jit)
        except Exception:
            log.warning("Failed to clean up JIT runner %s", jit.runner_name, exc_info=True)

    async def execute(self, ctx: ExecutionContext) -> ExecutionResult:
        runner_name = make_runner_name(ctx.target.name, ctx.job.id)
        jit: JitRunnerConfig | None = None
        try:
            jit = await self.github.generate_jit_config(
                ctx.job,
                runner_name=runner_name,
                labels=ctx.target.jit_labels(),
                work_folder="_work",
            )
        except Exception as exc:
            return ExecutionResult(
                outcome="error",
                exit_code=None,
                detail=f"failed to generate JIT config: {exc}",
                runner_name=runner_name,
            )

        script = build_remote_launcher_script(ctx, runner_name=runner_name)
        stdin_data = (jit.encoded_jit_config + "\n").encode("utf-8")
        try:
            result = await self.backend.run_ephemeral(
                ctx.target,
                ["bash", "-lc", script],
                selected_gpus=ctx.selected_gpus,
                gpu_vendor=ctx.gpu_vendor,
                session=runner_name,
                stdin_data=stdin_data,
                timeout=float(ctx.target.job_timeout_sec),
            )
        except TimeoutError:
            await self._cleanup_jit(jit)
            return ExecutionResult(
                outcome="timeout",
                exit_code=124,
                detail=f"ephemeral runner timed out after {ctx.target.job_timeout_sec}s",
                runner_name=runner_name,
            )
        except Exception as exc:
            await self._cleanup_jit(jit)
            return ExecutionResult(
                outcome="error",
                exit_code=None,
                detail=f"remote execution failed: {exc}",
                runner_name=runner_name,
            )

        if result.returncode == EXIT_HOST_BUSY:
            await self._cleanup_jit(jit)
            return ExecutionResult(
                outcome="aborted_busy",
                exit_code=EXIT_HOST_BUSY,
                detail=result.stderr.strip() or "target became busy before runner launch",
                runner_name=runner_name,
            )

        if result.returncode == 0:
            return ExecutionResult(
                outcome="completed",
                exit_code=0,
                detail="job completed via ephemeral JIT runner",
                runner_name=runner_name,
            )

        return ExecutionResult(
            outcome="failed",
            exit_code=result.returncode,
            detail=result.stderr.strip() or result.stdout.strip() or "runner exited non-zero",
            runner_name=runner_name,
        )
