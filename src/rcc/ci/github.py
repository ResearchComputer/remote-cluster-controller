"""Zero-dependency GitHub Actions REST API poller and JIT config issuer."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from rcc.ci.config import GitHubConfig
from rcc.ci.models import JitRunnerConfig, QueuedJob

log = logging.getLogger(__name__)


class GitHubError(RuntimeError):
    """Raised on GitHub REST API errors."""


class GitHubAuthError(GitHubError):
    """Raised when the configured GitHub token environment variable is missing."""


@dataclass(frozen=True)
class HttpResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes


HttpTransport = Callable[[str, str, dict[str, str], bytes | None, float], HttpResponse]


def _default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return HttpResponse(
                status_code=resp.status,
                headers={k.lower(): v for k, v in resp.headers.items()},
                body=resp.read(),
            )
    except urllib.error.HTTPError as exc:
        # Convert 304/404/4xx/5xx into HttpResponse so callers handle ETag & 404 cleanly.
        return HttpResponse(
            status_code=exc.code,
            headers={k.lower(): v for k, v in exc.headers.items()},
            body=exc.read(),
        )


class JobSource(Protocol):
    """Abstraction over a CI job queue (GitHub Actions today)."""

    async def list_queued_jobs(self) -> list[QueuedJob]: ...

    async def is_job_still_queued(self, job: QueuedJob) -> bool: ...

    async def generate_jit_config(
        self,
        job: QueuedJob,
        *,
        runner_name: str,
        labels: list[str],
        work_folder: str,
    ) -> JitRunnerConfig: ...

    async def delete_runner(self, jit: JitRunnerConfig) -> None: ...


class GitHubActionsClient:
    """Stateless GitHub REST client using stdlib urllib and ETag caching."""

    def __init__(
        self,
        config: GitHubConfig,
        *,
        token: str | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        self.config = config
        resolved_token = token if token is not None else os.environ.get(config.token_env)
        if not resolved_token:
            raise GitHubAuthError(f"GitHub token env var {config.token_env!r} is not set")
        self._token = resolved_token
        self._transport = transport or _default_transport
        self._etags: dict[str, tuple[str, Any]] = {}
        self._base_headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self._token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "rcc-ci",
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> HttpResponse:
        url = f"{self.config.api_url}{path}"
        merged = dict(self._base_headers)
        if headers:
            merged.update(headers)
        body: bytes | None = None
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            merged["Content-Type"] = "application/json"
        return await asyncio.to_thread(
            self._transport, method, url, merged, body, self.config.request_timeout_sec
        )

    async def _get_json(self, path: str, *, use_etag: bool = True) -> Any:
        headers: dict[str, str] = {}
        cached = self._etags.get(path) if use_etag else None
        if cached is not None:
            headers["If-None-Match"] = cached[0]
        response = await self._request("GET", path, headers=headers)
        if response.status_code == 304 and cached is not None:
            return cached[1]
        if response.status_code >= 400:
            text = response.body.decode("utf-8", "replace")[:300]
            raise GitHubError(f"GitHub GET {path} failed with {response.status_code}: {text}")
        data = json.loads(response.body.decode("utf-8"))
        etag = response.headers.get("etag")
        if use_etag and etag:
            self._etags[path] = (etag, data)
        return data

    async def _list_active_run_ids(self, repo: str) -> list[int]:
        run_ids: list[int] = []
        seen: set[int] = set()
        # Poll both queued and in_progress runs: a multi-job workflow stays
        # in_progress while downstream jobs wait in queued state.
        for status in ("queued", "in_progress"):
            path = f"/repos/{repo}/actions/runs?status={status}&per_page=100"
            data = await self._get_json(path, use_etag=True)
            for run in data.get("workflow_runs") or []:
                run_id = run.get("id")
                if isinstance(run_id, int) and run_id not in seen:
                    seen.add(run_id)
                    run_ids.append(run_id)
        return run_ids

    async def list_queued_jobs(self) -> list[QueuedJob]:
        queued: list[QueuedJob] = []
        seen_jobs: set[int] = set()
        for repo in self.config.repos:
            for run_id in await self._list_active_run_ids(repo):
                path = f"/repos/{repo}/actions/runs/{run_id}/jobs?filter=latest&per_page=100"
                data = await self._get_json(path, use_etag=True)
                for item in data.get("jobs") or []:
                    if item.get("status") != "queued":
                        continue
                    job_id = item.get("id")
                    if not isinstance(job_id, int) or job_id in seen_jobs:
                        continue
                    seen_jobs.add(job_id)
                    queued.append(
                        QueuedJob(
                            id=job_id,
                            run_id=run_id,
                            repo=repo,
                            name=str(item.get("name") or f"job-{job_id}"),
                            labels=tuple(str(label) for label in (item.get("labels") or ())),
                            html_url=str(item.get("html_url") or ""),
                            created_at=(
                                str(item["created_at"]) if item.get("created_at") else None
                            ),
                        )
                    )
        queued.sort(key=lambda j: (j.created_at or "", j.id))
        return queued

    async def is_job_still_queued(self, job: QueuedJob) -> bool:
        data = await self._get_json(f"/repos/{job.repo}/actions/jobs/{job.id}", use_etag=False)
        return data.get("status") == "queued"

    async def generate_jit_config(
        self,
        job: QueuedJob,
        *,
        runner_name: str,
        labels: list[str],
        work_folder: str = "_work",
    ) -> JitRunnerConfig:
        if self.config.org:
            scope = "org"
            path = f"/orgs/{self.config.org}/actions/runners/generate-jitconfig"
        else:
            scope = "repo"
            path = f"/repos/{job.repo}/actions/runners/generate-jitconfig"
        payload = {
            "name": runner_name,
            "runner_group_id": self.config.runner_group_id,
            "labels": labels,
            "work_folder": work_folder,
        }
        response = await self._request("POST", path, json_body=payload)
        if response.status_code >= 400:
            text = response.body.decode("utf-8", "replace")[:300]
            raise GitHubError(f"GitHub POST {path} failed with {response.status_code}: {text}")
        data = json.loads(response.body.decode("utf-8"))
        runner = data.get("runner") or {}
        encoded = data.get("encoded_jit_config")
        runner_id = runner.get("id")
        if not encoded or not isinstance(runner_id, int):
            raise GitHubError(f"GitHub generate-jitconfig response missing fields: {data}")
        return JitRunnerConfig(
            runner_id=runner_id,
            runner_name=runner_name,
            encoded_jit_config=str(encoded),
            scope=scope,  # type: ignore[arg-type]
            repo=None if scope == "org" else job.repo,
            org=self.config.org if scope == "org" else None,
        )

    async def delete_runner(self, jit: JitRunnerConfig) -> None:
        if jit.scope == "org" and jit.org:
            path = f"/orgs/{jit.org}/actions/runners/{jit.runner_id}"
        elif jit.repo:
            path = f"/repos/{jit.repo}/actions/runners/{jit.runner_id}"
        else:
            return
        response = await self._request("DELETE", path)
        if response.status_code in (204, 404):
            return
        text = response.body.decode("utf-8", "replace")[:200]
        log.warning(
            "Failed to delete unused runner %s (%s): %s %s",
            jit.runner_name,
            jit.runner_id,
            response.status_code,
            text,
        )
