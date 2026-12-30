from __future__ import annotations

import asyncio
import json
from urllib.parse import parse_qs, urlsplit

from rcc.ci.config import GitHubConfig
from rcc.ci.github import GitHubActionsClient, HttpResponse
from rcc.ci.models import QueuedJob


def _json_resp(status: int, payload: object, headers: dict[str, str] | None = None) -> HttpResponse:
    return HttpResponse(status, headers or {}, json.dumps(payload).encode("utf-8"))


def test_list_queued_jobs_polls_queued_and_in_progress_with_etag():
    seen_etags: list[str | None] = []

    def transport(method, url, headers, body, timeout) -> HttpResponse:
        parts = urlsplit(url)
        qs = parse_qs(parts.query)
        if parts.path == "/repos/org/repo/actions/runs":
            status = qs["status"][0]
            etag = headers.get("If-None-Match")
            seen_etags.append(etag)
            if etag == f'"{status}-v1"':
                return HttpResponse(304, {}, b"")
            run_id = 100 if status == "queued" else 200
            return _json_resp(200, {"workflow_runs": [{"id": run_id}]}, {"etag": f'"{status}-v1"'})
        if parts.path == "/repos/org/repo/actions/runs/100/jobs":
            return _json_resp(
                200,
                {
                    "jobs": [
                        {
                            "id": 1001,
                            "name": "rocm-unit",
                            "status": "queued",
                            "labels": ["self-hosted", "sgs-amd"],
                            "created_at": "2026-12-30T10:00:00Z",
                        }
                    ]
                },
            )
        if parts.path == "/repos/org/repo/actions/runs/200/jobs":
            return _json_resp(
                200,
                {
                    "jobs": [
                        {"id": 2001, "name": "build", "status": "completed", "labels": []},
                        {
                            "id": 2002,
                            "name": "rocm-eval",
                            "status": "queued",
                            "labels": ["self-hosted", "sgs-amd-03"],
                            "created_at": "2026-12-30T10:01:00Z",
                        },
                    ]
                },
            )
        raise AssertionError(f"unexpected {method} {url}")

    gh = GitHubActionsClient(GitHubConfig(repos=("org/repo",)), token="tok", transport=transport)
    first = asyncio.run(gh.list_queued_jobs())
    second = asyncio.run(gh.list_queued_jobs())
    assert [j.id for j in first] == [1001, 2002]
    assert [j.id for j in second] == [1001, 2002]
    assert '"queued-v1"' in seen_etags
    assert '"in_progress-v1"' in seen_etags


def test_generate_jit_config_repo_org_and_delete_404():
    calls: list[tuple[str, str, dict | None]] = []

    def transport(method, url, headers, body, timeout) -> HttpResponse:
        path = urlsplit(url).path
        calls.append((method, path, json.loads(body) if body else None))
        if method == "POST":
            return _json_resp(201, {"encoded_jit_config": "JIT==", "runner": {"id": 55}})
        if method == "DELETE":
            return HttpResponse(404, {}, b"")
        return _json_resp(200, {"status": "queued"})

    job = QueuedJob(id=77, run_id=7, repo="org/repo", name="t", labels=("self-hosted", "sgs-amd"))

    async def _run():
        gh_repo = GitHubActionsClient(
            GitHubConfig(repos=("org/repo",)), token="t", transport=transport
        )
        assert await gh_repo.is_job_still_queued(job) is True
        jit_r = await gh_repo.generate_jit_config(job, runner_name="r1", labels=["sgs-amd"])
        await gh_repo.delete_runner(jit_r)

        gh_org = GitHubActionsClient(
            GitHubConfig(repos=("org/repo",), org="my-org", runner_group_id=3),
            token="t",
            transport=transport,
        )
        jit_o = await gh_org.generate_jit_config(job, runner_name="r2", labels=["sgs-amd"])
        await gh_org.delete_runner(jit_o)
        return jit_r, jit_o

    jit_r, jit_o = asyncio.run(_run())
    assert jit_r.scope == "repo" and jit_o.scope == "org"
    assert calls[1][1] == "/repos/org/repo/actions/runners/generate-jitconfig"
    assert calls[2] == ("DELETE", "/repos/org/repo/actions/runners/55", None)
    assert calls[3][1] == "/orgs/my-org/actions/runners/generate-jitconfig"
    assert calls[4] == ("DELETE", "/orgs/my-org/actions/runners/55", None)
