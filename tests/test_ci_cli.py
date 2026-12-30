from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from typer.testing import CliRunner

from rcc.ci.models import GpuState, HostLoad, HostSnapshot, QueuedJob
from rcc.cli import app

runner = CliRunner()

_SAMPLE = """
[github]
repos = ["org/repo"]

[targets.sgs-amd]
rcc_profiles = ["sgs-amd-01", "sgs-amd-02"]
labels = ["rocm"]
gpu_vendor = "amd"

[targets.sgs-amd.idle]
consecutive_checks = 1
"""


def test_ci_cli_validate_probe_check_and_run(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "rcc-ci.toml"
    cfg.write_text(_SAMPLE)
    monkeypatch.setenv("GITHUB_TOKEN", "fake-token")

    val = runner.invoke(app, ["ci", "validate", "-c", str(cfg)])
    assert val.exit_code == 0, val.output
    assert "sgs-amd-01, sgs-amd-02" in val.output

    snap = HostSnapshot(
        target="sgs-amd-01",
        reachable=True,
        gpus=(GpuState(index=0, uuid="amd-0", memory_used_mib=0, vendor="amd"),),
        load=HostLoad(load_1m=0.5, load_5m=0.4, load_15m=0.3, cpu_count=64),
    )
    with patch("rcc.commands.ci.RccBackend.probe_host", new=AsyncMock(return_value=snap)):
        res = runner.invoke(app, ["ci", "probe", "-c", str(cfg), "sgs-amd-01", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)[0]["decision"]["idle"] is True

    job = QueuedJob(id=1, run_id=1, repo="org/repo", name="j", labels=("self-hosted", "sgs-amd"))
    with patch(
        "rcc.ci.github.GitHubActionsClient.list_queued_jobs",
        new=AsyncMock(return_value=[job]),
    ):
        chk = runner.invoke(app, ["ci", "check-github", "-c", str(cfg), "--json"])
        assert chk.exit_code == 0, chk.output
        assert json.loads(chk.stdout)[0]["matched_targets"] == ["sgs-amd-01", "sgs-amd-02"]

        with patch("rcc.commands.ci.RccBackend.probe_host", new=AsyncMock(return_value=snap)):
            run_res = runner.invoke(app, ["ci", "run", "-c", str(cfg), "--once", "--dry-run"])
        assert run_res.exit_code == 0, run_res.output
        summary = json.loads(run_res.stdout)
        assert summary["queued_jobs"] == 1
        assert summary["dispatched"] == {}
