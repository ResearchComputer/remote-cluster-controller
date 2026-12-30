from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from rcc import gpu
from rcc.cli import app
from rcc.config import Profile

runner = CliRunner()


@pytest.fixture
def mock_nvidia(tmp_path: Path, monkeypatch) -> Path:
    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "path = pathlib.Path(os.environ['MOCK_GPU_STATE'])\n"
        "if sys.argv[1].startswith('--query-gpu='):\n"
        "    print('0, GPU-a, 4\\n1, GPU-b, 16')\n"
        "else:\n"
        "    value = path.read_text() if path.exists() else ''\n"
        "    print(value, end='')\n"
        "    with path.with_suffix('.queries').open('a') as queries:\n"
        "        print('busy' if value else 'idle', file=queries)\n"
    )
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    state = tmp_path / "gpu-state"
    monkeypatch.setenv("MOCK_GPU_STATE", str(state))
    return state


def _gpu_run(tmp_path, command, *, indices, checks=0, lock=None):
    return gpu.run_argv(
        Profile(host="host", remote_dir=str(tmp_path)),
        command,
        script=None,
        work_dir=str(tmp_path),
        docker=None,
        tty=False,
        session="sweep",
        indices=indices,
        lock=str(tmp_path / lock if lock else tmp_path / "gpu{N}.lock"),
        idle_checks=checks,
        idle_interval=0.02,
        idle_memory_mib=20,
    )


def _inventory(tmp_path, lock="gpu{N}.lock"):
    def local_capture(_profile, argv, *, cwd):
        return subprocess.run(argv, capture_output=True, text=True, timeout=5)

    with patch("rcc.ssh.run_remote_capture", side_effect=local_capture):
        return gpu.list_gpus(Profile("host", str(tmp_path)), str(tmp_path / lock))


def _await_file(path):
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert path.exists()


def test_gpu_claim_blocks_overlap_and_is_visible(tmp_path, mock_nvidia):
    ready, done = (tmp_path / name for name in ("ready", "done"))
    holder = _gpu_run(
        tmp_path,
        [
            "bash",
            "-c",
            'touch "$1"; while [[ ! -e "$2" ]]; do sleep .02; done',
            "bash",
            str(ready),
            str(done),
        ],
        indices=[1],
    )
    owner = subprocess.Popen(holder)
    try:
        _await_file(ready)
        rows = _inventory(tmp_path)
        assert rows[0]["locked"] is False
        assert rows[1]["locked"] is True
        claim = rows[1]["claim"]
        assert claim["session"] == "sweep" and claim["owner"] and claim["started_at"]
        competing = subprocess.run(
            _gpu_run(tmp_path, ["false"], indices=[1, 0]),
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert competing.returncode != 0
        assert "already locked" in competing.stderr
        assert _inventory(tmp_path)[0]["locked"] is False
    finally:
        done.touch()
        assert owner.wait(timeout=5) == 0
    assert _inventory(tmp_path)[1]["claim"] is None


def test_host_wide_lock_claims_one_file_for_every_gpu(tmp_path, mock_nvidia):
    # A lock path without {N} is one file for the whole host: a run on GPU 1 blocks a
    # competing run on GPU 0, `gpus` reports every GPU as claimed, and a plain
    # `flock <path>` from another launcher holds the same file.
    ready, done = (tmp_path / name for name in ("ready", "done"))
    lock = "rill-sgs-gpu07.lock"
    holder = _gpu_run(
        tmp_path,
        [
            "bash",
            "-c",
            'touch "$1"; while [[ ! -e "$2" ]]; do sleep .02; done',
            "bash",
            str(ready),
            str(done),
        ],
        indices=[1],
        lock=lock,
    )
    owner = subprocess.Popen(holder)
    try:
        _await_file(ready)
        assert sorted(p.name for p in tmp_path.glob("*.lock")) == [lock]
        rows = _inventory(tmp_path, lock)
        assert [row["locked"] for row in rows] == [True, True]
        assert rows[0]["claim"]["gpus"] == [1] and rows[1]["claim"]["session"] == "sweep"
        competing = subprocess.run(
            _gpu_run(tmp_path, ["false"], indices=[0], lock=lock),
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert competing.returncode != 0
        assert "already locked" in competing.stderr
    finally:
        done.touch()
        assert owner.wait(timeout=5) == 0
    assert [row["locked"] for row in _inventory(tmp_path, lock)] == [False, False]


def test_gpu_waits_for_apps_before_launching(tmp_path, mock_nvidia):
    mock_nvidia.write_text("GPU-a, 123\n")
    command = _gpu_run(
        tmp_path, ["bash", "-c", 'echo "$CUDA_VISIBLE_DEVICES"'], indices=[0], checks=2
    )
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
        queries = mock_nvidia.with_suffix(".queries")
        _await_file(queries)
        assert child.poll() is None
        mock_nvidia.write_text("")
        out, _ = child.communicate(timeout=5)
    assert child.returncode == 0
    assert out.strip() == "GPU-a"
    assert queries.read_text().splitlines()[-2:] == ["idle", "idle"]


def test_cli_managed_docker_detach_uses_gpu_create(rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.bg.start", return_value="sweep-1") as start:
        result = runner.invoke(
            app,
            [
                "run",
                "--detach",
                "--name",
                "sweep.1",
                "--docker-image",
                "image:cuda",
                "--gpus",
                "1,0",
                "--wait-idle-gpus",
                "--idle-checks",
                "2",
                "--idle-interval",
                "0.5",
                "--",
                "echo",
                "a b",
            ],
        )
    assert result.exit_code == 0, result.output
    kwargs = json.loads(start.call_args.args[2][-1])
    assert kwargs["indices"] == [1, 0]
    assert kwargs["session"] == "sweep-1"
    assert kwargs["idle_checks"] == 2
    assert kwargs["idle_interval"] == 0.5
    command = kwargs["command"]
    assert command[:2] == ["docker", "create"]
    assert command[command.index("--gpus") + 1] == '"device=1,0"'
    assert command[-3:] == ["image:cuda", "echo", "a b"]


def test_cli_rejects_denied_gpu_indices(rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    path = rcc_project / ".rcc" / "config.toml"
    path.write_text(path.read_text() + "deny_gpus = [2]\n")
    result = runner.invoke(app, ["run", "--detach", "--gpus", "0,2", "--", "true"])
    assert result.exit_code != 0
    assert "profile denies GPU indices: 2" in result.output


def test_amd_smi_inventory_and_run_sets_rocm_env(tmp_path, monkeypatch):
    import sys

    amd_smi = tmp_path / "amd-smi"
    amd_smi.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "sub = sys.argv[1]\n"
        "if sub == 'list':\n"
        "    print(json.dumps([{'gpu': 0, 'uuid': 'AMD-0'}, {'gpu': 1, 'bdf': '0000:c1:00.0'}]))\n"
        "elif sub == 'metric':\n"
        "    print(json.dumps([\n"
        "        {'gpu': 0, 'mem_usage': {'used_vram': {'value': 32, 'unit': 'MB'}}},\n"
        "        {'gpu': 1, 'mem_usage': {'used_vram': {'value': 256, 'unit': 'MB'}}},\n"
        "    ]))\n"
        "elif sub == 'process':\n"
        "    print(json.dumps([\n"
        "        {'gpu': 0, 'process_list': []},\n"
        "        {'gpu': 1, 'process_list': [{'process_info': {'pid': 555}}]},\n"
        "    ]))\n"
    )
    amd_smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")

    def local_capture(_profile, argv, *, cwd):
        return subprocess.run(argv, capture_output=True, text=True, timeout=5)

    with patch("rcc.ssh.run_remote_capture", side_effect=local_capture):
        rows = gpu.list_gpus(
            Profile("host", str(tmp_path), deny_gpus=(1,)),
            str(tmp_path / "gpu{N}.lock"),
            vendor="amd",
        )
    assert [row["vendor"] for row in rows] == ["amd", "amd"]
    assert rows[0]["memory_used_mib"] == 32 and rows[0]["compute_pids"] == []
    assert rows[1]["memory_used_mib"] == 256 and rows[1]["compute_pids"] == [555]
    assert rows[1]["denied"] is True

    # `--gpus all` selects only non-denied AMD GPU 0 and sets ROCR/HIP_VISIBLE_DEVICES.
    cmd = gpu.run_argv(
        Profile("host", str(tmp_path)),
        [
            sys.executable,
            "-c",
            "import os; print(os.environ['ROCR_VISIBLE_DEVICES'], "
            "os.environ['HIP_VISIBLE_DEVICES'])",
        ],
        script=None,
        work_dir=str(tmp_path),
        docker=None,
        tty=False,
        session="amd-run",
        indices="all",
        lock=str(tmp_path / "gpu{N}.lock"),
        idle_checks=1,
        idle_interval=0.01,
        idle_memory_mib=64,
        deny_gpus=(1,),
        gpu_vendor="amd",
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "0 0"


def test_rocm_smi_inventory_and_amd_docker_rewrite(tmp_path, monkeypatch):
    import sys

    from rcc import _remote_gpu

    rocm_smi = tmp_path / "rocm-smi"
    rocm_smi.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "print(json.dumps({\n"
        "    'card0': {'VRAM Total Used Memory (B)': '0', 'KFD PIDs': []},\n"
        "    'card1': {\n"
        "        'VRAM Total Used Memory (B)': str(1024 * 1024 * 512),\n"
        "        'KFD PIDs': [{'PID': '777'}],\n"
        "    },\n"
        "}))\n"
    )
    rocm_smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")

    def local_capture(_profile, argv, *, cwd):
        return subprocess.run(argv, capture_output=True, text=True, timeout=5)

    with patch("rcc.ssh.run_remote_capture", side_effect=local_capture):
        rows = gpu.list_gpus(
            Profile("host", str(tmp_path)), str(tmp_path / "gpu{N}.lock"), vendor="amd"
        )
    assert rows[0]["memory_used_mib"] == 0 and rows[0]["compute_pids"] == []
    assert rows[1]["memory_used_mib"] == 512 and rows[1]["compute_pids"] == [777]

    rewritten = _remote_gpu._rewrite_docker_command(
        ["docker", "create", "--rm", "--gpus", "@@RCC_GPU_DEVICES@@", "rocm/pytorch", "python"],
        [{"index": 0, "vendor": "amd"}, {"index": 2, "vendor": "amd"}],
    )
    assert "--gpus" not in rewritten
    assert "--device=/dev/kfd" in rewritten
    assert "--device=/dev/dri" in rewritten
    assert "ROCR_VISIBLE_DEVICES=0,2" in rewritten
    assert "HIP_VISIBLE_DEVICES=0,2" in rewritten

    nv_rewritten = _remote_gpu._rewrite_docker_command(
        ["docker", "create", "--rm", "--gpus", "@@RCC_GPU_DEVICES@@", "nvidia/cuda", "python"],
        [{"index": 0, "vendor": "nvidia"}, {"index": 1, "vendor": "nvidia"}],
    )
    assert nv_rewritten[nv_rewritten.index("--gpus") + 1] == '"device=0,1"'


def test_probe_command_and_pause_file(rcc_project, tmp_path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    pause = tmp_path / "pause"
    pause.touch()

    def local_capture(_profile, argv, *, cwd):
        return subprocess.run(argv, capture_output=True, text=True, timeout=5)

    with patch("rcc.ssh.run_remote_capture", side_effect=local_capture):
        res = runner.invoke(app, ["probe", "--no-gpus", "--pause-file", str(pause), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["host"] == "alpha.example.com"
    assert data["cpu_count"] >= 1
    assert data["pause_file_present"] is True
    assert data["gpus"] == []


def test_idle_max_load_blocks_in_host_idle():
    from rcc import _remote_gpu

    assert _remote_gpu._host_idle({}) is True
    busy_load = {"load_1m": 4.0, "load_per_cpu": 0.5, "pause_file_present": False}
    with patch("rcc._remote_gpu._load_info", return_value=busy_load):
        assert _remote_gpu._host_idle({"idle_max_load": 2.0}) is False
        assert _remote_gpu._host_idle({"idle_max_load_per_cpu": 0.25}) is False
        assert _remote_gpu._host_idle({"idle_max_load": 8.0, "idle_max_load_per_cpu": 1.0}) is True
    paused_load = {"load_1m": 0.1, "load_per_cpu": 0.01, "pause_file_present": True}
    with patch("rcc._remote_gpu._load_info", return_value=paused_load):
        assert _remote_gpu._host_idle({"pause_file": "/tmp/pause"}) is False


def test_cli_gpus_refuses_on_slurm_profile(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    cfg = rcc_project / ".rcc" / "config.toml"
    cfg.write_text(cfg.read_text() + 'queue_backend = "slurm"\n')
    with patch("rcc.gpu.list_gpus") as list_gpus:
        result = runner.invoke(app, ["gpus"])
    assert result.exit_code == 2
    assert "alpha.example.com" in result.output
    assert "--login-node" in result.output
    list_gpus.assert_not_called()


def test_cli_gpus_login_node_flag_on_slurm_profile(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    cfg = rcc_project / ".rcc" / "config.toml"
    cfg.write_text(cfg.read_text() + 'queue_backend = "slurm"\n')
    sample = [
        {
            "index": 0,
            "vendor": "nvidia",
            "memory_used_mib": 100,
            "locked": False,
            "compute_pids": [42],
            "denied": False,
            "claim": None,
        }
    ]
    with patch("rcc.gpu.list_gpus", return_value=sample) as list_gpus:
        table_res = runner.invoke(app, ["gpus", "--login-node"])
        json_res = runner.invoke(app, ["gpus", "--login-node", "--json"])
    assert list_gpus.call_count == 2
    assert table_res.exit_code == 0, table_res.output
    assert "nvidia" in table_res.stdout
    assert "showing login host alpha.example.com only" in table_res.stderr
    assert json_res.exit_code == 0, json_res.output
    assert json.loads(json_res.stdout) == sample
    assert "showing login host alpha.example.com only" in json_res.stderr


@pytest.mark.parametrize("backend_line", ["", 'queue_backend = "ssh"\n'])
def test_cli_gpus_on_non_slurm_profile_works_normally(
    rcc_project: Path, monkeypatch, backend_line: str
):
    monkeypatch.chdir(rcc_project)
    cfg = rcc_project / ".rcc" / "config.toml"
    cfg.write_text(cfg.read_text() + backend_line)
    with patch("rcc.gpu.list_gpus", return_value=[]) as list_gpus:
        result = runner.invoke(app, ["gpus"])
    assert result.exit_code == 0, result.output
    assert "No GPUs found." in result.stdout
    assert result.stderr == ""
    list_gpus.assert_called_once()
