from __future__ import annotations

from rcc.ci.config import IdlePolicy, TargetConfig
from rcc.ci.idle import IdleGateTracker, evaluate_idle
from rcc.ci.models import GpuState, HostLoad, HostSnapshot, IdleDecision


def _target(**overrides) -> TargetConfig:
    idle = overrides.pop(
        "idle",
        IdlePolicy(
            consecutive_checks=3,
            check_interval_sec=60.0,
            require_gpu_idle=True,
            max_gpu_memory_mib=512,
            require_no_gpu_procs=True,
            max_load_avg_1m=8.0,
            max_load_per_cpu=0.25,
            pause_file="/tmp/rcc-ci-pause",
        ),
    )
    return TargetConfig(
        name="sgs-amd-01",
        rcc_profile="sgs-amd-01",
        gpu_vendor=overrides.pop("gpu_vendor", "amd"),
        gpus=overrides.pop("gpus", "all"),
        deny_gpus=overrides.pop("deny_gpus", ()),
        idle=idle,
        **overrides,
    )


def _gpu(idx: int, mem: int = 16, pids: tuple[int, ...] = (), locked: bool = False):
    return GpuState(
        index=idx,
        uuid=f"amd-{idx}",
        memory_used_mib=mem,
        compute_pids=pids,
        locked=locked,
        vendor="amd",
    )


def _load(load_1m: float = 1.0, cpus: int = 64, pause: bool = False) -> HostLoad:
    return HostLoad(
        load_1m=load_1m, load_5m=1.0, load_15m=1.0, cpu_count=cpus, pause_file_present=pause
    )


def test_evaluate_idle_all_gpus_and_cpu_ok():
    snap = HostSnapshot("sgs-amd-01", True, (_gpu(0), _gpu(1)), _load())
    dec = evaluate_idle(_target(), snap)
    assert dec.idle is True
    assert dec.selected_gpu_indices == (0, 1)


def test_evaluate_idle_blocks_on_pause_load_and_gpu():
    assert "pause file" in evaluate_idle(
        _target(), HostSnapshot("sgs-amd-01", True, (_gpu(0),), _load(pause=True))
    ).reason
    assert "load1" in evaluate_idle(
        _target(), HostSnapshot("sgs-amd-01", True, (_gpu(0),), _load(load_1m=10.0))
    ).reason
    assert "load/core" in evaluate_idle(
        _target(), HostSnapshot("sgs-amd-01", True, (_gpu(0),), _load(load_1m=6.0, cpus=8))
    ).reason
    assert "locked" in evaluate_idle(
        _target(), HostSnapshot("sgs-amd-01", True, (_gpu(0, locked=True),), _load())
    ).reason
    assert "PID" in evaluate_idle(
        _target(), HostSnapshot("sgs-amd-01", True, (_gpu(0, pids=(12,)),), _load())
    ).reason
    assert "VRAM" in evaluate_idle(
        _target(), HostSnapshot("sgs-amd-01", True, (_gpu(0, mem=2048),), _load())
    ).reason


def test_evaluate_idle_any_and_deny():
    snap = HostSnapshot("sgs-amd-01", True, (_gpu(0, pids=(9,)), _gpu(1), _gpu(2)), _load())
    dec = evaluate_idle(_target(gpus="any:2"), snap)
    assert dec.idle is True and dec.selected_gpu_indices == (1, 2)
    dec_deny = evaluate_idle(_target(gpus="all", deny_gpus=(0,)), snap)
    assert dec_deny.idle is True and dec_deny.selected_gpu_indices == (1, 2)


def test_idle_gate_tracker_consecutive_and_reset():
    tracker = IdleGateTracker()
    t = _target()
    idle = IdleDecision(True, "idle", (0,))
    busy = IdleDecision(False, "busy")

    assert tracker.should_probe(t, 100.0) is True
    assert tracker.record(t, idle, 100.0) is False
    assert tracker.should_probe(t, 120.0) is False
    assert tracker.should_probe(t, 160.0) is True
    assert tracker.record(t, busy, 160.0) is False
    assert tracker.state(t.name).consecutive_idle == 0
    assert tracker.record(t, idle, 220.0) is False
    assert tracker.record(t, idle, 280.0) is False
    assert tracker.record(t, idle, 340.0) is True
    tracker.reset(t.name)
    assert tracker.state(t.name).consecutive_idle == 0
