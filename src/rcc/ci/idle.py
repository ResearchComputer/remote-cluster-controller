"""Idle policy evaluation and consecutive-check gate tracking for ``rcc ci``."""

from __future__ import annotations

from dataclasses import dataclass

from rcc.ci.config import IdlePolicy, TargetConfig, parse_gpu_request
from rcc.ci.models import GpuState, HostSnapshot, IdleDecision


def _gpu_idle_reason(gpu: GpuState, policy: IdlePolicy) -> str | None:
    if gpu.denied:
        return f"GPU {gpu.index} is denied by policy"
    if gpu.locked:
        owner = (gpu.claim or {}).get("owner") or (gpu.claim or {}).get("session") or "unknown"
        return f"GPU {gpu.index} is locked ({owner})"
    if policy.require_no_gpu_procs and gpu.compute_pids:
        pids = ",".join(str(pid) for pid in gpu.compute_pids)
        return f"GPU {gpu.index} has active compute PID(s): {pids}"
    if gpu.memory_used_mib is None:
        return f"GPU {gpu.index} memory usage unavailable"
    if gpu.memory_used_mib > policy.max_gpu_memory_mib:
        return f"GPU {gpu.index} VRAM {gpu.memory_used_mib} MiB > {policy.max_gpu_memory_mib} MiB"
    return None


def evaluate_idle(target: TargetConfig, snapshot: HostSnapshot) -> IdleDecision:
    """Evaluate whether ``target`` is idle given ``snapshot``."""
    if not snapshot.reachable:
        return IdleDecision(False, f"host unreachable: {snapshot.error or 'unknown error'}")
    if snapshot.load is None:
        return IdleDecision(False, "missing host load data")

    policy = target.idle
    if snapshot.load.pause_file_present:
        return IdleDecision(False, f"pause file present: {policy.pause_file}")
    if policy.max_load_avg_1m is not None and snapshot.load.load_1m > policy.max_load_avg_1m:
        return IdleDecision(
            False, f"CPU load1 {snapshot.load.load_1m:.2f} > {policy.max_load_avg_1m:.2f}"
        )
    if policy.max_load_per_cpu is not None and snapshot.load.load_per_cpu > policy.max_load_per_cpu:
        return IdleDecision(
            False,
            f"CPU load/core {snapshot.load.load_per_cpu:.2f} > {policy.max_load_per_cpu:.2f}",
        )

    gpu_mode, gpu_value = parse_gpu_request(target.gpus)
    if target.gpu_vendor == "none" or gpu_mode == "none" or not policy.require_gpu_idle:
        return IdleDecision(True, "idle (CPU load ok; GPU check skipped)")
    if not snapshot.gpus:
        return IdleDecision(False, "no GPUs detected on target")

    by_index = {gpu.index: gpu for gpu in snapshot.gpus}
    deny = set(target.deny_gpus)

    if gpu_mode == "all":
        candidates = [
            gpu for gpu in sorted(snapshot.gpus, key=lambda g: g.index) if gpu.index not in deny
        ]
        if not candidates:
            return IdleDecision(False, "all GPUs are denied by target config")
        for gpu in candidates:
            reason = _gpu_idle_reason(gpu, policy)
            if reason is not None:
                return IdleDecision(False, reason)
        return IdleDecision(
            True,
            f"idle ({len(candidates)} GPU(s), load1={snapshot.load.load_1m:.2f})",
            selected_gpu_indices=tuple(gpu.index for gpu in candidates),
        )

    if gpu_mode == "indices":
        assert isinstance(gpu_value, tuple)
        selected: list[int] = []
        for idx in gpu_value:
            if idx in deny:
                return IdleDecision(False, f"requested GPU {idx} is in deny_gpus")
            gpu = by_index.get(idx)
            if gpu is None:
                return IdleDecision(False, f"requested GPU {idx} not found on host")
            reason = _gpu_idle_reason(gpu, policy)
            if reason is not None:
                return IdleDecision(False, reason)
            selected.append(idx)
        return IdleDecision(
            True,
            f"idle (GPUs {','.join(map(str, selected))}, load1={snapshot.load.load_1m:.2f})",
            selected_gpu_indices=tuple(selected),
        )

    assert isinstance(gpu_value, int)
    free: list[int] = []
    busy_reasons: list[str] = []
    for gpu in sorted(snapshot.gpus, key=lambda g: g.index):
        if gpu.index in deny:
            continue
        reason = _gpu_idle_reason(gpu, policy)
        if reason is None:
            free.append(gpu.index)
            if len(free) >= gpu_value:
                return IdleDecision(
                    True,
                    f"idle (selected GPUs {','.join(map(str, free))}, "
                    f"load1={snapshot.load.load_1m:.2f})",
                    selected_gpu_indices=tuple(free),
                )
        else:
            busy_reasons.append(reason)
    detail = busy_reasons[0] if busy_reasons else "insufficient non-denied GPUs"
    return IdleDecision(False, f"need {gpu_value} idle GPU(s), found {len(free)} ({detail})")


@dataclass
class _TargetGateState:
    consecutive_idle: int = 0
    last_probe_at: float = 0.0
    last_decision: IdleDecision | None = None


class IdleGateTracker:
    """In-memory consecutive-idle counter per target (resets cleanly on restart)."""

    def __init__(self) -> None:
        self._states: dict[str, _TargetGateState] = {}

    def state(self, target_name: str) -> _TargetGateState:
        return self._states.setdefault(target_name, _TargetGateState())

    def should_probe(self, target: TargetConfig, now: float) -> bool:
        st = self._states.get(target.name)
        if st is None or st.last_probe_at == 0.0:
            return True
        return (now - st.last_probe_at) >= target.idle.check_interval_sec

    def record(self, target: TargetConfig, decision: IdleDecision, now: float) -> bool:
        st = self.state(target.name)
        st.last_probe_at = now
        st.last_decision = decision
        if decision.idle:
            st.consecutive_idle += 1
        else:
            st.consecutive_idle = 0
        return st.consecutive_idle >= target.idle.consecutive_checks

    def reset(self, target_name: str) -> None:
        self._states.pop(target_name, None)
