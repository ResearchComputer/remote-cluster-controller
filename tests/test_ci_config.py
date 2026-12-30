from __future__ import annotations

import pytest

from rcc.ci.config import TargetConfig, parse_config, parse_gpu_request
from rcc.ci.models import QueuedJob
from rcc.errors import ConfigError


def _minimal_raw() -> dict:
    return {
        "github": {"repos": ["org/repo"]},
        "targets": {
            "sgs-amd": {
                "rcc_profiles": ["sgs-amd-01", "sgs-amd-02", "sgs-amd-03", "sgs-amd-04"],
                "labels": ["rocm"],
                "gpu_vendor": "amd",
            }
        },
    }


def test_pool_expansion_and_labels():
    cfg = parse_config(_minimal_raw())
    expected = ("sgs-amd-01", "sgs-amd-02", "sgs-amd-03", "sgs-amd-04")
    assert tuple(cfg.targets.keys()) == expected
    t3 = cfg.targets["sgs-amd-03"]
    assert t3.pool == "sgs-amd"
    assert t3.rcc_profile == "sgs-amd-03"
    assert t3.gpu_vendor == "amd"
    assert {"self-hosted", "linux", "x64", "rocm", "sgs-amd", "sgs-amd-03"} == t3.effective_labels()

    pool_job = QueuedJob(
        id=1, run_id=1, repo="org/repo", name="p", labels=("self-hosted", "sgs-amd")
    )
    assert all(t.matches_job(pool_job) for t in cfg.targets.values())

    pinned = QueuedJob(
        id=2, run_id=1, repo="org/repo", name="n", labels=("self-hosted", "sgs-amd-03")
    )
    assert [n for n, t in cfg.targets.items() if t.matches_job(pinned)] == ["sgs-amd-03"]


def test_hosts_pool_expansion():
    raw = {
        "github": {"repos": ["org/repo"]},
        "targets": {
            "sgs-amd": {
                "hosts": ["sgs-amd-01", "sgs-amd-02"],
                "labels": ["rocm"],
            }
        },
    }
    cfg = parse_config(raw)
    assert cfg.targets["sgs-amd-01"].host == "sgs-amd-01"
    assert cfg.targets["sgs-amd-01"].rcc_profile is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("all", ("all", None)),
        ("none", ("none", None)),
        ("any", ("any", 1)),
        ("any:2", ("any", 2)),
        ("0,1", ("indices", (0, 1))),
    ],
)
def test_parse_gpu_request_valid(raw, expected):
    assert parse_gpu_request(raw) == expected


@pytest.mark.parametrize("raw", ["", "any:0", "0,0", "-1", "bad"])
def test_parse_gpu_request_invalid(raw):
    with pytest.raises(ConfigError):
        parse_gpu_request(raw)


def test_config_validation_errors():
    base = {"github": {"repos": ["org/repo"]}}
    with pytest.raises(ConfigError, match="owner/repo"):
        parse_config({"github": {"repos": ["bad"]}, "targets": {"a": {"host": "a"}}})
    with pytest.raises(ConfigError, match="mutually exclusive"):
        parse_config({**base, "targets": {"p": {"host": "a", "hosts": ["a"]}}})
    with pytest.raises(ConfigError, match="mutually exclusive"):
        parse_config({**base, "targets": {"p": {"hosts": ["a"], "rcc_profiles": ["b"]}}})
    with pytest.raises(ConfigError, match="must not be empty"):
        parse_config({**base, "targets": {"p": {"hosts": []}}})
    with pytest.raises(ConfigError, match="duplicate member"):
        parse_config({**base, "targets": {"p": {"hosts": ["a", "a"]}}})
    with pytest.raises(ConfigError, match="collides"):
        parse_config({**base, "targets": {"a": {"host": "a"}, "p": {"hosts": ["a", "b"]}}})


def test_jit_labels_strip_builtins():
    t = TargetConfig(name="x", host="x", labels=("self-hosted", "linux", "sgs-amd-01", "ROCm"))
    assert t.jit_labels() == ["sgs-amd-01", "ROCm"]
