"""E2E tests for R0 (Env, upstream.lock, Config, Doctor, Makefile) and P0-DT."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import pytest

from ail.contracts import BackendTarget
from runners.config import load_runtime_config
from runners.doctor import (
    _check_cann_toolchain,
    _check_hw_native_stack,
    _check_npu_and_dt,
    _check_python_isolation,
    evaluate_dt_availability,
    is_shadowed_by_cann,
    parse_npu_inventory,
    run_doctor,
)
from tests.e2e.conftest import (
    REPO_ROOT,
    SAMPLE_NPU_SMI_DT_ALARM,
    SAMPLE_NPU_SMI_EMPTY,
    SAMPLE_NPU_SMI_MIXED_PR_DT,
    SAMPLE_NPU_SMI_PR_ONLY,
    SAMPLE_NPU_SMI_WITH_DT,
    CliRunOutcome,
)


# ---------------------------------------------------------------------------
# Tier 1: F01 / R0 Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_r0_01_upstream_lock_schema_and_pins(repo_root: Path) -> None:
    """T1-R0-01: Verify upstream.lock schema v1 and all pinned component records."""
    lock_path = repo_root / "upstream.lock"
    assert lock_path.is_file(), "upstream.lock must exist at repository root"
    with lock_path.open("rb") as handle:
        data = tomllib.load(handle)

    assert data.get("schema_version") == 1
    assert isinstance(data.get("generated_utc"), str) and data["generated_utc"]

    for section in ("host", "device", "python", "components"):
        assert isinstance(data.get(section), dict), f"Missing [{section}] in upstream.lock"

    device = data["device"]
    assert device["target_arch"] == "Ascend950PR"
    assert device["dt_available"] is False
    assert device["dt_device_count"] == 0

    py_sec = data["python"]
    assert py_sec["pythonnousersite"] == 1
    assert py_sec["version"].startswith("3.12")

    components = data["components"]
    for comp_name in ("pypto", "simpler", "pto_isa", "ptoas", "pypto_lib"):
        assert comp_name in components, f"Missing [components.{comp_name}]"
        comp = components[comp_name]
        assert comp.get("url")
        if comp_name == "ptoas":
            assert comp.get("version") == "v0.79"
            assert re.fullmatch(r"[0-9a-f]{40}", comp["tag_commit"])
            assert re.fullmatch(r"[0-9a-f]{64}", comp["artifact_sha256"])
        else:
            assert re.fullmatch(r"[0-9a-f]{40}", comp["commit"])

    simpler = components["simpler"]
    assert simpler["dirty"] is True
    assert any("hcomm::ccu" in p for p in simpler["patches"])
    assert set(simpler["built_runtimes"]) >= {
        "host_build_graph",
        "percounter",
        "tensormap_and_ringbuffer",
    }


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_r0_02_load_runtime_config_defaults_and_toml(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """T1-R0-02: Verify default TOML loading and environment precedence."""
    cfg_default = load_runtime_config(repo_root=repo_root, environ={})
    assert cfg_default.backend_type == "ascend950"
    assert cfg_default.execution_mode == "onboard"
    assert cfg_default.runtime_kind == "simpler"
    assert cfg_default.require_no_usersite is True
    assert cfg_default.build_jobs_max == 12
    assert cfg_default.build_jobs == 12
    assert cfg_default.logical_device_id == 0
    assert cfg_default.upstream_lock_path == repo_root / "upstream.lock"

    local_toml = tmp_path / "override.toml"
    local_toml.write_text(
        "[local]\ndevice_id = 1\nbuild_jobs = 6\nvisible_devices = \"2\"\n",
        encoding="utf-8",
    )
    cfg_override = load_runtime_config(
        repo_root=repo_root,
        environ={
            "AIL_CONFIG_FILE": str(local_toml),
            "AIL_BUILD_JOBS": "4",
        },
    )
    assert cfg_override.logical_device_id == 1
    assert cfg_override.build_jobs == 4
    assert cfg_override.visible_devices == "2"


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_r0_03_cli_config_subprocess_sanitized_json(
    run_cli_subprocess: Callable[..., CliRunOutcome],
) -> None:
    """T1-R0-03: Subprocess runners.doctor --cpu-only --json and config emit valid sanitized JSON."""
    res = run_cli_subprocess("runners.doctor", ["--cpu-only", "--json"])
    assert res.returncode == 0, res.stderr
    report = json.loads(res.stdout)
    assert report["mode"] == "cpu_only"
    assert report["overall_status"] == "PASS"
    payload = report["config"]
    assert payload["backend_type"] == "ascend950"
    assert payload["execution_mode"] == "onboard"
    assert payload["runtime_kind"] == "simpler"
    assert payload["require_no_usersite"] is True
    assert payload["evidence_dir_configured"] is True
    assert payload["upstream_lock_exists"] is True
    personal_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+")
    assert not personal_re.search(json.dumps(payload)), "Personal home path leaked in doctor config output"

    cfg_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from runners.config import load_runtime_config; "
            "print(json.dumps(load_runtime_config().to_sanitized_dict()))",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg_proc.returncode == 0, cfg_proc.stderr
    assert not personal_re.search(cfg_proc.stdout), "Personal home path leaked in sanitized config output"


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_r0_04_doctor_json_and_evidence_artifacts(
    run_cli_subprocess: Callable[..., CliRunOutcome],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-R0-04: Doctor --json writes doctor_latest.json, timestamped JSON, and dt_check.log."""
    sub_res = run_cli_subprocess(
        "runners.doctor",
        ["--json", "--evidence-dir", str(tmp_path / "cli_ev")],
    )
    assert sub_res.returncode == 0, sub_res.stderr
    parsed = json.loads(sub_res.stdout)
    assert parsed["overall_status"] == "PASS"
    r0_dir = tmp_path / "cli_ev" / "r0"
    assert (r0_dir / "doctor_latest.json").is_file()
    assert (r0_dir / "dt_check.log").is_file()
    assert list(r0_dir.glob("doctor_*.json"))

    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    inproc_ev = tmp_path / "inproc_ev"
    rc = run_doctor(
        ["--json", "--evidence-dir", str(inproc_ev)],
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert rc == 0
    latest = json.loads((inproc_ev / "r0" / "doctor_latest.json").read_text(encoding="utf-8"))
    assert latest["p0_dt"]["outcome"] == "NOT_RUN"
    assert latest["p0_dt"]["availability"] == "BLOCKED"
    assert latest["p0_dt"]["pr_count"] == 3


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_r0_05_makefile_targets_and_env_ordering(
    repo_root: Path,
) -> None:
    """T1-R0-05: Makefile keeps test-cpu/doctor offline and delegates NPU/probe targets to AgentGates."""
    cpu_dry = subprocess.run(
        ["make", "-n", "-C", str(repo_root), f"AIL_PYTHON={sys.executable}", "test-cpu"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cpu_dry.returncode == 0, cpu_dry.stderr
    assert "pytest" in cpu_dry.stdout
    assert "agent_gates" not in cpu_dry.stdout

    doc_dry = subprocess.run(
        [
            "make",
            "-n",
            "-C",
            str(repo_root),
            f"AIL_PYTHON={sys.executable}",
            "AIL_CPU_ONLY=1",
            "doctor",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert doc_dry.returncode == 0, doc_dry.stderr
    assert "runners.doctor" in doc_dry.stdout
    assert "--cpu-only" in doc_dry.stdout
    assert "agent_gates" not in doc_dry.stdout

    for target, gate_id in (
        ("test-npu", "ail-npu-device"),
        ("test-e2e", "ail-npu-e2e"),
        ("bench-mk", "ail-npu-megakernel"),
        ("probe-gdn", "ail-npu-gdn"),
    ):
        gate_dry = subprocess.run(
            [
                "make",
                "-n",
                "-C",
                str(repo_root),
                "AGENT_GATES_ROOT=/opt/agent-gates",
                f"AGENT_GATES_PYTHON={sys.executable}",
                "AIL_EVIDENCE_ROOT=/tmp/ev_root",
                "AIL_NPU_DEVICE_ID=2",
                target,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert gate_dry.returncode == 0, gate_dry.stderr
        assert "agent_gates" in gate_dry.stdout
        assert "run-pool" in gate_dry.stdout
        assert "--adapter ail-npu" in gate_dry.stdout
        assert gate_id in gate_dry.stdout
        assert "--evidence-root" in gate_dry.stdout
        assert "--device-pool" in gate_dry.stdout
        assert "--verify-requirements" in gate_dry.stdout


# ---------------------------------------------------------------------------
# Tier 2: F01 / R0 Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_r0_01_missing_malformed_and_bool_config_errors(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """T2-R0-01: Missing AIL_CONFIG_FILE, malformed TOML, and bool ints fail explicitly."""
    with pytest.raises(FileNotFoundError):
        load_runtime_config(
            repo_root=repo_root,
            environ={"AIL_CONFIG_FILE": str(tmp_path / "does_not_exist.toml")},
        )

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[local\ndevice_id = 0\n", encoding="utf-8")
    with pytest.raises(tomllib.TOMLDecodeError):
        load_runtime_config(repo_root=repo_root, environ={"AIL_CONFIG_FILE": str(bad_toml)})

    bool_dev = tmp_path / "bool_dev.toml"
    bool_dev.write_text("[local]\ndevice_id = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bool"):
        load_runtime_config(repo_root=repo_root, environ={"AIL_CONFIG_FILE": str(bool_dev)})

    bool_jobs = tmp_path / "bool_jobs.toml"
    bool_jobs.write_text("[local]\nbuild_jobs = false\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bool"):
        load_runtime_config(repo_root=repo_root, environ={"AIL_CONFIG_FILE": str(bool_jobs)})


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_r0_02_build_jobs_clamping_and_negative_device_id(
    repo_root: Path,
) -> None:
    """T2-R0-02: build_jobs clamps to 12, rejects <=0, and rejects negative device_id / cmake redaction."""
    clamped = load_runtime_config(repo_root=repo_root, environ={"AIL_BUILD_JOBS": "999"})
    assert clamped.build_jobs == 12

    for bad_jobs in ("0", "-3"):
        with pytest.raises(ValueError, match="build_jobs"):
            load_runtime_config(repo_root=repo_root, environ={"AIL_BUILD_JOBS": bad_jobs})

    with pytest.raises(ValueError, match="logical_device_id"):
        load_runtime_config(repo_root=repo_root, environ={"AIL_DEVICE_ID": "-1"})

    synthetic_home_cmake = "/".join(["", "home", "alice", "bin", "cmake"])
    redacted_cfg = load_runtime_config(
        repo_root=repo_root,
        environ={"AIL_CMAKE_BIN": synthetic_home_cmake},
    )
    sanitized = redacted_cfg.to_sanitized_dict()
    assert "alice" not in str(sanitized["cmake_bin"])
    assert ("/" + "home/") not in str(sanitized["cmake_bin"])


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_r0_03_pythonnousersite_and_usersite_leak_detection(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-R0-03: Missing PYTHONNOUSERSITE or ~/.local/lib/python on sys.path fails python_isolation."""
    cfg = load_runtime_config(repo_root=repo_root, environ={})

    monkeypatch.delenv("PYTHONNOUSERSITE", raising=False)
    res_unset = _check_python_isolation(cfg)
    assert res_unset.status == "FAIL"
    assert "PYTHONNOUSERSITE" in res_unset.detail

    monkeypatch.setenv("PYTHONNOUSERSITE", "0")
    res_zero = _check_python_isolation(cfg)
    assert res_zero.status == "FAIL"

    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    fake_user_site = "/".join(["", "tmp", ".local", "lib", "python3.12", "site-packages"])
    monkeypatch.setattr(sys, "path", [fake_user_site, *sys.path])
    res_leak = _check_python_isolation(cfg)
    assert res_leak.status == "FAIL"
    assert "User site-packages leaked" in res_leak.detail


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_r0_04_cann_shadowing_and_import_oserror_detection(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-R0-04: CANN site-packages shadowing and OSError during stack import fail doctor."""
    cann_home = "/data/pri/9.3.0-weekly/cann-9.3.0"
    assert is_shadowed_by_cann(f"{cann_home}/python/site-packages/pypto/__init__.py", cann_home)
    assert not is_shadowed_by_cann("/opt/venv/lib/python3.12/site-packages/pypto/__init__.py", cann_home)

    cfg = load_runtime_config(repo_root=repo_root, environ={})
    monkeypatch.setenv("ASCEND_HOME_PATH", cann_home)

    for shadowed_mod in ("pypto", "simpler", "ptoas"):
        def _fake_import(name: str, target: str = shadowed_mod) -> object:
            if name == target:
                return SimpleNamespace(
                    __file__=f"{cann_home}/python/site-packages/{name}/__init__.py"
                )
            return SimpleNamespace(__file__=f"/opt/venv/{name}/__init__.py")

        monkeypatch.setattr(importlib, "import_module", _fake_import)
        res = _check_hw_native_stack(cfg, strict_npu=True)
        assert res.status == "FAIL"
        assert f"{shadowed_mod} is shadowed" in res.detail

    def _raise_oserror(name: str) -> object:
        if name == "simpler":
            raise OSError("libascend_hal.so missing")
        return SimpleNamespace(__file__=f"/opt/venv/{name}/__init__.py")

    monkeypatch.setattr(importlib, "import_module", _raise_oserror)
    res_os = _check_hw_native_stack(cfg, strict_npu=False)
    assert res_os.status == "FAIL"
    assert "OSError" in res_os.detail


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_r0_05_strict_npu_failures_and_test_npu_exit_code(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-R0-05: Strict NPU rejects missing CANN/PTOAS, bad visible tokens, Alarm card, and OOB id."""
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")

    cfg_base = load_runtime_config(repo_root=repo_root, environ={"ASCEND_RT_VISIBLE_DEVICES": "2"})
    cann_fail = _check_cann_toolchain(cfg_base, strict_npu=True)
    assert cann_fail.status == "FAIL"
    assert "ASCEND_HOME_PATH" in cann_fail.detail

    cfg_comma = load_runtime_config(repo_root=repo_root, environ={"ASCEND_RT_VISIBLE_DEVICES": ","})
    comma_res, _, _ = _check_npu_and_dt(
        cfg_comma,
        strict_npu=True,
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert comma_res.status == "FAIL"
    assert "zero device tokens" in comma_res.detail

    cfg_alarm = load_runtime_config(repo_root=repo_root, environ={"ASCEND_RT_VISIBLE_DEVICES": "1"})
    alarm_res, _, _ = _check_npu_and_dt(
        cfg_alarm,
        strict_npu=True,
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert alarm_res.status == "FAIL"
    assert "Alarm" in alarm_res.detail

    cfg_oob = load_runtime_config(
        repo_root=repo_root,
        environ={"ASCEND_RT_VISIBLE_DEVICES": "2", "AIL_DEVICE_ID": "2"},
    )
    oob_res, _, _ = _check_npu_and_dt(
        cfg_oob,
        strict_npu=True,
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert oob_res.status == "FAIL"
    assert "out of range" in oob_res.detail

    monkeypatch.setenv("AIL_STRICT_NPU", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("AIL_EVIDENCE_DIR", str(tmp_path))
    assert run_doctor(["--json"], npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY) == 1

    if (repo_root / "tests" / "foundation").is_dir():
        dry_proc = subprocess.run(
            ["make", "-n", "-C", str(repo_root), "test-npu"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry_proc.returncode == 0, dry_proc.stderr
        assert "ail-npu-device" in dry_proc.stdout

        missing_ag = subprocess.run(
            [
                "make",
                "-s",
                "-C",
                str(repo_root),
                f"AGENT_GATES_PYTHON={tmp_path / 'missing_python'}",
                "test-npu",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert missing_ag.returncode != 0


# ---------------------------------------------------------------------------
# Tier 1: F07 / P0-DT Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_p0dt_01_parse_npu_inventory_multi_card() -> None:
    """T1-P0DT-01: parse_npu_inventory extracts NPU ID, model name, and health for multi-card tables."""
    devices = parse_npu_inventory(SAMPLE_NPU_SMI_PR_ONLY)
    assert len(devices) == 3
    assert [(d.npu_id, d.name, d.health) for d in devices] == [
        (0, "Ascend950PR", "OK"),
        (1, "Ascend950PR", "Alarm"),
        (2, "Ascend950PR", "OK"),
    ]


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_p0dt_02_pr_only_inventory_blocks_dt_without_substitution() -> None:
    """T1-P0DT-02: PR-only inventory yields NOT_RUN / BLOCKED and forbids PR->DT substitution."""
    devices = parse_npu_inventory(SAMPLE_NPU_SMI_PR_ONLY)
    dt_eval = evaluate_dt_availability(devices)
    assert dt_eval.dt_count == 0
    assert dt_eval.pr_count == 3
    assert dt_eval.outcome == "NOT_RUN"
    assert dt_eval.availability == "BLOCKED"
    assert "never substituted" in dt_eval.reason


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_p0dt_03_simulated_dt_inventory_ready() -> None:
    """T1-P0DT-03: Inventory containing >=1 Ascend950DT returns AVAILABLE / READY."""
    devices = parse_npu_inventory(SAMPLE_NPU_SMI_WITH_DT)
    dt_eval = evaluate_dt_availability(devices)
    assert dt_eval.dt_count == 1
    assert dt_eval.pr_count == 0
    assert dt_eval.outcome == "AVAILABLE"
    assert dt_eval.availability == "READY"


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_p0dt_04_cli_check_dt_writes_probe_log(
    run_cli_subprocess: Callable[..., CliRunOutcome],
    tmp_path: Path,
) -> None:
    """T1-P0DT-04: runners.doctor --dt-only runs without NPU and writes probe dt_check.log."""
    ev_dir = tmp_path / "dt_cli_ev"
    res = run_cli_subprocess(
        "runners.doctor",
        ["--dt-only", "--evidence-dir", str(ev_dir)],
    )
    assert res.returncode == 0, res.stderr
    assert "[P0-DT]" in res.stdout
    dt_log = ev_dir / "r0" / "dt_check.log"
    assert dt_log.is_file()
    text = dt_log.read_text(encoding="utf-8")
    assert "Case ID: P0-DT" in text
    assert "Class: probe" in text
    assert "Target: Ascend950DT" in text
    assert "NOT_RUN / BLOCKED" in text


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_p0dt_05_dt_only_never_fails_r0_on_pr_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-P0DT-05: run_doctor --dt-only on PR-only host exits 0 and keeps P0-DT separate."""
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    rc = run_doctor(
        ["--dt-only", "--json", "--evidence-dir", str(tmp_path)],
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert rc == 0
    report = json.loads((tmp_path / "r0" / "doctor_latest.json").read_text(encoding="utf-8"))
    assert report["overall_status"] == "PASS"
    assert report["p0_dt"]["outcome"] == "NOT_RUN"
    assert report["p0_dt"]["availability"] == "BLOCKED"


# ---------------------------------------------------------------------------
# Tier 2: F07 / P0-DT Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_p0dt_01_empty_npu_smi_inventory_blocked() -> None:
    """T2-P0DT-01: Empty npu-smi table yields 0 PR, 0 DT, and NOT_RUN / BLOCKED."""
    devices = parse_npu_inventory(SAMPLE_NPU_SMI_EMPTY)
    assert devices == []
    dt_eval = evaluate_dt_availability(devices)
    assert dt_eval.dt_count == 0
    assert dt_eval.pr_count == 0
    assert dt_eval.outcome == "NOT_RUN"
    assert dt_eval.availability == "BLOCKED"


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_p0dt_02_npu_smi_failure_warn_vs_strict_fail(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-P0DT-02: npu-smi execution failure yields WARN by default and FAIL under --strict-npu."""
    import runners.doctor as doctor_mod

    monkeypatch.setattr(doctor_mod, "_run_cmd", lambda cmd, **kw: (127, "npu-smi: not found"))
    cfg = load_runtime_config(repo_root=repo_root, environ={"ASCEND_RT_VISIBLE_DEVICES": "2"})

    res_warn, dt_warn, _ = _check_npu_and_dt(cfg, strict_npu=False, npu_smi_output=None)
    assert res_warn.status == "WARN"
    assert dt_warn.outcome == "NOT_RUN"
    assert dt_warn.availability == "BLOCKED"

    res_fail, dt_fail, _ = _check_npu_and_dt(cfg, strict_npu=True, npu_smi_output=None)
    assert res_fail.status == "FAIL"
    assert dt_fail.outcome == "NOT_RUN"


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_p0dt_03_dt_card_alarm_health_fails_visible_check(repo_root: Path) -> None:
    """T2-P0DT-03: Visible Ascend950DT card with Health=Alarm fails _check_npu_and_dt."""
    cfg = load_runtime_config(repo_root=repo_root, environ={"ASCEND_RT_VISIBLE_DEVICES": "0"})
    res, dt_eval, _ = _check_npu_and_dt(
        cfg,
        strict_npu=True,
        npu_smi_output=SAMPLE_NPU_SMI_DT_ALARM,
    )
    assert dt_eval.dt_count == 1
    assert res.status == "FAIL"
    assert "Alarm" in res.detail


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_p0dt_04_mixed_pr_and_dt_inventory_ready() -> None:
    """T2-P0DT-04: Mixed host (1 PR + 1 DT) counts both accurately and marks DT READY."""
    devices = parse_npu_inventory(SAMPLE_NPU_SMI_MIXED_PR_DT)
    dt_eval = evaluate_dt_availability(devices)
    assert dt_eval.pr_count == 1
    assert dt_eval.dt_count == 1
    assert dt_eval.outcome == "AVAILABLE"
    assert dt_eval.availability == "READY"


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_p0dt_05_npu_smi_strips_visible_devices_mask(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-P0DT-05: _check_npu_and_dt strips ASCEND_RT_VISIBLE_DEVICES before invoking npu-smi."""
    import runners.doctor as doctor_mod

    observed_envs: list[dict[str, str] | None] = []

    def _fake_run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str]:
        observed_envs.append(env)
        return 0, SAMPLE_NPU_SMI_MIXED_PR_DT

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(doctor_mod, "_run_cmd", _fake_run_cmd)
    cfg = load_runtime_config(repo_root=repo_root, environ={"ASCEND_RT_VISIBLE_DEVICES": "0"})
    res, dt_eval, _ = _check_npu_and_dt(cfg, strict_npu=False, npu_smi_output=None)

    assert len(observed_envs) == 1
    assert observed_envs[0] is not None
    assert "ASCEND_RT_VISIBLE_DEVICES" not in observed_envs[0]
    assert dt_eval.dt_count == 1
    assert res.status == "PASS"


# ---------------------------------------------------------------------------
# Tier 3: Cross-Feature Pairwise Combinations (2 CPU pairs)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
def test_t3_r0_x_t0_config_populates_valid_backend_target(
    repo_root: Path,
    run_cli_subprocess: Callable[..., CliRunOutcome],
) -> None:
    """T3 (R0 x T0): RuntimeConfig values construct a valid BackendTarget and CLI config stays sanitized."""
    cfg = load_runtime_config(
        repo_root=repo_root,
        environ={"ASCEND_RT_VISIBLE_DEVICES": "2", "AIL_DEVICE_ID": "0"},
    )
    mode = "onboard" if cfg.execution_mode == "onboard" else "sim"
    target = BackendTarget(
        backend_type=cfg.backend_type,
        execution_mode=mode,
        runtime_kind=cfg.runtime_kind,
        device_id=cfg.logical_device_id,
    )
    assert target.backend_type == "ascend950"
    assert target.execution_mode == "onboard"
    assert target.runtime_kind == "simpler"
    assert target.device_id == 0

    cli_res = run_cli_subprocess("runners.doctor", ["--cpu-only", "--json"], visible_devices="2")
    assert cli_res.returncode == 0
    cli_report = json.loads(cli_res.stdout)
    cli_json = cli_report["config"]
    assert cli_json["backend_type"] == target.backend_type
    assert cli_json["logical_device_id"] == target.device_id


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t3_r0_x_p0dt_strict_doctor_passes_pr_while_dt_blocked(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3 (R0 x P0-DT): Strict doctor passes healthy PR toolchain while P0-DT logs NOT_RUN / BLOCKED."""
    import runners.doctor as doctor_mod
    from runners.doctor import CheckResult

    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(
        doctor_mod,
        "_check_cann_toolchain",
        lambda cfg, *, strict_npu=False: CheckResult("cann_toolchain", "PASS", "mocked CANN A5 OK"),
    )
    monkeypatch.setattr(
        doctor_mod,
        "_check_hw_native_stack",
        lambda cfg, *, strict_npu: CheckResult("hw_native_stack", "PASS", "mocked stack OK"),
    )

    ev_dir = tmp_path / "strict_pr_ev"
    rc = run_doctor(
        ["--strict-npu", "--json", "--evidence-dir", str(ev_dir)],
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert rc == 0
    report = json.loads((ev_dir / "r0" / "doctor_latest.json").read_text(encoding="utf-8"))
    assert report["overall_status"] == "PASS"
    assert report["p0_dt"]["outcome"] == "NOT_RUN"
    assert report["p0_dt"]["availability"] == "BLOCKED"
    dt_log = (ev_dir / "r0" / "dt_check.log").read_text(encoding="utf-8")
    assert "NOT_RUN / BLOCKED" in dt_log
    assert "PR Device Count: 3" in dt_log
