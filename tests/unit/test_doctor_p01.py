"""CPU unit tests for P0.1 doctor --cpu-only isolation and upstream.lock digest checks."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import runners.doctor as doctor_mod
from runners.config import load_runtime_config
from runners.doctor import CheckResult, _check_hw_native_stack, run_doctor

SAMPLE_NPU_SMI_PR_ONLY = """
+------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1                 Version: 25.7.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 2     | Ascend950PR      | OK            | 65.0        42                0    / 0             |
|       | 0000:8B:00.0     | 0             | 0    / 0          128  / 65536                     |
+===========================+===============+====================================================+
"""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _create_mock_deps_and_lock(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    repo_root = tmp_path / "repo"
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "configs" / "p0_default.toml").write_text(
        Path(__file__).resolve().parents[2].joinpath("configs", "p0_default.toml").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )

    deps_dir = tmp_path / "deps"
    pypto_dir = deps_dir / "pypto"
    simpler_dir = pypto_dir / "runtime"
    pto_isa_dir = simpler_dir / "build" / "pto-isa"
    pypto_lib_dir = deps_dir / "pypto-lib"

    for d in (pypto_dir, simpler_dir, pto_isa_dir, pypto_lib_dir):
        d.mkdir(parents=True, exist_ok=True)
        (d / ".git").mkdir(exist_ok=True)

    commits = {
        "pypto": "1111111111111111111111111111111111111111",
        "simpler": "2222222222222222222222222222222222222222",
        "pto_isa": "3333333333333333333333333333333333333333",
        "pypto_lib": "4444444444444444444444444444444444444444",
    }

    build_lib = simpler_dir / "build" / "lib"
    build_lib.mkdir(parents=True, exist_ok=True)
    runtimes = ("host_build_graph", "percounter", "tensormap_and_ringbuffer")
    for rt in runtimes:
        rt_dir = build_lib / "a5" / "onboard" / rt
        rt_dir.mkdir(parents=True, exist_ok=True)
        (rt_dir / "libhost_runtime.so").write_bytes(b"ELF")

    build_json_bytes = (
        json.dumps(
            {
                "actual_checkout_commit": commits["pto_isa"],
                "required_commit_from_pin": commits["pto_isa"],
                "runtime_artifacts": {f"a5/onboard/{rt}": {} for rt in runtimes},
            }
        ).encode("utf-8")
    )
    (build_lib / "pto_isa_build.json").write_bytes(build_json_bytes)
    build_json_sha = _sha256_bytes(build_json_bytes)

    patch_file = (
        simpler_dir
        / "src"
        / "a5"
        / "platform"
        / "onboard"
        / "host"
        / "ccu_domain_registration_hcomm.cpp"
    )
    patch_file.parent.mkdir(parents=True, exist_ok=True)
    patch_file.write_text(
        "CcuResult ready_definition() {\n    namespace ccu = hcomm::ccu;\n    return 0;\n}\n",
        encoding="utf-8",
    )

    wheel_name = "ptoas-0.79-cp312-cp312-manylinux_2_34_x86_64.whl"
    wheel_bytes = b"mock-ptoas-wheel-payload"
    (deps_dir / wheel_name).write_bytes(wheel_bytes)
    wheel_sha = _sha256_bytes(wheel_bytes)

    lock_text = f"""
schema_version = 1
generated_utc = "2026-12-02T00:00:00Z"

[components.pypto]
commit = "{commits['pypto']}"

[components.simpler]
commit = "{commits['simpler']}"
built_runtimes = ["host_build_graph", "percounter", "tensormap_and_ringbuffer"]
built_commit_stamp = "{commits['simpler']}"
pto_isa_build_json_sha256 = "{build_json_sha}"

[components.pto_isa]
commit = "{commits['pto_isa']}"

[components.ptoas]
version = "v0.79"
artifact_name = "{wheel_name}"
artifact_sha256 = "{wheel_sha}"

[components.pypto_lib]
commit = "{commits['pypto_lib']}"
"""
    (repo_root / "upstream.lock").write_text(lock_text.strip() + "\n", encoding="utf-8")
    return repo_root, deps_dir, pypto_lib_dir, commits


@pytest.mark.cpu
def test_doctor_cpu_only_skips_cann_hw_stack_and_npu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setenv("AIL_STRICT_NPU", "1")
    monkeypatch.setenv("AIL_EVIDENCE_DIR", str(tmp_path / "ev"))

    def _forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("Must not be called in --cpu-only mode")

    monkeypatch.setattr(doctor_mod, "_check_cann_toolchain", _forbidden)
    monkeypatch.setattr(doctor_mod, "_check_hw_native_stack", _forbidden)
    monkeypatch.setattr(doctor_mod, "_check_npu_and_dt", _forbidden)

    rc = run_doctor(["--cpu-only", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "cpu_only"
    assert payload["overall_status"] == "PASS"
    assert [c["name"] for c in payload["checks"]] == ["python_isolation"]
    assert payload["p0_dt"]["outcome"] == "NOT_RUN"
    assert payload["p0_dt"]["availability"] == "BLOCKED"
    assert "loaded_runtime" not in payload
    assert (tmp_path / "ev" / "r0" / "doctor_latest.json").is_file()
    assert not (tmp_path / "ev" / "r0" / "dt_check.log").exists()

    # Keyword argument form also skips CANN/NPU checks.
    rc_kw = run_doctor(["--json"], cpu_only=True)
    assert rc_kw == 0
    payload_kw = json.loads(capsys.readouterr().out)
    assert payload_kw["mode"] == "cpu_only"

    with pytest.raises(SystemExit):
        run_doctor(["--cpu-only", "--strict-npu"])
    with pytest.raises(SystemExit):
        run_doctor(["--cpu-only", "--dt-only"])


@pytest.mark.cpu
def test_doctor_full_emits_loaded_runtime_and_verifies_lock_and_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root, deps_dir, pypto_lib_dir, commits = _create_mock_deps_and_lock(tmp_path)

    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setenv("AIL_REPO_ROOT", str(repo_root))
    monkeypatch.setenv("AIL_DEPS_DIR", str(deps_dir))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("ASCEND_HOME_PATH", "/opt/cann-mock")
    monkeypatch.setattr(sys, "path", [str(pypto_lib_dir), *sys.path])

    def _fake_import(name: str) -> object:
        versions = {"torch": "2.10.0+cpu", "pypto": "0.1.0", "simpler": "0.2.0", "ptoas": "0.79"}
        if name in versions:
            return SimpleNamespace(
                __file__=f"/opt/ail_venv/lib/python3.12/site-packages/{name}/__init__.py",
                __version__=versions[name],
            )
        raise ImportError(name)

    def _fake_run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str]:
        if cmd[:2] == ["git", "-C"] and cmd[3:] == ["rev-parse", "HEAD"]:
            repo_path = Path(cmd[2]).resolve()
            if repo_path == (deps_dir / "pypto").resolve():
                return 0, commits["pypto"]
            if repo_path == (deps_dir / "pypto" / "runtime").resolve():
                return 0, commits["simpler"]
            if repo_path == (deps_dir / "pypto" / "runtime" / "build" / "pto-isa").resolve():
                return 0, commits["pto_isa"]
            if repo_path == pypto_lib_dir.resolve():
                return 0, commits["pypto_lib"]
        return 1, f"unexpected command: {cmd}"

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    monkeypatch.setattr(doctor_mod, "_run_cmd", _fake_run_cmd)
    monkeypatch.setattr(
        doctor_mod,
        "_check_cann_toolchain",
        lambda cfg, *, strict_npu=False: CheckResult(
            "cann_toolchain",
            "PASS",
            "mocked CANN ok",
            metadata={"ptoas_exe": "/opt/ail_venv/bin/ptoas", "ptoas_version_output": "ptoas 0.79"},
        ),
    )

    rc = run_doctor(["--strict-npu", "--json"], npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "strict_npu"
    assert payload["overall_status"] == "PASS"

    lr = payload["loaded_runtime"]
    assert lr["python_version"] == sys.version.split()[0]
    assert lr["python_executable"] == sys.executable
    assert lr["torch_version"] == "2.10.0+cpu"
    assert lr["pypto_version"] == "0.1.0"
    assert lr["simpler_version"] == "0.2.0"
    assert lr["ptoas_cli_path"] == "/opt/ail_venv/bin/ptoas"
    assert lr["ptoas_cli_version"] == "ptoas 0.79"
    assert lr["pypto_lib_path"] == str(pypto_lib_dir.resolve())
    assert lr["pypto_lib_commit"] == commits["pypto_lib"]
    assert lr["pto_isa_build_json_matches"] is True
    assert lr["built_commit_stamp_matches"] is True
    assert lr["ptoas_wheel"]["matches"] is True
    assert lr["simpler_cann930_patch"]["ok"] is True
    assert all(info["ok"] for info in lr["built_runtimes"].values())


@pytest.mark.cpu
def test_doctor_detects_lock_digest_runtime_and_simpler_patch_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root, deps_dir, pypto_lib_dir, commits = _create_mock_deps_and_lock(tmp_path)
    monkeypatch.setenv("ASCEND_HOME_PATH", "/opt/cann-mock")
    monkeypatch.setattr(sys, "path", [str(pypto_lib_dir), *sys.path])

    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: SimpleNamespace(
            __file__=f"/opt/ail_venv/{name}/__init__.py",
            __version__="1.0",
        ),
    )

    def _run_git(cmd: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str]:
        if cmd[:2] == ["git", "-C"] and cmd[3:] == ["rev-parse", "HEAD"]:
            repo_path = Path(cmd[2]).resolve()
            if repo_path == (deps_dir / "pypto").resolve():
                return 0, commits["pypto"]
            if repo_path == (deps_dir / "pypto" / "runtime").resolve():
                return 0, commits["simpler"]
            if repo_path == (deps_dir / "pypto" / "runtime" / "build" / "pto-isa").resolve():
                return 0, commits["pto_isa"]
            if repo_path == pypto_lib_dir.resolve():
                return 0, commits["pypto_lib"]
        return 1, "unknown"

    monkeypatch.setattr(doctor_mod, "_run_cmd", _run_git)

    cfg = load_runtime_config(
        repo_root=repo_root,
        environ={"AIL_DEPS_DIR": str(deps_dir)},
    )

    # 1. Missing wheel is non-fatal when wheel is not in deps_dir.
    wheel_path = deps_dir / "ptoas-0.79-cp312-cp312-manylinux_2_34_x86_64.whl"
    wheel_bytes = wheel_path.read_bytes()
    wheel_path.unlink()
    res_no_wheel = _check_hw_native_stack(cfg, strict_npu=True)
    assert res_no_wheel.status == "PASS"
    assert res_no_wheel.metadata["ptoas_wheel"]["present"] is False

    # 2. Tampered wheel SHA-256 fails.
    wheel_path.write_bytes(b"corrupted-wheel")
    res_bad_wheel = _check_hw_native_stack(cfg, strict_npu=True)
    assert res_bad_wheel.status == "FAIL"
    assert "ptoas wheel SHA-256 mismatch" in res_bad_wheel.detail
    wheel_path.write_bytes(wheel_bytes)

    # 3. Tampered pto_isa_build.json fails.
    build_json = deps_dir / "pypto" / "runtime" / "build" / "lib" / "pto_isa_build.json"
    orig_build_json = build_json.read_bytes()
    build_json.write_text('{"runtime_artifacts": {}}', encoding="utf-8")
    res_bad_json = _check_hw_native_stack(cfg, strict_npu=True)
    assert res_bad_json.status == "FAIL"
    assert "pto_isa_build.json SHA-256 mismatch" in res_bad_json.detail
    build_json.write_bytes(orig_build_json)

    # 4. Unpatched Simpler CANN 9.3.0 file fails.
    patch_file = (
        deps_dir
        / "pypto"
        / "runtime"
        / "src"
        / "a5"
        / "platform"
        / "onboard"
        / "host"
        / "ccu_domain_registration_hcomm.cpp"
    )
    orig_patch = patch_file.read_text(encoding="utf-8")
    patch_file.write_text("namespace ccu = AscendC::ccu;\n", encoding="utf-8")
    res_bad_patch = _check_hw_native_stack(cfg, strict_npu=True)
    assert res_bad_patch.status == "FAIL"
    assert "Simpler CANN 9.3.0 compatibility patch" in res_bad_patch.detail
    patch_file.write_text(orig_patch, encoding="utf-8")

    # 5. Missing built runtime fails under strict_npu.
    percounter_so = (
        deps_dir / "pypto" / "runtime" / "build" / "lib" / "a5" / "onboard" / "percounter" / "libhost_runtime.so"
    )
    percounter_so.unlink()
    res_missing_rt = _check_hw_native_stack(cfg, strict_npu=True)
    assert res_missing_rt.status == "FAIL"
    assert "Missing built simpler runtime 'percounter'" in res_missing_rt.detail
    percounter_so.write_bytes(b"ELF")

    # 6. Mismatched built_commit_stamp fails.
    lock_path = repo_root / "upstream.lock"
    lock_path.write_text(
        lock_path.read_text(encoding="utf-8").replace(
            f'built_commit_stamp = "{commits["simpler"]}"',
            'built_commit_stamp = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"',
        ),
        encoding="utf-8",
    )
    res_bad_stamp = _check_hw_native_stack(cfg, strict_npu=True)
    assert res_bad_stamp.status == "FAIL"
    assert "simpler built_commit_stamp mismatch" in res_bad_stamp.detail
