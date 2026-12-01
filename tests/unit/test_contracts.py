"""CPU unit tests for AIL contracts, T0 boundary isolation, config, and doctor."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import importlib
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ail.contracts import (
    AILError,
    BackendError,
    BackendStats,
    BackendTarget,
    BufferHandle,
    BufferSpec,
    CompilationError,
    CompiledProgramHandle,
    DeviceBackend,
    DevicePoisonedError,
    ExecutionResult,
    InvalidBufferHandleError,
    ProfileTrace,
    ProgramSpec,
    UnsupportedShapeError,
)
from runners import cli as runners_cli
from runners.config import load_runtime_config
from runners.doctor import (
    _check_cann_toolchain,
    _check_hw_native_stack,
    _check_npu_and_dt,
    evaluate_dt_availability,
    is_shadowed_by_cann,
    parse_npu_inventory,
    run_doctor,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_CONTRACT_IMPORTS = {
    "pypto",
    "pypto_pro",
    "simpler",
    "simpler_setup",
    "torch",
    "torch_npu",
    "numpy",
    "acl",
    "tla",
    "triton",
    "ail.backends",
}

SAMPLE_NPU_SMI_PR_ONLY = """
+------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1                 Version: 25.7.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     | Ascend950PR      | OK            | 90.0        61                0    / 0             |
|       | 0000:0E:00.0     | 0             | 0    / 0          4000 / 65536                     |
+===========================+===============+====================================================+
| 1     | Ascend950PR      | Alarm         | 75.0        58                0    / 0             |
|       | 0000:55:00.0     | 0             | 0    / 0          2500 / 65536                     |
+===========================+===============+====================================================+
"""


@pytest.mark.cpu
def test_contracts_have_no_forbidden_imports_or_workarounds() -> None:
    contract_files = [
        REPO_ROOT / "ail" / "__init__.py",
        REPO_ROOT / "ail" / "contracts" / "__init__.py",
        REPO_ROOT / "ail" / "contracts" / "errors.py",
        REPO_ROOT / "ail" / "contracts" / "backend.py",
    ]
    for file_path in contract_files:
        source = file_path.read_text(encoding="utf-8")
        assert "type: ignore" not in source, f"Found type: ignore in {file_path}"
        tree = ast.parse(source, filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_CONTRACT_IMPORTS
                    assert not alias.name.startswith("ail.backends")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_CONTRACT_IMPORTS
                assert not node.module.startswith("ail.backends")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast", f"cast() prohibited in {file_path}"


@pytest.mark.cpu
def test_t0_boundary_no_tla_or_future_shells() -> None:
    forbidden_dirs = [
        REPO_ROOT / "ail" / "backends" / "tla",
        REPO_ROOT / "ail" / "serving",
        REPO_ROOT / "ail" / "runtime",
        REPO_ROOT / "ail" / "models",
        REPO_ROOT / "ail" / "collaboration",
        REPO_ROOT / "ail" / "compiler",
    ]
    for directory in forbidden_dirs:
        assert not directory.exists(), f"Forbidden P0/T0 directory exists: {directory}"


@pytest.mark.cpu
def test_error_hierarchy() -> None:
    assert issubclass(BackendError, AILError)
    for exc_cls in (
        CompilationError,
        UnsupportedShapeError,
        InvalidBufferHandleError,
        DevicePoisonedError,
    ):
        assert issubclass(exc_cls, BackendError)
        assert issubclass(exc_cls, AILError)


@pytest.mark.cpu
def test_contract_dataclasses_frozen_and_validated() -> None:
    target = BackendTarget(
        backend_type="ascend950",
        execution_mode="onboard",
        runtime_kind="simpler",
        device_id=0,
    )
    with pytest.raises(FrozenInstanceError):
        target.device_id = 1  # type: ignore[misc]

    with pytest.raises(ValueError, match="execution_mode"):
        BackendTarget("ascend950", "invalid", "simpler", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device_id"):
        BackendTarget("ascend950", "onboard", "simpler", -1)

    spec = ProgramSpec("p1", "vec_add", "fp32", (16, 64))
    with pytest.raises(FrozenInstanceError):
        spec.dtype = "bf16"  # type: ignore[misc]
    with pytest.raises(ValueError, match="shape_bucket"):
        ProgramSpec("p1", "vec_add", "fp32", (16, 0))

    buf = BufferSpec((8, 16), "bf16", "state", zero_init=True)
    with pytest.raises(FrozenInstanceError):
        buf.zero_init = False  # type: ignore[misc]
    with pytest.raises(ValueError, match="role"):
        BufferSpec((8, 16), "bf16", "scratch")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        BufferSpec((), "bf16", "io")
    with pytest.raises(ValueError, match="shape"):
        BufferSpec((8, -1), "bf16", "io")

    trace = ProfileTrace(steady_state_ms=0.25, task_count=3)
    res = ExecutionResult(
        outputs={"out": [1.0, 2.0]},
        host_time_ms=1.5,
        device_time_ms=0.5,
        copy_bytes_h2d=0,
        copy_bytes_d2h=8,
        metadata={"path": "onboard"},
        profile=trace,
    )
    assert res.profile == trace
    with pytest.raises(FrozenInstanceError):
        res.host_time_ms = 2.0  # type: ignore[misc]


@pytest.mark.cpu
def test_protocol_conformance_with_stubs() -> None:
    class StubBuffer:
        handle_id = "buf-0"
        shape = (4, 4)
        dtype = "fp32"
        slot_id = 0
        is_valid = True

    class StubProgram:
        program_id = "prog-0"
        compile_dir = "/tmp/none"
        execution_path = "onboard"
        is_registered = False

    class StubBackend:
        def compile(self, spec, callable_fn, sample_args, **kwargs):
            return StubProgram()

        def register(self, program):
            return program

        def unregister(self, program):
            return None

        def alloc_buffer(self, spec, *, slot_id=0, init_data=None):
            return StubBuffer()

        def free_buffer(self, handle):
            return None

        def copy_h2d(self, handle, host_array):
            return None

        def copy_d2h(self, handle):
            return []

        def reset_buffer(self, handle, value=0.0):
            return None

        def run(self, program, inputs, outputs=None):
            return ExecutionResult(
                outputs={},
                host_time_ms=0.0,
                device_time_ms=None,
                copy_bytes_h2d=0,
                copy_bytes_d2h=0,
            )

        def stats(self) -> BackendStats:
            return {"aicpu_dlopen_count": 0, "poisoned": False}

        def close(self):
            return None

    assert isinstance(StubBuffer(), BufferHandle)
    assert isinstance(StubProgram(), CompiledProgramHandle)
    assert isinstance(StubBackend(), DeviceBackend)


@pytest.mark.cpu
def test_config_loading_and_no_personal_paths() -> None:
    cfg = load_runtime_config(
        repo_root=REPO_ROOT,
        environ={
            "AIL_EVIDENCE_DIR": "/var/tmp/ail_ev",
            "ASCEND_RT_VISIBLE_DEVICES": "0",
        },
    )
    assert cfg.backend_type == "ascend950"
    assert cfg.execution_mode == "onboard"
    assert cfg.logical_device_id == 0
    assert cfg.evidence_dir == Path("/var/tmp/ail_ev")
    assert cfg.visible_devices == "0"

    tracked_dirs = [
        REPO_ROOT / "ail",
        REPO_ROOT / "configs",
        REPO_ROOT / "runners",
        REPO_ROOT / "tests",
    ]
    tracked_files = [
        REPO_ROOT / "Makefile",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "README.md",
        REPO_ROOT / "upstream.lock",
    ]
    for directory in tracked_dirs:
        if directory.exists():
            tracked_files.extend(
                p
                for p in directory.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
            )
    personal_home_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+")
    for file_path in tracked_files:
        text = file_path.read_text(encoding="utf-8")
        assert not personal_home_re.search(text), f"Personal home path found in {file_path}"


@pytest.mark.cpu
def test_cann_shadowing_detection() -> None:
    cann_home = "/data/pri/9.3.0-weekly/cann-9.3.0"
    cann_pypto = "/data/pri/9.3.0-weekly/cann-9.3.0/python/site-packages/pypto/__init__.py"
    venv_pypto = "/opt/ail_deps/pypto/python/pypto/__init__.py"
    assert is_shadowed_by_cann(cann_pypto, cann_home) is True
    assert is_shadowed_by_cann(venv_pypto, cann_home) is False


@pytest.mark.cpu
def test_p0_dt_evaluation_and_doctor_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    devices = parse_npu_inventory(SAMPLE_NPU_SMI_PR_ONLY)
    assert len(devices) == 2
    dt_eval = evaluate_dt_availability(devices)
    assert dt_eval.dt_count == 0
    assert dt_eval.pr_count == 2
    assert dt_eval.outcome == "NOT_RUN"
    assert dt_eval.availability == "BLOCKED"

    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setenv("AIL_EVIDENCE_DIR", str(tmp_path))
    rc = run_doctor(
        ["--dt-only", "--evidence-dir", str(tmp_path)],
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert rc == 0
    assert (tmp_path / "r0" / "doctor_latest.json").is_file()
    dt_log = (tmp_path / "r0" / "dt_check.log").read_text(encoding="utf-8")
    assert "Case ID: P0-DT" in dt_log
    assert "NOT_RUN / BLOCKED" in dt_log


@pytest.mark.cpu
def test_contract_rejects_bool_for_integer_fields() -> None:
    with pytest.raises(ValueError, match="device_id"):
        BackendTarget("ascend950", "onboard", "simpler", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device_id"):
        BackendTarget("ascend950", "onboard", "simpler", False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape_bucket"):
        ProgramSpec("p1", "vec_add", "fp32", (True, 16))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        BufferSpec((False, 16), "bf16", "io")  # type: ignore[arg-type]


@pytest.mark.cpu
def test_doctor_hw_stack_catches_oserror_and_all_cann_shadowing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_runtime_config(repo_root=REPO_ROOT, environ={})
    cann_home = "/data/pri/9.3.0-weekly/cann-9.3.0"
    monkeypatch.setenv("ASCEND_HOME_PATH", cann_home)

    def raise_oserror(name: str) -> object:
        if name == "pypto":
            raise OSError("libprofapi.so: cannot open shared object file")
        return SimpleNamespace(__file__=f"/opt/venv/{name}/__init__.py")

    monkeypatch.setattr(importlib, "import_module", raise_oserror)
    res_os = _check_hw_native_stack(cfg, strict_npu=False)
    assert res_os.status == "FAIL"
    assert "libprofapi.so" in res_os.detail

    for shadowed_mod in ("pypto", "simpler", "ptoas"):
        def fake_import(name: str, target: str = shadowed_mod) -> object:
            if name == target:
                return SimpleNamespace(
                    __file__=f"{cann_home}/python/site-packages/{name}/__init__.py"
                )
            return SimpleNamespace(__file__=f"/opt/venv/{name}/__init__.py")

        monkeypatch.setattr(importlib, "import_module", fake_import)
        res = _check_hw_native_stack(cfg, strict_npu=True)
        assert res.status == "FAIL"
        assert f"{shadowed_mod} is shadowed by CANN site-packages" in res.detail


@pytest.mark.cpu
def test_doctor_strict_npu_cann_and_visible_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    cfg = load_runtime_config(
        repo_root=REPO_ROOT,
        environ={"ASCEND_RT_VISIBLE_DEVICES": "0"},
    )

    warn_res = _check_cann_toolchain(cfg, strict_npu=False)
    assert warn_res.status == "WARN"
    fail_res = _check_cann_toolchain(cfg, strict_npu=True)
    assert fail_res.status == "FAIL"
    assert "ASCEND_HOME_PATH" in fail_res.detail
    assert "PTOAS executable not found" in fail_res.detail

    # Missing ASCEND_RT_VISIBLE_DEVICES tokens (e.g. ",") must FAIL
    cfg_empty_tokens = load_runtime_config(
        repo_root=REPO_ROOT,
        environ={"ASCEND_RT_VISIBLE_DEVICES": ","},
    )
    res_empty, _, _ = _check_npu_and_dt(
        cfg_empty_tokens,
        strict_npu=True,
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert res_empty.status == "FAIL"
    assert "zero device tokens" in res_empty.detail

    # Out-of-range logical_device_id against visible device list must FAIL
    cfg_oob = load_runtime_config(
        repo_root=REPO_ROOT,
        environ={"ASCEND_RT_VISIBLE_DEVICES": "0", "AIL_DEVICE_ID": "1"},
    )
    res_oob, _, _ = _check_npu_and_dt(
        cfg_oob,
        strict_npu=True,
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert res_oob.status == "FAIL"
    assert "out of range" in res_oob.detail

    # CLI with AIL_STRICT_NPU=1 and missing CANN/PTOAS must return nonzero
    monkeypatch.setenv("AIL_STRICT_NPU", "1")
    monkeypatch.delenv("PTOAS_ROOT", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("AIL_EVIDENCE_DIR", str(tmp_path))
    rc = run_doctor(["--json"], npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY)
    assert rc == 1


@pytest.mark.cpu
def test_config_toml_ints_bounds_missing_file_and_cmake_redaction(
    tmp_path: Path,
) -> None:
    local_cfg = tmp_path / "local.toml"
    local_cfg.write_text(
        "[local]\ndevice_id = 3\nbuild_jobs = 5\n",
        encoding="utf-8",
    )
    cfg = load_runtime_config(
        repo_root=REPO_ROOT,
        environ={"AIL_CONFIG_FILE": str(local_cfg)},
    )
    assert cfg.logical_device_id == 3
    assert cfg.build_jobs == 5

    # Reject bool in TOML [local]
    bool_cfg = tmp_path / "bool.toml"
    bool_cfg.write_text("[local]\ndevice_id = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bool"):
        load_runtime_config(repo_root=REPO_ROOT, environ={"AIL_CONFIG_FILE": str(bool_cfg)})

    bool_jobs_cfg = tmp_path / "bool_jobs.toml"
    bool_jobs_cfg.write_text("[local]\nbuild_jobs = false\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bool"):
        load_runtime_config(repo_root=REPO_ROOT, environ={"AIL_CONFIG_FILE": str(bool_jobs_cfg)})

    # build_jobs clamping & < 1 error
    clamped = load_runtime_config(repo_root=REPO_ROOT, environ={"AIL_BUILD_JOBS": "999"})
    assert clamped.build_jobs == clamped.build_jobs_max == 12
    with pytest.raises(ValueError, match="build_jobs"):
        load_runtime_config(repo_root=REPO_ROOT, environ={"AIL_BUILD_JOBS": "0"})

    # Explicit nonexistent AIL_CONFIG_FILE raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_runtime_config(
            repo_root=REPO_ROOT,
            environ={"AIL_CONFIG_FILE": str(tmp_path / "missing.toml")},
        )

    # Sanitize cmake_bin containing user home directory without leaking personal paths
    fake_cmake = "/".join(["", "home", "testuser", "tools", "cmake"])
    cfg_cmake = load_runtime_config(
        repo_root=REPO_ROOT,
        environ={"AIL_CMAKE_BIN": fake_cmake},
    )
    sanitized = cfg_cmake.to_sanitized_dict()
    assert "testuser" not in str(sanitized["cmake_bin"])
    assert ("/" + "home/") not in str(sanitized["cmake_bin"])

    home_cmake = str(Path.home() / "tools" / "cmake")
    cfg_home_cmake = load_runtime_config(
        repo_root=REPO_ROOT,
        environ={"AIL_CMAKE_BIN": home_cmake},
    )
    sanitized_home = cfg_home_cmake.to_sanitized_dict()
    assert str(sanitized_home["cmake_bin"]).startswith("<home>/")


@pytest.mark.cpu
def test_makefile_run_with_env_prepends_venv_bin_before_cann(tmp_path: Path) -> None:
    cann_bin = tmp_path / "cann" / "bin"
    venv_bin = tmp_path / "venv" / "bin"
    cann_bin.mkdir(parents=True)
    venv_bin.mkdir(parents=True)

    cann_ptoas = cann_bin / "ptoas"
    cann_ptoas.write_text("#!/bin/sh\necho 0.76\n", encoding="utf-8")
    cann_ptoas.chmod(0o755)

    venv_ptoas = venv_bin / "ptoas"
    venv_ptoas.write_text("#!/bin/sh\necho 0.79\n", encoding="utf-8")
    venv_ptoas.chmod(0o755)

    # Symlink real python interpreter into fake venv_bin so sysconfig works
    fake_py = venv_bin / "python"
    fake_py.symlink_to(sys.executable)

    cann_setup = tmp_path / "set_env.sh"
    cann_setup.write_text(f'export PATH="{cann_bin}:$PATH"\n', encoding="utf-8")

    proc = subprocess.run(
        [
            "make",
            "-s",
            "--no-print-directory",
            "-C",
            str(REPO_ROOT),
            f"AIL_PYTHON={fake_py}",
            f"AIL_CANN_SETUP={cann_setup}",
            "--eval=check-ptoas-path:\n\t@$(RUN_WITH_ENV)\n\tcommand -v ptoas",
            "check-ptoas-path",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert str(venv_ptoas) in proc.stdout.splitlines()


@pytest.mark.cpu
def test_cli_run_unit_uses_repo_root_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        recorded["cmd"] = cmd
        recorded["cwd"] = kwargs.get("cwd")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runners_cli.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    rc = runners_cli.main(["run-unit"])
    assert rc == 0
    assert recorded["cwd"] == str(REPO_ROOT)
    cmd_list = recorded["cmd"]
    assert isinstance(cmd_list, list)
    assert str(REPO_ROOT / "tests" / "unit") in cmd_list
