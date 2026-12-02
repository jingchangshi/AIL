"""E2E tests for T0 shared backend contracts, TLA boundary, and CPU oracle self-checks."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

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


# ---------------------------------------------------------------------------
# Tier 1: F02 / T0 Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_t0_01_backend_target_program_buffer_specs_happy_path() -> None:
    """T1-T0-01: Valid BackendTarget, ProgramSpec, and BufferSpec across modes and roles."""
    for mode in ("onboard", "sim"):
        target = BackendTarget("ascend950", mode, "simpler", 0)
        assert target.execution_mode == mode
        assert target.device_id == 0

    prog = ProgramSpec(
        program_id="e2e-gemm-0",
        kernel_name="bf16_gemm",
        dtype="bf16",
        shape_bucket=(128, 256, 128),
        extra_key=("rint", "slot1"),
    )
    assert prog.shape_bucket == (128, 256, 128)
    assert prog.extra_key == ("rint", "slot1")

    for role in ("weight", "state", "io"):
        for zero_init in (False, True):
            buf = BufferSpec((64, 128), "bf16", role, zero_init=zero_init)
            assert buf.role == role
            assert buf.zero_init is zero_init


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_t0_02_execution_result_and_profile_trace_contract() -> None:
    """T1-T0-02: ExecutionResult and ProfileTrace capture full timing, bytes, and metadata."""
    trace = ProfileTrace(
        compile_time_ms=12.5,
        init_time_ms=3.2,
        transfer_time_ms=0.8,
        steady_state_ms=0.14,
        task_count=4,
        raw_trace_path="evidence/mk1/trace.json",
    )
    result = ExecutionResult(
        outputs={"out": [1.0, 2.0]},
        host_time_ms=0.45,
        device_time_ms=0.14,
        copy_bytes_h2d=4096,
        copy_bytes_d2h=0,
        metadata={"execution_path": "onboard:simpler", "resident": True},
        profile=trace,
    )
    assert result.profile == trace
    assert result.copy_bytes_h2d == 4096
    assert result.copy_bytes_d2h == 0
    assert result.metadata["resident"] is True


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_t0_03_ail_error_hierarchy_inheritance() -> None:
    """T1-T0-03: All contract error classes inherit from BackendError -> AILError -> Exception."""
    assert issubclass(AILError, Exception)
    assert issubclass(BackendError, AILError)
    for exc_cls in (
        CompilationError,
        UnsupportedShapeError,
        InvalidBufferHandleError,
        DevicePoisonedError,
    ):
        assert issubclass(exc_cls, BackendError)
        assert issubclass(exc_cls, AILError)
        err = exc_cls("diagnostic")
        assert isinstance(err, BackendError)
        assert isinstance(err, AILError)


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_t0_04_runtime_checkable_protocols_conformance() -> None:
    """T1-T0-04: Compliant buffer, compiled program, and backend implementations satisfy protocols."""

    class CompliantBuffer:
        handle_id = "h-001"
        shape = (128, 128)
        dtype = "bf16"
        slot_id = 0
        is_valid = True

    class CompliantProgram:
        program_id = "p-001"
        compile_dir = "build/p-001"
        execution_path = "onboard:simpler"
        is_registered = True

    class CompliantBackend:
        def compile(self, spec: ProgramSpec, callable_fn: Any, sample_args: tuple[Any, ...], **kwargs: Any) -> CompiledProgramHandle:
            return CompliantProgram()

        def register(self, program: CompiledProgramHandle) -> CompiledProgramHandle:
            return program

        def unregister(self, program: CompiledProgramHandle) -> None:
            return None

        def alloc_buffer(self, spec: BufferSpec, *, slot_id: int = 0, init_data: Any = None) -> BufferHandle:
            return CompliantBuffer()

        def free_buffer(self, handle: BufferHandle) -> None:
            return None

        def copy_h2d(self, handle: BufferHandle, host_array: Any) -> None:
            return None

        def copy_d2h(self, handle: BufferHandle) -> Any:
            return []

        def reset_buffer(self, handle: BufferHandle, value: float = 0.0) -> None:
            return None

        def run(self, program: CompiledProgramHandle, inputs: Any, outputs: Any = None) -> ExecutionResult:
            return ExecutionResult(
                outputs={"out": []},
                host_time_ms=0.1,
                device_time_ms=None,
                copy_bytes_h2d=0,
                copy_bytes_d2h=0,
            )

        def stats(self) -> BackendStats:
            return {"aicpu_dlopen_count": 0, "poisoned": False}

        def close(self) -> None:
            return None

    assert isinstance(CompliantBuffer(), BufferHandle)
    assert isinstance(CompliantProgram(), CompiledProgramHandle)
    assert isinstance(CompliantBackend(), DeviceBackend)


@pytest.mark.e2e
@pytest.mark.cpu
def test_t1_t0_05_t0_boundary_ast_and_zero_p1_shells(repo_root: Path) -> None:
    """T1-T0-05: Contracts remain free of backend/oracle/TLA imports and forbidden P1+ directories."""
    forbidden_imports = {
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
    contract_files = list((repo_root / "ail" / "contracts").glob("*.py")) + [
        repo_root / "ail" / "__init__.py"
    ]
    assert len(contract_files) >= 3
    for path in contract_files:
        source = path.read_text(encoding="utf-8")
        assert "type: ignore" not in source
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports
                    assert not alias.name.startswith("ail.backends")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports
                assert not node.module.startswith("ail.backends")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast"

    for shell_dir in (
        repo_root / "ail" / "backends" / "tla",
        repo_root / "ail" / "serving",
        repo_root / "ail" / "runtime",
        repo_root / "ail" / "collaboration",
        repo_root / "ail" / "compiler",
    ):
        assert not shell_dir.exists(), f"Out-of-scope P1+ shell directory found: {shell_dir}"
    models_dir = repo_root / "ail" / "models"
    if models_dir.exists():
        subdirs = sorted(p.name for p in models_dir.iterdir() if p.is_dir() and p.name != "__pycache__")
        assert subdirs == ["qwen3_8_gdn"], f"Unexpected model directories in P1: {subdirs}"


# ---------------------------------------------------------------------------
# Tier 2: F02 / T0 Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_t0_01_backend_target_rejects_invalid_fields_and_bool() -> None:
    """T2-T0-01: BackendTarget rejects blank strings, invalid execution_mode, negative/bool device_id."""
    with pytest.raises(ValueError, match="backend_type"):
        BackendTarget("   ", "onboard", "simpler", 0)
    with pytest.raises(ValueError, match="runtime_kind"):
        BackendTarget("ascend950", "onboard", "", 0)
    with pytest.raises(ValueError, match="execution_mode"):
        BackendTarget("ascend950", "dryrun", "simpler", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device_id"):
        BackendTarget("ascend950", "onboard", "simpler", -1)
    with pytest.raises(ValueError, match="device_id"):
        BackendTarget("ascend950", "onboard", "simpler", True)  # type: ignore[arg-type]


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_t0_02_program_spec_rejects_empty_and_nonpositive_dims() -> None:
    """T2-T0-02: ProgramSpec rejects blank strings and zero/negative/bool shape_bucket dims."""
    with pytest.raises(ValueError, match="program_id"):
        ProgramSpec("", "add", "fp32", (16, 16))
    with pytest.raises(ValueError, match="kernel_name"):
        ProgramSpec("p1", "  ", "fp32", (16, 16))
    with pytest.raises(ValueError, match="dtype"):
        ProgramSpec("p1", "add", "", (16, 16))
    with pytest.raises(ValueError, match="shape_bucket"):
        ProgramSpec("p1", "add", "fp32", (16, 0))
    with pytest.raises(ValueError, match="shape_bucket"):
        ProgramSpec("p1", "add", "fp32", (True, 16))  # type: ignore[arg-type]


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_t0_03_buffer_spec_rejects_invalid_shape_dtype_role() -> None:
    """T2-T0-03: BufferSpec rejects empty/non-positive/bool shapes, blank dtype, and invalid roles."""
    with pytest.raises(ValueError, match="shape"):
        BufferSpec((), "bf16", "io")
    with pytest.raises(ValueError, match="shape"):
        BufferSpec((16, 0), "bf16", "io")
    with pytest.raises(ValueError, match="shape"):
        BufferSpec((False, 16), "bf16", "state")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dtype"):
        BufferSpec((16, 16), "  ", "weight")
    with pytest.raises(ValueError, match="role"):
        BufferSpec((16, 16), "bf16", "scratch")  # type: ignore[arg-type]


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_t0_04_frozen_contract_dataclasses_reject_mutation() -> None:
    """T2-T0-04: Mutating frozen contract dataclasses raises FrozenInstanceError."""
    target = BackendTarget("ascend950", "onboard", "simpler", 0)
    spec = ProgramSpec("p1", "add", "fp32", (16, 16))
    buf = BufferSpec((16, 16), "bf16", "weight")
    trace = ProfileTrace(steady_state_ms=0.1)
    res = ExecutionResult(outputs={}, host_time_ms=0.2, device_time_ms=None, copy_bytes_h2d=0, copy_bytes_d2h=0)

    with pytest.raises(FrozenInstanceError):
        target.device_id = 2  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        spec.dtype = "fp16"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        buf.role = "io"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        trace.task_count = 5  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        res.copy_bytes_h2d = 128  # type: ignore[misc]


@pytest.mark.e2e
@pytest.mark.cpu
def test_t2_t0_05_incomplete_candidates_fail_protocol_checks() -> None:
    """T2-T0-05: Objects missing required protocol attributes/methods fail isinstance() checks."""

    class IncompleteBuffer:
        handle_id = "h"
        shape = (4, 4)
        dtype = "fp32"
        slot_id = 0
        # missing is_valid

    class IncompleteProgram:
        program_id = "p"
        compile_dir = "d"
        execution_path = "onboard"
        # missing is_registered

    class IncompleteBackend:
        def compile(self, *args: Any, **kwargs: Any) -> Any:
            return None

        # missing run, alloc_buffer, stats, close, etc.

    assert not isinstance(IncompleteBuffer(), BufferHandle)
    assert not isinstance(IncompleteProgram(), CompiledProgramHandle)
    assert not isinstance(IncompleteBackend(), DeviceBackend)
