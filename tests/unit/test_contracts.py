"""CPU unit tests for AIL contracts and T0 boundary isolation."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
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
