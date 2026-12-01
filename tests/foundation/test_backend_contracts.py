"""CPU-only contract, handle-validation, shape-rejection, and poisoning FSM tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from ail.backends.pypto import PyPTOBackend, PyPTOBufferHandle, PyPTOCompiledProgramHandle
from ail.backends.pypto.dtypes import (
    compute_numeric_metrics,
    validate_bf16_gemm_shapes,
)
from ail.contracts.backend import (
    BackendTarget,
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    DeviceBackend,
    ProgramSpec,
)
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    InvalidBufferHandleError,
    UnsupportedShapeError,
)


@dataclass
class _FakeDeviceTensor:
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    buffer: object


class _FakeParamInfo:
    def __init__(self, name: str, direction: str, shape: tuple[int, ...] | None, dtype: str) -> None:
        self.name = name
        self.direction = direction
        self.shape = shape
        self.dtype = dtype


class _FakeRegHandle:
    def __init__(self, worker: _FakeWorker, compiled: Any) -> None:
        self._worker = worker
        self._compiled = compiled
        self.closed = False

    def unregister(self) -> None:
        self.closed = True

    def _mark_closed(self) -> None:
        self.closed = True

    def __call__(self, *args: Any) -> Any:
        if self.closed:
            raise RuntimeError("RegistrationHandle closed")
        return self._worker.run(self._compiled, *args)


class _FakeCompiledProgram:
    def __init__(self, output_dir: str, param_infos: tuple[_FakeParamInfo, ...], output_indices: tuple[int, ...]) -> None:
        self.output_dir = output_dir
        self.platform = "a5"
        self.runtime_name = "tensormap_and_ringbuffer"
        self.chip_callable = object()
        self._param_infos = param_infos
        self._output_indices = output_indices

    def _get_metadata(self) -> tuple[tuple[_FakeParamInfo, ...], tuple[int, ...], tuple[str, ...]]:
        return self._param_infos, self._output_indices, ()

    def _host_tensor_indices(self) -> tuple[int, ...]:
        return ()


class _FakeWorker:
    """In-memory fake ChipWorker for deterministic CPU contract testing."""

    def __init__(self, *, fixed_ptr: int | None = None, fail_on_run: bool = False) -> None:
        self.aicpu_dlopen_count = 0
        self.host_dlopen_count = 0
        self.closed = False
        self.fail_on_run = fail_on_run
        self._fixed_ptr = fixed_ptr
        self._next_ptr = 0x10000
        self._storage: dict[int, torch.Tensor] = {}
        self._live_tensors: dict[int, _FakeDeviceTensor] = {}
        self._cids: set[int] = set()
        self.run_calls: list[tuple[Any, ...]] = []

    def register(self, compiled: _FakeCompiledProgram) -> _FakeRegHandle:
        cid = id(compiled.chip_callable)
        if cid not in self._cids:
            self._cids.add(cid)
            self.aicpu_dlopen_count += 1
        return _FakeRegHandle(self, compiled)

    def alloc_tensor(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        init: torch.Tensor | None = None,
        worker_id: int = 0,
        exportable: bool = False,
    ) -> _FakeDeviceTensor:
        assert exportable is False
        if self._fixed_ptr is not None:
            ptr = self._fixed_ptr
        else:
            ptr = self._next_ptr
            self._next_ptr += 0x1000
        tensor = init.clone().contiguous() if init is not None else torch.empty(shape, dtype=dtype)
        nbytes = tensor.numel() * tensor.element_size()
        dt = _FakeDeviceTensor(
            data_ptr=ptr,
            shape=tuple(shape),
            dtype=dtype,
            nbytes=nbytes,
            buffer=object(),
        )
        self._storage[ptr] = tensor
        self._live_tensors[ptr] = dt
        return dt

    def free_tensor(self, dt: _FakeDeviceTensor, *, worker_id: int = 0) -> None:
        if self._live_tensors.get(dt.data_ptr) is not dt:
            raise ValueError("ABA or unknown tensor")
        del self._live_tensors[dt.data_ptr]
        del self._storage[dt.data_ptr]

    def copy_to(self, dst_dev_ptr: int, src_host_ptr: int, nbytes: int, *, worker_id: int = 0) -> None:
        buf = self._storage[dst_dev_ptr]
        raw = (torch.ByteStorage.from_buffer  # unused branch guard
               if False else None)
        del raw
        import ctypes

        arr = (ctypes.c_ubyte * nbytes).from_address(src_host_ptr)
        copied = torch.tensor(list(arr), dtype=torch.uint8).view(buf.dtype).reshape(buf.shape)
        buf.copy_(copied)

    def copy_from(self, dst_host_ptr: int, src_dev_ptr: int, nbytes: int, *, worker_id: int = 0) -> None:
        import ctypes

        buf = self._storage[src_dev_ptr].contiguous().view(torch.uint8).reshape(-1)
        dst = (ctypes.c_ubyte * nbytes).from_address(dst_host_ptr)
        ctypes.memmove(dst, buf.data_ptr(), nbytes)

    def run(self, compiled: _FakeCompiledProgram, *args: Any) -> Any:
        self.run_calls.append(args)
        if self.fail_on_run:
            raise RuntimeError("507015 AICore execution timeout")
        # Simple add emulation: arg[2] = arg[0] + arg[1]
        if len(args) >= 3:
            t0 = self._storage[args[0].data_ptr] if isinstance(args[0], _FakeDeviceTensor) else args[0]
            t1 = self._storage[args[1].data_ptr] if isinstance(args[1], _FakeDeviceTensor) else args[1]
            out_val = t0 + t1
            if isinstance(args[2], _FakeDeviceTensor):
                self._storage[args[2].data_ptr].copy_(out_val)
                if isinstance(args[2].__dict__, dict):
                    args[2].__dict__["_pypto_wire_tensor"] = object()
            else:
                args[2].copy_(out_val)
        for a in args:
            if isinstance(a, _FakeDeviceTensor):
                a.__dict__.setdefault("_pypto_wire_tensor", object())
        return None

    def close(self) -> None:
        self.closed = True
        self._live_tensors.clear()
        self._storage.clear()


def _make_fake_jit_add(tmp_path: Path) -> Any:
    class _FakeJIT:
        def compile(self, *sample_args: Any, config: Any = None) -> _FakeCompiledProgram:
            shape = tuple(sample_args[0].shape)
            infos = (
                _FakeParamInfo("a", "In", shape, "fp32"),
                _FakeParamInfo("b", "In", shape, "fp32"),
                _FakeParamInfo("out", "Out", shape, "fp32"),
            )
            return _FakeCompiledProgram(str(tmp_path / "compiled"), infos, (2,))

    return _FakeJIT()


@pytest.mark.cpu
def test_protocol_conformance_and_encapsulation(tmp_path: Path) -> None:
    worker = _FakeWorker()
    backend = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "simpler", 0),
        compile_root=tmp_path,
        worker_factory=lambda _t, _r: worker,
    )
    try:
        assert isinstance(backend, DeviceBackend)
        spec = ProgramSpec("p_add", "vec_add", "fp32", (4, 4))
        prog = backend.compile(
            spec,
            _make_fake_jit_add(tmp_path),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        assert isinstance(prog, CompiledProgramHandle)
        assert isinstance(prog, PyPTOCompiledProgramHandle)
        assert prog.execution_path == "a5/tensormap_and_ringbuffer"
        assert prog.is_registered is False

        reg_prog = backend.register(prog)
        assert reg_prog.is_registered is True
        assert backend.stats()["aicpu_dlopen_count"] == 1

        buf = backend.alloc_buffer(BufferSpec((4, 4), "fp32", "state"), slot_id=1)
        assert isinstance(buf, BufferHandle)
        assert isinstance(buf, PyPTOBufferHandle)
        assert buf.is_valid is True
        assert not hasattr(buf, "device_tensor")
        assert not hasattr(buf, "data_ptr")
        assert not hasattr(prog, "compiled_program")
        assert not hasattr(prog, "registration_handle")
    finally:
        backend.close()
    assert worker.closed is True


@pytest.mark.cpu
def test_runtime_kind_and_target_mapping(tmp_path: Path) -> None:
    seen: list[str] = []

    def factory(_target: BackendTarget, runtime_name: str) -> _FakeWorker:
        seen.append(runtime_name)
        return _FakeWorker()

    for rk, expected in (
        ("simpler", "tensormap_and_ringbuffer"),
        ("tensormap_and_ringbuffer", "tensormap_and_ringbuffer"),
        ("percounter", "percounter"),
        ("host_build_graph", "host_build_graph"),
    ):
        b = PyPTOBackend(
            BackendTarget("ascend950", "onboard", rk, 0),
            compile_root=tmp_path,
            worker_factory=factory,
        )
        b.close()
    assert seen == [
        "tensormap_and_ringbuffer",
        "tensormap_and_ringbuffer",
        "percounter",
        "host_build_graph",
    ]

    with pytest.raises(CompilationError, match="runtime_kind"):
        PyPTOBackend(
            BackendTarget("ascend950", "onboard", "unknown_rt", 0),
            compile_root=tmp_path,
            worker_factory=factory,
        )

    with pytest.raises(CompilationError, match="backend_type"):
        PyPTOBackend(
            BackendTarget("cuda", "onboard", "simpler", 0),
            compile_root=tmp_path,
            worker_factory=factory,
        )


@pytest.mark.cpu
def test_handle_rejection_freed_raw_aba_foreign(tmp_path: Path) -> None:
    # Force fixed device pointer so ABA reuse reuses the exact same ptr
    w1 = _FakeWorker(fixed_ptr=0xABCD0000)
    b1 = PyPTOBackend(compile_root=tmp_path / "b1", worker_factory=lambda _t, _r: w1)
    w2 = _FakeWorker()
    b2 = PyPTOBackend(compile_root=tmp_path / "b2", worker_factory=lambda _t, _r: w2)

    try:
        prog = b1.compile(
            ProgramSpec("p_add", "vec_add", "fp32", (4, 4)),
            _make_fake_jit_add(tmp_path),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        b1.register(prog)

        # 1. Freed handle rejection
        h1 = b1.alloc_buffer(BufferSpec((4, 4), "fp32", "io"), init_data=torch.ones(4, 4))
        assert h1.is_valid is True
        b1.free_buffer(h1)
        assert h1.is_valid is False

        with pytest.raises(InvalidBufferHandleError):
            b1.free_buffer(h1)
        with pytest.raises(InvalidBufferHandleError):
            b1.copy_h2d(h1, torch.ones(4, 4))
        with pytest.raises(InvalidBufferHandleError):
            b1.copy_d2h(h1)
        with pytest.raises(InvalidBufferHandleError):
            b1.reset_buffer(h1, 0.0)
        with pytest.raises(InvalidBufferHandleError):
            b1.run(prog, [h1, h1], [h1])

        # 2. ABA-stale handle rejection (h2 gets same ptr 0xABCD0000)
        h2 = b1.alloc_buffer(BufferSpec((4, 4), "fp32", "io"), init_data=torch.ones(4, 4))
        assert h2.is_valid is True
        assert h1.is_valid is False
        with pytest.raises(InvalidBufferHandleError):
            b1.free_buffer(h1)
        with pytest.raises(InvalidBufferHandleError):
            b1.copy_d2h(h1)
        with pytest.raises(InvalidBufferHandleError):
            b1.run(prog, [h1, h2], [h2])

        # 3. Raw stub handle rejection
        raw_stub = SimpleNamespace(
            handle_id="fake",
            shape=(4, 4),
            dtype="fp32",
            slot_id=0,
            is_valid=True,
        )
        with pytest.raises(InvalidBufferHandleError):
            b1.free_buffer(raw_stub)  # type: ignore[arg-type]
        with pytest.raises(InvalidBufferHandleError):
            b1.run(prog, [raw_stub, h2], [h2])  # type: ignore[list-item]

        # 4. Foreign handle rejection
        foreign = b2.alloc_buffer(BufferSpec((4, 4), "fp32", "io"), init_data=torch.ones(4, 4))
        with pytest.raises(InvalidBufferHandleError, match="Foreign"):
            b1.free_buffer(foreign)
        with pytest.raises(InvalidBufferHandleError, match="Foreign"):
            b1.copy_d2h(foreign)
        with pytest.raises(InvalidBufferHandleError, match="Foreign"):
            b1.run(prog, [foreign, h2], [h2])
    finally:
        b1.close()
        b2.close()


@pytest.mark.cpu
def test_shape_dtype_and_bf16_gemm_contract_rejection(tmp_path: Path) -> None:
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: _FakeWorker())
    try:
        with pytest.raises(UnsupportedShapeError):
            b.alloc_buffer(BufferSpec((4, 4), "fp64_bad", "io"))
        buf = b.alloc_buffer(BufferSpec((4, 4), "fp32", "io"))
        with pytest.raises(UnsupportedShapeError):
            b.copy_h2d(buf, torch.zeros((4, 8), dtype=torch.float32))
        with pytest.raises(UnsupportedShapeError):
            b.copy_h2d(buf, torch.zeros((4, 4), dtype=torch.bfloat16))
        with pytest.raises(UnsupportedShapeError):
            b.copy_h2d(buf, [[1.0]])

        prog = b.compile(
            ProgramSpec("p_add", "vec_add", "fp32", (4, 4)),
            _make_fake_jit_add(tmp_path),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        with pytest.raises(UnsupportedShapeError):
            b.run(prog, [torch.zeros(4, 8), buf], [buf])

        # Valid BF16 GEMM aligned and boundary shapes
        assert validate_bf16_gemm_shapes((64, 64), (64, 64), (64, 64), require_aligned_mn=True) == (
            64,
            64,
            64,
        )
        assert validate_bf16_gemm_shapes((17, 128), (128, 24), (17, 24), require_aligned_mn=False) == (
            17,
            128,
            24,
        )

        # Out-of-contract BF16 GEMM shapes -> UnsupportedShapeError
        with pytest.raises(UnsupportedShapeError, match="K % 16"):
            validate_bf16_gemm_shapes((17, 20), (20, 24))
        with pytest.raises(UnsupportedShapeError, match="2D"):
            validate_bf16_gemm_shapes((1, 16, 16), (16, 16))
        with pytest.raises(UnsupportedShapeError, match="mismatch"):
            validate_bf16_gemm_shapes((16, 64), (32, 64))
        with pytest.raises(UnsupportedShapeError, match="multiples of 16"):
            validate_bf16_gemm_shapes((17, 64), (64, 64), require_aligned_mn=True)
        with pytest.raises(UnsupportedShapeError, match="bf16 inputs"):
            validate_bf16_gemm_shapes((64, 64), (64, 64), a_dtype="fp32")
    finally:
        b.close()


@pytest.mark.cpu
def test_poisoning_fsm_and_resident_copy_accounting(tmp_path: Path) -> None:
    worker = _FakeWorker(fail_on_run=False)
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: worker)
    try:
        prog = b.compile(
            ProgramSpec("p_add", "vec_add", "fp32", (4, 4)),
            _make_fake_jit_add(tmp_path),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        b.register(prog)
        a = b.alloc_buffer(BufferSpec((4, 4), "fp32", "io"), init_data=torch.ones(4, 4))
        w = b.alloc_buffer(BufferSpec((4, 4), "fp32", "weight"), init_data=np.full((4, 4), 2.0, dtype=np.float32))
        out = b.alloc_buffer(BufferSpec((4, 4), "fp32", "state", zero_init=True))

        stats_before = b.stats()
        res = b.run(prog, [a, w], [out])
        assert res.copy_bytes_h2d == 0
        assert res.copy_bytes_d2h == 0
        assert res.metadata["wire_tensor_cached"] is True
        stats_after = b.stats()
        assert stats_after["h2d_count"] == stats_before["h2d_count"]
        assert stats_after["d2h_count"] == stats_before["d2h_count"]
        assert torch.allclose(b.copy_d2h(out), torch.full((4, 4), 3.0))

        # Trigger failure -> worker becomes poisoned & buffers invalidated
        worker.fail_on_run = True
        with pytest.raises(BackendError):
            b.run(prog, [a, w], [out])

        assert b.stats()["poisoned"] is True
        assert b.stats()["active_buffers"] == 0
        assert a.is_valid is False
        assert w.is_valid is False
        assert out.is_valid is False
        assert prog.is_registered is False

        with pytest.raises(DevicePoisonedError):
            b.run(prog, [a, w], [out])
        with pytest.raises(DevicePoisonedError):
            b.alloc_buffer(BufferSpec((4, 4), "fp32", "io"))
        with pytest.raises(DevicePoisonedError):
            b.copy_d2h(out)
        with pytest.raises(DevicePoisonedError):
            b.reset_buffer(out, 0.0)
        with pytest.raises(DevicePoisonedError):
            b.free_buffer(a)
        with pytest.raises(DevicePoisonedError):
            b.register(prog)
    finally:
        b.close()

    metrics = compute_numeric_metrics(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]))
    assert metrics["max_abs_err"] == 0.0
    assert metrics["cosine_sim"] == pytest.approx(1.0)
