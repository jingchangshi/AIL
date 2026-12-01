"""CPU-only contract, handle-validation, shape-rejection, and poisoning FSM tests."""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
import warnings

import numpy as np
import pytest
import torch

from ail.backends.pypto import PyPTOBackend, PyPTOBufferHandle, PyPTOCompiledProgramHandle
from ail.backends.pypto.dtypes import (
    compute_numeric_metrics,
    to_host_torch_tensor,
    validate_bf16_gemm_shapes,
)
from ail.backends.pypto.kernels import (
    make_bf16_gemm_aligned_kernel,
    make_bf16_gemm_boundary_kernel,
    make_timeout_fault_kernel,
    make_vec_add_kernel,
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
    def __init__(
        self,
        output_dir: str,
        param_infos: tuple[_FakeParamInfo, ...],
        output_indices: tuple[int, ...],
        *,
        return_types: tuple[Any, ...] = (),
    ) -> None:
        self.output_dir = output_dir
        self.platform = "a5"
        self.runtime_name = "tensormap_and_ringbuffer"
        self.chip_callable = object()
        self._param_infos = param_infos
        self._output_indices = output_indices
        self._return_types = return_types

    def _get_metadata(self) -> tuple[tuple[_FakeParamInfo, ...], tuple[int, ...], tuple[Any, ...]]:
        return self._param_infos, self._output_indices, self._return_types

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
        import ctypes

        buf = self._storage[dst_dev_ptr]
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
        # Simple add emulation: arg[2] = arg[0] + arg[1], or scalar param (a, out, n_iters)
        if len(args) >= 3:
            if (
                len(compiled._param_infos) >= 3
                and getattr(compiled._param_infos[2], "shape", None) is None
            ):
                t0 = self._storage[args[0].data_ptr] if isinstance(args[0], _FakeDeviceTensor) else args[0]
                out_val = t0 + float(args[2])
                if isinstance(args[1], _FakeDeviceTensor):
                    self._storage[args[1].data_ptr].copy_(out_val)
                else:
                    args[1].copy_(out_val)
            else:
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


@pytest.mark.cpu
def test_bf16_gemm_n1_rejected_and_n2_allowed() -> None:
    with pytest.raises(UnsupportedShapeError, match="N >= 2"):
        validate_bf16_gemm_shapes((1, 16), (16, 1))
    with pytest.raises(UnsupportedShapeError, match="N >= 2"):
        validate_bf16_gemm_shapes((17, 64), (64, 1), (17, 1))
    with pytest.raises(UnsupportedShapeError, match="N >= 2"):
        make_bf16_gemm_boundary_kernel(1, 16, 1, out_dtype="bf16")
    with pytest.raises(UnsupportedShapeError, match="N >= 2"):
        make_bf16_gemm_boundary_kernel(16, 16, 1, out_dtype="fp32")
    with pytest.raises(UnsupportedShapeError, match="N >= 2"):
        make_bf16_gemm_aligned_kernel(16, 16, 1)

    assert validate_bf16_gemm_shapes((1, 16), (16, 2), (1, 2), require_aligned_mn=False) == (
        1,
        16,
        2,
    )


@pytest.mark.cpu
def test_recompile_same_program_id_invalidates_superseded_registration(tmp_path: Path) -> None:
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: _FakeWorker())
    try:
        spec = ProgramSpec("dup_id", "vec_add", "fp32", (4, 4))
        sample = (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4))
        p1 = b.compile(spec, _make_fake_jit_add(tmp_path), sample)
        b.register(p1)
        assert p1.is_registered is True

        p2 = b.compile(spec, _make_fake_jit_add(tmp_path), sample)
        assert p1.is_registered is False
        assert p2.is_registered is False

        b.register(p2)
        assert p2.is_registered is True
        assert p1.is_registered is False

        with pytest.raises(CompilationError, match="Unknown compiled program"):
            b.run(p1, [torch.ones(4, 4), torch.ones(4, 4)], [torch.zeros(4, 4)])
    finally:
        b.close()


@pytest.mark.cpu
def test_host_array_strides_readonly_and_non_contiguous_output_writeback(tmp_path: Path) -> None:
    # 1. Negative-stride & strided numpy arrays convert cleanly without ValueError
    base_np = np.arange(16, dtype=np.float32).reshape(4, 4)
    neg_np = base_np[::-1, :]
    t_neg = to_host_torch_tensor(neg_np, expected_shape=(4, 4), expected_dtype="fp32")
    assert t_neg.is_contiguous()
    torch.testing.assert_close(t_neg, torch.from_numpy(np.ascontiguousarray(neg_np)))

    # 2. Read-only numpy array converts cleanly without PyTorch UserWarning
    ro_np = np.ones((4, 4), dtype=np.float32)
    ro_np.flags.writeable = False
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        t_ro = to_host_torch_tensor(ro_np, expected_shape=(4, 4), expected_dtype="fp32")
    assert t_ro.is_contiguous()
    torch.testing.assert_close(t_ro, torch.ones((4, 4), dtype=torch.float32))

    # 3. Unsupported numpy dtypes raise UnsupportedShapeError (not raw TypeError/ValueError)
    with pytest.raises(UnsupportedShapeError):
        to_host_torch_tensor(np.zeros((2, 2), dtype=np.complex64))
    with pytest.raises(UnsupportedShapeError):
        to_host_torch_tensor(np.array([["a", "b"], ["c", "d"]]))

    # 4. Non-contiguous torch/numpy outputs + InOut writeback & read-only rejection in run()
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: _FakeWorker())
    try:
        prog = b.compile(
            ProgramSpec("p_add_nc", "vec_add", "fp32", ()),
            _make_fake_jit_add(tmp_path),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        b.register(prog)

        a = np.full((4, 4), 2.0, dtype=np.float32)
        b_arr = np.full((4, 4), 5.0, dtype=np.float32)

        # Read-only numpy output must be rejected
        out_ro = np.zeros((4, 4), dtype=np.float32)
        out_ro.flags.writeable = False
        with pytest.raises(UnsupportedShapeError, match="read-only"):
            b.run(prog, [a, b_arr], [out_ro])

        # Non-contiguous torch output view must be updated in-place
        backing_torch = torch.zeros((4, 8), dtype=torch.float32)
        out_nc_torch = backing_torch[:, :4]
        assert not out_nc_torch.is_contiguous()
        res_t = b.run(prog, [a, b_arr], [out_nc_torch])
        torch.testing.assert_close(out_nc_torch, torch.full((4, 4), 7.0))
        torch.testing.assert_close(res_t.outputs["out"], torch.full((4, 4), 7.0))
        torch.testing.assert_close(backing_torch[:, 4:], torch.zeros((4, 4)))

        # Non-contiguous strided numpy output must be updated in-place
        backing_np = np.zeros((4, 8), dtype=np.float32)
        out_nc_np = backing_np[:, ::2]
        assert not out_nc_np.flags.c_contiguous
        b.run(prog, [a, b_arr], [out_nc_np])
        np.testing.assert_allclose(out_nc_np, np.full((4, 4), 7.0, dtype=np.float32))
        np.testing.assert_allclose(backing_np[:, 1::2], np.zeros((4, 4), dtype=np.float32))

        # Negative-stride numpy output must be updated in-place
        backing_neg = np.zeros((4, 4), dtype=np.float32)
        out_neg_np = backing_neg[::-1, :]
        b.run(prog, [a, b_arr], [out_neg_np])
        np.testing.assert_allclose(out_neg_np, np.full((4, 4), 7.0, dtype=np.float32))

        # InOut slot in inputs: read-only rejected, non-contiguous written back
        class _FakeJITInOut:
            def compile(self, *sample_args: Any, config: Any = None) -> _FakeCompiledProgram:
                shape = tuple(sample_args[0].shape)
                infos = (
                    _FakeParamInfo("a", "In", shape, "fp32"),
                    _FakeParamInfo("b", "In", shape, "fp32"),
                    _FakeParamInfo("state", "InOut", shape, "fp32"),
                )
                return _FakeCompiledProgram(str(tmp_path / "compiled_inout"), infos, (2,))

        prog_inout = b.compile(
            ProgramSpec("p_inout", "state_add", "fp32", ()),
            _FakeJITInOut(),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        b.register(prog_inout)

        inout_ro = np.zeros((4, 4), dtype=np.float32)
        inout_ro.flags.writeable = False
        with pytest.raises(UnsupportedShapeError, match="read-only"):
            b.run(prog_inout, [a, b_arr, inout_ro])

        inout_backing = torch.zeros((4, 8), dtype=torch.float32)
        inout_nc = inout_backing[:, :4]
        res_io = b.run(prog_inout, [a, b_arr, inout_nc])
        torch.testing.assert_close(inout_nc, torch.full((4, 4), 7.0))
        torch.testing.assert_close(res_io.outputs["state"], torch.full((4, 4), 7.0))
    finally:
        b.close()


@pytest.mark.cpu
def test_empty_shape_bucket_reset_buffer_validation_and_scalar_ndarray(tmp_path: Path) -> None:
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: _FakeWorker())
    try:
        # 1. Empty ProgramSpec.shape_bucket=() is permitted by compile()
        prog_empty = b.compile(
            ProgramSpec("empty_bucket", "vec_add", "fp32", ()),
            _make_fake_jit_add(tmp_path),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        assert prog_empty.program_id == "empty_bucket"

        # 2. reset_buffer() validation on integer and bool buffers
        buf_i32 = b.alloc_buffer(BufferSpec((4, 4), "int32", "io"))
        for bad_val in (float("nan"), float("inf"), float("-inf"), 1e30, True, "0"):
            with pytest.raises(UnsupportedShapeError):
                b.reset_buffer(buf_i32, bad_val)  # type: ignore[arg-type]
        b.reset_buffer(buf_i32, -7)
        torch.testing.assert_close(b.copy_d2h(buf_i32), torch.full((4, 4), -7, dtype=torch.int32))

        buf_u8 = b.alloc_buffer(BufferSpec((4, 4), "uint8", "io"))
        with pytest.raises(UnsupportedShapeError):
            b.reset_buffer(buf_u8, -1)
        with pytest.raises(UnsupportedShapeError):
            b.reset_buffer(buf_u8, 256)
        b.reset_buffer(buf_u8, 42)
        torch.testing.assert_close(b.copy_d2h(buf_u8), torch.full((4, 4), 42, dtype=torch.uint8))

        buf_bool = b.alloc_buffer(BufferSpec((4, 4), "bool", "io"))
        with pytest.raises(UnsupportedShapeError):
            b.reset_buffer(buf_bool, float("nan"))

        # Float buffers still accept finite and IEEE-754 non-finite values
        buf_fp32 = b.alloc_buffer(BufferSpec((4, 4), "fp32", "io"))
        b.reset_buffer(buf_fp32, -3.5)
        torch.testing.assert_close(b.copy_d2h(buf_fp32), torch.full((4, 4), -3.5))
        b.reset_buffer(buf_fp32, float("nan"))
        assert torch.isnan(b.copy_d2h(buf_fp32)).all()

        # 3. Scalar IR parameter rejects both torch.Tensor and np.ndarray
        class _FakeJITScalar:
            def compile(self, *sample_args: Any, config: Any = None) -> _FakeCompiledProgram:
                shape = tuple(sample_args[0].shape)
                infos = (
                    _FakeParamInfo("a", "In", shape, "fp32"),
                    _FakeParamInfo("out", "Out", shape, "fp32"),
                    _FakeParamInfo("n_iters", "In", None, "int32"),
                )
                return _FakeCompiledProgram(str(tmp_path / "compiled_scalar"), infos, (1,))

        prog_scalar = b.compile(
            ProgramSpec("p_scalar", "scalar_add", "fp32", (4, 4)),
            _FakeJITScalar(),
            (torch.zeros(4, 4), torch.zeros(4, 4), 1),
        )
        b.register(prog_scalar)
        out_s = torch.zeros(4, 4)
        with pytest.raises(UnsupportedShapeError, match="scalar"):
            b.run(prog_scalar, [torch.ones(4, 4), torch.tensor([2], dtype=torch.int32)], [out_s])
        with pytest.raises(UnsupportedShapeError, match="scalar"):
            b.run(prog_scalar, [torch.ones(4, 4), np.array([2], dtype=np.int32)], [out_s])
        b.run(prog_scalar, [torch.ones(4, 4), 2], [out_s])
        torch.testing.assert_close(out_s, torch.full((4, 4), 3.0))
    finally:
        b.close()


@pytest.mark.cpu
def test_compile_percounter_and_host_build_graph_real_pass_context(tmp_path: Path) -> None:
    sample = (
        torch.zeros((16, 16), dtype=torch.float32),
        torch.zeros((16, 16), dtype=torch.float32),
        torch.zeros((16, 16), dtype=torch.float32),
    )
    kernel = make_vec_add_kernel(16, 16, dtype="fp32")
    for rk, expected_path in (
        ("percounter", "a5/percounter"),
        ("host_build_graph", "a5/host_build_graph"),
    ):
        b = PyPTOBackend(
            BackendTarget("ascend950", "onboard", rk, 0),
            compile_root=tmp_path / rk,
            worker_factory=lambda _t, _r: _FakeWorker(),
        )
        try:
            prog = b.compile(
                ProgramSpec(f"add_{rk}", "vec_add_kernel", "fp32", (16, 16)),
                kernel,
                sample,
                eager_assemble=False,
            )
            assert prog.execution_path == expected_path
        finally:
            b.close()


@pytest.mark.cpu
def test_scalar_buffer_handle_and_aliased_grad_output_rejected_without_poisoning(
    tmp_path: Path,
) -> None:
    worker = _FakeWorker()
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: worker)
    try:
        # 1. BufferHandle passed to scalar IR parameter must raise UnsupportedShapeError upfront
        class _FakeJITScalar:
            def compile(self, *sample_args: Any, config: Any = None) -> _FakeCompiledProgram:
                shape = tuple(sample_args[0].shape)
                infos = (
                    _FakeParamInfo("a", "In", shape, "fp32"),
                    _FakeParamInfo("out", "Out", shape, "fp32"),
                    _FakeParamInfo("n_iters", "In", None, "int32"),
                )
                return _FakeCompiledProgram(str(tmp_path / "compiled_scalar"), infos, (1,))

        prog_scalar = b.compile(
            ProgramSpec("p_scalar_bh", "scalar_add", "fp32", (4, 4)),
            _FakeJITScalar(),
            (torch.zeros(4, 4), torch.zeros(4, 4), 1),
        )
        b.register(prog_scalar)

        scalar_buf = b.alloc_buffer(BufferSpec((1,), "int32", "io"), init_data=torch.tensor([2], dtype=torch.int32))
        out_s = torch.zeros(4, 4)
        calls_before = len(worker.run_calls)
        with pytest.raises(UnsupportedShapeError, match="scalar"):
            b.run(prog_scalar, [torch.ones(4, 4), scalar_buf], [out_s])
        with pytest.raises(UnsupportedShapeError, match="scalar"):
            b.run(prog_scalar, [torch.ones(4, 4), out_s, scalar_buf])
        assert len(worker.run_calls) == calls_before
        assert b.stats()["poisoned"] is False

        b.run(prog_scalar, [torch.ones(4, 4), 3], [out_s])
        torch.testing.assert_close(out_s, torch.full((4, 4), 4.0))

        # 2. Out & InOut reject 0-stride, overlapping-stride, and requires_grad tensors upfront
        prog_add = b.compile(
            ProgramSpec("p_add_alias", "vec_add", "fp32", (4, 4)),
            _make_fake_jit_add(tmp_path),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        b.register(prog_add)

        class _FakeJITInOut:
            def compile(self, *sample_args: Any, config: Any = None) -> _FakeCompiledProgram:
                shape = tuple(sample_args[0].shape)
                infos = (
                    _FakeParamInfo("a", "In", shape, "fp32"),
                    _FakeParamInfo("b", "In", shape, "fp32"),
                    _FakeParamInfo("state", "InOut", shape, "fp32"),
                )
                return _FakeCompiledProgram(str(tmp_path / "compiled_inout_alias"), infos, (2,))

        prog_inout = b.compile(
            ProgramSpec("p_inout_alias", "state_add", "fp32", (4, 4)),
            _FakeJITInOut(),
            (torch.zeros(4, 4), torch.zeros(4, 4), torch.zeros(4, 4)),
        )
        b.register(prog_inout)

        a = torch.full((4, 4), 2.0)
        b_in = torch.full((4, 4), 5.0)
        calls_before = len(worker.run_calls)

        bad_outputs = [
            torch.zeros((1, 4), dtype=torch.float32).expand(4, 4),
            torch.zeros(10, dtype=torch.float32).as_strided((4, 4), (1, 2)),
            torch.zeros((4, 4), dtype=torch.float32, requires_grad=True),
            np.lib.stride_tricks.as_strided(
                np.zeros(4, dtype=np.float32),
                shape=(4, 4),
                strides=(0, 4),
                writeable=True,
            ),
            np.lib.stride_tricks.as_strided(
                np.zeros(10, dtype=np.float32),
                shape=(4, 4),
                strides=(4, 8),
                writeable=True,
            ),
        ]
        for bad_out in bad_outputs:
            with pytest.raises(UnsupportedShapeError):
                b.run(prog_add, [a, b_in], [bad_out])
            with pytest.raises(UnsupportedShapeError):
                b.run(prog_inout, [a, b_in, bad_out])

        assert len(worker.run_calls) == calls_before
        assert b.stats()["poisoned"] is False

        # Valid non-contiguous strided views (t(), [:, ::2], negative-stride) still succeed
        out_t_backing = torch.zeros((4, 4), dtype=torch.float32)
        out_t = out_t_backing.t()
        b.run(prog_add, [a, b_in], [out_t])
        torch.testing.assert_close(out_t, torch.full((4, 4), 7.0))

        out_slice_backing = torch.zeros((4, 8), dtype=torch.float32)
        out_slice = out_slice_backing[:, ::2]
        b.run(prog_inout, [a, b_in, out_slice])
        torch.testing.assert_close(out_slice, torch.full((4, 4), 7.0))
        torch.testing.assert_close(out_slice_backing[:, 1::2], torch.zeros((4, 4)))

        out_neg_backing = np.zeros((4, 4), dtype=np.float32)
        out_neg = out_neg_backing[::-1, :]
        b.run(prog_inout, [a, b_in, out_neg])
        np.testing.assert_allclose(out_neg, np.full((4, 4), 7.0, dtype=np.float32))
    finally:
        b.close()


@pytest.mark.cpu
def test_real_timeout_kernel_scalar_validation_no_poison_and_positional_out(tmp_path: Path) -> None:
    from pypto.ir.compiled_program import _coerce_args

    class _CoercingWorker(_FakeWorker):
        def run(self, compiled: Any, *args: Any) -> Any:
            self.run_calls.append(args)
            p_infos, out_idx, ret_types = compiled._get_metadata()
            coerced, _ = _coerce_args(
                args,
                list(p_infos),
                list(out_idx),
                list(ret_types),
                caller_name="timeout_fault_kernel",
            )
            coerced[1].copy_(coerced[0])
            return None

    worker = _CoercingWorker()
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: worker)
    try:
        a = torch.full((16, 16), 2.5, dtype=torch.float32)
        out = torch.zeros((16, 16), dtype=torch.float32)
        prog = b.compile(
            ProgramSpec("timeout_tier5", "timeout_fault_kernel", "fp32", (16, 16)),
            make_timeout_fault_kernel(16, 16),
            (a, out, 1),
            eager_assemble=False,
        )
        res_buf = b.alloc_buffer(
            BufferSpec((16, 16), "fp32", "state"),
            init_data=torch.full((16, 16), 9.0, dtype=torch.float32),
        )

        # Invalid scalar arguments must raise UnsupportedShapeError BEFORE worker dispatch/poisoning
        calls_before = len(worker.run_calls)
        invalid_scalars: list[Any] = [
            "bad_str",
            1.5,
            None,
            True,
            2**31,
            -(2**31) - 1,
            ctypes.c_float(1.0),
        ]
        for bad_scalar in invalid_scalars:
            with pytest.raises(UnsupportedShapeError):
                b.run(prog, [a, bad_scalar], outputs=[out])
            with pytest.raises(UnsupportedShapeError):
                b.run(prog, [a, bad_scalar])
            with pytest.raises(UnsupportedShapeError):
                b.run(prog, [a, out, bad_scalar])

        assert len(worker.run_calls) == calls_before
        assert b.stats()["poisoned"] is False
        assert res_buf.is_valid is True
        torch.testing.assert_close(b.copy_d2h(res_buf), torch.full((16, 16), 9.0))

        # Mismatched inputs/outputs counts raise UnsupportedShapeError without poisoning
        for bad_inputs, bad_outputs in (
            ([a, 1], []),
            ([a, 1], [out, out]),
            ([a], [out]),
        ):
            with pytest.raises(UnsupportedShapeError):
                b.run(prog, bad_inputs, outputs=bad_outputs)
        assert len(worker.run_calls) == calls_before
        assert b.stats()["poisoned"] is False

        # Valid explicit outputs=[out] maps non-Out inputs [a, 1] and Out [out] positionally
        res = b.run(prog, [a, 1], outputs=[out])
        assert len(worker.run_calls) == calls_before + 1
        assert b.stats()["poisoned"] is False
        torch.testing.assert_close(out, a)
        torch.testing.assert_close(res.outputs["out"], a)
    finally:
        b.close()


@pytest.mark.cpu
def test_scalar_float_bool_and_dynamic_dim_host_array_validation(tmp_path: Path) -> None:
    class _DynFakeWorker(_FakeWorker):
        def run(self, compiled: _FakeCompiledProgram, *args: Any) -> Any:
            self.run_calls.append(args)
            args[1].copy_(args[0])
            return None

    worker = _DynFakeWorker()
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: worker)
    try:
        class _FakeJITDynFloatBool:
            def compile(self, *sample_args: Any, config: Any = None) -> _FakeCompiledProgram:
                infos = (
                    _FakeParamInfo("x", "In", (-1, 16), "fp32"),
                    _FakeParamInfo("out", "Out", (-1, 16), "fp32"),
                    _FakeParamInfo("scale", "In", None, "fp32"),
                    _FakeParamInfo("flag", "In", None, "bool"),
                )
                return _FakeCompiledProgram(str(tmp_path / "compiled_dyn"), infos, (1,))

        prog = b.compile(
            ProgramSpec("p_dyn_fb", "dyn_kernel", "fp32", ()),
            _FakeJITDynFloatBool(),
            (torch.zeros(4, 16), torch.zeros(4, 16), 1.0, True),
        )
        x_ok = torch.ones((4, 16), dtype=torch.float32)
        out_ok = torch.zeros((4, 16), dtype=torch.float32)
        calls_before = len(worker.run_calls)

        # Dynamic-dim HostArray rank and static-dim validation
        with pytest.raises(UnsupportedShapeError, match="rank"):
            b.run(prog, [torch.ones((2, 16, 1)), 1.0, True], outputs=[out_ok])
        with pytest.raises(UnsupportedShapeError, match="shape"):
            b.run(prog, [torch.ones((4, 8)), 1.0, True], outputs=[out_ok])

        # Float scalar rejects bool, non-numeric, NaN, Inf, and fp32 overflow
        for bad_f in (True, "1.0", None, float("nan"), float("inf"), float("-inf"), 1e40):
            with pytest.raises(UnsupportedShapeError):
                b.run(prog, [x_ok, bad_f, True], outputs=[out_ok])

        # Bool scalar rejects non-bool values
        for bad_b in (1, 0, "true", None, 1.5):
            with pytest.raises(UnsupportedShapeError):
                b.run(prog, [x_ok, 1.0, bad_b], outputs=[out_ok])

        assert len(worker.run_calls) == calls_before
        assert b.stats()["poisoned"] is False

        b.run(prog, [x_ok, 1.5, False], outputs=[out_ok])
        torch.testing.assert_close(out_ok, x_ok)
    finally:
        b.close()


@pytest.mark.cpu
def test_failed_backend_init_cleans_up_temp_build_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AIL_EVIDENCE_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def _boom_factory(_t: BackendTarget, _r: str) -> Any:
        raise RuntimeError("worker init failed")

    with pytest.raises(BackendError, match="Failed to initialize worker"):
        PyPTOBackend(compile_root=None, worker_factory=_boom_factory)
    assert list(tmp_path.glob("ail_pypto_build_*")) == []

    import pypto.runtime as pypto_runtime

    def _boom_chip_worker(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("chip worker init failed")

    monkeypatch.setattr(pypto_runtime, "ChipWorker", _boom_chip_worker)
    with pytest.raises(BackendError, match="Failed to initialize PyPTO ChipWorker"):
        PyPTOBackend(compile_root=None, worker_factory=None)
    assert list(tmp_path.glob("ail_pypto_build_*")) == []


@pytest.mark.cpu
def test_void_program_and_dynamic_out_return_style_rejected_without_poisoning(
    tmp_path: Path,
) -> None:
    import pypto.language as pl
    from pypto.ir.compiled_program import _coerce_args

    class _CoercingWorker(_FakeWorker):
        def run(self, compiled: Any, *args: Any) -> Any:
            self.run_calls.append(args)
            p_infos, out_idx, ret_types = compiled._get_metadata()
            coerced, _ = _coerce_args(
                args,
                list(p_infos),
                list(out_idx),
                list(ret_types),
                caller_name="tier5_void_dyn_test",
            )
            coerced[1].copy_(coerced[0])
            return None

    @pl.program
    class VoidCopyProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def copy_tile(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            y: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            tx = pl.tile.load(x, [0, 0], [16, 16])
            pl.tile.store(tx, [0, 0], y)

        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            y: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            self.copy_tile(x, y)

    DYN_M = pl.dynamic("M")

    @pl.program
    class DynOutCopyProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def copy_tile(
            self,
            x: pl.Tensor[[DYN_M, 16], pl.FP32],
            y: pl.Out[pl.Tensor[[DYN_M, 16], pl.FP32]],
        ) -> pl.Tensor[[DYN_M, 16], pl.FP32]:
            tx = pl.load(x, [0, 0], [16, 16])
            out = pl.store(tx, [0, 0], y)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            x: pl.Tensor[[DYN_M, 16], pl.FP32],
            y: pl.Out[pl.Tensor[[DYN_M, 16], pl.FP32]],
        ) -> pl.Tensor[[DYN_M, 16], pl.FP32]:
            y_out = self.copy_tile(x, y)
            return y_out

    worker = _CoercingWorker()
    b = PyPTOBackend(compile_root=tmp_path, worker_factory=lambda _t, _r: worker)
    try:
        a = torch.full((16, 16), 3.25, dtype=torch.float32)
        out = torch.zeros((16, 16), dtype=torch.float32)
        live_buf = b.alloc_buffer(
            BufferSpec((16, 16), "fp32", "state"),
            init_data=torch.full((16, 16), 9.0, dtype=torch.float32),
        )

        # 1. Real void @pl.program (return_types == []) rejects return-style outputs=None upfront
        prog_void = b.compile(
            ProgramSpec("p_void", "VoidCopyProgram", "fp32", (16, 16)),
            VoidCopyProgram,
            (a, out),
            eager_assemble=False,
        )
        calls_before = len(worker.run_calls)
        with pytest.raises(UnsupportedShapeError, match="no return values"):
            b.run(prog_void, [a])
        assert len(worker.run_calls) == calls_before
        assert b.stats()["poisoned"] is False
        assert live_buf.is_valid is True
        torch.testing.assert_close(b.copy_d2h(live_buf), torch.full((16, 16), 9.0))

        # Explicit outputs=[out] and full in-place [a, out2] still work on void @pl.program
        res_void = b.run(prog_void, [a], outputs=[out])
        assert len(worker.run_calls) == calls_before + 1
        assert b.stats()["poisoned"] is False
        torch.testing.assert_close(out, a)
        torch.testing.assert_close(res_void.outputs["y"], a)

        out_inplace = torch.zeros((16, 16), dtype=torch.float32)
        b.run(prog_void, [a, out_inplace])
        assert len(worker.run_calls) == calls_before + 2
        torch.testing.assert_close(out_inplace, a)

        # 2. Real dynamic-Out @pl.program ((-1, 16), return_types != []) rejects outputs=None upfront
        prog_dyn = b.compile(
            ProgramSpec("p_dyn_out", "DynOutCopyProgram", "fp32", ()),
            DynOutCopyProgram,
            (a, out),
            eager_assemble=False,
        )
        calls_before = len(worker.run_calls)
        with pytest.raises(UnsupportedShapeError, match="Cannot auto-allocate output"):
            b.run(prog_dyn, [a])
        assert len(worker.run_calls) == calls_before
        assert b.stats()["poisoned"] is False
        assert live_buf.is_valid is True
        torch.testing.assert_close(b.copy_d2h(live_buf), torch.full((16, 16), 9.0))

        out_dyn = torch.zeros((16, 16), dtype=torch.float32)
        res_dyn = b.run(prog_dyn, [a], outputs=[out_dyn])
        assert len(worker.run_calls) == calls_before + 1
        assert b.stats()["poisoned"] is False
        torch.testing.assert_close(out_dyn, a)
        torch.testing.assert_close(res_dyn.outputs["y"], a)

        # 3. Unmapped Out dtype rejects return-style outputs=None upfront without poisoning
        class _FakeJITUnmappedOut:
            def compile(self, *sample_args: Any, config: Any = None) -> _FakeCompiledProgram:
                infos = (
                    _FakeParamInfo("x", "In", (16, 16), "fp32"),
                    _FakeParamInfo("y", "Out", (16, 16), "hf8"),
                )
                return _FakeCompiledProgram(
                    str(tmp_path / "compiled_unmapped"),
                    infos,
                    (1,),
                    return_types=("tensor",),
                )

        prog_unmapped = b.compile(
            ProgramSpec("p_unmapped_out", "unmapped_out", "fp32", (16, 16)),
            _FakeJITUnmappedOut(),
            (a,),
        )
        calls_before = len(worker.run_calls)
        with pytest.raises(UnsupportedShapeError, match="unsupported dtype"):
            b.run(prog_unmapped, [a])
        assert len(worker.run_calls) == calls_before
        assert b.stats()["poisoned"] is False
        assert live_buf.is_valid is True
    finally:
        b.close()
