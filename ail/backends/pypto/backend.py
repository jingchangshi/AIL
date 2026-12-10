"""PyPTO implementation of ail.contracts.backend.DeviceBackend."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
import ctypes
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any
import uuid

import numpy as np
import torch

from ail.backends.pypto.dtypes import (
    ail_dtype_to_torch,
    normalize_dtype_name,
    tensor_nbytes,
    to_host_torch_tensor,
    validate_shape,
)
from ail.backends.pypto.handles import (
    PyPTOBufferHandle,
    PyPTOCompiledProgramHandle,
    _BufferRecord,
    _ProgramRecord,
)
from ail.backends.pypto.strace import (
    StraceAggregate,
    StraceSession,
)
from ail.contracts.backend import (
    BackendStats,
    BackendTarget,
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    ExecutionResult,
    HostArray,
    MetadataValue,
    ProfileTrace,
    ProgramSpec,
)
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    InvalidBufferHandleError,
    UnsupportedShapeError,
)

_SIMPLER_MAX_REGISTERED_CALLABLE_IDS = 64

_RUNTIME_ALIASES: dict[str, str] = {
    "simpler": "tensormap_and_ringbuffer",
    "tensormap_and_ringbuffer": "tensormap_and_ringbuffer",
    "percounter": "percounter",
    "host_build_graph": "host_build_graph",
}

_SCALAR_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "int8": (-128, 127),
    "int16": (-32768, 32767),
    "int32": (-2147483648, 2147483647),
    "int64": (-9223372036854775808, 9223372036854775807),
    "index": (-9223372036854775808, 9223372036854775807),
    "uint8": (0, 255),
    "uint16": (0, 65535),
    "uint32": (0, 4294967295),
    "uint64": (0, 18446744073709551615),
}

_SCALAR_FLOAT_TYPES: frozenset[str] = frozenset({
    "fp16",
    "float16",
    "fp32",
    "float32",
    "fp64",
    "float64",
    "bf16",
    "bfloat16",
})

_SCALAR_CTYPE_MAP: dict[str, type[ctypes._SimpleCData[Any]]] = {
    "fp16": ctypes.c_float,
    "float16": ctypes.c_float,
    "fp32": ctypes.c_float,
    "float32": ctypes.c_float,
    "fp64": ctypes.c_double,
    "float64": ctypes.c_double,
    "bf16": ctypes.c_float,
    "bfloat16": ctypes.c_float,
    "int8": ctypes.c_int8,
    "int16": ctypes.c_int16,
    "int32": ctypes.c_int32,
    "int64": ctypes.c_int64,
    "index": ctypes.c_int64,
    "uint8": ctypes.c_uint8,
    "uint16": ctypes.c_uint16,
    "uint32": ctypes.c_uint32,
    "uint64": ctypes.c_uint64,
    "bool": ctypes.c_bool,
}


def _is_pure_out_param(idx: int, info: Any, output_indices: set[int]) -> bool:
    direction = str(getattr(info, "direction", ""))
    if direction.endswith("InOut") or direction == "InOut":
        return False
    if direction.endswith("Out") or direction == "Out":
        return True
    return idx in output_indices


def _can_auto_allocate_out_dtype(raw_dtype: Any) -> bool:
    if raw_dtype is None:
        return False
    try:
        from pypto.ir.param_info import _to_torch_dtype

        if _to_torch_dtype(raw_dtype) is not None:
            return True
    except ImportError:
        pass
    try:
        normalize_dtype_name(str(raw_dtype))
        return True
    except UnsupportedShapeError:
        return False


def _resolve_runtime_name(runtime_kind: str) -> str:
    key = runtime_kind.strip()
    resolved = _RUNTIME_ALIASES.get(key)
    if resolved is None:
        raise CompilationError(f"Unsupported runtime_kind {runtime_kind!r}")
    return resolved


def _is_raw_device_tensor(arg: object) -> bool:
    cls = type(arg)
    return cls.__name__ == "DeviceTensor" and "pypto.runtime" in cls.__module__


def _read_compiled_runtime_name(compiled: object, compile_dir: str, fallback: str) -> str:
    """Read runtime_name from generated kernel_config.py without triggering assembly."""
    kernel_config_path = Path(compile_dir) / "kernel_config.py"
    if kernel_config_path.is_file():
        try:
            tree = ast.parse(
                kernel_config_path.read_text(encoding="utf-8"),
                filename=str(kernel_config_path),
            )
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == "RUNTIME_CONFIG":
                            val = ast.literal_eval(node.value)
                            if isinstance(val, dict):
                                rt = val.get("runtime")
                                if isinstance(rt, str) and rt.strip():
                                    return rt.strip()
        except (OSError, SyntaxError, ValueError):
            pass
    if not isinstance(getattr(type(compiled), "runtime_name", None), property):
        rt_attr = getattr(compiled, "runtime_name", None)
        if isinstance(rt_attr, str) and rt_attr.strip():
            return rt_attr.strip()
    return fallback


def _has_overlapping_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Return True if distinct multi-indices in shape can alias the same storage slot."""
    active = [(dim, abs(stride)) for dim, stride in zip(shape, strides, strict=True) if dim > 1]
    if not active:
        return False
    if any(stride == 0 for _, stride in active):
        return True
    if len(active) == 1:
        return False
    active.sort(key=lambda item: item[1])
    max_offset = 0
    for dim, stride in active:
        if stride <= max_offset:
            if len(active) == 2:
                d0, s0 = active[0]
                d1, s1 = active[1]
                g = math.gcd(s0, s1)
                return (s1 // g) < d0 and (s0 // g) < d1
            return True
        max_offset += (dim - 1) * stride
    return False


class PyPTOBackend:
    """Ascend950 PyPTO compute backend implementing DeviceBackend."""

    def __init__(
        self,
        target: BackendTarget | None = None,
        *,
        compile_root: str | Path | None = None,
        worker_factory: Callable[[BackendTarget, str], Any] | None = None,
        save_kernels: bool = True,
        enable_strace_profiling: bool = False,
        strace_log_path: str | Path | None = None,
    ) -> None:
        self._target = target or BackendTarget(
            backend_type="ascend950",
            execution_mode="onboard",
            runtime_kind="simpler",
            device_id=0,
        )
        if self._target.backend_type not in ("ascend950", "ascend910"):
            raise CompilationError(f"Unsupported backend_type {self._target.backend_type!r}")
        self._runtime_explicit = target is not None and target.runtime_kind != "simpler"
        self._worker_factory = worker_factory
        self._runtime_name = _resolve_runtime_name(self._target.runtime_kind)
        self._save_kernels = bool(save_kernels)
        self._backend_id = f"pypto-{uuid.uuid4().hex[:12]}"

        self._owns_compile_root = False
        if compile_root is not None:
            self._compile_root = Path(compile_root)
        else:
            env_ev = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
            if env_ev:
                self._compile_root = Path(env_ev) / "build_output"
            else:
                self._compile_root = Path(tempfile.mkdtemp(prefix="ail_pypto_build_"))
                self._owns_compile_root = True

        self._closed = False
        self._poisoned = False
        self._poison_reason: str | None = None
        self._buffer_seq = 0
        self._live_buffers: dict[str, _BufferRecord] = {}
        self._programs: dict[str, _ProgramRecord] = {}

        self._h2d_count = 0
        self._d2h_count = 0
        self._h2d_bytes = 0
        self._d2h_bytes = 0
        self._run_count = 0
        self._last_aicpu_dlopen_count = 0
        self._last_host_dlopen_count = 0
        self._strace_session: StraceSession | None = None
        self._strace_totals = StraceAggregate()

        if worker_factory is not None:
            try:
                self._worker = worker_factory(self._target, self._runtime_name)
            except Exception as exc:
                self._closed = True
                self._cleanup_owned_compile_root()
                raise BackendError(f"Failed to initialize worker: {exc}") from exc
        else:
            self._worker = self._init_chip_worker()

        self._refresh_dlopen_counts()
        if enable_strace_profiling:
            self.begin_strace_session(strace_log_path)

    def _cleanup_owned_compile_root(self) -> None:
        if self._owns_compile_root and self._compile_root.exists():
            shutil.rmtree(self._compile_root, ignore_errors=True)

    def select_default_runtime(self, runtime_name: str) -> str:
        """Select a default runtime on an unused backend whose runtime was not explicitly fixed."""
        self._require_operational()
        resolved = _resolve_runtime_name(runtime_name)
        if self._runtime_explicit:
            return self._runtime_name
        if (
            self._programs
            or self._live_buffers
            or self._run_count > 0
            or self._h2d_count > 0
            or self._d2h_count > 0
        ):
            return self._runtime_name
        if resolved == self._runtime_name:
            return self._runtime_name
        self._target = BackendTarget(
            backend_type=self._target.backend_type,
            execution_mode=self._target.execution_mode,
            runtime_kind=resolved,
            device_id=self._target.device_id,
        )
        old_worker = self._worker
        self._worker = None
        if old_worker is not None:
            try:
                old_worker.close()
            except Exception:
                pass
        self._runtime_name = resolved
        if old_worker is not None or self._worker_factory is not None:
            if self._worker_factory is not None:
                try:
                    self._worker = self._worker_factory(self._target, self._runtime_name)
                except Exception as exc:
                    self._closed = True
                    self._cleanup_owned_compile_root()
                    raise BackendError(f"Failed to initialize worker: {exc}") from exc
            else:
                self._worker = self._init_chip_worker()
        self._refresh_dlopen_counts()
        return self._runtime_name

    @property
    def strace_active(self) -> bool:
        """Return True when opt-in `[STRACE]` capture is active."""
        return self._strace_session is not None and self._strace_session.is_active

    @property
    def strace_log_path(self) -> Path | None:
        """Return the active `[STRACE]` log path, if any."""
        return None if self._strace_session is None else self._strace_session.log_path

    def begin_strace_session(self, log_path: str | Path | None = None) -> Path:
        """Enable opt-in fd-2 `[STRACE]` capture and timing log level."""
        self._require_operational()
        if self._strace_session is not None and self._strace_session.is_active:
            return self._strace_session.log_path
        resolved = (
            Path(log_path)
            if log_path is not None
            else (self._compile_root / f"strace_{self._backend_id}.log")
        )
        session = StraceSession(resolved)
        session.start()
        self._strace_session = session
        self._strace_totals = StraceAggregate()
        return resolved

    def end_strace_session(self) -> Path | None:
        """Disable `[STRACE]` capture, restoring stderr fd 2 and prior log level."""
        if self._strace_session is None:
            return None
        try:
            for tail_inv in self._strace_session.consume_invocations(flush_eof=True):
                self._strace_totals = self._strace_totals.add_invocation(tail_inv)
        except Exception:
            pass
        path = self._strace_session.stop()
        self._strace_session = None
        return path

    @contextmanager
    def strace_session(self, log_path: str | Path | None = None) -> Iterator[Path]:
        """Context manager wrapping `begin_strace_session` / `end_strace_session`."""
        already_active = self.strace_active
        path = self.begin_strace_session(log_path)
        try:
            yield path
        finally:
            if not already_active:
                self.end_strace_session()

    def strace_snapshot(self) -> StraceAggregate:
        """Return cumulative `[STRACE]` totals recorded in the active session."""
        return self._strace_totals

    def _make_run_config(self, *, save_kernels_dir: str | None = None) -> Any:
        from pypto.backend import BackendType
        from pypto.runtime import ExecutionMode, RunConfig

        arch = (
            BackendType.Ascend950
            if self._target.backend_type == "ascend950"
            else BackendType.Ascend910
        )
        mode = (
            ExecutionMode.ONBOARD
            if self._target.execution_mode == "onboard"
            else ExecutionMode.SIM
        )
        return RunConfig(
            backend_type=arch,
            execution_mode=mode,
            device_id=self._target.device_id,
            save_kernels=self._save_kernels,
            save_kernels_dir=save_kernels_dir,
        )

    def _init_chip_worker(self) -> Any:
        try:
            from pypto.runtime import ChipWorker

            cfg = self._make_run_config()
            return ChipWorker(
                config=cfg,
                level=2,
                runtime=self._runtime_name,
                enable_sdma=False,
                auto_init=True,
            )
        except Exception as exc:
            self._closed = True
            self._cleanup_owned_compile_root()
            raise BackendError(f"Failed to initialize PyPTO ChipWorker: {exc}") from exc

    def _refresh_dlopen_counts(self) -> None:
        if self._worker is None or self._closed:
            return
        self._last_aicpu_dlopen_count = int(getattr(self._worker, "aicpu_dlopen_count", 0))
        self._last_host_dlopen_count = int(getattr(self._worker, "host_dlopen_count", 0))

    def _require_operational(self) -> None:
        if self._poisoned:
            raise DevicePoisonedError(
                f"Backend {self._backend_id} is poisoned: {self._poison_reason or 'device failure'}"
            )
        if self._closed:
            raise BackendError(f"Backend {self._backend_id} is closed")

    def _is_buffer_valid(self, handle_id: str) -> bool:
        if self._poisoned or self._closed:
            return False
        rec = self._live_buffers.get(handle_id)
        return bool(rec is not None and rec.valid)

    def _is_program_registered(self, handle: PyPTOCompiledProgramHandle) -> bool:
        if self._poisoned or self._closed:
            return False
        rec = self._programs.get(handle.program_id)
        if rec is None or rec.handle is not handle or rec.registration_handle is None:
            return False
        return not bool(getattr(rec.registration_handle, "closed", False))

    def _invalidate_all_buffers(self) -> None:
        for rec in self._live_buffers.values():
            rec.valid = False
        self._live_buffers.clear()

    def _poison(self, exc: BaseException) -> None:
        self._poisoned = True
        self._poison_reason = str(exc)
        self._invalidate_all_buffers()
        for rec in self._programs.values():
            reg = rec.registration_handle
            if reg is not None:
                mark_closed = getattr(reg, "_mark_closed", None)
                if callable(mark_closed):
                    mark_closed()
            rec.registration_handle = None

    def _require_live_buffer(self, handle: object) -> _BufferRecord:
        self._require_operational()
        if not isinstance(handle, PyPTOBufferHandle):
            raise InvalidBufferHandleError(
                f"Invalid buffer handle type {type(handle).__name__}; expected PyPTOBufferHandle"
            )
        if handle._owner_id != self._backend_id:
            raise InvalidBufferHandleError(
                f"Foreign buffer handle {handle.handle_id!r} belongs to another backend"
            )
        rec = self._live_buffers.get(handle.handle_id)
        if rec is None or rec.handle is not handle or not rec.valid:
            raise InvalidBufferHandleError(
                f"Buffer handle {handle.handle_id!r} is freed or stale (ABA)"
            )
        return rec

    def _require_program(self, program: object) -> _ProgramRecord:
        self._require_operational()
        if not isinstance(program, PyPTOCompiledProgramHandle):
            raise CompilationError(
                f"Invalid program handle type {type(program).__name__}"
            )
        if program._owner_id != self._backend_id:
            raise CompilationError(
                f"Foreign program handle {program.program_id!r} belongs to another backend"
            )
        rec = self._programs.get(program.program_id)
        if rec is None or rec.handle is not program:
            raise CompilationError(f"Unknown compiled program {program.program_id!r}")
        return rec

    def _pass_context_for_runtime(self) -> Any:
        if self._runtime_name == "tensormap_and_ringbuffer":
            return nullcontext()
        from pypto.pypto_core.passes import PassContext, RuntimeKind

        if self._target.backend_type == "ascend910":
            if self._runtime_name == "host_build_graph":
                return PassContext(instruments=[], runtime=RuntimeKind.HOST_BUILD_GRAPH)
            raise CompilationError(
                f"Runtime {self._runtime_name!r} is not supported on backend_type='ascend910'"
            )
        mapping = {
            "percounter": RuntimeKind.HOST_BUILD_GRAPH,
            "host_build_graph": RuntimeKind.HOST_BUILD_GRAPH_EXPERIMENTAL,
        }
        return PassContext(instruments=[], runtime=mapping[self._runtime_name])

    def compile(
        self,
        spec: ProgramSpec,
        callable_fn: Callable[..., object],
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> CompiledProgramHandle:
        self._require_operational()
        if not isinstance(spec, ProgramSpec):
            raise CompilationError(f"Expected ProgramSpec, got {type(spec).__name__}")
        normalize_dtype_name(spec.dtype)
        if not isinstance(spec.shape_bucket, tuple) or len(spec.shape_bucket) > 0:
            validate_shape(spec.shape_bucket)

        coerced_samples: list[Any] = []
        for arg in sample_args:
            if isinstance(arg, (PyPTOBufferHandle, BufferHandle)):
                rec = self._require_live_buffer(arg)
                sample_t = torch.empty(
                    rec.handle.shape,
                    dtype=ail_dtype_to_torch(rec.handle.dtype),
                )
                coerced_samples.append(sample_t)
            elif _is_raw_device_tensor(arg):
                raise InvalidBufferHandleError(
                    "Raw DeviceTensor cannot be passed to compile(); use BufferHandle"
                )
            elif isinstance(arg, (int, float, bool)):
                coerced_samples.append(arg)
            else:
                coerced_samples.append(to_host_torch_tensor(arg))

        explicit_out_dir = kwargs.get("output_dir")
        if explicit_out_dir is not None:
            out_dir = Path(str(explicit_out_dir))
        else:
            self._compile_root.mkdir(parents=True, exist_ok=True)
            out_dir = self._compile_root / f"{spec.program_id}_{uuid.uuid4().hex[:8]}"
        out_dir.mkdir(parents=True, exist_ok=True)

        eager_assemble = bool(kwargs.get("eager_assemble", True))

        try:
            run_cfg = self._make_run_config(save_kernels_dir=str(out_dir))
            with self._pass_context_for_runtime():
                if hasattr(callable_fn, "compile"):
                    compiled = callable_fn.compile(*coerced_samples, config=run_cfg)
                else:
                    from pypto import ir

                    compiled = ir.compile(callable_fn, **run_cfg.compile_kwargs())

            compile_dir = str(getattr(compiled, "output_dir", out_dir))
            platform = str(getattr(compiled, "platform", "a5"))
            runtime_name = _read_compiled_runtime_name(compiled, compile_dir, self._runtime_name)
            if eager_assemble and hasattr(compiled, "chip_callable"):
                _ = compiled.chip_callable

            param_infos: tuple[Any, ...] = ()
            output_indices: tuple[int, ...] = ()
            host_tensor_indices: tuple[int, ...] = ()
            has_return = True
            if hasattr(compiled, "_get_metadata"):
                p_infos, out_idx, ret_types = compiled._get_metadata()
                param_infos = tuple(p_infos)
                output_indices = tuple(out_idx)
                has_return = bool(ret_types)
            if hasattr(compiled, "_host_tensor_indices"):
                host_tensor_indices = tuple(compiled._host_tensor_indices())
        except UnsupportedShapeError:
            raise
        except InvalidBufferHandleError:
            raise
        except Exception as exc:
            raise CompilationError(f"Compilation failed for {spec.program_id!r}: {exc}") from exc

        existing = self._programs.get(spec.program_id)
        if existing is not None and existing.registration_handle is not None:
            unregister_fn = getattr(existing.registration_handle, "unregister", None)
            if callable(unregister_fn):
                unregister_fn()

        handle = PyPTOCompiledProgramHandle(
            program_id=spec.program_id,
            compile_dir=compile_dir,
            execution_path=f"{platform}/{runtime_name}",
            _owner_id=self._backend_id,
            _is_registered_fn=self._is_program_registered,
        )
        self._programs[spec.program_id] = _ProgramRecord(
            handle=handle,
            spec=spec,
            compiled_program=compiled,
            registration_handle=None,
            param_infos=param_infos,
            output_indices=output_indices,
            host_tensor_indices=host_tensor_indices,
            has_return=has_return,
        )
        return handle

    def register(self, program: CompiledProgramHandle) -> CompiledProgramHandle:
        rec = self._require_program(program)
        if rec.registration_handle is not None and not getattr(
            rec.registration_handle, "closed", False
        ):
            return rec.handle
        try:
            reg = self._worker.register(rec.compiled_program)
        except Exception as exc:
            raise CompilationError(f"Registration failed for {rec.handle.program_id!r}: {exc}") from exc
        rec.registration_handle = reg
        self._refresh_dlopen_counts()
        return rec.handle

    def unregister(self, program: CompiledProgramHandle) -> None:
        rec = self._require_program(program)
        if rec.registration_handle is not None:
            unregister_fn = getattr(rec.registration_handle, "unregister", None)
            if callable(unregister_fn):
                unregister_fn()
            rec.registration_handle = None

    def get_registered_handle(self, program_id: str) -> CompiledProgramHandle | None:
        """Return the active registered handle for `program_id`, if present and registered."""
        self._require_operational()
        rec = self._programs.get(program_id)
        if rec is not None and rec.handle.is_registered:
            return rec.handle
        return None

    def get_program_handle(self, program_id: str) -> CompiledProgramHandle | None:
        """Return any compiled handle cached for `program_id`, registered or unregistered."""
        self._require_operational()
        rec = self._programs.get(program_id)
        return None if rec is None else rec.handle

    def callable_resource_status(self) -> dict[str, int | None]:
        """Return active registered handles and Simpler worker CID occupancy status."""
        active_handles = sum(
            1
            for rec in self._programs.values()
            if rec.registration_handle is not None
            and not getattr(rec.registration_handle, "closed", False)
        )
        cid_cache = getattr(self._worker, "_cid_cache", None) if self._worker is not None else None
        worker_cids = len(cid_cache) if isinstance(cid_cache, Mapping) else None
        max_cids = _SIMPLER_MAX_REGISTERED_CALLABLE_IDS
        remaining = None if worker_cids is None else (max_cids - worker_cids)
        return {
            "active_registered_handles": active_handles,
            "worker_occupied_cids": worker_cids,
            "max_registered_callable_ids": max_cids,
            "remaining_cid_headroom": remaining,
        }

    def alloc_buffer(
        self,
        spec: BufferSpec,
        *,
        slot_id: int = 0,
        init_data: HostArray | None = None,
    ) -> BufferHandle:
        self._require_operational()
        if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0:
            raise ValueError(f"slot_id must be a non-negative int, got {slot_id!r}")
        shape = validate_shape(spec.shape)
        norm_dtype = normalize_dtype_name(spec.dtype)
        torch_dtype = ail_dtype_to_torch(norm_dtype)

        init_tensor: torch.Tensor | None = None
        if init_data is not None:
            init_tensor = to_host_torch_tensor(
                init_data,
                expected_shape=shape,
                expected_dtype=norm_dtype,
            )
        elif spec.zero_init:
            init_tensor = torch.zeros(shape, dtype=torch_dtype).contiguous()

        try:
            dt = self._worker.alloc_tensor(
                shape,
                torch_dtype,
                init=init_tensor,
                exportable=False,
            )
        except Exception as exc:
            raise BackendError(f"Device allocation failed for {spec}: {exc}") from exc

        nbytes = int(getattr(dt, "nbytes", tensor_nbytes(shape, norm_dtype)))
        if init_tensor is not None:
            self._h2d_count += 1
            self._h2d_bytes += nbytes

        handle_id = f"{self._backend_id}:buf-{self._buffer_seq}"
        self._buffer_seq += 1
        handle = PyPTOBufferHandle(
            handle_id=handle_id,
            shape=shape,
            dtype=norm_dtype,
            slot_id=slot_id,
            _owner_id=self._backend_id,
            _is_valid_fn=self._is_buffer_valid,
        )
        self._live_buffers[handle_id] = _BufferRecord(
            handle=handle,
            device_tensor=dt,
            role=spec.role,
            nbytes=nbytes,
            slot_id=slot_id,
            valid=True,
        )
        return handle

    def alloc_buffer_view(
        self,
        parent: BufferHandle,
        shape: tuple[int, ...],
        *,
        byte_offset: int = 0,
        role: str | None = None,
        slot_id: int | None = None,
    ) -> BufferHandle:
        """Create a zero-copy subview BufferHandle aliasing an existing live parent buffer."""
        parent_rec = self._require_live_buffer(parent)
        view_shape = validate_shape(shape)
        if isinstance(byte_offset, bool) or not isinstance(byte_offset, int) or byte_offset < 0:
            raise UnsupportedShapeError(f"byte_offset must be a non-negative int, got {byte_offset!r}")
        resolved_slot = parent_rec.slot_id if slot_id is None else slot_id
        if isinstance(resolved_slot, bool) or not isinstance(resolved_slot, int) or resolved_slot < 0:
            raise ValueError(f"slot_id must be a non-negative int, got {resolved_slot!r}")
        norm_dtype = parent_rec.handle.dtype
        resolved_role = parent_rec.role if role is None else str(role)
        BufferSpec(view_shape, norm_dtype, resolved_role)  # Validates role & shape contract.

        itemsize = int(torch.empty((), dtype=ail_dtype_to_torch(norm_dtype)).element_size())
        if byte_offset % itemsize != 0:
            raise UnsupportedShapeError(
                f"byte_offset={byte_offset} must be aligned to dtype itemsize={itemsize} ({norm_dtype})"
            )
        view_nbytes = int(math.prod(view_shape)) * itemsize
        if byte_offset + view_nbytes > parent_rec.nbytes:
            raise UnsupportedShapeError(
                f"Buffer view range [{byte_offset}, {byte_offset + view_nbytes}) exceeds parent "
                f"nbytes={parent_rec.nbytes}"
            )

        try:
            dt = self._worker.view_tensor(
                parent_rec.device_tensor,
                view_shape,
                byte_offset=byte_offset,
            )
        except Exception as exc:
            raise BackendError(
                f"alloc_buffer_view failed for parent={parent_rec.handle.handle_id!r}: {exc}"
            ) from exc

        handle_id = f"{self._backend_id}:buf-{self._buffer_seq}"
        self._buffer_seq += 1
        handle = PyPTOBufferHandle(
            handle_id=handle_id,
            shape=view_shape,
            dtype=norm_dtype,
            slot_id=resolved_slot,
            _owner_id=self._backend_id,
            _is_valid_fn=self._is_buffer_valid,
        )
        root_parent_id = (
            parent_rec.parent_handle_id
            if parent_rec.is_view and parent_rec.parent_handle_id is not None
            else parent_rec.handle.handle_id
        )
        self._live_buffers[handle_id] = _BufferRecord(
            handle=handle,
            device_tensor=dt,
            role=resolved_role,
            nbytes=view_nbytes,
            slot_id=resolved_slot,
            valid=True,
            is_view=True,
            parent_handle_id=root_parent_id,
        )
        return handle

    def free_buffer(self, handle: BufferHandle) -> None:
        rec = self._require_live_buffer(handle)
        if rec.is_view:
            rec.valid = False
            self._live_buffers.pop(rec.handle.handle_id, None)
            return
        child_ids = [
            hid
            for hid, candidate in self._live_buffers.items()
            if candidate.is_view and candidate.parent_handle_id == rec.handle.handle_id
        ]
        for cid in child_ids:
            child_rec = self._live_buffers.pop(cid, None)
            if child_rec is not None:
                child_rec.valid = False
        try:
            self._worker.free_tensor(rec.device_tensor)
        except Exception as exc:
            raise BackendError(f"free_buffer failed for {rec.handle.handle_id!r}: {exc}") from exc
        rec.valid = False
        self._live_buffers.pop(rec.handle.handle_id, None)

    def _worker_copy_h2d(self, rec: _BufferRecord, src_host_ptr: int) -> None:
        if rec.is_view:
            parent_rec = (
                self._live_buffers.get(rec.parent_handle_id)
                if rec.parent_handle_id is not None
                else None
            )
            if parent_rec is None or not parent_rec.valid:
                raise BackendError(f"Parent allocation missing or freed for view {rec.handle.handle_id!r}")
            owner_buf = getattr(rec.device_tensor, "buffer", None)
            worker_impl = getattr(self._worker, "_impl", None)
            if owner_buf is not None and worker_impl is not None:
                if rec.nbytes <= 0:
                    raise ValueError(f"nbytes must be a positive int, got {rec.nbytes!r}")
                byte_offset = int(rec.device_tensor.byte_offset)
                src = (ctypes.c_ubyte * rec.nbytes).from_address(src_host_ptr)
                worker_impl.copy_to(owner_buf, src, dst_offset=byte_offset, nbytes=rec.nbytes)
                return
        self._worker.copy_to(rec.device_tensor.data_ptr, src_host_ptr, rec.nbytes)

    def _worker_copy_d2h(self, dst_host_ptr: int, rec: _BufferRecord) -> None:
        if rec.is_view:
            parent_rec = (
                self._live_buffers.get(rec.parent_handle_id)
                if rec.parent_handle_id is not None
                else None
            )
            if parent_rec is None or not parent_rec.valid:
                raise BackendError(f"Parent allocation missing or freed for view {rec.handle.handle_id!r}")
            owner_buf = getattr(rec.device_tensor, "buffer", None)
            worker_impl = getattr(self._worker, "_impl", None)
            if owner_buf is not None and worker_impl is not None:
                if rec.nbytes <= 0:
                    raise ValueError(f"nbytes must be a positive int, got {rec.nbytes!r}")
                byte_offset = int(rec.device_tensor.byte_offset)
                dst = (ctypes.c_ubyte * rec.nbytes).from_address(dst_host_ptr)
                worker_impl.copy_from(dst, owner_buf, src_offset=byte_offset, nbytes=rec.nbytes)
                return
        self._worker.copy_from(dst_host_ptr, rec.device_tensor.data_ptr, rec.nbytes)

    def copy_h2d(self, handle: BufferHandle, host_array: HostArray) -> None:
        rec = self._require_live_buffer(handle)
        tensor = to_host_torch_tensor(
            host_array,
            expected_shape=rec.handle.shape,
            expected_dtype=rec.handle.dtype,
        )
        try:
            self._worker_copy_h2d(rec, tensor.data_ptr())
        except Exception as exc:
            raise BackendError(f"copy_h2d failed for {rec.handle.handle_id!r}: {exc}") from exc
        self._h2d_count += 1
        self._h2d_bytes += rec.nbytes

    def copy_d2h(self, handle: BufferHandle) -> HostArray:
        rec = self._require_live_buffer(handle)
        torch_dtype = ail_dtype_to_torch(rec.handle.dtype)
        out = torch.empty(rec.handle.shape, dtype=torch_dtype).contiguous()
        try:
            self._worker_copy_d2h(out.data_ptr(), rec)
        except Exception as exc:
            raise BackendError(f"copy_d2h failed for {rec.handle.handle_id!r}: {exc}") from exc
        self._d2h_count += 1
        self._d2h_bytes += rec.nbytes
        return out

    def reset_buffer(self, handle: BufferHandle, value: float = 0.0) -> None:
        rec = self._require_live_buffer(handle)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise UnsupportedShapeError(
                f"reset_buffer value must be a real int or float, got {type(value).__name__}"
            )
        norm_dtype = rec.handle.dtype
        int_bounds: dict[str, tuple[int, int]] = {
            "int8": (-128, 127),
            "uint8": (0, 255),
            "int16": (-32768, 32767),
            "int32": (-2147483648, 2147483647),
            "int64": (-9223372036854775808, 9223372036854775807),
        }
        if norm_dtype in int_bounds or norm_dtype == "bool":
            if not math.isfinite(value):
                raise UnsupportedShapeError(
                    f"reset_buffer requires finite value for {norm_dtype} buffer, got {value!r}"
                )
            if norm_dtype in int_bounds:
                lo, hi = int_bounds[norm_dtype]
                if value < lo or value > hi:
                    raise UnsupportedShapeError(
                        f"reset_buffer value {value!r} out of range [{lo}, {hi}] for {norm_dtype}"
                    )
        torch_dtype = ail_dtype_to_torch(norm_dtype)
        try:
            fill = torch.full(rec.handle.shape, value, dtype=torch_dtype).contiguous()
        except (RuntimeError, OverflowError, ValueError, TypeError) as exc:
            raise UnsupportedShapeError(
                f"Incompatible reset_buffer value {value!r} for dtype {norm_dtype}: {exc}"
            ) from exc
        try:
            self._worker_copy_h2d(rec, fill.data_ptr())
        except Exception as exc:
            raise BackendError(f"reset_buffer failed for {rec.handle.handle_id!r}: {exc}") from exc
        self._h2d_count += 1
        self._h2d_bytes += rec.nbytes

    def _validate_param_shape_and_dtype(self, info: Any, shape: tuple[int, ...], dtype_str: str) -> None:
        expected_shape = getattr(info, "shape", None)
        if expected_shape is not None:
            if len(expected_shape) != len(shape):
                raise UnsupportedShapeError(
                    f"Parameter {info.name!r} expects rank {len(expected_shape)} "
                    f"(shape {tuple(expected_shape)}), got {shape}"
                )
            for exp_d, act_d in zip(expected_shape, shape, strict=True):
                if exp_d >= 0 and exp_d != act_d:
                    raise UnsupportedShapeError(
                        f"Parameter {info.name!r} expects shape {tuple(expected_shape)}, got {shape}"
                    )
        expected_ir_dtype = getattr(info, "dtype", None)
        if expected_ir_dtype is not None:
            exp_torch = ail_dtype_to_torch(normalize_dtype_name(str(expected_ir_dtype)))
            act_torch = ail_dtype_to_torch(dtype_str)
            if exp_torch != act_torch:
                raise UnsupportedShapeError(
                    f"Parameter {info.name!r} expects dtype {exp_torch}, got {act_torch}"
                )

    def _validate_scalar_arg(self, info: Any, arg: Any) -> Any:
        if isinstance(arg, (torch.Tensor, np.ndarray)):
            raise UnsupportedShapeError(
                f"Parameter {info.name!r} is scalar, got {type(arg).__name__}"
            )
        raw_dtype = getattr(info, "dtype", None)
        if raw_dtype is None:
            return arg
        dtype_key = str(raw_dtype).strip().lower()
        expected_ctype = _SCALAR_CTYPE_MAP.get(dtype_key)
        if expected_ctype is None:
            raise UnsupportedShapeError(
                f"Unsupported scalar dtype {raw_dtype!r} for parameter {info.name!r}"
            )
        if isinstance(arg, ctypes._SimpleCData):
            if not isinstance(arg, expected_ctype):
                raise UnsupportedShapeError(
                    f"Parameter {info.name!r} expects {expected_ctype.__name__} "
                    f"for scalar dtype {dtype_key}, got {type(arg).__name__}"
                )
            if dtype_key in _SCALAR_FLOAT_TYPES and not math.isfinite(float(arg.value)):
                raise UnsupportedShapeError(
                    f"Parameter {info.name!r} requires finite float scalar, got {arg.value!r}"
                )
            return arg
        if dtype_key == "bool":
            if not isinstance(arg, (bool, np.bool_)):
                raise UnsupportedShapeError(
                    f"Parameter {info.name!r} expects bool scalar, got {type(arg).__name__}"
                )
            return bool(arg)
        if dtype_key in _SCALAR_INT_BOUNDS:
            if isinstance(arg, (bool, np.bool_)) or not isinstance(arg, (int, np.integer)):
                raise UnsupportedShapeError(
                    f"Parameter {info.name!r} expects integer scalar ({dtype_key}), "
                    f"got {type(arg).__name__}"
                )
            val = int(arg)
            lo, hi = _SCALAR_INT_BOUNDS[dtype_key]
            if val < lo or val > hi:
                raise UnsupportedShapeError(
                    f"Parameter {info.name!r} scalar value {val} out of range [{lo}, {hi}] "
                    f"for {dtype_key}"
                )
            return val
        if isinstance(arg, (bool, np.bool_)) or not isinstance(
            arg, (int, float, np.integer, np.floating)
        ):
            raise UnsupportedShapeError(
                f"Parameter {info.name!r} expects float scalar ({dtype_key}), "
                f"got {type(arg).__name__}"
            )
        try:
            fval = float(arg)
        except OverflowError as exc:
            raise UnsupportedShapeError(
                f"Parameter {info.name!r} float scalar overflow: {arg!r}"
            ) from exc
        if not math.isfinite(fval):
            raise UnsupportedShapeError(
                f"Parameter {info.name!r} requires finite float scalar, got {arg!r}"
            )
        if expected_ctype is ctypes.c_float and not math.isfinite(float(ctypes.c_float(fval).value)):
            raise UnsupportedShapeError(
                f"Parameter {info.name!r} scalar value {arg!r} overflows {dtype_key}"
            )
        return fval if isinstance(arg, np.floating) else arg

    def run(
        self,
        program: CompiledProgramHandle,
        inputs: Sequence[BufferHandle | HostArray],
        outputs: Sequence[BufferHandle | HostArray] | None = None,
    ) -> ExecutionResult:
        rec = self._require_program(program)
        param_infos = rec.param_infos
        output_indices = set(rec.output_indices)

        return_style = False
        combined: list[Any]
        expected_infos: list[Any]
        if param_infos:
            n_params = len(param_infos)
            if outputs is not None:
                out_positions: list[int] = []
                in_positions: list[int] = []
                for idx, p_info in enumerate(param_infos):
                    if _is_pure_out_param(idx, p_info, output_indices):
                        out_positions.append(idx)
                    else:
                        in_positions.append(idx)
                if len(inputs) != len(in_positions) or len(outputs) != len(out_positions):
                    raise UnsupportedShapeError(
                        f"Program {rec.handle.program_id!r} expects {len(in_positions)} inputs "
                        f"and {len(out_positions)} outputs, got {len(inputs)} inputs and "
                        f"{len(outputs)} outputs"
                    )
                combined = [None] * n_params
                for pos, val in zip(in_positions, inputs, strict=True):
                    combined[pos] = val
                for pos, val in zip(out_positions, outputs, strict=True):
                    combined[pos] = val
                expected_infos = list(param_infos)
            else:
                n_inputs = n_params - len(output_indices)
                combined = list(inputs)
                if output_indices and len(combined) == n_inputs:
                    if not rec.has_return:
                        raise UnsupportedShapeError(
                            f"Program {rec.handle.program_id!r} has no return values; "
                            f"pass all {n_params} parameters explicitly via outputs=[...] or inputs"
                        )
                    for out_idx in rec.output_indices:
                        if out_idx < 0 or out_idx >= n_params:
                            raise UnsupportedShapeError(
                                f"Program {rec.handle.program_id!r} has invalid output "
                                f"parameter index {out_idx}"
                            )
                        out_info = param_infos[out_idx]
                        out_name = str(getattr(out_info, "name", f"out_{out_idx}"))
                        out_shape = getattr(out_info, "shape", None)
                        if (
                            out_shape is None
                            or len(out_shape) == 0
                            or any(d <= 0 for d in out_shape)
                        ):
                            raise UnsupportedShapeError(
                                f"Cannot auto-allocate output {out_name!r} with shape "
                                f"{out_shape!r} for return-style run(); pass outputs=[...] explicitly"
                            )
                        out_dtype = getattr(out_info, "dtype", None)
                        if not _can_auto_allocate_out_dtype(out_dtype):
                            raise UnsupportedShapeError(
                                f"Cannot auto-allocate output {out_name!r} with unsupported dtype "
                                f"{out_dtype!r}; pass outputs=[...] explicitly"
                            )
                    return_style = True
                    expected_infos = [
                        info for idx, info in enumerate(param_infos) if idx not in output_indices
                    ]
                elif len(combined) == n_params:
                    expected_infos = list(param_infos)
                else:
                    raise UnsupportedShapeError(
                        f"Program {rec.handle.program_id!r} expects {n_params} arguments "
                        f"(or {n_inputs} inputs for return style), got {len(combined)}"
                    )
        else:
            combined = list(inputs) + (list(outputs) if outputs is not None else [])
            expected_infos = []

        dispatched_args: list[Any] = []
        resident_dts: list[Any] = []
        host_outputs: dict[str, HostArray] = {}
        pending_writebacks: list[tuple[Any, torch.Tensor]] = []
        run_h2d_bytes = 0
        run_d2h_bytes = 0
        run_h2d_count = 0
        run_d2h_count = 0

        for idx, arg in enumerate(combined):
            info = expected_infos[idx] if idx < len(expected_infos) else None
            if _is_raw_device_tensor(arg):
                raise InvalidBufferHandleError(
                    "Raw DeviceTensor is not allowed in run(); pass a BufferHandle from alloc_buffer()"
                )
            if isinstance(arg, (PyPTOBufferHandle, BufferHandle)):
                buf_rec = self._require_live_buffer(arg)
                if info is not None:
                    if getattr(info, "shape", None) is None:
                        raise UnsupportedShapeError(
                            f"Parameter {info.name!r} is scalar, got {type(arg).__name__}"
                        )
                    self._validate_param_shape_and_dtype(
                        info, buf_rec.handle.shape, buf_rec.handle.dtype
                    )
                dispatched_args.append(buf_rec.device_tensor)
                resident_dts.append(buf_rec.device_tensor)
            elif info is not None and getattr(info, "shape", None) is None:
                dispatched_args.append(self._validate_scalar_arg(info, arg))
            else:
                exp_shape: tuple[int, ...] | None = None
                exp_dtype: str | None = None
                raw_shape = getattr(info, "shape", None) if info is not None else None
                if info is not None:
                    if raw_shape is not None and all(d >= 0 for d in raw_shape):
                        exp_shape = tuple(raw_shape)
                    raw_dtype = getattr(info, "dtype", None)
                    if raw_dtype is not None:
                        exp_dtype = normalize_dtype_name(str(raw_dtype))
                if (
                    info is not None
                    and raw_shape is not None
                    and exp_shape is None
                    and isinstance(arg, (torch.Tensor, np.ndarray))
                ):
                    arg_shape = tuple(arg.shape)
                    if len(raw_shape) != len(arg_shape):
                        raise UnsupportedShapeError(
                            f"Parameter {info.name!r} expects rank {len(raw_shape)} "
                            f"(shape {tuple(raw_shape)}), got {arg_shape}"
                        )
                    for exp_d, act_d in zip(raw_shape, arg_shape, strict=True):
                        if exp_d >= 0 and exp_d != act_d:
                            raise UnsupportedShapeError(
                                f"Parameter {info.name!r} expects shape {tuple(raw_shape)}, "
                                f"got {arg_shape}"
                            )
                direction = str(getattr(info, "direction", "")) if info is not None else ""
                name = str(getattr(info, "name", f"arg_{idx}")) if info is not None else f"arg_{idx}"
                is_inout = direction.endswith("InOut") or direction == "InOut"
                is_out = (
                    (not is_inout and (direction.endswith("Out") or direction == "Out"))
                    or (info is None and outputs is not None and idx >= len(inputs))
                )
                is_output_slot = is_inout or is_out
                if is_output_slot:
                    if isinstance(arg, np.ndarray):
                        if not arg.flags.writeable:
                            raise UnsupportedShapeError(
                                f"Output buffer {name!r} is a read-only numpy.ndarray"
                            )
                        if arg.size > 1 and (
                            0 in arg.strides
                            or _has_overlapping_strides(tuple(arg.shape), tuple(arg.strides))
                        ):
                            raise UnsupportedShapeError(
                                f"Output buffer {name!r} has 0-stride or overlapping strides"
                            )
                    elif isinstance(arg, torch.Tensor):
                        if arg.requires_grad:
                            raise UnsupportedShapeError(
                                f"Output buffer {name!r} has requires_grad=True"
                            )
                        is_zero_t = getattr(arg, "_is_zerotensor", None)
                        if callable(is_zero_t) and bool(is_zero_t()):
                            raise UnsupportedShapeError(
                                f"Output buffer {name!r} is an immutable ZeroTensor"
                            )
                        if arg.is_inference() and not torch.is_inference_mode_enabled():
                            raise UnsupportedShapeError(
                                f"Output buffer {name!r} is an inference tensor outside inference_mode"
                            )
                        if arg.numel() > 1 and (
                            0 in arg.stride()
                            or _has_overlapping_strides(tuple(arg.shape), tuple(arg.stride()))
                        ):
                            raise UnsupportedShapeError(
                                f"Output buffer {name!r} has 0-stride or overlapping strides"
                            )
                host_t = to_host_torch_tensor(
                    arg,
                    expected_shape=exp_shape,
                    expected_dtype=exp_dtype,
                )
                nbytes = host_t.numel() * host_t.element_size()
                if is_inout:
                    run_h2d_bytes += nbytes
                    run_d2h_bytes += nbytes
                    run_h2d_count += 1
                    run_d2h_count += 1
                    host_outputs[name] = host_t
                elif is_out:
                    run_d2h_bytes += nbytes
                    run_d2h_count += 1
                    host_outputs[name] = host_t
                else:
                    run_h2d_bytes += nbytes
                    run_h2d_count += 1
                if is_output_slot:
                    if isinstance(arg, torch.Tensor) and host_t is not arg:
                        pending_writebacks.append((arg, host_t))
                    elif isinstance(arg, np.ndarray) and not np.shares_memory(arg, host_t.numpy()):
                        pending_writebacks.append((arg, host_t))
                dispatched_args.append(host_t)

        strace_sess = self._strace_session
        if strace_sess is not None and strace_sess.is_active:
            for pre_inv in strace_sess.consume_invocations():
                self._strace_totals = self._strace_totals.add_invocation(pre_inv)

        t0 = time.perf_counter()
        try:
            if rec.registration_handle is not None and not getattr(
                rec.registration_handle, "closed", False
            ):
                raw_ret = rec.registration_handle(*dispatched_args)
            else:
                raw_ret = self._worker.run(rec.compiled_program, *dispatched_args)
        except Exception as exc:
            self._poison(exc)
            raise BackendError(
                f"Device execution failed for {rec.handle.program_id!r}; worker poisoned: {exc}"
            ) from exc
        host_time_ms = (time.perf_counter() - t0) * 1000.0

        device_time_ms: float | None = None
        profile_trace: ProfileTrace | None = None
        if strace_sess is not None and strace_sess.is_active:
            invs = strace_sess.consume_invocations()
            if invs:
                delta_agg = StraceAggregate()
                for inv in invs:
                    self._strace_totals = self._strace_totals.add_invocation(inv)
                    delta_agg = delta_agg.add_invocation(inv)
                host_wall_ms = delta_agg.host_wall_us / 1000.0
                dev_wall_ms = (
                    delta_agg.device_wall_us / 1000.0 if delta_agg.device_wall_count > 0 else None
                )
                device_time_ms = dev_wall_ms
                aicore_ms = (
                    delta_agg.aicore_wall_us / 1000.0 if delta_agg.aicore_wall_count > 0 else None
                )
                eff_ms = (
                    delta_agg.effective_us / 1000.0 if delta_agg.effective_count > 0 else None
                )
                orch_ms = delta_agg.orch_us / 1000.0 if delta_agg.orch_count > 0 else None
                sched_ms = delta_agg.sched_us / 1000.0 if delta_agg.sched_count > 0 else None
                init_td_ms = (
                    delta_agg.device_init_teardown_us / 1000.0
                    if (delta_agg.effective_count > 0 or delta_agg.aicore_wall_count > 0)
                    else None
                )
                disp_ov_ms = (
                    delta_agg.dispatch_overhead_us / 1000.0
                    if delta_agg.device_wall_count > 0
                    else None
                )
                sync_ms = (
                    delta_agg.sync_wait_us / 1000.0
                    if delta_agg.device_wall_count > 0 and delta_agg.runner_run_us > 0.0
                    else None
                )
                profile_trace = ProfileTrace(
                    steady_state_ms=dev_wall_ms if dev_wall_ms is not None else host_wall_ms,
                    task_count=(
                        delta_agg.task_count if delta_agg.task_count_samples > 0 else None
                    ),
                    raw_trace_path=str(strace_sess.log_path),
                    host_wall_ms=host_wall_ms,
                    device_wall_ms=dev_wall_ms,
                    aicore_wall_ms=aicore_ms,
                    effective_ms=eff_ms,
                    bind_ms=delta_agg.bind_us / 1000.0,
                    stage_inputs_ms=delta_agg.stage_inputs_us / 1000.0,
                    prepare_execution_ms=delta_agg.prepare_execution_us / 1000.0,
                    runner_run_ms=delta_agg.runner_run_us / 1000.0,
                    orch_ms=orch_ms,
                    sched_ms=sched_ms,
                    device_init_teardown_ms=init_td_ms,
                    dispatch_overhead_ms=disp_ov_ms,
                    sync_wait_ms=sync_ms,
                    invocation_count=delta_agg.invocation_count,
                    kernel_count=(
                        delta_agg.kernel_count if delta_agg.kernel_count_samples > 0 else None
                    ),
                )

        for orig_buf, staged_t in pending_writebacks:
            if isinstance(orig_buf, torch.Tensor):
                orig_buf.copy_(staged_t)
            elif isinstance(orig_buf, np.ndarray):
                orig_buf[...] = staged_t.numpy()

        if return_style and raw_ret is not None:
            ret_items = raw_ret if isinstance(raw_ret, tuple) else (raw_ret,)
            for out_idx, ret_val in zip(rec.output_indices, ret_items, strict=False):
                out_name = (
                    str(param_infos[out_idx].name)
                    if out_idx < len(param_infos)
                    else f"out_{out_idx}"
                )
                host_outputs[out_name] = ret_val
                if isinstance(ret_val, torch.Tensor):
                    run_d2h_bytes += ret_val.numel() * ret_val.element_size()
                    run_d2h_count += 1

        self._h2d_count += run_h2d_count
        self._h2d_bytes += run_h2d_bytes
        self._d2h_count += run_d2h_count
        self._d2h_bytes += run_d2h_bytes
        self._run_count += 1
        self._refresh_dlopen_counts()

        wire_ids: list[int] = []
        data_ptrs: list[int] = []
        wire_cached = bool(resident_dts)
        for dt in resident_dts:
            data_ptrs.append(int(getattr(dt, "data_ptr", 0)))
            wire_obj = getattr(dt, "__dict__", {}).get("_pypto_wire_tensor")
            if wire_obj is None:
                wire_cached = False
                wire_ids.append(0)
            else:
                wire_ids.append(id(wire_obj))

        metadata: dict[str, MetadataValue] = {
            "execution_path": rec.handle.execution_path,
            "registered": rec.handle.is_registered,
            "resident_arg_count": len(resident_dts),
            "wire_tensor_cached": wire_cached,
            "resident_data_ptrs": tuple(data_ptrs),
            "wire_tensor_ids": tuple(wire_ids),
            "aicpu_dlopen_count": self._last_aicpu_dlopen_count,
            "host_dlopen_count": self._last_host_dlopen_count,
        }
        return ExecutionResult(
            outputs=host_outputs,
            host_time_ms=host_time_ms,
            device_time_ms=device_time_ms,
            copy_bytes_h2d=run_h2d_bytes,
            copy_bytes_d2h=run_d2h_bytes,
            metadata=metadata,
            profile=profile_trace,
        )

    @property
    def run_count(self) -> int:
        """Total number of executed kernel launches on this backend."""
        return self._run_count

    def buffer_bytes_by_role(self) -> dict[str, int]:
        """Return live device buffer byte totals grouped by BufferSpec role."""
        totals: dict[str, int] = {}
        for rec in self._live_buffers.values():
            if rec.valid and not rec.is_view:
                totals[rec.role] = totals.get(rec.role, 0) + int(rec.nbytes)
        return totals

    def stats(self) -> BackendStats:
        self._refresh_dlopen_counts()
        cid_status = self.callable_resource_status()
        return {
            "aicpu_dlopen_count": self._last_aicpu_dlopen_count,
            "host_dlopen_count": self._last_host_dlopen_count,
            "h2d_count": self._h2d_count,
            "d2h_count": self._d2h_count,
            "h2d_bytes": self._h2d_bytes,
            "d2h_bytes": self._d2h_bytes,
            "active_buffers": len(self._live_buffers),
            "active_registered_handles": int(cid_status["active_registered_handles"] or 0),
            "worker_occupied_cids": cid_status["worker_occupied_cids"],
            "poisoned": self._poisoned,
            "strace_active": self.strace_active,
        }

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.end_strace_session()
        except Exception:
            pass
        self._refresh_dlopen_counts()
        self._invalidate_all_buffers()
        for rec in self._programs.values():
            reg = rec.registration_handle
            if reg is not None:
                mark_closed = getattr(reg, "_mark_closed", None)
                if callable(mark_closed):
                    mark_closed()
            rec.registration_handle = None
        try:
            if self._worker is not None:
                self._worker.close()
        finally:
            self._closed = True
            self._cleanup_owned_compile_root()


__all__ = ["PyPTOBackend"]
