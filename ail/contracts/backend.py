"""Backend-neutral execution and buffer contracts (T0 boundary)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict, runtime_checkable

# Single justified Any at the foreign host array boundary (e.g. torch.Tensor or
# numpy.ndarray) so contracts remain free of backend/oracle library imports.
type HostArray = Any
type MetadataValue = str | int | float | bool | None | tuple["MetadataValue", ...]


@dataclass(frozen=True)
class BackendTarget:
    """Target device and execution configuration for a backend instance."""

    backend_type: str
    execution_mode: Literal["onboard", "sim"]
    runtime_kind: str
    device_id: int

    def __post_init__(self) -> None:
        if not self.backend_type.strip():
            raise ValueError("backend_type must be non-empty")
        if self.execution_mode not in ("onboard", "sim"):
            raise ValueError(
                f"execution_mode must be 'onboard' or 'sim', got {self.execution_mode!r}"
            )
        if not self.runtime_kind.strip():
            raise ValueError("runtime_kind must be non-empty")
        if (
            isinstance(self.device_id, bool)
            or not isinstance(self.device_id, int)
            or self.device_id < 0
        ):
            raise ValueError(f"device_id must be a non-negative int, got {self.device_id!r}")


@dataclass(frozen=True)
class ProgramSpec:
    """Cache and compilation key for a device program."""

    program_id: str
    kernel_name: str
    dtype: str
    shape_bucket: tuple[int, ...]
    extra_key: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.program_id.strip():
            raise ValueError("program_id must be non-empty")
        if not self.kernel_name.strip():
            raise ValueError("kernel_name must be non-empty")
        if not self.dtype.strip():
            raise ValueError("dtype must be non-empty")
        if any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in self.shape_bucket
        ):
            raise ValueError(f"shape_bucket dimensions must be > 0 ints, got {self.shape_bucket!r}")


@dataclass(frozen=True)
class BufferSpec:
    """Allocation specification for a resident or IO device buffer."""

    shape: tuple[int, ...]
    dtype: str
    role: Literal["weight", "state", "io"]
    zero_init: bool = False

    def __post_init__(self) -> None:
        if not self.shape or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in self.shape
        ):
            raise ValueError(f"shape must be non-empty with dims > 0 ints, got {self.shape!r}")
        if not self.dtype.strip():
            raise ValueError("dtype must be non-empty")
        if self.role not in ("weight", "state", "io"):
            raise ValueError(f"role must be 'weight', 'state', or 'io', got {self.role!r}")


@runtime_checkable
class BufferHandle(Protocol):
    """Opaque handle representing an allocated backend buffer."""

    @property
    def handle_id(self) -> str: ...

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> str: ...

    @property
    def slot_id(self) -> int: ...

    @property
    def is_valid(self) -> bool: ...


@runtime_checkable
class CompiledProgramHandle(Protocol):
    """Opaque handle representing a compiled (and optionally registered) program."""

    @property
    def program_id(self) -> str: ...

    @property
    def compile_dir(self) -> str: ...

    @property
    def execution_path(self) -> str: ...

    @property
    def is_registered(self) -> bool: ...


@dataclass(frozen=True)
class ProfileTrace:
    """Optional timing breakdown and trace metadata for a single execution."""

    compile_time_ms: float | None = None
    init_time_ms: float | None = None
    transfer_time_ms: float | None = None
    steady_state_ms: float | None = None
    task_count: int | None = None
    raw_trace_path: str | None = None
    host_wall_ms: float | None = None
    device_wall_ms: float | None = None
    aicore_wall_ms: float | None = None
    effective_ms: float | None = None
    bind_ms: float | None = None
    stage_inputs_ms: float | None = None
    prepare_execution_ms: float | None = None
    runner_run_ms: float | None = None
    orch_ms: float | None = None
    sched_ms: float | None = None
    device_init_teardown_ms: float | None = None
    dispatch_overhead_ms: float | None = None
    sync_wait_ms: float | None = None
    invocation_count: int | None = None
    kernel_count: int | None = None


@dataclass(frozen=True)
class ExecutionResult:
    """Result returned by DeviceBackend.run()."""

    outputs: dict[str, HostArray]
    host_time_ms: float
    device_time_ms: float | None
    copy_bytes_h2d: int
    copy_bytes_d2h: int
    metadata: dict[str, MetadataValue] = field(default_factory=dict)
    profile: ProfileTrace | None = None


class BackendStats(TypedDict, total=False):
    """Diagnostic counters reported by DeviceBackend.stats()."""

    aicpu_dlopen_count: int
    host_dlopen_count: int
    h2d_count: int
    d2h_count: int
    h2d_bytes: int
    d2h_bytes: int
    active_buffers: int
    active_registered_handles: int
    worker_occupied_cids: int | None
    poisoned: bool
    strace_active: bool


@runtime_checkable
class DeviceBackend(Protocol):
    """Backend-neutral device execution contract."""

    def compile(
        self,
        spec: ProgramSpec,
        callable_fn: Callable[..., object],
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> CompiledProgramHandle: ...

    def register(self, program: CompiledProgramHandle) -> CompiledProgramHandle: ...

    def unregister(self, program: CompiledProgramHandle) -> None: ...

    def alloc_buffer(
        self,
        spec: BufferSpec,
        *,
        slot_id: int = 0,
        init_data: HostArray | None = None,
    ) -> BufferHandle: ...

    def free_buffer(self, handle: BufferHandle) -> None: ...

    def copy_h2d(self, handle: BufferHandle, host_array: HostArray) -> None: ...

    def copy_d2h(self, handle: BufferHandle) -> HostArray: ...

    def reset_buffer(self, handle: BufferHandle, value: float = 0.0) -> None: ...

    def run(
        self,
        program: CompiledProgramHandle,
        inputs: Sequence[BufferHandle | HostArray],
        outputs: Sequence[BufferHandle | HostArray] | None = None,
    ) -> ExecutionResult: ...

    def stats(self) -> BackendStats: ...

    def close(self) -> None: ...


__all__ = [
    "BackendStats",
    "BackendTarget",
    "BufferHandle",
    "BufferSpec",
    "CompiledProgramHandle",
    "DeviceBackend",
    "ExecutionResult",
    "HostArray",
    "MetadataValue",
    "ProfileTrace",
    "ProgramSpec",
]
