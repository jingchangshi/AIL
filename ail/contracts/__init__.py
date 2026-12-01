"""Public contract exports for AIL."""

from ail.contracts.backend import (
    BackendStats,
    BackendTarget,
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    DeviceBackend,
    ExecutionResult,
    HostArray,
    MetadataValue,
    ProfileTrace,
    ProgramSpec,
)
from ail.contracts.errors import (
    AILError,
    BackendError,
    CompilationError,
    DevicePoisonedError,
    InvalidBufferHandleError,
    UnsupportedShapeError,
)

__all__ = [
    "AILError",
    "BackendError",
    "BackendStats",
    "BackendTarget",
    "BufferHandle",
    "BufferSpec",
    "CompilationError",
    "CompiledProgramHandle",
    "DeviceBackend",
    "DevicePoisonedError",
    "ExecutionResult",
    "HostArray",
    "InvalidBufferHandleError",
    "MetadataValue",
    "ProfileTrace",
    "ProgramSpec",
    "UnsupportedShapeError",
]
