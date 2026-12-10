"""Opaque handles and backend-private records for PyPTOBackend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ail.contracts.backend import ProgramSpec


@dataclass(frozen=True)
class PyPTOBufferHandle:
    """Opaque BufferHandle that stores zero pypto/DeviceTensor/pointer state."""

    handle_id: str
    shape: tuple[int, ...]
    dtype: str
    slot_id: int
    _owner_id: str = field(repr=False, compare=False)
    _is_valid_fn: Callable[[str], bool] = field(repr=False, compare=False)

    @property
    def is_valid(self) -> bool:
        return self._is_valid_fn(self.handle_id)


@dataclass(frozen=True)
class PyPTOCompiledProgramHandle:
    """Opaque CompiledProgramHandle that stores zero pypto/RegistrationHandle state."""

    program_id: str
    compile_dir: str
    execution_path: str
    _owner_id: str = field(repr=False, compare=False)
    _is_registered_fn: Callable[[PyPTOCompiledProgramHandle], bool] = field(
        repr=False, compare=False
    )

    @property
    def is_registered(self) -> bool:
        return self._is_registered_fn(self)


@dataclass
class _BufferRecord:
    """Backend-private ownership record mapping handle_id -> DeviceTensor."""

    handle: PyPTOBufferHandle
    device_tensor: Any
    role: str
    nbytes: int
    slot_id: int
    valid: bool = True
    is_view: bool = False
    parent_handle_id: str | None = None


@dataclass
class _ProgramRecord:
    """Backend-private record mapping program_id -> CompiledProgram & RegistrationHandle."""

    handle: PyPTOCompiledProgramHandle
    spec: ProgramSpec
    compiled_program: Any
    registration_handle: Any | None = None
    param_infos: tuple[Any, ...] = ()
    output_indices: tuple[int, ...] = ()
    host_tensor_indices: tuple[int, ...] = ()
    has_return: bool = True


__all__ = [
    "PyPTOBufferHandle",
    "PyPTOCompiledProgramHandle",
    "_BufferRecord",
    "_ProgramRecord",
]
