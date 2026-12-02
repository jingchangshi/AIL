"""Minimal single-request resident GDN block runner on PyPTOBackend (TMR)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import inspect
from pathlib import Path
import time
from typing import Any
from weakref import WeakKeyDictionary, WeakValueDictionary

import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.dtypes import normalize_dtype_name, to_host_torch_tensor
from ail.backends.pypto.gdn_block import (
    make_gated_rmsnorm_kernel,
    make_in_proj_a_kernel,
    make_in_proj_b_kernel,
    make_in_proj_qkv_kernel,
    make_in_proj_z_kernel,
    make_out_proj_kernel,
)
from ail.contracts.backend import (
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    ExecutionResult,
    HostArray,
    ProgramSpec,
)
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec
from ail.models.qwen3_8_gdn.weights import (
    GdnLayerWeights,
    load_gdn_layer_weights,
    validate_gdn_layer_weights,
)

try:
    from ail.backends.pypto.gdn_prefill import PyPTOGdnPrefill as _ImportedPyPTOGdnPrefill
except ImportError:  # pragma: no cover - Phase 1 before gdn_prefill merge
    _ImportedPyPTOGdnPrefill = None  # type: ignore[assignment]

try:
    from ail.backends.pypto.gdn_decode import PyPTOGdnDecode as _ImportedPyPTOGdnDecode
except ImportError:  # pragma: no cover - Phase 1 before gdn_decode merge
    _ImportedPyPTOGdnDecode = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ResidentGdnWeights:
    """Device-resident BF16 weight BufferHandles for one Qwen3.8 GDN layer."""

    in_proj_qkv: BufferHandle
    in_proj_z: BufferHandle
    in_proj_a: BufferHandle
    in_proj_b: BufferHandle
    conv1d_weight: BufferHandle
    a_log: BufferHandle
    dt_bias: BufferHandle
    norm_weight: BufferHandle
    out_proj: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (
            self.in_proj_qkv,
            self.in_proj_z,
            self.in_proj_a,
            self.in_proj_b,
            self.conv1d_weight,
            self.a_log,
            self.dt_bias,
            self.norm_weight,
            self.out_proj,
        )


@dataclass
class _SlotRecord:
    slot_id: int
    conv_state: BufferHandle
    recurrent_state: BufferHandle
    seq_pos: int = 0
    is_valid: bool = True
    invalid_reason: str | None = None


@dataclass(frozen=True)
class _BlockStagePrograms:
    seq_len: int
    o_dtype: str
    in_proj_qkv: CompiledProgramHandle
    in_proj_z: CompiledProgramHandle
    in_proj_a: CompiledProgramHandle
    in_proj_b: CompiledProgramHandle
    gated_rmsnorm: CompiledProgramHandle
    out_proj: CompiledProgramHandle

    def all_programs(self) -> tuple[CompiledProgramHandle, ...]:
        return (
            self.in_proj_qkv,
            self.in_proj_z,
            self.in_proj_a,
            self.in_proj_b,
            self.gated_rmsnorm,
            self.out_proj,
        )


@dataclass(frozen=True)
class _WorkspaceBuffers:
    seq_len: int
    o_dtype: str
    x: BufferHandle
    qkv: BufferHandle
    z: BufferHandle
    a_proj: BufferHandle
    b_proj: BufferHandle
    o: BufferHandle
    y: BufferHandle
    out: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (
            self.x,
            self.qkv,
            self.z,
            self.a_proj,
            self.b_proj,
            self.o,
            self.y,
            self.out,
        )


_RUNNER_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()


def _coerce_weights(
    weights: GdnLayerWeights | Mapping[str, torch.Tensor] | str | Path,
    config: Qwen38GdnConfig,
) -> GdnLayerWeights:
    if isinstance(weights, GdnLayerWeights):
        return validate_gdn_layer_weights(weights.as_dict(), config, strict_bf16=True)
    if isinstance(weights, (str, Path)):
        return load_gdn_layer_weights(weights, config, strict_bf16=True)
    if isinstance(weights, Mapping):
        return validate_gdn_layer_weights(dict(weights), config, strict_bf16=True)
    raise TypeError(
        f"weights must be GdnLayerWeights, Mapping[str, Tensor], or path; got {type(weights).__name__}"
    )


class PyPTOGdnRunner:
    """Single-request resident GDN block runner built on PyPTOBackend (TMR)."""

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38GdnConfig,
        weights: GdnLayerWeights | Mapping[str, torch.Tensor] | str | Path,
        *,
        runtime: str = "tensormap_and_ringbuffer",
        core_out_dtype: str | None = None,
        prefill_core: Any | None = None,
        decode_core: Any | None = None,
        owns_backend: bool = False,
    ) -> None:
        if runtime != "tensormap_and_ringbuffer":
            raise CompilationError(
                f"PyPTOGdnRunner P1 mainline requires runtime='tensormap_and_ringbuffer', got {runtime!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOGdnRunner on a poisoned backend")
        backend_rt = getattr(backend, "_runtime_name", runtime)
        if backend_rt != runtime:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match runner runtime {runtime!r}"
            )

        self._backend = backend
        self._config = config
        self._runtime = runtime
        self._owns_backend = bool(owns_backend)
        self._closed = False
        self._state_spec = GdnStateSpec.from_config(
            config, conv_dtype=torch.float32, recurrent_dtype=torch.float32
        )

        def _core_declared_out_dtype(core: Any) -> str | None:
            if core is None:
                return None
            raw = getattr(core, "out_dtype", None)
            if raw is None:
                raw = getattr(core, "_default_out_dtype", None)
            return normalize_dtype_name(str(raw)) if raw is not None else None

        prefill_declared = _core_declared_out_dtype(prefill_core)
        decode_declared = _core_declared_out_dtype(decode_core)

        if core_out_dtype is not None:
            self._core_out_dtype = normalize_dtype_name(core_out_dtype)
        else:
            self._core_out_dtype = decode_declared or prefill_declared or "bf16"

        if self._core_out_dtype not in ("bf16", "fp32"):
            raise UnsupportedShapeError(
                f"Unsupported core_out_dtype {self._core_out_dtype!r}; expected 'bf16' or 'fp32'"
            )
        if prefill_declared is not None and prefill_declared != self._core_out_dtype:
            raise UnsupportedShapeError(
                f"prefill_core.out_dtype {prefill_declared!r} does not match "
                f"runner core_out_dtype {self._core_out_dtype!r}"
            )
        if decode_declared is not None and decode_declared != self._core_out_dtype:
            raise UnsupportedShapeError(
                f"decode_core.out_dtype {decode_declared!r} does not match "
                f"runner core_out_dtype {self._core_out_dtype!r}"
            )

        self._prefill_init_error: str | None = None
        if prefill_core is not None:
            self._prefill_core = prefill_core
        elif _ImportedPyPTOGdnPrefill is not None:
            try:
                self._prefill_core = _ImportedPyPTOGdnPrefill(
                    backend, config, runtime=runtime, out_dtype=self._core_out_dtype
                )
            except UnsupportedShapeError as exc:
                self._prefill_core = None
                self._prefill_init_error = str(exc)
        else:
            self._prefill_core = None

        if decode_core is not None:
            self._decode_core = decode_core
        elif _ImportedPyPTOGdnDecode is not None:
            self._decode_core = _ImportedPyPTOGdnDecode(
                backend, config, runtime=runtime, out_dtype=self._core_out_dtype
            )
        else:
            self._decode_core = None

        layer_w = _coerce_weights(weights, config)
        pre_stats = backend.stats()
        self._weights = ResidentGdnWeights(
            in_proj_qkv=self._alloc_weight(layer_w.in_proj_qkv),
            in_proj_z=self._alloc_weight(layer_w.in_proj_z),
            in_proj_a=self._alloc_weight(layer_w.in_proj_a),
            in_proj_b=self._alloc_weight(layer_w.in_proj_b),
            conv1d_weight=self._alloc_weight(layer_w.conv1d_weight),
            a_log=self._alloc_weight(layer_w.a_log),
            dt_bias=self._alloc_weight(layer_w.dt_bias),
            norm_weight=self._alloc_weight(layer_w.norm_weight),
            out_proj=self._alloc_weight(layer_w.out_proj),
        )
        post_stats = backend.stats()
        self._init_weight_h2d_bytes = int(post_stats.get("h2d_bytes", 0)) - int(
            pre_stats.get("h2d_bytes", 0)
        )

        self._slots: dict[int, _SlotRecord] = {}
        self._next_slot_id = 0
        self._stage_programs: dict[tuple[int, str], _BlockStagePrograms] = {}
        self._workspaces: dict[tuple[int, str], _WorkspaceBuffers] = {}

    def _alloc_weight(self, tensor: torch.Tensor) -> BufferHandle:
        return self._backend.alloc_buffer(
            BufferSpec(tuple(tensor.shape), "bf16", "weight"),
            slot_id=0,
            init_data=tensor.contiguous(),
        )

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOGdnRunner is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Underlying PyPTOBackend is poisoned")

    def _require_slot(self, slot_id: int, *, require_valid: bool = True) -> _SlotRecord:
        self._require_open()
        if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id not in self._slots:
            raise KeyError(f"Unknown GDN slot_id={slot_id!r}")
        slot = self._slots[slot_id]
        if require_valid and not slot.is_valid:
            raise RuntimeError(
                f"GDN slot {slot_id} is invalidated: {slot.invalid_reason or 'unknown'}"
            )
        if not slot.conv_state.is_valid or not slot.recurrent_state.is_valid:
            slot.is_valid = False
            slot.invalid_reason = "device state buffer handle invalidated"
            raise RuntimeError(f"GDN slot {slot_id} device buffer handles are invalidated")
        return slot

    @property
    def config(self) -> Qwen38GdnConfig:
        return self._config

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def runtime(self) -> str:
        return self._runtime

    @property
    def core_out_dtype(self) -> str:
        return self._core_out_dtype

    @property
    def weights(self) -> ResidentGdnWeights:
        return self._weights

    @property
    def init_weight_h2d_bytes(self) -> int:
        return self._init_weight_h2d_bytes

    @property
    def active_slots(self) -> tuple[int, ...]:
        return tuple(sorted(self._slots))

    def alloc_slot(
        self,
        slot_id: int | None = None,
        *,
        initial_state: GdnRequestState | None = None,
    ) -> int:
        """Allocate isolated resident ``conv_state`` and ``recurrent_state`` buffers for a request."""
        self._require_open()
        if slot_id is None:
            while self._next_slot_id in self._slots:
                self._next_slot_id += 1
            sid = self._next_slot_id
            self._next_slot_id += 1
        else:
            if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0:
                raise ValueError(f"slot_id must be a non-negative int, got {slot_id!r}")
            if slot_id in self._slots:
                raise ValueError(f"GDN slot_id={slot_id} is already allocated")
            sid = slot_id
            self._next_slot_id = max(self._next_slot_id, sid + 1)

        if initial_state is not None:
            expected_spec = GdnStateSpec.from_config(
                self._config,
                conv_dtype=initial_state.spec.conv_dtype,
                recurrent_dtype=initial_state.spec.recurrent_dtype,
            )
            if (
                initial_state.spec.conv_shape != expected_spec.conv_shape
                or initial_state.spec.recurrent_shape != expected_spec.recurrent_shape
            ):
                raise ValueError(
                    f"initial_state spec {initial_state.spec} incompatible with {self._config.name}"
                )
            initial_state.validate(require_valid=True)
            conv_init = initial_state.conv_state.detach().cpu().to(torch.float32).contiguous()
            rec_init = initial_state.recurrent_state.detach().cpu().to(torch.float32).contiguous()
            conv_buf = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.conv_shape, "fp32", "state"),
                slot_id=sid,
                init_data=conv_init,
            )
            rec_buf = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.recurrent_shape, "fp32", "state"),
                slot_id=sid,
                init_data=rec_init,
            )
            seq_pos = initial_state.seq_pos
        else:
            conv_buf = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.conv_shape, "fp32", "state", zero_init=True),
                slot_id=sid,
            )
            rec_buf = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.recurrent_shape, "fp32", "state", zero_init=True),
                slot_id=sid,
            )
            seq_pos = 0

        self._slots[sid] = _SlotRecord(
            slot_id=sid,
            conv_state=conv_buf,
            recurrent_state=rec_buf,
            seq_pos=seq_pos,
            is_valid=True,
            invalid_reason=None,
        )
        return sid

    def reset_slot(self, slot_id: int) -> None:
        """Zero resident device state buffers for ``slot_id`` and restore validity."""
        slot = self._require_slot(slot_id, require_valid=False)
        self._backend.reset_buffer(slot.conv_state, 0.0)
        self._backend.reset_buffer(slot.recurrent_state, 0.0)
        slot.seq_pos = 0
        slot.is_valid = True
        slot.invalid_reason = None

    def free_slot(self, slot_id: int) -> None:
        """Free resident device state buffers for ``slot_id``."""
        slot = self._require_slot(slot_id, require_valid=False)
        try:
            self._backend.free_buffer(slot.conv_state)
        finally:
            try:
                self._backend.free_buffer(slot.recurrent_state)
            finally:
                self._slots.pop(slot_id, None)

    def slot_handles(self, slot_id: int) -> tuple[BufferHandle, BufferHandle]:
        """Return ``(conv_state, recurrent_state)`` resident BufferHandles for ``slot_id``."""
        slot = self._require_slot(slot_id, require_valid=False)
        return slot.conv_state, slot.recurrent_state

    def slot_metadata(self, slot_id: int) -> dict[str, Any]:
        """Return host-side slot status metadata without any D2H copy."""
        slot = self._require_slot(slot_id, require_valid=False)
        return {
            "slot_id": slot.slot_id,
            "seq_pos": slot.seq_pos,
            "is_valid": slot.is_valid,
            "invalid_reason": slot.invalid_reason,
            "conv_handle_valid": slot.conv_state.is_valid,
            "recurrent_handle_valid": slot.recurrent_state.is_valid,
        }

    def get_slot_state(self, slot_id: int, *, allow_invalid: bool = False) -> GdnRequestState:
        """Explicit test-observation D2H snapshot of ``conv_state`` and ``recurrent_state``."""
        slot = self._require_slot(slot_id, require_valid=not allow_invalid)
        conv_host = to_host_torch_tensor(
            self._backend.copy_d2h(slot.conv_state),
            expected_shape=self._state_spec.conv_shape,
            expected_dtype="fp32",
        )
        rec_host = to_host_torch_tensor(
            self._backend.copy_d2h(slot.recurrent_state),
            expected_shape=self._state_spec.recurrent_shape,
            expected_dtype="fp32",
        )
        return GdnRequestState(
            spec=self._state_spec,
            conv_state=conv_host,
            recurrent_state=rec_host,
            slot_id=slot.slot_id,
            seq_pos=slot.seq_pos,
            is_valid=slot.is_valid,
            invalid_reason=slot.invalid_reason,
        )

    def _compile_and_register(
        self,
        program_id: str,
        kernel_name: str,
        shape_bucket: tuple[int, ...],
        callable_fn: Any,
        sample_args: tuple[object, ...],
        *,
        dtype: str = "bf16",
    ) -> CompiledProgramHandle:
        spec = ProgramSpec(
            program_id=program_id,
            kernel_name=kernel_name,
            dtype=dtype,
            shape_bucket=shape_bucket,
            extra_key=(f"cfg={self._config.name}", f"rt={self._runtime}"),
        )
        backend_cache = _RUNNER_PROGRAM_CACHE.get(self._backend)
        if backend_cache is None:
            backend_cache = WeakValueDictionary()
            _RUNNER_PROGRAM_CACHE[self._backend] = backend_cache
        cached = backend_cache.get(spec.program_id)
        if cached is not None:
            if cached.is_registered:
                return cached
            try:
                return self._backend.register(cached)
            except CompilationError as exc:
                if "Unknown compiled program" not in str(exc):
                    raise
        prog = self._backend.compile(spec, callable_fn, sample_args)
        handle = self._backend.register(prog)
        backend_cache[spec.program_id] = handle
        return handle

    def _ensure_stage_programs(self, seq_len: int) -> _BlockStagePrograms:
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
            raise UnsupportedShapeError(f"seq_len must be a positive int, got {seq_len!r}")
        key = (seq_len, self._core_out_dtype)
        cached = self._stage_programs.get(key)
        if cached is not None and all(p.is_registered for p in cached.all_programs()):
            return cached

        cfg = self._config
        eps_key = f"{float(cfg.rms_norm_eps):.17g}"
        eps_id = eps_key.replace("-", "m").replace("+", "p").replace(".", "d")
        tag = (
            f"{cfg.name}_k{cfg.hidden_size}_h{cfg.linear_num_value_heads}_"
            f"hg{cfg.linear_num_key_heads}_d{cfg.linear_key_head_dim}x{cfg.linear_value_head_dim}_"
            f"eps{eps_id}_t{seq_len}_{self._core_out_dtype}"
        )
        x_s = torch.empty((seq_len, cfg.hidden_size), dtype=torch.bfloat16)
        qkv_s = torch.empty((seq_len, cfg.qkv_width), dtype=torch.bfloat16)
        z_s = torch.empty((seq_len, cfg.value_width), dtype=torch.bfloat16)
        ab_s = torch.empty((seq_len, cfg.linear_num_value_heads), dtype=torch.bfloat16)
        o_torch_dt = torch.float32 if self._core_out_dtype == "fp32" else torch.bfloat16
        o_s = torch.empty((seq_len, cfg.value_width), dtype=o_torch_dt)
        y_s = torch.empty((seq_len, cfg.value_width), dtype=torch.bfloat16)

        p_qkv = self._compile_and_register(
            f"gdn_in_proj_qkv_{tag}",
            "in_proj_qkv",
            (seq_len, cfg.hidden_size, cfg.qkv_width),
            make_in_proj_qkv_kernel(seq_len, cfg, out_dtype="bf16"),
            (x_s, self._weights.in_proj_qkv, qkv_s),
        )
        p_z = self._compile_and_register(
            f"gdn_in_proj_z_{tag}",
            "in_proj_z",
            (seq_len, cfg.hidden_size, cfg.value_width),
            make_in_proj_z_kernel(seq_len, cfg, out_dtype="bf16"),
            (x_s, self._weights.in_proj_z, z_s),
        )
        p_a = self._compile_and_register(
            f"gdn_in_proj_a_{tag}",
            "in_proj_a",
            (seq_len, cfg.hidden_size, cfg.linear_num_value_heads),
            make_in_proj_a_kernel(seq_len, cfg, out_dtype="bf16"),
            (x_s, self._weights.in_proj_a, ab_s),
        )
        p_b = self._compile_and_register(
            f"gdn_in_proj_b_{tag}",
            "in_proj_b",
            (seq_len, cfg.hidden_size, cfg.linear_num_value_heads),
            make_in_proj_b_kernel(seq_len, cfg, out_dtype="bf16"),
            (x_s, self._weights.in_proj_b, ab_s),
        )
        p_norm = self._compile_and_register(
            f"gdn_gated_rmsnorm_{tag}",
            "gated_rmsnorm",
            (seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
            make_gated_rmsnorm_kernel(
                seq_len,
                cfg.linear_num_value_heads,
                cfg.linear_value_head_dim,
                eps=cfg.rms_norm_eps,
                o_dtype=self._core_out_dtype,
                out_dtype="bf16",
            ),
            (o_s, z_s, self._weights.norm_weight, y_s),
        )
        p_out = self._compile_and_register(
            f"gdn_out_proj_{tag}",
            "out_proj",
            (seq_len, cfg.value_width, cfg.hidden_size),
            make_out_proj_kernel(seq_len, cfg, out_dtype="bf16"),
            (y_s, self._weights.out_proj, x_s),
        )
        programs = _BlockStagePrograms(
            seq_len=seq_len,
            o_dtype=self._core_out_dtype,
            in_proj_qkv=p_qkv,
            in_proj_z=p_z,
            in_proj_a=p_a,
            in_proj_b=p_b,
            gated_rmsnorm=p_norm,
            out_proj=p_out,
        )
        self._stage_programs[key] = programs
        return programs

    def _ensure_workspace(self, seq_len: int) -> _WorkspaceBuffers:
        key = (seq_len, self._core_out_dtype)
        ws = self._workspaces.get(key)
        if ws is not None and all(h.is_valid for h in ws.all_handles()):
            return ws
        cfg = self._config
        ws = _WorkspaceBuffers(
            seq_len=seq_len,
            o_dtype=self._core_out_dtype,
            x=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.hidden_size), "bf16", "io", zero_init=True)),
            qkv=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.qkv_width), "bf16", "io", zero_init=True)),
            z=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io", zero_init=True)),
            a_proj=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.linear_num_value_heads), "bf16", "io", zero_init=True)),
            b_proj=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.linear_num_value_heads), "bf16", "io", zero_init=True)),
            o=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), self._core_out_dtype, "io", zero_init=True)),
            y=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io", zero_init=True)),
            out=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.hidden_size), "bf16", "io", zero_init=True)),
        )
        self._workspaces[key] = ws
        return ws

    def prepare_prefill(self, seq_len: int) -> None:
        """Compile, register, and pre-allocate resident workspace for ``seq_len`` prefill."""
        self._require_open()
        self._ensure_stage_programs(seq_len)
        self._ensure_workspace(seq_len)
        if self._prefill_core is None:
            if self._prefill_init_error is not None:
                raise UnsupportedShapeError(self._prefill_init_error)
            return
        prepare_fn = self._prefill_core.prepare
        try:
            sig = inspect.signature(prepare_fn)
            accepts_out_dtype = "out_dtype" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_out_dtype = True
        if accepts_out_dtype:
            prepare_fn(seq_len, out_dtype=self._core_out_dtype)
        else:
            prepare_fn(seq_len)

    def prepare_decode(self) -> None:
        """Compile, register, and pre-allocate resident workspace for ``T=1`` decode."""
        self._require_open()
        self._ensure_stage_programs(1)
        self._ensure_workspace(1)
        if self._decode_core is not None:
            self._decode_core.prepare()

    def _stage_x_to_device(
        self,
        seq_len: int,
        x: BufferHandle | HostArray,
        ws: _WorkspaceBuffers,
    ) -> tuple[BufferHandle, int]:
        expected_shape = (seq_len, self._config.hidden_size)
        if isinstance(x, BufferHandle):
            if tuple(x.shape) != expected_shape or x.dtype != "bf16":
                raise UnsupportedShapeError(
                    f"Input BufferHandle must have shape {expected_shape} and dtype 'bf16', "
                    f"got shape={tuple(x.shape)} dtype={x.dtype!r}"
                )
            return x, 0
        host_x = to_host_torch_tensor(x, expected_shape=expected_shape, expected_dtype="bf16")
        self._backend.copy_h2d(ws.x, host_x)
        return ws.x, int(host_x.numel() * host_x.element_size())

    def run_projections(
        self,
        seq_len: int,
        x: BufferHandle | HostArray,
    ) -> tuple[BufferHandle, BufferHandle, BufferHandle, BufferHandle, dict[str, Any]]:
        """Execute all 4 input BF16 projections on device and return workspace BufferHandles."""
        self._require_open()
        programs = self._ensure_stage_programs(seq_len)
        ws = self._ensure_workspace(seq_len)
        x_buf, h2d_bytes = self._stage_x_to_device(seq_len, x, ws)

        t0 = time.perf_counter()
        res_qkv = self._backend.run(programs.in_proj_qkv, [x_buf, self._weights.in_proj_qkv], [ws.qkv])
        res_z = self._backend.run(programs.in_proj_z, [x_buf, self._weights.in_proj_z], [ws.z])
        res_a = self._backend.run(programs.in_proj_a, [x_buf, self._weights.in_proj_a], [ws.a_proj])
        res_b = self._backend.run(programs.in_proj_b, [x_buf, self._weights.in_proj_b], [ws.b_proj])
        host_ms = (time.perf_counter() - t0) * 1000.0

        meta = {
            "host_time_ms": host_ms,
            "copy_bytes_h2d": h2d_bytes
            + res_qkv.copy_bytes_h2d
            + res_z.copy_bytes_h2d
            + res_a.copy_bytes_h2d
            + res_b.copy_bytes_h2d,
            "copy_bytes_d2h": res_qkv.copy_bytes_d2h
            + res_z.copy_bytes_d2h
            + res_a.copy_bytes_d2h
            + res_b.copy_bytes_d2h,
        }
        return ws.qkv, ws.z, ws.a_proj, ws.b_proj, meta

    def run_gated_rmsnorm_and_out_proj(
        self,
        seq_len: int,
        o_buf: BufferHandle,
        z_buf: BufferHandle,
        *,
        out_buf: BufferHandle | None = None,
    ) -> tuple[BufferHandle, dict[str, Any]]:
        """Execute ``gated_rmsnorm`` and ``out_proj`` on device-resident buffers."""
        self._require_open()
        programs = self._ensure_stage_programs(seq_len)
        ws = self._ensure_workspace(seq_len)
        expected_val_shape = (seq_len, self._config.value_width)
        expected_out_shape = (seq_len, self._config.hidden_size)
        if tuple(o_buf.shape) != expected_val_shape or o_buf.dtype != self._core_out_dtype:
            raise UnsupportedShapeError(
                f"o_buf must have shape {expected_val_shape} and dtype {self._core_out_dtype!r}, "
                f"got shape={tuple(o_buf.shape)} dtype={o_buf.dtype!r}"
            )
        if tuple(z_buf.shape) != expected_val_shape or z_buf.dtype != "bf16":
            raise UnsupportedShapeError(
                f"z_buf must have shape {expected_val_shape} and dtype 'bf16', "
                f"got shape={tuple(z_buf.shape)} dtype={z_buf.dtype!r}"
            )
        target_out = ws.out if out_buf is None else out_buf
        if tuple(target_out.shape) != expected_out_shape or target_out.dtype != "bf16":
            raise UnsupportedShapeError(
                f"out_buf must have shape {expected_out_shape} and dtype 'bf16', "
                f"got shape={tuple(target_out.shape)} dtype={target_out.dtype!r}"
            )

        t0 = time.perf_counter()
        res_norm = self._backend.run(
            programs.gated_rmsnorm,
            [o_buf, z_buf, self._weights.norm_weight],
            [ws.y],
        )
        res_out = self._backend.run(
            programs.out_proj,
            [ws.y, self._weights.out_proj],
            [target_out],
        )
        host_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "host_time_ms": host_ms,
            "copy_bytes_h2d": res_norm.copy_bytes_h2d + res_out.copy_bytes_h2d,
            "copy_bytes_d2h": res_norm.copy_bytes_d2h + res_out.copy_bytes_d2h,
        }
        return target_out, meta

    def prefill(
        self,
        slot_id: int,
        x: BufferHandle | HostArray,
        *,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run full resident GDN block prefill on ``slot_id``."""
        slot = self._require_slot(slot_id, require_valid=True)
        if self._prefill_core is None:
            if self._prefill_init_error is not None:
                raise UnsupportedShapeError(self._prefill_init_error)
            raise CompilationError(
                "PyPTOGdnPrefill is not available in this Phase 1 worktree; "
                "pass prefill_core=... or integrate ail/backends/pypto/gdn_prefill.py"
            )
        try:
            if isinstance(x, BufferHandle):
                if len(x.shape) != 2 or x.shape[0] <= 0 or x.shape[1] != self._config.hidden_size:
                    raise UnsupportedShapeError(
                        f"x BufferHandle must have shape [T>0, {self._config.hidden_size}], "
                        f"got {tuple(x.shape)}"
                    )
                seq_len = int(x.shape[0])
            else:
                host_t = to_host_torch_tensor(x, expected_dtype="bf16")
                if host_t.ndim != 2 or host_t.shape[0] <= 0 or host_t.shape[1] != self._config.hidden_size:
                    raise UnsupportedShapeError(
                        f"x must have shape [T>0, {self._config.hidden_size}], got {tuple(host_t.shape)}"
                    )
                seq_len = int(host_t.shape[0])
                x = host_t

            t0 = time.perf_counter()
            self.prepare_prefill(seq_len)
            ws = self._ensure_workspace(seq_len)
            qkv_buf, z_buf, a_buf, b_buf, proj_meta = self.run_projections(seq_len, x)
            core_res = self._prefill_core.run_prefill_core(
                qkv_raw=qkv_buf,
                a_proj=a_buf,
                b_proj=b_buf,
                conv1d_weight=self._weights.conv1d_weight,
                a_log=self._weights.a_log,
                dt_bias=self._weights.dt_bias,
                conv_state=slot.conv_state,
                recurrent_state=slot.recurrent_state,
                out_o=ws.o,
                seq_len=seq_len,
            )
            out_buf, tail_meta = self.run_gated_rmsnorm_and_out_proj(seq_len, ws.o, z_buf)

            d2h_bytes = int(proj_meta["copy_bytes_d2h"]) + int(core_res.copy_bytes_d2h) + int(
                tail_meta["copy_bytes_d2h"]
            )
            h2d_bytes = int(proj_meta["copy_bytes_h2d"]) + int(core_res.copy_bytes_h2d) + int(
                tail_meta["copy_bytes_h2d"]
            )
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = out_buf
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(out_buf),
                    expected_shape=(seq_len, self._config.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(result_out.numel() * result_out.element_size())

            slot.seq_pos += seq_len
            host_ms = (time.perf_counter() - t0) * 1000.0
            stats = self._backend.stats()
            exec_res = ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=host_ms,
                device_time_ms=None,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "prefill",
                    "slot_id": slot.slot_id,
                    "seq_len": seq_len,
                    "seq_pos": slot.seq_pos,
                    "runtime": self._runtime,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                    "host_dlopen_count": int(stats.get("host_dlopen_count", 0)),
                },
            )
            return result_out, exec_res
        except Exception as exc:
            slot.is_valid = False
            slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def decode_step(
        self,
        slot_id: int,
        x_t: BufferHandle | HostArray,
        *,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one genuine ``T=1`` resident GDN block decode step on ``slot_id``."""
        slot = self._require_slot(slot_id, require_valid=True)
        if self._decode_core is None:
            raise CompilationError(
                "PyPTOGdnDecode is not available in this Phase 1 worktree; "
                "pass decode_core=... or integrate ail/backends/pypto/gdn_decode.py"
            )
        try:
            expected_shape = (1, self._config.hidden_size)
            if isinstance(x_t, BufferHandle):
                if tuple(x_t.shape) != expected_shape or x_t.dtype != "bf16":
                    raise UnsupportedShapeError(
                        f"x_t BufferHandle must have shape {expected_shape} and dtype 'bf16', "
                        f"got shape={tuple(x_t.shape)} dtype={x_t.dtype!r}"
                    )
            else:
                host_t = to_host_torch_tensor(x_t, expected_dtype="bf16")
                if tuple(host_t.shape) != expected_shape:
                    raise UnsupportedShapeError(
                        f"x_t must have shape {expected_shape}, got {tuple(host_t.shape)}"
                    )
                x_t = host_t

            t0 = time.perf_counter()
            self.prepare_decode()
            ws = self._ensure_workspace(1)
            qkv_buf, z_buf, a_buf, b_buf, proj_meta = self.run_projections(1, x_t)
            core_res = self._decode_core.run_decode_step(
                qkv_raw=qkv_buf,
                a_proj=a_buf,
                b_proj=b_buf,
                conv1d_weight=self._weights.conv1d_weight,
                a_log=self._weights.a_log,
                dt_bias=self._weights.dt_bias,
                conv_state=slot.conv_state,
                recurrent_state=slot.recurrent_state,
                out_o=ws.o,
            )
            out_buf, tail_meta = self.run_gated_rmsnorm_and_out_proj(1, ws.o, z_buf)

            d2h_bytes = int(proj_meta["copy_bytes_d2h"]) + int(core_res.copy_bytes_d2h) + int(
                tail_meta["copy_bytes_d2h"]
            )
            h2d_bytes = int(proj_meta["copy_bytes_h2d"]) + int(core_res.copy_bytes_h2d) + int(
                tail_meta["copy_bytes_h2d"]
            )
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = out_buf
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(out_buf),
                    expected_shape=expected_shape,
                    expected_dtype="bf16",
                )
                d2h_bytes += int(result_out.numel() * result_out.element_size())

            slot.seq_pos += 1
            host_ms = (time.perf_counter() - t0) * 1000.0
            stats = self._backend.stats()
            exec_res = ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=host_ms,
                device_time_ms=None,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "decode_t1",
                    "slot_id": slot.slot_id,
                    "seq_len": 1,
                    "seq_pos": slot.seq_pos,
                    "runtime": self._runtime,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                    "host_dlopen_count": int(stats.get("host_dlopen_count", 0)),
                },
            )
            return result_out, exec_res
        except Exception as exc:
            slot.is_valid = False
            slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def close(self) -> None:
        """Release runner-owned device buffers and optionally close owned backend."""
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                for sid in list(self._slots):
                    try:
                        self.free_slot(sid)
                    except Exception:
                        pass
                for ws in self._workspaces.values():
                    for handle in ws.all_handles():
                        if handle.is_valid:
                            try:
                                self._backend.free_buffer(handle)
                            except Exception:
                                pass
                for handle in self._weights.all_handles():
                    if handle.is_valid:
                        try:
                            self._backend.free_buffer(handle)
                        except Exception:
                            pass
                for programs in self._stage_programs.values():
                    for prog in programs.all_programs():
                        if prog.is_registered:
                            try:
                                self._backend.unregister(prog)
                            except Exception:
                                pass
        finally:
            self._slots.clear()
            self._workspaces.clear()
            self._stage_programs.clear()
            self._closed = True
            if self._owns_backend:
                self._backend.close()


__all__ = ["PyPTOGdnRunner", "ResidentGdnWeights"]
