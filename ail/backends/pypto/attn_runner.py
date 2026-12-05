"""Ascend950 PyPTO Gated Full Attention runner with external handles & cross-layer sharing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import time
from typing import Any

import torch

from ail.backends.pypto.attn_block import (
    _SUPPORTED_ATTN_RUNTIMES,
    ATTN_PREFILL_CHUNK_TOKENS,
    PyPTOAttnBlock,
    validate_attn_a5_config,
)
from ail.backends.pypto.backend import _resolve_runtime_name
from ail.backends.pypto.dtypes import normalize_dtype_name, to_host_torch_tensor
from ail.backends.pypto.p2_contracts import DEFAULT_P2_MAX_SEQ
from ail.contracts.backend import (
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    ExecutionResult,
    HostArray,
)
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    InvalidBufferHandleError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_weights import FullAttnLayerWeights


@dataclass(frozen=True)
class AttnWeightHandles:
    """Device-resident BF16 weight BufferHandles for one Gated Full Attention layer."""

    q_proj: BufferHandle
    k_proj: BufferHandle
    v_proj: BufferHandle
    o_proj: BufferHandle
    q_norm: BufferHandle
    k_norm: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.q_norm,
            self.k_norm,
        )


@dataclass(frozen=True)
class AttnPrefillWorkspace:
    """Reusable chunked-prefill device workspace BufferHandles."""

    chunk_tokens: int
    x: BufferHandle
    q_gate: BufferHandle
    k: BufferHandle
    v: BufferHandle
    q_rot: BufferHandle
    attn_o: BufferHandle
    out: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (
            self.x,
            self.q_gate,
            self.k,
            self.v,
            self.q_rot,
            self.attn_o,
            self.out,
        )


@dataclass(frozen=True)
class AttnDecodeWorkspace:
    """Reusable T=1 decode device workspace BufferHandles."""

    x: BufferHandle
    q_gate: BufferHandle
    k: BufferHandle
    v: BufferHandle
    q_rot: BufferHandle
    attn_o: BufferHandle
    out: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (
            self.x,
            self.q_gate,
            self.k,
            self.v,
            self.q_rot,
            self.attn_o,
            self.out,
        )


@dataclass(frozen=True)
class AttnSlotMetadata:
    """Observable metadata for a single attention KV cache request slot."""

    slot_id: int
    max_seq: int
    seq_pos: int
    is_valid: bool
    invalid_reason: str | None


@dataclass
class _AttnSlotRecord:
    slot_id: int
    max_seq: int
    k_cache: BufferHandle
    v_cache: BufferHandle
    seq_pos: int = 0
    is_valid: bool = True
    invalid_reason: str | None = None


def _coerce_full_attn_weights(
    weights: FullAttnLayerWeights | Mapping[str, torch.Tensor],
    cfg: Qwen38FullConfig,
) -> FullAttnLayerWeights:
    if isinstance(weights, FullAttnLayerWeights):
        w = weights
    elif isinstance(weights, Mapping):
        w = FullAttnLayerWeights(
            q_proj=weights["q_proj"],
            k_proj=weights["k_proj"],
            v_proj=weights["v_proj"],
            o_proj=weights["o_proj"],
            q_norm=weights["q_norm"],
            k_norm=weights["k_norm"],
        )
    else:
        raise TypeError(
            "weights must be FullAttnLayerWeights or Mapping[str, Tensor], "
            f"got {type(weights).__name__}"
        )

    expected = {
        "q_proj": (cfg.q_gate_width, cfg.hidden_size),
        "k_proj": (cfg.kv_width, cfg.hidden_size),
        "v_proj": (cfg.kv_width, cfg.hidden_size),
        "o_proj": (cfg.hidden_size, cfg.q_width),
        "q_norm": (cfg.head_dim,),
        "k_norm": (cfg.head_dim,),
    }
    for name, exp_shape in expected.items():
        tensor = getattr(w, name)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"weight {name!r} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.dtype != torch.bfloat16:
            raise UnsupportedShapeError(f"weight {name!r} must be bf16, got {tensor.dtype}")
        if tuple(tensor.shape) != exp_shape:
            raise UnsupportedShapeError(
                f"weight {name!r} must have shape {exp_shape}, got {tuple(tensor.shape)}"
            )
    return w


def validate_attn_weight_handles(
    handles: AttnWeightHandles,
    cfg: Qwen38FullConfig,
) -> AttnWeightHandles:
    """Validate shapes, dtypes, and handle validity for device-resident attention weights."""
    if not isinstance(handles, AttnWeightHandles):
        raise TypeError(f"weights must be AttnWeightHandles, got {type(handles).__name__}")
    expected = {
        "q_proj": (cfg.q_gate_width, cfg.hidden_size),
        "k_proj": (cfg.kv_width, cfg.hidden_size),
        "v_proj": (cfg.kv_width, cfg.hidden_size),
        "o_proj": (cfg.hidden_size, cfg.q_width),
        "q_norm": (cfg.head_dim,),
        "k_norm": (cfg.head_dim,),
    }
    for name, exp_shape in expected.items():
        buf = getattr(handles, name)
        if not isinstance(buf, BufferHandle):
            raise TypeError(f"weight handle {name!r} must be BufferHandle, got {type(buf).__name__}")
        if not buf.is_valid:
            raise InvalidBufferHandleError(f"weight handle {name!r} is freed/invalid")
        if tuple(buf.shape) != exp_shape:
            raise UnsupportedShapeError(
                f"weight handle {name!r} must have shape {exp_shape}, got {tuple(buf.shape)}"
            )
        if normalize_dtype_name(buf.dtype) != "bf16":
            raise UnsupportedShapeError(
                f"weight handle {name!r} must have dtype 'bf16', got {buf.dtype!r}"
            )
    return handles


def alloc_attn_weight_handles(
    backend: Any,
    weights: FullAttnLayerWeights | Mapping[str, torch.Tensor],
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
) -> AttnWeightHandles:
    """Allocate device BF16 weight BufferHandles and copy synthetic/loaded layer weights H2D."""
    w = _coerce_full_attn_weights(weights, cfg)
    specs = {
        "q_proj": (cfg.q_gate_width, cfg.hidden_size),
        "k_proj": (cfg.kv_width, cfg.hidden_size),
        "v_proj": (cfg.kv_width, cfg.hidden_size),
        "o_proj": (cfg.hidden_size, cfg.q_width),
        "q_norm": (cfg.head_dim,),
        "k_norm": (cfg.head_dim,),
    }
    allocated: dict[str, BufferHandle] = {}
    try:
        for name, shape in specs.items():
            buf = backend.alloc_buffer(BufferSpec(shape, "bf16", "weight", zero_init=False))
            allocated[name] = buf
            backend.copy_h2d(buf, getattr(w, name).contiguous())
    except Exception:
        for buf in allocated.values():
            if buf.is_valid:
                try:
                    backend.free_buffer(buf)
                except Exception:
                    pass
        raise
    return AttnWeightHandles(**allocated)


def free_attn_weight_handles(backend: Any, handles: AttnWeightHandles) -> None:
    """Free a set of AttnWeightHandles allocated via `alloc_attn_weight_handles`."""
    for handle in handles.all_handles():
        if handle.is_valid:
            backend.free_buffer(handle)


def alloc_attn_prefill_workspace(
    backend: Any,
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    *,
    chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
) -> AttnPrefillWorkspace:
    """Allocate one reusable Prefill scratch workspace for `chunk_tokens`."""
    validate_attn_a5_config(cfg)
    if isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int) or chunk_tokens <= 0:
        raise UnsupportedShapeError(f"chunk_tokens must be positive int, got {chunk_tokens!r}")
    specs = {
        "x": BufferSpec((chunk_tokens, cfg.hidden_size), "bf16", "io", zero_init=True),
        "q_gate": BufferSpec((chunk_tokens, cfg.q_gate_width), "bf16", "io", zero_init=True),
        "k": BufferSpec((chunk_tokens, cfg.kv_width), "bf16", "io", zero_init=True),
        "v": BufferSpec((chunk_tokens, cfg.kv_width), "bf16", "io", zero_init=True),
        "q_rot": BufferSpec(
            (cfg.num_attention_heads, chunk_tokens, cfg.head_dim), "bf16", "io", zero_init=True
        ),
        "attn_o": BufferSpec((chunk_tokens, cfg.q_width), "bf16", "io", zero_init=True),
        "out": BufferSpec((chunk_tokens, cfg.hidden_size), "bf16", "io", zero_init=True),
    }
    bufs: dict[str, BufferHandle] = {}
    try:
        for name, spec in specs.items():
            bufs[name] = backend.alloc_buffer(spec)
    except Exception:
        for buf in bufs.values():
            if buf.is_valid:
                try:
                    backend.free_buffer(buf)
                except Exception:
                    pass
        raise
    return AttnPrefillWorkspace(chunk_tokens=chunk_tokens, **bufs)


def alloc_attn_decode_workspace(
    backend: Any,
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
) -> AttnDecodeWorkspace:
    """Allocate one reusable T=1 Decode scratch workspace."""
    validate_attn_a5_config(cfg)
    specs = {
        "x": BufferSpec((1, cfg.hidden_size), "bf16", "io", zero_init=True),
        "q_gate": BufferSpec((1, cfg.q_gate_width), "bf16", "io", zero_init=True),
        "k": BufferSpec((1, cfg.kv_width), "bf16", "io", zero_init=True),
        "v": BufferSpec((1, cfg.kv_width), "bf16", "io", zero_init=True),
        "q_rot": BufferSpec((1, cfg.q_width), "bf16", "io", zero_init=True),
        "attn_o": BufferSpec((1, cfg.q_width), "bf16", "io", zero_init=True),
        "out": BufferSpec((1, cfg.hidden_size), "bf16", "io", zero_init=True),
    }
    bufs: dict[str, BufferHandle] = {}
    try:
        for name, spec in specs.items():
            bufs[name] = backend.alloc_buffer(spec)
    except Exception:
        for buf in bufs.values():
            if buf.is_valid:
                try:
                    backend.free_buffer(buf)
                except Exception:
                    pass
        raise
    return AttnDecodeWorkspace(**bufs)


def _validate_kv_cache_pair(
    k_cache: BufferHandle,
    v_cache: BufferHandle,
    cfg: Qwen38FullConfig,
) -> int:
    for name, buf in (("k_cache", k_cache), ("v_cache", v_cache)):
        if not isinstance(buf, BufferHandle):
            raise TypeError(f"{name} must be BufferHandle, got {type(buf).__name__}")
        if not buf.is_valid:
            raise InvalidBufferHandleError(f"{name} BufferHandle is freed/invalid")
        if normalize_dtype_name(buf.dtype) != "bf16":
            raise UnsupportedShapeError(f"{name} must have dtype 'bf16', got {buf.dtype!r}")
        if len(buf.shape) != 3:
            raise UnsupportedShapeError(
                f"{name} must have 3D shape [max_seq, {cfg.num_key_value_heads}, {cfg.head_dim}], "
                f"got {tuple(buf.shape)}"
            )
    if tuple(k_cache.shape) != tuple(v_cache.shape):
        raise UnsupportedShapeError(
            f"k_cache shape {tuple(k_cache.shape)} != v_cache shape {tuple(v_cache.shape)}"
        )
    max_seq = int(k_cache.shape[0])
    if max_seq <= 0 or k_cache.shape[1:] != (cfg.num_key_value_heads, cfg.head_dim):
        raise UnsupportedShapeError(
            f"KV cache shape {tuple(k_cache.shape)} must match "
            f"[max_seq>0, {cfg.num_key_value_heads}, {cfg.head_dim}]"
        )
    return max_seq


class PyPTOAttnRunner:
    """Resident PyPTO A5 runner for Gated Full Attention with cross-layer program sharing."""

    def __init__(
        self,
        backend: Any,
        config: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        weights: (
            AttnWeightHandles | FullAttnLayerWeights | Mapping[str, torch.Tensor] | None
        ) = None,
        *,
        max_seq: int = DEFAULT_P2_MAX_SEQ,
        chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
        runtime: str = "tensormap_and_ringbuffer",
        block: PyPTOAttnBlock | None = None,
        o_proj_prefill_program: CompiledProgramHandle | None = None,
        o_proj_decode_program: CompiledProgramHandle | None = None,
        use_composite: bool = False,
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(runtime, str):
            raise TypeError(f"runtime must be a str, got {type(runtime).__name__}")
        try:
            req_rt = _resolve_runtime_name(runtime)
        except CompilationError:
            req_rt = runtime
        if req_rt not in _SUPPORTED_ATTN_RUNTIMES:
            raise CompilationError(
                f"PyPTOAttnRunner requires runtime in {_SUPPORTED_ATTN_RUNTIMES!r} "
                f"(default 'tensormap_and_ringbuffer'), got {runtime!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOAttnRunner on a poisoned backend")
        raw_backend_rt = getattr(backend, "_runtime_name", req_rt)
        backend_rt = _resolve_runtime_name(str(raw_backend_rt))
        if backend_rt != req_rt:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match runner runtime {req_rt!r}"
            )

        validate_attn_a5_config(config)
        if isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq <= 0:
            raise UnsupportedShapeError(f"max_seq must be positive int, got {max_seq!r}")
        if (
            isinstance(chunk_tokens, bool)
            or not isinstance(chunk_tokens, int)
            or chunk_tokens <= 0
        ):
            raise UnsupportedShapeError(f"chunk_tokens must be positive int, got {chunk_tokens!r}")

        self._backend = backend
        self._config = config
        self._default_max_seq = max_seq
        self._chunk_tokens = chunk_tokens
        self._runtime = req_rt
        self._use_composite = bool(use_composite)
        self._owns_backend = bool(owns_backend)
        self._closed = False

        self._owns_block = block is None
        self._block = (
            block
            if block is not None
            else PyPTOAttnBlock(
                backend,
                config,
                runtime=req_rt,
                o_proj_prefill=o_proj_prefill_program,
                o_proj_decode=o_proj_decode_program,
            )
        )

        self._default_weights: AttnWeightHandles | None = None
        self._owns_default_weights = False
        if weights is not None:
            if isinstance(weights, AttnWeightHandles):
                self._default_weights = validate_attn_weight_handles(weights, config)
            else:
                self._default_weights = alloc_attn_weight_handles(backend, weights, config)
                self._owns_default_weights = True

        self._prefill_workspaces: dict[int, AttnPrefillWorkspace] = {}
        self._decode_workspace: AttnDecodeWorkspace | None = None
        self._composite_prefill_io: dict[int, tuple[BufferHandle, BufferHandle]] = {}
        self._composite_decode_io: tuple[BufferHandle, BufferHandle] | None = None
        self._next_slot_id = 0
        self._slots: dict[int, _AttnSlotRecord] = {}

    @property
    def backend(self) -> Any:
        return self._backend

    @property
    def config(self) -> Qwen38FullConfig:
        return self._config

    @property
    def chunk_tokens(self) -> int:
        return self._chunk_tokens

    @property
    def default_max_seq(self) -> int:
        return self._default_max_seq

    @property
    def block(self) -> PyPTOAttnBlock:
        return self._block

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOAttnRunner is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Backend is poisoned: {reason}")

    def _resolve_weights(
        self,
        weights: AttnWeightHandles | None,
    ) -> AttnWeightHandles:
        resolved = self._default_weights if weights is None else weights
        if resolved is None:
            raise BackendError(
                "No Attention weights provided: pass `weights=AttnWeightHandles(...)` "
                "or initialize PyPTOAttnRunner with default weights"
            )
        return validate_attn_weight_handles(resolved, self._config)

    def _ensure_prefill_workspace(self, chunk_tokens: int) -> AttnPrefillWorkspace:
        ws = self._prefill_workspaces.get(chunk_tokens)
        if ws is not None and all(h.is_valid for h in ws.all_handles()):
            return ws
        ws = alloc_attn_prefill_workspace(
            self._backend,
            self._config,
            chunk_tokens=chunk_tokens,
        )
        self._prefill_workspaces[chunk_tokens] = ws
        return ws

    def _ensure_decode_workspace(self) -> AttnDecodeWorkspace:
        if self._decode_workspace is not None and all(
            h.is_valid for h in self._decode_workspace.all_handles()
        ):
            return self._decode_workspace
        ws = alloc_attn_decode_workspace(self._backend, self._config)
        self._decode_workspace = ws
        return ws

    @property
    def use_composite(self) -> bool:
        return self._use_composite

    def _ensure_composite_prefill_io(self, chunk_tokens: int) -> tuple[BufferHandle, BufferHandle]:
        cached = self._composite_prefill_io.get(chunk_tokens)
        if cached is not None and cached[0].is_valid and cached[1].is_valid:
            return cached
        hs = self._config.hidden_size
        x_b = self._backend.alloc_buffer(BufferSpec((chunk_tokens, hs), "bf16", "io"))
        out_b = self._backend.alloc_buffer(BufferSpec((chunk_tokens, hs), "bf16", "io"))
        self._composite_prefill_io[chunk_tokens] = (x_b, out_b)
        return x_b, out_b

    def _ensure_composite_decode_io(self) -> tuple[BufferHandle, BufferHandle]:
        if (
            self._composite_decode_io is not None
            and self._composite_decode_io[0].is_valid
            and self._composite_decode_io[1].is_valid
        ):
            return self._composite_decode_io
        hs = self._config.hidden_size
        x_b = self._backend.alloc_buffer(BufferSpec((1, hs), "bf16", "io"))
        out_b = self._backend.alloc_buffer(BufferSpec((1, hs), "bf16", "io"))
        self._composite_decode_io = (x_b, out_b)
        return x_b, out_b

    def prepare_prefill(
        self,
        *,
        chunk_tokens: int | None = None,
        max_seq: int | None = None,
    ) -> None:
        """Pre-compile shared Prefill programs and allocate Prefill workspace."""
        self._require_open()
        ct = self._chunk_tokens if chunk_tokens is None else chunk_tokens
        ms = self._default_max_seq if max_seq is None else max_seq
        if self._use_composite:
            self._block.prepare_composite_prefill(chunk_tokens=ct, max_seq=ms)
            self._ensure_composite_prefill_io(ct)
            return
        self._block.prepare_prefill(chunk_tokens=ct, max_seq=ms)
        self._ensure_prefill_workspace(ct)

    def prepare_decode(self, *, max_seq: int | None = None) -> None:
        """Pre-compile shared T=1 Decode programs and allocate Decode workspace."""
        self._require_open()
        ms = self._default_max_seq if max_seq is None else max_seq
        if self._use_composite:
            self._block.prepare_composite_decode(max_seq=ms)
            self._ensure_composite_decode_io()
            return
        self._block.prepare_decode(max_seq=ms)
        self._ensure_decode_workspace()

    def o_proj_program(
        self,
        mode: str,
        *,
        chunk_tokens: int | None = None,
        max_seq: int | None = None,
    ) -> CompiledProgramHandle:
        """Expose compiled o_proj program (`[T, 6144] @ [5120, 6144]^T`) for M3 reuse."""
        self._require_open()
        ct = self._chunk_tokens if chunk_tokens is None else chunk_tokens
        ms = self._default_max_seq if max_seq is None else max_seq
        if mode not in ("prefill", "decode"):
            raise ValueError(f"mode must be 'prefill' or 'decode', got {mode!r}")
        return self._block.o_proj_program(mode, chunk_tokens=ct, max_seq=ms)  # type: ignore[arg-type]

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        return self._block.registered_programs()

    def registered_program_count(self) -> int:
        return len(self._block.registered_programs())

    def alloc_slot(self, *, max_seq: int | None = None) -> int:
        """Allocate a request slot with resident BF16 KV cache `[max_seq, H_kv, head_dim]`."""
        self._require_open()
        ms = self._default_max_seq if max_seq is None else max_seq
        if isinstance(ms, bool) or not isinstance(ms, int) or ms <= 0:
            raise UnsupportedShapeError(f"max_seq must be positive int, got {ms!r}")
        cfg = self._config
        kv_shape = (ms, cfg.num_key_value_heads, cfg.head_dim)
        k_cache = self._backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
        try:
            v_cache = self._backend.alloc_buffer(
                BufferSpec(kv_shape, "bf16", "state", zero_init=True)
            )
        except Exception:
            if k_cache.is_valid:
                try:
                    self._backend.free_buffer(k_cache)
                except Exception:
                    pass
            raise
        slot_id = self._next_slot_id
        self._next_slot_id += 1
        self._slots[slot_id] = _AttnSlotRecord(
            slot_id=slot_id,
            max_seq=ms,
            k_cache=k_cache,
            v_cache=v_cache,
            seq_pos=0,
            is_valid=True,
            invalid_reason=None,
        )
        return slot_id

    def _require_slot(self, slot_id: int, *, require_valid: bool = True) -> _AttnSlotRecord:
        self._require_open()
        if slot_id not in self._slots:
            raise InvalidBufferHandleError(f"Unknown or freed attention slot {slot_id}")
        slot = self._slots[slot_id]
        if require_valid and not slot.is_valid:
            raise BackendError(
                f"Attention slot {slot_id} is invalidated ({slot.invalid_reason or 'error'}); "
                "call reset_slot() or free_slot() before reuse"
            )
        if not (slot.k_cache.is_valid and slot.v_cache.is_valid):
            slot.is_valid = False
            slot.invalid_reason = "KV cache BufferHandle freed"
            raise InvalidBufferHandleError(f"Attention slot {slot_id} KV cache handle is freed")
        return slot

    def slot_metadata(self, slot_id: int) -> AttnSlotMetadata:
        slot = self._require_slot(slot_id, require_valid=False)
        return AttnSlotMetadata(
            slot_id=slot.slot_id,
            max_seq=slot.max_seq,
            seq_pos=slot.seq_pos,
            is_valid=slot.is_valid,
            invalid_reason=slot.invalid_reason,
        )

    def reset_slot(self, slot_id: int) -> None:
        """Clear slot KV caches on device and restore seq_pos=0 & validity."""
        slot = self._require_slot(slot_id, require_valid=False)
        self._backend.reset_buffer(slot.k_cache)
        self._backend.reset_buffer(slot.v_cache)
        slot.seq_pos = 0
        slot.is_valid = True
        slot.invalid_reason = None

    def free_slot(self, slot_id: int) -> None:
        """Release slot device KV cache buffers."""
        if slot_id not in self._slots:
            return
        slot = self._slots.pop(slot_id)
        for handle in (slot.k_cache, slot.v_cache):
            if handle.is_valid:
                self._backend.free_buffer(handle)

    def get_slot_kv_cache(self, slot_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy resident slot `(k_cache, v_cache)` tensors back to host as BF16 tensors."""
        slot = self._require_slot(slot_id, require_valid=False)
        exp_shape = (slot.max_seq, self._config.num_key_value_heads, self._config.head_dim)
        k_host = to_host_torch_tensor(
            self._backend.copy_d2h(slot.k_cache),
            expected_shape=exp_shape,
            expected_dtype="bf16",
        )
        v_host = to_host_torch_tensor(
            self._backend.copy_d2h(slot.v_cache),
            expected_shape=exp_shape,
            expected_dtype="bf16",
        )
        return k_host, v_host

    def forward_prefill(
        self,
        x: BufferHandle | HostArray,
        *,
        weights: AttnWeightHandles | None = None,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        seq_pos: int = 0,
        workspace: AttnPrefillWorkspace | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run arbitrary-length `T >= 1` causal Gated Full Attention prefill into KV caches.

        Processes `x` in static `chunk_tokens` chunks (`T_chunk = 128` by default) with dynamic
        `valid_t` and absolute `seq_pos`, avoiding per-length kernel recompilation.
        """
        self._require_open()
        w = self._resolve_weights(weights)
        max_seq = _validate_kv_cache_pair(k_cache, v_cache, self._config)
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")

        cfg = self._config
        if isinstance(x, BufferHandle):
            if not x.is_valid:
                raise InvalidBufferHandleError("x BufferHandle is freed/invalid")
            if normalize_dtype_name(x.dtype) != "bf16":
                raise UnsupportedShapeError(f"x BufferHandle must be bf16, got {x.dtype!r}")
            if len(x.shape) != 2 or x.shape[0] <= 0 or x.shape[1] != cfg.hidden_size:
                raise UnsupportedShapeError(
                    f"x BufferHandle must have shape [T>0, {cfg.hidden_size}], got {tuple(x.shape)}"
                )
            seq_len = int(x.shape[0])
            host_x: torch.Tensor | None = None
        else:
            host_x = to_host_torch_tensor(x, expected_dtype="bf16")
            if host_x.ndim != 2 or host_x.shape[0] <= 0 or host_x.shape[1] != cfg.hidden_size:
                raise UnsupportedShapeError(
                    f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(host_x.shape)}"
                )
            seq_len = int(host_x.shape[0])

        if seq_pos + seq_len > max_seq:
            raise UnsupportedShapeError(
                f"KV cache capacity exceeded: seq_pos={seq_pos} + T={seq_len} > max_seq={max_seq}"
            )

        if self._use_composite and workspace is None:
            ct = self._chunk_tokens
            io_x, io_out = self._ensure_composite_prefill_io(ct)
        else:
            ws = self._ensure_prefill_workspace(self._chunk_tokens) if workspace is None else workspace
            ct = ws.chunk_tokens
            for h in ws.all_handles():
                if not h.is_valid:
                    raise InvalidBufferHandleError(
                        "Prefill workspace contains freed/invalid BufferHandle"
                    )
            io_x, io_out = ws.x, ws.out

        if out_buf is not None:
            if not isinstance(out_buf, BufferHandle) or not out_buf.is_valid:
                raise InvalidBufferHandleError("out_buf must be valid BufferHandle")
            if tuple(out_buf.shape) != (ct, cfg.hidden_size) or normalize_dtype_name(out_buf.dtype) != "bf16":
                raise UnsupportedShapeError(
                    f"out_buf must have shape ({ct}, {cfg.hidden_size}) and dtype 'bf16', "
                    f"got shape={tuple(out_buf.shape)} dtype={out_buf.dtype!r}"
                )
        if return_device_buffer and seq_len != ct:
            raise UnsupportedShapeError(
                f"return_device_buffer=True in forward_prefill requires T == chunk_tokens ({ct}), "
                f"got T={seq_len}"
            )

        t0 = time.perf_counter()
        if self._use_composite:
            self._block.prepare_composite_prefill(chunk_tokens=ct, max_seq=max_seq)
        else:
            self._block.prepare_prefill(chunk_tokens=ct, max_seq=max_seq)

        # If caller supplied a non-chunk-sized BufferHandle, pull once to stage chunks cleanly.
        if host_x is None and seq_len != ct:
            host_x = to_host_torch_tensor(
                self._backend.copy_d2h(x),
                expected_shape=(seq_len, cfg.hidden_size),
                expected_dtype="bf16",
            )

        h2d_bytes = 0
        d2h_bytes = 0
        launch_count = 0
        chunk_outputs: list[torch.Tensor] = []
        last_exec_path = ""
        last_meta: dict[str, Any] = {}
        target_out = io_out if out_buf is None else out_buf

        for tok_off in range(0, seq_len, ct):
            valid_t = min(ct, seq_len - tok_off)
            if host_x is None:
                # Zero-copy path: x is already device-resident BufferHandle of exact [ct, hidden_size].
                x_chunk_buf = x
                assert isinstance(x_chunk_buf, BufferHandle)
            else:
                if valid_t == ct:
                    stage = host_x[tok_off : tok_off + ct].contiguous()
                else:
                    stage = torch.zeros((ct, cfg.hidden_size), dtype=torch.bfloat16)
                    stage[:valid_t].copy_(host_x[tok_off : tok_off + valid_t])
                self._backend.copy_h2d(io_x, stage)
                h2d_bytes += int(stage.numel() * stage.element_size())
                x_chunk_buf = io_x

            if self._use_composite:
                step_res = self._block.run_composite_prefill_chunk(
                    x=x_chunk_buf,
                    q_proj_w=w.q_proj,
                    k_proj_w=w.k_proj,
                    v_proj_w=w.v_proj,
                    o_proj_w=w.o_proj,
                    q_norm_w=w.q_norm,
                    k_norm_w=w.k_norm,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    out_buf=target_out,
                    seq_pos=seq_pos + tok_off,
                    valid_t=valid_t,
                )
            else:
                step_res = self._block.run_prefill_chunk(
                    x=x_chunk_buf,
                    q_proj_w=w.q_proj,
                    k_proj_w=w.k_proj,
                    v_proj_w=w.v_proj,
                    o_proj_w=w.o_proj,
                    q_norm_w=w.q_norm,
                    k_norm_w=w.k_norm,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    q_gate_buf=ws.q_gate,
                    k_buf=ws.k,
                    v_buf=ws.v,
                    q_rot_buf=ws.q_rot,
                    attn_o_buf=ws.attn_o,
                    out_buf=target_out,
                    seq_pos=seq_pos + tok_off,
                    valid_t=valid_t,
                )
            h2d_bytes += int(step_res.copy_bytes_h2d)
            d2h_bytes += int(step_res.copy_bytes_d2h)
            launch_count += int(step_res.metadata.get("launch_count", 1 if self._use_composite else 6))
            last_exec_path = str(step_res.metadata.get("execution_path", ""))
            last_meta = step_res.metadata

            if not return_device_buffer:
                chunk_host = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(ct, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(chunk_host.numel() * chunk_host.element_size())
                chunk_outputs.append(chunk_host[:valid_t].clone())

        if return_device_buffer:
            result_out: torch.Tensor | BufferHandle = target_out
        else:
            result_out = torch.cat(chunk_outputs, dim=0)

        host_ms = (time.perf_counter() - t0) * 1000.0
        stats = self._backend.stats()
        return result_out, ExecutionResult(
            outputs={"out": result_out},
            host_time_ms=host_ms,
            device_time_ms=None,
            copy_bytes_h2d=h2d_bytes,
            copy_bytes_d2h=d2h_bytes,
            metadata={
                "execution_path": last_exec_path,
                "mode": "prefill",
                "seq_len": seq_len,
                "seq_pos_start": seq_pos,
                "seq_pos_end": seq_pos + seq_len,
                "chunk_tokens": ct,
                "num_chunks": (seq_len + ct - 1) // ct,
                "launch_count": launch_count,
                "kv_proj_shared_program_id": last_meta.get("kv_proj_shared_program_id", ""),
                "o_proj_program_id": last_meta.get("o_proj_program_id", ""),
                "programs": last_meta.get("programs", ()),
                "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                "host_dlopen_count": int(stats.get("host_dlopen_count", 0)),
            },
            profile=None,
        )

    def forward_decode_step(
        self,
        x_t: BufferHandle | HostArray,
        *,
        weights: AttnWeightHandles | None = None,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        seq_pos: int,
        workspace: AttnDecodeWorkspace | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one genuine T=1 Decode step against resident KV caches at absolute `seq_pos`."""
        self._require_open()
        w = self._resolve_weights(weights)
        max_seq = _validate_kv_cache_pair(k_cache, v_cache, self._config)
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        if seq_pos + 1 > max_seq:
            raise UnsupportedShapeError(
                f"KV cache capacity exceeded: seq_pos={seq_pos} + 1 > max_seq={max_seq}"
            )

        cfg = self._config
        expected_shape = (1, cfg.hidden_size)
        if self._use_composite and workspace is None:
            io_x, io_out = self._ensure_composite_decode_io()
        else:
            ws = self._ensure_decode_workspace() if workspace is None else workspace
            for h in ws.all_handles():
                if not h.is_valid:
                    raise InvalidBufferHandleError(
                        "Decode workspace contains freed/invalid BufferHandle"
                    )
            io_x, io_out = ws.x, ws.out

        if out_buf is not None:
            if not isinstance(out_buf, BufferHandle) or not out_buf.is_valid:
                raise InvalidBufferHandleError("out_buf must be valid BufferHandle")
            if tuple(out_buf.shape) != expected_shape or normalize_dtype_name(out_buf.dtype) != "bf16":
                raise UnsupportedShapeError(
                    f"out_buf must have shape {expected_shape} and dtype 'bf16', "
                    f"got shape={tuple(out_buf.shape)} dtype={out_buf.dtype!r}"
                )
        target_out = io_out if out_buf is None else out_buf

        h2d_bytes = 0
        if isinstance(x_t, BufferHandle):
            if not x_t.is_valid:
                raise InvalidBufferHandleError("x_t BufferHandle is freed/invalid")
            if tuple(x_t.shape) != expected_shape or normalize_dtype_name(x_t.dtype) != "bf16":
                raise UnsupportedShapeError(
                    f"x_t BufferHandle must have shape {expected_shape} and dtype 'bf16', "
                    f"got shape={tuple(x_t.shape)} dtype={x_t.dtype!r}"
                )
            x_buf = x_t
        else:
            host_t = to_host_torch_tensor(x_t, expected_shape=expected_shape, expected_dtype="bf16")
            self._backend.copy_h2d(io_x, host_t)
            h2d_bytes += int(host_t.numel() * host_t.element_size())
            x_buf = io_x

        t0 = time.perf_counter()
        if self._use_composite:
            self._block.prepare_composite_decode(max_seq=max_seq)
            step_res = self._block.run_composite_decode_step(
                x=x_buf,
                q_proj_w=w.q_proj,
                k_proj_w=w.k_proj,
                v_proj_w=w.v_proj,
                o_proj_w=w.o_proj,
                q_norm_w=w.q_norm,
                k_norm_w=w.k_norm,
                k_cache=k_cache,
                v_cache=v_cache,
                out_buf=target_out,
                seq_pos=seq_pos,
            )
        else:
            self._block.prepare_decode(max_seq=max_seq)
            step_res = self._block.run_decode_step(
                x=x_buf,
                q_proj_w=w.q_proj,
                k_proj_w=w.k_proj,
                v_proj_w=w.v_proj,
                o_proj_w=w.o_proj,
                q_norm_w=w.q_norm,
                k_norm_w=w.k_norm,
                k_cache=k_cache,
                v_cache=v_cache,
                q_gate_buf=ws.q_gate,
                k_buf=ws.k,
                v_buf=ws.v,
                q_rot_buf=ws.q_rot,
                attn_o_buf=ws.attn_o,
                out_buf=target_out,
                seq_pos=seq_pos,
            )
        h2d_bytes += int(step_res.copy_bytes_h2d)
        d2h_bytes = int(step_res.copy_bytes_d2h)

        if return_device_buffer:
            result_out: torch.Tensor | BufferHandle = target_out
        else:
            result_out = to_host_torch_tensor(
                self._backend.copy_d2h(target_out),
                expected_shape=expected_shape,
                expected_dtype="bf16",
            )
            d2h_bytes += int(result_out.numel() * result_out.element_size())

        host_ms = (time.perf_counter() - t0) * 1000.0
        stats = self._backend.stats()
        return result_out, ExecutionResult(
            outputs={"out": result_out},
            host_time_ms=host_ms,
            device_time_ms=None,
            copy_bytes_h2d=h2d_bytes,
            copy_bytes_d2h=d2h_bytes,
            metadata={
                "execution_path": step_res.metadata.get("execution_path", ""),
                "mode": "decode_t1",
                "seq_len": 1,
                "seq_pos": seq_pos,
                "next_seq_pos": seq_pos + 1,
                "launch_count": int(
                    step_res.metadata.get("launch_count", 1 if self._use_composite else 6)
                ),
                "kv_proj_shared_program_id": step_res.metadata.get(
                    "kv_proj_shared_program_id", ""
                ),
                "o_proj_program_id": step_res.metadata.get("o_proj_program_id", ""),
                "programs": step_res.metadata.get("programs", ()),
                "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                "host_dlopen_count": int(stats.get("host_dlopen_count", 0)),
            },
            profile=None,
        )

    def prefill(
        self,
        slot_id: int,
        x: BufferHandle | HostArray,
        *,
        weights: AttnWeightHandles | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run slot-managed Prefill starting at `slot.seq_pos` and advance `slot.seq_pos`."""
        slot = self._require_slot(slot_id, require_valid=True)
        try:
            out, exec_res = self.forward_prefill(
                x,
                weights=weights,
                k_cache=slot.k_cache,
                v_cache=slot.v_cache,
                seq_pos=slot.seq_pos,
                return_device_buffer=return_device_buffer,
            )
            seq_len = int(exec_res.metadata["seq_len"])
            slot.seq_pos += seq_len
            meta = dict(exec_res.metadata)
            meta["slot_id"] = slot.slot_id
            meta["seq_pos"] = slot.seq_pos
            return out, ExecutionResult(
                outputs=exec_res.outputs,
                host_time_ms=exec_res.host_time_ms,
                device_time_ms=exec_res.device_time_ms,
                copy_bytes_h2d=exec_res.copy_bytes_h2d,
                copy_bytes_d2h=exec_res.copy_bytes_d2h,
                metadata=meta,
                profile=exec_res.profile,
            )
        except Exception as exc:
            slot.is_valid = False
            slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def decode_step(
        self,
        slot_id: int,
        x_t: BufferHandle | HostArray,
        *,
        weights: AttnWeightHandles | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one slot-managed T=1 Decode step at `slot.seq_pos` and advance `slot.seq_pos`."""
        slot = self._require_slot(slot_id, require_valid=True)
        try:
            out, exec_res = self.forward_decode_step(
                x_t,
                weights=weights,
                k_cache=slot.k_cache,
                v_cache=slot.v_cache,
                seq_pos=slot.seq_pos,
                return_device_buffer=return_device_buffer,
            )
            slot.seq_pos += 1
            meta = dict(exec_res.metadata)
            meta["slot_id"] = slot.slot_id
            meta["seq_pos"] = slot.seq_pos
            return out, ExecutionResult(
                outputs=exec_res.outputs,
                host_time_ms=exec_res.host_time_ms,
                device_time_ms=exec_res.device_time_ms,
                copy_bytes_h2d=exec_res.copy_bytes_h2d,
                copy_bytes_d2h=exec_res.copy_bytes_d2h,
                metadata=meta,
                profile=exec_res.profile,
            )
        except Exception as exc:
            slot.is_valid = False
            slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def close(self) -> None:
        """Release runner-owned device buffers and registered programs."""
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                for sid in list(self._slots):
                    try:
                        self.free_slot(sid)
                    except Exception:
                        pass
                for ws in self._prefill_workspaces.values():
                    for handle in ws.all_handles():
                        if handle.is_valid:
                            try:
                                self._backend.free_buffer(handle)
                            except Exception:
                                pass
                if self._decode_workspace is not None:
                    for handle in self._decode_workspace.all_handles():
                        if handle.is_valid:
                            try:
                                self._backend.free_buffer(handle)
                            except Exception:
                                pass
                for io_pair in self._composite_prefill_io.values():
                    for handle in io_pair:
                        if handle.is_valid:
                            try:
                                self._backend.free_buffer(handle)
                            except Exception:
                                pass
                if self._composite_decode_io is not None:
                    for handle in self._composite_decode_io:
                        if handle.is_valid:
                            try:
                                self._backend.free_buffer(handle)
                            except Exception:
                                pass
                if self._owns_default_weights and self._default_weights is not None:
                    try:
                        free_attn_weight_handles(self._backend, self._default_weights)
                    except Exception:
                        pass
                if self._owns_block:
                    for prog in self._block.registered_programs().values():
                        if prog.is_registered and not self._block.is_external_o_proj(prog):
                            try:
                                self._backend.unregister(prog)
                            except Exception:
                                pass
        finally:
            self._slots.clear()
            self._prefill_workspaces.clear()
            self._decode_workspace = None
            self._composite_prefill_io.clear()
            self._composite_decode_io = None
            self._closed = True
            if self._owns_backend:
                self._backend.close()


__all__ = [
    "AttnDecodeWorkspace",
    "AttnPrefillWorkspace",
    "AttnSlotMetadata",
    "AttnWeightHandles",
    "PyPTOAttnRunner",
    "alloc_attn_decode_workspace",
    "alloc_attn_prefill_workspace",
    "alloc_attn_weight_handles",
    "free_attn_weight_handles",
    "validate_attn_weight_handles",
]
