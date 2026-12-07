"""Cross-layer shared GDN executor and composite GDN/FullAttn Decoder Layer runner (M3)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING, Literal, Protocol
from weakref import WeakKeyDictionary, WeakValueDictionary

import torch

from ail.backends.pypto.attn_block import ATTN_PREFILL_CHUNK_TOKENS
from ail.backends.pypto.attn_runner import (
    AttnWeightHandles,
    PyPTOAttnRunner,
    alloc_attn_weight_handles,
    free_attn_weight_handles,
)
from ail.backends.pypto.backend import PyPTOBackend, _resolve_runtime_name
from ail.backends.pypto.checkpoint import (
    ResidentAttnLayerWeights,
    ResidentDecoderNormWeights,
    ResidentGdnLayerWeights,
    free_resident_layer_weights,
)
from ail.backends.pypto.dtypes import normalize_dtype_name, to_host_torch_tensor
from ail.backends.pypto.gdn_block import (
    make_bf16_linear_kernel,
    make_gated_rmsnorm_kernel,
)
from ail.backends.pypto.gdn_composite import (
    GDN_DECODE_VARIANT_NAMES,
    PyPTOGdnCompositeExecutor,
)
from ail.backends.pypto.gdn_decode import PyPTOGdnDecode
from ail.backends.pypto.gdn_prefill import PyPTOGdnPrefill
from ail.backends.pypto.gdn_runner import ResidentGdnWeights
if TYPE_CHECKING:
    from ail.backends.pypto.layer_composite import PyPTOCompositeLayerExecutor
from ail.backends.pypto.mlp_norm import PyPTOMlpNormRunner, ResidentMlpWeights, _backend_runtime_name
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
    InvalidBufferHandleError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_state import (
    DEFAULT_P2_MAX_SEQ,
    MIN_P2_MAX_SEQ,
    Qwen38RequestState,
    Qwen38StateSpec,
)
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    DecoderLayerNormWeights,
    FullAttnLayerWeights,
    GdnDecoderLayerWeights,
    MlpLayerWeights,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec
from ail.models.qwen3_8_gdn.weights import GdnLayerWeights, validate_gdn_layer_weights

DEFAULT_DECODER_CHUNK_TOKENS = ATTN_PREFILL_CHUNK_TOKENS  # 64
DEFAULT_DECODER_RUNTIME = "percounter"

_GDN_SHARED_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()


def _coerce_gdn_config(config: Qwen38GdnConfig | Qwen38FullConfig) -> Qwen38GdnConfig:
    if isinstance(config, Qwen38FullConfig):
        return config.gdn_config
    if isinstance(config, Qwen38GdnConfig):
        return config
    raise TypeError(f"Expected Qwen38FullConfig or Qwen38GdnConfig, got {type(config).__name__}")


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_handle(
    handle: BufferHandle,
    name: str,
    expected_shape: tuple[int, ...],
    expected_dtype: str,
) -> BufferHandle:
    if not isinstance(handle, BufferHandle):
        raise UnsupportedShapeError(f"{name} must be a BufferHandle, got {type(handle).__name__}")
    if not handle.is_valid:
        raise InvalidBufferHandleError(f"{name} BufferHandle {handle.handle_id!r} is invalidated/freed")
    if tuple(handle.shape) != expected_shape:
        raise UnsupportedShapeError(
            f"{name} shape {tuple(handle.shape)} != expected {expected_shape}"
        )
    if normalize_dtype_name(handle.dtype) != normalize_dtype_name(expected_dtype):
        raise UnsupportedShapeError(
            f"{name} dtype {handle.dtype!r} != expected {expected_dtype!r}"
        )
    return handle


def _validate_resident_gdn_weights(
    weights: ResidentGdnWeights,
    cfg: Qwen38GdnConfig,
) -> ResidentGdnWeights:
    h = cfg.linear_num_value_heads
    d = cfg.linear_value_head_dim
    hidden = cfg.hidden_size
    qkv = cfg.qkv_width
    val = cfg.value_width
    k_dim = cfg.linear_conv_kernel_dim
    _validate_handle(weights.in_proj_qkv, "in_proj_qkv", (qkv, hidden), "bf16")
    _validate_handle(weights.in_proj_z, "in_proj_z", (val, hidden), "bf16")
    _validate_handle(weights.in_proj_a, "in_proj_a", (h, hidden), "bf16")
    _validate_handle(weights.in_proj_b, "in_proj_b", (h, hidden), "bf16")
    _validate_handle(weights.conv1d_weight, "conv1d_weight", (qkv, 1, k_dim), "bf16")
    _validate_handle(weights.a_log, "a_log", (h,), "bf16")
    _validate_handle(weights.dt_bias, "dt_bias", (h,), "bf16")
    _validate_handle(weights.norm_weight, "norm_weight", (d,), "bf16")
    _validate_handle(weights.out_proj, "out_proj", (hidden, val), "bf16")
    return weights


def alloc_gdn_weights(
    backend: PyPTOBackend,
    weights: GdnLayerWeights | Mapping[str, torch.Tensor],
    cfg: Qwen38GdnConfig | Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    *,
    slot_id: int = 0,
) -> ResidentGdnWeights:
    """Allocate device-resident BF16 weight BufferHandles for one GDN mixer."""
    gdn_cfg = _coerce_gdn_config(cfg)
    w = (
        validate_gdn_layer_weights(weights.as_dict(), gdn_cfg, strict_bf16=True)
        if isinstance(weights, GdnLayerWeights)
        else validate_gdn_layer_weights(dict(weights), gdn_cfg, strict_bf16=True)
    )

    def _alloc(t: torch.Tensor) -> BufferHandle:
        return backend.alloc_buffer(
            BufferSpec(tuple(int(d) for d in t.shape), "bf16", "weight"),
            slot_id=slot_id,
            init_data=t.contiguous(),
        )

    allocated: list[BufferHandle] = []
    try:
        qkv = _alloc(w.in_proj_qkv)
        allocated.append(qkv)
        z = _alloc(w.in_proj_z)
        allocated.append(z)
        a = _alloc(w.in_proj_a)
        allocated.append(a)
        b = _alloc(w.in_proj_b)
        allocated.append(b)
        conv = _alloc(w.conv1d_weight)
        allocated.append(conv)
        alog = _alloc(w.a_log)
        allocated.append(alog)
        dt = _alloc(w.dt_bias)
        allocated.append(dt)
        norm = _alloc(w.norm_weight)
        allocated.append(norm)
        out = _alloc(w.out_proj)
        allocated.append(out)
        return ResidentGdnWeights(
            in_proj_qkv=qkv,
            in_proj_z=z,
            in_proj_a=a,
            in_proj_b=b,
            conv1d_weight=conv,
            a_log=alog,
            dt_bias=dt,
            norm_weight=norm,
            out_proj=out,
        )
    except Exception:
        for h in allocated:
            if h.is_valid:
                try:
                    backend.free_buffer(h)
                except Exception:
                    pass
        raise


def free_gdn_weights(backend: PyPTOBackend, weights: ResidentGdnWeights) -> None:
    """Free device BufferHandles of a `ResidentGdnWeights` bundle."""
    for h in weights.all_handles():
        if h.is_valid:
            backend.free_buffer(h)


def alloc_decoder_layer_weights(
    backend: PyPTOBackend,
    weights: GdnDecoderLayerWeights | AttnDecoderLayerWeights,
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    *,
    slot_id: int = 0,
) -> ResidentGdnLayerWeights | ResidentAttnLayerWeights:
    """Upload one GDN or Full Attention decoder layer's BF16 weights to device HBM."""
    allocated: list[BufferHandle] = []
    try:
        in_ln = to_host_torch_tensor(
            weights.norms.input_layernorm, expected_shape=(cfg.hidden_size,), expected_dtype="bf16"
        )
        post_ln = to_host_torch_tensor(
            weights.norms.post_attention_layernorm,
            expected_shape=(cfg.hidden_size,),
            expected_dtype="bf16",
        )
        in_h = backend.alloc_buffer(
            BufferSpec((cfg.hidden_size,), "bf16", "weight"), slot_id=slot_id, init_data=in_ln
        )
        allocated.append(in_h)
        post_h = backend.alloc_buffer(
            BufferSpec((cfg.hidden_size,), "bf16", "weight"), slot_id=slot_id, init_data=post_ln
        )
        allocated.append(post_h)
        norms = ResidentDecoderNormWeights(input_layernorm=in_h, post_attention_layernorm=post_h)
        mlp = ResidentMlpWeights.from_host(backend, weights.mlp, cfg)
        allocated.extend(mlp.all_handles())

        if isinstance(weights, GdnDecoderLayerWeights):
            gdn = alloc_gdn_weights(backend, weights.linear_attn, cfg.gdn_config, slot_id=slot_id)
            allocated.extend(gdn.all_handles())
            return ResidentGdnLayerWeights(norms=norms, linear_attn=gdn, mlp=mlp)
        if isinstance(weights, AttnDecoderLayerWeights):
            attn = alloc_attn_weight_handles(backend, weights.self_attn, cfg)
            allocated.extend(attn.all_handles())
            return ResidentAttnLayerWeights(norms=norms, self_attn=attn, mlp=mlp)
        raise TypeError(
            f"weights must be GdnDecoderLayerWeights or AttnDecoderLayerWeights, got {type(weights).__name__}"
        )
    except Exception:
        for h in allocated:
            if h.is_valid:
                try:
                    backend.free_buffer(h)
                except Exception:
                    pass
        raise


@dataclass(frozen=True)
class _GdnSharedStagePrograms:
    seq_len: int
    o_dtype: str
    in_proj_qkv: CompiledProgramHandle
    in_proj_z: CompiledProgramHandle
    in_proj_ab: CompiledProgramHandle
    gated_rmsnorm: CompiledProgramHandle
    out_proj: CompiledProgramHandle

    def all_programs(self) -> tuple[CompiledProgramHandle, ...]:
        return (
            self.in_proj_qkv,
            self.in_proj_z,
            self.in_proj_ab,
            self.gated_rmsnorm,
            self.out_proj,
        )


@dataclass(frozen=True)
class _GdnSharedWorkspace:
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
        return (self.x, self.qkv, self.z, self.a_proj, self.b_proj, self.o, self.y, self.out)


@dataclass
class _GdnLayerStateSlot:
    layer_idx: int
    conv_state: BufferHandle
    recurrent_state: BufferHandle
    seq_pos: int = 0
    is_valid: bool = True
    invalid_reason: str | None = None


class PyPTOGdnSharedExecutor:
    """Cross-layer shared GDN executor reusing P1 kernels and BufferHandle swapping.

    Standardizes on ``prefill_chunk_tokens = 64`` (matching FullAttn ``chunk_tokens = 64``)
    and handles arbitrary sequence lengths ``T`` by executing full 64-token chunks via
    ``PyPTOGdnPrefill(seq_len=64)`` and ``< 64`` tail tokens via ``PyPTOGdnDecode(T=1)`` steps.
    Shares ``in_proj_a``/``in_proj_b`` into one linear callable per mode and exposes
    ``out_proj`` (``[T, 6144] @ [5120, 6144]^T``) for sharing with ``PyPTOAttnRunner`` ``o_proj``.
    """

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38GdnConfig | Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        *,
        prefill_chunk_tokens: int = DEFAULT_DECODER_CHUNK_TOKENS,
        runtime: str = "tensormap_and_ringbuffer",
        core_out_dtype: str = "bf16",
        out_proj_prefill_program: CompiledProgramHandle | None = None,
        out_proj_decode_program: CompiledProgramHandle | None = None,
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        gdn_cfg = _coerce_gdn_config(config)
        _validate_positive_int("prefill_chunk_tokens", prefill_chunk_tokens)
        if prefill_chunk_tokens != 64:
            raise UnsupportedShapeError(
                f"PyPTOGdnSharedExecutor standardizes on prefill_chunk_tokens=64, got {prefill_chunk_tokens}"
            )
        req_rt = _resolve_runtime_name(runtime)
        if req_rt != "tensormap_and_ringbuffer":
            raise CompilationError(
                f"PyPTOGdnSharedExecutor requires runtime='tensormap_and_ringbuffer', got {runtime!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOGdnSharedExecutor on a poisoned backend")
        backend_rt = getattr(backend, "_runtime_name", req_rt)
        if backend_rt != req_rt:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match {req_rt!r}"
            )
        norm_out = normalize_dtype_name(core_out_dtype)
        if norm_out not in ("bf16", "fp32"):
            raise UnsupportedShapeError(
                f"core_out_dtype must be 'bf16' or 'fp32', got {core_out_dtype!r}"
            )

        self._backend = backend
        self._config = gdn_cfg
        self._chunk_tokens = prefill_chunk_tokens
        self._runtime = req_rt
        self._core_out_dtype = norm_out
        self._owns_backend = bool(owns_backend)
        self._closed = False
        self._state_spec = GdnStateSpec.from_config(
            gdn_cfg, conv_dtype=torch.float32, recurrent_dtype=torch.float32
        )

        self._external_out_proj_prefill = out_proj_prefill_program
        self._external_out_proj_decode = out_proj_decode_program

        self._prefill_core = PyPTOGdnPrefill(
            backend, gdn_cfg, runtime=req_rt, out_dtype=norm_out
        )
        self._decode_core = PyPTOGdnDecode(
            backend, gdn_cfg, runtime=req_rt, out_dtype=norm_out
        )

        self._stage_programs: dict[tuple[int, str], _GdnSharedStagePrograms] = {}
        self._workspaces: dict[tuple[int, str], _GdnSharedWorkspace] = {}
        self._layer_states: dict[int, _GdnLayerStateSlot] = {}
        self._registered_handles: dict[str, CompiledProgramHandle] = {}

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def config(self) -> Qwen38GdnConfig:
        return self._config

    @property
    def chunk_tokens(self) -> int:
        return self._chunk_tokens

    @property
    def core_out_dtype(self) -> str:
        return self._core_out_dtype

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOGdnSharedExecutor is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Underlying PyPTOBackend is poisoned: {reason}")

    def _get_or_compile_program(
        self,
        spec: ProgramSpec,
        build_fn: Callable[[], Callable[..., object]],
        build_samples: Callable[[], tuple[object, ...]],
    ) -> CompiledProgramHandle:
        backend_cache = _GDN_SHARED_PROGRAM_CACHE.get(self._backend)
        if backend_cache is None:
            backend_cache = WeakValueDictionary()
            _GDN_SHARED_PROGRAM_CACHE[self._backend] = backend_cache
        cached = backend_cache.get(spec.program_id)
        if cached is not None:
            if cached.is_registered:
                self._registered_handles[spec.program_id] = cached
                return cached
            try:
                reg = self._backend.register(cached)
                self._registered_handles[spec.program_id] = reg
                return reg
            except CompilationError as exc:
                if "Unknown compiled program" not in str(exc):
                    raise
        existing = self._backend.get_program_handle(spec.program_id)
        if existing is not None:
            rec = getattr(self._backend, "_programs", {}).get(spec.program_id)
            if rec is not None and getattr(rec, "spec", None) == spec:
                reg = existing if existing.is_registered else self._backend.register(existing)
                backend_cache[spec.program_id] = reg
                self._registered_handles[spec.program_id] = reg
                return reg
        prog = self._backend.compile(spec, build_fn(), build_samples())
        handle = self._backend.register(prog)
        backend_cache[spec.program_id] = handle
        self._registered_handles[spec.program_id] = handle
        return handle

    def _compile_linear(
        self,
        *,
        program_id: str,
        kernel_name: str,
        m: int,
        k: int,
        n: int,
    ) -> CompiledProgramHandle:
        spec = ProgramSpec(
            program_id=program_id,
            kernel_name=kernel_name,
            dtype="bf16",
            shape_bucket=(m, k, n),
            extra_key=(f"rt={self._runtime}", "bf16_linear"),
        )
        return self._get_or_compile_program(
            spec,
            lambda: make_bf16_linear_kernel(m, k, n, out_dtype="bf16", name=kernel_name),
            lambda: (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((n, k), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            ),
        )

    def _ensure_stage_programs(self, seq_len: int) -> _GdnSharedStagePrograms:
        if seq_len not in (1, self._chunk_tokens):
            raise UnsupportedShapeError(
                f"GDN stage programs only support seq_len in (1, {self._chunk_tokens}), got {seq_len}"
            )
        key = (seq_len, self._core_out_dtype)
        cached = self._stage_programs.get(key)
        if cached is not None and all(p.is_registered for p in cached.all_programs()):
            return cached

        cfg = self._config
        h = cfg.linear_num_value_heads
        dv = cfg.linear_value_head_dim
        hidden = cfg.hidden_size
        qkv_w = cfg.qkv_width
        val_w = cfg.value_width
        eps_key = f"{float(cfg.rms_norm_eps):.17g}"
        eps_id = eps_key.replace("-", "m").replace("+", "p").replace(".", "d")

        p_qkv = self._compile_linear(
            program_id=f"p2_linear_t{seq_len}_k{hidden}_n{qkv_w}_{self._runtime}",
            kernel_name="in_proj_qkv",
            m=seq_len,
            k=hidden,
            n=qkv_w,
        )
        p_z = self._compile_linear(
            program_id=f"p2_linear_t{seq_len}_k{hidden}_n{val_w}_{self._runtime}",
            kernel_name="in_proj_z",
            m=seq_len,
            k=hidden,
            n=val_w,
        )
        # Share ONE compiled linear program between in_proj_a & in_proj_b!
        p_ab = self._compile_linear(
            program_id=f"p2_linear_t{seq_len}_k{hidden}_n{h}_{self._runtime}",
            kernel_name="in_proj_ab",
            m=seq_len,
            k=hidden,
            n=h,
        )

        o_torch_dt = torch.float32 if self._core_out_dtype == "fp32" else torch.bfloat16
        spec_norm = ProgramSpec(
            program_id=(
                f"p2_gdn_gated_rmsnorm_t{seq_len}_h{h}_d{dv}_eps{eps_id}"
                f"_{self._core_out_dtype}_{self._runtime}"
            ),
            kernel_name="gated_rmsnorm",
            dtype="bf16",
            shape_bucket=(seq_len, h, dv),
            extra_key=(f"o_dtype={self._core_out_dtype}", f"eps={eps_key}", f"rt={self._runtime}"),
        )
        p_norm = self._get_or_compile_program(
            spec_norm,
            lambda: make_gated_rmsnorm_kernel(
                seq_len,
                h,
                dv,
                eps=cfg.rms_norm_eps,
                o_dtype=self._core_out_dtype,
                out_dtype="bf16",
            ),
            lambda: (
                torch.empty((seq_len, val_w), dtype=o_torch_dt),
                torch.empty((seq_len, val_w), dtype=torch.bfloat16),
                torch.empty((dv,), dtype=torch.bfloat16),
                torch.empty((seq_len, val_w), dtype=torch.bfloat16),
            ),
        )

        ext_out = self._external_out_proj_decode if seq_len == 1 else self._external_out_proj_prefill
        if ext_out is not None:
            p_out = ext_out
            if not p_out.is_registered:
                p_out = self._backend.register(p_out)
            self._registered_handles[p_out.program_id] = p_out
        else:
            p_out = self._compile_linear(
                program_id=f"p2_linear_t{seq_len}_k{val_w}_n{hidden}_{self._runtime}",
                kernel_name="proj_6144_to_5120",
                m=seq_len,
                k=val_w,
                n=hidden,
            )

        bundle = _GdnSharedStagePrograms(
            seq_len=seq_len,
            o_dtype=self._core_out_dtype,
            in_proj_qkv=p_qkv,
            in_proj_z=p_z,
            in_proj_ab=p_ab,
            gated_rmsnorm=p_norm,
            out_proj=p_out,
        )
        self._stage_programs[key] = bundle
        return bundle

    def _ensure_workspace(self, seq_len: int) -> _GdnSharedWorkspace:
        key = (seq_len, self._core_out_dtype)
        ws = self._workspaces.get(key)
        if ws is not None and all(h.is_valid for h in ws.all_handles()):
            return ws
        cfg = self._config
        ws = _GdnSharedWorkspace(
            seq_len=seq_len,
            o_dtype=self._core_out_dtype,
            x=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.hidden_size), "bf16", "io", zero_init=True)),
            qkv=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.qkv_width), "bf16", "io", zero_init=True)),
            z=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io", zero_init=True)),
            a_proj=self._backend.alloc_buffer(
                BufferSpec((seq_len, cfg.linear_num_value_heads), "bf16", "io", zero_init=True)
            ),
            b_proj=self._backend.alloc_buffer(
                BufferSpec((seq_len, cfg.linear_num_value_heads), "bf16", "io", zero_init=True)
            ),
            o=self._backend.alloc_buffer(
                BufferSpec((seq_len, cfg.value_width), self._core_out_dtype, "io", zero_init=True)
            ),
            y=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io", zero_init=True)),
            out=self._backend.alloc_buffer(BufferSpec((seq_len, cfg.hidden_size), "bf16", "io", zero_init=True)),
        )
        self._workspaces[key] = ws
        return ws

    def prepare_prefill(self, *, dynamic_valid_t: bool = True) -> None:
        """Compile and register shared 64-token GDN prefill programs and workspace."""
        self._require_open()
        self._ensure_stage_programs(self._chunk_tokens)
        self._ensure_workspace(self._chunk_tokens)
        self._prefill_core.prepare(
            self._chunk_tokens,
            out_dtype=self._core_out_dtype,
            dynamic_valid_t=dynamic_valid_t,
        )
        conv_map = (
            self._prefill_core._conv_dyn_programs
            if dynamic_valid_t
            else self._prefill_core._conv_programs
        )
        for prog in conv_map.values():
            self._registered_handles[prog.program_id] = prog
        for prog in self._prefill_core._delta_programs.values():
            self._registered_handles[prog.program_id] = prog

    def prepare_decode(self) -> None:
        """Compile and register shared T=1 GDN decode programs (standalone units disabled)."""
        self._require_open()
        self._ensure_stage_programs(1)
        self._ensure_workspace(1)
        self._decode_core.prepare(compile_standalone_units=False)
        if self._decode_core.decode_program is not None:
            self._registered_handles[self._decode_core.decode_program.program_id] = (
                self._decode_core.decode_program
            )

    def prepare(self, *, prefill: bool = True, decode: bool = True) -> None:
        """Compile and register requested GDN modes upfront."""
        if prefill:
            self.prepare_prefill()
        if decode:
            self.prepare_decode()

    def out_proj_program(self, mode: str) -> CompiledProgramHandle:
        """Return compiled `[T, 6144] @ [5120, 6144]^T` handle for sharing with Attn `o_proj`."""
        self._require_open()
        if mode == "prefill":
            return self._ensure_stage_programs(self._chunk_tokens).out_proj
        if mode == "decode":
            return self._ensure_stage_programs(1).out_proj
        raise ValueError(f"mode must be 'prefill' or 'decode', got {mode!r}")

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        """Return registered shared program handles used by this executor."""
        return {k: v for k, v in self._registered_handles.items() if v.is_registered}

    def alloc_layer_state(
        self,
        layer_idx: int,
        *,
        initial_state: GdnRequestState | None = None,
    ) -> tuple[BufferHandle, BufferHandle]:
        """Allocate or overwrite resident `(conv_state, recurrent_state)` for `layer_idx`."""
        self._require_open()
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
            raise ValueError(f"layer_idx must be non-negative int, got {layer_idx!r}")
        existing = self._layer_states.pop(layer_idx, None)
        if existing is not None:
            for h in (existing.conv_state, existing.recurrent_state):
                if h.is_valid:
                    self._backend.free_buffer(h)
        if initial_state is not None:
            initial_state.validate(require_valid=True)
            conv_init = initial_state.conv_state.detach().cpu().to(torch.float32).contiguous()
            rec_init = initial_state.recurrent_state.detach().cpu().to(torch.float32).contiguous()
            conv_b = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.conv_shape, "fp32", "state"),
                slot_id=layer_idx,
                init_data=conv_init,
            )
            rec_b = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.recurrent_shape, "fp32", "state"),
                slot_id=layer_idx,
                init_data=rec_init,
            )
            seq_pos = initial_state.seq_pos
        else:
            conv_b = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.conv_shape, "fp32", "state", zero_init=True),
                slot_id=layer_idx,
            )
            rec_b = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.recurrent_shape, "fp32", "state", zero_init=True),
                slot_id=layer_idx,
            )
            seq_pos = 0
        self._layer_states[layer_idx] = _GdnLayerStateSlot(
            layer_idx=layer_idx,
            conv_state=conv_b,
            recurrent_state=rec_b,
            seq_pos=seq_pos,
            is_valid=True,
            invalid_reason=None,
        )
        return conv_b, rec_b

    def reset_layer_state(self, layer_idx: int) -> None:
        self._require_open()
        slot = self._layer_states.get(layer_idx)
        if slot is None:
            return
        self._backend.reset_buffer(slot.conv_state, 0.0)
        self._backend.reset_buffer(slot.recurrent_state, 0.0)
        slot.seq_pos = 0
        slot.is_valid = True
        slot.invalid_reason = None

    def reset_all_states(self) -> None:
        for idx in list(self._layer_states):
            self.reset_layer_state(idx)

    def get_layer_state(self, layer_idx: int) -> GdnRequestState:
        self._require_open()
        slot = self._layer_states[layer_idx]
        conv_h = to_host_torch_tensor(
            self._backend.copy_d2h(slot.conv_state),
            expected_shape=self._state_spec.conv_shape,
            expected_dtype="fp32",
        )
        rec_h = to_host_torch_tensor(
            self._backend.copy_d2h(slot.recurrent_state),
            expected_shape=self._state_spec.recurrent_shape,
            expected_dtype="fp32",
        )
        return GdnRequestState(
            spec=self._state_spec,
            conv_state=conv_h,
            recurrent_state=rec_h,
            slot_id=layer_idx,
            seq_pos=slot.seq_pos,
            is_valid=slot.is_valid,
            invalid_reason=slot.invalid_reason,
        )

    def _resolve_weights(
        self,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
    ) -> tuple[ResidentGdnWeights, bool]:
        if isinstance(weights, ResidentGdnWeights):
            return _validate_resident_gdn_weights(weights, self._config), False
        return alloc_gdn_weights(self._backend, weights, self._config), True

    def _resolve_state_handles(
        self,
        layer_idx: int,
        conv_state: BufferHandle | None,
        recurrent_state: BufferHandle | None,
        initial_state: GdnRequestState | None,
    ) -> tuple[BufferHandle, BufferHandle, _GdnLayerStateSlot | None]:
        if conv_state is not None or recurrent_state is not None:
            if conv_state is None or recurrent_state is None:
                raise ValueError("Must pass both conv_state and recurrent_state, or neither")
            _validate_handle(conv_state, "conv_state", self._state_spec.conv_shape, "fp32")
            _validate_handle(recurrent_state, "recurrent_state", self._state_spec.recurrent_shape, "fp32")
            return conv_state, recurrent_state, None
        if initial_state is not None:
            c_b, r_b = self.alloc_layer_state(layer_idx, initial_state=initial_state)
            return c_b, r_b, self._layer_states[layer_idx]
        slot = self._layer_states.get(layer_idx)
        if slot is None:
            self.alloc_layer_state(layer_idx)
            slot = self._layer_states[layer_idx]
        if not slot.is_valid:
            raise BackendError(
                f"GDN layer {layer_idx} state is invalidated: {slot.invalid_reason or 'error'}"
            )
        _validate_handle(slot.conv_state, "conv_state", self._state_spec.conv_shape, "fp32")
        _validate_handle(slot.recurrent_state, "recurrent_state", self._state_spec.recurrent_shape, "fp32")
        return slot.conv_state, slot.recurrent_state, slot

    def forward_prefill_chunk(
        self,
        x: BufferHandle | HostArray,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
        *,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        valid_t: int | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one 64-token-capacity GDN prefill chunk on device with runtime ``valid_t``."""
        self._require_open()
        ct = self._chunk_tokens
        cfg = self._config
        eff_valid_t = ct if valid_t is None else _validate_positive_int("valid_t", valid_t)
        if eff_valid_t > ct:
            raise UnsupportedShapeError(
                f"valid_t ({eff_valid_t}) exceeds physical_capacity ({ct})"
            )
        _validate_handle(conv_state, "conv_state", self._state_spec.conv_shape, "fp32")
        _validate_handle(recurrent_state, "recurrent_state", self._state_spec.recurrent_shape, "fp32")
        self.prepare_prefill(dynamic_valid_t=True)
        progs = self._ensure_stage_programs(ct)
        ws = self._ensure_workspace(ct)
        res_w, owns_w = self._resolve_weights(weights)
        try:
            h2d_bytes = 0
            if isinstance(x, BufferHandle):
                _validate_handle(x, "x", (ct, cfg.hidden_size), "bf16")
                x_buf = x
            else:
                hx = to_host_torch_tensor(x, expected_shape=(ct, cfg.hidden_size), expected_dtype="bf16")
                self._backend.copy_h2d(ws.x, hx)
                h2d_bytes += int(hx.numel() * hx.element_size())
                x_buf = ws.x

            target_out = ws.out if out_buf is None else _validate_handle(
                out_buf, "out_buf", (ct, cfg.hidden_size), "bf16"
            )
            t0 = time.perf_counter()
            r_qkv = self._backend.run(progs.in_proj_qkv, [x_buf, res_w.in_proj_qkv], [ws.qkv])
            r_z = self._backend.run(progs.in_proj_z, [x_buf, res_w.in_proj_z], [ws.z])
            r_a = self._backend.run(progs.in_proj_ab, [x_buf, res_w.in_proj_a], [ws.a_proj])
            r_b = self._backend.run(progs.in_proj_ab, [x_buf, res_w.in_proj_b], [ws.b_proj])
            r_core = self._prefill_core.run_prefill_core(
                qkv_raw=ws.qkv,
                a_proj=ws.a_proj,
                b_proj=ws.b_proj,
                conv1d_weight=res_w.conv1d_weight,
                a_log=res_w.a_log,
                dt_bias=res_w.dt_bias,
                conv_state=conv_state,
                recurrent_state=recurrent_state,
                out_o=ws.o,
                seq_len=ct,
                valid_t=eff_valid_t,
            )
            r_norm = self._backend.run(
                progs.gated_rmsnorm, [ws.o, ws.z, res_w.norm_weight], [ws.y]
            )
            r_out = self._backend.run(progs.out_proj, [ws.y, res_w.out_proj], [target_out])
            d2h_bytes = (
                r_qkv.copy_bytes_d2h
                + r_z.copy_bytes_d2h
                + r_a.copy_bytes_d2h
                + r_b.copy_bytes_d2h
                + r_core.copy_bytes_d2h
                + r_norm.copy_bytes_d2h
                + r_out.copy_bytes_d2h
            )
            h2d_bytes += (
                r_qkv.copy_bytes_h2d
                + r_z.copy_bytes_h2d
                + r_a.copy_bytes_h2d
                + r_b.copy_bytes_h2d
                + r_core.copy_bytes_h2d
                + r_norm.copy_bytes_h2d
                + r_out.copy_bytes_h2d
            )
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = target_out
            else:
                host_full = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(ct, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(host_full.numel() * host_full.element_size())
                result_out = host_full[:eff_valid_t].clone() if valid_t is not None else host_full
            stats = self._backend.stats()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "prefill_chunk",
                    "seq_len": ct,
                    "valid_t": eff_valid_t,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        finally:
            if owns_w:
                free_gdn_weights(self._backend, res_w)

    def forward_decode_step(
        self,
        x_t: BufferHandle | HostArray,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
        *,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one genuine T=1 GDN decode step using shared T=1 programs."""
        self._require_open()
        cfg = self._config
        _validate_handle(conv_state, "conv_state", self._state_spec.conv_shape, "fp32")
        _validate_handle(recurrent_state, "recurrent_state", self._state_spec.recurrent_shape, "fp32")
        self.prepare_decode()
        progs = self._ensure_stage_programs(1)
        ws = self._ensure_workspace(1)
        res_w, owns_w = self._resolve_weights(weights)
        try:
            h2d_bytes = 0
            if isinstance(x_t, BufferHandle):
                _validate_handle(x_t, "x_t", (1, cfg.hidden_size), "bf16")
                x_buf = x_t
            else:
                hx = to_host_torch_tensor(x_t, expected_shape=(1, cfg.hidden_size), expected_dtype="bf16")
                self._backend.copy_h2d(ws.x, hx)
                h2d_bytes += int(hx.numel() * hx.element_size())
                x_buf = ws.x

            target_out = ws.out if out_buf is None else _validate_handle(
                out_buf, "out_buf", (1, cfg.hidden_size), "bf16"
            )
            t0 = time.perf_counter()
            r_qkv = self._backend.run(progs.in_proj_qkv, [x_buf, res_w.in_proj_qkv], [ws.qkv])
            r_z = self._backend.run(progs.in_proj_z, [x_buf, res_w.in_proj_z], [ws.z])
            r_a = self._backend.run(progs.in_proj_ab, [x_buf, res_w.in_proj_a], [ws.a_proj])
            r_b = self._backend.run(progs.in_proj_ab, [x_buf, res_w.in_proj_b], [ws.b_proj])
            r_core = self._decode_core.run_decode_step(
                qkv_raw=ws.qkv,
                a_proj=ws.a_proj,
                b_proj=ws.b_proj,
                conv1d_weight=res_w.conv1d_weight,
                a_log=res_w.a_log,
                dt_bias=res_w.dt_bias,
                conv_state=conv_state,
                recurrent_state=recurrent_state,
                out_o=ws.o,
            )
            r_norm = self._backend.run(
                progs.gated_rmsnorm, [ws.o, ws.z, res_w.norm_weight], [ws.y]
            )
            r_out = self._backend.run(progs.out_proj, [ws.y, res_w.out_proj], [target_out])
            d2h_bytes = (
                r_qkv.copy_bytes_d2h
                + r_z.copy_bytes_d2h
                + r_a.copy_bytes_d2h
                + r_b.copy_bytes_d2h
                + r_core.copy_bytes_d2h
                + r_norm.copy_bytes_d2h
                + r_out.copy_bytes_d2h
            )
            h2d_bytes += (
                r_qkv.copy_bytes_h2d
                + r_z.copy_bytes_h2d
                + r_a.copy_bytes_h2d
                + r_b.copy_bytes_h2d
                + r_core.copy_bytes_h2d
                + r_norm.copy_bytes_h2d
                + r_out.copy_bytes_h2d
            )
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = target_out
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(1, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(result_out.numel() * result_out.element_size())
            stats = self._backend.stats()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "decode_t1",
                    "seq_len": 1,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        finally:
            if owns_w:
                free_gdn_weights(self._backend, res_w)

    def prefill_layer(
        self,
        layer_idx: int,
        x: BufferHandle | HostArray,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
        *,
        conv_state: BufferHandle | None = None,
        recurrent_state: BufferHandle | None = None,
        initial_state: GdnRequestState | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Execute arbitrary-T GDN prefill via 64-token chunks + T=1 decode tail steps."""
        self._require_open()
        cfg = self._config
        c_buf, r_buf, slot = self._resolve_state_handles(
            layer_idx, conv_state, recurrent_state, initial_state
        )
        res_w, owns_w = self._resolve_weights(weights)
        try:
            if isinstance(x, BufferHandle):
                if not x.is_valid:
                    raise InvalidBufferHandleError("x BufferHandle is invalidated/freed")
                if len(x.shape) != 2 or x.shape[0] <= 0 or x.shape[1] != cfg.hidden_size:
                    raise UnsupportedShapeError(
                        f"x BufferHandle must have shape [T>0, {cfg.hidden_size}], got {tuple(x.shape)}"
                    )
                seq_len = int(x.shape[0])
                if return_device_buffer:
                    if seq_len == 1:
                        out, res = self.forward_decode_step(
                            x,
                            res_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            out_buf=out_buf,
                            return_device_buffer=True,
                        )
                        if slot is not None:
                            slot.seq_pos += 1
                        return out, res
                    if seq_len == self._chunk_tokens:
                        out, res = self.forward_prefill_chunk(
                            x,
                            res_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            out_buf=out_buf,
                            return_device_buffer=True,
                        )
                        if slot is not None:
                            slot.seq_pos += seq_len
                        return out, res
                    raise UnsupportedShapeError(
                        f"return_device_buffer=True requires T in (1, {self._chunk_tokens}), got T={seq_len}"
                    )
                host_x = to_host_torch_tensor(
                    self._backend.copy_d2h(x),
                    expected_shape=(seq_len, cfg.hidden_size),
                    expected_dtype="bf16",
                )
            else:
                if return_device_buffer or out_buf is not None:
                    raise UnsupportedShapeError(
                        "return_device_buffer=True / out_buf requires device BufferHandle x"
                    )
                host_x = to_host_torch_tensor(x, expected_dtype="bf16")
                if host_x.ndim != 2 or host_x.shape[0] <= 0 or host_x.shape[1] != cfg.hidden_size:
                    raise UnsupportedShapeError(
                        f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(host_x.shape)}"
                    )
                seq_len = int(host_x.shape[0])

            t0 = time.perf_counter()
            chunks_out: list[torch.Tensor] = []
            h2d_total = 0
            d2h_total = 0
            ct = self._chunk_tokens
            full_end = (seq_len // ct) * ct

            for off in range(0, full_end, ct):
                chunk_t, res = self.forward_prefill_chunk(
                    host_x[off : off + ct].contiguous(),
                    res_w,
                    conv_state=c_buf,
                    recurrent_state=r_buf,
                    return_device_buffer=False,
                )
                assert isinstance(chunk_t, torch.Tensor)
                chunks_out.append(chunk_t)
                h2d_total += int(res.copy_bytes_h2d)
                d2h_total += int(res.copy_bytes_d2h)

            for pos in range(full_end, seq_len):
                step_t, res = self.forward_decode_step(
                    host_x[pos : pos + 1].contiguous(),
                    res_w,
                    conv_state=c_buf,
                    recurrent_state=r_buf,
                    return_device_buffer=False,
                )
                assert isinstance(step_t, torch.Tensor)
                chunks_out.append(step_t)
                h2d_total += int(res.copy_bytes_h2d)
                d2h_total += int(res.copy_bytes_d2h)

            if slot is not None:
                slot.seq_pos += seq_len
            out_full = torch.cat(chunks_out, dim=0)
            stats = self._backend.stats()
            return out_full, ExecutionResult(
                outputs={"out": out_full},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "prefill",
                    "layer_idx": layer_idx,
                    "seq_len": seq_len,
                    "full_chunks": full_end // ct,
                    "tail_decode_steps": seq_len - full_end,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        except Exception as exc:
            if slot is not None:
                slot.is_valid = False
                slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if owns_w:
                free_gdn_weights(self._backend, res_w)

    def decode_step_layer(
        self,
        layer_idx: int,
        x_t: BufferHandle | HostArray,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
        *,
        conv_state: BufferHandle | None = None,
        recurrent_state: BufferHandle | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Execute one T=1 GDN decode step for `layer_idx`."""
        self._require_open()
        c_buf, r_buf, slot = self._resolve_state_handles(
            layer_idx, conv_state, recurrent_state, None
        )
        try:
            out, res = self.forward_decode_step(
                x_t,
                weights,
                conv_state=c_buf,
                recurrent_state=r_buf,
                out_buf=out_buf,
                return_device_buffer=return_device_buffer,
            )
            if slot is not None:
                slot.seq_pos += 1
            return out, res
        except Exception as exc:
            if slot is not None:
                slot.is_valid = False
                slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def close(self) -> None:
        """Release executor-owned state & scratch buffers without unregistering shared programs."""
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                for slot in self._layer_states.values():
                    for h in (slot.conv_state, slot.recurrent_state):
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
                for ws in self._workspaces.values():
                    for h in ws.all_handles():
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
        finally:
            self._layer_states.clear()
            self._workspaces.clear()
            self._stage_programs.clear()
            self._registered_handles.clear()
            self._closed = True
            if self._owns_backend:
                self._backend.close()


@dataclass(frozen=True)
class _DecoderActivationBuffers:
    tokens: int
    hidden: BufferHandle
    residual: BufferHandle
    normed: BufferHandle
    mixer_out: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (self.hidden, self.residual, self.normed, self.mixer_out)


@dataclass(frozen=True)
class LayerExecutionEvent:
    """Per-stage execution telemetry emitted by `PyPTODecoderLayerRunner`."""

    layer_idx: int
    layer_type: Literal["linear_attention", "full_attention"]
    stage: Literal["norm1", "mixer", "res1", "norm2", "ffn", "res2", "decoder_block"]
    host_wall_ms: float
    h2d_bytes: int
    d2h_bytes: int
    launch_count: int


class DecoderLayerObserver(Protocol):
    """Observer hook for per-stage telemetry and per-layer resident output inspection."""

    def on_layer_event(self, event: LayerExecutionEvent) -> None: ...

    def on_layer_output(self, layer_idx: int, out_buf: BufferHandle) -> None: ...


@dataclass
class HybridDeviceState:
    """Device-resident single-request state across a sequence of GDN + FullAttn layers."""

    config: Qwen38FullConfig
    layer_types: tuple[str, ...]
    max_seq: int
    gdn_conv_states: dict[int, BufferHandle] = field(default_factory=dict)
    gdn_recurrent_states: dict[int, BufferHandle] = field(default_factory=dict)
    attn_k_caches: dict[int, BufferHandle] = field(default_factory=dict)
    attn_v_caches: dict[int, BufferHandle] = field(default_factory=dict)
    seq_pos: int = 0
    is_valid: bool = True
    invalid_reason: str | None = None

    def all_handles(self) -> tuple[BufferHandle, ...]:
        handles: list[BufferHandle] = []
        for idx in sorted(self.gdn_conv_states):
            handles.append(self.gdn_conv_states[idx])
        for idx in sorted(self.gdn_recurrent_states):
            handles.append(self.gdn_recurrent_states[idx])
        for idx in sorted(self.attn_k_caches):
            handles.append(self.attn_k_caches[idx])
        for idx in sorted(self.attn_v_caches):
            handles.append(self.attn_v_caches[idx])
        return tuple(handles)


class PyPTODecoderLayerRunner:
    """Device-resident composite runner for GDN and Full Attention decoder layers.

    Composes shared `PyPTOMlpNormRunner(prefill_chunk_tokens=64)`, `PyPTOGdnSharedExecutor`,
    and `PyPTOAttnRunner(chunk_tokens=64)` sharing `o_proj`/`out_proj` callables and distinct
    `SharedActivationWorkspaceSpec` handles (`hidden`, `residual`, `normed`, `mixer_out`).
    """

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        *,
        prefill_chunk_tokens: int = DEFAULT_DECODER_CHUNK_TOKENS,
        max_seq: int = DEFAULT_P2_MAX_SEQ,
        runtime: str | None = None,
        gdn_core_out_dtype: str = "bf16",
        use_gdn_composite: bool = True,
        gdn_decode_variant: str = "auto_jit",
        use_layer_composite: bool = True,
        use_attn_composite: bool = True,
        use_mlp_composite: bool = True,
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        if not isinstance(config, Qwen38FullConfig):
            raise TypeError(f"Expected Qwen38FullConfig, got {type(config).__name__}")
        _validate_positive_int("prefill_chunk_tokens", prefill_chunk_tokens)
        if prefill_chunk_tokens != 64:
            raise UnsupportedShapeError(
                f"PyPTODecoderLayerRunner standardizes on prefill_chunk_tokens=64, got {prefill_chunk_tokens}"
            )
        _validate_positive_int("max_seq", max_seq)
        if runtime is None:
            try:
                req_rt = _backend_runtime_name(backend)
            except CompilationError:
                req_rt = DEFAULT_DECODER_RUNTIME
        else:
            req_rt = _resolve_runtime_name(runtime)
        supported_rts = ("tensormap_and_ringbuffer", "percounter", "host_build_graph")
        if req_rt not in supported_rts:
            raise CompilationError(
                f"PyPTODecoderLayerRunner requires runtime in {supported_rts!r}, got {runtime!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTODecoderLayerRunner on poisoned backend")
        if bool(use_gdn_composite) and gdn_decode_variant not in GDN_DECODE_VARIANT_NAMES:
            raise UnsupportedShapeError(
                f"gdn_decode_variant must be in {GDN_DECODE_VARIANT_NAMES}, got {gdn_decode_variant!r}"
            )

        self._backend = backend
        self._config = config
        self._chunk_tokens = prefill_chunk_tokens
        self._max_seq = max_seq
        self._runtime = req_rt
        self._use_gdn_composite = bool(use_gdn_composite)
        self._gdn_decode_variant = gdn_decode_variant
        self._use_layer_composite = bool(use_layer_composite)
        self._use_attn_composite = bool(use_attn_composite)
        self._use_mlp_composite = bool(use_mlp_composite)
        self._owns_backend = bool(owns_backend)
        self._closed = False

        self._mlp_norm = PyPTOMlpNormRunner(
            backend,
            config,
            prefill_chunk_tokens=prefill_chunk_tokens,
            runtime=req_rt,
            use_composite=self._use_mlp_composite,
            owns_backend=False,
        )
        self._layer_composite: PyPTOCompositeLayerExecutor | None = None
        if self._use_layer_composite:
            from ail.backends.pypto.layer_composite import PyPTOCompositeLayerExecutor

            self._layer_composite = PyPTOCompositeLayerExecutor(
                backend,
                config,
                max_seq=max_seq,
                chunk_tokens=prefill_chunk_tokens,
                runtime=req_rt,
                owns_backend=False,
            )
        self._gdn_executor: PyPTOGdnSharedExecutor | PyPTOGdnCompositeExecutor
        if self._use_gdn_composite:
            self._gdn_executor = PyPTOGdnCompositeExecutor(
                backend,
                config,
                prefill_chunk_tokens=prefill_chunk_tokens,
                runtime=req_rt,
                core_out_dtype=gdn_core_out_dtype,
                decode_variant=gdn_decode_variant,
                owns_backend=False,
            )
        else:
            self._gdn_executor = PyPTOGdnSharedExecutor(
                backend,
                config,
                prefill_chunk_tokens=prefill_chunk_tokens,
                runtime=req_rt,
                core_out_dtype=gdn_core_out_dtype,
                owns_backend=False,
            )
        self._attn_runner: PyPTOAttnRunner | None = None
        self._activation_buffers: dict[int, _DecoderActivationBuffers] = {}

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def config(self) -> Qwen38FullConfig:
        return self._config

    @property
    def chunk_tokens(self) -> int:
        return self._chunk_tokens

    @property
    def max_seq(self) -> int:
        return self._max_seq

    def _with_dlopen_meta(self, res: ExecutionResult) -> ExecutionResult:
        meta = dict(res.metadata)
        meta.setdefault(
            "aicpu_dlopen_count", int(self._backend.stats().get("aicpu_dlopen_count", 0))
        )
        return ExecutionResult(
            outputs=res.outputs,
            host_time_ms=res.host_time_ms,
            device_time_ms=res.device_time_ms,
            copy_bytes_h2d=res.copy_bytes_h2d,
            copy_bytes_d2h=res.copy_bytes_d2h,
            metadata=meta,
            profile=res.profile,
        )

    @property
    def mlp_norm_runner(self) -> PyPTOMlpNormRunner:
        return self._mlp_norm

    @property
    def use_layer_composite(self) -> bool:
        return self._use_layer_composite

    @property
    def use_attn_composite(self) -> bool:
        return self._use_attn_composite

    @property
    def use_mlp_composite(self) -> bool:
        return self._use_mlp_composite

    @property
    def layer_composite_executor(self) -> PyPTOCompositeLayerExecutor | None:
        return self._layer_composite

    @property
    def use_gdn_composite(self) -> bool:
        return self._use_gdn_composite

    @property
    def gdn_decode_variant(self) -> str:
        return self._gdn_decode_variant

    @property
    def gdn_executor(self) -> PyPTOGdnSharedExecutor | PyPTOGdnCompositeExecutor:
        return self._gdn_executor

    def _ensure_attn_runner(
        self,
        *,
        need_prefill: bool = True,
        need_decode: bool = True,
    ) -> PyPTOAttnRunner:
        gdn_shared = (
            self._gdn_executor
            if isinstance(self._gdn_executor, PyPTOGdnSharedExecutor)
            else None
        )
        share_o_proj = (
            (not self._use_attn_composite)
            and gdn_shared is not None
            and self._config.gdn_config.value_width == self._config.q_width
        )
        if self._attn_runner is None:
            self._attn_runner = PyPTOAttnRunner(
                self._backend,
                self._config,
                max_seq=self._max_seq,
                chunk_tokens=self._chunk_tokens,
                runtime=self._runtime,
                o_proj_prefill_program=(
                    gdn_shared.out_proj_program("prefill")
                    if (gdn_shared is not None and share_o_proj and need_prefill)
                    else None
                ),
                o_proj_decode_program=(
                    gdn_shared.out_proj_program("decode")
                    if (gdn_shared is not None and share_o_proj and need_decode)
                    else None
                ),
                use_composite=self._use_attn_composite,
                owns_backend=False,
            )
            return self._attn_runner
        if gdn_shared is not None and share_o_proj:
            blk = self._attn_runner.block
            if need_prefill and blk._external_o_proj_prefill is None:
                blk.set_external_o_proj(
                    prefill=gdn_shared.out_proj_program("prefill")
                )
            if need_decode and blk._external_o_proj_decode is None:
                blk.set_external_o_proj(
                    decode=gdn_shared.out_proj_program("decode")
                )
        return self._attn_runner

    @property
    def attn_runner(self) -> PyPTOAttnRunner:
        self._require_open()
        return self._ensure_attn_runner(need_prefill=True, need_decode=True)

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTODecoderLayerRunner is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Underlying PyPTOBackend is poisoned: {reason}")

    def _ensure_activation_buffers(self, tokens: int) -> _DecoderActivationBuffers:
        if tokens not in (1, self._chunk_tokens):
            raise UnsupportedShapeError(
                f"Activation buffers support tokens in (1, {self._chunk_tokens}), got {tokens}"
            )
        cached = self._activation_buffers.get(tokens)
        if cached is not None and all(h.is_valid for h in cached.all_handles()):
            return cached
        h = self._config.hidden_size
        bufs = _DecoderActivationBuffers(
            tokens=tokens,
            hidden=self._backend.alloc_buffer(BufferSpec((tokens, h), "bf16", "io", zero_init=True)),
            residual=self._backend.alloc_buffer(BufferSpec((tokens, h), "bf16", "io", zero_init=True)),
            normed=self._backend.alloc_buffer(BufferSpec((tokens, h), "bf16", "io", zero_init=True)),
            mixer_out=self._backend.alloc_buffer(BufferSpec((tokens, h), "bf16", "io", zero_init=True)),
        )
        self._activation_buffers[tokens] = bufs
        return bufs

    def prepare_prefill(self, *, max_seq: int | None = None) -> None:
        self._require_open()
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        if self._use_layer_composite:
            assert self._layer_composite is not None
            self._layer_composite.prepare_prefill(max_seq=ms)
            self._mlp_norm.prepare_rmsnorm_only(prefill=True, decode=False)
            self._ensure_activation_buffers(self._chunk_tokens)
            return
        self._mlp_norm.prepare_prefill(self._chunk_tokens)
        if isinstance(self._gdn_executor, PyPTOGdnCompositeExecutor):
            self._gdn_executor.prepare_prefill()
        else:
            self._gdn_executor.prepare_prefill(dynamic_valid_t=True)
        self._ensure_attn_runner(need_prefill=True, need_decode=False).prepare_prefill(
            chunk_tokens=self._chunk_tokens, max_seq=ms
        )
        self._ensure_activation_buffers(self._chunk_tokens)

    def prepare_decode(self, *, max_seq: int | None = None) -> None:
        self._require_open()
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        if self._use_layer_composite:
            assert self._layer_composite is not None
            self._layer_composite.prepare_decode(max_seq=ms)
            self._mlp_norm.prepare_rmsnorm_only(prefill=False, decode=True)
            self._ensure_activation_buffers(1)
            return
        self._mlp_norm.prepare_decode()
        self._gdn_executor.prepare_decode()
        self._ensure_attn_runner(need_prefill=False, need_decode=True).prepare_decode(max_seq=ms)
        self._ensure_activation_buffers(1)

    def prepare(self, *, prefill: bool = True, decode: bool = True, max_seq: int | None = None) -> None:
        """Compile and register all shared GDN, Attention, MLP, and Norm callables upfront."""
        if prefill:
            self.prepare_prefill(max_seq=max_seq)
        if decode:
            self.prepare_decode(max_seq=max_seq)

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        """Return deduplicated registered CompiledProgramHandles across all sub-runners."""
        out: dict[str, CompiledProgramHandle] = {}
        if self._layer_composite is not None:
            for prog in self._layer_composite.registered_programs().values():
                out[prog.program_id] = prog
        out.update(self._mlp_norm.registered_program_handles())
        out.update(self._gdn_executor.registered_programs())
        if self._attn_runner is not None:
            out.update(self._attn_runner.registered_programs())
        return {k: v for k, v in out.items() if v.is_registered}

    def registered_program_count(self) -> int:
        return len(self.registered_programs())

    def alloc_model_state(
        self,
        layer_types: Sequence[str] | None = None,
        *,
        max_seq: int | None = None,
        initial_state: Qwen38RequestState | None = None,
    ) -> HybridDeviceState:
        """Allocate resident device states for a hybrid sequence of GDN + FullAttn layers."""
        self._require_open()
        ltypes = tuple(self._config.layer_types if layer_types is None else layer_types)
        if not ltypes:
            raise ValueError("layer_types must be non-empty")
        for lt in ltypes:
            if lt not in ("linear_attention", "full_attention"):
                raise ValueError(f"Unsupported layer_type {lt!r}")
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        if ms < MIN_P2_MAX_SEQ:
            raise ValueError(
                f"max_seq must be an int >= {MIN_P2_MAX_SEQ} (128 prefill + 32 decode), got {ms!r}"
            )
        if ms > self._config.max_position_embeddings:
            raise ValueError(
                f"max_seq ({ms}) exceeds max_position_embeddings ({self._config.max_position_embeddings})"
            )

        gdn_spec = GdnStateSpec.from_config(
            self._config.gdn_config, conv_dtype=torch.float32, recurrent_dtype=torch.float32
        )
        kv_shape = (ms, self._config.num_key_value_heads, self._config.head_dim)

        gdn_conv: dict[int, BufferHandle] = {}
        gdn_rec: dict[int, BufferHandle] = {}
        attn_k: dict[int, BufferHandle] = {}
        attn_v: dict[int, BufferHandle] = {}
        allocated: list[BufferHandle] = []

        try:
            gdn_idx = 0
            attn_idx = 0
            seq_pos = 0
            if initial_state is not None:
                initial_state.validate(require_valid=True)
                if initial_state.max_seq != ms:
                    raise ValueError(
                        f"initial_state.max_seq ({initial_state.max_seq}) != max_seq ({ms})"
                    )
                seq_pos = initial_state.seq_pos

            for layer_idx, lt in enumerate(ltypes):
                if lt == "linear_attention":
                    if initial_state is not None:
                        c_init = initial_state.conv_states[layer_idx].detach().cpu().to(torch.float32).contiguous()
                        r_init = initial_state.recurrent_states[layer_idx].detach().cpu().to(torch.float32).contiguous()
                        cb = self._backend.alloc_buffer(
                            BufferSpec(gdn_spec.conv_shape, "fp32", "state"),
                            slot_id=layer_idx,
                            init_data=c_init,
                        )
                        rb = self._backend.alloc_buffer(
                            BufferSpec(gdn_spec.recurrent_shape, "fp32", "state"),
                            slot_id=layer_idx,
                            init_data=r_init,
                        )
                    else:
                        cb = self._backend.alloc_buffer(
                            BufferSpec(gdn_spec.conv_shape, "fp32", "state", zero_init=True),
                            slot_id=layer_idx,
                        )
                        rb = self._backend.alloc_buffer(
                            BufferSpec(gdn_spec.recurrent_shape, "fp32", "state", zero_init=True),
                            slot_id=layer_idx,
                        )
                    allocated.extend((cb, rb))
                    gdn_conv[layer_idx] = cb
                    gdn_rec[layer_idx] = rb
                else:
                    if initial_state is not None:
                        k_init = initial_state.k_caches[layer_idx].detach().cpu().to(torch.bfloat16).contiguous()
                        v_init = initial_state.v_caches[layer_idx].detach().cpu().to(torch.bfloat16).contiguous()
                        kb = self._backend.alloc_buffer(
                            BufferSpec(kv_shape, "bf16", "state"),
                            slot_id=layer_idx,
                            init_data=k_init,
                        )
                        vb = self._backend.alloc_buffer(
                            BufferSpec(kv_shape, "bf16", "state"),
                            slot_id=layer_idx,
                            init_data=v_init,
                        )
                    else:
                        kb = self._backend.alloc_buffer(
                            BufferSpec(kv_shape, "bf16", "state", zero_init=True),
                            slot_id=layer_idx,
                        )
                        vb = self._backend.alloc_buffer(
                            BufferSpec(kv_shape, "bf16", "state", zero_init=True),
                            slot_id=layer_idx,
                        )
                    allocated.extend((kb, vb))
                    attn_k[layer_idx] = kb
                    attn_v[layer_idx] = vb

            return HybridDeviceState(
                config=self._config,
                layer_types=ltypes,
                max_seq=ms,
                gdn_conv_states=gdn_conv,
                gdn_recurrent_states=gdn_rec,
                attn_k_caches=attn_k,
                attn_v_caches=attn_v,
                seq_pos=seq_pos,
                is_valid=True,
                invalid_reason=None,
            )
        except Exception:
            for h in allocated:
                if h.is_valid:
                    try:
                        self._backend.free_buffer(h)
                    except Exception:
                        pass
            raise

    def reset_model_state(self, state: HybridDeviceState) -> None:
        """Zero all resident GDN states and KV caches and restore request validity."""
        self._require_open()
        for h in state.all_handles():
            if not h.is_valid:
                raise InvalidBufferHandleError(f"State handle {h.handle_id!r} was freed")
            self._backend.reset_buffer(h, 0.0)
        state.seq_pos = 0
        state.is_valid = True
        state.invalid_reason = None

    def free_model_state(self, state: HybridDeviceState) -> None:
        """Free all device buffers owned by `state`."""
        for h in state.all_handles():
            if h.is_valid:
                try:
                    self._backend.free_buffer(h)
                except Exception:
                    pass
        state.gdn_conv_states.clear()
        state.gdn_recurrent_states.clear()
        state.attn_k_caches.clear()
        state.attn_v_caches.clear()
        state.is_valid = False
        state.invalid_reason = "freed"

    def snapshot_model_state(
        self,
        state: HybridDeviceState,
        *,
        allow_invalid: bool = False,
    ) -> Qwen38RequestState:
        """Copy resident device states back to host `Qwen38RequestState` (test inspection only)."""
        self._require_open()
        if not allow_invalid and not state.is_valid:
            raise BackendError(f"HybridDeviceState is invalidated: {state.invalid_reason or 'error'}")
        gdn_spec = GdnStateSpec.from_config(
            self._config.gdn_config, conv_dtype=torch.float32, recurrent_dtype=torch.float32
        )
        kv_shape = (state.max_seq, self._config.num_key_value_heads, self._config.head_dim)
        conv_dict: dict[int, torch.Tensor] = {}
        rec_dict: dict[int, torch.Tensor] = {}
        k_dict: dict[int, torch.Tensor] = {}
        v_dict: dict[int, torch.Tensor] = {}
        for idx, lt in enumerate(state.layer_types):
            if lt == "linear_attention":
                conv_dict[idx] = to_host_torch_tensor(
                    self._backend.copy_d2h(state.gdn_conv_states[idx]),
                    expected_shape=gdn_spec.conv_shape,
                    expected_dtype="fp32",
                )
                rec_dict[idx] = to_host_torch_tensor(
                    self._backend.copy_d2h(state.gdn_recurrent_states[idx]),
                    expected_shape=gdn_spec.recurrent_shape,
                    expected_dtype="fp32",
                )
            else:
                k_dict[idx] = to_host_torch_tensor(
                    self._backend.copy_d2h(state.attn_k_caches[idx]),
                    expected_shape=kv_shape,
                    expected_dtype="bf16",
                )
                v_dict[idx] = to_host_torch_tensor(
                    self._backend.copy_d2h(state.attn_v_caches[idx]),
                    expected_shape=kv_shape,
                    expected_dtype="bf16",
                )
        spec = Qwen38StateSpec(
            layer_types=state.layer_types,
            max_seq=state.max_seq,
            gdn_spec=gdn_spec,
            kv_cache_shape=kv_shape,
            kv_dtype=torch.bfloat16,
        )
        return Qwen38RequestState(
            spec=spec,
            conv_states=conv_dict,
            recurrent_states=rec_dict,
            k_caches=k_dict,
            v_caches=v_dict,
            seq_pos=state.seq_pos,
            is_valid=state.is_valid,
            invalid_reason=state.invalid_reason,
        )

    def _resolve_gdn_layer_weights(
        self,
        layer_weights: ResidentGdnLayerWeights | GdnDecoderLayerWeights,
    ) -> tuple[ResidentGdnLayerWeights, bool]:
        if isinstance(layer_weights, ResidentGdnLayerWeights):
            return layer_weights, False
        if isinstance(layer_weights, GdnDecoderLayerWeights):
            res = alloc_decoder_layer_weights(self._backend, layer_weights, self._config)
            assert isinstance(res, ResidentGdnLayerWeights)
            return res, True
        raise TypeError(
            f"Expected ResidentGdnLayerWeights or GdnDecoderLayerWeights, got {type(layer_weights).__name__}"
        )

    def _resolve_attn_layer_weights(
        self,
        layer_weights: ResidentAttnLayerWeights | AttnDecoderLayerWeights,
    ) -> tuple[ResidentAttnLayerWeights, bool]:
        if isinstance(layer_weights, ResidentAttnLayerWeights):
            return layer_weights, False
        if isinstance(layer_weights, AttnDecoderLayerWeights):
            res = alloc_decoder_layer_weights(self._backend, layer_weights, self._config)
            assert isinstance(res, ResidentAttnLayerWeights)
            return res, True
        raise TypeError(
            f"Expected ResidentAttnLayerWeights or AttnDecoderLayerWeights, got {type(layer_weights).__name__}"
        )

    def _run_layer_block_device(
        self,
        hidden_buf: BufferHandle,
        *,
        layer_idx: int,
        layer_type: Literal["linear_attention", "full_attention"],
        weights: ResidentGdnLayerWeights | ResidentAttnLayerWeights,
        conv_state: BufferHandle | None = None,
        recurrent_state: BufferHandle | None = None,
        k_cache: BufferHandle | None = None,
        v_cache: BufferHandle | None = None,
        seq_pos: int = 0,
        valid_tokens: int,
        physical_capacity: int,
        out_buf: BufferHandle | None = None,
        observer: DecoderLayerObserver | None = None,
        fuse_mlp_residual: bool = False,
    ) -> tuple[BufferHandle, int, int, int]:
        """Run one GDN or FullAttn Decoder Layer completely on device."""
        ws = self._ensure_activation_buffers(physical_capacity)
        target_out = hidden_buf if out_buf is None else out_buf
        h2d = 0
        d2h = 0
        launches = 0

        def _emit(
            stage: Literal["norm1", "mixer", "res1", "norm2", "ffn", "res2", "decoder_block"],
            t_start: float,
            r_start: int,
            step_h2d: int,
            step_d2h: int,
        ) -> None:
            if observer is not None:
                observer.on_layer_event(
                    LayerExecutionEvent(
                        layer_idx=layer_idx,
                        layer_type=layer_type,
                        stage=stage,
                        host_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                        h2d_bytes=step_h2d,
                        d2h_bytes=step_d2h,
                        launch_count=int(getattr(self._backend, "run_count", 0)) - r_start,
                    )
                )

        # 1. Input RMSNorm
        t_s = time.perf_counter()
        r0 = int(getattr(self._backend, "run_count", 0))
        _, r1 = self._mlp_norm.rmsnorm_zero_centered(
            hidden_buf,
            weights.norms.input_layernorm,
            out=ws.normed,
            valid_t=valid_tokens,
            zero_centered=self._config.zero_centered_rmsnorm,
            return_device_buffer=True,
        )
        s_h2d, s_d2h = int(r1.copy_bytes_h2d), int(r1.copy_bytes_d2h)
        h2d += s_h2d
        d2h += s_d2h
        launches += int(getattr(self._backend, "run_count", 0)) - r0
        _emit("norm1", t_s, r0, s_h2d, s_d2h)

        # 2. Sequence Mixer (GDN or FullAttn)
        t_s = time.perf_counter()
        r0 = int(getattr(self._backend, "run_count", 0))
        if layer_type == "linear_attention":
            if not isinstance(weights, ResidentGdnLayerWeights):
                raise TypeError(
                    f"Layer {layer_idx} expects ResidentGdnLayerWeights, got {type(weights).__name__}"
                )
            if conv_state is None or recurrent_state is None:
                raise ValueError("GDN layer execution requires conv_state and recurrent_state")
            if physical_capacity == 1:
                _, r2 = self._gdn_executor.forward_decode_step(
                    ws.normed,
                    weights.linear_attn,
                    conv_state=conv_state,
                    recurrent_state=recurrent_state,
                    out_buf=ws.mixer_out,
                    return_device_buffer=True,
                )
            else:
                _, r2 = self._gdn_executor.forward_prefill_chunk(
                    ws.normed,
                    weights.linear_attn,
                    conv_state=conv_state,
                    recurrent_state=recurrent_state,
                    valid_t=valid_tokens,
                    out_buf=ws.mixer_out,
                    return_device_buffer=True,
                )
        else:
            if not isinstance(weights, ResidentAttnLayerWeights):
                raise TypeError(
                    f"Layer {layer_idx} expects ResidentAttnLayerWeights, got {type(weights).__name__}"
                )
            if k_cache is None or v_cache is None:
                raise ValueError("FullAttn layer execution requires k_cache and v_cache")
            if physical_capacity == 1:
                attn = self._ensure_attn_runner(need_prefill=False, need_decode=True)
                _, r2 = attn.forward_decode_step(
                    ws.normed,
                    weights=weights.self_attn,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    seq_pos=seq_pos,
                    out_buf=ws.mixer_out,
                    return_device_buffer=True,
                )
            else:
                attn = self._ensure_attn_runner(need_prefill=True, need_decode=False)
                attn._require_open()
                if attn.use_composite:
                    attn._block.prepare_composite_prefill(
                        chunk_tokens=physical_capacity, max_seq=attn.default_max_seq
                    )
                    r2 = attn.block.run_composite_prefill_chunk(
                        x=ws.normed,
                        q_proj_w=weights.self_attn.q_proj,
                        k_proj_w=weights.self_attn.k_proj,
                        v_proj_w=weights.self_attn.v_proj,
                        o_proj_w=weights.self_attn.o_proj,
                        q_norm_w=weights.self_attn.q_norm,
                        k_norm_w=weights.self_attn.k_norm,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        out_buf=ws.mixer_out,
                        seq_pos=seq_pos,
                        valid_t=valid_tokens,
                    )
                else:
                    attn_ws = attn._ensure_prefill_workspace(physical_capacity)
                    r2 = attn.block.run_prefill_chunk(
                        x=ws.normed,
                        q_proj_w=weights.self_attn.q_proj,
                        k_proj_w=weights.self_attn.k_proj,
                        v_proj_w=weights.self_attn.v_proj,
                        o_proj_w=weights.self_attn.o_proj,
                        q_norm_w=weights.self_attn.q_norm,
                        k_norm_w=weights.self_attn.k_norm,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        q_gate_buf=attn_ws.q_gate,
                        k_buf=attn_ws.k,
                        v_buf=attn_ws.v,
                        q_rot_buf=attn_ws.q_rot,
                        attn_o_buf=attn_ws.attn_o,
                        out_buf=ws.mixer_out,
                        seq_pos=seq_pos,
                        valid_t=valid_tokens,
                    )
        s_h2d, s_d2h = int(r2.copy_bytes_h2d), int(r2.copy_bytes_d2h)
        h2d += s_h2d
        d2h += s_d2h
        launches += int(getattr(self._backend, "run_count", 0)) - r0
        _emit("mixer", t_s, r0, s_h2d, s_d2h)

        # 3. First Residual Add
        t_s = time.perf_counter()
        r0 = int(getattr(self._backend, "run_count", 0))
        _, r3 = self._mlp_norm.residual_add(
            hidden_buf, ws.mixer_out, out=ws.residual, return_device_buffer=True
        )
        s_h2d, s_d2h = int(r3.copy_bytes_h2d), int(r3.copy_bytes_d2h)
        h2d += s_h2d
        d2h += s_d2h
        launches += int(getattr(self._backend, "run_count", 0)) - r0
        _emit("res1", t_s, r0, s_h2d, s_d2h)

        # 4. Post-Attention RMSNorm
        t_s = time.perf_counter()
        r0 = int(getattr(self._backend, "run_count", 0))
        _, r4 = self._mlp_norm.rmsnorm_zero_centered(
            ws.residual,
            weights.norms.post_attention_layernorm,
            out=ws.normed,
            valid_t=valid_tokens,
            zero_centered=self._config.zero_centered_rmsnorm,
            return_device_buffer=True,
        )
        s_h2d, s_d2h = int(r4.copy_bytes_h2d), int(r4.copy_bytes_d2h)
        h2d += s_h2d
        d2h += s_d2h
        launches += int(getattr(self._backend, "run_count", 0)) - r0
        _emit("norm2", t_s, r0, s_h2d, s_d2h)

        # 5. SwiGLU MLP + Second Residual Add
        if fuse_mlp_residual:
            t_s = time.perf_counter()
            r0 = int(getattr(self._backend, "run_count", 0))
            _, r5 = self._mlp_norm.swiglu_mlp(
                ws.normed,
                weights.mlp,
                residual=ws.residual,
                out=target_out,
                valid_t=valid_tokens,
                return_device_buffer=True,
            )
            s_h2d, s_d2h = int(r5.copy_bytes_h2d), int(r5.copy_bytes_d2h)
            h2d += s_h2d
            d2h += s_d2h
            launches += int(getattr(self._backend, "run_count", 0)) - r0
            _emit("ffn", t_s, r0, s_h2d, s_d2h)
        else:
            t_s = time.perf_counter()
            r0 = int(getattr(self._backend, "run_count", 0))
            _, r5 = self._mlp_norm.swiglu_mlp(
                ws.normed,
                weights.mlp,
                residual=None,
                out=ws.mixer_out,
                valid_t=valid_tokens,
                return_device_buffer=True,
            )
            s_h2d, s_d2h = int(r5.copy_bytes_h2d), int(r5.copy_bytes_d2h)
            h2d += s_h2d
            d2h += s_d2h
            launches += int(getattr(self._backend, "run_count", 0)) - r0
            _emit("ffn", t_s, r0, s_h2d, s_d2h)

            t_s = time.perf_counter()
            r0 = int(getattr(self._backend, "run_count", 0))
            _, r6 = self._mlp_norm.residual_add(
                ws.residual, ws.mixer_out, out=target_out, return_device_buffer=True
            )
            s_h2d, s_d2h = int(r6.copy_bytes_h2d), int(r6.copy_bytes_d2h)
            h2d += s_h2d
            d2h += s_d2h
            launches += int(getattr(self._backend, "run_count", 0)) - r0
            _emit("res2", t_s, r0, s_h2d, s_d2h)

        return target_out, h2d, d2h, launches

    def _run_gdn_decoder_block_device(
        self,
        hidden_buf: BufferHandle,
        weights: ResidentGdnLayerWeights,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        *,
        tokens: int,
        out_buf: BufferHandle | None = None,
    ) -> tuple[BufferHandle, int, int]:
        """Run one GDN Decoder Layer completely on device using distinct workspace handles."""
        out_h, h2d, d2h, _ = self._run_layer_block_device(
            hidden_buf,
            layer_idx=0,
            layer_type="linear_attention",
            weights=weights,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            valid_tokens=tokens,
            physical_capacity=tokens,
            out_buf=out_buf,
            fuse_mlp_residual=False,
        )
        return out_h, h2d, d2h

    def _run_attn_decoder_block_device(
        self,
        hidden_buf: BufferHandle,
        weights: ResidentAttnLayerWeights,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        *,
        seq_pos: int,
        tokens: int,
        out_buf: BufferHandle | None = None,
    ) -> tuple[BufferHandle, int, int]:
        """Run one Full Attention Decoder Layer completely on device using distinct handles."""
        out_h, h2d, d2h, _ = self._run_layer_block_device(
            hidden_buf,
            layer_idx=0,
            layer_type="full_attention",
            weights=weights,
            k_cache=k_cache,
            v_cache=v_cache,
            seq_pos=seq_pos,
            valid_tokens=tokens,
            physical_capacity=tokens,
            out_buf=out_buf,
            fuse_mlp_residual=False,
        )
        return out_h, h2d, d2h

    def run_gdn_layer_prefill(
        self,
        x: BufferHandle | HostArray,
        layer_weights: ResidentGdnLayerWeights | GdnDecoderLayerWeights,
        *,
        conv_state: BufferHandle | None = None,
        recurrent_state: BufferHandle | None = None,
        initial_state: GdnRequestState | None = None,
        layer_idx: int = 0,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one full GDN Decoder Layer for arbitrary `T` (64-token chunks + T=1 tail steps)."""
        self._require_open()
        cfg = self._config
        ct = self._chunk_tokens
        host_x: torch.Tensor | None = None
        if isinstance(x, BufferHandle):
            if len(x.shape) != 2 or int(x.shape[0]) <= 0:
                raise UnsupportedShapeError(
                    f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(x.shape)}"
                )
            _validate_handle(x, "x", (int(x.shape[0]), cfg.hidden_size), "bf16")
            seq_len = int(x.shape[0])
            if return_device_buffer and seq_len not in (1, ct):
                raise UnsupportedShapeError(
                    f"return_device_buffer=True requires T in (1, {ct}), got {seq_len}"
                )
        else:
            if return_device_buffer:
                raise UnsupportedShapeError("return_device_buffer=True requires BufferHandle x")
            host_x = to_host_torch_tensor(x, expected_dtype="bf16")
            if host_x.ndim != 2 or host_x.shape[0] <= 0 or host_x.shape[1] != cfg.hidden_size:
                raise UnsupportedShapeError(
                    f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(host_x.shape)}"
                )
            seq_len = int(host_x.shape[0])

        res_w, owns_w = self._resolve_gdn_layer_weights(layer_weights)
        try:
            c_buf, r_buf, slot = self._gdn_executor._resolve_state_handles(
                layer_idx, conv_state, recurrent_state, initial_state
            )
        except Exception:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)
            raise
        if self._use_layer_composite:
            assert self._layer_composite is not None
            try:
                if isinstance(x, BufferHandle):
                    if seq_len == 1:
                        io = self._layer_composite._ensure_io_buffers(1)
                        out_target = io.hidden_b if x is not io.hidden_b else io.hidden_a
                        out_val, res = self._layer_composite.run_gdn_layer_decode_step(
                            x,
                            res_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            out_buf=out_target,
                            return_device_buffer=return_device_buffer,
                        )
                    elif seq_len == ct:
                        io = self._layer_composite._ensure_io_buffers(ct)
                        out_target = io.hidden_b if x is not io.hidden_b else io.hidden_a
                        out_val, res = self._layer_composite.run_gdn_layer_prefill_chunk(
                            x,
                            res_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            valid_t=ct,
                            out_buf=out_target,
                            return_device_buffer=return_device_buffer,
                        )
                    else:
                        host_x = to_host_torch_tensor(
                            self._backend.copy_d2h(x),
                            expected_shape=(seq_len, cfg.hidden_size),
                            expected_dtype="bf16",
                        )
                        out_val, res = self._layer_composite.run_gdn_layer_prefill(
                            host_x,
                            res_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            return_device_buffer=False,
                        )
                else:
                    assert host_x is not None
                    out_val, res = self._layer_composite.run_gdn_layer_prefill(
                        host_x,
                        res_w,
                        conv_state=c_buf,
                        recurrent_state=r_buf,
                        return_device_buffer=False,
                    )
                if slot is not None:
                    slot.seq_pos += seq_len
                return out_val, self._with_dlopen_meta(res)
            except Exception as exc:
                if slot is not None:
                    slot.is_valid = False
                    slot.invalid_reason = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                if owns_w:
                    free_resident_layer_weights(self._backend, res_w)
        try:
            if isinstance(x, BufferHandle):
                if return_device_buffer:
                    self.prepare_decode() if seq_len == 1 else self.prepare_prefill()
                    ws = self._ensure_activation_buffers(seq_len)
                    t0 = time.perf_counter()
                    out_b, h2d, d2h = self._run_gdn_decoder_block_device(
                        x, res_w, c_buf, r_buf, tokens=seq_len, out_buf=ws.hidden
                    )
                    if slot is not None:
                        slot.seq_pos += seq_len
                    stats = self._backend.stats()
                    return out_b, ExecutionResult(
                        outputs={"out": out_b},
                        host_time_ms=(time.perf_counter() - t0) * 1000.0,
                        device_time_ms=None,
                        copy_bytes_h2d=h2d,
                        copy_bytes_d2h=d2h,
                        metadata={
                            "mode": "gdn_layer_prefill",
                            "seq_len": seq_len,
                            "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                        },
                    )
                host_x = to_host_torch_tensor(
                    self._backend.copy_d2h(x),
                    expected_shape=(seq_len, cfg.hidden_size),
                    expected_dtype="bf16",
                )
            else:
                assert host_x is not None

            t0 = time.perf_counter()
            full_end = (seq_len // ct) * ct
            if full_end > 0:
                self.prepare_prefill()
            if full_end < seq_len:
                self.prepare_decode()

            chunks: list[torch.Tensor] = []
            h2d_total = 0
            d2h_total = 0
            if full_end > 0:
                ws_c = self._ensure_activation_buffers(ct)
                for off in range(0, full_end, ct):
                    chunk_host = host_x[off : off + ct].contiguous()
                    self._backend.copy_h2d(ws_c.hidden, chunk_host)
                    h2d_total += int(chunk_host.numel() * chunk_host.element_size())
                    out_b, h2d, d2h = self._run_gdn_decoder_block_device(
                        ws_c.hidden, res_w, c_buf, r_buf, tokens=ct, out_buf=ws_c.hidden
                    )
                    h2d_total += h2d
                    d2h_total += d2h
                    out_t = to_host_torch_tensor(
                        self._backend.copy_d2h(out_b),
                        expected_shape=(ct, cfg.hidden_size),
                        expected_dtype="bf16",
                    )
                    d2h_total += int(out_t.numel() * out_t.element_size())
                    chunks.append(out_t)

            if full_end < seq_len:
                ws_1 = self._ensure_activation_buffers(1)
                for pos in range(full_end, seq_len):
                    tok_host = host_x[pos : pos + 1].contiguous()
                    self._backend.copy_h2d(ws_1.hidden, tok_host)
                    h2d_total += int(tok_host.numel() * tok_host.element_size())
                    out_b, h2d, d2h = self._run_gdn_decoder_block_device(
                        ws_1.hidden, res_w, c_buf, r_buf, tokens=1, out_buf=ws_1.hidden
                    )
                    h2d_total += h2d
                    d2h_total += d2h
                    out_t = to_host_torch_tensor(
                        self._backend.copy_d2h(out_b),
                        expected_shape=(1, cfg.hidden_size),
                        expected_dtype="bf16",
                    )
                    d2h_total += int(out_t.numel() * out_t.element_size())
                    chunks.append(out_t)

            if slot is not None:
                slot.seq_pos += seq_len
            out_full = torch.cat(chunks, dim=0)
            stats = self._backend.stats()
            return out_full, ExecutionResult(
                outputs={"out": out_full},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "gdn_layer_prefill",
                    "seq_len": seq_len,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        except Exception as exc:
            if slot is not None:
                slot.is_valid = False
                slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def run_gdn_layer_decode_step(
        self,
        x_t: BufferHandle | HostArray,
        layer_weights: ResidentGdnLayerWeights | GdnDecoderLayerWeights,
        *,
        conv_state: BufferHandle | None = None,
        recurrent_state: BufferHandle | None = None,
        layer_idx: int = 0,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one T=1 GDN Decoder Layer decode step."""
        self._require_open()
        cfg = self._config
        hx: torch.Tensor | None = None
        if isinstance(x_t, BufferHandle):
            _validate_handle(x_t, "x_t", (1, cfg.hidden_size), "bf16")
        else:
            hx = to_host_torch_tensor(x_t, expected_shape=(1, cfg.hidden_size), expected_dtype="bf16")
        self.prepare_decode()
        res_w, owns_w = self._resolve_gdn_layer_weights(layer_weights)
        try:
            c_buf, r_buf, slot = self._gdn_executor._resolve_state_handles(
                layer_idx, conv_state, recurrent_state, None
            )
        except Exception:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)
            raise
        if self._use_layer_composite:
            assert self._layer_composite is not None
            try:
                io = self._layer_composite._ensure_io_buffers(1)
                out_target = None
                if isinstance(x_t, BufferHandle):
                    out_target = io.hidden_b if x_t is not io.hidden_b else io.hidden_a
                out_val, res = self._layer_composite.run_gdn_layer_decode_step(
                    x_t if isinstance(x_t, BufferHandle) else hx,
                    res_w,
                    conv_state=c_buf,
                    recurrent_state=r_buf,
                    out_buf=out_target,
                    return_device_buffer=return_device_buffer,
                )
                if slot is not None:
                    slot.seq_pos += 1
                return out_val, self._with_dlopen_meta(res)
            except Exception as exc:
                if slot is not None:
                    slot.is_valid = False
                    slot.invalid_reason = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                if owns_w:
                    free_resident_layer_weights(self._backend, res_w)
        try:
            ws_1 = self._ensure_activation_buffers(1)
            h2d_total = 0
            if isinstance(x_t, BufferHandle):
                x_buf = x_t
            else:
                assert hx is not None
                self._backend.copy_h2d(ws_1.hidden, hx)
                h2d_total += int(hx.numel() * hx.element_size())
                x_buf = ws_1.hidden

            t0 = time.perf_counter()
            out_b, h2d, d2h = self._run_gdn_decoder_block_device(
                x_buf, res_w, c_buf, r_buf, tokens=1, out_buf=ws_1.hidden
            )
            h2d_total += h2d
            d2h_total = d2h
            if slot is not None:
                slot.seq_pos += 1
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = out_b
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(out_b),
                    expected_shape=(1, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_total += int(result_out.numel() * result_out.element_size())
            stats = self._backend.stats()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "gdn_layer_decode_t1",
                    "seq_len": 1,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        except Exception as exc:
            if slot is not None:
                slot.is_valid = False
                slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def run_attn_layer_prefill(
        self,
        x: BufferHandle | HostArray,
        layer_weights: ResidentAttnLayerWeights | AttnDecoderLayerWeights,
        k_cache: BufferHandle | torch.Tensor,
        v_cache: BufferHandle | torch.Tensor,
        *,
        seq_pos: int = 0,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one Full Attention Decoder Layer prefill (supports arbitrary T)."""
        self._require_open()
        cfg = self._config
        ct = self._chunk_tokens
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        host_x: torch.Tensor | None = None
        if isinstance(x, BufferHandle):
            if len(x.shape) != 2 or int(x.shape[0]) <= 0:
                raise UnsupportedShapeError(
                    f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(x.shape)}"
                )
            _validate_handle(x, "x", (int(x.shape[0]), cfg.hidden_size), "bf16")
            seq_len = int(x.shape[0])
            if return_device_buffer and seq_len not in (1, ct):
                raise UnsupportedShapeError(
                    f"return_device_buffer=True requires T in (1, {ct}), got {seq_len}"
                )
        else:
            if return_device_buffer:
                raise UnsupportedShapeError("return_device_buffer=True requires BufferHandle x")
            host_x = to_host_torch_tensor(x, expected_dtype="bf16")
            if host_x.ndim != 2 or host_x.shape[0] <= 0 or host_x.shape[1] != cfg.hidden_size:
                raise UnsupportedShapeError(
                    f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(host_x.shape)}"
                )
            seq_len = int(host_x.shape[0])

        owns_kv = False
        k_buf: BufferHandle | None = None
        v_buf: BufferHandle | None = None
        res_w: ResidentAttnLayerWeights | None = None
        owns_w = False
        if isinstance(k_cache, BufferHandle) and isinstance(v_cache, BufferHandle):
            if not k_cache.is_valid or not v_cache.is_valid:
                raise InvalidBufferHandleError("KV cache BufferHandle is freed/invalid")
            if len(k_cache.shape) != 3 or len(v_cache.shape) != 3:
                raise UnsupportedShapeError(
                    f"KV cache must have 3D shape [max_seq, {cfg.num_key_value_heads}, {cfg.head_dim}], "
                    f"got k={tuple(k_cache.shape)} v={tuple(v_cache.shape)}"
                )
            max_seq = int(k_cache.shape[0])
            kv_shape = (max_seq, cfg.num_key_value_heads, cfg.head_dim)
            if (
                max_seq <= 0
                or tuple(k_cache.shape) != kv_shape
                or tuple(v_cache.shape) != kv_shape
                or normalize_dtype_name(k_cache.dtype) != "bf16"
                or normalize_dtype_name(v_cache.dtype) != "bf16"
            ):
                raise UnsupportedShapeError(
                    f"KV cache BufferHandles must have shape ({max_seq}>0, {cfg.num_key_value_heads}, {cfg.head_dim}) bf16"
                )
            if seq_pos + seq_len > max_seq:
                raise UnsupportedShapeError(
                    f"KV cache capacity exceeded: seq_pos={seq_pos} + T={seq_len} > max_seq={max_seq}"
                )
            k_buf = k_cache
            v_buf = v_cache
        elif isinstance(k_cache, torch.Tensor) and isinstance(v_cache, torch.Tensor):
            if k_cache.ndim != 3 or v_cache.ndim != 3 or int(k_cache.shape[0]) <= 0:
                raise UnsupportedShapeError(
                    f"KV cache tensors must have 3D shape [max_seq>0, {cfg.num_key_value_heads}, {cfg.head_dim}], "
                    f"got k={tuple(k_cache.shape)} v={tuple(v_cache.shape)}"
                )
            max_seq = int(k_cache.shape[0])
            kv_shape = (max_seq, cfg.num_key_value_heads, cfg.head_dim)
            k_host = to_host_torch_tensor(k_cache, expected_shape=kv_shape, expected_dtype="bf16")
            v_host = to_host_torch_tensor(v_cache, expected_shape=kv_shape, expected_dtype="bf16")
            if seq_pos + seq_len > max_seq:
                raise UnsupportedShapeError(
                    f"KV cache capacity exceeded: seq_pos={seq_pos} + T={seq_len} > max_seq={max_seq}"
                )
            k_buf = self._backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state"), init_data=k_host)
            try:
                v_buf = self._backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state"), init_data=v_host)
            except Exception:
                if k_buf.is_valid:
                    self._backend.free_buffer(k_buf)
                raise
            owns_kv = True
        else:
            raise TypeError("k_cache and v_cache must both be BufferHandles or both be torch.Tensors")

        try:
            res_w, owns_w = self._resolve_attn_layer_weights(layer_weights)
            if self._use_layer_composite:
                assert self._layer_composite is not None
                if isinstance(x, BufferHandle):
                    if seq_len == 1:
                        io = self._layer_composite._ensure_io_buffers(1)
                        out_target = io.hidden_b if x is not io.hidden_b else io.hidden_a
                        out_val, res = self._layer_composite.run_attn_layer_decode_step(
                            x,
                            res_w,
                            k_cache=k_buf,
                            v_cache=v_buf,
                            seq_pos=seq_pos,
                            out_buf=out_target,
                            return_device_buffer=return_device_buffer,
                        )
                    elif seq_len == ct:
                        io = self._layer_composite._ensure_io_buffers(ct)
                        out_target = io.hidden_b if x is not io.hidden_b else io.hidden_a
                        out_val, res = self._layer_composite.run_attn_layer_prefill_chunk(
                            x,
                            res_w,
                            k_cache=k_buf,
                            v_cache=v_buf,
                            seq_pos=seq_pos,
                            valid_t=ct,
                            out_buf=out_target,
                            return_device_buffer=return_device_buffer,
                        )
                    else:
                        host_x = to_host_torch_tensor(
                            self._backend.copy_d2h(x),
                            expected_shape=(seq_len, cfg.hidden_size),
                            expected_dtype="bf16",
                        )
                        out_val, res = self._layer_composite.run_attn_layer_prefill(
                            host_x,
                            res_w,
                            k_cache=k_buf,
                            v_cache=v_buf,
                            seq_pos=seq_pos,
                            return_device_buffer=False,
                        )
                else:
                    assert host_x is not None
                    out_val, res = self._layer_composite.run_attn_layer_prefill(
                        host_x,
                        res_w,
                        k_cache=k_buf,
                        v_cache=v_buf,
                        seq_pos=seq_pos,
                        return_device_buffer=False,
                    )
                if owns_kv:
                    assert isinstance(k_cache, torch.Tensor) and isinstance(v_cache, torch.Tensor)
                    k_cache.copy_(
                        to_host_torch_tensor(
                            self._backend.copy_d2h(k_buf),
                            expected_shape=tuple(k_cache.shape),
                            expected_dtype="bf16",
                        )
                    )
                    v_cache.copy_(
                        to_host_torch_tensor(
                            self._backend.copy_d2h(v_buf),
                            expected_shape=tuple(v_cache.shape),
                            expected_dtype="bf16",
                        )
                    )
                return out_val, self._with_dlopen_meta(res)
            if isinstance(x, BufferHandle):
                if return_device_buffer:
                    self.prepare_decode(max_seq=max_seq) if seq_len == 1 else self.prepare_prefill(max_seq=max_seq)
                    ws = self._ensure_activation_buffers(seq_len)
                    t0 = time.perf_counter()
                    out_b, h2d, d2h = self._run_attn_decoder_block_device(
                        x,
                        res_w,
                        k_buf,
                        v_buf,
                        seq_pos=seq_pos,
                        tokens=seq_len,
                        out_buf=ws.hidden,
                    )
                    stats = self._backend.stats()
                    return out_b, ExecutionResult(
                        outputs={"out": out_b},
                        host_time_ms=(time.perf_counter() - t0) * 1000.0,
                        device_time_ms=None,
                        copy_bytes_h2d=h2d,
                        copy_bytes_d2h=d2h,
                        metadata={
                            "mode": "attn_layer_prefill",
                            "seq_len": seq_len,
                            "seq_pos_end": seq_pos + seq_len,
                            "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                        },
                    )
                host_x = to_host_torch_tensor(
                    self._backend.copy_d2h(x),
                    expected_shape=(seq_len, cfg.hidden_size),
                    expected_dtype="bf16",
                )
            else:
                assert host_x is not None

            t0 = time.perf_counter()
            full_end = (seq_len // ct) * ct
            if full_end > 0:
                self.prepare_prefill(max_seq=max_seq)
            if full_end < seq_len:
                self.prepare_decode(max_seq=max_seq)

            chunks: list[torch.Tensor] = []
            h2d_total = 0
            d2h_total = 0
            cur_pos = seq_pos

            if full_end > 0:
                ws_c = self._ensure_activation_buffers(ct)
                for off in range(0, full_end, ct):
                    chunk_host = host_x[off : off + ct].contiguous()
                    self._backend.copy_h2d(ws_c.hidden, chunk_host)
                    h2d_total += int(chunk_host.numel() * chunk_host.element_size())
                    out_b, h2d, d2h = self._run_attn_decoder_block_device(
                        ws_c.hidden,
                        res_w,
                        k_buf,
                        v_buf,
                        seq_pos=cur_pos,
                        tokens=ct,
                        out_buf=ws_c.hidden,
                    )
                    h2d_total += h2d
                    d2h_total += d2h
                    out_t = to_host_torch_tensor(
                        self._backend.copy_d2h(out_b),
                        expected_shape=(ct, cfg.hidden_size),
                        expected_dtype="bf16",
                    )
                    d2h_total += int(out_t.numel() * out_t.element_size())
                    chunks.append(out_t)
                    cur_pos += ct

            if full_end < seq_len:
                ws_1 = self._ensure_activation_buffers(1)
                for pos in range(full_end, seq_len):
                    tok_host = host_x[pos : pos + 1].contiguous()
                    self._backend.copy_h2d(ws_1.hidden, tok_host)
                    h2d_total += int(tok_host.numel() * tok_host.element_size())
                    out_b, h2d, d2h = self._run_attn_decoder_block_device(
                        ws_1.hidden,
                        res_w,
                        k_buf,
                        v_buf,
                        seq_pos=cur_pos,
                        tokens=1,
                        out_buf=ws_1.hidden,
                    )
                    h2d_total += h2d
                    d2h_total += d2h
                    out_t = to_host_torch_tensor(
                        self._backend.copy_d2h(out_b),
                        expected_shape=(1, cfg.hidden_size),
                        expected_dtype="bf16",
                    )
                    d2h_total += int(out_t.numel() * out_t.element_size())
                    chunks.append(out_t)
                    cur_pos += 1

            if owns_kv:
                assert isinstance(k_cache, torch.Tensor) and isinstance(v_cache, torch.Tensor)
                k_cache.copy_(
                    to_host_torch_tensor(
                        self._backend.copy_d2h(k_buf),
                        expected_shape=tuple(k_cache.shape),
                        expected_dtype="bf16",
                    )
                )
                v_cache.copy_(
                    to_host_torch_tensor(
                        self._backend.copy_d2h(v_buf),
                        expected_shape=tuple(v_cache.shape),
                        expected_dtype="bf16",
                    )
                )

            out_full = torch.cat(chunks, dim=0)
            stats = self._backend.stats()
            return out_full, ExecutionResult(
                outputs={"out": out_full},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "attn_layer_prefill",
                    "seq_len": seq_len,
                    "seq_pos_end": cur_pos,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        finally:
            if owns_w and res_w is not None:
                free_resident_layer_weights(self._backend, res_w)
            if owns_kv:
                if k_buf is not None and k_buf.is_valid:
                    self._backend.free_buffer(k_buf)
                if v_buf is not None and v_buf.is_valid:
                    self._backend.free_buffer(v_buf)

    def run_attn_layer_decode_step(
        self,
        x_t: BufferHandle | HostArray,
        layer_weights: ResidentAttnLayerWeights | AttnDecoderLayerWeights,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        *,
        seq_pos: int,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one T=1 Full Attention Decoder Layer decode step."""
        self._require_open()
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        if not isinstance(k_cache, BufferHandle) or not isinstance(v_cache, BufferHandle):
            raise TypeError("k_cache and v_cache must be BufferHandles")
        if not k_cache.is_valid or not v_cache.is_valid:
            raise InvalidBufferHandleError("KV cache BufferHandle is freed/invalid")
        if len(k_cache.shape) != 3 or len(v_cache.shape) != 3:
            raise UnsupportedShapeError(
                f"KV cache must have 3D shape [max_seq, {self._config.num_key_value_heads}, {self._config.head_dim}], "
                f"got k={tuple(k_cache.shape)} v={tuple(v_cache.shape)}"
            )
        max_seq = int(k_cache.shape[0])
        kv_shape = (max_seq, self._config.num_key_value_heads, self._config.head_dim)
        if (
            max_seq <= 0
            or tuple(k_cache.shape) != kv_shape
            or tuple(v_cache.shape) != kv_shape
            or normalize_dtype_name(k_cache.dtype) != "bf16"
            or normalize_dtype_name(v_cache.dtype) != "bf16"
        ):
            raise UnsupportedShapeError(
                f"KV cache BufferHandles must have shape ({max_seq}>0, {self._config.num_key_value_heads}, {self._config.head_dim}) bf16"
            )
        if seq_pos + 1 > max_seq:
            raise UnsupportedShapeError(
                f"KV cache capacity exceeded: seq_pos={seq_pos} + 1 > max_seq={max_seq}"
            )
        hx: torch.Tensor | None = None
        if isinstance(x_t, BufferHandle):
            _validate_handle(x_t, "x_t", (1, self._config.hidden_size), "bf16")
        else:
            hx = to_host_torch_tensor(
                x_t, expected_shape=(1, self._config.hidden_size), expected_dtype="bf16"
            )
        self.prepare_decode(max_seq=max_seq)
        res_w, owns_w = self._resolve_attn_layer_weights(layer_weights)
        if self._use_layer_composite:
            assert self._layer_composite is not None
            try:
                io = self._layer_composite._ensure_io_buffers(1)
                out_target = None
                if isinstance(x_t, BufferHandle):
                    out_target = io.hidden_b if x_t is not io.hidden_b else io.hidden_a
                out_val, res = self._layer_composite.run_attn_layer_decode_step(
                    x_t if isinstance(x_t, BufferHandle) else hx,
                    res_w,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    seq_pos=seq_pos,
                    out_buf=out_target,
                    return_device_buffer=return_device_buffer,
                )
                return out_val, self._with_dlopen_meta(res)
            finally:
                if owns_w:
                    free_resident_layer_weights(self._backend, res_w)
        try:
            cfg = self._config
            ws_1 = self._ensure_activation_buffers(1)
            h2d_total = 0
            if isinstance(x_t, BufferHandle):
                x_buf = x_t
            else:
                assert hx is not None
                self._backend.copy_h2d(ws_1.hidden, hx)
                h2d_total += int(hx.numel() * hx.element_size())
                x_buf = ws_1.hidden

            t0 = time.perf_counter()
            out_b, h2d, d2h = self._run_attn_decoder_block_device(
                x_buf, res_w, k_cache, v_cache, seq_pos=seq_pos, tokens=1, out_buf=ws_1.hidden
            )
            h2d_total += h2d
            d2h_total = d2h
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = out_b
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(out_b),
                    expected_shape=(1, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_total += int(result_out.numel() * result_out.element_size())
            stats = self._backend.stats()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "attn_layer_decode_t1",
                    "seq_len": 1,
                    "seq_pos": seq_pos,
                    "next_seq_pos": seq_pos + 1,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def _validate_layers_and_state(
        self,
        layers_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
        state: HybridDeviceState,
        add_tokens: int,
    ) -> None:
        if not state.is_valid:
            raise BackendError(
                f"HybridDeviceState is invalidated ({state.invalid_reason or 'error'}); "
                "call reset_model_state() before reuse"
            )
        if len(layers_weights) != len(state.layer_types):
            raise ValueError(
                f"Expected {len(state.layer_types)} layers, got {len(layers_weights)}"
            )
        for idx, (lt, lw) in enumerate(zip(state.layer_types, layers_weights)):
            if lt == "linear_attention" and not isinstance(lw, ResidentGdnLayerWeights):
                raise TypeError(f"Layer {idx} expects ResidentGdnLayerWeights, got {type(lw).__name__}")
            if lt == "full_attention" and not isinstance(lw, ResidentAttnLayerWeights):
                raise TypeError(f"Layer {idx} expects ResidentAttnLayerWeights, got {type(lw).__name__}")
        for h in state.all_handles():
            if not h.is_valid:
                state.is_valid = False
                state.invalid_reason = f"state buffer {h.handle_id!r} invalidated"
                raise InvalidBufferHandleError(state.invalid_reason)
        if state.seq_pos + add_tokens > state.max_seq:
            state.is_valid = False
            state.invalid_reason = (
                f"capacity overflow: seq_pos={state.seq_pos} + add={add_tokens} > max_seq={state.max_seq}"
            )
            raise UnsupportedShapeError(state.invalid_reason)

    def forward_layers_resident(
        self,
        x_buf: BufferHandle,
        layers_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
        state: HybridDeviceState,
        *,
        valid_tokens: int,
        physical_capacity: int,
        out_buf: BufferHandle | None = None,
        capture_layer_outputs: bool = False,
        observer: DecoderLayerObserver | None = None,
        fuse_mlp_residual: bool = False,
    ) -> tuple[BufferHandle, dict[int, torch.Tensor] | None, ExecutionResult]:
        """Run all hybrid decoder layers sequentially on device-resident buffers."""
        self._require_open()
        _validate_positive_int("physical_capacity", physical_capacity)
        if physical_capacity not in (1, self._chunk_tokens):
            raise UnsupportedShapeError(
                f"physical_capacity must be 1 or {self._chunk_tokens}, got {physical_capacity}"
            )
        _validate_positive_int("valid_tokens", valid_tokens)
        if valid_tokens > physical_capacity:
            raise UnsupportedShapeError(
                f"valid_tokens ({valid_tokens}) exceeds physical_capacity ({physical_capacity})"
            )
        cfg = self._config
        _validate_handle(x_buf, "x_buf", (physical_capacity, cfg.hidden_size), "bf16")
        if out_buf is not None:
            _validate_handle(out_buf, "out_buf", (physical_capacity, cfg.hidden_size), "bf16")

        self._validate_layers_and_state(layers_weights, state, valid_tokens)

        if self._use_layer_composite:
            assert self._layer_composite is not None
            try:
                t0 = time.perf_counter()
                if physical_capacity == 1:
                    self.prepare_decode(max_seq=state.max_seq)
                else:
                    self.prepare_prefill(max_seq=state.max_seq)
                io = self._layer_composite._ensure_io_buffers(physical_capacity)
                target_final = (
                    None
                    if out_buf is None
                    else _validate_handle(out_buf, "out_buf", (physical_capacity, cfg.hidden_size), "bf16")
                )
                n_layers = len(layers_weights)
                if observer is None and not capture_layer_outputs:
                    cur_buf, layer_res = self._layer_composite.forward_layers_resident(
                        x_buf,
                        layers_weights,
                        state,
                        valid_tokens=valid_tokens,
                        physical_capacity=physical_capacity,
                        advance_seq_pos=True,
                        out_buf=target_final,
                    )
                    stats = self._backend.stats()
                    return cur_buf, None, ExecutionResult(
                        outputs={"out": cur_buf},
                        host_time_ms=layer_res.host_time_ms,
                        device_time_ms=layer_res.device_time_ms,
                        copy_bytes_h2d=0,
                        copy_bytes_d2h=0,
                        metadata={
                            "mode": "forward_layers_resident",
                            "valid_tokens": valid_tokens,
                            "physical_capacity": physical_capacity,
                            "tail_decode_steps": 0,
                            "seq_pos": state.seq_pos,
                            "layer_count": n_layers,
                            "host_launch_count": int(layer_res.metadata.get("launch_count", 0)),
                            "inter_layer_h2d_bytes": 0,
                            "inter_layer_d2h_bytes": 0,
                            "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                        },
                    )

                cur_in = x_buf
                cur_pos = state.seq_pos
                capture_d2h = 0
                total_launches = 0
                captured_comp: dict[int, torch.Tensor] | None = (
                    {} if capture_layer_outputs else None
                )
                for idx, (lt, lw) in enumerate(zip(state.layer_types, layers_weights)):
                    steps_left = (n_layers - 1) - idx
                    if target_final is None:
                        cur_out = io.hidden_a if cur_in is not io.hidden_a else io.hidden_b
                    elif steps_left == 0:
                        cur_out = (
                            target_final
                            if target_final is not cur_in
                            else (io.hidden_a if cur_in is not io.hidden_a else io.hidden_b)
                        )
                    else:
                        odd_buf = io.hidden_a if target_final is not io.hidden_a else io.hidden_b
                        even_buf = io.hidden_b if odd_buf is io.hidden_a else io.hidden_a
                        preferred = odd_buf if (steps_left % 2 == 1) else even_buf
                        cur_out = (
                            preferred
                            if preferred is not cur_in
                            else (even_buf if preferred is odd_buf else odd_buf)
                        )
                    if cur_out is cur_in:
                        raise UnsupportedShapeError("Ping-pong output handle collided with input handle")
                    t_s = time.perf_counter()
                    r0 = int(getattr(self._backend, "run_count", 0))
                    if lt == "linear_attention":
                        assert isinstance(lw, ResidentGdnLayerWeights)
                        if physical_capacity == 1:
                            cur_in, r_step = self._layer_composite.run_gdn_layer_decode_step(
                                cur_in,
                                lw,
                                conv_state=state.gdn_conv_states[idx],
                                recurrent_state=state.gdn_recurrent_states[idx],
                                out_buf=cur_out,
                                return_device_buffer=True,
                            )
                        else:
                            cur_in, r_step = self._layer_composite.run_gdn_layer_prefill_chunk(
                                cur_in,
                                lw,
                                conv_state=state.gdn_conv_states[idx],
                                recurrent_state=state.gdn_recurrent_states[idx],
                                valid_t=valid_tokens,
                                out_buf=cur_out,
                                return_device_buffer=True,
                            )
                    else:
                        assert isinstance(lw, ResidentAttnLayerWeights)
                        if physical_capacity == 1:
                            cur_in, r_step = self._layer_composite.run_attn_layer_decode_step(
                                cur_in,
                                lw,
                                k_cache=state.attn_k_caches[idx],
                                v_cache=state.attn_v_caches[idx],
                                seq_pos=cur_pos,
                                out_buf=cur_out,
                                return_device_buffer=True,
                            )
                        else:
                            cur_in, r_step = self._layer_composite.run_attn_layer_prefill_chunk(
                                cur_in,
                                lw,
                                k_cache=state.attn_k_caches[idx],
                                v_cache=state.attn_v_caches[idx],
                                seq_pos=cur_pos,
                                valid_t=valid_tokens,
                                out_buf=cur_out,
                                return_device_buffer=True,
                            )
                    assert isinstance(cur_in, BufferHandle)
                    l_cnt = int(getattr(self._backend, "run_count", 0)) - r0
                    total_launches += l_cnt
                    if observer is not None:
                        observer.on_layer_event(
                            LayerExecutionEvent(
                                layer_idx=idx,
                                layer_type=lt,
                                stage="mixer",
                                host_wall_ms=(time.perf_counter() - t_s) * 1000.0,
                                h2d_bytes=0,
                                d2h_bytes=0,
                                launch_count=l_cnt,
                            )
                        )
                        observer.on_layer_output(idx, cur_in)
                    if captured_comp is not None:
                        layer_out = to_host_torch_tensor(
                            self._backend.copy_d2h(cur_in),
                            expected_shape=(physical_capacity, cfg.hidden_size),
                            expected_dtype="bf16",
                        )
                        capture_d2h += int(layer_out.numel() * layer_out.element_size())
                        captured_comp[idx] = layer_out[:valid_tokens].detach().cpu().clone()

                state.seq_pos += valid_tokens
                stats = self._backend.stats()
                return cur_in, captured_comp, ExecutionResult(
                    outputs={"out": cur_in},
                    host_time_ms=(time.perf_counter() - t0) * 1000.0,
                    device_time_ms=None,
                    copy_bytes_h2d=0,
                    copy_bytes_d2h=capture_d2h,
                    metadata={
                        "mode": "forward_layers_resident",
                        "valid_tokens": valid_tokens,
                        "physical_capacity": physical_capacity,
                        "tail_decode_steps": 0,
                        "seq_pos": state.seq_pos,
                        "layer_count": n_layers,
                        "host_launch_count": total_launches,
                        "inter_layer_h2d_bytes": 0,
                        "inter_layer_d2h_bytes": 0,
                        "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                    },
                )
            except Exception as exc:
                state.is_valid = False
                state.invalid_reason = f"{type(exc).__name__}: {exc}"
                raise

        try:
            t0 = time.perf_counter()
            if physical_capacity == 1:
                self.prepare_decode(max_seq=state.max_seq)
            else:
                self.prepare_prefill(max_seq=state.max_seq)
            ws = self._ensure_activation_buffers(physical_capacity)
            target_out = ws.hidden if out_buf is None else out_buf

            cur_pos = state.seq_pos
            cur_buf = target_out
            inter_h2d = 0
            inter_d2h = 0
            capture_d2h = 0
            total_launches = 0
            captured: dict[int, torch.Tensor] | None = {} if capture_layer_outputs else None

            for idx, (lt, lw) in enumerate(zip(state.layer_types, layers_weights)):
                src_buf = x_buf if idx == 0 else cur_buf
                if lt == "linear_attention":
                    assert isinstance(lw, ResidentGdnLayerWeights)
                    cur_buf, h2d, d2h, l_cnt = self._run_layer_block_device(
                        src_buf,
                        layer_idx=idx,
                        layer_type="linear_attention",
                        weights=lw,
                        conv_state=state.gdn_conv_states[idx],
                        recurrent_state=state.gdn_recurrent_states[idx],
                        valid_tokens=valid_tokens,
                        physical_capacity=physical_capacity,
                        out_buf=target_out,
                        observer=observer,
                        fuse_mlp_residual=fuse_mlp_residual,
                    )
                else:
                    assert isinstance(lw, ResidentAttnLayerWeights)
                    cur_buf, h2d, d2h, l_cnt = self._run_layer_block_device(
                        src_buf,
                        layer_idx=idx,
                        layer_type="full_attention",
                        weights=lw,
                        k_cache=state.attn_k_caches[idx],
                        v_cache=state.attn_v_caches[idx],
                        seq_pos=cur_pos,
                        valid_tokens=valid_tokens,
                        physical_capacity=physical_capacity,
                        out_buf=target_out,
                        observer=observer,
                        fuse_mlp_residual=fuse_mlp_residual,
                    )
                inter_h2d += h2d
                inter_d2h += d2h
                total_launches += l_cnt
                if observer is not None:
                    observer.on_layer_output(idx, cur_buf)
                if captured is not None:
                    layer_out = to_host_torch_tensor(
                        self._backend.copy_d2h(cur_buf),
                        expected_shape=(physical_capacity, cfg.hidden_size),
                        expected_dtype="bf16",
                    )
                    capture_d2h += int(layer_out.numel() * layer_out.element_size())
                    captured[idx] = layer_out[:valid_tokens].detach().cpu().clone()

            state.seq_pos += valid_tokens
            stats = self._backend.stats()
            return cur_buf, captured, ExecutionResult(
                outputs={"out": cur_buf},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=inter_h2d,
                copy_bytes_d2h=inter_d2h + capture_d2h,
                metadata={
                    "mode": "forward_layers_resident",
                    "valid_tokens": valid_tokens,
                    "physical_capacity": physical_capacity,
                    "tail_decode_steps": 0,
                    "seq_pos": state.seq_pos,
                    "layer_count": len(layers_weights),
                    "host_launch_count": total_launches,
                    "inter_layer_h2d_bytes": inter_h2d,
                    "inter_layer_d2h_bytes": inter_d2h,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        except Exception as exc:
            state.is_valid = False
            state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def _run_all_layers_device_step(
        self,
        hidden_buf: BufferHandle,
        layers_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
        state: HybridDeviceState,
        *,
        seq_pos: int,
        tokens: int,
    ) -> tuple[BufferHandle, int, int]:
        """Run all layers on device keeping hidden states 100% resident (`inter_layer h2d/d2h == 0`)."""
        cur = hidden_buf
        inter_h2d = 0
        inter_d2h = 0
        for idx, (lt, lw) in enumerate(zip(state.layer_types, layers_weights)):
            if lt == "linear_attention":
                assert isinstance(lw, ResidentGdnLayerWeights)
                cur, h2d, d2h, _ = self._run_layer_block_device(
                    cur,
                    layer_idx=idx,
                    layer_type="linear_attention",
                    weights=lw,
                    conv_state=state.gdn_conv_states[idx],
                    recurrent_state=state.gdn_recurrent_states[idx],
                    valid_tokens=tokens,
                    physical_capacity=tokens,
                    out_buf=cur,
                )
            else:
                assert isinstance(lw, ResidentAttnLayerWeights)
                cur, h2d, d2h, _ = self._run_layer_block_device(
                    cur,
                    layer_idx=idx,
                    layer_type="full_attention",
                    weights=lw,
                    k_cache=state.attn_k_caches[idx],
                    v_cache=state.attn_v_caches[idx],
                    seq_pos=seq_pos,
                    valid_tokens=tokens,
                    physical_capacity=tokens,
                    out_buf=cur,
                )
            inter_h2d += h2d
            inter_d2h += d2h
        return cur, inter_h2d, inter_d2h

    def prefill_layers(
        self,
        x: BufferHandle | HostArray,
        layers_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
        state: HybridDeviceState,
        *,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run device-resident prefill across a sequence of hybrid GDN + FullAttn layers."""
        self._require_open()
        cfg = self._config
        ct = self._chunk_tokens

        if isinstance(x, BufferHandle):
            _validate_handle(x, "x", (int(x.shape[0]), cfg.hidden_size), "bf16")
            seq_len = int(x.shape[0])
        else:
            host_check = to_host_torch_tensor(x, expected_dtype="bf16")
            if host_check.ndim != 2 or host_check.shape[0] <= 0 or host_check.shape[1] != cfg.hidden_size:
                raise UnsupportedShapeError(
                    f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(host_check.shape)}"
                )
            seq_len = int(host_check.shape[0])
            x = host_check

        self._validate_layers_and_state(layers_weights, state, seq_len)

        try:
            t0 = time.perf_counter()
            if isinstance(x, BufferHandle):
                if return_device_buffer:
                    if seq_len not in (1, ct):
                        raise UnsupportedShapeError(
                            f"return_device_buffer=True requires T in (1, {ct}), got {seq_len}"
                        )
                    cur, _, res = self.forward_layers_resident(
                        x,
                        layers_weights,
                        state,
                        valid_tokens=seq_len,
                        physical_capacity=seq_len,
                        out_buf=None,
                        capture_layer_outputs=False,
                        fuse_mlp_residual=False,
                    )
                    meta = dict(res.metadata)
                    meta["mode"] = "layers_prefill"
                    meta["seq_len"] = seq_len
                    return cur, ExecutionResult(
                        outputs={"out": cur},
                        host_time_ms=(time.perf_counter() - t0) * 1000.0,
                        device_time_ms=None,
                        copy_bytes_h2d=res.copy_bytes_h2d,
                        copy_bytes_d2h=res.copy_bytes_d2h,
                        metadata=meta,
                    )
                host_x = to_host_torch_tensor(
                    self._backend.copy_d2h(x),
                    expected_shape=(seq_len, cfg.hidden_size),
                    expected_dtype="bf16",
                )
            else:
                if return_device_buffer:
                    raise UnsupportedShapeError("return_device_buffer=True requires BufferHandle x")
                host_x = x

            self.prepare_prefill(max_seq=state.max_seq)
            ws_c = self._ensure_activation_buffers(ct)
            chunk_staged = torch.zeros((ct, cfg.hidden_size), dtype=torch.bfloat16)

            chunks_out: list[torch.Tensor] = []
            boundary_h2d = 0
            boundary_d2h = 0
            inter_h2d_total = 0
            inter_d2h_total = 0
            total_launches = 0
            num_chunks = (seq_len + ct - 1) // ct

            for chunk_idx in range(num_chunks):
                off = chunk_idx * ct
                valid_t = min(ct, seq_len - off)
                if valid_t < ct:
                    chunk_staged.zero_()
                chunk_staged[:valid_t].copy_(host_x[off : off + valid_t])
                self._backend.copy_h2d(ws_c.hidden, chunk_staged)
                boundary_h2d += int(chunk_staged.numel() * chunk_staged.element_size())
                out_b, _, step_res = self.forward_layers_resident(
                    ws_c.hidden,
                    layers_weights,
                    state,
                    valid_tokens=valid_t,
                    physical_capacity=ct,
                    out_buf=None,
                    capture_layer_outputs=False,
                    fuse_mlp_residual=False,
                )
                inter_h2d_total += int(step_res.metadata["inter_layer_h2d_bytes"])
                inter_d2h_total += int(step_res.metadata["inter_layer_d2h_bytes"])
                total_launches += int(step_res.metadata["host_launch_count"])
                out_t = to_host_torch_tensor(
                    self._backend.copy_d2h(out_b),
                    expected_shape=(ct, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                boundary_d2h += int(out_t.numel() * out_t.element_size())
                chunks_out.append(out_t[:valid_t].clone())

            out_full = torch.cat(chunks_out, dim=0) if len(chunks_out) > 1 else chunks_out[0]
            stats = self._backend.stats()
            return out_full, ExecutionResult(
                outputs={"out": out_full},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=boundary_h2d + inter_h2d_total,
                copy_bytes_d2h=boundary_d2h + inter_d2h_total,
                metadata={
                    "mode": "layers_prefill",
                    "seq_len": seq_len,
                    "seq_pos": state.seq_pos,
                    "physical_capacity": ct,
                    "num_chunks": num_chunks,
                    "full_chunks": seq_len // ct,
                    "tail_decode_steps": 0,
                    "host_launch_count": total_launches,
                    "inter_layer_h2d_bytes": inter_h2d_total,
                    "inter_layer_d2h_bytes": inter_d2h_total,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        except Exception as exc:
            state.is_valid = False
            state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def decode_step_layers(
        self,
        x_t: BufferHandle | HostArray,
        layers_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
        state: HybridDeviceState,
        *,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one T=1 device-resident decode step across all hybrid layers."""
        self._require_open()
        cfg = self._config
        self._validate_layers_and_state(layers_weights, state, 1)

        try:
            self.prepare_decode(max_seq=state.max_seq)
            ws_1 = self._ensure_activation_buffers(1)
            boundary_h2d = 0
            if isinstance(x_t, BufferHandle):
                _validate_handle(x_t, "x_t", (1, cfg.hidden_size), "bf16")
                first_in = x_t
            else:
                hx = to_host_torch_tensor(x_t, expected_shape=(1, cfg.hidden_size), expected_dtype="bf16")
                self._backend.copy_h2d(ws_1.hidden, hx)
                boundary_h2d += int(hx.numel() * hx.element_size())
                first_in = ws_1.hidden

            t0 = time.perf_counter()
            cur, _, step_res = self.forward_layers_resident(
                first_in,
                layers_weights,
                state,
                valid_tokens=1,
                physical_capacity=1,
                out_buf=None,
                capture_layer_outputs=False,
                fuse_mlp_residual=False,
            )
            inter_h2d = int(step_res.metadata["inter_layer_h2d_bytes"])
            inter_d2h = int(step_res.metadata["inter_layer_d2h_bytes"])

            boundary_d2h = 0
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = cur
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(cur),
                    expected_shape=(1, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                boundary_d2h = int(result_out.numel() * result_out.element_size())

            stats = self._backend.stats()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=boundary_h2d + inter_h2d,
                copy_bytes_d2h=boundary_d2h + inter_d2h,
                metadata={
                    "mode": "layers_decode_t1",
                    "seq_len": 1,
                    "seq_pos": state.seq_pos,
                    "inter_layer_h2d_bytes": inter_h2d,
                    "inter_layer_d2h_bytes": inter_d2h,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        except Exception as exc:
            state.is_valid = False
            state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def close(self) -> None:
        """Close owned sub-runners and free activation workspace handles."""
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                for bufs in self._activation_buffers.values():
                    for h in bufs.all_handles():
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
                if self._attn_runner is not None:
                    self._attn_runner.close()
                if self._layer_composite is not None:
                    self._layer_composite.close()
                self._gdn_executor.close()
                self._mlp_norm.close()
        finally:
            self._activation_buffers.clear()
            self._attn_runner = None
            self._closed = True
            if self._owns_backend:
                self._backend.close()


__all__ = [
    "DEFAULT_DECODER_CHUNK_TOKENS",
    "DecoderLayerObserver",
    "HybridDeviceState",
    "LayerExecutionEvent",
    "PyPTODecoderLayerRunner",
    "PyPTOGdnCompositeExecutor",
    "PyPTOGdnSharedExecutor",
    "ResidentAttnLayerWeights",
    "ResidentDecoderNormWeights",
    "ResidentGdnLayerWeights",
    "alloc_decoder_layer_weights",
    "alloc_gdn_weights",
    "free_gdn_weights",
    "free_resident_layer_weights",
]
