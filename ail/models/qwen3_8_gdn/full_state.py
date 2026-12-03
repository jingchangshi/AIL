"""Single-request full-model state contract for Qwen3.8-27B (GDN states + KV cache)."""

from __future__ import annotations

from dataclasses import dataclass, field
import torch

from ail.contracts.backend import BufferSpec
from ail.models.qwen3_8_gdn.full_config import Qwen38FullConfig
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec

MIN_P2_MAX_SEQ = 160  # At least 128 prefill + 32 decode tokens per P2 acceptance criteria.
DEFAULT_P2_MAX_SEQ = 512

_TORCH_TO_AIL_DTYPE = {
    torch.float64: "fp64",
    torch.float32: "fp32",
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
}


@dataclass(frozen=True)
class Qwen38StateSpec:
    """Shapes, dtypes, and layer map for a single Qwen3.8 request state."""

    layer_types: tuple[str, ...]
    max_seq: int
    gdn_spec: GdnStateSpec
    kv_cache_shape: tuple[int, int, int]
    kv_dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if isinstance(self.max_seq, bool) or not isinstance(self.max_seq, int) or self.max_seq < MIN_P2_MAX_SEQ:
            raise ValueError(
                f"max_seq must be an int >= {MIN_P2_MAX_SEQ} (128 prefill + 32 decode), got {self.max_seq!r}"
            )
        if not self.layer_types:
            raise ValueError("layer_types must be non-empty")
        for idx, ltype in enumerate(self.layer_types):
            if ltype not in ("linear_attention", "full_attention"):
                raise ValueError(f"Invalid layer_types[{idx}]={ltype!r}")
        if self.kv_dtype not in _TORCH_TO_AIL_DTYPE:
            raise ValueError(f"Unsupported kv_dtype: {self.kv_dtype!r}")
        if len(self.kv_cache_shape) != 3 or self.kv_cache_shape[0] != self.max_seq:
            raise ValueError(
                f"kv_cache_shape must be ({self.max_seq}, num_kv_heads, head_dim), got {self.kv_cache_shape}"
            )

    @property
    def gdn_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == "linear_attention")

    @property
    def attn_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == "full_attention")

    @classmethod
    def from_config(
        cls,
        cfg: Qwen38FullConfig,
        *,
        max_seq: int = DEFAULT_P2_MAX_SEQ,
        kv_dtype: torch.dtype = torch.bfloat16,
        conv_dtype: torch.dtype = torch.float32,
        recurrent_dtype: torch.dtype = torch.float32,
    ) -> Qwen38StateSpec:
        if max_seq > cfg.max_position_embeddings:
            raise ValueError(
                f"max_seq ({max_seq}) exceeds model max_position_embeddings ({cfg.max_position_embeddings})"
            )
        gdn_spec = GdnStateSpec.from_config(
            cfg.gdn_config,
            conv_dtype=conv_dtype,
            recurrent_dtype=recurrent_dtype,
        )
        return cls(
            layer_types=cfg.layer_types,
            max_seq=max_seq,
            gdn_spec=gdn_spec,
            kv_cache_shape=(max_seq, cfg.num_key_value_heads, cfg.head_dim),
            kv_dtype=kv_dtype,
        )

    def to_buffer_specs(self) -> dict[str, BufferSpec]:
        """Convert this logical state contract to backend-neutral per-layer BufferSpecs."""
        gdn_bufs = self.gdn_spec.to_buffer_specs()
        kv_ail_dtype = _TORCH_TO_AIL_DTYPE[self.kv_dtype]
        specs: dict[str, BufferSpec] = {}
        for idx in self.gdn_layer_indices:
            specs[f"layer_{idx}.conv_state"] = gdn_bufs["conv_state"]
            specs[f"layer_{idx}.recurrent_state"] = gdn_bufs["recurrent_state"]
        for idx in self.attn_layer_indices:
            specs[f"layer_{idx}.k_cache"] = BufferSpec(
                shape=self.kv_cache_shape,
                dtype=kv_ail_dtype,
                role="state",
                zero_init=True,
            )
            specs[f"layer_{idx}.v_cache"] = BufferSpec(
                shape=self.kv_cache_shape,
                dtype=kv_ail_dtype,
                role="state",
                zero_init=True,
            )
        return specs


@dataclass
class Qwen38RequestState:
    """Isolated single-request full-model state across all GDN and Full Attention layers."""

    spec: Qwen38StateSpec
    conv_states: dict[int, torch.Tensor]
    recurrent_states: dict[int, torch.Tensor]
    k_caches: dict[int, torch.Tensor]
    v_caches: dict[int, torch.Tensor]
    slot_id: int = 0
    seq_pos: int = 0
    is_valid: bool = True
    invalid_reason: str | None = field(default=None)

    def __post_init__(self) -> None:
        if isinstance(self.slot_id, bool) or not isinstance(self.slot_id, int) or self.slot_id < 0:
            raise ValueError(f"slot_id must be a non-negative int, got {self.slot_id!r}")
        if isinstance(self.seq_pos, bool) or not isinstance(self.seq_pos, int) or self.seq_pos < 0:
            raise ValueError(f"seq_pos must be a non-negative int, got {self.seq_pos!r}")
        if self.seq_pos > self.spec.max_seq:
            raise ValueError(f"seq_pos ({self.seq_pos}) exceeds max_seq ({self.spec.max_seq})")
        self.validate(require_valid=False)

    @classmethod
    def zeros(
        cls,
        cfg: Qwen38FullConfig,
        *,
        max_seq: int = DEFAULT_P2_MAX_SEQ,
        slot_id: int = 0,
        kv_dtype: torch.dtype = torch.bfloat16,
        conv_dtype: torch.dtype = torch.float32,
        recurrent_dtype: torch.dtype = torch.float32,
    ) -> Qwen38RequestState:
        spec = Qwen38StateSpec.from_config(
            cfg,
            max_seq=max_seq,
            kv_dtype=kv_dtype,
            conv_dtype=conv_dtype,
            recurrent_dtype=recurrent_dtype,
        )
        conv_states = {
            idx: torch.zeros(spec.gdn_spec.conv_shape, dtype=spec.gdn_spec.conv_dtype)
            for idx in spec.gdn_layer_indices
        }
        recurrent_states = {
            idx: torch.zeros(spec.gdn_spec.recurrent_shape, dtype=spec.gdn_spec.recurrent_dtype)
            for idx in spec.gdn_layer_indices
        }
        k_caches = {
            idx: torch.zeros(spec.kv_cache_shape, dtype=spec.kv_dtype)
            for idx in spec.attn_layer_indices
        }
        v_caches = {
            idx: torch.zeros(spec.kv_cache_shape, dtype=spec.kv_dtype)
            for idx in spec.attn_layer_indices
        }
        return cls(
            spec=spec,
            conv_states=conv_states,
            recurrent_states=recurrent_states,
            k_caches=k_caches,
            v_caches=v_caches,
            slot_id=slot_id,
            seq_pos=0,
            is_valid=True,
        )

    def validate(self, *, require_valid: bool = True) -> None:
        if require_valid and not self.is_valid:
            raise RuntimeError(
                f"Qwen38RequestState slot_id={self.slot_id} is invalidated: "
                f"{self.invalid_reason or 'unknown'}"
            )
        expected_gdn = set(self.spec.gdn_layer_indices)
        expected_attn = set(self.spec.attn_layer_indices)
        if set(self.conv_states) != expected_gdn:
            raise ValueError(
                f"conv_states layer keys {sorted(self.conv_states)} != expected {sorted(expected_gdn)}"
            )
        if set(self.recurrent_states) != expected_gdn:
            raise ValueError(
                f"recurrent_states layer keys {sorted(self.recurrent_states)} != expected {sorted(expected_gdn)}"
            )
        if set(self.k_caches) != expected_attn:
            raise ValueError(
                f"k_caches layer keys {sorted(self.k_caches)} != expected {sorted(expected_attn)}"
            )
        if set(self.v_caches) != expected_attn:
            raise ValueError(
                f"v_caches layer keys {sorted(self.v_caches)} != expected {sorted(expected_attn)}"
            )
        for idx in expected_gdn:
            cs = self.conv_states[idx]
            rs = self.recurrent_states[idx]
            if tuple(cs.shape) != self.spec.gdn_spec.conv_shape or cs.dtype != self.spec.gdn_spec.conv_dtype:
                raise ValueError(
                    f"layer {idx} conv_state ({tuple(cs.shape)}, {cs.dtype}) != "
                    f"({self.spec.gdn_spec.conv_shape}, {self.spec.gdn_spec.conv_dtype})"
                )
            if tuple(rs.shape) != self.spec.gdn_spec.recurrent_shape or rs.dtype != self.spec.gdn_spec.recurrent_dtype:
                raise ValueError(
                    f"layer {idx} recurrent_state ({tuple(rs.shape)}, {rs.dtype}) != "
                    f"({self.spec.gdn_spec.recurrent_shape}, {self.spec.gdn_spec.recurrent_dtype})"
                )
        for idx in expected_attn:
            kc = self.k_caches[idx]
            vc = self.v_caches[idx]
            if tuple(kc.shape) != self.spec.kv_cache_shape or kc.dtype != self.spec.kv_dtype:
                raise ValueError(
                    f"layer {idx} k_cache ({tuple(kc.shape)}, {kc.dtype}) != "
                    f"({self.spec.kv_cache_shape}, {self.spec.kv_dtype})"
                )
            if tuple(vc.shape) != self.spec.kv_cache_shape or vc.dtype != self.spec.kv_dtype:
                raise ValueError(
                    f"layer {idx} v_cache ({tuple(vc.shape)}, {vc.dtype}) != "
                    f"({self.spec.kv_cache_shape}, {self.spec.kv_dtype})"
                )

    def check_capacity(self, add_tokens: int) -> None:
        """Verify slot validity and remaining KV-cache capacity for `add_tokens`."""
        self.validate(require_valid=True)
        if isinstance(add_tokens, bool) or not isinstance(add_tokens, int) or add_tokens <= 0:
            raise ValueError(f"add_tokens must be a positive int, got {add_tokens!r}")
        if self.seq_pos + add_tokens > self.spec.max_seq:
            raise ValueError(
                f"Sequence length overflow: seq_pos={self.seq_pos} + add_tokens={add_tokens} "
                f"> max_seq={self.spec.max_seq}"
            )

    def gdn_state(self, layer_idx: int) -> GdnRequestState:
        """Return a GdnRequestState view for one linear_attention layer."""
        if layer_idx not in self.conv_states:
            raise KeyError(f"Layer {layer_idx} is not a linear_attention layer")
        return GdnRequestState(
            spec=self.spec.gdn_spec,
            conv_state=self.conv_states[layer_idx],
            recurrent_state=self.recurrent_states[layer_idx],
            slot_id=self.slot_id,
            seq_pos=self.seq_pos,
            is_valid=self.is_valid,
            invalid_reason=self.invalid_reason,
        )

    def reset(self) -> None:
        """Zero all state/cache buffers, reset `seq_pos`, and restore slot validity."""
        for tensor in self.conv_states.values():
            tensor.zero_()
        for tensor in self.recurrent_states.values():
            tensor.zero_()
        for tensor in self.k_caches.values():
            tensor.zero_()
        for tensor in self.v_caches.values():
            tensor.zero_()
        self.seq_pos = 0
        self.is_valid = True
        self.invalid_reason = None

    def invalidate(self, reason: str) -> None:
        """Poison this request slot after an error."""
        self.is_valid = False
        self.invalid_reason = str(reason)

    def clone(self, *, slot_id: int | None = None) -> Qwen38RequestState:
        """Return an independent deep copy of all layer states and caches."""
        return Qwen38RequestState(
            spec=self.spec,
            conv_states={idx: t.clone() for idx, t in self.conv_states.items()},
            recurrent_states={idx: t.clone() for idx, t in self.recurrent_states.items()},
            k_caches={idx: t.clone() for idx, t in self.k_caches.items()},
            v_caches={idx: t.clone() for idx, t in self.v_caches.items()},
            slot_id=self.slot_id if slot_id is None else slot_id,
            seq_pos=self.seq_pos,
            is_valid=self.is_valid,
            invalid_reason=self.invalid_reason,
        )

    def memory_bytes_breakdown(self) -> dict[str, int]:
        """Compute exact resident state byte counts across all layers."""
        conv_bytes = sum(int(t.numel() * t.element_size()) for t in self.conv_states.values())
        rec_bytes = sum(int(t.numel() * t.element_size()) for t in self.recurrent_states.values())
        k_bytes = sum(int(t.numel() * t.element_size()) for t in self.k_caches.values())
        v_bytes = sum(int(t.numel() * t.element_size()) for t in self.v_caches.values())
        kv_bytes = k_bytes + v_bytes
        gdn_bytes = conv_bytes + rec_bytes
        return {
            "conv_states_bytes": conv_bytes,
            "recurrent_states_bytes": rec_bytes,
            "total_gdn_state_bytes": gdn_bytes,
            "k_caches_bytes": k_bytes,
            "v_caches_bytes": v_bytes,
            "kv_caches_bytes": kv_bytes,
            "total_state_bytes": gdn_bytes + kv_bytes,
        }


__all__ = [
    "DEFAULT_P2_MAX_SEQ",
    "MIN_P2_MAX_SEQ",
    "Qwen38RequestState",
    "Qwen38StateSpec",
]
