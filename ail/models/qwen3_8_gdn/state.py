"""Single-request state contract for Qwen3.8 Gated DeltaNet prefill and decode."""

from __future__ import annotations

from dataclasses import dataclass, field
import torch

from ail.contracts.backend import BufferSpec
from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig


_TORCH_TO_AIL_DTYPE = {
    torch.float64: "fp64",
    torch.float32: "fp32",
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
}


@dataclass(frozen=True)
class GdnStateSpec:
    """Expected shapes and dtypes for a single request's GDN resident state."""

    conv_shape: tuple[int, int]
    recurrent_shape: tuple[int, int, int]
    conv_dtype: torch.dtype = torch.float32
    recurrent_dtype: torch.dtype = torch.float32

    @classmethod
    def from_config(
        cls,
        cfg: Qwen38GdnConfig,
        *,
        conv_dtype: torch.dtype = torch.float32,
        recurrent_dtype: torch.dtype = torch.float32,
    ) -> GdnStateSpec:
        if conv_dtype not in _TORCH_TO_AIL_DTYPE:
            raise ValueError(f"Unsupported conv_dtype: {conv_dtype!r}")
        if recurrent_dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"recurrent_dtype must be torch.float32 or torch.float64, got {recurrent_dtype!r}"
            )
        return cls(
            conv_shape=(cfg.conv_state_rows, cfg.qkv_width),
            recurrent_shape=(
                cfg.linear_num_value_heads,
                cfg.linear_key_head_dim,
                cfg.linear_value_head_dim,
            ),
            conv_dtype=conv_dtype,
            recurrent_dtype=recurrent_dtype,
        )

    def to_buffer_specs(self) -> dict[str, BufferSpec]:
        """Convert this logical state contract to backend-neutral BufferSpecs."""
        return {
            "conv_state": BufferSpec(
                shape=self.conv_shape,
                dtype=_TORCH_TO_AIL_DTYPE[self.conv_dtype],
                role="state",
                zero_init=True,
            ),
            "recurrent_state": BufferSpec(
                shape=self.recurrent_shape,
                dtype=_TORCH_TO_AIL_DTYPE[self.recurrent_dtype],
                role="state",
                zero_init=True,
            ),
        }


@dataclass
class GdnRequestState:
    """Isolated single-request GDN state (`conv_state` + `recurrent_state`).

    Invariants:
      - `conv_state` is time-major `[K - 1, qkv_width]` holding pre-conv, pre-SiLU rows.
      - `recurrent_state` is `[H, D_k, D_v]` (`[K, V]` orientation matching `S = S * exp(g) + k^T * delta`).
      - Any failed update marks `is_valid = False` and records `invalid_reason`; callers must
        reset or reallocate before reusing the slot.
    """

    spec: GdnStateSpec
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    slot_id: int = 0
    seq_pos: int = 0
    is_valid: bool = True
    invalid_reason: str | None = field(default=None)

    def __post_init__(self) -> None:
        if isinstance(self.slot_id, bool) or not isinstance(self.slot_id, int) or self.slot_id < 0:
            raise ValueError(f"slot_id must be a nonnegative int, got {self.slot_id!r}")
        if isinstance(self.seq_pos, bool) or not isinstance(self.seq_pos, int) or self.seq_pos < 0:
            raise ValueError(f"seq_pos must be a nonnegative int, got {self.seq_pos!r}")
        self.validate(require_valid=False)

    @classmethod
    def zeros(
        cls,
        cfg: Qwen38GdnConfig,
        *,
        slot_id: int = 0,
        conv_dtype: torch.dtype = torch.float32,
        recurrent_dtype: torch.dtype = torch.float32,
    ) -> GdnRequestState:
        spec = GdnStateSpec.from_config(
            cfg,
            conv_dtype=conv_dtype,
            recurrent_dtype=recurrent_dtype,
        )
        return cls(
            spec=spec,
            conv_state=torch.zeros(spec.conv_shape, dtype=spec.conv_dtype),
            recurrent_state=torch.zeros(spec.recurrent_shape, dtype=spec.recurrent_dtype),
            slot_id=slot_id,
            seq_pos=0,
            is_valid=True,
        )

    def validate(self, *, require_valid: bool = True) -> None:
        if require_valid and not self.is_valid:
            raise RuntimeError(
                f"GDN state for slot_id={self.slot_id} is invalidated: {self.invalid_reason or 'unknown'}"
            )
        if tuple(self.conv_state.shape) != self.spec.conv_shape:
            raise ValueError(
                f"conv_state shape {tuple(self.conv_state.shape)} != expected {self.spec.conv_shape}"
            )
        if self.conv_state.dtype != self.spec.conv_dtype:
            raise ValueError(
                f"conv_state dtype {self.conv_state.dtype} != expected {self.spec.conv_dtype}"
            )
        if tuple(self.recurrent_state.shape) != self.spec.recurrent_shape:
            raise ValueError(
                f"recurrent_state shape {tuple(self.recurrent_state.shape)} != expected {self.spec.recurrent_shape}"
            )
        if self.recurrent_state.dtype != self.spec.recurrent_dtype:
            raise ValueError(
                f"recurrent_state dtype {self.recurrent_state.dtype} != expected {self.spec.recurrent_dtype}"
            )

    def reset(self) -> None:
        """Zero both state buffers, reset sequence position, and restore slot validity."""
        self.conv_state.zero_()
        self.recurrent_state.zero_()
        self.seq_pos = 0
        self.is_valid = True
        self.invalid_reason = None

    def invalidate(self, reason: str) -> None:
        """Poison this request slot after a failed state update."""
        self.is_valid = False
        self.invalid_reason = str(reason)

    def clone(self, *, slot_id: int | None = None) -> GdnRequestState:
        """Return an independent deep copy (optionally bound to a new slot_id)."""
        return GdnRequestState(
            spec=self.spec,
            conv_state=self.conv_state.clone(),
            recurrent_state=self.recurrent_state.clone(),
            slot_id=self.slot_id if slot_id is None else slot_id,
            seq_pos=self.seq_pos,
            is_valid=self.is_valid,
            invalid_reason=self.invalid_reason,
        )
