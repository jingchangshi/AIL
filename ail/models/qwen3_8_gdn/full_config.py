"""Frozen full-model specification and numerical thresholds for Qwen3.8-27B (P2.0-R0)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ail.models.qwen3_8_gdn.config import QWEN3_8_27B_GDN_CONFIG, Qwen38GdnConfig


def _check_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _check_positive_float(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")


def _check_non_negative_float(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


@dataclass(frozen=True)
class Qwen38FullConfig:
    """Verified full-model configuration for Qwen/Qwen3.8-27B text inference."""

    name: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    partial_rotary_factor: float
    rope_theta: float
    rms_norm_eps: float
    vocab_size: int
    max_position_embeddings: int
    tie_word_embeddings: bool
    attention_bias: bool
    attn_output_gate: bool
    zero_centered_rmsnorm: bool
    hidden_act: str
    dtype: str
    mamba_ssm_dtype: str
    full_attention_interval: int
    eos_token_ids: tuple[int, ...]
    bos_token_id: int | None
    pad_token_id: int
    gdn_config: Qwen38GdnConfig

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        _check_positive_int("hidden_size", self.hidden_size)
        _check_positive_int("intermediate_size", self.intermediate_size)
        _check_positive_int("num_hidden_layers", self.num_hidden_layers)
        _check_positive_int("num_attention_heads", self.num_attention_heads)
        _check_positive_int("num_key_value_heads", self.num_key_value_heads)
        _check_positive_int("head_dim", self.head_dim)
        _check_positive_int("vocab_size", self.vocab_size)
        _check_positive_int("max_position_embeddings", self.max_position_embeddings)
        _check_positive_int("full_attention_interval", self.full_attention_interval)
        _check_positive_float("partial_rotary_factor", self.partial_rotary_factor)
        _check_positive_float("rope_theta", self.rope_theta)
        _check_positive_float("rms_norm_eps", self.rms_norm_eps)

        if self.partial_rotary_factor > 1.0:
            raise ValueError(
                f"partial_rotary_factor must be in (0, 1], got {self.partial_rotary_factor}"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"len(layer_types) ({len(self.layer_types)}) != num_hidden_layers ({self.num_hidden_layers})"
            )
        valid_layer_types = ("linear_attention", "full_attention")
        for idx, ltype in enumerate(self.layer_types):
            if ltype not in valid_layer_types:
                raise ValueError(f"layer_types[{idx}]={ltype!r} not in {valid_layer_types}")
        if self.gdn_config.hidden_size != self.hidden_size:
            raise ValueError(
                f"gdn_config.hidden_size ({self.gdn_config.hidden_size}) != hidden_size ({self.hidden_size})"
            )
        if self.hidden_act != "silu":
            raise ValueError(f"Expected hidden_act='silu', got {self.hidden_act!r}")
        if not self.eos_token_ids:
            raise ValueError("eos_token_ids must be non-empty")
        rot = int(round(self.head_dim * self.partial_rotary_factor))
        if rot <= 0 or rot % 2 != 0:
            raise ValueError(f"rotary_dim must be a positive even integer, got {rot}")

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def gqa_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def q_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def q_gate_width(self) -> int:
        return self.q_width * (2 if self.attn_output_gate else 1)

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def linear_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == "linear_attention")

    @property
    def full_attention_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == "full_attention")

    @property
    def num_linear_layers(self) -> int:
        return len(self.linear_layer_indices)

    @property
    def num_full_attention_layers(self) -> int:
        return len(self.full_attention_layer_indices)

    @classmethod
    def from_hf_config_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        eos_token_ids: tuple[int, ...] = (248046, 248044),
        name: str = "Qwen3.8-27B",
    ) -> Qwen38FullConfig:
        """Build and validate Qwen38FullConfig from a HuggingFace config.json dictionary."""
        text_cfg = raw.get("text_config", raw)
        rope_params = text_cfg.get("rope_parameters", {})
        gdn_cfg = Qwen38GdnConfig(
            name=name,
            hidden_size=int(text_cfg["hidden_size"]),
            linear_num_value_heads=int(text_cfg["linear_num_value_heads"]),
            linear_num_key_heads=int(text_cfg["linear_num_key_heads"]),
            linear_key_head_dim=int(text_cfg["linear_key_head_dim"]),
            linear_value_head_dim=int(text_cfg["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(text_cfg["linear_conv_kernel_dim"]),
            rms_norm_eps=float(text_cfg["rms_norm_eps"]),
            chunk_size=64,
        )
        pad_id = text_cfg.get("pad_token_id")
        bos_id = text_cfg.get("bos_token_id")
        if pad_id is None:
            pad_id = int(text_cfg.get("eos_token_id", 248044))
        return cls(
            name=name,
            hidden_size=int(text_cfg["hidden_size"]),
            intermediate_size=int(text_cfg["intermediate_size"]),
            num_hidden_layers=int(text_cfg["num_hidden_layers"]),
            layer_types=tuple(str(x) for x in text_cfg["layer_types"]),
            num_attention_heads=int(text_cfg["num_attention_heads"]),
            num_key_value_heads=int(text_cfg["num_key_value_heads"]),
            head_dim=int(text_cfg["head_dim"]),
            partial_rotary_factor=float(
                rope_params.get("partial_rotary_factor", text_cfg["partial_rotary_factor"])
            ),
            rope_theta=float(rope_params.get("rope_theta", 10_000_000.0)),
            rms_norm_eps=float(text_cfg["rms_norm_eps"]),
            vocab_size=int(text_cfg["vocab_size"]),
            max_position_embeddings=int(text_cfg["max_position_embeddings"]),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", text_cfg["tie_word_embeddings"])),
            attention_bias=bool(text_cfg["attention_bias"]),
            attn_output_gate=bool(text_cfg["attn_output_gate"]),
            zero_centered_rmsnorm=True,
            hidden_act=str(text_cfg["hidden_act"]),
            dtype=str(text_cfg["dtype"]),
            mamba_ssm_dtype=str(text_cfg.get("mamba_ssm_dtype", "float32")),
            full_attention_interval=int(text_cfg["full_attention_interval"]),
            eos_token_ids=eos_token_ids,
            bos_token_id=None if bos_id is None else int(bos_id),
            pad_token_id=int(pad_id),
            gdn_config=gdn_cfg,
        )


QWEN3_8_27B_LAYER_TYPES: tuple[str, ...] = (
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
) * 16

QWEN3_8_27B_FULL_CONFIG = Qwen38FullConfig(
    name="Qwen3.8-27B",
    hidden_size=5120,
    intermediate_size=17408,
    num_hidden_layers=64,
    layer_types=QWEN3_8_27B_LAYER_TYPES,
    num_attention_heads=24,
    num_key_value_heads=4,
    head_dim=256,
    partial_rotary_factor=0.25,
    rope_theta=10_000_000.0,
    rms_norm_eps=1e-6,
    vocab_size=248320,
    max_position_embeddings=262144,
    tie_word_embeddings=False,
    attention_bias=False,
    attn_output_gate=True,
    zero_centered_rmsnorm=True,
    hidden_act="silu",
    dtype="bfloat16",
    mamba_ssm_dtype="float32",
    full_attention_interval=4,
    eos_token_ids=(248046, 248044),
    bos_token_id=248044,
    pad_token_id=248044,
    gdn_config=QWEN3_8_27B_GDN_CONFIG,
)


@dataclass(frozen=True)
class P2NumericalThresholds:
    """Frozen P2 numerical acceptance thresholds derived from docs/P1_review.md."""

    rtol: float = 3e-2
    atol: float = 3e-2
    prefill_max_rel_l2: float = 3e-2
    prefill_min_cos: float = 0.995
    core_prefill_min_cos: float = 0.998
    decode_step_max_rel_l2: float = 2e-2
    decode_step_min_cos: float = 0.999
    multi_step_max_rel_l2: float = 3e-2
    multi_step_min_cos: float = 0.995
    max_nan_count: int = 0
    max_inf_count: int = 0
    max_mismatch_ratio: float = 0.0
    real_bf16_max_mismatch_ratio: float = 1e-3

    # Full-model logits & token-selection criteria (frozen in P2.0-R0 before NPU runs).
    logits_rtol: float = 3e-2
    logits_atol: float = 3e-2
    logits_max_rel_l2: float = 3e-2
    logits_min_cos: float = 0.995
    logits_top_k: int = 5
    logits_min_top_k_overlap: float = 0.8
    logits_low_margin_threshold: float = 5e-2
    logits_require_argmax_match: bool = True

    def __post_init__(self) -> None:
        _check_non_negative_float("rtol", self.rtol)
        _check_non_negative_float("atol", self.atol)
        _check_positive_float("prefill_max_rel_l2", self.prefill_max_rel_l2)
        _check_positive_float("decode_step_max_rel_l2", self.decode_step_max_rel_l2)
        _check_positive_float("multi_step_max_rel_l2", self.multi_step_max_rel_l2)
        _check_positive_float("logits_max_rel_l2", self.logits_max_rel_l2)
        _check_positive_int("logits_top_k", self.logits_top_k)
        _check_non_negative_float("logits_low_margin_threshold", self.logits_low_margin_threshold)
        if not (0.0 < self.prefill_min_cos <= 1.0):
            raise ValueError("prefill_min_cos must be in (0, 1]")
        if not (0.0 < self.core_prefill_min_cos <= 1.0):
            raise ValueError("core_prefill_min_cos must be in (0, 1]")
        if not (0.0 < self.decode_step_min_cos <= 1.0):
            raise ValueError("decode_step_min_cos must be in (0, 1]")
        if not (0.0 < self.logits_min_cos <= 1.0):
            raise ValueError("logits_min_cos must be in (0, 1]")
        if not (0.0 <= self.logits_min_top_k_overlap <= 1.0):
            raise ValueError("logits_min_top_k_overlap must be in [0, 1]")
        if (
            isinstance(self.max_mismatch_ratio, bool)
            or not isinstance(self.max_mismatch_ratio, (int, float))
            or not (0.0 <= float(self.max_mismatch_ratio) <= 1.0)
        ):
            raise ValueError("max_mismatch_ratio must be in [0, 1]")
        if (
            isinstance(self.real_bf16_max_mismatch_ratio, bool)
            or not isinstance(self.real_bf16_max_mismatch_ratio, (int, float))
            or not (0.0 <= float(self.real_bf16_max_mismatch_ratio) <= 1.0)
        ):
            raise ValueError("real_bf16_max_mismatch_ratio must be in [0, 1]")


FROZEN_P2_THRESHOLDS = P2NumericalThresholds()


def make_test_full_config(
    *,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    layer_types: tuple[str, ...] = (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ),
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 16,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 10_000_000.0,
    vocab_size: int = 256,
    linear_num_value_heads: int = 6,
    linear_num_key_heads: int = 2,
    linear_key_head_dim: int = 16,
    linear_value_head_dim: int = 16,
    linear_conv_kernel_dim: int = 4,
    chunk_size: int = 16,
    rms_norm_eps: float = 1e-6,
    zero_centered_rmsnorm: bool = True,
    attn_output_gate: bool = True,
) -> Qwen38FullConfig:
    """Create a deterministic reduced Qwen38FullConfig preserving Qwen3.8 invariants."""
    gdn_cfg = Qwen38GdnConfig(
        name="Qwen3.8-Full-Test",
        hidden_size=hidden_size,
        linear_num_value_heads=linear_num_value_heads,
        linear_num_key_heads=linear_num_key_heads,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_conv_kernel_dim=linear_conv_kernel_dim,
        rms_norm_eps=rms_norm_eps,
        chunk_size=chunk_size,
    )
    return Qwen38FullConfig(
        name="Qwen3.8-Full-Test",
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        vocab_size=vocab_size,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        attention_bias=False,
        attn_output_gate=attn_output_gate,
        zero_centered_rmsnorm=zero_centered_rmsnorm,
        hidden_act="silu",
        dtype="bfloat16",
        mamba_ssm_dtype="float32",
        full_attention_interval=4,
        eos_token_ids=(248046, 248044),
        bos_token_id=248044,
        pad_token_id=248044,
        gdn_config=gdn_cfg,
    )


__all__ = [
    "FROZEN_P2_THRESHOLDS",
    "P2NumericalThresholds",
    "QWEN3_8_27B_FULL_CONFIG",
    "QWEN3_8_27B_LAYER_TYPES",
    "Qwen38FullConfig",
    "make_test_full_config",
]
