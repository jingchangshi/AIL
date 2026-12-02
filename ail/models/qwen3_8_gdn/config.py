"""Configuration and geometry contracts for Qwen3.8-27B Gated DeltaNet (GDN) layers."""

from __future__ import annotations

from dataclasses import dataclass


def _check_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


@dataclass(frozen=True)
class Qwen38GdnConfig:
    """Geometry and numerical constants for a Qwen3.8 GDN linear-attention block."""

    name: str
    hidden_size: int
    linear_num_value_heads: int
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    rms_norm_eps: float = 1e-6
    chunk_size: int = 64

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        _check_positive_int("hidden_size", self.hidden_size)
        _check_positive_int("linear_num_value_heads", self.linear_num_value_heads)
        _check_positive_int("linear_num_key_heads", self.linear_num_key_heads)
        _check_positive_int("linear_key_head_dim", self.linear_key_head_dim)
        _check_positive_int("linear_value_head_dim", self.linear_value_head_dim)
        _check_positive_int("linear_conv_kernel_dim", self.linear_conv_kernel_dim)
        _check_positive_int("chunk_size", self.chunk_size)
        if self.linear_conv_kernel_dim < 2:
            raise ValueError(
                f"linear_conv_kernel_dim must be >= 2 for stateful conv, got {self.linear_conv_kernel_dim}"
            )
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError(
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be divisible by "
                f"linear_num_key_heads ({self.linear_num_key_heads})"
            )
        if isinstance(self.rms_norm_eps, bool) or not isinstance(self.rms_norm_eps, (int, float)) or self.rms_norm_eps <= 0:
            raise ValueError(f"rms_norm_eps must be > 0, got {self.rms_norm_eps!r}")

    @property
    def head_groups(self) -> int:
        """Number of value heads sharing each Q/K head."""
        return self.linear_num_value_heads // self.linear_num_key_heads

    @property
    def key_width(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def value_width(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def qkv_width(self) -> int:
        """Total channels entering causal short_conv (q, k at key_width; v at value_width)."""
        return 2 * self.key_width + self.value_width

    @property
    def conv_state_rows(self) -> int:
        """Number of pre-convolution history rows retained across tokens (`K - 1`)."""
        return self.linear_conv_kernel_dim - 1


QWEN3_8_27B_GDN_CONFIG = Qwen38GdnConfig(
    name="Qwen3.8-27B",
    hidden_size=5120,
    linear_num_value_heads=48,
    linear_num_key_heads=16,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    rms_norm_eps=1e-6,
    chunk_size=64,
)


def make_test_gdn_config(
    *,
    hidden_size: int = 64,
    num_value_heads: int = 6,
    num_key_heads: int = 2,
    key_head_dim: int = 16,
    value_head_dim: int = 16,
    conv_kernel_dim: int = 4,
    chunk_size: int = 16,
    rms_norm_eps: float = 1e-6,
) -> Qwen38GdnConfig:
    """Create a reduced deterministic GDN config preserving Qwen3.8 invariants."""
    return Qwen38GdnConfig(
        name="Qwen3.8-GDN-Test",
        hidden_size=hidden_size,
        linear_num_value_heads=num_value_heads,
        linear_num_key_heads=num_key_heads,
        linear_key_head_dim=key_head_dim,
        linear_value_head_dim=value_head_dim,
        linear_conv_kernel_dim=conv_kernel_dim,
        rms_norm_eps=rms_norm_eps,
        chunk_size=chunk_size,
    )
