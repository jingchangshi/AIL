"""Qwen3.8-27B Gated DeltaNet (GDN) P1 CPU semantics, golden, state, and weights."""

from ail.models.qwen3_8_gdn.config import (
    QWEN3_8_27B_GDN_CONFIG,
    Qwen38GdnConfig,
    make_test_gdn_config,
)
from ail.models.qwen3_8_gdn.golden import (
    delta_rule_decode_step,
    delta_rule_prefill_chunked,
    gated_rmsnorm,
    gdn_block_decode_rollout,
    gdn_block_decode_step,
    gdn_block_prefill,
    qk_norm_and_gates,
    short_conv_decode_step,
    short_conv_prefill,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec
from ail.models.qwen3_8_gdn.weights import (
    QWEN3_8_27B_BF16_REPO,
    QWEN3_8_27B_BF16_REVISION,
    GdnLayerWeights,
    GdnWeightRangePlan,
    GdnWeightTensorSpec,
    expected_gdn_weight_specs,
    fetch_hf_layer_range_slice,
    inspect_hf_layer_range_plan,
    load_gdn_layer_weights,
    make_synthetic_gdn_weights,
)

__all__ = [
    "QWEN3_8_27B_GDN_CONFIG",
    "QWEN3_8_27B_BF16_REPO",
    "QWEN3_8_27B_BF16_REVISION",
    "GdnLayerWeights",
    "GdnRequestState",
    "GdnStateSpec",
    "GdnWeightRangePlan",
    "GdnWeightTensorSpec",
    "Qwen38GdnConfig",
    "delta_rule_decode_step",
    "delta_rule_prefill_chunked",
    "expected_gdn_weight_specs",
    "fetch_hf_layer_range_slice",
    "gated_rmsnorm",
    "gdn_block_decode_rollout",
    "gdn_block_decode_step",
    "gdn_block_prefill",
    "inspect_hf_layer_range_plan",
    "load_gdn_layer_weights",
    "make_synthetic_gdn_weights",
    "make_test_gdn_config",
    "qk_norm_and_gates",
    "short_conv_decode_step",
    "short_conv_prefill",
]
