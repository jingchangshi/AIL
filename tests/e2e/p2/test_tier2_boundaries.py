"""Tier 2: Boundary, Edge & Negative Cases (57 opaque-box tests across F1..F11)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
from types import SimpleNamespace
from typing import Any
import urllib.request

import pytest
import torch

from ail.backends.pypto.attn_runner import (
    alloc_attn_weight_handles,
    free_attn_weight_handles,
)
from ail.backends.pypto.p2_contracts import (
    MAX_REGISTERED_CALLABLE_IDS,
    CallableBudgetEntry,
    CallableBudgetLedger,
    SharedActivationWorkspaceSpec,
    compute_hbm_residency_budget,
)
from ail.contracts import BufferSpec, DeviceBackend
from ail.contracts.errors import BackendError, InvalidBufferHandleError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import (
    QWEN3_8_27B_FULL_CONFIG,
    P2NumericalThresholds,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import (
    apply_partial_rope,
    eval_logits_metrics,
    eval_tensor_metrics,
    full_attn_decode_step,
    full_attn_prefill,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
    qwen3_8_forward_decode_step,
    qwen3_8_forward_prefill,
    qwen3_rms_norm,
    swiglu_mlp,
)
from ail.models.qwen3_8_gdn.full_state import (
    MIN_P2_MAX_SEQ,
    Qwen38RequestState,
    Qwen38StateSpec,
)
from ail.models.qwen3_8_gdn.full_weights import (
    SPLIT_SHARD_LAYERS,
    DecoderLayerNormWeights,
    GdnDecoderLayerWeights,
    MlpLayerWeights,
    check_disk_space_preflight,
    expected_group_tensor_specs,
    fetch_hf_group_range_slice,
    inspect_hf_group_range_plan,
    make_synthetic_full_attn_weights,
    make_synthetic_mlp_weights,
    plan_range_from_headers,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IM_START_TOKEN_ID,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    Qwen38Tokenizer,
    qwen2_pretokenize,
)
from ail.models.qwen3_8_gdn.weights import (
    load_gdn_layer_weights,
    make_synthetic_gdn_weights,
    validate_gdn_layer_weights,
)

from .conftest import (
    alloc_kv_cache_pair,
    assert_p2_tensor_close,
    build_in_memory_safetensors_shard,
    make_mock_hf_http_get,
    require_p2_symbol,
    resolve_cached_layer0_gdn_path,
    resolve_full_weights_dir,
    resolve_survey_2_dir,
    to_torch_tensor,
)


def _seed_bf16(shape: tuple[int, ...], *, seed: int, scale: float = 0.25) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)


# ===========================================================================
# F1: Config & Threshold Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f1_01_invalid_gqa_layer_types_and_hidden_act_rejected() -> None:
    with pytest.raises(ValueError, match="num_attention_heads"):
        make_test_full_config(num_attention_heads=5, num_key_value_heads=2)
    with pytest.raises(ValueError, match="layer_types"):
        make_test_full_config(layer_types=("bad_layer",))  # type: ignore[arg-type]

    bad_act_dict = {
        "tie_word_embeddings": False,
        "text_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-6,
            "vocab_size": 256,
            "max_position_embeddings": 1024,
            "tie_word_embeddings": False,
            "attention_bias": False,
            "attn_output_gate": True,
            "hidden_act": "gelu",
            "dtype": "bfloat16",
            "full_attention_interval": 4,
            "linear_num_value_heads": 6,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
        },
    }
    with pytest.raises(ValueError, match="silu"):
        Qwen38FullConfig.from_hf_config_dict(bad_act_dict)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f1_02_low_margin_top5_swap_vs_high_margin_flip() -> None:
    # Low-margin swap within top-5 passes with low_margin=True.
    g_low = torch.tensor([[10.01, 10.00, 7.0, 5.0, 3.0, 0.0]], dtype=torch.float32)
    a_low = torch.tensor([[10.00, 10.01, 7.0, 5.0, 3.0, 0.0]], dtype=torch.float32)
    m_low = eval_logits_metrics(a_low, g_low)
    assert m_low["low_margin"] is True
    assert m_low["argmax_match"] is False
    assert m_low["passed"] is True

    # High-margin (margin=2.0 >= 5e-2) argmax flip must fail.
    g_high = torch.tensor([[10.0, 8.0, 5.0, 2.0, 1.0, 0.0]], dtype=torch.float32)
    a_high = torch.tensor([[8.0, 10.0, 5.0, 2.0, 1.0, 0.0]], dtype=torch.float32)
    m_high = eval_logits_metrics(a_high, g_high)
    assert m_high["low_margin"] is False
    assert m_high["argmax_match"] is False
    assert m_high["passed"] is False


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f1_03_low_margin_swap_outside_top5_still_fails() -> None:
    gold = torch.tensor([[10.01, 10.00, 7.0, 6.0, 5.0, 1.0, 0.0]], dtype=torch.float32)
    # Rank-5 (index 5) promoted above top-1 -> outside golden top-5!
    actual = torch.tensor([[10.00, 9.99, 7.0, 6.0, 5.0, 10.02, 0.0]], dtype=torch.float32)
    metrics = eval_logits_metrics(actual, gold)
    assert metrics["low_margin"] is True
    assert metrics["passed"] is False


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f1_04_nan_and_inf_fail_immediately() -> None:
    gold = torch.tensor([[10.0, 8.0, 5.0, 2.0, 1.0, 0.0]], dtype=torch.float32)
    bad_nan = gold.clone()
    bad_nan[0, 3] = float("nan")
    m_nan = eval_logits_metrics(bad_nan, gold)
    assert m_nan["nan_inf_count"] == 1
    assert m_nan["passed"] is False

    bad_inf = gold.clone()
    bad_inf[0, 1] = float("inf")
    tm_inf = eval_tensor_metrics(bad_inf, gold)
    assert tm_inf["nan_inf_count"] == 1
    assert tm_inf["passed"] is False


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f1_05_invalid_thresholds_and_shape_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="prefill_min_cos"):
        P2NumericalThresholds(prefill_min_cos=1.5)
    with pytest.raises(ValueError, match="rtol"):
        P2NumericalThresholds(rtol=-1.0)
    with pytest.raises(ValueError, match="logits_top_k"):
        P2NumericalThresholds(logits_top_k=True)  # type: ignore[arg-type]

    a = torch.zeros((4, 8), dtype=torch.bfloat16)
    b = torch.zeros((4, 9), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Shape mismatch"):
        eval_tensor_metrics(a, b)


# ===========================================================================
# F2: Zero-Centered vs 1-Centered RMSNorm Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f2_01_zero_centered_vs_one_centered_rmsnorm_separation() -> None:
    x = _seed_bf16((16, 64), seed=1201, scale=0.8)
    w = _seed_bf16((64,), seed=1202, scale=0.05)
    y_zero = qwen3_rms_norm(x, w, 1e-6, zero_centered=True)
    y_one = qwen3_rms_norm(x, w, 1e-6, zero_centered=False)
    diff_rel = float(((y_zero.float() - y_one.float()).norm() / y_zero.float().norm()).item())
    assert diff_rel > 0.5


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f2_02_non_aligned_t_rmsnorm_and_invalid_eps_or_weight() -> None:
    w = _seed_bf16((64,), seed=1203, scale=0.05)
    for t in (1, 17, 19):
        x = _seed_bf16((t, 64), seed=1210 + t, scale=0.5)
        y = qwen3_rms_norm(x, w, 1e-6, zero_centered=True)
        assert y.shape == (t, 64)
        assert torch.isfinite(y).all()

    with pytest.raises(ValueError, match="eps"):
        qwen3_rms_norm(torch.ones((4, 64), dtype=torch.bfloat16), w, 0.0)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        qwen3_rms_norm(torch.ones((4, 63), dtype=torch.bfloat16), w, 1e-6)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t2_f2_03_non_aligned_zero_centered_rmsnorm_npu(p2_npu_backend: DeviceBackend) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = runner_cls(p2_npu_backend, cfg)
    w = _seed_bf16((cfg.hidden_size,), seed=1220, scale=0.05)

    try:
        for t in (1, 17, 19):
            x = _seed_bf16((t, cfg.hidden_size), seed=1220 + t, scale=0.4)
            golden = qwen3_rms_norm(x, w, cfg.rms_norm_eps, zero_centered=True)
            actual = runner.rmsnorm_zero_centered(x, w)
            assert_p2_tensor_close(
                actual,
                golden,
                mode="decode" if t == 1 else "prefill",
                label=f"T2-F2-03 T={t}",
            )
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t2_f2_04_mlp_norm_runner_rejects_non_bf16_or_wrong_width_rmsnorm(
    p2_npu_backend: DeviceBackend,
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = runner_cls(p2_npu_backend, cfg)
    w_ok = _seed_bf16((cfg.hidden_size,), seed=1230, scale=0.05)

    try:
        with pytest.raises(UnsupportedShapeError):
            runner.rmsnorm_zero_centered(torch.ones((4, cfg.hidden_size), dtype=torch.float32), w_ok)
        with pytest.raises(UnsupportedShapeError):
            runner.rmsnorm_zero_centered(torch.ones((4, cfg.hidden_size - 1), dtype=torch.bfloat16), w_ok)
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t2_f2_05_extreme_small_magnitude_rmsnorm_stability(p2_npu_backend: DeviceBackend) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = runner_cls(p2_npu_backend, cfg)
    w = _seed_bf16((cfg.hidden_size,), seed=1240, scale=0.05)
    x = _seed_bf16((16, cfg.hidden_size), seed=1241, scale=1e-4)

    golden = qwen3_rms_norm(x, w, cfg.rms_norm_eps, zero_centered=True)
    assert torch.isfinite(golden).all()
    try:
        actual = runner.rmsnorm_zero_centered(x, w)
        assert_p2_tensor_close(actual, golden, mode="prefill", label="T2-F2-05 small magnitude")
    finally:
        runner.close()


# ===========================================================================
# F3: Partial RoPE Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f3_01_partial_rope_pos_offset_invariance() -> None:
    x = _seed_bf16((8, 4, 256), seed=1301, scale=0.5)
    y0 = apply_partial_rope(x, torch.arange(0, 8, dtype=torch.long), rotary_dim=64, theta=10_000_000.0)
    y1024 = apply_partial_rope(x, torch.arange(1024, 1032, dtype=torch.long), rotary_dim=64, theta=10_000_000.0)
    assert torch.equal(y0[..., 64:], x[..., 64:])
    assert torch.equal(y1024[..., 64:], x[..., 64:])
    assert not torch.equal(y0[..., :64], y1024[..., :64])


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f3_02_partial_rope_invalid_rotary_dim_ndim_positions_rejected() -> None:
    x = torch.ones((4, 2, 128), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.long)
    with pytest.raises(ValueError, match="rotary_dim"):
        apply_partial_rope(x, pos, rotary_dim=63)
    with pytest.raises(ValueError, match="3D"):
        apply_partial_rope(torch.ones((4, 128), dtype=torch.bfloat16), pos, rotary_dim=64)
    with pytest.raises(ValueError, match="positions length"):
        apply_partial_rope(x, torch.arange(3, dtype=torch.long), rotary_dim=64)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t2_f3_03_non_aligned_prefill_at_pos_offset_gt_zero(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=1305)
    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)

    kc_base = _seed_bf16((160, cfg.num_key_value_heads, cfg.head_dim), seed=1306, scale=0.2)
    vc_base = _seed_bf16((160, cfg.num_key_value_heads, cfg.head_dim), seed=1307, scale=0.2)
    kc_base[19:] = 0
    vc_base[19:] = 0

    try:
        for t in (17, 19):
            p2_npu_backend.copy_h2d(k_buf, kc_base.contiguous())
            p2_npu_backend.copy_h2d(v_buf, vc_base.contiguous())
            x = _seed_bf16((t, cfg.hidden_size), seed=1310 + t, scale=0.25)
            g_out, _, _ = full_attn_prefill(
                x, weights, cfg, kc_base.clone(), vc_base.clone(), seq_pos=19, compute_dtype=torch.float32
            )
            a_out = to_torch_tensor(
                runner.forward_prefill(x, weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=19)
            )
            assert_p2_tensor_close(a_out, g_out, mode="prefill", label=f"T2-F3-03 T={t} pos=19")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t2_f3_04_decode_at_seq_pos_0_vs_159_boundary(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=1320)
    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)

    try:
        for seq_pos in (0, 159):
            x_t = _seed_bf16((1, cfg.hidden_size), seed=1330 + seq_pos, scale=0.25)
            kc = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc = torch.zeros_like(kc)
            if seq_pos > 0:
                kc[:seq_pos] = _seed_bf16((seq_pos, cfg.num_key_value_heads, cfg.head_dim), seed=1340, scale=0.2)
                vc[:seq_pos] = _seed_bf16((seq_pos, cfg.num_key_value_heads, cfg.head_dim), seed=1341, scale=0.2)
            p2_npu_backend.copy_h2d(k_buf, kc.contiguous())
            p2_npu_backend.copy_h2d(v_buf, vc.contiguous())
            g_out, _, _ = full_attn_decode_step(
                x_t, weights, cfg, kc.clone(), vc.clone(), seq_pos=seq_pos, compute_dtype=torch.float32
            )
            a_out = to_torch_tensor(
                runner.forward_decode_step(
                    x_t, weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=seq_pos
                )
            )
            assert_p2_tensor_close(a_out, g_out, mode="decode", label=f"T2-F3-04 seq_pos={seq_pos}")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f3_05_half_split_vs_interleaved_pair_rope_discrimination() -> None:
    # Construct vector with [0:32]=1, [32:64]=0 so half-split vs adjacent-pair differ distinctly.
    x = torch.zeros((1, 1, 256), dtype=torch.float32)
    x[..., :32] = 1.0
    pos = torch.tensor([17], dtype=torch.long)
    y_half = apply_partial_rope(x, pos, rotary_dim=64, theta=10_000_000.0)

    # Adjacent-pair RoPE reference would rotate (x[0], x[1]) together; half-split rotates (x[0], x[32]).
    inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    angles = 17.0 * inv_freq
    # Under half-split: y[32] == +sin(angles[0]) * 1.0, whereas adjacent-pair leaves y[32] == 0 if [32:64]=0!
    assert abs(float(y_half[0, 0, 32]) - float(torch.sin(angles[0]))) < 1e-6
    assert abs(float(y_half[0, 0, 32])) > 1e-3


# ===========================================================================
# F4: Gated Full Attention Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t2_f4_01_non_aligned_full_attn_prefill_lengths(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=1401)
    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=256)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 256)

    try:
        for t in (1, 17, 19, 130):
            p2_npu_backend.reset_buffer(k_buf, 0.0)
            p2_npu_backend.reset_buffer(v_buf, 0.0)
            x = _seed_bf16((t, cfg.hidden_size), seed=1410 + t, scale=0.25)
            kc = torch.zeros((256, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc = torch.zeros_like(kc)
            g_out, _, _ = full_attn_prefill(x, weights, cfg, kc.clone(), vc.clone(), seq_pos=0, compute_dtype=torch.float32)
            a_out = to_torch_tensor(
                runner.forward_prefill(x, weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=0)
            )
            assert_p2_tensor_close(a_out, g_out, mode="prefill", label=f"T2-F4-01 T={t}")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t2_f4_02_nonzero_initial_kv_cache_and_pos_offset_preserves_prefix(
    p2_npu_backend: DeviceBackend,
) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=1420)
    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)

    kc_init = _seed_bf16((160, cfg.num_key_value_heads, cfg.head_dim), seed=1421, scale=0.2)
    vc_init = _seed_bf16((160, cfg.num_key_value_heads, cfg.head_dim), seed=1422, scale=0.2)
    kc_init[17:] = 0
    vc_init[17:] = 0
    x = _seed_bf16((19, cfg.hidden_size), seed=1423, scale=0.25)

    g_out, g_k, g_v = full_attn_prefill(
        x, weights, cfg, kc_init.clone(), vc_init.clone(), seq_pos=17, compute_dtype=torch.float32
    )
    assert torch.equal(g_k[:17], kc_init[:17])
    assert torch.equal(g_v[:17], vc_init[:17])

    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160, k_init=kc_init, v_init=vc_init)
    try:
        a_out = to_torch_tensor(
            runner.forward_prefill(x, weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=17)
        )
        assert_p2_tensor_close(a_out, g_out, mode="prefill", label="T2-F4-02 nonzero KV")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t2_f4_03_full_attn_rejects_kv_overflow_and_shape_dtype_mismatch(
    p2_npu_backend: DeviceBackend,
) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=1430)
    kc = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)

    with pytest.raises(ValueError, match="overflow"):
        full_attn_prefill(_seed_bf16((10, cfg.hidden_size), seed=1431), weights, cfg, kc, vc, seq_pos=155)
    with pytest.raises(ValueError, match="incompatible"):
        full_attn_prefill(
            _seed_bf16((4, cfg.hidden_size), seed=1432),
            weights,
            cfg,
            torch.zeros((160, 2, cfg.head_dim), dtype=torch.bfloat16),
            torch.zeros((160, 2, cfg.head_dim), dtype=torch.bfloat16),
        )

    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)
    try:
        with pytest.raises((ValueError, UnsupportedShapeError)):
            runner.forward_prefill(
                torch.zeros((0, cfg.hidden_size), dtype=torch.bfloat16),
                weights=w_h,
                k_cache=k_buf,
                v_cache=v_buf,
                seq_pos=0,
            )
        with pytest.raises((ValueError, UnsupportedShapeError)):
            runner.forward_prefill(
                torch.zeros((4, cfg.hidden_size), dtype=torch.float32),
                weights=w_h,
                k_cache=k_buf,
                v_cache=v_buf,
                seq_pos=0,
            )
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f4_04_future_token_causal_masking_isolation() -> None:
    cfg = make_test_full_config()
    weights = make_synthetic_full_attn_weights(cfg, seed=1440)
    x1 = _seed_bf16((12, cfg.hidden_size), seed=1441, scale=0.4)
    x2 = x1.clone()
    x2[-1] = _seed_bf16((cfg.hidden_size,), seed=1442, scale=2.0)

    kc = torch.zeros((64, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    y1, _, _ = full_attn_prefill(x1, weights, cfg, kc, vc, seq_pos=0, compute_dtype=torch.float64)
    y2, _, _ = full_attn_prefill(x2, weights, cfg, kc, vc, seq_pos=0, compute_dtype=torch.float64)
    assert float((y1[:-1] - y2[:-1]).abs().max().item()) == 0.0
    assert not torch.equal(y1[-1], y2[-1])


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t2_f4_05_large_logit_scale_softmax_stability(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    base_w = make_synthetic_full_attn_weights(cfg, seed=1450)
    from ail.models.qwen3_8_gdn.full_weights import FullAttnLayerWeights

    scaled_w = FullAttnLayerWeights(
        q_proj=(base_w.q_proj.float() * 5.0).to(torch.bfloat16),
        k_proj=(base_w.k_proj.float() * 5.0).to(torch.bfloat16),
        v_proj=base_w.v_proj,
        o_proj=base_w.o_proj,
        q_norm=base_w.q_norm,
        k_norm=base_w.k_norm,
    )
    x = _seed_bf16((16, cfg.hidden_size), seed=1451, scale=0.5)
    kc = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    g_out, _, _ = full_attn_prefill(x, scaled_w, cfg, kc.clone(), vc.clone(), seq_pos=0, compute_dtype=torch.float32)
    assert torch.isfinite(g_out).all()

    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, scaled_w, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)
    try:
        a_out = to_torch_tensor(
            runner.forward_prefill(x, weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=0)
        )
        assert_p2_tensor_close(a_out, g_out, mode="prefill", label="T2-F4-05 large logit softmax")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t2_f4_06_attn_runner_rejects_freed_buffer_handle(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=1460)
    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)

    freed_kv = p2_npu_backend.alloc_buffer(
        BufferSpec((160, cfg.num_key_value_heads, cfg.head_dim), "bf16", "state", zero_init=True)
    )
    valid_kv = p2_npu_backend.alloc_buffer(
        BufferSpec((160, cfg.num_key_value_heads, cfg.head_dim), "bf16", "state", zero_init=True)
    )
    p2_npu_backend.free_buffer(freed_kv)
    x = _seed_bf16((4, cfg.hidden_size), seed=1461, scale=0.25)

    try:
        with pytest.raises((InvalidBufferHandleError, BackendError)):
            runner.forward_prefill(x, weights=w_h, k_cache=freed_kv, v_cache=valid_kv, seq_pos=0)
    finally:
        p2_npu_backend.free_buffer(valid_kv)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


# ===========================================================================
# F5: SwiGLU MLP & Residual Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t2_f5_01_non_aligned_swiglu_mlp_npu(p2_npu_backend: DeviceBackend) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    w = make_synthetic_mlp_weights(cfg, seed=1501)
    runner = runner_cls(p2_npu_backend, cfg)

    try:
        for t in (1, 17, 19, 130):
            x = _seed_bf16((t, cfg.hidden_size), seed=1510 + t, scale=0.25)
            golden = swiglu_mlp(x, w, compute_dtype=torch.float32)
            actual = runner.swiglu_mlp(x, w)
            assert_p2_tensor_close(
                actual,
                golden,
                mode="decode" if t == 1 else "prefill",
                label=f"T2-F5-01 T={t}",
            )
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f5_02_silu_negative_saturation_regime() -> None:
    cfg = make_test_full_config(hidden_size=32, intermediate_size=64)
    w = MlpLayerWeights(
        gate_proj=torch.ones((64, 32), dtype=torch.bfloat16),
        up_proj=torch.ones((64, 32), dtype=torch.bfloat16),
        down_proj=torch.ones((32, 64), dtype=torch.bfloat16),
    )
    x = torch.full((4, 32), -2.0, dtype=torch.bfloat16)  # gate_proj(x) == -64.0 -> silu(-64) ~ 0
    out = swiglu_mlp(x, w, compute_dtype=torch.float32)
    assert torch.isfinite(out).all()
    assert float(out.abs().max().item()) < 1e-6


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t2_f5_03_mlp_runner_rejects_empty_wrong_dim_or_fp32_weight(
    p2_npu_backend: DeviceBackend,
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    w = make_synthetic_mlp_weights(cfg, seed=1530)
    runner = runner_cls(p2_npu_backend, cfg)

    try:
        with pytest.raises(UnsupportedShapeError):
            runner.swiglu_mlp(torch.zeros((0, cfg.hidden_size), dtype=torch.bfloat16), w)
        with pytest.raises(UnsupportedShapeError):
            runner.swiglu_mlp(torch.zeros((16, 4096), dtype=torch.bfloat16), w)
        bad_w = MlpLayerWeights(
            gate_proj=w.gate_proj.float(),
            up_proj=w.up_proj,
            down_proj=w.down_proj,
        )
        with pytest.raises(UnsupportedShapeError):
            runner.swiglu_mlp(torch.zeros((4, cfg.hidden_size), dtype=torch.bfloat16), bad_w)
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t2_f5_04_residual_add_shape_and_dtype_mismatch_rejected(
    p2_npu_backend: DeviceBackend,
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = runner_cls(p2_npu_backend, cfg)

    try:
        with pytest.raises(UnsupportedShapeError):
            runner.residual_add(
                torch.zeros((16, cfg.hidden_size), dtype=torch.bfloat16),
                torch.zeros((17, cfg.hidden_size), dtype=torch.bfloat16),
            )
        with pytest.raises(UnsupportedShapeError):
            runner.residual_add(
                torch.zeros((16, cfg.hidden_size), dtype=torch.float32),
                torch.zeros((16, cfg.hidden_size), dtype=torch.float32),
            )
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f5_05_swiglu_weight_asymmetry_gate_vs_up() -> None:
    cfg = make_test_full_config(hidden_size=32, intermediate_size=64)
    w = make_synthetic_mlp_weights(cfg, seed=1550)
    w_swapped = MlpLayerWeights(gate_proj=w.up_proj, up_proj=w.gate_proj, down_proj=w.down_proj)
    x = _seed_bf16((8, 32), seed=1551, scale=0.8)
    y1 = swiglu_mlp(x, w, compute_dtype=torch.float32)
    y2 = swiglu_mlp(x, w_swapped, compute_dtype=torch.float32)
    assert not torch.allclose(y1.float(), y2.float())


# ===========================================================================
# F6: GDN Decoder Layer & Shared Executor Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m3
def test_t2_f6_01_non_aligned_gdn_decoder_layer_npu(p2_npu_backend: DeviceBackend) -> None:
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    layer_w = GdnDecoderLayerWeights(
        norms=DecoderLayerNormWeights(
            input_layernorm=_seed_bf16((cfg.hidden_size,), seed=1601, scale=0.05),
            post_attention_layernorm=_seed_bf16((cfg.hidden_size,), seed=1602, scale=0.05),
        ),
        linear_attn=make_synthetic_gdn_weights(cfg.gdn_config, seed=1603),
        mlp=make_synthetic_mlp_weights(cfg, seed=1604),
    )
    runner = dec_runner_cls(p2_npu_backend, cfg)
    try:
        for t in (1, 17, 19, 130):
            runner.gdn_executor.reset_layer_state(0)
            x = _seed_bf16((t, cfg.hidden_size), seed=1610 + t, scale=0.25)
            g_out, _ = gdn_decoder_layer_prefill(
                x, layer_w, cfg, GdnRequestState.zeros(cfg.gdn_config), gdn_compute_dtype=torch.float64
            )
            a_out = to_torch_tensor(runner.run_gdn_layer_prefill(x, layer_w))
            assert_p2_tensor_close(
                a_out, g_out, mode="decode" if t == 1 else "prefill", label=f"T2-F6-01 T={t}"
            )
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m3
def test_t2_f6_02_nonzero_initial_state_gdn_decoder_layer_continuation(
    p2_npu_backend: DeviceBackend,
) -> None:
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    layer_w = GdnDecoderLayerWeights(
        norms=DecoderLayerNormWeights(
            input_layernorm=_seed_bf16((cfg.hidden_size,), seed=1620, scale=0.05),
            post_attention_layernorm=_seed_bf16((cfg.hidden_size,), seed=1621, scale=0.05),
        ),
        linear_attn=make_synthetic_gdn_weights(cfg.gdn_config, seed=1622),
        mlp=make_synthetic_mlp_weights(cfg, seed=1623),
    )
    init_state = GdnRequestState.zeros(cfg.gdn_config)
    init_state.conv_state.copy_(torch.randn(init_state.conv_state.shape) * 0.1)
    init_state.recurrent_state.copy_(torch.randn(init_state.recurrent_state.shape) * 0.05)

    x = _seed_bf16((22, cfg.hidden_size), seed=1624, scale=0.25)
    g_p, g_st = gdn_decoder_layer_prefill(
        x[:17], layer_w, cfg, init_state.clone(), gdn_compute_dtype=torch.float64
    )
    runner = dec_runner_cls(p2_npu_backend, cfg)
    try:
        a_p = to_torch_tensor(runner.run_gdn_layer_prefill(x[:17], layer_w, initial_state=init_state.clone()))
        assert_p2_tensor_close(a_p, g_p, mode="prefill", label="T2-F6-02 prefill")

        for step in range(5):
            g_d, g_st = gdn_decoder_layer_decode_step(
                x[17 + step : 18 + step], layer_w, cfg, g_st, gdn_compute_dtype=torch.float64
            )
            a_d = to_torch_tensor(runner.run_gdn_layer_decode_step(x[17 + step : 18 + step], layer_w))
            assert_p2_tensor_close(a_d, g_d, mode="decode", label=f"T2-F6-02 step={step}")
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f6_03_gdn_decoder_layer_rejects_mismatched_weights_and_state(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    # Swap layer 0 (GDN) weights with layer 3 (FullAttn) weights.
    bad_layers = (
        tiny_model_weights.layers[3],
        tiny_model_weights.layers[1],
        tiny_model_weights.layers[2],
        tiny_model_weights.layers[3],
    )
    from ail.models.qwen3_8_gdn.full_weights import Qwen38ModelWeights

    bad_weights = Qwen38ModelWeights(
        embed_tokens=tiny_model_weights.embed_tokens,
        layers=bad_layers,
        norm=tiny_model_weights.norm,
        lm_head=tiny_model_weights.lm_head,
    )
    with pytest.raises(TypeError, match="GdnDecoderLayerWeights"):
        qwen3_8_forward_prefill([1, 2, 3], bad_weights, tiny_full_cfg, st)
    assert st.is_valid is False

    bad_gdn_state = GdnRequestState.zeros(
        make_test_full_config(
            hidden_size=32,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
        ).gdn_config
    )
    with pytest.raises(ValueError, match="incompatible"):
        gdn_decoder_layer_prefill(
            _seed_bf16((4, tiny_full_cfg.hidden_size), seed=1630),
            tiny_model_weights.layers[0],
            tiny_full_cfg,
            bad_gdn_state,
        )


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f6_04_layer0_gdn_weights_reject_shape_dtype_and_missing_key_corruption() -> None:
    cfg_27b = QWEN3_8_27B_FULL_CONFIG.gdn_config
    cached_l0 = resolve_cached_layer0_gdn_path(required=False)
    if cached_l0 is not None:
        raw_dict = torch.load(cached_l0, map_location="cpu", weights_only=True)
        loaded = load_gdn_layer_weights(cached_l0, cfg_27b, strict_bf16=True)
        assert loaded.in_proj_qkv.dtype == torch.bfloat16
    else:
        raw_dict = make_synthetic_gdn_weights(cfg_27b, seed=1640).as_dict()

    # 1. Dtype corruption under strict_bf16=True
    bad_dtype = dict(raw_dict)
    bad_dtype["norm.weight"] = bad_dtype["norm.weight"].float()
    with pytest.raises(ValueError, match="dtype"):
        validate_gdn_layer_weights(bad_dtype, cfg_27b, strict_bf16=True)

    # 2. Shape corruption
    bad_shape = dict(raw_dict)
    bad_shape["A_log"] = bad_shape["A_log"][:-1]
    with pytest.raises(ValueError, match="shape"):
        validate_gdn_layer_weights(bad_shape, cfg_27b, strict_bf16=True)

    # 3. Missing tensor
    missing = dict(raw_dict)
    missing.pop("dt_bias")
    with pytest.raises(ValueError, match="Missing"):
        validate_gdn_layer_weights(missing, cfg_27b, strict_bf16=True)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m3
def test_t2_f6_05_gdn_shared_executor_rejects_freed_state_handle(
    p2_npu_backend: DeviceBackend,
) -> None:
    shared_exec_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTOGdnSharedExecutor")
    cfg = QWEN3_8_27B_FULL_CONFIG
    executor = shared_exec_cls(p2_npu_backend, cfg)
    gdn_w = make_synthetic_gdn_weights(cfg.gdn_config, seed=1650)
    x = _seed_bf16((4, cfg.hidden_size), seed=1651, scale=0.25)

    freed_conv = p2_npu_backend.alloc_buffer(
        BufferSpec((cfg.gdn_config.conv_state_rows, cfg.gdn_config.qkv_width), "fp32", "state", zero_init=True)
    )
    valid_rec = p2_npu_backend.alloc_buffer(
        BufferSpec(
            (
                cfg.gdn_config.linear_num_value_heads,
                cfg.gdn_config.linear_key_head_dim,
                cfg.gdn_config.linear_value_head_dim,
            ),
            "fp32",
            "state",
            zero_init=True,
        )
    )
    p2_npu_backend.free_buffer(freed_conv)

    try:
        with pytest.raises((InvalidBufferHandleError, BackendError, RuntimeError)):
            executor.prefill_layer(0, x, gdn_w, conv_state=freed_conv, recurrent_state=valid_rec)
    finally:
        p2_npu_backend.free_buffer(valid_rec)
        executor.close()


# ===========================================================================
# F7: Single-Request State Capacity, Reset & Poisoning Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f7_01_state_spec_rejects_max_seq_below_160_above_max_pos_or_bool() -> None:
    with pytest.raises(ValueError, match=str(MIN_P2_MAX_SEQ)):
        Qwen38StateSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_seq=159)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        Qwen38StateSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_seq=300_000)
    with pytest.raises(ValueError, match="max_seq"):
        Qwen38StateSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_seq=True)  # type: ignore[arg-type]


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f7_02_exact_max_seq_160_boundary_128_plus_32_then_33_overflows(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=160)
    prompt = [i % tiny_full_cfg.vocab_size for i in range(128)]
    logits, st = qwen3_8_forward_prefill(prompt, tiny_model_weights, tiny_full_cfg, st)
    assert st.seq_pos == 128

    for step in range(32):
        tok = int(torch.argmax(logits[-1]).item())
        logits, st = qwen3_8_forward_decode_step(tok, tiny_model_weights, tiny_full_cfg, st)
    assert st.seq_pos == 160
    assert st.is_valid is True

    with pytest.raises(ValueError, match="overflow"):
        qwen3_8_forward_decode_step(0, tiny_model_weights, tiny_full_cfg, st)
    assert st.is_valid is False

    with pytest.raises(RuntimeError, match="invalidated"):
        st.check_capacity(1)
    st.reset()
    assert st.is_valid is True
    assert st.seq_pos == 0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f7_03_check_capacity_rejects_zero_negative_and_bool(
    tiny_full_cfg: Qwen38FullConfig,
) -> None:
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="positive int"):
            st.check_capacity(bad)  # type: ignore[arg-type]


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f7_04_state_invalidation_propagates_after_mid_forward_error(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    with pytest.raises(ValueError, match="vocabulary"):
        qwen3_8_forward_prefill([1, 2, -1], tiny_model_weights, tiny_full_cfg, st)
    assert st.is_valid is False
    assert st.invalid_reason is not None and "ValueError" in st.invalid_reason

    st2 = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    with pytest.raises(ValueError, match="vocabulary"):
        qwen3_8_forward_decode_step(tiny_full_cfg.vocab_size, tiny_model_weights, tiny_full_cfg, st2)
    assert st2.is_valid is False


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f7_05_gdn_state_on_attn_layer_and_corrupted_buffers_rejected(
    tiny_full_cfg: Qwen38FullConfig,
) -> None:
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    with pytest.raises(KeyError, match="linear_attention"):
        st.gdn_state(3)

    st.k_caches[3] = torch.zeros((MIN_P2_MAX_SEQ, 1, tiny_full_cfg.head_dim), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="k_cache"):
        st.validate(require_valid=False)


# ===========================================================================
# F8: HTTP 206 Range Weight Planner/Fetcher Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f8_01_strict_http_200_rejected_without_private_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = "model.language_model.layers.3.self_attn."
    shard = "shard-1.safetensors"
    t = torch.ones((4,), dtype=torch.bfloat16)
    blob, _, _ = build_in_memory_safetensors_shard({prefix + "q_norm.weight": t})
    index_bytes = json.dumps({"weight_map": {prefix + "q_norm.weight": shard}}).encode("utf-8")

    class _FakeResponse:
        def __init__(self, status: int, body: bytes) -> None:
            self.status = status
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(request: urllib.request.Request, timeout: int = 120) -> _FakeResponse:
        del timeout
        if request.full_url.endswith("model.safetensors.index.json"):
            return _FakeResponse(200, index_bytes)
        # Simulate server ignoring Range header and returning HTTP 200 full-shard response.
        return _FakeResponse(200, blob)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    with pytest.raises(RuntimeError, match="status=200"):
        inspect_hf_group_range_plan(group="self_attn", layer=3)

    with pytest.raises(RuntimeError, match="status=200"):
        fetch_hf_group_range_slice(
            tmp_path / "should_not_exist.pt",
            group="self_attn",
            layer=3,
            min_free_margin_bytes=0,
        )
    assert not (tmp_path / "should_not_exist.pt").exists()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f8_02_max_bytes_budget_cap_stops_before_payload_fetch(tmp_path: Path) -> None:
    prefix = "model.language_model.layers.3.self_attn."
    shard = "shard-1.safetensors"
    blob, _, _ = build_in_memory_safetensors_shard({prefix + "q_norm.weight": torch.ones((16,), dtype=torch.bfloat16)})
    http_get, calls = make_mock_hf_http_get({shard: blob}, {prefix + "q_norm.weight": shard})

    with pytest.raises(RuntimeError, match="exceeds approved limit"):
        inspect_hf_group_range_plan(group="self_attn", layer=3, max_bytes=8, http_get=http_get)
    # Only index + header len + header GETs issued; zero payload GETs.
    assert len(calls) == 3

    calls.clear()
    with pytest.raises(RuntimeError, match="exceeds approved limit"):
        fetch_hf_group_range_slice(
            tmp_path / "over_budget.pt",
            group="self_attn",
            layer=3,
            max_bytes=8,
            http_get=http_get,
            min_free_margin_bytes=0,
        )
    assert len(calls) == 3
    assert not (tmp_path / "over_budget.pt").exists()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f8_03_split_shard_layers_multi_shard_range_planning() -> None:
    assert SPLIT_SHARD_LAYERS == (4, 15, 21, 29, 37, 45, 53, 61)
    survey_dir = resolve_survey_2_dir()
    if (
        survey_dir is not None
        and (survey_dir / "model.safetensors.index.json").is_file()
        and (survey_dir / "safetensors_headers_summary.json").is_file()
    ):
        wmap = json.loads((survey_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        summary = json.loads((survey_dir / "safetensors_headers_summary.json").read_text(encoding="utf-8"))
        headers = summary["headers"]
        hlens = {s: info["header_len"] for s, info in summary["shard_sizes"].items()}
        for layer_idx in SPLIT_SHARD_LAYERS:
            plan = plan_range_from_headers(
                weight_map=wmap,
                shard_headers=headers,
                shard_header_lens=hlens,
                group="full_layer",
                layer=layer_idx,
            )
            assert len(plan.shards) == 2

    # Always test synthetic multi-shard split planning across all 8 SPLIT_SHARD_LAYERS.
    for idx, layer_idx in enumerate(SPLIT_SHARD_LAYERS):
        specs = expected_group_tensor_specs(QWEN3_8_27B_FULL_CONFIG, "full_layer", layer=layer_idx)
        shard_a = f"model-{idx * 2 + 1:05d}-of-00018.safetensors"
        shard_b = f"model-{idx * 2 + 2:05d}-of-00018.safetensors"
        wmap_syn: dict[str, str] = {}
        headers_syn: dict[str, dict[str, Any]] = {shard_a: {}, shard_b: {}}
        off_a = 0
        off_b = 0
        split_at = len(specs) // 2
        for pos, s in enumerate(specs):
            target = shard_a if pos < split_at else shard_b
            wmap_syn[s.name] = target
            if target == shard_a:
                headers_syn[shard_a][s.name] = {
                    "dtype": "BF16",
                    "shape": list(s.shape),
                    "data_offsets": [off_a, off_a + s.expected_bytes],
                }
                off_a += s.expected_bytes
            else:
                headers_syn[shard_b][s.name] = {
                    "dtype": "BF16",
                    "shape": list(s.shape),
                    "data_offsets": [off_b, off_b + s.expected_bytes],
                }
                off_b += s.expected_bytes
        plan_syn = plan_range_from_headers(
            weight_map=wmap_syn, shard_headers=headers_syn, group="full_layer", layer=layer_idx
        )
        assert plan_syn.shards == (shard_a, shard_b)
        assert plan_syn.total_tensor_bytes == sum(s.expected_bytes for s in specs)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f8_04_insufficient_disk_space_preflight_blocks_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_usage = SimpleNamespace(total=1000, used=950, free=50)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: fake_usage)
    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        check_disk_space_preflight(tmp_path / "weights.pt", required_bytes=40, min_free_margin_bytes=20)
    with pytest.raises(ValueError, match="required_bytes"):
        check_disk_space_preflight(tmp_path, required_bytes=-1)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f8_05_truncated_http_206_corrupt_offsets_and_invalid_group(tmp_path: Path) -> None:
    prefix = "model.language_model.layers.3.self_attn."
    shard = "shard-1.safetensors"
    blob, _, _ = build_in_memory_safetensors_shard({prefix + "q_norm.weight": torch.ones((8,), dtype=torch.bfloat16)})

    # Truncate final payload byte.
    http_trunc, _ = make_mock_hf_http_get({shard: blob[:-2]}, {prefix + "q_norm.weight": shard})
    with pytest.raises(RuntimeError, match="mismatch"):
        fetch_hf_group_range_slice(
            tmp_path / "trunc.pt",
            group="self_attn",
            layer=3,
            http_get=http_trunc,
            min_free_margin_bytes=0,
        )

    # Offset span mismatch in header.
    with pytest.raises(RuntimeError, match="offset span"):
        plan_range_from_headers(
            weight_map={prefix + "q_norm.weight": shard},
            shard_headers={shard: {prefix + "q_norm.weight": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 4]}}},
            group="self_attn",
            layer=3,
        )

    # Missing tensor key in shard header.
    with pytest.raises(RuntimeError, match="missing from header"):
        plan_range_from_headers(
            weight_map={prefix + "q_norm.weight": shard},
            shard_headers={shard: {}},
            group="self_attn",
            layer=3,
        )

    # Invalid group and layer-type mismatch.
    with pytest.raises(ValueError, match="group"):
        expected_group_tensor_specs(QWEN3_8_27B_FULL_CONFIG, "invalid_group")
    with pytest.raises(ValueError, match="not 'linear_attention'"):
        expected_group_tensor_specs(QWEN3_8_27B_FULL_CONFIG, "linear_attn", layer=3)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f8_06_cached_keys_exclusion_skips_cached_layer0_gdn() -> None:
    specs = expected_group_tensor_specs(QWEN3_8_27B_FULL_CONFIG, "full_layer", layer=0)
    cached_gdn = {s.name for s in expected_group_tensor_specs(QWEN3_8_27B_FULL_CONFIG, "linear_attn", layer=0)}
    shard = "model-00001-of-00018.safetensors"
    wmap = {s.name: shard for s in specs}
    header: dict[str, Any] = {}
    off = 0
    for s in specs:
        header[s.name] = {
            "dtype": "BF16",
            "shape": list(s.shape),
            "data_offsets": [off, off + s.expected_bytes],
        }
        off += s.expected_bytes

    plan = plan_range_from_headers(
        weight_map=wmap,
        shard_headers={shard: header},
        group="full_layer",
        layer=0,
        cached_keys=cached_gdn,
    )
    assert len(plan.tensor_names) == 5  # 2 norms + 3 mlp
    assert not (set(plan.tensor_names) & cached_gdn)


# ===========================================================================
# F9: Tokenizer Edge Cases
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f9_01_tokenizer_empty_and_whitespace_only(synthetic_tokenizer: Qwen38Tokenizer) -> None:
    assert synthetic_tokenizer.encode("") == []
    assert synthetic_tokenizer.decode([]) == ""
    ws = "   \n\r\n  "
    ids = synthetic_tokenizer.encode(ws)
    assert len(ids) > 0
    assert synthetic_tokenizer.decode(ids) == ws


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f9_02_tokenizer_unicode_cjk_emoji_roundtrip(synthetic_tokenizer: Qwen38Tokenizer) -> None:
    text = "你好Qwen3.8！🚀\r\n测试"
    ids = synthetic_tokenizer.encode(text)
    assert synthetic_tokenizer.decode(ids) == text


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f9_03_all_5_special_tokens_and_allow_special_false(
    synthetic_tokenizer: Qwen38Tokenizer,
) -> None:
    special_str = "<|endoftext|><|im_start|><|im_end|><think></think>"
    ids_true = synthetic_tokenizer.encode(special_str, allow_special_tokens=True)
    assert ids_true == [
        ENDOFTEXT_TOKEN_ID,
        IM_START_TOKEN_ID,
        IM_END_TOKEN_ID,
        THINK_START_TOKEN_ID,
        THINK_END_TOKEN_ID,
    ]
    ids_false = synthetic_tokenizer.encode(special_str, allow_special_tokens=False)
    assert ids_false != ids_true
    assert all(tid < 1000 for tid in ids_false)
    assert synthetic_tokenizer.decode(ids_false) == special_str


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f9_04_tokenizer_rejects_non_str_and_unknown_token_id(
    synthetic_tokenizer: Qwen38Tokenizer,
) -> None:
    with pytest.raises(TypeError, match="str"):
        synthetic_tokenizer.encode(123)  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="Unknown token id"):
        synthetic_tokenizer.decode([999_999])


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f9_05_qwen2_pretokenize_contractions_trailing_spaces_crlf() -> None:
    toks = qwen2_pretokenize("I'VE can't\r\n   x  ")
    assert toks == ["I", "'VE", " can", "'t", "\r\n", "  ", " x", "  "]


# ===========================================================================
# F10: Callable Budget & HBM Residency Boundaries
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f10_01_callable_ledger_hard_cap_64_enforcement() -> None:
    ledger = CallableBudgetLedger()
    for i in range(MAX_REGISTERED_CALLABLE_IDS):
        ledger.register_callable(CallableBudgetEntry(f"prog_{i}", "shared", "norm", "cap test", 1))
    assert ledger.total_callables == 64
    with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS=64"):
        ledger.register_callable(CallableBudgetEntry("prog_64", "shared", "norm", "overflow", 1))


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f10_02_callable_ledger_target_25_vs_enforce_target_false() -> None:
    ledger = CallableBudgetLedger()
    for i in range(26):
        ledger.register_callable(CallableBudgetEntry(f"prog_{i}", "shared", "norm", "target test", 1))
    with pytest.raises(RuntimeError, match="exceeds target <= 25"):
        ledger.assert_within_budget(enforce_target=True)
    ledger.assert_within_budget(enforce_target=False)

    for i in range(26, 64):
        ledger.register_callable(CallableBudgetEntry(f"prog_{i}", "shared", "norm", "fill", 1))
    # Even with enforce_target=False, >= 64 fails hard cap!
    with pytest.raises(RuntimeError, match="hard cap"):
        ledger.assert_within_budget(enforce_target=False)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f10_03_conflicting_duplicate_callable_key_rejected() -> None:
    ledger = CallableBudgetLedger()
    ledger.register_callable(CallableBudgetEntry("k1", "prefill", "attn", "v1", 16))
    with pytest.raises(ValueError, match="Conflicting registration"):
        ledger.register_callable(CallableBudgetEntry("k1", "decode", "attn", "v1", 16))
    with pytest.raises(ValueError, match="Conflicting registration"):
        ledger.register_callable(CallableBudgetEntry("k1", "prefill", "attn", "v1", 32))


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f10_04_hbm_residency_boundary_huge_max_seq_exceeds_128gib() -> None:
    # 1. max_seq above model max_position_embeddings is rejected.
    with pytest.raises(ValueError, match="max_position_embeddings"):
        compute_hbm_residency_budget(QWEN3_8_27B_FULL_CONFIG, max_seq=262145)

    # 2. Inflated baseline or smaller 64 GiB card exceeds HBM capacity at max_seq=262144.
    hbm_inflated = compute_hbm_residency_budget(
        QWEN3_8_27B_FULL_CONFIG,
        max_seq=262144,
        system_baseline_bytes=64 * (1024 ** 3),
    )
    assert hbm_inflated.fits_single_card is False
    assert hbm_inflated.free_headroom_bytes < 0

    hbm_64g = compute_hbm_residency_budget(
        QWEN3_8_27B_FULL_CONFIG,
        max_seq=262144,
        device_hbm_bytes=64 * (1024 ** 3),
    )
    assert hbm_64g.fits_single_card is False
    assert hbm_64g.free_headroom_bytes < 0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f10_05_invalid_workspace_and_callable_entry_rejected() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        SharedActivationWorkspaceSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_tokens=0)
    with pytest.raises(ValueError, match="shared_across_layers"):
        CallableBudgetEntry("bad", "shared", "norm", "bad", 0)
    with pytest.raises(ValueError, match="callable_key"):
        CallableBudgetEntry("  ", "shared", "norm", "bad", 1)


# ===========================================================================
# F11: Full Model Boundaries (CPU & NPU)
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f11_01_cpu_non_aligned_forward_and_oob_empty_token_rejection(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    for t in (1, 17, 19):
        ids = [(i * 7) % tiny_full_cfg.vocab_size for i in range(t)]
        logits, st = qwen3_8_forward_prefill(ids, tiny_model_weights, tiny_full_cfg)
        assert logits.shape == (1, tiny_full_cfg.vocab_size)
        assert st.seq_pos == t
        assert torch.isfinite(logits).all()

    for bad_ids in ([], [-1], [tiny_full_cfg.vocab_size]):
        st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
        with pytest.raises(ValueError, match="token_ids"):
            qwen3_8_forward_prefill(bad_ids, tiny_model_weights, tiny_full_cfg, st)
        assert st.is_valid is False


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.cpu
def test_t2_f11_02_cpu_max_seq_160_llla_128_plus_32_then_33_fails_and_poisons(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    all_ids = [(i * 11 + 3) % tiny_full_cfg.vocab_size for i in range(160)]
    logits_full, st_full = qwen3_8_forward_prefill(
        all_ids,
        tiny_model_weights,
        tiny_full_cfg,
        Qwen38RequestState.zeros(tiny_full_cfg, max_seq=160),
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )

    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=160, slot_id=1)
    l_p, st = qwen3_8_forward_prefill(
        all_ids[:128],
        tiny_model_weights,
        tiny_full_cfg,
        st,
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )
    l_ds = []
    for tok in all_ids[128:]:
        ld, st = qwen3_8_forward_decode_step(
            tok,
            tiny_model_weights,
            tiny_full_cfg,
            st,
            gdn_compute_dtype=torch.float64,
            attn_mlp_compute_dtype=torch.float64,
        )
        l_ds.append(ld)
    stitched = torch.cat([l_p, *l_ds], dim=0)
    assert st_full.seq_pos == 160
    assert st.seq_pos == 160
    assert eval_logits_metrics(stitched, logits_full)["max_abs"] == 0.0

    with pytest.raises(ValueError, match="overflow"):
        qwen3_8_forward_decode_step(0, tiny_model_weights, tiny_full_cfg, st)
    assert st.is_valid is False


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t2_f11_03_full_runner_non_aligned_prefill_npu(full_64l_e2e_session: dict[str, Any]) -> None:
    cfg: Qwen38FullConfig = full_64l_e2e_session["cfg"]
    runner = full_64l_e2e_session["runner"]

    for t in (1, 17, 19, 130):
        runner.reset()
        ids = [IM_START_TOKEN_ID] + [50 + (i % 1000) for i in range(t - 1)]
        logits = to_torch_tensor(runner.prefill(ids))
        assert logits.shape[-1] == cfg.vocab_size
        assert torch.isfinite(logits).all()
        summary = runner.profile_summary()
        assert int(summary["registered_callable_count"]) < MAX_REGISTERED_CALLABLE_IDS


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t2_f11_04_full_runner_max_seq_160_overflow_poisons_until_reset(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    runner = full_64l_e2e_session["runner"]
    state_160 = runner.alloc_state(max_seq=160)
    try:
        logits = to_torch_tensor(runner.prefill([100 + (i % 200) for i in range(128)], state=state_160))
        tok = int(torch.argmax(logits[-1]).item())
        for _ in range(32):
            logits = to_torch_tensor(runner.decode_step(tok, state=state_160))
            tok = int(torch.argmax(logits[-1]).item())

        with pytest.raises((ValueError, RuntimeError)):
            runner.decode_step(tok, state=state_160)
        with pytest.raises((ValueError, RuntimeError)):
            runner.decode_step(tok, state=state_160)

        runner.reset(state=state_160)
        recovered = to_torch_tensor(runner.prefill([IM_START_TOKEN_ID, 42, IM_END_TOKEN_ID], state=state_160))
        assert torch.isfinite(recovered).all()
    finally:
        runner.free_state(state_160)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier2
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t2_f11_05_full_runner_rejects_invalid_token_ids_and_bad_weights_path(
    full_64l_e2e_session: dict[str, Any], tmp_path: Path
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "PyPTOQwen38Runner")
    cfg: Qwen38FullConfig = full_64l_e2e_session["cfg"]
    backend: DeviceBackend = full_64l_e2e_session["backend"]
    runner = full_64l_e2e_session["runner"]

    bad_runner = runner_cls(backend, cfg, verify_live_hbm=False)
    try:
        with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
            bad_runner.load_weights(tmp_path / "nonexistent_weights")
    finally:
        bad_runner.close()

    for bad_prompt in ([], [-1], [cfg.vocab_size]):
        runner.reset()
        with pytest.raises((ValueError, RuntimeError, UnsupportedShapeError)):
            runner.prefill(bad_prompt)
    runner.reset()
