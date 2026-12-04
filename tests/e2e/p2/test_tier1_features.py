"""Tier 1: Feature Coverage (55 opaque-box happy-path tests across F1..F11)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from ail.backends.pypto.attn_runner import (
    alloc_attn_weight_handles,
    free_attn_weight_handles,
)
from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import release_host_memory
from ail.backends.pypto.gdn_decode import PyPTOGdnDecode
from ail.backends.pypto.p2_contracts import (
    ASCEND950_PR_HBM_BYTES,
    MAX_REGISTERED_CALLABLE_IDS,
    TARGET_P2_CALLABLE_BUDGET,
    CallableBudgetEntry,
    CallableBudgetLedger,
    SharedActivationWorkspaceSpec,
    build_default_p2_callable_ledger,
    compute_hbm_residency_budget,
)
from ail.contracts import BufferSpec, DeviceBackend
from ail.models.qwen3_8_gdn.config import make_test_gdn_config
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    QWEN3_8_27B_FULL_CONFIG,
    QWEN3_8_27B_LAYER_TYPES,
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
    DEFAULT_P2_MAX_SEQ,
    MIN_P2_MAX_SEQ,
    Qwen38RequestState,
    Qwen38StateSpec,
)
from ail.models.qwen3_8_gdn.full_weights import (
    FULL_MODEL_TEXT_TENSOR_COUNT,
    VALID_WEIGHT_GROUPS,
    DecoderLayerNormWeights,
    GdnDecoderLayerWeights,
    MlpLayerWeights,
    check_disk_space_preflight,
    compute_p2_weight_budgets,
    expected_group_tensor_specs,
    fetch_hf_group_range_slice,
    make_synthetic_full_attn_weights,
    make_synthetic_mlp_weights,
    make_synthetic_model_weights,
    plan_range_from_headers,
)
from ail.models.qwen3_8_gdn.golden import gated_rmsnorm, gdn_block_prefill
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IM_START_TOKEN_ID,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    Qwen38Tokenizer,
    bytes_to_unicode,
    format_chat_prompt,
    qwen2_pretokenize,
)
from ail.models.qwen3_8_gdn.weights import (
    load_gdn_layer_weights,
    make_synthetic_gdn_weights,
)

from .conftest import (
    alloc_kv_cache_pair,
    assert_p2_64l_dual_logits_close,
    assert_p2_logits_close,
    assert_p2_tensor_close,
    backend_registered_callable_count,
    build_in_memory_safetensors_shard,
    chunked_fp32_lm_head,
    make_mock_hf_http_get,
    require_p2_symbol,
    resolve_cached_layer0_gdn_path,
    resolve_full_weights_dir,
    resolve_p2_weights_dir,
    resolve_survey_2_dir,
    resolve_tokenizer_files,
    stream_cpu_golden_requests,
    to_torch_tensor,
)


def _seed_bf16(shape: tuple[int, ...], *, seed: int, scale: float = 0.25) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel <= 16_000_000 or len(shape) < 2:
        t = torch.randn(shape, generator=gen, dtype=torch.float32)
        t.mul_(scale)
        return t.to(torch.bfloat16)
    # Chunk large 2D+ matrices along dim 0 so peak Host RSS stays well below 12 GiB.
    out = torch.empty(shape, dtype=torch.bfloat16)
    rows = int(shape[0])
    step = 16384
    for start in range(0, rows, step):
        end = min(start + step, rows)
        chunk = torch.randn((end - start, *shape[1:]), generator=gen, dtype=torch.float32)
        chunk.mul_(scale)
        out[start:end].copy_(chunk.to(torch.bfloat16))
    return out


# ===========================================================================
# F1: Model Config, Layer Topology & Frozen Numerical Thresholds
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f1_01_config_canonical_27b_geometry_and_hf_parsing() -> None:
    cfg = QWEN3_8_27B_FULL_CONFIG
    assert cfg.hidden_size == 5120
    assert cfg.intermediate_size == 17408
    assert cfg.num_hidden_layers == 64
    assert cfg.layer_types == QWEN3_8_27B_LAYER_TYPES
    assert cfg.num_linear_layers == 48
    assert cfg.num_full_attention_layers == 16
    assert cfg.full_attention_layer_indices == tuple(range(3, 64, 4))
    assert cfg.num_attention_heads == 24
    assert cfg.num_key_value_heads == 4
    assert cfg.head_dim == 256
    assert cfg.rotary_dim == 64
    assert cfg.tie_word_embeddings is False
    assert cfg.attn_output_gate is True
    assert cfg.zero_centered_rmsnorm is True

    synthetic_hf_cfg = {
        "model_type": "qwen3_5",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "layer_types": list(QWEN3_8_27B_LAYER_TYPES),
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000.0,
            },
            "rms_norm_eps": 1e-6,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": False,
            "attention_bias": False,
            "attn_output_gate": True,
            "hidden_act": "silu",
            "dtype": "bfloat16",
            "mamba_ssm_dtype": "float32",
            "full_attention_interval": 4,
            "bos_token_id": 248044,
            "pad_token_id": 248044,
            "linear_num_value_heads": 48,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
        },
    }
    parsed_syn = Qwen38FullConfig.from_hf_config_dict(synthetic_hf_cfg)
    assert parsed_syn == cfg

    survey_dir = resolve_survey_2_dir()
    if survey_dir is not None and (survey_dir / "config.json").is_file():
        raw_cfg = json.loads((survey_dir / "config.json").read_text(encoding="utf-8"))
        assert Qwen38FullConfig.from_hf_config_dict(raw_cfg) == cfg


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f1_02_reduced_test_config_preserves_qwen38_invariants() -> None:
    cfg = make_test_full_config(
        hidden_size=96,
        intermediate_size=256,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.25,
        linear_num_value_heads=8,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    assert cfg.rotary_dim == 8
    assert cfg.gqa_groups == 6
    assert cfg.q_width == 12 * 32
    assert cfg.q_gate_width == 2 * 12 * 32
    assert cfg.kv_width == 2 * 32
    assert cfg.linear_layer_indices == (0, 1, 2)
    assert cfg.full_attention_layer_indices == (3,)
    assert cfg.num_linear_layers == 3
    assert cfg.num_full_attention_layers == 1


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f1_03_frozen_numerical_thresholds_values() -> None:
    t = FROZEN_P2_THRESHOLDS
    assert t.rtol == 3e-2
    assert t.atol == 3e-2
    assert t.prefill_max_rel_l2 == 3e-2
    assert t.prefill_min_cos == 0.995
    assert t.core_prefill_min_cos == 0.998
    assert t.decode_step_max_rel_l2 == 2e-2
    assert t.decode_step_min_cos == 0.999
    assert t.multi_step_max_rel_l2 == 3e-2
    assert t.multi_step_min_cos == 0.995
    assert t.logits_top_k == 5
    assert t.logits_min_top_k_overlap == 0.8
    assert t.logits_low_margin_threshold == 5e-2
    assert t.logits_require_argmax_match is True


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f1_04_eval_tensor_and_logits_metrics_pass_valid_bf16() -> None:
    golden_t = _seed_bf16((8, 64), seed=101, scale=1.0)
    actual_t = (golden_t.to(torch.float32) + 1e-3).to(torch.bfloat16)
    tm = eval_tensor_metrics(actual_t, golden_t)
    assert tm["passed"] is True
    assert tm["nan_inf_count"] == 0
    assert tm["cos_sim"] >= FROZEN_P2_THRESHOLDS.core_prefill_min_cos

    golden_l = torch.tensor([[12.0, 9.5, 6.0, 4.0, 2.0, -1.0, -3.0]], dtype=torch.bfloat16)
    actual_l = torch.tensor([[12.05, 9.45, 6.02, 3.98, 2.01, -1.0, -3.0]], dtype=torch.bfloat16)
    lm = eval_logits_metrics(actual_l, golden_l)
    assert lm["passed"] is True
    assert lm["nan_inf_count"] == 0
    assert lm["argmax_match"] is True
    assert lm["top_k_overlap"] >= FROZEN_P2_THRESHOLDS.logits_min_top_k_overlap
    assert lm["low_margin"] is False


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f1_05_text_only_inventory_excludes_vision_and_mtp() -> None:
    specs = expected_group_tensor_specs(QWEN3_8_27B_FULL_CONFIG, "text_only")
    names = [s.name for s in specs]
    assert len(specs) == FULL_MODEL_TEXT_TENSOR_COUNT == 851
    assert not any(".visual." in n or n.startswith("model.visual.") for n in names)
    assert not any(n.startswith("mtp.") for n in names)
    assert "model.language_model.embed_tokens.weight" in names
    assert "lm_head.weight" in names


# ===========================================================================
# F2: Zero-Centered RMSNorm vs 1-Centered Gated RMSNorm
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f2_01_zero_centered_rmsnorm_cpu_golden_formula() -> None:
    x = _seed_bf16((16, 64), seed=201, scale=0.8)
    w_zero = torch.zeros((64,), dtype=torch.bfloat16)
    out_zero = qwen3_rms_norm(x, w_zero, 1e-6, zero_centered=True)
    xf = x.to(torch.float32)
    ref_zero = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    assert torch.equal(out_zero, ref_zero)

    w_nz = _seed_bf16((64,), seed=202, scale=0.1)
    out_nz = qwen3_rms_norm(x, w_nz, 1e-6, zero_centered=True)
    ref_nz = (
        xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + w_nz.to(torch.float32))
    ).to(torch.bfloat16)
    assert torch.equal(out_nz, ref_nz)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f2_02_one_centered_gated_rmsnorm_cpu_golden_formula() -> None:
    o = _seed_bf16((8, 6, 16), seed=203, scale=0.5)
    z = _seed_bf16((8, 6, 16), seed=204, scale=0.5)
    w = (1.0 + _seed_bf16((16,), seed=205, scale=0.1).to(torch.float32)).to(torch.bfloat16)
    out = gated_rmsnorm(o, z, w, eps=1e-6, compute_dtype=torch.float64)
    of, zf, wf = o.to(torch.float64), z.to(torch.float64), w.to(torch.float64)
    ref = of * torch.rsqrt((of * of).mean(dim=-1, keepdim=True) + 1e-6) * wf * F.silu(zf)
    assert torch.allclose(out, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t1_f2_03_zero_centered_rmsnorm_npu_prefill_and_decode(p2_npu_backend: DeviceBackend) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = runner_cls(p2_npu_backend, cfg)
    w = _seed_bf16((cfg.hidden_size,), seed=206, scale=0.05)

    try:
        for seq_len, mode in ((32, "prefill"), (1, "decode")):
            x = _seed_bf16((seq_len, cfg.hidden_size), seed=207 + seq_len, scale=0.4)
            golden = qwen3_rms_norm(x, w, cfg.rms_norm_eps, zero_centered=True)
            actual = runner.rmsnorm_zero_centered(x, w)
            assert_p2_tensor_close(actual, golden, mode=mode, core=True, label=f"T1-F2-03 T={seq_len}")
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t1_f2_04_per_head_zero_centered_qk_norm_in_full_attn_npu(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=208)
    x = _seed_bf16((16, cfg.hidden_size), seed=209, scale=0.3)
    kc = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    golden_out, _, _ = full_attn_prefill(x, weights, cfg, kc, vc, seq_pos=0, compute_dtype=torch.float32)

    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)
    try:
        actual_out = to_torch_tensor(
            runner.forward_prefill(x, weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=0)
        )
        assert_p2_tensor_close(actual_out, golden_out, mode="prefill", core=True, label="T1-F2-04")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m3
def test_t1_f2_05_decoder_layer_zero_and_one_centered_norm_composition_npu(
    p2_npu_backend: DeviceBackend,
) -> None:
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    norms = DecoderLayerNormWeights(
        input_layernorm=_seed_bf16((cfg.hidden_size,), seed=210, scale=0.05),
        post_attention_layernorm=_seed_bf16((cfg.hidden_size,), seed=211, scale=0.05),
    )
    gdn_w = make_synthetic_gdn_weights(cfg.gdn_config, seed=212)
    mlp_w = make_synthetic_mlp_weights(cfg, seed=213)
    layer_w = GdnDecoderLayerWeights(norms=norms, linear_attn=gdn_w, mlp=mlp_w)

    x = _seed_bf16((16, cfg.hidden_size), seed=214, scale=0.25)
    golden_out, _ = gdn_decoder_layer_prefill(
        x, layer_w, cfg, GdnRequestState.zeros(cfg.gdn_config), gdn_compute_dtype=torch.float64
    )
    runner = dec_runner_cls(p2_npu_backend, cfg)
    try:
        actual_out = to_torch_tensor(runner.run_gdn_layer_prefill(x, layer_w))
        assert_p2_tensor_close(actual_out, golden_out, mode="prefill", label="T1-F2-05")
    finally:
        runner.close()


# ===========================================================================
# F3: Partial Half-Split RoPE (rotary_dim=64, abs pos_offset)
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f3_01_partial_rope_preserves_unrotated_dims_verbatim() -> None:
    x3 = _seed_bf16((10, 4, 256), seed=301, scale=0.6)
    pos = torch.arange(5, 15, dtype=torch.long)
    y3 = apply_partial_rope(x3, pos, rotary_dim=64, theta=10_000_000.0)
    assert torch.equal(y3[..., 64:], x3[..., 64:])
    assert not torch.equal(y3[..., :64], x3[..., :64])

    x4 = x3.unsqueeze(0)
    y4 = apply_partial_rope(x4, pos, rotary_dim=64, theta=10_000_000.0)
    assert torch.equal(y4[0], y3)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f3_02_partial_rope_prefill_vs_single_step_equivalence() -> None:
    t = 19
    x = _seed_bf16((t, 6, 256), seed=302, scale=0.7)
    y_batch = apply_partial_rope(x, torch.arange(t, dtype=torch.long), rotary_dim=64, theta=10_000_000.0)
    steps = [
        apply_partial_rope(x[i : i + 1], torch.tensor([i], dtype=torch.long), rotary_dim=64, theta=10_000_000.0)
        for i in range(t)
    ]
    y_stitched = torch.cat(steps, dim=0)
    assert float((y_batch - y_stitched).abs().max().item()) == 0.0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f3_03_partial_rope_theta_frequency_decay_and_norm_preservation() -> None:
    x = torch.ones((1, 1, 256), dtype=torch.float32)
    y = apply_partial_rope(x, torch.tensor([10], dtype=torch.long), rotary_dim=64, theta=10_000_000.0)
    # Orthogonal rotation preserves L2 norm on rotated dims [0:64].
    norm_in = float(x[0, 0, :64].norm().item())
    norm_out = float(y[0, 0, :64].norm().item())
    assert abs(norm_in - norm_out) < 1e-5
    # Low-frequency dims (pair 31) change much less than high-frequency dims (pair 0) at pos=10.
    delta_high_freq = abs(float(y[0, 0, 0] - x[0, 0, 0]))
    delta_low_freq = abs(float(y[0, 0, 31] - x[0, 0, 31]))
    assert delta_high_freq > delta_low_freq * 10.0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t1_f3_04_full_attn_prefill_rope_npu_pos_zero(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=304)
    x = _seed_bf16((32, cfg.hidden_size), seed=305, scale=0.3)
    kc = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    golden_out, _, _ = full_attn_prefill(x, weights, cfg, kc, vc, seq_pos=0, compute_dtype=torch.float32)

    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)
    try:
        actual_out = to_torch_tensor(
            runner.forward_prefill(x, weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=0)
        )
        assert_p2_tensor_close(actual_out, golden_out, mode="prefill", core=True, label="T1-F3-04")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t1_f3_05_full_attn_decode_rope_uses_absolute_seq_pos_npu(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=306)
    x = _seed_bf16((20, cfg.hidden_size), seed=307, scale=0.3)

    kc_g = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc_g = torch.zeros_like(kc_g)
    _, kc_g, vc_g = full_attn_prefill(x[:16], weights, cfg, kc_g, vc_g, seq_pos=0, compute_dtype=torch.float32)

    runner = attn_runner_cls(p2_npu_backend, cfg, weights=weights, max_seq=160)
    sid = runner.alloc_slot(max_seq=160)
    try:
        runner.prefill(sid, x[:16])
        for step in range(4):
            pos = 16 + step
            g_step, kc_g, vc_g = full_attn_decode_step(
                x[pos : pos + 1], weights, cfg, kc_g, vc_g, seq_pos=pos, compute_dtype=torch.float32
            )
            a_step = to_torch_tensor(runner.decode_step(sid, x[pos : pos + 1]))
            assert_p2_tensor_close(a_step, g_step, mode="decode", label=f"T1-F3-05 step={step}")
    finally:
        runner.close()


# ===========================================================================
# F4: Gated Full Attention (24:4 GQA, Interleaved Q/Gate, KV Cache)
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f4_01_interleaved_q_gate_split_and_sigmoid_output_gate() -> None:
    cfg = make_test_full_config(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    weights = make_synthetic_full_attn_weights(cfg, seed=401)
    seq_len = 8
    x = _seed_bf16((seq_len, cfg.hidden_size), seed=402, scale=0.4)
    kc = torch.zeros((32, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)

    out, _, _ = full_attn_prefill(x, weights, cfg, kc, vc, seq_pos=0, compute_dtype=torch.float32)

    # Independent head-by-head reference calculation (no call to full_attn_prefill).
    q_proj_out = F.linear(x.float(), weights.q_proj.float()).to(torch.bfloat16)
    k_proj_out = F.linear(x.float(), weights.k_proj.float()).to(torch.bfloat16).reshape(
        seq_len, cfg.num_key_value_heads, cfg.head_dim
    )
    v_proj_out = F.linear(x.float(), weights.v_proj.float()).to(torch.bfloat16).reshape(
        seq_len, cfg.num_key_value_heads, cfg.head_dim
    )

    def _head_by_head_reference(*, interleaved: bool) -> torch.Tensor:
        d = cfg.head_dim
        r = cfg.rotary_dim
        half_r = r // 2
        positions = torch.arange(seq_len, dtype=torch.float32)
        inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, r, 2, dtype=torch.float32) / r)
        )
        angles = positions[:, None] * inv_freq[None, :]
        emb = torch.cat([angles, angles], dim=-1)
        cos_t = emb.cos().to(torch.bfloat16)
        sin_t = emb.sin().to(torch.bfloat16)

        q_scale = 1.0 + weights.q_norm.float()
        k_scale = 1.0 + weights.k_norm.float()

        def _norm_and_rope_head(vec_td: torch.Tensor, norm_scale: torch.Tensor) -> torch.Tensor:
            vf = vec_td.float()
            normed = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps) * norm_scale).to(
                torch.bfloat16
            )
            rot = normed[:, :r]
            pass_part = normed[:, r:]
            rot_half = torch.cat((-rot[:, half_r:], rot[:, :half_r]), dim=-1)
            rotated = (rot * cos_t) + (rot_half * sin_t)
            return torch.cat([rotated, pass_part], dim=-1)

        k_heads = [
            _norm_and_rope_head(k_proj_out[:, kv_h, :], k_scale)
            for kv_h in range(cfg.num_key_value_heads)
        ]

        q_naive_all, gate_naive_all = torch.chunk(q_proj_out, 2, dim=-1)
        q_naive_heads = q_naive_all.reshape(seq_len, cfg.num_attention_heads, d)
        gate_naive_heads = gate_naive_all.reshape(seq_len, cfg.num_attention_heads, d)

        q_inter_heads, gate_inter_heads = torch.chunk(
            q_proj_out.reshape(seq_len, cfg.num_attention_heads, 2 * d), 2, dim=-1
        )

        causal_mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        attn_scale = d ** -0.5
        head_outputs: list[torch.Tensor] = []
        for h in range(cfg.num_attention_heads):
            if interleaved:
                q_h_raw = q_inter_heads[:, h, :]
                gate_h = gate_inter_heads[:, h, :]
            else:
                q_h_raw = q_naive_heads[:, h, :]
                gate_h = gate_naive_heads[:, h, :]
            q_h = _norm_and_rope_head(q_h_raw, q_scale)
            kv_idx = h // cfg.gqa_groups
            k_h = k_heads[kv_idx]
            v_h = v_proj_out[:, kv_idx, :]
            scores = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1)) * attn_scale
            scores = scores.masked_fill(causal_mask, torch.finfo(torch.float32).min)
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(torch.bfloat16)
            ctx_h = torch.matmul(probs.float(), v_h.float()).to(torch.bfloat16)
            gated_h = ctx_h * torch.sigmoid(gate_h)
            head_outputs.append(gated_h)

        concat_heads = torch.cat(head_outputs, dim=-1)
        return F.linear(concat_heads.float(), weights.o_proj.float()).to(torch.bfloat16)

    ref_interleaved = _head_by_head_reference(interleaved=True)
    ref_naive = _head_by_head_reference(interleaved=False)

    assert out.shape == (seq_len, cfg.hidden_size)
    assert out.dtype == torch.bfloat16
    match_metrics = eval_tensor_metrics(
        out,
        ref_interleaved,
        rtol=2e-2,
        atol=2e-2,
        max_rel_l2=2e-2,
        min_cos_sim=0.999,
    )
    assert match_metrics["passed"] is True, f"T1-F4-01 mismatch vs head-by-head ref: {match_metrics}"

    naive_metrics = eval_tensor_metrics(
        out,
        ref_naive,
        rtol=2e-2,
        atol=2e-2,
        max_rel_l2=2e-2,
        min_cos_sim=0.999,
    )
    assert naive_metrics["passed"] is False
    assert not torch.allclose(out.float(), ref_naive.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f4_02_gqa_causal_prefill_and_compact_kv_cache_write() -> None:
    cfg = make_test_full_config(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=16,
    )
    weights = make_synthetic_full_attn_weights(cfg, seed=403)
    x = _seed_bf16((16, cfg.hidden_size), seed=404, scale=0.4)
    kc = torch.zeros((64, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)

    out, next_k, next_v = full_attn_prefill(x, weights, cfg, kc, vc, seq_pos=0)
    assert next_k.shape == (64, 2, 16)
    assert next_v.shape == (64, 2, 16)
    assert float(next_k[:16].abs().max()) > 0.0
    assert float(next_k[16:].abs().max()) == 0.0
    assert float(next_v[16:].abs().max()) == 0.0
    assert torch.isfinite(out).all()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t1_f4_03_full_attn_npu_prefill_27b_dims(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=405)
    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=256)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 256)
    try:
        for t in (32, 128):
            p2_npu_backend.reset_buffer(k_buf, 0.0)
            p2_npu_backend.reset_buffer(v_buf, 0.0)
            x = _seed_bf16((t, cfg.hidden_size), seed=406 + t, scale=0.25)
            kc_g = torch.zeros((256, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc_g = torch.zeros_like(kc_g)
            golden_out, _, _ = full_attn_prefill(
                x, weights, cfg, kc_g, vc_g, seq_pos=0, compute_dtype=torch.float32
            )
            actual_out = to_torch_tensor(
                runner.forward_prefill(x, weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=0)
            )
            assert_p2_tensor_close(actual_out, golden_out, mode="prefill", core=True, label=f"T1-F4-03 T={t}")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t1_f4_04_full_attn_npu_t1_decode_accumulated_kv(p2_npu_backend: DeviceBackend) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=410)
    x = _seed_bf16((40, cfg.hidden_size), seed=411, scale=0.25)

    kc_g = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc_g = torch.zeros_like(kc_g)
    _, kc_g, vc_g = full_attn_prefill(x[:32], weights, cfg, kc_g, vc_g, seq_pos=0, compute_dtype=torch.float32)

    runner = attn_runner_cls(p2_npu_backend, cfg, weights=weights, max_seq=160)
    sid = runner.alloc_slot(max_seq=160)
    try:
        runner.prefill(sid, x[:32])
        for step in range(8):
            pos = 32 + step
            g_step, kc_g, vc_g = full_attn_decode_step(
                x[pos : pos + 1], weights, cfg, kc_g, vc_g, seq_pos=pos, compute_dtype=torch.float32
            )
            a_step = to_torch_tensor(runner.decode_step(sid, x[pos : pos + 1]))
            assert_p2_tensor_close(a_step, g_step, mode="decode", label=f"T1-F4-04 step={step}")
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t1_f4_05_cross_layer_weight_handle_swap_single_attn_program(
    p2_npu_backend: DeviceBackend,
) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    w_l3 = make_synthetic_full_attn_weights(cfg, seed=420)
    w_l7 = make_synthetic_full_attn_weights(cfg, seed=421)
    x = _seed_bf16((16, cfg.hidden_size), seed=422, scale=0.25)

    kc3_g = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc3_g = torch.zeros_like(kc3_g)
    kc7_g = torch.zeros_like(kc3_g)
    vc7_g = torch.zeros_like(vc3_g)
    out3_g, _, _ = full_attn_prefill(x, w_l3, cfg, kc3_g, vc3_g, seq_pos=0, compute_dtype=torch.float32)
    out7_g, _, _ = full_attn_prefill(x, w_l7, cfg, kc7_g, vc7_g, seq_pos=0, compute_dtype=torch.float32)

    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_l3_h = alloc_attn_weight_handles(p2_npu_backend, w_l3, cfg)
    w_l7_h = alloc_attn_weight_handles(p2_npu_backend, w_l7, cfg)
    k3, v3 = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)
    k7, v7 = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)
    try:
        out3_a = to_torch_tensor(
            runner.forward_prefill(x, weights=w_l3_h, k_cache=k3, v_cache=v3, seq_pos=0)
        )
        cids_after_first = backend_registered_callable_count(p2_npu_backend)
        out7_a = to_torch_tensor(
            runner.forward_prefill(x, weights=w_l7_h, k_cache=k7, v_cache=v7, seq_pos=0)
        )
        cids_after_second = backend_registered_callable_count(p2_npu_backend)
        assert_p2_tensor_close(out3_a, out3_g, mode="prefill", label="T1-F4-05 layer3")
        assert_p2_tensor_close(out7_a, out7_g, mode="prefill", label="T1-F4-05 layer7")
        assert cids_after_second == cids_after_first
        assert cids_after_second < MAX_REGISTERED_CALLABLE_IDS
    finally:
        for h in (k3, v3, k7, v7):
            p2_npu_backend.free_buffer(h)
        free_attn_weight_handles(p2_npu_backend, w_l3_h)
        free_attn_weight_handles(p2_npu_backend, w_l7_h)
        runner.close()


# ===========================================================================
# F5: SwiGLU FFN & Residual Add
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f5_01_swiglu_mlp_cpu_golden_exact_formula() -> None:
    cfg = QWEN3_8_27B_FULL_CONFIG
    # Use reduced hidden/intermediate for fast CPU reference while testing exact formula on T=1, 16, 128.
    small_cfg = make_test_full_config(hidden_size=128, intermediate_size=256)
    w = make_synthetic_mlp_weights(small_cfg, seed=501)
    assert w.gate_proj.shape == (256, 128)
    assert w.up_proj.shape == (256, 128)
    assert w.down_proj.shape == (128, 256)
    assert cfg.intermediate_size == 17408

    for t in (1, 16, 128):
        x = _seed_bf16((t, small_cfg.hidden_size), seed=502 + t, scale=0.4)
        out = swiglu_mlp(x, w, compute_dtype=torch.float32)
        gate = F.linear(x.float(), w.gate_proj.float()).to(torch.bfloat16)
        up = F.linear(x.float(), w.up_proj.float()).to(torch.bfloat16)
        act = F.silu(gate) * up
        ref = F.linear(act.float(), w.down_proj.float()).to(torch.bfloat16)
        assert out.shape == (t, small_cfg.hidden_size)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, ref)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t1_f5_02_swiglu_mlp_npu_prefill_27b_dims(p2_npu_backend: DeviceBackend) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    w = make_synthetic_mlp_weights(cfg, seed=510)
    x = _seed_bf16((128, cfg.hidden_size), seed=511, scale=0.25)
    golden = swiglu_mlp(x, w, compute_dtype=torch.float32)

    runner = runner_cls(p2_npu_backend, cfg)
    try:
        actual = runner.swiglu_mlp(x, w)
        assert_p2_tensor_close(actual, golden, mode="prefill", core=True, label="T1-F5-02")
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t1_f5_03_swiglu_mlp_npu_t1_decode(p2_npu_backend: DeviceBackend) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    w = make_synthetic_mlp_weights(cfg, seed=512)
    x = _seed_bf16((1, cfg.hidden_size), seed=513, scale=0.25)
    golden = swiglu_mlp(x, w, compute_dtype=torch.float32)

    runner = runner_cls(p2_npu_backend, cfg)
    try:
        actual = runner.swiglu_mlp(x, w)
        assert_p2_tensor_close(actual, golden, mode="decode", label="T1-F5-03")
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t1_f5_04_residual_add_npu_prefill_and_decode(p2_npu_backend: DeviceBackend) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = runner_cls(p2_npu_backend, cfg)

    try:
        for t, mode in ((32, "prefill"), (1, "decode")):
            a = _seed_bf16((t, cfg.hidden_size), seed=520 + t, scale=0.5)
            b = _seed_bf16((t, cfg.hidden_size), seed=530 + t, scale=0.5)
            golden = (a.to(torch.float32) + b.to(torch.float32)).to(torch.bfloat16)
            actual = runner.residual_add(a, b)
            assert_p2_tensor_close(actual, golden, mode=mode, label=f"T1-F5-04 T={t}")
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t1_f5_05_cross_layer_ffn_weight_swap_reuses_program(p2_npu_backend: DeviceBackend) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    w0 = make_synthetic_mlp_weights(cfg, seed=540)
    w1 = make_synthetic_mlp_weights(cfg, seed=541)
    x = _seed_bf16((16, cfg.hidden_size), seed=542, scale=0.25)

    g0 = swiglu_mlp(x, w0, compute_dtype=torch.float32)
    g1 = swiglu_mlp(x, w1, compute_dtype=torch.float32)

    runner = runner_cls(p2_npu_backend, cfg)
    try:
        a0 = runner.swiglu_mlp(x, w0)
        cids_after_first = backend_registered_callable_count(p2_npu_backend)
        a1 = runner.swiglu_mlp(x, w1)
        cids_after_second = backend_registered_callable_count(p2_npu_backend)
        assert_p2_tensor_close(a0, g0, mode="prefill", label="T1-F5-05 layer0")
        assert_p2_tensor_close(a1, g1, mode="prefill", label="T1-F5-05 layer1")
        assert not torch.equal(to_torch_tensor(a0), to_torch_tensor(a1))
        assert cids_after_second == cids_after_first
        assert cids_after_second < MAX_REGISTERED_CALLABLE_IDS
    finally:
        runner.close()


# ===========================================================================
# F6: GDN Block & Cross-Layer Shared Program Execution (48 layers)
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f6_01_gdn_decoder_layer_cpu_prefill_plus_decode_equivalence() -> None:
    cfg = make_test_full_config()
    layer_w = GdnDecoderLayerWeights(
        norms=DecoderLayerNormWeights(
            input_layernorm=_seed_bf16((cfg.hidden_size,), seed=601, scale=0.05),
            post_attention_layernorm=_seed_bf16((cfg.hidden_size,), seed=602, scale=0.05),
        ),
        linear_attn=make_synthetic_gdn_weights(cfg.gdn_config, seed=603),
        mlp=make_synthetic_mlp_weights(cfg, seed=604),
    )
    x = _seed_bf16((22, cfg.hidden_size), seed=605, scale=0.25)
    out_full, state_full = gdn_decoder_layer_prefill(
        x, layer_w, cfg, GdnRequestState.zeros(cfg.gdn_config), gdn_compute_dtype=torch.float64, mlp_compute_dtype=torch.float64
    )

    out_p, st = gdn_decoder_layer_prefill(
        x[:17], layer_w, cfg, GdnRequestState.zeros(cfg.gdn_config), gdn_compute_dtype=torch.float64, mlp_compute_dtype=torch.float64
    )
    outs = [out_p]
    for step in range(5):
        od, st = gdn_decoder_layer_decode_step(
            x[17 + step : 18 + step],
            layer_w,
            cfg,
            st,
            gdn_compute_dtype=torch.float64,
            mlp_compute_dtype=torch.float64,
        )
        outs.append(od)
    stitched = torch.cat(outs, dim=0)
    assert_p2_tensor_close(stitched, out_full, mode="prefill", core=True, label="T1-F6-01 out")
    assert_p2_tensor_close(
        st.recurrent_state, state_full.recurrent_state, mode="decode", label="T1-F6-01 rec_state"
    )
    assert torch.allclose(st.conv_state, state_full.conv_state, rtol=1e-5, atol=1e-5)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f6_02_pypto_gdn_decode_prepare_compile_standalone_false_saves_cids() -> None:
    class _FakeProgram:
        def __init__(self, program_id: str) -> None:
            self.program_id = program_id
            self.compile_dir = f"fake_build/{program_id}"
            self.execution_path = "fake:tensormap_and_ringbuffer"
            self.is_registered = False

    class _FakeBackend(PyPTOBackend):
        def __init__(self) -> None:
            self.target = SimpleNamespace(runtime_kind="tensormap_and_ringbuffer")
            self.compiled: list[str] = []
            self.registered: list[str] = []

        def compile(self, spec: Any, callable_fn: Any, sample_args: Any, **kwargs: Any) -> _FakeProgram:
            self.compiled.append(spec.program_id)
            return _FakeProgram(spec.program_id)

        def register(self, program: _FakeProgram) -> _FakeProgram:
            program.is_registered = True
            self.registered.append(program.program_id)
            return program

    cfg_small = make_test_gdn_config()
    b_false = _FakeBackend()
    PyPTOGdnDecode(b_false, cfg_small).prepare(compile_standalone_units=False)
    assert len(b_false.compiled) == 1
    assert len(b_false.registered) == 1

    b_true = _FakeBackend()
    PyPTOGdnDecode(b_true, cfg_small).prepare(compile_standalone_units=True)
    assert len(b_true.compiled) == 3
    assert len(b_true.registered) == 3


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m3
def test_t1_f6_03_shared_gdn_executor_runs_multiple_layers_isolated(p2_npu_backend: DeviceBackend) -> None:
    shared_exec_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTOGdnSharedExecutor")
    cfg = QWEN3_8_27B_FULL_CONFIG
    executor = shared_exec_cls(p2_npu_backend, cfg)
    x = _seed_bf16((16, cfg.hidden_size), seed=610, scale=0.25)

    try:
        for layer_idx in (0, 1, 2):
            gdn_w = make_synthetic_gdn_weights(cfg.gdn_config, seed=620 + layer_idx)
            golden, _ = gdn_block_prefill(
                x, gdn_w, cfg.gdn_config, GdnRequestState.zeros(cfg.gdn_config), compute_dtype=torch.float64
            )
            actual = to_torch_tensor(executor.prefill_layer(layer_idx, x, gdn_w))
            assert_p2_tensor_close(actual, golden.to(torch.bfloat16), mode="prefill", label=f"T1-F6-03 L{layer_idx}")
    finally:
        executor.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m3
@pytest.mark.requires_p2_weights
def test_t1_f6_04_real_layer0_gdn_decoder_layer_npu(p2_npu_backend: DeviceBackend) -> None:
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    gdn_path = resolve_cached_layer0_gdn_path(required=True)
    p2_dir = resolve_p2_weights_dir(required=True)
    assert gdn_path is not None and p2_dir is not None

    cfg = QWEN3_8_27B_FULL_CONFIG
    gdn_w = load_gdn_layer_weights(gdn_path, cfg.gdn_config, strict_bf16=True)
    runner = dec_runner_cls(p2_npu_backend, cfg)
    x = _seed_bf16((16, cfg.hidden_size), seed=630, scale=0.25)

    norms_file = p2_dir / "layer0_norms.pt"
    mlp_file = p2_dir / "layer0_mlp.pt"
    norm_specs = expected_group_tensor_specs(cfg, "norms", layer=0)
    mlp_specs = expected_group_tensor_specs(cfg, "mlp", layer=0)
    prefix0 = "model.language_model.layers.0."

    def _pick_tensor(mapping: dict[str, torch.Tensor], full_name: str, short_name: str) -> torch.Tensor:
        if short_name in mapping:
            return mapping[short_name]
        if full_name in mapping:
            return mapping[full_name]
        pytest.fail(
            f"Missing Layer 0 tensor {full_name!r} (or {short_name!r}) in {p2_dir}",
            pytrace=False,
        )

    if norms_file.is_file() and mlp_file.is_file():
        norms_d = torch.load(norms_file, map_location="cpu", mmap=True, weights_only=True)
        mlp_d = torch.load(mlp_file, map_location="cpu", mmap=True, weights_only=True)
        if not isinstance(norms_d, dict) or not isinstance(mlp_d, dict):
            pytest.fail(f"Expected dict checkpoints in {norms_file} and {mlp_file}", pytrace=False)
        in_ln = _pick_tensor(norms_d, prefix0 + "input_layernorm.weight", "input_layernorm.weight")
        post_ln = _pick_tensor(
            norms_d, prefix0 + "post_attention_layernorm.weight", "post_attention_layernorm.weight"
        )
        gate_w = _pick_tensor(mlp_d, prefix0 + "mlp.gate_proj.weight", "gate_proj.weight")
        up_w = _pick_tensor(mlp_d, prefix0 + "mlp.up_proj.weight", "up_proj.weight")
        down_w = _pick_tensor(mlp_d, prefix0 + "mlp.down_proj.weight", "down_proj.weight")
        loaded_l0 = {
            prefix0 + "input_layernorm.weight": in_ln,
            prefix0 + "post_attention_layernorm.weight": post_ln,
            prefix0 + "mlp.gate_proj.weight": gate_w,
            prefix0 + "mlp.up_proj.weight": up_w,
            prefix0 + "mlp.down_proj.weight": down_w,
        }
        for spec in (*norm_specs, *mlp_specs):
            t = loaded_l0[spec.name]
            if tuple(t.shape) != spec.shape or t.dtype != spec.dtype:
                pytest.fail(
                    f"Invalid Layer 0 tensor {spec.name!r}: shape={tuple(t.shape)} dtype={t.dtype}, "
                    f"expected shape={spec.shape} dtype={spec.dtype}",
                    pytrace=False,
                )
        norms = DecoderLayerNormWeights(input_layernorm=in_ln, post_attention_layernorm=post_ln)
        mlp_w = MlpLayerWeights(gate_proj=gate_w, up_proj=up_w, down_proj=down_w)
    else:
        safetensor_files = sorted(p2_dir.glob("*.safetensors"))
        if not safetensor_files:
            pytest.fail(
                f"Real Layer 0 norms/MLP weights missing in {p2_dir}: expected layer0_norms.pt + "
                "layer0_mlp.pt or .safetensors shards (refusing silent synthetic fallback).",
                pytrace=False,
            )
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            pytest.fail(f"safetensors.torch required to extract Layer 0 weights: {exc}", pytrace=False)

        needed_specs = (*norm_specs, *mlp_specs)
        extracted: dict[str, torch.Tensor] = {}
        index_path = p2_dir / "model.safetensors.index.json"
        if index_path.is_file():
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            shard_names = sorted({wmap[s.name] for s in needed_specs if s.name in wmap})
            cand_shards = [p2_dir / sn for sn in shard_names if (p2_dir / sn).is_file()]
        else:
            cand_shards = safetensor_files

        for shard_path in cand_shards:
            shard_tensors = load_file(str(shard_path), device="cpu")
            for spec in needed_specs:
                if spec.name in shard_tensors and spec.name not in extracted:
                    extracted[spec.name] = shard_tensors[spec.name].clone()
            del shard_tensors
            if len(extracted) == len(needed_specs):
                break

        missing = [s.name for s in needed_specs if s.name not in extracted]
        if missing:
            pytest.fail(
                f"Missing real Layer 0 tensors in {p2_dir} safetensors shards: {missing}",
                pytrace=False,
            )
        for spec in needed_specs:
            t = extracted[spec.name]
            if tuple(t.shape) != spec.shape or t.dtype != spec.dtype:
                pytest.fail(
                    f"Invalid Layer 0 tensor {spec.name!r}: shape={tuple(t.shape)} dtype={t.dtype}, "
                    f"expected shape={spec.shape} dtype={spec.dtype}",
                    pytrace=False,
                )
        norms = DecoderLayerNormWeights(
            input_layernorm=extracted[prefix0 + "input_layernorm.weight"],
            post_attention_layernorm=extracted[prefix0 + "post_attention_layernorm.weight"],
        )
        mlp_w = MlpLayerWeights(
            gate_proj=extracted[prefix0 + "mlp.gate_proj.weight"],
            up_proj=extracted[prefix0 + "mlp.up_proj.weight"],
            down_proj=extracted[prefix0 + "mlp.down_proj.weight"],
        )

    layer_w = GdnDecoderLayerWeights(norms=norms, linear_attn=gdn_w, mlp=mlp_w)
    golden, _ = gdn_decoder_layer_prefill(
        x, layer_w, cfg, GdnRequestState.zeros(cfg.gdn_config), gdn_compute_dtype=torch.float64
    )
    try:
        actual = to_torch_tensor(runner.run_gdn_layer_prefill(x, layer_w))
        assert_p2_tensor_close(
            actual,
            golden,
            mode="prefill",
            max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
            label="T1-F6-04 real L0 GDN",
        )
    finally:
        runner.close()
        del layer_w, norms, mlp_w, gdn_w
        release_host_memory()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m3
def test_t1_f6_05_p1_gdn_runner_no_regression_on_npu(p2_npu_backend: DeviceBackend) -> None:
    from ail.backends.pypto.gdn_runner import PyPTOGdnRunner
    from ail.models.qwen3_8_gdn.golden import gdn_block_decode_step, gdn_block_prefill

    # Also confirm M3 module exists when running M3 regression gate.
    require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")

    cfg = make_test_gdn_config(
        hidden_size=256,
        num_value_heads=16,
        num_key_heads=8,
        key_head_dim=32,
        value_head_dim=32,
        conv_kernel_dim=4,
        chunk_size=16,
    )
    weights = make_synthetic_gdn_weights(cfg, seed=640)
    runner = PyPTOGdnRunner(p2_npu_backend, cfg, weights, runtime="tensormap_and_ringbuffer")
    slot = runner.alloc_slot(0)
    x = _seed_bf16((16, cfg.hidden_size), seed=641, scale=0.25)
    x_d = _seed_bf16((1, cfg.hidden_size), seed=642, scale=0.25)

    g_pre, g_state = gdn_block_prefill(x, weights, cfg, GdnRequestState.zeros(cfg), compute_dtype=torch.float64)
    g_dec, _ = gdn_block_decode_step(x_d, weights, cfg, g_state, compute_dtype=torch.float64)

    res_pre = runner.prefill(slot, x)
    res_dec = runner.decode_step(slot, x_d)
    assert_p2_tensor_close(res_pre, g_pre.to(torch.bfloat16), mode="prefill", label="T1-F6-05 P1 prefill")
    assert_p2_tensor_close(res_dec, g_dec.to(torch.bfloat16), mode="decode", label="T1-F6-05 P1 decode")
    runner.reset_slot(slot)
    assert runner.slot_metadata(slot)["seq_pos"] == 0
    runner.free_slot(slot)
    runner.close()


# ===========================================================================
# F7: Single-Request State, Capacity, Reset & Poisoning
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f7_01_request_state_zeros_allocates_exact_48_gdn_and_16_kv_layers() -> None:
    state = Qwen38RequestState.zeros(QWEN3_8_27B_FULL_CONFIG, max_seq=DEFAULT_P2_MAX_SEQ)
    assert len(state.conv_states) == 48
    assert len(state.recurrent_states) == 48
    assert len(state.k_caches) == 16
    assert len(state.v_caches) == 16
    assert state.seq_pos == 0
    assert state.is_valid is True

    sample_conv = state.conv_states[0]
    sample_rec = state.recurrent_states[0]
    sample_k = state.k_caches[3]
    assert sample_conv.shape == (3, 10240) and sample_conv.dtype == torch.float32
    assert sample_rec.shape == (48, 128, 128) and sample_rec.dtype == torch.float32
    assert sample_k.shape == (512, 4, 256) and sample_k.dtype == torch.bfloat16


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f7_02_memory_bytes_breakdown_exact_accounting() -> None:
    for max_seq in (MIN_P2_MAX_SEQ, DEFAULT_P2_MAX_SEQ):
        st = Qwen38RequestState.zeros(QWEN3_8_27B_FULL_CONFIG, max_seq=max_seq)
        bd = st.memory_bytes_breakdown()
        expected_conv = 48 * 3 * 10240 * 4
        expected_rec = 48 * 48 * 128 * 128 * 4
        expected_k = 16 * max_seq * 4 * 256 * 2
        assert bd["conv_states_bytes"] == expected_conv
        assert bd["recurrent_states_bytes"] == expected_rec
        assert bd["total_gdn_state_bytes"] == expected_conv + expected_rec
        assert bd["k_caches_bytes"] == expected_k
        assert bd["v_caches_bytes"] == expected_k
        assert bd["kv_caches_bytes"] == 2 * expected_k
        assert bd["total_state_bytes"] == expected_conv + expected_rec + 2 * expected_k


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f7_03_to_buffer_specs_produces_128_backend_neutral_specs() -> None:
    specs = Qwen38StateSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_seq=DEFAULT_P2_MAX_SEQ).to_buffer_specs()
    assert len(specs) == 48 * 2 + 16 * 2 == 128
    assert all(isinstance(s, BufferSpec) for s in specs.values())
    assert all(s.role == "state" and s.zero_init is True for s in specs.values())
    assert specs["layer_0.conv_state"].dtype == "fp32"
    assert specs["layer_3.k_cache"].shape == (512, 4, 256)
    assert specs["layer_3.k_cache"].dtype == "bf16"


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f7_04_state_clone_deep_copies_all_64_layers(tiny_full_cfg: Qwen38FullConfig) -> None:
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ, slot_id=1)
    st.conv_states[0].fill_(1.25)
    st.recurrent_states[2].fill_(-2.5)
    st.k_caches[3].fill_(0.5)
    st.v_caches[3].fill_(0.75)
    st.seq_pos = 19

    cloned = st.clone(slot_id=7)
    st.reset()

    assert cloned.slot_id == 7
    assert cloned.seq_pos == 19
    assert float(cloned.conv_states[0].min()) == 1.25
    assert float(cloned.recurrent_states[2].min()) == -2.5
    assert float(cloned.k_caches[3].min()) == 0.5
    assert float(cloned.v_caches[3].min()) == 0.75
    assert st.seq_pos == 0
    assert float(st.conv_states[0].abs().max()) == 0.0
    assert float(st.k_caches[3].abs().max()) == 0.0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f7_05_state_reset_clears_buffers_and_restores_validity(tiny_full_cfg: Qwen38FullConfig) -> None:
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    st.seq_pos = 64
    st.conv_states[1].fill_(3.0)
    st.v_caches[3].fill_(1.0)
    st.invalidate("simulated failure")
    assert st.is_valid is False

    st.reset()
    assert st.seq_pos == 0
    assert st.is_valid is True
    assert st.invalid_reason is None
    assert float(st.conv_states[1].abs().max()) == 0.0
    assert float(st.v_caches[3].abs().max()) == 0.0
    st.check_capacity(1)


# ===========================================================================
# F8: Generalized HTTP 206 Range Weight Planner/Fetcher & Preflight
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f8_01_p2_option_a_b_and_p2_1_weight_budgets() -> None:
    budgets = compute_p2_weight_budgets(QWEN3_8_27B_FULL_CONFIG, cached_layer0_gdn=True)
    assert budgets["text_only_tensor_count"] == 851
    assert budgets["text_only_total_bytes"] == 53_791_996_928
    assert budgets["cached_layer0_gdn_tensors"] == 9
    assert budgets["cached_layer0_gdn_bytes"] == 231_752_128
    assert budgets["p2_1_net_new_tensors"] == 842
    assert budgets["p2_1_net_new_bytes"] == 53_560_244_800
    assert budgets["p2_0_option_a_tensors"] == 16
    assert budgets["p2_0_option_a_bytes"] == 1_279_304_704
    assert budgets["p2_0_option_b_tensors"] == 44
    assert budgets["p2_0_option_b_bytes"] == 2_812_397_440
    assert budgets["p2_0_option_a_gib"] < 1.5
    assert budgets["p2_0_option_b_gib"] < 3.0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f8_02_plan_range_coalesces_only_within_1mib_gap() -> None:
    shard = "model-00001-of-00018.safetensors"
    n1 = "model.language_model.layers.0.input_layernorm.weight"
    n2 = "model.language_model.layers.0.post_attention_layernorm.weight"
    n_mid = "model.language_model.layers.0.mlp.gate_proj.weight"

    # Separate two 5120-element BF16 norm tensors (10 KiB each) by a >1 MiB intervening tensor.
    gap_span = 10_240 + (2 << 20)
    wmap = {n1: shard, n_mid: shard, n2: shard}
    headers = {
        shard: {
            n1: {"dtype": "BF16", "shape": [5120], "data_offsets": [0, 10_240]},
            n_mid: {"dtype": "BF16", "shape": [1024, 1024], "data_offsets": [10_240, 10_240 + (2 << 20)]},
            n2: {"dtype": "BF16", "shape": [5120], "data_offsets": [gap_span, gap_span + 10_240]},
        }
    }
    plan = plan_range_from_headers(weight_map=wmap, shard_headers=headers, group="norms", layer=0)
    assert plan.range_count == 2
    assert plan.total_tensor_bytes == 20_480
    assert plan.total_range_bytes == 20_480


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f8_03_fetch_hf_group_range_slice_writes_tensors_and_manifest(tmp_path: Path) -> None:
    q_norm = _seed_bf16((16,), seed=801, scale=0.1)
    k_norm = _seed_bf16((16,), seed=802, scale=0.1)
    prefix = "model.language_model.layers.3.self_attn."
    shard = "shard-00001.safetensors"
    blob, _, _ = build_in_memory_safetensors_shard(
        {prefix + "q_norm.weight": q_norm, prefix + "k_norm.weight": k_norm}
    )
    wmap = {prefix + "q_norm.weight": shard, prefix + "k_norm.weight": shard}
    http_get, calls = make_mock_hf_http_get({shard: blob}, wmap)

    out_pt = tmp_path / "l3_norms.pt"
    manifest_p = tmp_path / "l3_norms.manifest.json"
    manifest = fetch_hf_group_range_slice(
        out_pt,
        group="self_attn",
        layer=3,
        http_get=http_get,
        manifest_path=manifest_p,
        min_free_margin_bytes=0,
        strip_prefix=prefix,
    )
    loaded = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert torch.equal(loaded["q_norm.weight"], q_norm)
    assert torch.equal(loaded["k_norm.weight"], k_norm)
    assert manifest["rangeCount"] == 1
    assert manifest["totalRangeBytes"] == 64
    assert len(manifest["outputSha256"]) == 64
    assert manifest_p.is_file()
    assert len(calls) >= 4


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f8_04_check_disk_space_preflight_passes_with_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_usage = SimpleNamespace(total=10_000_000, used=2_000_000, free=8_000_000)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: fake_usage)
    info = check_disk_space_preflight(tmp_path, required_bytes=2_000_000, min_free_margin_bytes=1_000_000)
    assert info["total_bytes"] == 10_000_000
    assert info["free_bytes"] == 8_000_000
    assert info["required_bytes"] == 2_000_000
    assert info["min_free_margin_bytes"] == 1_000_000


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f8_05_expected_group_tensor_specs_covers_all_9_valid_groups() -> None:
    cfg = QWEN3_8_27B_FULL_CONFIG
    expected_counts = {
        "linear_attn": (0, 9),
        "self_attn": (3, 6),
        "mlp": (0, 3),
        "norms": (0, 2),
        "full_layer": (0, 14),
        "embed_tokens": (None, 1),
        "lm_head": (None, 1),
        "final_norm": (None, 1),
        "text_only": (None, 851),
    }
    assert set(expected_counts) == set(VALID_WEIGHT_GROUPS)
    for grp, (layer, count) in expected_counts.items():
        specs = expected_group_tensor_specs(cfg, grp, layer=layer)
        assert len(specs) == count
        assert all(s.dtype == torch.bfloat16 for s in specs)
    assert len(expected_group_tensor_specs(cfg, "full_layer", layer=3)) == 11


# ===========================================================================
# F9: Pure-Python Qwen2 BPE Tokenizer & Chat Formatting
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f9_01_bytes_to_unicode_exact_256_bijection() -> None:
    b2u = bytes_to_unicode()
    assert len(b2u) == 256
    assert set(b2u.keys()) == set(range(256))
    assert len(set(b2u.values())) == 256


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f9_02_qwen2_pretokenize_contractions_digits_punct_whitespace() -> None:
    toks = qwen2_pretokenize("Hello, world! I'm testing 123.\n  end")
    assert toks == [
        "Hello",
        ",",
        " world",
        "!",
        " I",
        "'m",
        " testing",
        " ",
        "1",
        "2",
        "3",
        ".\n",
        " ",
        " end",
    ]


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f9_03_tokenizer_encode_decode_roundtrip_and_skip_special(
    synthetic_tokenizer: Qwen38Tokenizer,
) -> None:
    sample = "<|im_start|>hello world! def fib():<|im_end|><|endoftext|>"
    ids = synthetic_tokenizer.encode(sample)
    assert ids[0] == IM_START_TOKEN_ID
    assert IM_END_TOKEN_ID in ids
    assert ENDOFTEXT_TOKEN_ID in ids
    assert synthetic_tokenizer.decode(ids, skip_special_tokens=False) == sample
    assert synthetic_tokenizer.decode(ids, skip_special_tokens=True) == "hello world! def fib():"


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f9_04_tokenizer_from_files_matches_from_vocab_merges(
    tmp_path: Path, synthetic_tokenizer: Qwen38Tokenizer
) -> None:
    merges_list = [f"{a} {b}" for (a, b), _ in sorted(synthetic_tokenizer.bpe_ranks.items(), key=lambda kv: kv[1])]
    tj_path = tmp_path / "tokenizer.json"
    tc_path = tmp_path / "tokenizer_config.json"
    tj_path.write_text(
        json.dumps(
            {
                "model": {"vocab": synthetic_tokenizer.vocab, "merges": merges_list},
                "added_tokens": [
                    {"id": tid, "content": content, "special": True}
                    for content, tid in synthetic_tokenizer.added_tokens.items()
                ],
            }
        ),
        encoding="utf-8",
    )
    tc_path.write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "bos_token": None,
                "added_tokens_decoder": {
                    str(tid): {"content": content, "special": True}
                    for content, tid in synthetic_tokenizer.added_tokens.items()
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = Qwen38Tokenizer.from_files(tj_path, tc_path)
    sample = "<|im_start|>user\nhello world<|im_end|>"
    assert loaded.vocab_size == synthetic_tokenizer.vocab_size
    assert loaded.eos_token_ids == synthetic_tokenizer.eos_token_ids
    assert loaded.pad_token_id == synthetic_tokenizer.pad_token_id
    assert loaded.encode(sample) == synthetic_tokenizer.encode(sample)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f9_05_format_chat_prompt_system_and_thinking_modes() -> None:
    p_no_think = format_chat_prompt("Hi", system_prompt="Sys", enable_thinking=False)
    assert (
        p_no_think
        == "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    p_think = format_chat_prompt("Solve x", enable_thinking=True)
    assert p_think == "<|im_start|>user\nSolve x<|im_end|>\n<|im_start|>assistant\n<think>\n"


# ===========================================================================
# F10: Shared Callable Budget & Resident HBM Spec
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f10_01_default_p2_callable_ledger_23_within_budget() -> None:
    ledger = build_default_p2_callable_ledger(QWEN3_8_27B_FULL_CONFIG)
    assert ledger.total_callables == 23
    assert ledger.total_callables <= TARGET_P2_CALLABLE_BUDGET == 25
    assert ledger.total_callables < MAX_REGISTERED_CALLABLE_IDS == 64
    assert ledger.remaining_headroom == 41
    ledger.assert_within_budget(enforce_target=True)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f10_02_callable_ledger_component_and_mode_breakdown() -> None:
    ledger = build_default_p2_callable_ledger(QWEN3_8_27B_FULL_CONFIG)
    assert ledger.counts_by_component() == {
        "embed": 1,
        "norm": 2,
        "gdn": 9,
        "attn": 6,
        "ffn": 4,
        "lm_head": 1,
    }
    assert ledger.counts_by_mode() == {
        "prefill": 11,
        "decode": 10,
        "shared": 2,
    }


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f10_03_shared_activation_workspace_16_buffers() -> None:
    ws = SharedActivationWorkspaceSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_tokens=128)
    buf_specs = ws.to_buffer_specs()
    assert len(buf_specs) == 16
    assert ws.total_bytes() > 0
    # Shared workspace must be O(T_chunk) not 64x per-layer.
    assert ws.total_bytes() < 64 * 1024 * 1024
    assert buf_specs["hidden"].shape == (128, 5120)
    assert buf_specs["logits_t1"].shape == (1, 248320)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f10_04_hbm_residency_budget_fits_single_128gib_ascend950pr() -> None:
    hbm = compute_hbm_residency_budget(QWEN3_8_27B_FULL_CONFIG, max_seq=512)
    assert hbm.device_hbm_bytes == ASCEND950_PR_HBM_BYTES
    assert hbm.resident_weights_bytes == 53_791_996_928
    assert hbm.fits_single_card is True
    assert hbm.free_headroom_bytes > 50 * (1024 ** 3)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f10_05_idempotent_reregistration_in_callable_ledger() -> None:
    ledger = CallableBudgetLedger()
    entry = CallableBudgetEntry("rmsnorm_zero_centered_prefill", "prefill", "norm", "shared", 129)
    ledger.register_callable(entry)
    ledger.register_callable(entry)
    assert ledger.total_callables == 1


# ===========================================================================
# F11: Full 64-Layer Model Prefill, Continuous Decode, Argmax & Generation
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.cpu
def test_t1_f11_01_cpu_llla_full_model_prefill_vs_decode_equivalence(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    token_ids = [5, 19, 42, 7, 100, 12, 88, 3, 77, 15, 29, 64, 91, 2, 18, 55, 66, 77, 88, 99]
    logits_all, st_all = qwen3_8_forward_prefill(
        token_ids,
        tiny_model_weights,
        tiny_full_cfg,
        Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ),
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )

    st_step = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ, slot_id=1)
    logits_p, st_step = qwen3_8_forward_prefill(
        token_ids[:15],
        tiny_model_weights,
        tiny_full_cfg,
        st_step,
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )
    dec_list = []
    for tok in token_ids[15:]:
        ld, st_step = qwen3_8_forward_decode_step(
            tok,
            tiny_model_weights,
            tiny_full_cfg,
            st_step,
            gdn_compute_dtype=torch.float64,
            attn_mlp_compute_dtype=torch.float64,
        )
        dec_list.append(ld)
    stitched = torch.cat([logits_p, *dec_list], dim=0)
    assert st_all.seq_pos == 20
    assert st_step.seq_pos == 20
    metrics = assert_p2_logits_close(stitched, logits_all, label="T1-F11-01")
    assert metrics["max_abs"] == 0.0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t1_f11_02_token_io_embed_and_lm_head_npu(p2_npu_backend: DeviceBackend) -> None:
    token_io_cls = require_p2_symbol("ail.backends.pypto.token_io", "PyPTOTokenIO")
    cfg = QWEN3_8_27B_FULL_CONFIG
    token_io = token_io_cls(p2_npu_backend, cfg)
    embed_w: torch.Tensor | None = None
    lm_head_w: torch.Tensor | None = None
    try:
        cases = (([1, 42, 1024, 248045], "prefill"), ([42], "decode"))
        embed_w = _seed_bf16((cfg.vocab_size, cfg.hidden_size), seed=1101, scale=0.02)
        hidden_cases: list[tuple[torch.Tensor, str, int]] = []
        for ids_list, mode in cases:
            ids = torch.tensor(ids_list, dtype=torch.long)
            g_emb = F.embedding(ids, embed_w)
            a_emb = to_torch_tensor(token_io.embed_tokens(ids, embed_w))
            assert_p2_tensor_close(a_emb, g_emb, mode=mode, label=f"T1-F11-02 embed T={len(ids_list)}")
            hidden_cases.append((g_emb[-1:].clone(), mode, len(ids_list)))
        del embed_w
        embed_w = None
        release_host_memory()

        lm_head_w = _seed_bf16((cfg.vocab_size, cfg.hidden_size), seed=1102, scale=0.02)
        for hidden, _mode, t_len in hidden_cases:
            g_logits = chunked_fp32_lm_head(hidden, lm_head_w)
            a_logits = to_torch_tensor(token_io.lm_head(hidden, lm_head_w))
            assert_p2_logits_close(a_logits, g_logits, label=f"T1-F11-02 lm_head T={t_len}")
    finally:
        token_io.close()
        del embed_w, lm_head_w
        release_host_memory()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t1_f11_03_full_64_layer_runner_prefill_t128_npu(full_64l_e2e_session: dict[str, Any]) -> None:
    cfg: Qwen38FullConfig = full_64l_e2e_session["cfg"]
    runner = full_64l_e2e_session["runner"]
    weights_dir: Path = full_64l_e2e_session["weights_dir"]

    runner.reset()
    prompt_ids = [IM_START_TOKEN_ID] + [100 + (i % 500) for i in range(126)] + [IM_END_TOKEN_ID]
    logits = to_torch_tensor(runner.prefill(prompt_ids))
    assert logits.shape[-1] == cfg.vocab_size
    assert torch.isfinite(logits).all()

    golden_res, _ = stream_cpu_golden_requests(
        weights_dir,
        cfg,
        {"t128": {"prefill_ids": prompt_ids, "decode_ids": (), "max_seq": DEFAULT_P2_MAX_SEQ}},
        verify_sha256=False,
        include_bf16=True,
    )
    assert_p2_64l_dual_logits_close(
        logits,
        golden_res["t128"]["prefill_logits_bf16"],
        golden_res["t128"]["prefill_logits"],
        is_decode=False,
        label="T1-F11-03 64L prefill T=128",
    )


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t1_f11_04_full_64_layer_runner_32_step_continuous_decode_npu(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    cfg: Qwen38FullConfig = full_64l_e2e_session["cfg"]
    backend: DeviceBackend = full_64l_e2e_session["backend"]
    runner = full_64l_e2e_session["runner"]
    weights_dir: Path = full_64l_e2e_session["weights_dir"]

    runner.reset()
    prompt_ids = [IM_START_TOKEN_ID, 25, 88, 314, 159, IM_END_TOKEN_ID]
    prefill_logits = to_torch_tensor(runner.prefill(prompt_ids))

    stats_before = dict(backend.stats())
    next_tok = int(torch.argmax(prefill_logits[-1]).item())
    dec_inputs: list[int] = []
    dec_logits: list[torch.Tensor] = []
    for _ in range(32):
        dec_inputs.append(next_tok)
        step_logits = to_torch_tensor(runner.decode_step(next_tok))
        assert step_logits.shape[-1] == cfg.vocab_size
        assert torch.isfinite(step_logits).all()
        dec_logits.append(step_logits)
        next_tok = int(torch.argmax(step_logits[-1]).item())

    stats_after = dict(backend.stats())
    summary = runner.profile_summary()
    assert summary["seq_pos"] == len(prompt_ids) + 32
    # Weights remain resident: H2D bytes per decode step must stay minimal (token ID / scalar only).
    delta_h2d = int(stats_after.get("h2d_bytes", 0)) - int(stats_before.get("h2d_bytes", 0))
    assert delta_h2d < 1024 * 1024

    golden_res, _ = stream_cpu_golden_requests(
        weights_dir,
        cfg,
        {
            "dec32": {
                "prefill_ids": prompt_ids,
                "decode_ids": dec_inputs[:8],
                "max_seq": DEFAULT_P2_MAX_SEQ,
            }
        },
        verify_sha256=False,
        include_bf16=True,
    )
    assert_p2_64l_dual_logits_close(
        prefill_logits,
        golden_res["dec32"]["prefill_logits_bf16"],
        golden_res["dec32"]["prefill_logits"],
        is_decode=False,
        label="T1-F11-04 64L prefill",
    )
    for step in range(8):
        assert_p2_64l_dual_logits_close(
            dec_logits[step],
            golden_res["dec32"]["decode_logits_bf16"][step],
            golden_res["dec32"]["decode_logits"][step],
            is_decode=True,
            label=f"T1-F11-04 64L decode step={step}",
        )


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier1
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t1_f11_05_full_64_layer_runner_profile_summary_contract(full_64l_e2e_session: dict[str, Any]) -> None:
    runner = full_64l_e2e_session["runner"]
    runner.reset()
    runner.prefill([IM_START_TOKEN_ID, 42, 43, IM_END_TOKEN_ID])
    runner.decode_step(44)

    summary = runner.profile_summary()
    required_keys = {
        "resident_weights_bytes",
        "resident_gdn_state_bytes",
        "resident_kv_cache_bytes",
        "shared_workspace_bytes",
        "registered_callable_count",
        "prefill_latency_ms",
        "decode_latency_ms",
        "tokens_per_sec",
    }
    missing = required_keys - set(summary)
    assert not missing, f"profile_summary() missing required keys: {sorted(missing)}"
    assert int(summary["registered_callable_count"]) < MAX_REGISTERED_CALLABLE_IDS
