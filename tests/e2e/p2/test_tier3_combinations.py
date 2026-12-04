"""Tier 3: Cross-Feature Pairwise & Multi-Feature Combinations (16 scenarios / 20 functions)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from ail.backends.pypto.attn_runner import (
    alloc_attn_weight_handles,
    free_attn_weight_handles,
)
from ail.backends.pypto.checkpoint import release_host_memory
from ail.backends.pypto.p2_contracts import (
    MAX_REGISTERED_CALLABLE_IDS,
    Qwen38DeviceStateSpec,
    SharedActivationWorkspaceSpec,
    build_default_p2_callable_ledger,
    compute_hbm_residency_budget,
)
from ail.contracts import DeviceBackend
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    QWEN3_8_27B_FULL_CONFIG,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_logits_metrics,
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
)
from ail.models.qwen3_8_gdn.full_weights import (
    FULL_MODEL_TEXT_TENSOR_COUNT,
    AttnDecoderLayerWeights,
    DecoderLayerNormWeights,
    FullAttnLayerWeights,
    GdnDecoderLayerWeights,
    compute_p2_weight_budgets,
    expected_group_tensor_specs,
    fetch_hf_group_range_slice,
    make_synthetic_full_attn_weights,
    make_synthetic_mlp_weights,
    make_synthetic_model_weights,
    plan_range_from_headers,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.tokenizer import (
    IM_END_TOKEN_ID,
    IM_START_TOKEN_ID,
    Qwen38Tokenizer,
    format_chat_prompt,
)
from ail.models.qwen3_8_gdn.weights import make_synthetic_gdn_weights

from .conftest import (
    alloc_kv_cache_pair,
    assert_p2_logits_close,
    assert_p2_tensor_close,
    backend_registered_callable_count,
    build_in_memory_safetensors_shard,
    make_mock_hf_http_get,
    require_p2_symbol,
    resolve_p2_weights_dir,
    resolve_survey_2_dir,
    to_torch_tensor,
)


def _seed_bf16(shape: tuple[int, ...], *, seed: int, scale: float = 0.25) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_01_f6_x_f4_llla_hybrid_state_threading_cpu(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    token_ids = [(i * 5 + 1) % tiny_full_cfg.vocab_size for i in range(24)]
    logits_full, st_full = qwen3_8_forward_prefill(
        token_ids,
        tiny_model_weights,
        tiny_full_cfg,
        Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ),
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )

    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ, slot_id=2)
    lp, st = qwen3_8_forward_prefill(
        token_ids[:19],
        tiny_model_weights,
        tiny_full_cfg,
        st,
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )
    decs = []
    for tok in token_ids[19:]:
        ld, st = qwen3_8_forward_decode_step(
            tok,
            tiny_model_weights,
            tiny_full_cfg,
            st,
            gdn_compute_dtype=torch.float64,
            attn_mlp_compute_dtype=torch.float64,
        )
        decs.append(ld)
    stitched = torch.cat([lp, *decs], dim=0)
    assert eval_logits_metrics(stitched, logits_full)["max_abs"] == 0.0
    for idx in tiny_full_cfg.linear_layer_indices:
        assert torch.allclose(st.conv_states[idx], st_full.conv_states[idx], rtol=1e-5, atol=1e-5)
        assert torch.allclose(st.recurrent_states[idx], st_full.recurrent_states[idx], rtol=1e-5, atol=1e-5)
    for idx in tiny_full_cfg.full_attention_layer_indices:
        assert torch.equal(st.k_caches[idx][:24], st_full.k_caches[idx][:24])
        assert torch.equal(st.v_caches[idx][:24], st_full.v_caches[idx][:24])


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m3
def test_t3_02_f6_x_f4_llla_mixed_model_execution_npu(p2_npu_backend: DeviceBackend) -> None:
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    alloc_layers_fn = require_p2_symbol("ail.backends.pypto.decoder_layer", "alloc_decoder_layer_weights")
    free_layer_fn = require_p2_symbol("ail.backends.pypto.decoder_layer", "free_resident_layer_weights")
    cfg_4 = make_test_full_config(
        hidden_size=QWEN3_8_27B_FULL_CONFIG.hidden_size,
        intermediate_size=QWEN3_8_27B_FULL_CONFIG.intermediate_size,
        num_attention_heads=QWEN3_8_27B_FULL_CONFIG.num_attention_heads,
        num_key_value_heads=QWEN3_8_27B_FULL_CONFIG.num_key_value_heads,
        head_dim=QWEN3_8_27B_FULL_CONFIG.head_dim,
        linear_num_value_heads=QWEN3_8_27B_FULL_CONFIG.gdn_config.linear_num_value_heads,
        linear_num_key_heads=QWEN3_8_27B_FULL_CONFIG.gdn_config.linear_num_key_heads,
        linear_key_head_dim=QWEN3_8_27B_FULL_CONFIG.gdn_config.linear_key_head_dim,
        linear_value_head_dim=QWEN3_8_27B_FULL_CONFIG.gdn_config.linear_value_head_dim,
        chunk_size=64,
        vocab_size=256,
    )
    weights = make_synthetic_model_weights(cfg_4, seed=3002)
    runner = dec_runner_cls(p2_npu_backend, cfg_4, prefill_chunk_tokens=64, max_seq=MIN_P2_MAX_SEQ)
    res_layers = tuple(alloc_layers_fn(p2_npu_backend, lw, cfg_4) for lw in weights.layers)
    state = runner.alloc_model_state(cfg_4.layer_types, max_seq=MIN_P2_MAX_SEQ)

    try:
        runner.prepare(prefill=True, decode=True, max_seq=MIN_P2_MAX_SEQ)
        x_pre = _seed_bf16((19, cfg_4.hidden_size), seed=3003, scale=0.25)
        gdn_states = {i: GdnRequestState.zeros(cfg_4.gdn_config) for i in cfg_4.linear_layer_indices}
        kc = torch.zeros((MIN_P2_MAX_SEQ, cfg_4.num_key_value_heads, cfg_4.head_dim), dtype=torch.bfloat16)
        vc = torch.zeros_like(kc)

        g_cur = x_pre
        for i, lw in enumerate(weights.layers):
            if isinstance(lw, GdnDecoderLayerWeights):
                g_cur, gdn_states[i] = gdn_decoder_layer_prefill(
                    g_cur, lw, cfg_4, gdn_states[i], gdn_compute_dtype=torch.float64, mlp_compute_dtype=torch.float32
                )
            else:
                g_cur, kc, vc = attn_decoder_layer_prefill(
                    g_cur, lw, cfg_4, kc, vc, seq_pos=0, compute_dtype=torch.float32
                )

        a_out = to_torch_tensor(runner.prefill_layers(x_pre, res_layers, state))
        assert_p2_tensor_close(a_out, g_cur, mode="prefill", label="T3-02 LLLA prefill")

        for step in range(8):
            pos = 19 + step
            x_d = _seed_bf16((1, cfg_4.hidden_size), seed=3010 + step, scale=0.25)
            g_d = x_d
            for i, lw in enumerate(weights.layers):
                if isinstance(lw, GdnDecoderLayerWeights):
                    g_d, gdn_states[i] = gdn_decoder_layer_decode_step(
                        g_d, lw, cfg_4, gdn_states[i], gdn_compute_dtype=torch.float64, mlp_compute_dtype=torch.float32
                    )
                else:
                    g_d, kc, vc = attn_decoder_layer_decode_step(
                        g_d, lw, cfg_4, kc, vc, seq_pos=pos, compute_dtype=torch.float32
                    )
            a_d = to_torch_tensor(runner.decode_step_layers(x_d, res_layers, state))
            assert_p2_tensor_close(a_d, g_d, mode="decode", label=f"T3-02 LLLA decode step={step}")
    finally:
        runner.free_model_state(state)
        for rw in res_layers:
            free_layer_fn(p2_npu_backend, rw)
        runner.close()
        del weights
        release_host_memory()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t3_03_f4_x_f7_full_attn_reset_and_request2_isolation_npu(
    p2_npu_backend: DeviceBackend,
) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=3003)
    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)

    x_a = _seed_bf16((25, cfg.hidden_size), seed=3010, scale=0.25)
    x_b = _seed_bf16((21, cfg.hidden_size), seed=3011, scale=0.35)

    try:
        runner.forward_prefill(x_a[:19], weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=0)
        for step in range(6):
            runner.forward_decode_step(
                x_a[19 + step : 20 + step], weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=19 + step
            )

        # Reset KV caches and run Request B; must match fresh Request B with zero bleed from A.
        p2_npu_backend.reset_buffer(k_buf, 0.0)
        p2_npu_backend.reset_buffer(v_buf, 0.0)
        out_b_pre = to_torch_tensor(
            runner.forward_prefill(x_b[:17], weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=0)
        )
        out_b_dec = [
            to_torch_tensor(
                runner.forward_decode_step(
                    x_b[17 + s : 18 + s], weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=17 + s
                )
            )
            for s in range(4)
        ]

        kc_fresh = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        vc_fresh = torch.zeros_like(kc_fresh)
        g_b_pre, kc_fresh, vc_fresh = full_attn_prefill(
            x_b[:17], weights, cfg, kc_fresh, vc_fresh, seq_pos=0, compute_dtype=torch.float32
        )
        assert_p2_tensor_close(out_b_pre, g_b_pre, mode="prefill", label="T3-03 req B prefill")
        for s in range(4):
            g_b_d, kc_fresh, vc_fresh = full_attn_decode_step(
                x_b[17 + s : 18 + s], weights, cfg, kc_fresh, vc_fresh, seq_pos=17 + s, compute_dtype=torch.float32
            )
            assert_p2_tensor_close(out_b_dec[s], g_b_d, mode="decode", label=f"T3-03 req B decode {s}")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_04a_f11_x_f7_llla_reset_and_request2_isolation_cpu(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    req1 = [3, 14, 15, 92, 65, 35, 89, 79]
    req2 = [200, 150, 100, 50, 25, 12]

    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    l1_a, st = qwen3_8_forward_prefill(req1, tiny_model_weights, tiny_full_cfg, st)
    d1_a, st = qwen3_8_forward_decode_step(int(torch.argmax(l1_a[-1]).item()), tiny_model_weights, tiny_full_cfg, st)

    st.reset()
    l2_after, st = qwen3_8_forward_prefill(req2, tiny_model_weights, tiny_full_cfg, st)
    l2_fresh, _ = qwen3_8_forward_prefill(
        req2, tiny_model_weights, tiny_full_cfg, Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    )
    assert float((l2_after - l2_fresh).abs().max().item()) == 0.0

    st.reset()
    l1_b, st = qwen3_8_forward_prefill(req1, tiny_model_weights, tiny_full_cfg, st)
    d1_b, st = qwen3_8_forward_decode_step(int(torch.argmax(l1_b[-1]).item()), tiny_model_weights, tiny_full_cfg, st)
    assert float((l1_a - l1_b).abs().max().item()) == 0.0
    assert float((d1_a - d1_b).abs().max().item()) == 0.0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t3_04b_f11_x_f7_full_64l_reset_and_request2_isolation_npu(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    runner = full_64l_e2e_session["runner"]
    runner.reset()

    req1 = [IM_START_TOKEN_ID, 42, 108, 256, IM_END_TOKEN_ID]
    req2 = [IM_START_TOKEN_ID, 999, 1024, 2048, IM_END_TOKEN_ID]

    out1_a = to_torch_tensor(runner.prefill(req1))
    tok1_a = int(torch.argmax(out1_a[-1]).item())
    dec1_a = to_torch_tensor(runner.decode_step(tok1_a))

    runner.reset()
    out2 = to_torch_tensor(runner.prefill(req2))
    assert torch.isfinite(out2).all()

    runner.reset()
    out1_b = to_torch_tensor(runner.prefill(req1))
    tok1_b = int(torch.argmax(out1_b[-1]).item())
    dec1_b = to_torch_tensor(runner.decode_step(tok1_b))

    assert tok1_a == tok1_b
    assert_p2_logits_close(out1_b, out1_a, label="T3-04b repeat prefill")
    assert_p2_logits_close(dec1_b, dec1_a, label="T3-04b repeat decode")


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_05a_f9_x_f11_tokenizer_to_llla_argmax_decode_pipeline_cpu(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
    synthetic_tokenizer: Qwen38Tokenizer,
) -> None:
    # Map synthetic vocab tokens into tiny_full_cfg.vocab_size range using raw byte tokens (< 256).
    prompt = "hello world"
    ids = [tid % tiny_full_cfg.vocab_size for tid in synthetic_tokenizer.encode(prompt, allow_special_tokens=False)]
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    logits, st = qwen3_8_forward_prefill(ids, tiny_model_weights, tiny_full_cfg, st)
    generated = []
    for _ in range(6):
        next_id = int(torch.argmax(logits[-1]).item())
        generated.append(next_id)
        logits, st = qwen3_8_forward_decode_step(next_id, tiny_model_weights, tiny_full_cfg, st)
    decoded = synthetic_tokenizer.decode(generated)
    assert isinstance(decoded, str)
    assert len(generated) == 6


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t3_05b_f9_x_f11_tokenizer_to_64l_argmax_decode_pipeline_npu(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    tok: Qwen38Tokenizer = full_64l_e2e_session["tokenizer"]
    runner = full_64l_e2e_session["runner"]
    runner.reset()

    prompt = format_chat_prompt("Reply with one word: hello", enable_thinking=False)
    ids = tok.encode(prompt)

    logits = to_torch_tensor(runner.prefill(ids))
    gen_ids: list[int] = []
    next_id = int(torch.argmax(logits[-1]).item())
    for _ in range(8):
        gen_ids.append(next_id)
        if next_id in tok.eos_token_ids:
            break
        logits = to_torch_tensor(runner.decode_step(next_id))
        next_id = int(torch.argmax(logits[-1]).item())

    text = tok.decode(gen_ids, skip_special_tokens=True)
    assert isinstance(text, str) and len(gen_ids) >= 1


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_06a_f10_x_f11_chunked_prefill_130_across_128_boundary_cpu(
    tiny_full_cfg: Qwen38FullConfig,
    tiny_model_weights: Any,
) -> None:
    all_ids = [(i * 13 + 7) % tiny_full_cfg.vocab_size for i in range(140)]
    g_logits, g_state = qwen3_8_forward_prefill(
        all_ids,
        tiny_model_weights,
        tiny_full_cfg,
        Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ),
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )

    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ, slot_id=3)
    c1, st = qwen3_8_forward_prefill(
        all_ids[:128],
        tiny_model_weights,
        tiny_full_cfg,
        st,
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )
    c2, st = qwen3_8_forward_prefill(
        all_ids[128:130],
        tiny_model_weights,
        tiny_full_cfg,
        st,
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )
    decs = []
    for tok in all_ids[130:]:
        ld, st = qwen3_8_forward_decode_step(
            tok,
            tiny_model_weights,
            tiny_full_cfg,
            st,
            gdn_compute_dtype=torch.float64,
            attn_mlp_compute_dtype=torch.float64,
        )
        decs.append(ld)

    stitched = torch.cat([c1, c2, *decs], dim=0)
    assert g_state.seq_pos == 140
    assert st.seq_pos == 140
    assert eval_logits_metrics(stitched, g_logits)["max_abs"] == 0.0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t3_06b_f10_x_f11_chunked_prefill_130_plus_10_decode_npu(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    runner = full_64l_e2e_session["runner"]
    runner.reset()

    prompt = [IM_START_TOKEN_ID] + [100 + (i % 400) for i in range(129)]
    logits = to_torch_tensor(runner.prefill(prompt))
    cids_after_prefill = int(runner.profile_summary()["registered_callable_count"])
    assert cids_after_prefill < MAX_REGISTERED_CALLABLE_IDS

    tok = int(torch.argmax(logits[-1]).item())
    for _ in range(10):
        logits = to_torch_tensor(runner.decode_step(tok))
        tok = int(torch.argmax(logits[-1]).item())

    summary = runner.profile_summary()
    assert summary["seq_pos"] == 140
    assert int(summary["registered_callable_count"]) == cids_after_prefill


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_07a_f8_x_f4_http_range_fetch_loads_into_full_attn_golden_cpu(tmp_path: Path) -> None:
    cfg = make_test_full_config(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    attn_w = make_synthetic_full_attn_weights(cfg, seed=3070)
    prefix = "model.language_model.layers.3.self_attn."
    shard = "shard-00001.safetensors"
    tensors = {prefix + k: v for k, v in attn_w.as_dict().items()}
    blob, _, _ = build_in_memory_safetensors_shard(tensors)
    http_get, _ = make_mock_hf_http_get({shard: blob}, {k: shard for k in tensors})

    out_pt = tmp_path / "layer3_attn.pt"
    fetch_hf_group_range_slice(
        out_pt,
        group="self_attn",
        layer=3,
        http_get=http_get,
        min_free_margin_bytes=0,
        strip_prefix=prefix,
    )
    raw = torch.load(out_pt, map_location="cpu", weights_only=True)
    loaded_w = FullAttnLayerWeights(
        q_proj=raw["q_proj.weight"],
        k_proj=raw["k_proj.weight"],
        v_proj=raw["v_proj.weight"],
        o_proj=raw["o_proj.weight"],
        q_norm=raw["q_norm.weight"],
        k_norm=raw["k_norm.weight"],
    )
    x = _seed_bf16((8, cfg.hidden_size), seed=3071, scale=0.3)
    kc = torch.zeros((32, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    y_loaded, _, _ = full_attn_prefill(x, loaded_w, cfg, kc.clone(), vc.clone(), seq_pos=0)
    y_ref, _, _ = full_attn_prefill(x, attn_w, cfg, kc.clone(), vc.clone(), seq_pos=0)
    assert torch.equal(y_loaded, y_ref)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m3
@pytest.mark.requires_p2_weights
def test_t3_07b_f8_x_f4_f6_gate1_real_weights_load_and_exec_npu(
    p2_npu_backend: DeviceBackend,
) -> None:
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    loader_cls = require_p2_symbol("ail.backends.pypto.checkpoint", "StreamingCheckpointLoader")
    p2_dir = resolve_p2_weights_dir(required=True)
    assert p2_dir is not None

    cfg = QWEN3_8_27B_FULL_CONFIG
    loader = loader_cls(p2_dir, cfg)
    layer3_w = loader.load_decoder_layer_weights(3)
    runner = dec_runner_cls(p2_npu_backend, cfg)
    x = _seed_bf16((16, cfg.hidden_size), seed=3072, scale=0.25)
    kc = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)

    from ail.models.qwen3_8_gdn.full_golden import attn_decoder_layer_prefill

    g_out, _, _ = attn_decoder_layer_prefill(x, layer3_w, cfg, kc.clone(), vc.clone(), seq_pos=0)
    try:
        a_out = to_torch_tensor(runner.run_attn_layer_prefill(x, layer3_w, kc.clone(), vc.clone(), seq_pos=0))
        assert_p2_tensor_close(
            a_out,
            g_out,
            mode="prefill",
            max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
            label="T3-07b Gate-1 real L3",
        )
    finally:
        runner.close()
        del layer3_w
        release_host_memory()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t3_08_f10_shared_callable_budget_across_all_64_layers_npu(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    runner = full_64l_e2e_session["runner"]
    runner.reset()
    runner.prefill([IM_START_TOKEN_ID, 10, 20, 30, IM_END_TOKEN_ID])
    runner.decode_step(40)

    summary = runner.profile_summary()
    cid_count = int(summary["registered_callable_count"])
    assert cid_count < MAX_REGISTERED_CALLABLE_IDS
    assert 31 <= cid_count <= 35


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_09_f1_x_f2_config_zero_centered_rmsnorm_propagation() -> None:
    cfg_zc = make_test_full_config(zero_centered_rmsnorm=True)
    cfg_1c = make_test_full_config(zero_centered_rmsnorm=False)
    w_zc = make_synthetic_model_weights(cfg_zc, seed=3090)
    tokens = [1, 5, 9, 13]

    logits_zc, _ = qwen3_8_forward_prefill(tokens, w_zc, cfg_zc)
    logits_1c, _ = qwen3_8_forward_prefill(tokens, w_zc, cfg_1c)
    assert not torch.allclose(logits_zc.float(), logits_1c.float())


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m1
def test_t3_10_f3_x_f4_rope_plus_attn_multichunk_continuation_npu(
    p2_npu_backend: DeviceBackend,
) -> None:
    attn_runner_cls = require_p2_symbol("ail.backends.pypto.attn_runner", "PyPTOAttnRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    weights = make_synthetic_full_attn_weights(cfg, seed=3100)
    x = _seed_bf16((40, cfg.hidden_size), seed=3101, scale=0.25)

    kc_g = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc_g = torch.zeros_like(kc_g)
    g_full, _, _ = full_attn_prefill(x, weights, cfg, kc_g, vc_g, seq_pos=0, compute_dtype=torch.float32)

    runner = attn_runner_cls(p2_npu_backend, cfg, max_seq=160)
    w_h = alloc_attn_weight_handles(p2_npu_backend, weights, cfg)
    k_buf, v_buf = alloc_kv_cache_pair(p2_npu_backend, cfg, 160)
    try:
        a1 = to_torch_tensor(runner.forward_prefill(x[:17], weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=0))
        a2 = to_torch_tensor(runner.forward_prefill(x[17:35], weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=17))
        decs = [
            to_torch_tensor(
                runner.forward_decode_step(
                    x[35 + s : 36 + s], weights=w_h, k_cache=k_buf, v_cache=v_buf, seq_pos=35 + s
                )
            )
            for s in range(5)
        ]
        stitched = torch.cat([a1, a2, *decs], dim=0)
        assert_p2_tensor_close(stitched, g_full, mode="prefill", label="T3-10 multi-chunk RoPE+Attn")
    finally:
        p2_npu_backend.free_buffer(k_buf)
        p2_npu_backend.free_buffer(v_buf)
        free_attn_weight_handles(p2_npu_backend, w_h)
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m2
def test_t3_11_f2_x_f5_rmsnorm_to_swiglu_to_residual_chain_npu(
    p2_npu_backend: DeviceBackend,
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = QWEN3_8_27B_FULL_CONFIG
    norm_w = _seed_bf16((cfg.hidden_size,), seed=3110, scale=0.05)
    mlp_w = make_synthetic_mlp_weights(cfg, seed=3111)
    runner = runner_cls(p2_npu_backend, cfg)

    try:
        for t, mode in ((17, "prefill"), (1, "decode")):
            x = _seed_bf16((t, cfg.hidden_size), seed=3112 + t, scale=0.25)
            g_norm = qwen3_rms_norm(x, norm_w, cfg.rms_norm_eps, zero_centered=True)
            g_mlp = swiglu_mlp(g_norm, mlp_w, compute_dtype=torch.float32)
            g_out = (x.float() + g_mlp.float()).to(torch.bfloat16)

            a_norm, _ = runner.rmsnorm_zero_centered(x, norm_w)
            a_mlp, _ = runner.swiglu_mlp(a_norm, mlp_w)
            a_out, _ = runner.residual_add(x, a_mlp)
            assert_p2_tensor_close(a_out, g_out, mode=mode, label=f"T3-11 T={t}")
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m3
def test_t3_12_f5_x_f6_shared_ffn_and_6144_proj_across_gdn_and_attn_layers_npu(
    p2_npu_backend: DeviceBackend,
) -> None:
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    ledger = build_default_p2_callable_ledger(QWEN3_8_27B_FULL_CONFIG)
    assert "proj_6144_to_5120_res_prefill" in ledger.entries
    assert ledger.entries["proj_6144_to_5120_res_prefill"].shared_across_layers == 64
    assert ledger.entries["ffn_gate_up_swiglu_prefill"].shared_across_layers == 64

    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = dec_runner_cls(p2_npu_backend, cfg)
    x = _seed_bf16((16, cfg.hidden_size), seed=3120, scale=0.25)

    def _make_gdn_layer(seed_base: int) -> GdnDecoderLayerWeights:
        return GdnDecoderLayerWeights(
            norms=DecoderLayerNormWeights(
                input_layernorm=_seed_bf16((cfg.hidden_size,), seed=seed_base, scale=0.05),
                post_attention_layernorm=_seed_bf16((cfg.hidden_size,), seed=seed_base + 1, scale=0.05),
            ),
            linear_attn=make_synthetic_gdn_weights(cfg.gdn_config, seed=seed_base + 2),
            mlp=make_synthetic_mlp_weights(cfg, seed=seed_base + 3),
        )

    def _make_attn_layer(seed_base: int) -> AttnDecoderLayerWeights:
        return AttnDecoderLayerWeights(
            norms=DecoderLayerNormWeights(
                input_layernorm=_seed_bf16((cfg.hidden_size,), seed=seed_base, scale=0.05),
                post_attention_layernorm=_seed_bf16((cfg.hidden_size,), seed=seed_base + 1, scale=0.05),
            ),
            self_attn=make_synthetic_full_attn_weights(cfg, seed=seed_base + 2),
            mlp=make_synthetic_mlp_weights(cfg, seed=seed_base + 3),
        )

    gdn_w0 = _make_gdn_layer(3121)
    gdn_w1 = _make_gdn_layer(3131)
    attn_w0 = _make_attn_layer(3141)
    attn_w1 = _make_attn_layer(3151)

    kc_zero = torch.zeros((160, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc_zero = torch.zeros_like(kc_zero)

    try:
        g_gdn0, _ = gdn_decoder_layer_prefill(
            x,
            gdn_w0,
            cfg,
            GdnRequestState.zeros(cfg.gdn_config),
            gdn_compute_dtype=torch.float32,
            mlp_compute_dtype=torch.float32,
        )
        a_gdn0 = to_torch_tensor(runner.run_gdn_layer_prefill(x, gdn_w0, layer_idx=0))
        assert_p2_tensor_close(a_gdn0, g_gdn0, mode="prefill", label="T3-12 GDN L0")

        g_attn0, _, _ = attn_decoder_layer_prefill(
            x,
            attn_w0,
            cfg,
            kc_zero.clone(),
            vc_zero.clone(),
            seq_pos=0,
            compute_dtype=torch.float32,
        )
        a_attn0 = to_torch_tensor(
            runner.run_attn_layer_prefill(x, attn_w0, kc_zero.clone(), vc_zero.clone(), seq_pos=0)
        )
        assert_p2_tensor_close(a_attn0, g_attn0, mode="prefill", label="T3-12 Attn L3")

        cids_after_first_pair = backend_registered_callable_count(p2_npu_backend)

        g_gdn1, _ = gdn_decoder_layer_prefill(
            x,
            gdn_w1,
            cfg,
            GdnRequestState.zeros(cfg.gdn_config),
            gdn_compute_dtype=torch.float32,
            mlp_compute_dtype=torch.float32,
        )
        a_gdn1 = to_torch_tensor(runner.run_gdn_layer_prefill(x, gdn_w1, layer_idx=1))
        assert_p2_tensor_close(a_gdn1, g_gdn1, mode="prefill", label="T3-12 GDN L1")

        g_attn1, _, _ = attn_decoder_layer_prefill(
            x,
            attn_w1,
            cfg,
            kc_zero.clone(),
            vc_zero.clone(),
            seq_pos=0,
            compute_dtype=torch.float32,
        )
        a_attn1 = to_torch_tensor(
            runner.run_attn_layer_prefill(x, attn_w1, kc_zero.clone(), vc_zero.clone(), seq_pos=0)
        )
        assert_p2_tensor_close(a_attn1, g_attn1, mode="prefill", label="T3-12 Attn L7")

        cids_after_second_pair = backend_registered_callable_count(p2_npu_backend)
        assert cids_after_second_pair == cids_after_first_pair
        assert cids_after_second_pair < MAX_REGISTERED_CALLABLE_IDS
    finally:
        runner.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_13_f7_x_f10_state_workspace_weights_hbm_budget_consistency() -> None:
    for max_seq in (MIN_P2_MAX_SEQ, DEFAULT_P2_MAX_SEQ):
        st = Qwen38RequestState.zeros(QWEN3_8_27B_FULL_CONFIG, max_seq=max_seq)
        st_bd = st.memory_bytes_breakdown()
        dev_state = Qwen38DeviceStateSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_seq=max_seq)
        ws = SharedActivationWorkspaceSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_tokens=128)
        wb = compute_p2_weight_budgets(QWEN3_8_27B_FULL_CONFIG, cached_layer0_gdn=False)
        hbm = compute_hbm_residency_budget(QWEN3_8_27B_FULL_CONFIG, max_seq=max_seq)

        assert dev_state.total_bytes() == st_bd["total_state_bytes"]
        assert hbm.resident_gdn_state_bytes == st_bd["total_gdn_state_bytes"]
        assert hbm.resident_kv_cache_bytes == st_bd["kv_caches_bytes"]
        assert hbm.shared_workspace_bytes == ws.total_bytes()
        assert hbm.resident_weights_bytes == wb["text_only_total_bytes"]
        assert hbm.fits_single_card is True


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t3_14_f8_x_f10_streaming_checkpoint_loader_loads_851_tensors_within_hbm(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    loader_cls = require_p2_symbol("ail.backends.pypto.checkpoint", "StreamingCheckpointLoader")
    cfg: Qwen38FullConfig = full_64l_e2e_session["cfg"]
    weights_dir: Path = full_64l_e2e_session["weights_dir"]
    runner = full_64l_e2e_session["runner"]

    loader = loader_cls(weights_dir, cfg)
    manifest = loader.inspect_text_manifest()
    assert int(manifest["tensor_count"]) == FULL_MODEL_TEXT_TENSOR_COUNT == 851

    summary = runner.profile_summary()
    hbm_budget = compute_hbm_residency_budget(cfg, max_seq=DEFAULT_P2_MAX_SEQ)
    assert int(summary["resident_weights_bytes"]) == hbm_budget.resident_weights_bytes


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_15_f1_x_f8_index_headers_match_expected_851_specs_one_to_one() -> None:
    expected_specs = expected_group_tensor_specs(QWEN3_8_27B_FULL_CONFIG, "text_only")
    assert len(expected_specs) == 851

    survey_dir = resolve_survey_2_dir()
    if (
        survey_dir is not None
        and (survey_dir / "model.safetensors.index.json").is_file()
        and (survey_dir / "safetensors_headers_summary.json").is_file()
    ):
        wmap = json.loads((survey_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        summary = json.loads((survey_dir / "safetensors_headers_summary.json").read_text(encoding="utf-8"))
        plan = plan_range_from_headers(
            weight_map=wmap,
            shard_headers=summary["headers"],
            shard_header_lens={s: info["header_len"] for s, info in summary["shard_sizes"].items()},
            group="text_only",
        )
        assert [(s.name, s.shape, s.expected_bytes) for s in plan.tensor_specs] == [
            (s.name, s.shape, s.expected_bytes) for s in expected_specs
        ]

    # Always verify deterministic synthetic 18-shard index + header round-trip for all 851 tensors.
    wmap_syn: dict[str, str] = {}
    headers_syn: dict[str, dict[str, Any]] = {f"model-{s:05d}-of-00018.safetensors": {} for s in range(1, 19)}
    offsets_syn = {shard: 0 for shard in headers_syn}
    for idx, spec in enumerate(expected_specs):
        shard = f"model-{(idx % 18) + 1:05d}-of-00018.safetensors"
        wmap_syn[spec.name] = shard
        off = offsets_syn[shard]
        headers_syn[shard][spec.name] = {
            "dtype": "BF16",
            "shape": list(spec.shape),
            "data_offsets": [off, off + spec.expected_bytes],
        }
        offsets_syn[shard] = off + spec.expected_bytes

    plan_syn = plan_range_from_headers(weight_map=wmap_syn, shard_headers=headers_syn, group="text_only")
    assert [(s.name, s.shape, s.expected_bytes) for s in plan_syn.tensor_specs] == [
        (s.name, s.shape, s.expected_bytes) for s in expected_specs
    ]


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier3
@pytest.mark.cpu
def test_t3_16_f9_x_f7_multiturn_chat_bounded_within_max_seq_160(
    synthetic_tokenizer: Qwen38Tokenizer,
    tiny_full_cfg: Qwen38FullConfig,
) -> None:
    prompt_text = format_chat_prompt("Write hello world in Python", system_prompt="Be concise.", enable_thinking=True)
    raw_ids = synthetic_tokenizer.encode(prompt_text, allow_special_tokens=True)
    safe_ids = [
        tid if tid < tiny_full_cfg.vocab_size else (tid % tiny_full_cfg.vocab_size)
        for tid in raw_ids
    ]
    st = Qwen38RequestState.zeros(tiny_full_cfg, max_seq=MIN_P2_MAX_SEQ)
    st.check_capacity(len(safe_ids))
    st.seq_pos = len(safe_ids)
    remaining = st.spec.max_seq - st.seq_pos
    assert remaining > 32
    st.check_capacity(remaining)
    with pytest.raises(ValueError, match="overflow"):
        st.check_capacity(remaining + 1)
