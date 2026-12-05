"""CPU-only verification tests for P1 Qwen3.8 GDN semantics, golden, state, and weights."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest
import torch

from ail.contracts.backend import BufferSpec
from ail.models.qwen3_8_gdn import (
    QWEN3_8_27B_GDN_CONFIG,
    GdnRequestState,
    GdnStateSpec,
    delta_rule_decode_step,
    delta_rule_prefill_chunked,
    expected_gdn_weight_specs,
    fetch_hf_layer_range_slice,
    gdn_block_decode_rollout,
    gdn_block_decode_step,
    gdn_block_prefill,
    inspect_hf_layer_range_plan,
    load_gdn_layer_weights,
    make_synthetic_gdn_weights,
    make_test_gdn_config,
    short_conv_decode_step,
    short_conv_prefill,
)

from tests.p1._path_utils import (
    resolve_pypto_lib_gdn_dir as _shared_resolve_pypto_lib_gdn_dir,
    resolve_real_layer0_paths as _shared_resolve_real_layer0_paths,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPTO_LIB_QWEN_DIR = _shared_resolve_pypto_lib_gdn_dir(REPO_ROOT) or (
    REPO_ROOT.parent / ".ail_deps" / "pypto-lib" / "models" / "qwen3_8_27b"
)
REAL_LAYER0_WEIGHT_PATH = _shared_resolve_real_layer0_paths(REPO_ROOT)[0]


def _make_x(t: int, hidden: int, *, seed: int = 123, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((t, hidden), generator=gen, dtype=torch.float32) * 0.25).to(dtype)


@pytest.mark.cpu
def test_p1_gdn_config_and_qwen3_8_27b_geometry() -> None:
    cfg = QWEN3_8_27B_GDN_CONFIG
    assert cfg.hidden_size == 5120
    assert cfg.linear_num_value_heads == 48
    assert cfg.linear_num_key_heads == 16
    assert cfg.linear_key_head_dim == 128
    assert cfg.linear_value_head_dim == 128
    assert cfg.linear_conv_kernel_dim == 4
    assert cfg.head_groups == 3
    assert cfg.key_width == 2048
    assert cfg.value_width == 6144
    assert cfg.qkv_width == 10240
    assert cfg.conv_state_rows == 3

    specs = expected_gdn_weight_specs(cfg)
    assert len(specs) == 9
    assert sum(s.bf16_bytes for s in specs) == 231_752_128


@pytest.mark.cpu
def test_p1_short_conv_prefill_vs_decode_step_equivalence() -> None:
    cfg = make_test_gdn_config()
    weights = make_synthetic_gdn_weights(cfg, seed=7)
    gen = torch.Generator(device="cpu").manual_seed(17)
    t_p, t_d = 11, 5
    qkv_all = (torch.randn((t_p + t_d, cfg.qkv_width), generator=gen, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    init_conv = (torch.randn((cfg.conv_state_rows, cfg.qkv_width), generator=gen, dtype=torch.float32) * 0.3)

    for init in (None, init_conv):
        full_y, full_state = short_conv_prefill(
            qkv_all, weights.conv1d_weight, initial_conv_state=init, compute_dtype=torch.float64
        )
        pref_y, cur_state = short_conv_prefill(
            qkv_all[:t_p], weights.conv1d_weight, initial_conv_state=init, compute_dtype=torch.float64
        )
        dec_ys = []
        for idx in range(t_p, t_p + t_d):
            y_t, cur_state = short_conv_decode_step(
                qkv_all[idx : idx + 1], weights.conv1d_weight, cur_state, compute_dtype=torch.float64
            )
            dec_ys.append(y_t)
        stitched_y = torch.cat([pref_y, *dec_ys], dim=0)
        assert (full_y - stitched_y).abs().max().item() < 1e-12
        assert (full_state - cur_state).abs().max().item() < 1e-12


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("t_prefill", "t_decode", "chunk_size"),
    [
        (32, 6, 16),   # chunk-aligned prefill + multi-step decode
        (19, 5, 16),   # non-aligned prefill + multi-step decode
    ],
)
def test_p1_gdn_block_prefill_vs_decode_equivalence_fp64_and_bf16(
    t_prefill: int,
    t_decode: int,
    chunk_size: int,
) -> None:
    cfg = make_test_gdn_config(chunk_size=chunk_size)
    weights = make_synthetic_gdn_weights(cfg, seed=101)
    x_all = _make_x(t_prefill + t_decode, cfg.hidden_size, seed=202, dtype=torch.bfloat16)

    gen = torch.Generator(device="cpu").manual_seed(303)
    init_fp64 = GdnRequestState.zeros(
        cfg, slot_id=0, conv_dtype=torch.float64, recurrent_dtype=torch.float64
    )
    init_fp64.conv_state.copy_(torch.randn(init_fp64.spec.conv_shape, generator=gen, dtype=torch.float64) * 0.2)
    init_fp64.recurrent_state.copy_(
        torch.randn(init_fp64.spec.recurrent_shape, generator=gen, dtype=torch.float64) * 0.1
    )

    # 1. Exact FP64 mathematical truth (unquantized state): full prefill == prefill(T_p) + T_d decodes
    out_full, state_full = gdn_block_prefill(
        x_all, weights, cfg, init_fp64.clone(), compute_dtype=torch.float64
    )
    out_p, cur = gdn_block_prefill(
        x_all[:t_prefill], weights, cfg, init_fp64.clone(), compute_dtype=torch.float64
    )
    out_d_steps = []
    for idx in range(t_prefill, t_prefill + t_decode):
        out_t, cur = gdn_block_decode_step(
            x_all[idx : idx + 1], weights, cfg, cur, compute_dtype=torch.float64
        )
        out_d_steps.append(out_t)
    stitched_out = torch.cat([out_p, *out_d_steps], dim=0)

    assert cur.seq_pos == t_prefill + t_decode
    assert state_full.seq_pos == t_prefill + t_decode
    assert (out_full - stitched_out).abs().max().item() < 1e-12
    assert (state_full.conv_state - cur.conv_state).abs().max().item() < 1e-12
    assert (state_full.recurrent_state - cur.recurrent_state).abs().max().item() < 1e-12

    # 2. P1 FP32 resident state contract equivalence (states stored in FP32 across prefill->decode boundary)
    init_fp32 = GdnRequestState.zeros(cfg, slot_id=0, conv_dtype=torch.float32, recurrent_dtype=torch.float32)
    init_fp32.conv_state.copy_(init_fp64.conv_state.float())
    init_fp32.recurrent_state.copy_(init_fp64.recurrent_state.float())
    out_fp32_p, state_fp32 = gdn_block_prefill(
        x_all[:t_prefill], weights, cfg, init_fp32.clone(), compute_dtype=torch.float64
    )
    out_fp32_d, state_fp32 = gdn_block_decode_rollout(
        x_all[t_prefill:], weights, cfg, state_fp32, compute_dtype=torch.float64
    )
    assert (out_full - torch.cat([out_fp32_p, out_fp32_d], dim=0)).abs().max().item() < 1e-7
    assert (state_full.conv_state - state_fp32.conv_state.double()).abs().max().item() < 1e-7
    assert (state_full.recurrent_state - state_fp32.recurrent_state.double()).abs().max().item() < 1e-7

    # 3. BF16 compute path vs FP64 golden (explicit BF16 mainline tolerance)
    out_bf16_p, state_bf16 = gdn_block_prefill(
        x_all[:t_prefill], weights, cfg, init_fp32.clone(), compute_dtype=torch.bfloat16
    )
    out_bf16_d, state_bf16 = gdn_block_decode_rollout(
        x_all[t_prefill:], weights, cfg, state_bf16, compute_dtype=torch.bfloat16
    )
    out_bf16_all = torch.cat([out_bf16_p, out_bf16_d], dim=0)
    assert torch.allclose(out_bf16_all.double(), out_full, rtol=3e-2, atol=3e-2)
    assert torch.allclose(state_bf16.recurrent_state.double(), state_full.recurrent_state, rtol=3e-2, atol=3e-2)


@pytest.mark.cpu
def test_p1_crosscheck_against_pypto_lib_reference_oracle() -> None:
    if not PYPTO_LIB_QWEN_DIR.is_dir():
        pytest.skip(f"pypto-lib reference dir not found at {PYPTO_LIB_QWEN_DIR}")
    if str(PYPTO_LIB_QWEN_DIR) not in sys.path:
        sys.path.insert(0, str(PYPTO_LIB_QWEN_DIR))

    import config as ref_cfg_mod  # type: ignore[import-not-found]
    import reference as ref_mod  # type: ignore[import-not-found]

    cfg = make_test_gdn_config(
        hidden_size=64,
        num_value_heads=6,
        num_key_heads=2,
        key_head_dim=16,
        value_head_dim=16,
        conv_kernel_dim=4,
        chunk_size=16,
    )
    ref_cfg = ref_cfg_mod.Qwen38Config(
        name="test",
        hidden_size=cfg.hidden_size,
        intermediate_size=128,
        num_hidden_layers=4,
        vocab_size=256,
        max_position_embeddings=512,
        rms_norm_eps=cfg.rms_norm_eps,
        linear_num_value_heads=cfg.linear_num_value_heads,
        linear_num_key_heads=cfg.linear_num_key_heads,
        linear_key_head_dim=cfg.linear_key_head_dim,
        linear_value_head_dim=cfg.linear_value_head_dim,
        linear_conv_kernel_dim=cfg.linear_conv_kernel_dim,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        partial_rotary_factor=0.25,
        rope_theta=10_000_000.0,
        attention_bias=False,
    )
    weights = make_synthetic_gdn_weights(cfg, seed=55)
    x = _make_x(32, cfg.hidden_size, seed=77, dtype=torch.bfloat16)
    init = GdnRequestState.zeros(cfg, conv_dtype=torch.float64, recurrent_dtype=torch.float64)

    ref_chunked = ref_mod.block(x, weights.as_dict(), ref_cfg, chunk=cfg.chunk_size)
    ail_chunked, ail_state = gdn_block_prefill(x, weights, cfg, init.clone(), compute_dtype=torch.float64)
    assert (ail_chunked - ref_chunked["out"]).abs().max().item() < 1e-10
    assert (ail_state.conv_state - ref_chunked["conv_state_out"]).abs().max().item() < 1e-12

    ref_rec = ref_mod.recurrent_block(x, weights.as_dict(), ref_cfg)
    ail_rec, ail_rec_state = gdn_block_decode_rollout(x, weights, cfg, init.clone(), compute_dtype=torch.float64)
    assert (ail_rec - ref_rec["out"]).abs().max().item() < 1e-10
    assert (ail_rec_state.recurrent_state - ref_rec["state_out"]).abs().max().item() < 1e-10


@pytest.mark.cpu
def test_p1_single_request_state_isolation_reset_and_invalidation() -> None:
    cfg = make_test_gdn_config()
    weights = make_synthetic_gdn_weights(cfg, seed=11)

    spec = GdnStateSpec.from_config(cfg)
    buf_specs = spec.to_buffer_specs()
    assert isinstance(buf_specs["conv_state"], BufferSpec)
    assert buf_specs["conv_state"].role == "state"
    assert buf_specs["recurrent_state"].dtype == "fp32"

    slot0 = GdnRequestState.zeros(cfg, slot_id=0)
    slot1 = GdnRequestState.zeros(cfg, slot_id=1)
    x0 = _make_x(4, cfg.hidden_size, seed=1)
    x1 = _make_x(4, cfg.hidden_size, seed=2)

    out0, slot0_next = gdn_block_prefill(x0, weights, cfg, slot0)
    out1, slot1_next = gdn_block_prefill(x1, weights, cfg, slot1)
    assert slot0_next.slot_id == 0 and slot1_next.slot_id == 1
    assert not torch.allclose(out0, out1)
    assert not torch.allclose(slot0_next.recurrent_state, slot1_next.recurrent_state)

    # Reset restores zero state and seq_pos == 0.
    slot0_next.reset()
    assert slot0_next.seq_pos == 0
    assert slot0_next.is_valid is True
    assert float(slot0_next.conv_state.abs().max()) == 0.0
    assert float(slot0_next.recurrent_state.abs().max()) == 0.0

    # Invalid shape during decode step invalidates the state slot and blocks further reuse.
    bad_x = torch.zeros((2, cfg.hidden_size), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        gdn_block_decode_step(bad_x, weights, cfg, slot1_next)
    assert slot1_next.is_valid is False
    with pytest.raises(RuntimeError, match="invalidated"):
        gdn_block_decode_step(_make_x(1, cfg.hidden_size, seed=3), weights, cfg, slot1_next)

    # Bool slot_id or mismatched state tensor shape rejected explicitly.
    with pytest.raises(ValueError):
        GdnRequestState.zeros(cfg, slot_id=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        delta_rule_decode_step(
            torch.zeros((1, cfg.linear_num_key_heads, cfg.linear_key_head_dim)),
            torch.zeros((1, cfg.linear_num_key_heads, cfg.linear_key_head_dim)),
            torch.zeros((1, cfg.linear_num_value_heads, cfg.linear_value_head_dim)),
            torch.zeros((1, cfg.linear_num_value_heads)),
            torch.zeros((1, cfg.linear_num_value_heads)),
            torch.zeros((1, 1, 1)),
        )


@pytest.mark.cpu
def test_p1_weight_loader_validation_and_http_range_guards(tmp_path: Path) -> None:
    cfg = make_test_gdn_config()
    weights = make_synthetic_gdn_weights(cfg, seed=88)
    pt_path = tmp_path / "layer0.pt"
    prefixed = {f"model.language_model.layers.0.linear_attn.{k}": v for k, v in weights.as_dict().items()}
    torch.save(prefixed, pt_path)

    loaded = load_gdn_layer_weights(pt_path, cfg, strict_bf16=True)
    assert torch.equal(loaded.in_proj_qkv, weights.in_proj_qkv)

    # Wrong dtype or shape is rejected explicitly.
    bad_dict = dict(prefixed)
    bad_dict["model.language_model.layers.0.linear_attn.A_log"] = torch.zeros(
        (cfg.linear_num_value_heads,), dtype=torch.float32
    )
    bad_pt = tmp_path / "bad_dtype.pt"
    torch.save(bad_dict, bad_pt)
    with pytest.raises(ValueError, match="dtype"):
        load_gdn_layer_weights(bad_pt, cfg, strict_bf16=True)

    # HTTP Range plan refuses oversized slices (> max_bytes) without downloading tensor data.
    fake_header = json.dumps({
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": {
            "dtype": "BF16",
            "shape": [10240, 5120],
            "data_offsets": [0, 300 * 1024 * 1024],
        }
    }).encode("utf-8")
    fake_index = json.dumps({
        "weight_map": {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "model-00001-of-00018.safetensors"
        }
    }).encode("utf-8")

    def fake_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        if url.endswith("model.safetensors.index.json"):
            return fake_index
        if byte_range == (0, 7):
            return len(fake_header).to_bytes(8, "little")
        if byte_range == (8, 8 + len(fake_header) - 1):
            return fake_header
        raise AssertionError(f"Unexpected tensor data fetch: {url} {byte_range}")

    with pytest.raises(RuntimeError, match="exceeds approved limit"):
        inspect_hf_layer_range_plan(layer=0, max_bytes=260 * 1024 * 1024, http_get=fake_get)
    with pytest.raises(RuntimeError, match="exceeds approved limit"):
        fetch_hf_layer_range_slice(
            tmp_path / "never.pt", cfg, layer=0, max_bytes=260 * 1024 * 1024, http_get=fake_get
        )


@pytest.mark.cpu
def test_p1_real_layer0_bf16_slice_load_and_prefill_decode_smoke() -> None:
    if not REAL_LAYER0_WEIGHT_PATH.is_file():
        pytest.skip(f"Real Layer 0 slice not present at {REAL_LAYER0_WEIGHT_PATH}")

    cfg = QWEN3_8_27B_GDN_CONFIG
    weights = load_gdn_layer_weights(REAL_LAYER0_WEIGHT_PATH, cfg, strict_bf16=True)
    x = _make_x(6, cfg.hidden_size, seed=2026, dtype=torch.bfloat16)
    init = GdnRequestState.zeros(
        cfg, slot_id=0, conv_dtype=torch.float64, recurrent_dtype=torch.float64
    )

    out_full, state_full = gdn_block_prefill(
        x, weights, cfg, init.clone(), chunk_size=4, compute_dtype=torch.float64
    )
    out_p, cur = gdn_block_prefill(
        x[:4], weights, cfg, init.clone(), chunk_size=4, compute_dtype=torch.float64
    )
    out_d, cur = gdn_block_decode_rollout(x[4:], weights, cfg, cur, compute_dtype=torch.float64)
    stitched = torch.cat([out_p, out_d], dim=0)

    assert tuple(out_full.shape) == (6, cfg.hidden_size)
    assert math.isfinite(float(out_full.abs().max()))
    assert (out_full - stitched).abs().max().item() < 1e-12
    assert (state_full.conv_state - cur.conv_state).abs().max().item() < 1e-12
    assert (state_full.recurrent_state - cur.recurrent_state).abs().max().item() < 1e-12
