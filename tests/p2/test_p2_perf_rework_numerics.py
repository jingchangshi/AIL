"""CPU regression tests for P2-PERF composite layer residual rounding and numerics diagnostics."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from ail.models.qwen3_8_gdn.full_config import FROZEN_P2_THRESHOLDS, make_test_full_config
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    gdn_decoder_layer_decode_step,
)
from ail.models.qwen3_8_gdn.full_state import GdnRequestState
from ail.models.qwen3_8_gdn.full_weights import make_synthetic_model_weights
from experiments.p2_perf.diagnose_numerics import MODE_SPECS, build_target_sequences
from experiments.p2_perf.heldout_sequences import FROZEN_HELDOUT_SEQUENCES

REPO_ROOT = Path(__file__).resolve().parents[2]
LAYER_COMPOSITE_PATH = REPO_ROOT / "ail" / "backends" / "pypto" / "layer_composite.py"

_COMPOSITE_RES1_BUILDERS: tuple[str, ...] = (
    "make_attn_decoder_layer_decode_kernel",
    "make_attn_decoder_layer_prefill_kernel",
    "make_gdn_decoder_layer_decode_kernel",
    "_make_gdn_prefill_tail_op",
)


def _find_function_node(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Expected top-level function {name!r} in {LAYER_COMPOSITE_PATH}")


def _is_pl_add_pair(call: ast.Call, lhs: str, rhs: str) -> bool:
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == "add"):
        return False
    if len(call.args) < 2:
        return False
    a0, a1 = call.args[0], call.args[1]
    return (
        isinstance(a0, ast.Name)
        and a0.id == lhs
        and isinstance(a1, ast.Name)
        and a1.id == rhs
    )


def _is_bf16_roundtrip_cast_of_acc_o(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if not (isinstance(node.func, ast.Attribute) and node.func.attr == "cast"):
        return False
    if not node.args or not isinstance(node.args[0], ast.Call):
        return False
    inner = node.args[0]
    if not (isinstance(inner.func, ast.Attribute) and inner.func.attr == "cast"):
        return False
    if not inner.args or not (
        isinstance(inner.args[0], ast.Name) and inner.args[0].id == "acc_o"
    ):
        return False
    inner_src = ast.unparse(inner)
    outer_src = ast.unparse(node)
    return "pl.BF16" in inner_src and "pl.FP32" in outer_src


@pytest.mark.cpu
def test_layer_composite_res1_truncates_mixer_output_to_bf16() -> None:
    """All 4 composite layer kernels must cast out-proj acc_o to BF16 before res1 add."""
    src = LAYER_COMPOSITE_PATH.read_text(encoding="utf-8")
    assert "/home/" not in src
    assert "experiments" not in src
    assert "type: ignore" not in src

    tree = ast.parse(src, filename=str(LAYER_COMPOSITE_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ("Any", "cast"):
            raise AssertionError(f"Forbidden identifier {node.id!r} at line {node.lineno}")
        if isinstance(node, ast.ImportFrom) and node.module == "typing":
            for alias in node.names:
                assert alias.name not in ("Any", "cast")

    for fn_name in _COMPOSITE_RES1_BUILDERS:
        fn_node = _find_function_node(tree, fn_name)
        has_bf_assign = False
        has_bf_res_add = False
        for node in ast.walk(fn_node):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "acc_o_bf"
                and _is_bf16_roundtrip_cast_of_acc_o(node.value)
            ):
                has_bf_assign = True
            if isinstance(node, ast.Call):
                assert not _is_pl_add_pair(node, "acc_o", "rv1"), (
                    f"{fn_name} adds un-truncated FP32 acc_o directly to rv1"
                )
                if _is_pl_add_pair(node, "acc_o_bf", "rv1"):
                    has_bf_res_add = True
        assert has_bf_assign, f"{fn_name} missing acc_o_bf BF16 roundtrip cast"
        assert has_bf_res_add, f"{fn_name} missing pl.add(acc_o_bf, rv1) for res1"


@pytest.mark.cpu
def test_frozen_p2_thresholds_unchanged() -> None:
    """Frozen P2 acceptance thresholds must remain untouched."""
    assert FROZEN_P2_THRESHOLDS.prefill_max_rel_l2 == pytest.approx(0.03)
    assert FROZEN_P2_THRESHOLDS.decode_step_max_rel_l2 == pytest.approx(0.02)
    assert FROZEN_P2_THRESHOLDS.multi_step_max_rel_l2 == pytest.approx(0.03)
    assert FROZEN_P2_THRESHOLDS.logits_max_rel_l2 == pytest.approx(0.03)
    assert FROZEN_P2_THRESHOLDS.logits_min_cos == pytest.approx(0.995)
    assert FROZEN_P2_THRESHOLDS.logits_top_k == 5
    assert FROZEN_P2_THRESHOLDS.logits_min_top_k_overlap == pytest.approx(0.8)
    assert FROZEN_P2_THRESHOLDS.logits_low_margin_threshold == pytest.approx(0.05)
    assert FROZEN_P2_THRESHOLDS.logits_require_argmax_match is True


@pytest.mark.cpu
def test_bf16_mixer_truncation_residual_contract_matches_full_golden() -> None:
    """Verify BF16 truncation before residual add matches full_golden x + mixer_out.to(BF16)."""
    # Observed Layer 0 ch-3994 boundary on seq_t130 DEC_01: FP32 pre-add rounds to 16.0
    # while BF16-truncated mixer_out + x rounds to 15.9375 (1 BF16 ULP lower).
    x_bf16 = torch.tensor(0.01532, dtype=torch.bfloat16)
    acc_o_fp32 = torch.tensor(15.96757, dtype=torch.float32)

    fused_fp32_res1 = (acc_o_fp32 + x_bf16.to(torch.float32)).to(torch.bfloat16)
    truncated_res1 = (acc_o_fp32.to(torch.bfloat16).to(torch.float32) + x_bf16.to(torch.float32)).to(
        torch.bfloat16
    )
    golden_res1 = x_bf16 + acc_o_fp32.to(x_bf16.dtype)

    assert float(fused_fp32_res1.item()) == pytest.approx(16.0)
    assert float(truncated_res1.item()) == pytest.approx(15.9375)
    assert torch.equal(truncated_res1, golden_res1)

    # Verify full_golden GDN and Attn decode layers preserve BF16 residual contract end-to-end.
    cfg = make_test_full_config(
        hidden_size=64,
        intermediate_size=128,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    weights = make_synthetic_model_weights(cfg, seed=7, dtype=torch.bfloat16)
    x_step = torch.randn((1, cfg.hidden_size), dtype=torch.bfloat16)

    gdn_state = GdnRequestState.zeros(cfg.gdn_config)
    gdn_out, next_gdn_state = gdn_decoder_layer_decode_step(
        x_step,
        weights.layers[0],
        cfg,
        gdn_state,
        gdn_compute_dtype=torch.float32,
        mlp_compute_dtype=torch.bfloat16,
        gdn_linear_compute_dtype=torch.float32,
    )
    assert gdn_out.dtype == torch.bfloat16
    assert torch.isfinite(gdn_out).all()
    assert torch.isfinite(next_gdn_state.recurrent_state).all()

    k_cache = torch.zeros((16, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    attn_out, next_k, next_v = attn_decoder_layer_decode_step(
        gdn_out,
        weights.layers[1],
        cfg,
        k_cache,
        v_cache,
        seq_pos=4,
        compute_dtype=torch.bfloat16,
    )
    assert attn_out.dtype == torch.bfloat16
    assert torch.isfinite(attn_out).all()
    assert torch.isfinite(next_k[4]).all() and torch.isfinite(next_v[4]).all()


@pytest.mark.cpu
def test_diagnose_numerics_target_sequences_and_modes() -> None:
    """Diagnostic harness exposes all 6 P2 target sequences and percounter replay modes."""
    seqs = build_target_sequences()
    expected_lengths = {
        "perf_seq_id_134": 134,
        "perf_seq_en_arch": 41,
        "perf_seq_zh_sched": 54,
        "perf_seq_code_bit": 42,
        "seq_t130": 130,
        "seq_t17": 17,
    }
    assert set(seqs.keys()) == set(expected_lengths.keys())
    for name, exp_len in expected_lengths.items():
        assert len(seqs[name]) == exp_len

    for spec in FROZEN_HELDOUT_SEQUENCES:
        assert seqs[spec.name] == list(spec.token_ids)

    for mode_name in ("mode_a_percounter", "mode_b_comp", "mode_c_layer"):
        assert mode_name in MODE_SPECS
        assert MODE_SPECS[mode_name].runtime_kind == "percounter"
