"""CPU oracle, A5 compile-only, and guarded Card 2 NPU tests for Milestone M3 (P0-GDN)."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest
import torch

from ail.contracts.errors import UnsupportedShapeError
from experiments.gdn.oracle import (
    CONV_STATE_UNOWNED_SENTINEL,
    FINAL_STATE_UNOWNED_SENTINEL,
    configure_cpu_threads,
    evaluate_gdn_metrics,
    generate_gdn_chunk_inputs,
    generate_short_conv_inputs,
    oracle_chunk_h,
    oracle_chunked_delta_rule,
    oracle_recurrent_delta_rule,
    oracle_short_conv,
)
from experiments.gdn.probe import (
    probe_a5_compile_gaps,
    run_chunk_h_packed_reset_probe,
    run_chunk_h_probe,
    run_short_conv_probe,
)
from experiments.gdn.run_gdn import main as run_gdn_main
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_pypto_lib_gdn_dir() -> Path | None:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    deps_dir = cfg.deps_dir
    if deps_dir is None:
        env_deps = os.environ.get("AIL_DEPS_DIR", "").strip()
        if env_deps:
            deps_dir = Path(env_deps)
    if deps_dir is None:
        return None
    gdn_dir = deps_dir / "pypto-lib" / "models" / "qwen3_8_27b"
    return gdn_dir if gdn_dir.is_dir() else None


def _can_compile_a5() -> tuple[bool, str]:
    gdn_dir = _resolve_pypto_lib_gdn_dir()
    if gdn_dir is None:
        return False, "pypto-lib models/qwen3_8_27b not found via AIL_DEPS_DIR"
    if importlib.util.find_spec("pypto") is None:
        return False, "pypto package not installed in active Python environment"
    if importlib.util.find_spec("ptoas") is None and not os.environ.get("PTOAS_ROOT"):
        return False, "ptoas not installed and PTOAS_ROOT not set"
    return True, ""


@pytest.mark.cpu
@pytest.mark.probe
def test_oracle_has_no_pypto_imports() -> None:
    oracle_path = REPO_ROOT / "experiments" / "gdn" / "oracle.py"
    source = oracle_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(oracle_path))
    forbidden = {
        "pypto",
        "pypto_pro",
        "simpler",
        "golden",
        "reference",
        "delta_rule_reference",
        "chunk_h",
        "short_conv",
        "gdn_layer",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


@pytest.mark.cpu
@pytest.mark.probe
@pytest.mark.parametrize("t", [128, 256])
@pytest.mark.parametrize("resume", [False, True])
def test_oracle_chunk_h_vs_recurrent_delta_rule_equivalence(t: int, resume: bool) -> None:
    configure_cpu_threads()
    inputs = generate_gdn_chunk_inputs(t=t, h=6, hg=2, d=16, chunk=128, resume=resume, seed=7)
    row = int(inputs["state_rows"][0].item())
    init_kv = inputs["final_state"][row].transpose(-2, -1).contiguous()

    chunked_fp64 = oracle_chunked_delta_rule(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["beta"],
        inputs["g"],
        initial_state_kv=init_kv,
        chunk=128,
        narrow_fp16=False,
    )
    decode_o, decode_state_kv = oracle_recurrent_delta_rule(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["beta"],
        inputs["g"],
        initial_state_kv=init_kv,
    )
    m_o = evaluate_gdn_metrics(chunked_fp64["o"], decode_o, ftol=1e-10, diff_thd=1e-10, pct_thd=0.0)
    m_s = evaluate_gdn_metrics(
        chunked_fp64["final_state_kv"], decode_state_kv, ftol=1e-10, diff_thd=1e-10, pct_thd=0.0
    )
    assert m_o.passed, m_o.detail
    assert m_s.passed, m_s.detail

    # Stage-narrowed FP16 boundaries should still closely track pure FP64 decode.
    _, _, final_vk_narrow = oracle_chunk_h(
        inputs["k"],
        inputs["w"],
        inputs["u"],
        inputs["g_sum"],
        row_base=inputs["row_base"],
        initial_final_state_vk=inputs["final_state"],
        state_rows=inputs["state_rows"],
        row_ends=inputs["row_ends"],
        chunk=128,
    )
    m_narrow = evaluate_gdn_metrics(
        final_vk_narrow[row].transpose(-2, -1),
        decode_state_kv,
        ftol=1e-3,
        diff_thd=1e-3,
        pct_thd=1e-5,
    )
    assert m_narrow.passed, m_narrow.detail


@pytest.mark.cpu
@pytest.mark.probe
def test_oracle_nonzero_initial_state_differs_from_zero() -> None:
    configure_cpu_threads()
    in_zero = generate_gdn_chunk_inputs(
        t=256, h=6, hg=2, d=16, chunk=128, resume=False, seed=42, g_scale=0.001
    )
    in_nonzero = generate_gdn_chunk_inputs(
        t=256, h=6, hg=2, d=16, chunk=128, resume=True, seed=42, g_scale=0.001
    )
    row = int(in_nonzero["state_rows"][0].item())

    s_zero, v_zero, f_zero = oracle_chunk_h(
        in_zero["k"],
        in_zero["w"],
        in_zero["u"],
        in_zero["g_sum"],
        row_base=in_zero["row_base"],
        initial_final_state_vk=in_zero["final_state"],
        state_rows=in_zero["state_rows"],
        row_ends=in_zero["row_ends"],
        chunk=128,
    )
    s_nz, v_nz, f_nz = oracle_chunk_h(
        in_nonzero["k"],
        in_nonzero["w"],
        in_nonzero["u"],
        in_nonzero["g_sum"],
        row_base=in_nonzero["row_base"],
        initial_final_state_vk=in_nonzero["final_state"],
        state_rows=in_nonzero["state_rows"],
        row_ends=in_nonzero["row_ends"],
        chunk=128,
    )

    assert (v_nz - v_zero).abs().max().item() > 1e-4
    assert (s_nz - s_zero).abs().max().item() > 1e-4
    assert (f_nz[row] - f_zero[row]).abs().max().item() > 1e-4
    assert bool((f_nz[[0, 1, 3]] == FINAL_STATE_UNOWNED_SENTINEL).all().item())


@pytest.mark.cpu
@pytest.mark.probe
def test_oracle_packed_row_base_reset_isolation() -> None:
    configure_cpu_threads()
    t, h, hg, d, chunk = 512, 4, 2, 8, 128
    packed = generate_gdn_chunk_inputs(
        t=t, h=h, hg=hg, d=d, chunk=chunk, starts=(0, 256), resume=True, seed=99
    )
    row = int(packed["state_rows"][0].item())

    p_state, p_v, p_final = oracle_chunk_h(
        packed["k"],
        packed["w"],
        packed["u"],
        packed["g_sum"],
        row_base=packed["row_base"],
        initial_final_state_vk=packed["final_state"],
        state_rows=packed["state_rows"],
        row_ends=packed["row_ends"],
        chunk=chunk,
    )

    # First half (0..256) with resumed initial state
    first_state, first_v, _ = oracle_chunk_h(
        packed["k"][:256],
        packed["w"][:256],
        packed["u"][:256],
        packed["g_sum"][:, :256],
        initial_final_state_vk=packed["final_state"],
        state_rows=packed["state_rows"],
        row_ends=(256,),
        chunk=chunk,
    )
    # Second half (256..512) isolated from zero state due to row_base reset
    zero_pool = torch.zeros((1, h, d, d), dtype=torch.float32)
    second_state, second_v, second_final = oracle_chunk_h(
        packed["k"][256:],
        packed["w"][256:],
        packed["u"][256:],
        packed["g_sum"][:, 256:],
        initial_final_state_vk=zero_pool,
        state_rows=(0,),
        row_ends=(256,),
        chunk=chunk,
    )

    assert torch.equal(p_state, torch.cat([first_state, second_state], dim=0))
    assert torch.equal(p_v, torch.cat([first_v, second_v], dim=0))
    assert torch.equal(p_final[row], second_final[0])
    assert bool((p_final[[0, 1, 3]] == FINAL_STATE_UNOWNED_SENTINEL).all().item())

    # Without row_base reset, chunk 2 inherits state from chunk 1 and diverges.
    unreset_state, _, _ = oracle_chunk_h(
        packed["k"],
        packed["w"],
        packed["u"],
        packed["g_sum"],
        row_base=None,
        initial_final_state_vk=packed["final_state"],
        state_rows=packed["state_rows"],
        row_ends=packed["row_ends"],
        chunk=chunk,
    )
    chunk2_rows = slice(2 * h * d, 3 * h * d)
    assert not torch.equal(unreset_state[chunk2_rows], p_state[chunk2_rows])


@pytest.mark.cpu
@pytest.mark.probe
def test_oracle_short_conv_nonzero_history_tail_and_sentinel() -> None:
    configure_cpu_threads()
    in_zero = generate_short_conv_inputs(t=256, c=64, k=4, resume=False, state_row=2, pool_rows=4)
    in_nz = generate_short_conv_inputs(t=256, c=64, k=4, resume=True, state_row=2, pool_rows=4)

    y_zero, pool_zero = oracle_short_conv(
        in_zero["x_pad"], in_zero["w"], state_row=2, conv_state_pool=in_zero["conv_state"]
    )
    y_nz, pool_nz = oracle_short_conv(
        in_nz["x_pad"], in_nz["w"], state_row=2, conv_state_pool=in_nz["conv_state"]
    )

    # First K-1=3 tokens must differ when conv_state history is nonzero, while tokens >= 3 match.
    assert (y_nz[:3] - y_zero[:3]).abs().max().item() > 1e-4
    assert torch.allclose(y_nz[3:], y_zero[3:], atol=1e-12, rtol=1e-12)
    assert torch.equal(pool_nz[2], in_nz["x_pad"][256:259].to(torch.bfloat16))
    assert torch.equal(pool_zero[2], pool_nz[2])
    assert bool((pool_nz[[0, 1, 3]] == CONV_STATE_UNOWNED_SENTINEL).all().item())


@pytest.mark.cpu
@pytest.mark.probe
def test_oracle_cross_check_against_pypto_lib_references() -> None:
    gdn_dir = _resolve_pypto_lib_gdn_dir()
    if gdn_dir is None:
        pytest.skip("pypto-lib models/qwen3_8_27b not available")

    configure_cpu_threads()
    pypto_lib_root = gdn_dir.parents[1]
    added: list[str] = []
    for p in (str(gdn_dir), str(pypto_lib_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    try:
        from delta_rule_reference import chunk_h_ref  # type: ignore[import-not-found]
        from reference import flat_state  # type: ignore[import-not-found]
        from short_conv import golden_y  # type: ignore[import-not-found]

        # 1. Cross-check chunk_h oracle vs chunk_h_ref
        inputs = generate_gdn_chunk_inputs(t=256, h=48, hg=16, d=128, chunk=128, resume=True, seed=42)
        row = int(inputs["state_rows"][0].item())
        o_state, o_v_new, o_final_vk = oracle_chunk_h(
            inputs["k"],
            inputs["w"],
            inputs["u"],
            inputs["g_sum"],
            row_base=inputs["row_base"],
            initial_final_state_vk=inputs["final_state"],
            state_rows=inputs["state_rows"],
            row_ends=inputs["row_ends"],
            chunk=128,
        )
        init_kv = inputs["final_state"][row].transpose(-2, -1).contiguous()
        ref_state, ref_v_new, ref_final_kv = chunk_h_ref(
            inputs["k"],
            inputs["w"],
            inputs["u"],
            inputs["g_sum"].t(),
            128,
            init_kv,
            row_base=inputs["row_base"],
        )
        assert torch.allclose(o_state, flat_state(ref_state, dtype=torch.float64), atol=1e-12, rtol=1e-12)
        assert torch.allclose(o_v_new, ref_v_new, atol=1e-12, rtol=1e-12)
        assert torch.allclose(o_final_vk[row], ref_final_kv.transpose(-2, -1), atol=1e-12, rtol=1e-12)

        # 2. Cross-check short_conv oracle vs short_conv.golden_y
        conv_in = generate_short_conv_inputs(t=256, c=256, k=4, resume=True, seed=11)
        o_y, _ = oracle_short_conv(
            conv_in["x_pad"], conv_in["w"], row_base=conv_in["row_base"]
        )
        ref_y = golden_y(conv_in["x_pad"], conv_in["w"], k=4, row_base=conv_in["row_base"])
        assert torch.allclose(o_y.float(), ref_y, atol=1e-5, rtol=1e-5)
    finally:
        for p in added:
            if p in sys.path:
                sys.path.remove(p)


@pytest.mark.cpu
@pytest.mark.probe
def test_oracle_and_probe_reject_invalid_shapes() -> None:
    configure_cpu_threads()
    for bad_t in (0, 1, 17, 129):
        with pytest.raises(UnsupportedShapeError):
            generate_gdn_chunk_inputs(t=bad_t, h=4, hg=2, d=8, chunk=128)
        with pytest.raises(UnsupportedShapeError):
            run_chunk_h_probe(mode="compile_only", t=bad_t)

    # Bad head divisibility (H=5, HG=2)
    with pytest.raises(UnsupportedShapeError):
        generate_gdn_chunk_inputs(t=128, h=5, hg=2, d=8, chunk=128)

    # Bad short_conv T (must divide 256)
    with pytest.raises(UnsupportedShapeError):
        run_short_conv_probe(mode="compile_only", t=128)

    # Mismatched tensors in oracle_chunk_h and oracle_recurrent_delta_rule
    valid = generate_gdn_chunk_inputs(t=128, h=4, hg=2, d=8, chunk=128)
    with pytest.raises(UnsupportedShapeError):
        oracle_chunk_h(
            valid["k"][:17],
            valid["w"][:17],
            valid["u"][:17],
            valid["g_sum"][:, :17],
            chunk=128,
        )
    with pytest.raises(UnsupportedShapeError):
        oracle_recurrent_delta_rule(
            valid["q"], valid["k"], valid["v"], valid["beta"][:, :3], valid["g"]
        )


@pytest.mark.cpu
@pytest.mark.probe
def test_gdn_metrics_diff_thd_and_probe_g_scale_guards() -> None:
    ones = torch.ones((4, 4), dtype=torch.float32)
    for bad_thd in (0.0, -1e-3, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="diff_thd"):
            evaluate_gdn_metrics(ones, ones, diff_thd=bad_thd)  # type: ignore[arg-type]

    for bad_scale in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="g_scale"):
            run_chunk_h_probe(mode="compile_only", t=128, g_scale=bad_scale)  # type: ignore[arg-type]


@pytest.mark.cpu
@pytest.mark.probe
def test_a5_compile_only_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ok, reason = _can_compile_a5()
    if not ok:
        pytest.skip(reason)

    # Enforce strict no-NPU isolation inside CPU compile-only test.
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    build_dir = tmp_path / "build_output"
    ev_dir = tmp_path / "evidence"

    res_128 = run_chunk_h_probe(
        mode="compile_only",
        t=128,
        resume=True,
        evidence_dir=ev_dir,
        build_dir=build_dir,
    )
    assert res_128.passed, res_128.error
    assert res_128.execution_mode == "compile_only"
    assert res_128.npu_status == "NOT_RUN"

    res_conv = run_short_conv_probe(
        mode="compile_only",
        t=256,
        resume=True,
        evidence_dir=ev_dir,
        build_dir=build_dir,
    )
    assert res_conv.passed, res_conv.error
    assert res_conv.npu_status == "NOT_RUN"

    gaps = probe_a5_compile_gaps(
        evidence_dir=ev_dir,
        build_dir=build_dir,
        write_artifacts=True,
    )
    by_name = {g.target_name: g for g in gaps}
    assert by_name["gdn_layer(T=512)"].status == "BLOCKED"
    assert "Direct C2V promotion" in by_name["gdn_layer(T=512)"].error_message
    assert by_name["out_proj(BF16, T=512)"].status == "BLOCKED"
    assert "local_slot_num" in by_name["out_proj(BF16, T=512)"].error_message
    assert by_name["in_proj_qkv(W8A8, T=512)"].status == "BLOCKED"
    assert "local_slot_num" in by_name["in_proj_qkv(W8A8, T=512)"].error_message
    assert by_name["decode_gdn_kernels(T=1)"].status == "BLOCKED"
    assert (ev_dir / "gdn" / "a5_compile_gaps.json").is_file()
    assert (ev_dir / "gdn" / "a5_gdn_layer_blocker.log").is_file()


@pytest.mark.cpu
@pytest.mark.probe
def test_cli_cpu_oracle_entrypoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    rc = run_gdn_main(
        ["--mode", "cpu-oracle", "--with-conv", "--evidence-dir", str(tmp_path)]
    )
    assert rc == 0
    latest = tmp_path / "gdn" / "p0_gdn_latest.json"
    assert latest.is_file()
    payload = json.loads(latest.read_text(encoding="utf-8"))
    assert payload["probe_id"] == "P0-GDN"
    assert payload["execution_mode"] == "cpu_oracle"
    assert payload["npu_status"] == "NOT_RUN"
    assert payload["weight_source"] == "synthetic_random"
    assert payload["passed"] is True


@pytest.mark.npu
@pytest.mark.probe
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_chunk_h_t128_and_t256_nonzero_state(tmp_path: Path) -> None:
    build_dir = tmp_path / "build_output"
    res_128 = run_chunk_h_probe(
        mode="onboard",
        t=128,
        resume=True,
        build_dir=build_dir,
    )
    assert res_128.passed, res_128.error
    assert res_128.npu_status == "PASS"
    assert res_128.metrics["final_state"]["unowned_sentinel_ok"] is True
    assert res_128.execution_result["metadata"]["nonzero_state_contrast_ok"] is True
    assert res_128.execution_result["metadata"]["nonzero_state_delta_max"] > 1e-4

    res_256_nz = run_chunk_h_probe(
        mode="onboard",
        t=256,
        resume=True,
        build_dir=build_dir,
    )
    assert res_256_nz.passed, res_256_nz.error
    assert res_256_nz.npu_status == "PASS"
    assert res_256_nz.metrics["final_state"]["frob"] <= 1e-3
    assert res_256_nz.metrics["final_state"]["unowned_sentinel_ok"] is True
    assert res_256_nz.execution_result["metadata"]["nonzero_state_contrast_ok"] is True
    assert res_256_nz.execution_result["metadata"]["nonzero_v_new_delta_max"] > 1e-4

    res_256_zero = run_chunk_h_probe(
        mode="onboard",
        t=256,
        resume=False,
        build_dir=build_dir,
    )
    assert res_256_zero.passed, res_256_zero.error


@pytest.mark.npu
@pytest.mark.probe
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_chunk_h_t256_low_decay_final_state_nonzero_update(tmp_path: Path) -> None:
    build_dir = tmp_path / "build_output"
    res_low_nz = run_chunk_h_probe(
        mode="onboard",
        t=256,
        resume=True,
        g_scale=0.001,
        build_dir=build_dir,
    )
    assert res_low_nz.passed, res_low_nz.error
    assert res_low_nz.npu_status == "PASS"
    assert res_low_nz.metrics["final_state"]["frob"] <= 1e-3
    assert res_low_nz.metrics["final_state"]["unowned_sentinel_ok"] is True
    assert res_low_nz.execution_result["metadata"]["nonzero_state_contrast_ok"] is True
    assert res_low_nz.execution_result["metadata"]["nonzero_final_state_delta_max"] > 1e-4

    res_low_zero = run_chunk_h_probe(
        mode="onboard",
        t=256,
        resume=False,
        g_scale=0.001,
        build_dir=build_dir,
    )
    assert res_low_zero.passed, res_low_zero.error
    assert res_low_zero.npu_status == "PASS"


@pytest.mark.npu
@pytest.mark.probe
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_chunk_h_t512_packed_reset(tmp_path: Path) -> None:
    res_512 = run_chunk_h_packed_reset_probe(
        mode="onboard",
        t=512,
        starts=(0, 256),
        resume=True,
        build_dir=tmp_path / "build_output",
    )
    assert res_512.passed, res_512.error
    assert res_512.npu_status == "PASS"
    assert res_512.metrics["final_state"]["unowned_sentinel_ok"] is True


@pytest.mark.npu
@pytest.mark.probe
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_short_conv_nonzero_history(tmp_path: Path) -> None:
    res_conv = run_short_conv_probe(
        mode="onboard",
        t=256,
        resume=True,
        build_dir=tmp_path / "build_output",
    )
    assert res_conv.passed, res_conv.error
    assert res_conv.npu_status == "PASS"
    assert res_conv.metrics["y"]["bf16_allclose_ok"] is True
    assert res_conv.metrics["conv_state"]["unowned_sentinel_ok"] is True
    assert res_conv.execution_result["metadata"]["nonzero_history_contrast_ok"] is True
    assert res_conv.execution_result["metadata"]["nonzero_history_delta_first_tokens"] > 1e-4


@pytest.mark.npu
@pytest.mark.probe
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_record_a5_compile_gaps_evidence(tmp_path: Path) -> None:
    gaps = probe_a5_compile_gaps(
        build_dir=tmp_path / "build_output",
        write_artifacts=True,
    )
    assert any(g.target_name == "gdn_layer(T=512)" and g.status == "BLOCKED" for g in gaps)
