"""MK2 Decode GDN Block (T=1) megakernel probe tests.

CPU tests (`@pytest.mark.cpu`) run unconditionally with `ASCEND_RT_VISIBLE_DEVICES=""`
and verify:
- MK2-R0 Simpler scheduler analysis completeness (`docs/mk2_scheduler_analysis.md`)
- MK2-R1 Decode GDN Block (`T=1`) DAG construction, buffer lifetimes, GM-spill
  classification, and RAW/WAR/WAW hazard verification (including fault injection)
- Independent `ail.models.qwen3_8_gdn.golden` T=1 oracle determinism and evaluator
- MK2-R2..R4 pure CPU PyPTO compilation across all 5 variants and 3 A5 runtimes
- `experiments.megakernel.run_mk2 --cpu-only` CLI and JSON/Markdown output contracts

NPU tests (`@pytest.mark.npu`) cleanly `pytest.skip(...)` when
`ASCEND_RT_VISIBLE_DEVICES` is unset, and verify real Ascend950 execution &
golden accuracy when executed inside an authorized AgentGates device lease.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from ail.models.qwen3_8_gdn.config import QWEN3_8_27B_GDN_CONFIG
from experiments.megakernel.mk0_inspect import inspect_compiled_program_dir
from experiments.megakernel.mk2_gdn_dag import (
    MK2_VARIANT_NAMES,
    analyze_all_gdn_dags,
    build_gdn_decode_buffers,
    build_gdn_decode_dag,
    compute_gdn_decode_golden_steps,
    evaluate_gdn_outputs,
    prepare_gdn_decode_inputs,
)
from experiments.megakernel.mk2_gdn_programs import RUNTIME_NAMES, compile_mk2_variant
from experiments.megakernel.run_mk2 import main as run_mk2_main
from experiments.megakernel.run_mk2 import run_npu_probe

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.cpu
@pytest.mark.probe
def test_mk2_scheduler_analysis_covers_all_10_questions() -> None:
    doc_path = REPO_ROOT / "docs" / "mk2_scheduler_analysis.md"
    assert doc_path.is_file(), f"Missing MK2-R0 report: {doc_path}"
    text = doc_path.read_text(encoding="utf-8")
    for q_idx in range(1, 11):
        assert f"## Q{q_idx}." in text, f"Missing heading Q{q_idx} in {doc_path}"
    for key_symbol in (
        "tensormap_and_ringbuffer",
        "percounter",
        "host_build_graph",
        "CalendarCache",
        "CalendarTraining",
        "DATA_MAIN_BASE",
        "CntNotify",
        "OUT_OF_ORDER_STORE_BARRIER",
        "scheduler_extension_select",
        "run_ready_dispatch_loop",
    ):
        assert key_symbol in text, f"Missing verified Simpler symbol {key_symbol!r}"


@pytest.mark.cpu
@pytest.mark.probe
def test_mk2_gdn_decode_dag_variants_and_buffers() -> None:
    buffers = build_gdn_decode_buffers(QWEN3_8_27B_GDN_CONFIG)
    by_name = {b.name: b for b in buffers}
    assert by_name["x_t"].shape == (1, 5120)
    assert by_name["conv_state"].shape == (3, 10240)
    assert by_name["recurrent_state"].shape == (48 * 128, 128)
    assert by_name["conv_state"].persistent_across_steps is True
    assert by_name["recurrent_state"].persistent_across_steps is True
    assert by_name["qkv_buf"].persistent_across_steps is False

    all_dags = analyze_all_gdn_dags(QWEN3_8_27B_GDN_CONFIG)
    assert tuple(all_dags.keys()) == MK2_VARIANT_NAMES

    standalone = build_gdn_decode_dag("standalone")
    auto_coarse = build_gdn_decode_dag("normal_auto_coarse")
    auto_tiled = build_gdn_decode_dag("normal_auto_tiled")
    manual_coarse = build_gdn_decode_dag("manual_coarse")
    manual_fine = build_gdn_decode_dag("manual_fine")

    assert standalone.host_launch_count == 9
    assert auto_coarse.host_launch_count == 1
    assert manual_coarse.host_launch_count == 1
    assert auto_tiled.host_launch_count == 1
    assert manual_fine.host_launch_count == 1

    assert standalone.task_count == 9
    assert auto_coarse.task_count == 9
    assert manual_coarse.task_count == 9
    assert auto_tiled.task_count == 118
    assert manual_fine.task_count == 118

    assert (standalone.aic_task_count, standalone.aiv_task_count, standalone.mix_task_count) == (4, 4, 1)
    assert (auto_coarse.aic_task_count, auto_coarse.aiv_task_count, auto_coarse.mix_task_count) == (4, 4, 1)
    assert (manual_coarse.aic_task_count, manual_coarse.aiv_task_count, manual_coarse.mix_task_count) == (4, 4, 1)
    assert (auto_tiled.aic_task_count, auto_tiled.aiv_task_count, auto_tiled.mix_task_count) == (34, 74, 10)
    assert (manual_fine.aic_task_count, manual_fine.aiv_task_count, manual_fine.mix_task_count) == (34, 74, 10)

    assert auto_coarse.hazard_count == 12
    assert auto_tiled.hazard_count == 360
    assert manual_fine.hazard_count == 360
    assert manual_coarse.explicit_edge_count == 9
    assert manual_fine.explicit_edge_count == 264

    for dag in (standalone, auto_coarse, auto_tiled, manual_coarse, manual_fine):
        assert dag.verification.is_valid, dag.verification
        assert dag.verification.missing_raw == ()
        assert dag.verification.missing_war == ()
        assert dag.verification.missing_waw == ()
        assert not dag.verification.has_cycle
        assert all(fp["passed"] for fp in dag.forward_progress.values())
        assert all(edge.causes_gm_spill for edge in dag.classified_edges)


@pytest.mark.cpu
@pytest.mark.probe
def test_mk2_gdn_dag_manual_fault_injection_catches_missing_edge() -> None:
    bad_coarse = build_gdn_decode_dag(
        "manual_coarse", drop_explicit_edge=("short_conv", "qk_norm_and_gates")
    )
    assert not bad_coarse.verification.is_valid
    assert len(bad_coarse.verification.missing_raw) >= 1

    bad_fine = build_gdn_decode_dag(
        "manual_fine", drop_explicit_edge=("in_proj_a", "gdn_gates")
    )
    assert not bad_fine.verification.is_valid
    assert len(bad_fine.verification.missing_raw) == 1
    assert bad_fine.verification.missing_raw[0].tensor_name == "a_buf"


@pytest.mark.cpu
@pytest.mark.probe
def test_mk2_gdn_golden_oracle_and_evaluator_contract() -> None:
    p1 = prepare_gdn_decode_inputs(QWEN3_8_27B_GDN_CONFIG, seed=20261202)
    p2 = prepare_gdn_decode_inputs(QWEN3_8_27B_GDN_CONFIG, seed=20261202)
    assert torch.equal(p1.x_t, p2.x_t)
    assert torch.equal(p1.init_conv_state, p2.init_conv_state)
    assert torch.equal(p1.init_rec_state, p2.init_rec_state)
    assert float(p1.init_conv_state.abs().max().item()) > 0.0
    assert float(p1.init_rec_state.abs().max().item()) > 0.0

    o1, c1, r1 = compute_gdn_decode_golden_steps(p1, num_steps=1)
    o3, c3, r3 = compute_gdn_decode_golden_steps(p1, num_steps=3)
    assert tuple(o1.shape) == (1, QWEN3_8_27B_GDN_CONFIG.hidden_size)
    assert not torch.equal(r1, r3), "Multi-step state must genuinely mutate across decode steps"

    ok = evaluate_gdn_outputs(
        out_actual=o3,
        conv_actual=c3,
        rec_actual_2d=r3.reshape(-1, QWEN3_8_27B_GDN_CONFIG.linear_value_head_dim),
        out_golden=o3,
        conv_golden=c3,
        rec_golden_3d=r3,
    )
    assert ok["passed"] is True

    bad_nan = o3.clone()
    bad_nan[0, 0] = float("nan")
    fail_nan = evaluate_gdn_outputs(
        out_actual=bad_nan,
        conv_actual=c3,
        rec_actual_2d=r3.reshape(-1, QWEN3_8_27B_GDN_CONFIG.linear_value_head_dim),
        out_golden=o3,
        conv_golden=c3,
        rec_golden_3d=r3,
    )
    assert fail_nan["passed"] is False
    assert fail_nan["tensors"]["out_t"]["nan_inf_count"] == 1

    fail_drift = evaluate_gdn_outputs(
        out_actual=torch.zeros_like(o3),
        conv_actual=c3,
        rec_actual_2d=r3.reshape(-1, QWEN3_8_27B_GDN_CONFIG.linear_value_head_dim),
        out_golden=o3,
        conv_golden=c3,
        rec_golden_3d=r3,
    )
    assert fail_drift["passed"] is False


@pytest.mark.cpu
@pytest.mark.probe
def test_mk2_gdn_cpu_codegen_all_variants_and_runtimes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    # 1. Fast skip_ptoas=True verification across all 5 variants and runtimes
    for variant in MK2_VARIANT_NAMES:
        rts = RUNTIME_NAMES if variant in ("normal_auto_tiled", "manual_fine") else (RUNTIME_NAMES[0],)
        for rt_name in rts:
            compiled = compile_mk2_variant(
                variant,
                runtime_name=rt_name,
                output_dir=tmp_path,
                skip_ptoas=True,
            )
            assert compiled.launch_count == (9 if variant == "standalone" else 1)
            for key, cdir in compiled.compile_dirs.items():
                info = inspect_compiled_program_dir(cdir)
                assert info["pto_files"], f"No .pto files emitted for {variant}/{rt_name}/{key}"
                orch = info["orchestration"].get("main.cpp")
                assert orch is not None, f"Missing orchestration/main.cpp for {variant}/{rt_name}/{key}"
                if variant in ("manual_coarse", "manual_fine"):
                    assert orch["has_manual_scope"] is True
                    assert orch["set_dependencies_count"] >= 5
                    assert orch["rt_submit_dummy_count"] == 0
                else:
                    assert orch["has_auto_scope"] is True
                    assert orch["has_manual_scope"] is False

    # 2. Full ptoas codegen verification across all 3 A5 runtimes if ptoas is configured
    if not os.environ.get("PTOAS_ROOT"):
        venv_ptoas = REPO_ROOT.parent / ".ail_venv" / "bin" / "ptoas"
        if venv_ptoas.is_file():
            monkeypatch.setenv("PTOAS_ROOT", str(venv_ptoas.parent))
    if os.environ.get("PTOAS_ROOT"):
        for rt_name in RUNTIME_NAMES:
            comp_rt = compile_mk2_variant(
                "manual_fine",
                runtime_name=rt_name,
                output_dir=tmp_path,
                skip_ptoas=False,
            )
            info = inspect_compiled_program_dir(comp_rt.compile_dirs["main"])
            assert info["kernel_config_exists"] is True
            assert info["selected_runtime"] == rt_name


@pytest.mark.cpu
@pytest.mark.probe
def test_mk2_run_cli_cpu_only(tmp_path: Path) -> None:
    ev_dir = tmp_path / "mk2_cpu_evidence"
    json_out = tmp_path / "mk2_cpu.json"
    rc = run_mk2_main(
        [
            "--cpu-only",
            "--skip-ptoas",
            "--evidence-dir",
            str(ev_dir),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    assert json_out.is_file()
    assert (ev_dir / "mk2_report.json").is_file()
    md_path = ev_dir / "mk2_report.md"
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Tasks (AIC/AIV/MIX)" in md_text
    assert "Hazards / ExplicitDeps" in md_text

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["mode"] == "cpu_only"
    assert payload["status"] == "PASS"
    assert payload["passed"] is True
    assert len(payload["runs"]) == 13
    assert all(r["status"] == "PASS" for r in payload["runs"])
    assert all(r["explicit_edge_count"] >= 0 for r in payload["runs"])
    assert len(payload["mk2_r5_research_questions"]) >= 4


@pytest.mark.npu
@pytest.mark.probe
def test_mk2_npu_gdn_smoke_across_runtimes(tmp_path: Path) -> None:
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not visible:
        pytest.skip("ASCEND_RT_VISIBLE_DEVICES is unset; skipping real-device MK2 NPU test")

    report = run_npu_probe(
        variants=("manual_fine",),
        runtimes=("percounter",),
        matrix_mode="standard",
        warmup=2,
        rounds=5,
        evidence_dir=tmp_path / "mk2_npu_smoke",
    )
    assert report["passed"] is True, report
    assert report["status"] == "PASS"
    for row in report["runs"]:
        assert row["status"] == "PASS", row
        assert row["steady_state_copy_bytes_h2d"] == 0
        assert row["steady_state_copy_bytes_d2h"] == 0
        assert row["accuracy_step1"]["passed"] is True
        assert row["accuracy_multistep"]["passed"] is True
        if row["variant"] == "manual_fine" and row["runtime_name"] == "percounter":
            assert row["dfx"]["pmu_status"] == "NOT_RUN"
