"""P0-MK0 and P0-MK1 megakernel probe tests.

CPU tests (`@pytest.mark.cpu`) run unconditionally with `ASCEND_RT_VISIBLE_DEVICES=""`
and verify:
- Pure-PyTorch CPU golden oracle determinism, shape/tile contracts, and BF16 evaluator
- Dependency analysis (Tensor Region L1/L2/L3 overlap, K-reduction, RAW/WAR/WAW,
  manual_scope edge-completeness checking, buffer reuse WAR, forward-progress bounds)
- [STRACE] parser & dispersion statistics + `ProfileTrace` population
- P0-MK0 static inspection & PyPTO `RuntimeKind` -> A5 runtime mapping
- Pure CPU PyPTO codegen across all 5 variants and 3 A5 runtimes
- `experiments.megakernel.run_mk1 --cpu-only` CLI

NPU tests (`@pytest.mark.npu`) cleanly `pytest.skip(...)` when
`ASCEND_RT_VISIBLE_DEVICES` is empty/unset, and execute real Card 2 probes when
a device lease is active.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from experiments.megakernel.dep_analysis import (
    ForwardProgressSpec,
    TaskNode,
    TensorAccess,
    TensorRegion,
    analyze_all_variants,
    analyze_intra_kernel_reduction,
    build_mk1_dag,
    check_tensor_region_overlap,
    compute_effective_wait_edges,
    verify_dag_synchronization,
)
from experiments.megakernel.mk0_inspect import (
    inspect_compiled_program_dir,
    query_pypto_runtime_mapping,
    run_mk0_static_inspection,
)
from experiments.megakernel.programs import RUNTIME_NAMES, VARIANT_NAMES, compile_variant
from experiments.megakernel.run_mk1 import main as run_mk1_main
from experiments.megakernel.spec import (
    DEFAULT_SPEC,
    MK1Inputs,
    MK1ProblemSpec,
    compute_golden,
    evaluate_bf16_error,
    make_inputs,
)
from experiments.megakernel.timing import (
    build_profile_trace,
    compute_distribution,
    parse_strace_rounds,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.cpu
@pytest.mark.probe
def test_spec_golden_oracle_determinism_and_tiles() -> None:
    assert DEFAULT_SPEC.m == 256
    assert DEFAULT_SPEC.k == 256
    assert DEFAULT_SPEC.n == 256
    assert DEFAULT_SPEC.tile_m == 64
    assert DEFAULT_SPEC.tile_n == 64
    assert DEFAULT_SPEC.k_tile == 64
    assert DEFAULT_SPEC.num_output_tiles == 16

    in1 = make_inputs(DEFAULT_SPEC)
    in2 = make_inputs(DEFAULT_SPEC)
    assert torch.equal(in1.a, in2.a)
    assert torch.equal(in1.b, in2.b)
    assert torch.equal(in1.c, in2.c)
    assert in1.a.dtype == torch.bfloat16
    assert in1.b.dtype == torch.bfloat16
    assert in1.c.dtype == torch.bfloat16

    g1 = compute_golden(in1, DEFAULT_SPEC)
    g2 = compute_golden(in2, DEFAULT_SPEC)
    assert g1.z_fp32.dtype == torch.float32
    assert g1.s_fp32.dtype == torch.float32
    assert g1.d_bf16.dtype == torch.bfloat16
    assert tuple(g1.d_bf16.shape) == (256, 256)
    assert torch.equal(g1.d_bf16, g2.d_bf16)

    with pytest.raises(ValueError, match="divisible"):
        MK1ProblemSpec(m=250)
    with pytest.raises(ValueError, match="fractal"):
        MK1ProblemSpec(m=240, tile_m=24)
    for bad_scale in (0.0, -0.25, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="input_scale"):
            MK1ProblemSpec(input_scale=bad_scale)  # type: ignore[arg-type]


@pytest.mark.cpu
@pytest.mark.probe
def test_spec_bf16_error_evaluator_pass_and_fail() -> None:
    inputs = make_inputs(DEFAULT_SPEC)
    golden = compute_golden(inputs, DEFAULT_SPEC)

    ok_report = evaluate_bf16_error(golden.d_bf16, golden.d_bf16)
    assert ok_report.passed is True
    assert ok_report.allclose_pass is True
    assert ok_report.ratio_pass is True
    assert ok_report.max_abs_err == 0.0
    assert ok_report.mismatch_ratio == 0.0

    # Deliberate corruption exceeding BF16 tolerances must fail
    corrupted = golden.d_bf16.clone()
    corrupted[:64, :64] = corrupted[:64, :64] + torch.tensor(0.5, dtype=torch.bfloat16)
    bad_report = evaluate_bf16_error(corrupted, golden.d_bf16)
    assert bad_report.passed is False
    assert bad_report.allclose_pass is False
    assert bad_report.mismatch_ratio > 0.02

    # Non-finite output must fail
    nan_tensor = golden.d_bf16.clone()
    nan_tensor[0, 0] = float("nan")
    nan_report = evaluate_bf16_error(nan_tensor, golden.d_bf16)
    assert nan_report.finite_pass is False
    assert nan_report.passed is False

    # Shape mismatch raises ValueError
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_bf16_error(torch.zeros((64, 64), dtype=torch.bfloat16), golden.d_bf16)

    # Wrong dtype in compute_golden raises ValueError
    with pytest.raises(ValueError, match="bfloat16"):
        compute_golden(MK1Inputs(a=inputs.a.float(), b=inputs.b, c=inputs.c), DEFAULT_SPEC)


@pytest.mark.cpu
@pytest.mark.probe
def test_dep_analysis_tensor_region_and_reduction() -> None:
    # Disjoint [64, 64] tiles in [256, 256] FP32 -> L2 hyper-rectangle NO_OVERLAP
    t00 = TensorRegion.row_major_view("Z", (256, 256), (0, 0), (64, 64), dtype_bytes=4)
    t01 = TensorRegion.row_major_view("Z", (256, 256), (0, 64), (64, 64), dtype_bytes=4)
    t10 = TensorRegion.row_major_view("Z", (256, 256), (64, 0), (64, 64), dtype_bytes=4)
    assert check_tensor_region_overlap(t00, t01) == "NO_OVERLAP"
    assert check_tensor_region_overlap(t00, t10) == "NO_OVERLAP"
    assert check_tensor_region_overlap(t00, t00) == "COVERED"

    # Whole-tensor handle forces L3 conservative OTHER despite logical tile disjointness
    whole00 = TensorRegion.row_major_view(
        "Z", (256, 256), (0, 0), (64, 64), dtype_bytes=4, is_whole_tensor_handle=True
    )
    whole01 = TensorRegion.row_major_view(
        "Z", (256, 256), (0, 64), (64, 64), dtype_bytes=4, is_whole_tensor_handle=True
    )
    assert check_tensor_region_overlap(whole00, whole01) == "OTHER"

    red = analyze_intra_kernel_reduction(DEFAULT_SPEC)
    assert red.mode == "intra_kernel_k_acc"
    assert red.k_chunks == 4
    assert red.cross_task_reduction_edges == 0
    assert red.init_cond_required is True


@pytest.mark.cpu
@pytest.mark.probe
def test_dep_analysis_raw_war_waw_and_completeness() -> None:
    for variant in ("normal_auto_coarse", "normal_auto_tiled", "manual_coarse", "manual_fine"):
        dag = build_mk1_dag(variant, DEFAULT_SPEC)
        rep = verify_dag_synchronization(variant, dag)
        assert rep.is_valid is True, f"{variant} invalid: {rep}"
        assert not rep.missing_raw
        assert not rep.missing_war
        assert not rep.missing_waw
        assert not rep.has_cycle

    fine_rep = verify_dag_synchronization("manual_fine", build_mk1_dag("manual_fine", DEFAULT_SPEC))
    assert fine_rep.task_count == 48
    assert fine_rep.critical_path_len == 3
    assert fine_rep.max_width_approximation == 16

    # Dropping a required RAW dep inside pl.manual_scope() MUST be caught
    broken_manual = build_mk1_dag(
        "manual_fine", DEFAULT_SPEC, drop_explicit_edge=("gemm_0_0", "silu_0_0")
    )
    broken_rep = verify_dag_synchronization("manual_fine_broken", broken_manual)
    assert broken_rep.is_valid is False
    assert len(broken_rep.missing_raw) == 1
    assert broken_rep.missing_raw[0].producer_id == "gemm_0_0"
    assert broken_rep.missing_raw[0].consumer_id == "silu_0_0"

    # Buffer reuse WAR in AUTO scope: TensorMap tracks RAW & WAW, NOT WAR
    war_dag = build_mk1_dag("normal_auto_tiled", DEFAULT_SPEC, reuse_z_after_silu=True)
    war_rep = verify_dag_synchronization("auto_tiled_buffer_reuse_war", war_dag)
    assert war_rep.is_valid is False
    assert not war_rep.missing_raw
    assert not war_rep.missing_waw
    assert len(war_rep.missing_war) == 16

    # Full summary helper
    summary = analyze_all_variants(DEFAULT_SPEC)
    war_probe = summary["buffer_reuse_untracked_war_probe"]
    assert isinstance(war_probe, dict)
    assert war_probe["is_valid"] is False

    # Forward progress & ring deadlock bounds
    tmr_deadlock = ForwardProgressSpec(
        runtime_name="tensormap_and_ringbuffer",
        task_count_in_scope=8192,
        ring_task_window=8192,
        hbg_graph_task_limit=4096,
        percounter_cnt_notify_used=49,
        percounter_cnt_notify_limit=1024,
        uses_retained_temp_bump_host_out=False,
        writes_full_output_tiles=True,
    )
    ok_tmr, issues_tmr = tmr_deadlock.evaluate()
    assert ok_tmr is False
    assert "FANOUT_SCOPE_BIT" in issues_tmr[0]


@pytest.mark.cpu
@pytest.mark.probe
def test_dep_analysis_asymmetric_inout_covered_retirement() -> None:
    """InOut retires prior TensorMap entry iff InOut region covers entry (Simpler tensormap.h)."""
    full_reg = TensorRegion.row_major_view("Z", (256, 256), (0, 0), (256, 256), dtype_bytes=4)
    sub_reg = TensorRegion.row_major_view("Z", (256, 256), (0, 0), (64, 64), dtype_bytes=4)
    other_sub = TensorRegion.row_major_view("Z", (256, 256), (64, 64), (64, 64), dtype_bytes=4)

    # 1. Sub-tile InOut must NOT retire a full-tensor producer entry
    tasks_sub_inout = [
        TaskNode(
            task_id="t_full_prod",
            stage="gemm",
            tile_idx=None,
            scope_mode="AUTO",
            accesses=(TensorAccess(full_reg, "OutputExisting"),),
        ),
        TaskNode(
            task_id="t_sub_inout",
            stage="silu",
            tile_idx=(0, 0),
            scope_mode="AUTO",
            accesses=(TensorAccess(sub_reg, "InOut"),),
        ),
        TaskNode(
            task_id="t_other_read",
            stage="mul",
            tile_idx=(1, 1),
            scope_mode="AUTO",
            accesses=(TensorAccess(other_sub, "Input"),),
        ),
    ]
    waits_sub = compute_effective_wait_edges(tasks_sub_inout)
    assert waits_sub["t_sub_inout"] == {"t_full_prod"}
    assert waits_sub["t_other_read"] == {"t_full_prod"}

    # 2. Full-tensor InOut DOES retire a prior sub-tile producer entry
    tasks_full_inout = [
        TaskNode(
            task_id="t_sub_prod",
            stage="gemm",
            tile_idx=(0, 0),
            scope_mode="AUTO",
            accesses=(TensorAccess(sub_reg, "OutputExisting"),),
        ),
        TaskNode(
            task_id="t_full_inout",
            stage="silu",
            tile_idx=None,
            scope_mode="AUTO",
            accesses=(TensorAccess(full_reg, "InOut"),),
        ),
        TaskNode(
            task_id="t_sub_read",
            stage="mul",
            tile_idx=(0, 0),
            scope_mode="AUTO",
            accesses=(TensorAccess(sub_reg, "Input"),),
        ),
    ]
    waits_full = compute_effective_wait_edges(tasks_full_inout)
    assert waits_full["t_full_inout"] == {"t_sub_prod"}
    assert waits_full["t_sub_read"] == {"t_full_inout"}


@pytest.mark.cpu
@pytest.mark.probe
def test_strace_parser_and_distribution_stats(tmp_path: Path) -> None:
    # Realistic [STRACE] log: 1 warmup + 3 measured rounds (HBG/percounter with aicore_wall)
    sample_lines: list[str] = [
        # Prewarm non-dispatch invocation should be ignored
        "[STRACE] v=1 pid=100 tid=100 inv=1 hid=0 depth=0 name=chip.prewarm.build ts=1000 dur=5000",
    ]
    host_durs_ns = [900_000, 400_000, 420_000, 410_000]
    dev_durs_ns = [800_000, 300_000, 330_000, 310_000]
    aicore_durs_ns = [700_000, 260_000, 280_000, 270_000]
    for idx, (h_ns, d_ns, a_ns) in enumerate(zip(host_durs_ns, dev_durs_ns, aicore_durs_ns), start=2):
        base_ts = idx * 10_000_000
        sample_lines.append(
            f"[STRACE] v=1 pid=100 tid=100 inv={idx} hid=deadbeef depth=0 name=chip.run ts={base_ts} dur={h_ns}"
        )
        sample_lines.append(
            f"[STRACE] v=1 pid=100 tid=100 inv={idx} hid=deadbeef depth=1 name=chip.run.bind ts={base_ts + 1000} dur=20000"
        )
        sample_lines.append(
            f"[STRACE] v=1 pid=100 tid=100 inv={idx} hid=deadbeef depth=2 name=chip.run.runner_run.device_wall ts=100 dur={d_ns} clk=dev"
        )
        sample_lines.append(
            f"[STRACE] v=1 pid=100 tid=100 inv={idx} hid=deadbeef depth=2 name=chip.run.runner_run.aicore_wall ts=120 dur={a_ns} clk=dev clock_source=aicore"
        )

    series = parse_strace_rounds("\n".join(sample_lines), warmup=1, rounds=3, launches_per_round=1)
    assert series.host_wall_us == (400.0, 420.0, 410.0)
    assert series.device_wall_us == (300.0, 330.0, 310.0)
    assert series.aicore_wall_us == (260.0, 280.0, 270.0)

    dist = compute_distribution(series.device_wall_us)
    assert dist.count == 3
    assert dist.median == pytest.approx(310.0)
    assert dist.min == pytest.approx(300.0)
    assert dist.max == pytest.approx(330.0)
    assert dist.iqr == pytest.approx(15.0)

    trace = build_profile_trace(
        compile_time_ms=120.0,
        init_time_ms=45.0,
        transfer_time_ms=2.5,
        round_series=series,
        task_count=48,
        raw_trace_path=str(tmp_path / "strace.log"),
    )
    assert trace.steady_state_ms == pytest.approx(0.310)
    assert trace.task_count == 48

    # TMR log (no aicore_wall, multi-launch standalone = 3 launches/round)
    tmr_lines: list[str] = []
    inv_id = 10
    for r in range(3):  # 1 warmup + 2 rounds
        for l_idx in range(3):
            inv_id += 1
            dur_d = 100_000 * (r + 1)
            dur_h = 150_000 * (r + 1)
            tmr_lines.append(
                f"[STRACE] v=1 pid=200 tid=200 inv={inv_id} hid=cafe000{l_idx} depth=0 name=chip.run ts={inv_id * 1_000_000} dur={dur_h}"
            )
            tmr_lines.append(
                f"[STRACE] v=1 pid=200 tid=200 inv={inv_id} hid=cafe000{l_idx} depth=2 name=chip.run.runner_run.device_wall ts=0 dur={dur_d} clk=dev"
            )
    tmr_series = parse_strace_rounds("\n".join(tmr_lines), warmup=1, rounds=2, launches_per_round=3)
    assert tmr_series.aicore_wall_us is None
    assert tmr_series.device_wall_us == (600.0, 900.0)
    assert tmr_series.stats_dict()["aicore_wall_us"] == "NOT_RUN"


@pytest.mark.cpu
@pytest.mark.probe
def test_mk0_static_inspection_and_runtime_mapping() -> None:
    mapping = query_pypto_runtime_mapping("a5")
    assert mapping["TENSORMAP_AND_RINGBUFFER"]["implementation_name"] == "tensormap_and_ringbuffer"
    assert mapping["TENSORMAP_AND_RINGBUFFER"]["is_host_build_graph"] is False
    assert mapping["HOST_BUILD_GRAPH"]["implementation_name"] == "percounter"
    assert mapping["HOST_BUILD_GRAPH"]["is_host_build_graph"] is True
    assert mapping["HOST_BUILD_GRAPH_EXPERIMENTAL"]["implementation_name"] == "host_build_graph"
    assert mapping["HOST_BUILD_GRAPH_EXPERIMENTAL"]["is_host_build_graph"] is True

    static_report = run_mk0_static_inspection()
    assert static_report["upstream_lock_schema"] == 1
    simpler = static_report["simpler_build_artifacts"]
    if simpler.get("available"):
        for rt_name in RUNTIME_NAMES:
            rt_info = simpler["onboard_runtimes"][rt_name]
            assert rt_info["dir_exists"] is True
            assert rt_info["files"]["libhost_runtime.so"]["exists"] is True
            assert rt_info["profiling_macros"].get("SIMPLER_DFX") == 1
        assert simpler["default_profiling_macros"].get("SIMPLER_HOST_STRACE") == 1


@pytest.mark.cpu
@pytest.mark.probe
def test_pypto_cpu_codegen_variants_and_runtimes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")

    # 1. Verify all 5 variants emit valid orchestration C++ and .pto IR via fast skip_ptoas=True
    for variant in VARIANT_NAMES:
        comp = compile_variant(
            variant,
            runtime_name="tensormap_and_ringbuffer",
            output_dir=tmp_path,
            skip_ptoas=True,
        )
        assert comp.compile_time_ms > 0.0
        for key, cdir in comp.compile_dirs.items():
            info = inspect_compiled_program_dir(cdir)
            assert info["pto_files"], f"No .pto files emitted for {variant}/{key}"
            assert "main.cpp" in info["orchestration"]
            orch = info["orchestration"]["main.cpp"]
            if variant.startswith("manual_"):
                assert orch["has_manual_scope"] is True
                assert orch["set_dependencies_count"] >= 2
            else:
                assert orch["has_auto_scope"] is True
                assert orch["has_manual_scope"] is False

    # 2. Verify full ptoas CPU codegen emits kernel_config.py with exact A5 runtime names
    for rt_name in RUNTIME_NAMES:
        comp_rt = compile_variant(
            "manual_fine",
            runtime_name=rt_name,
            output_dir=tmp_path,
            skip_ptoas=False,
        )
        info = inspect_compiled_program_dir(comp_rt.compile_dirs["main"])
        assert info["kernel_config_exists"] is True
        assert info["selected_runtime"] == rt_name
        orch = info["orchestration"]["main.cpp"]
        assert orch["has_manual_scope"] is True
        assert orch["set_dependencies_count"] == 2
        assert orch["rt_submit_aic_count"] == 1
        assert orch["rt_submit_aiv_count"] == 2


@pytest.mark.cpu
@pytest.mark.probe
def test_run_mk1_cpu_only_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    rc = run_mk1_main(
        [
            "--cpu-only",
            "--variants",
            "normal_auto_coarse,manual_fine",
            "--runtimes",
            "tensormap_and_ringbuffer,percounter",
            "--evidence-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    report_json = tmp_path / "mk1_report.json"
    summary_md = tmp_path / "mk1_summary.md"
    assert report_json.is_file()
    assert summary_md.is_file()
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "cpu_only"
    assert payload["oracle_self_check"]["passed"] is True
    assert all(row["status"] == "PASS" for row in payload["codegen_checks"])


@pytest.mark.npu
@pytest.mark.probe
def test_mk0_mk1_npu_probe(tmp_path: Path) -> None:
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not visible:
        pytest.skip("ASCEND_RT_VISIBLE_DEVICES is empty/unset; skipping NPU P0-MK0/MK1 probe")

    ev_root = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
    out_dir = (Path(ev_root) / "mk") if ev_root else (tmp_path / "mk")
    rc = run_mk1_main(
        [
            "--npu",
            "--warmup",
            "5",
            "--rounds",
            "20",
            "--evidence-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "mk1_report.json").read_text(encoding="utf-8"))
    runs = report["runs"]
    assert len(runs) == len(VARIANT_NAMES) * len(RUNTIME_NAMES)
    by_key = {(r["runtime_name"], r["variant"]): r for r in runs}

    for rt_name in RUNTIME_NAMES:
        for variant in VARIANT_NAMES:
            row = by_key[(rt_name, variant)]
            assert row["status"] == "PASS", f"{rt_name}/{variant} failed: {row}"
            assert row["steady_state_copy_bytes_h2d"] == 0
            assert row["steady_state_copy_bytes_d2h"] == 0
            assert row["error_metrics"]["passed"] is True
            assert all(v == rt_name for v in row["compiled_runtime_names"].values())
            assert all(art["selected_runtime"] == rt_name for art in row["artifacts"].values())
            if rt_name in ("percounter", "host_build_graph"):
                assert isinstance(row["steady_state_aicore_wall_ms"], float)
            else:
                assert row["steady_state_aicore_wall_ms"] == "NOT_RUN"

        for tiled_variant in ("normal_auto_tiled", "manual_fine"):
            dfx = by_key[(rt_name, tiled_variant)]["dfx"]
            assert isinstance(dfx, dict), f"Missing DFX dict for {rt_name}/{tiled_variant}: {dfx}"
            assert dfx.get("deps_json_path") and Path(dfx["deps_json_path"]).is_file()
            assert dfx.get("swimlane_paths") and all(Path(p).is_file() for p in dfx["swimlane_paths"])
            if rt_name == "percounter":
                assert dfx.get("pmu_status") == "NOT_RUN"
            else:
                assert dfx.get("pmu_status") == "PASS"
                assert dfx.get("pmu_csv_path") and Path(dfx["pmu_csv_path"]).is_file()
