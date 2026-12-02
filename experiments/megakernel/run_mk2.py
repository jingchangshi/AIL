"""CLI entrypoint and benchmark runner for MK2 Decode GDN Block Megakernel research."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

from ail.models.qwen3_8_gdn.config import QWEN3_8_27B_GDN_CONFIG
from experiments.megakernel.mk0_inspect import (
    collect_npu_dfx_evidence,
    inspect_compiled_program_dir,
    require_npu_authorized,
    run_mk0_static_inspection,
)
from experiments.megakernel.mk2_gdn_dag import (
    MK2_VARIANT_NAMES,
    analyze_all_gdn_dags,
    build_gdn_decode_dag,
    compute_gdn_decode_golden_steps,
    evaluate_gdn_outputs,
    prepare_gdn_decode_inputs,
)
from experiments.megakernel.mk2_gdn_programs import (
    CompiledMk2Variant,
    RUNTIME_NAMES,
    compile_mk2_variant,
)
from experiments.megakernel.timing import (
    _capture_fd_stderr,
    build_profile_trace,
    compute_distribution,
    parse_strace_invocations,
    parse_strace_rounds,
)
from runners.config import load_runtime_config


def _parse_csv_selection(raw: str, allowed: tuple[str, ...], *, label: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return allowed
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not items:
        raise ValueError(f"Empty {label} selection")
    unknown = [item for item in items if item not in allowed]
    if unknown:
        raise ValueError(f"Unsupported {label}(s) {unknown}; allowed: {allowed}")
    return items


def _build_execution_matrix(
    variants: tuple[str, ...],
    runtimes: tuple[str, ...],
    *,
    matrix_mode: str,
) -> list[tuple[str, str]]:
    """Build `(runtime_name, variant)` pairs ordering TMR first, then percounter and HBG."""
    pairs: list[tuple[str, str]] = []
    for rt in runtimes:
        for var in variants:
            if matrix_mode == "standard" and rt != "tensormap_and_ringbuffer" and var == "standalone":
                continue
            pairs.append((rt, var))
    return pairs


def _split_cold_warmup_steady(
    log_text: str,
    *,
    warmup: int,
    rounds: int,
    launches_per_round: int,
) -> dict[str, Any]:
    """Compute cold-start (round 0), warmup, and steady-state raw samples + IQRs."""
    invocations = parse_strace_invocations(log_text)
    expected = (warmup + rounds) * launches_per_round
    if len(invocations) != expected:
        raise RuntimeError(
            f"Incomplete [STRACE] dispatch count: expected {expected} "
            f"(warmup={warmup}, rounds={rounds}, launches={launches_per_round}), got {len(invocations)}"
        )

    def _sum_round(chunk: list[Any], attr: str) -> float | None:
        vals = [getattr(inv, attr) for inv in chunk]
        if any(v is None for v in vals):
            return None
        return float(sum(float(v) for v in vals))

    all_rounds: list[dict[str, Any]] = []
    total_r = warmup + rounds
    for r in range(total_r):
        chunk = invocations[r * launches_per_round : (r + 1) * launches_per_round]
        phase = "cold_start" if r == 0 else ("warmup" if r < warmup else "steady_state")
        all_rounds.append(
            {
                "round_idx": r,
                "phase": phase,
                "host_wall_us": _sum_round(chunk, "host_wall_us"),
                "device_wall_us": _sum_round(chunk, "device_wall_us"),
                "aicore_wall_us": _sum_round(chunk, "aicore_wall_us"),
                "effective_us": _sum_round(chunk, "effective_us"),
                "bind_us": _sum_round(chunk, "bind_us"),
            }
        )

    steady = [row for row in all_rounds if row["phase"] == "steady_state"]
    dist: dict[str, Any] = {}
    for metric in ("host_wall_us", "device_wall_us", "aicore_wall_us", "effective_us", "bind_us"):
        vals = [row[metric] for row in steady]
        if vals and all(v is not None for v in vals):
            s = compute_distribution([float(v) for v in vals])
            dist[metric] = {
                **s.to_dict(),
                "raw_samples_us": [round(float(v), 3) for v in vals],
            }
        else:
            dist[metric] = "NOT_RUN"

    return {
        "cold_start_round0": all_rounds[0] if all_rounds else None,
        "warmup_rounds": [row for row in all_rounds if row["phase"] == "warmup"],
        "steady_state_distributions": dist,
        "all_rounds": all_rounds,
    }


def _classify_variant_capabilities(
    variant: str,
    runtime_name: str,
    dag_dict: dict[str, Any],
    *,
    accuracy_passed: bool,
    steady_h2d_bytes: int,
    steady_d2h_bytes: int,
) -> dict[str, Any]:
    """Explicitly separate substantiated capabilities (no overclaiming)."""
    single_launch = dag_dict["host_launch_count"] == 1
    multi_op_dag = dag_dict["task_count"] >= 9 and single_launch
    resident_sched = single_launch and (
        runtime_name in ("percounter", "host_build_graph")
        or (steady_h2d_bytes == 0 and steady_d2h_bytes == 0)
    )
    return {
        "single_host_launch": single_launch,
        "multi_op_task_dag": multi_op_dag,
        "device_resident_scheduling": (
            resident_sched and runtime_name in ("percounter", "host_build_graph")
        ),
        "steady_state_device_resident_buffers": (
            steady_h2d_bytes == 0 and steady_d2h_bytes == 0 and accuracy_passed
        ),
        "cross_task_kernel_fusion": False,
        "cross_task_onchip_intermediate_reuse": False,
        "persistent_multi_step_loop_kernel": False,
        "notes": (
            "Inter-task GM spills occur at every task boundary across Simpler tasks; "
            "intra-task UB/L0C tiling (e.g., [32,128] sub-tiling inside delta_rule) stays on-chip."
        ),
    }


def _synthesize_mk2_r5_questions(runs: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    """Return concrete minimal auto-Megakernel compiler research questions grounded in MK2."""
    by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    if runs:
        for row in runs:
            by_pair[(str(row.get("runtime_name")), str(row.get("variant")))] = row

    def _dev_med(rt: str, var: str) -> str:
        row = by_pair.get((rt, var))
        if not row or row.get("status") != "PASS":
            return "unmeasured"
        dw = row.get("steady_state_device_wall_ms")
        hw = row.get("steady_state_host_wall_ms")
        return f"device_med={dw}ms (host_med={hw}ms)"

    return [
        {
            "id": "RQ1_granularity_vs_gm_spill_and_dispatch",
            "title": "Optimal Task Granularity Trade-off Under Forced Inter-Task GM Spill",
            "observation": (
                f"Coarse (9 tasks) vs Tiled (118 tasks) on TMR: "
                f"auto_coarse={_dev_med('tensormap_and_ringbuffer', 'normal_auto_coarse')}, "
                f"auto_tiled={_dev_med('tensormap_and_ringbuffer', 'normal_auto_tiled')}, "
                f"standalone={_dev_med('tensormap_and_ringbuffer', 'standalone')}."
            ),
            "research_question": (
                "Given Simpler's OUT_OF_ORDER_STORE_BARRIER GM-spill boundary between scheduled tasks, "
                "what analytical cost model (parallelism saturation vs dispatch overhead + GM write/read bytes) "
                "selects the Pareto-optimal split between coarse fused Vector/Cube stages and tiled parallel tasks?"
            ),
        },
        {
            "id": "RQ2_scheduler_selection_and_calendar_training",
            "title": "Compiler-Guided Runtime Selection (TMR vs Percounter vs HBG) & Cold-Start Amortization",
            "observation": (
                f"Tiled Manual across runtimes: TMR={_dev_med('tensormap_and_ringbuffer', 'manual_fine')}, "
                f"percounter={_dev_med('percounter', 'manual_fine')}, "
                f"host_build_graph={_dev_med('host_build_graph', 'manual_fine')}."
            ),
            "research_question": (
                "How can the compiler classify static shape-bucketed DAGs (like T=1 GDN Decode) to target "
                "percounter's Peer-DMB static Calendar (and amortize CalendarTraining cache miss) while "
                "automatically routing dynamic control/imbalanced workloads to HBG resident dynamic dispatch?"
            ),
        },
        {
            "id": "RQ3_intra_task_fusion_for_c2v_and_delta_rule",
            "title": "Targeted Intra-Task Fusion Across T=1 Matvec-to-Vector & Recurrent State Boundaries",
            "observation": (
                "In Decode T=1, 4 input projections + out_proj (M=1 padded to M=16) and short_conv + qk_norm "
                "spill 156.8 KiB of intermediates across GM task edges, while delta_rule's 48 heads read/write 3.0 MiB recurrent_state."
            ),
            "research_question": (
                "Can an automated pass selectively fuse consecutive low-footprint AIV stages (e.g. short_conv -> qk_norm) "
                "or Cube->Vector C2V pipelines (pl.split_aiv + pl.cross_core_slot) inside UB/L1 while keeping "
                "48-head delta_rule parallelized across all AIV cores?"
            ),
        },
        {
            "id": "RQ4_static_alias_and_war_verification",
            "title": "Compile-Time TensorMap Region Aliasing & InOut State WAR Verification",
            "observation": (
                "GDN Decode updates conv_state [3,10240] and recurrent_state [48,128,128] in-place across steps; "
                "manual_fine requires 360 explicit slice-level dependency edges for hazard-free execution."
            ),
            "research_question": (
                "What minimal region-based static verifier can prove L2 hyper-rectangle disjointness for InOut "
                "state slices and automatically synthesize missing WAR edges when buffer lifetimes overlap under AUTO or MANUAL scopes?"
            ),
        },
    ]


def _benchmark_gdn_npu_case(
    compiled: CompiledMk2Variant,
    *,
    warmup: int,
    rounds: int,
    out_dir: Path,
    device_id: int,
) -> dict[str, Any]:
    """Execute one compiled Decode GDN Block `(variant, runtime_name)` on authorized NPU."""
    require_npu_authorized()
    import torch
    from pypto.backend import BackendType
    from pypto.runtime import ChipWorker, ExecutionMode, RunConfig, configure_log, log_level

    prepared = prepare_gdn_decode_inputs(QWEN3_8_27B_GDN_CONFIG)
    out_gold_1, conv_gold_1, rec_gold_1 = compute_gdn_decode_golden_steps(prepared, num_steps=1)
    total_iters = warmup + rounds
    out_gold_n, conv_gold_n, rec_gold_n = compute_gdn_decode_golden_steps(
        prepared, num_steps=total_iters
    )

    rc = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=device_id,
    )
    strace_path = out_dir / "strace" / f"{compiled.variant}_{compiled.runtime_name}.log"
    cfg = prepared.cfg

    prior_level = log_level()
    configure_log("timing")
    try:
        with _capture_fd_stderr(strace_path):
            t_init0 = time.perf_counter()
            with ChipWorker(rc, runtime=compiled.runtime_name) as worker:
                handles = {key: worker.register(prog) for key, prog in compiled.programs.items()}
                init_time_ms = (time.perf_counter() - t_init0) * 1000.0

                t_h2d0 = time.perf_counter()
                dt_x = worker.alloc_tensor((1, cfg.hidden_size), torch.bfloat16, init=prepared.x_t)
                dt_wqkv = worker.alloc_tensor(
                    tuple(prepared.w_qkv_t.shape), torch.bfloat16, init=prepared.w_qkv_t
                )
                dt_wz = worker.alloc_tensor(
                    tuple(prepared.w_z_t.shape), torch.bfloat16, init=prepared.w_z_t
                )
                dt_wa = worker.alloc_tensor(
                    tuple(prepared.w_a_t.shape), torch.bfloat16, init=prepared.w_a_t
                )
                dt_wb = worker.alloc_tensor(
                    tuple(prepared.w_b_t.shape), torch.bfloat16, init=prepared.w_b_t
                )
                dt_convw = worker.alloc_tensor(
                    tuple(prepared.conv_w_4x.shape), torch.bfloat16, init=prepared.conv_w_4x
                )
                dt_alog = worker.alloc_tensor(
                    tuple(prepared.a_log_2d.shape), torch.bfloat16, init=prepared.a_log_2d
                )
                dt_dtbias = worker.alloc_tensor(
                    tuple(prepared.dt_bias_2d.shape), torch.bfloat16, init=prepared.dt_bias_2d
                )
                dt_normw = worker.alloc_tensor(
                    tuple(prepared.norm_w_2d.shape), torch.bfloat16, init=prepared.norm_w_2d
                )
                dt_wout = worker.alloc_tensor(
                    tuple(prepared.w_out_t.shape), torch.bfloat16, init=prepared.w_out_t
                )
                dt_conv_state = worker.alloc_tensor(
                    tuple(prepared.init_conv_state.shape),
                    torch.float32,
                    init=prepared.init_conv_state.clone(),
                )
                dt_rec_state = worker.alloc_tensor(
                    tuple(prepared.init_rec_state.shape),
                    torch.float32,
                    init=prepared.init_rec_state.clone(),
                )
                dt_out = worker.alloc_tensor(
                    (1, cfg.hidden_size),
                    torch.bfloat16,
                    init=torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16),
                )

                standalone_temps: list[Any] = []
                if compiled.variant == "standalone":
                    dt_qkv = worker.alloc_tensor((1, cfg.qkv_width), torch.float32)
                    dt_z = worker.alloc_tensor((1, cfg.value_width), torch.float32)
                    dt_a = worker.alloc_tensor((1, cfg.linear_num_value_heads), torch.float32)
                    dt_b = worker.alloc_tensor((1, cfg.linear_num_value_heads), torch.float32)
                    dt_qkv_conv = worker.alloc_tensor((1, cfg.qkv_width), torch.float32)
                    dt_q = worker.alloc_tensor(
                        (cfg.linear_num_key_heads, cfg.linear_key_head_dim), torch.float32
                    )
                    dt_k = worker.alloc_tensor(
                        (cfg.linear_num_key_heads, cfg.linear_key_head_dim), torch.float32
                    )
                    dt_beta = worker.alloc_tensor((1, cfg.linear_num_value_heads), torch.float32)
                    dt_decay = worker.alloc_tensor((1, cfg.linear_num_value_heads), torch.float32)
                    dt_o = worker.alloc_tensor(
                        (cfg.linear_num_value_heads, cfg.linear_value_head_dim), torch.float32
                    )
                    dt_y = worker.alloc_tensor((1, cfg.value_width), torch.bfloat16)
                    standalone_temps = [
                        dt_qkv,
                        dt_z,
                        dt_a,
                        dt_b,
                        dt_qkv_conv,
                        dt_q,
                        dt_k,
                        dt_beta,
                        dt_decay,
                        dt_o,
                        dt_y,
                    ]

                h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

                def _launch_once() -> None:
                    if compiled.variant == "standalone":
                        handles["in_proj_qkv"](dt_x, dt_wqkv, dt_qkv, config=rc)
                        handles["in_proj_z"](dt_x, dt_wz, dt_z, config=rc)
                        handles["in_proj_a"](dt_x, dt_wa, dt_a, config=rc)
                        handles["in_proj_b"](dt_x, dt_wb, dt_b, config=rc)
                        handles["short_conv"](
                            dt_qkv, dt_convw, dt_conv_state, dt_qkv_conv, config=rc
                        )
                        handles["qk_norm_gates"](
                            dt_qkv_conv,
                            dt_a,
                            dt_b,
                            dt_alog,
                            dt_dtbias,
                            dt_q,
                            dt_k,
                            dt_beta,
                            dt_decay,
                            config=rc,
                        )
                        handles["delta_rule"](
                            dt_q,
                            dt_k,
                            dt_qkv_conv,
                            dt_beta,
                            dt_decay,
                            dt_rec_state,
                            dt_o,
                            config=rc,
                        )
                        handles["gated_rmsnorm"](dt_o, dt_z, dt_normw, dt_y, config=rc)
                        handles["out_proj"](dt_y, dt_wout, dt_out, config=rc)
                    else:
                        handles["main"](
                            dt_x,
                            dt_wqkv,
                            dt_wz,
                            dt_wa,
                            dt_wb,
                            dt_convw,
                            dt_alog,
                            dt_dtbias,
                            dt_normw,
                            dt_wout,
                            dt_conv_state,
                            dt_rec_state,
                            dt_out,
                            config=rc,
                        )

                # Pure timed loop: zero steady-state H2D/D2H copies across all warmup + rounds steps
                for _ in range(total_iters):
                    _launch_once()

                t_d2h0 = time.perf_counter()
                host_out_n = torch.empty((1, cfg.hidden_size), dtype=torch.bfloat16)
                host_conv_n = torch.empty_like(prepared.init_conv_state)
                host_rec_n = torch.empty_like(prepared.init_rec_state)
                worker.copy_from(host_out_n.data_ptr(), dt_out.data_ptr, dt_out.nbytes)
                worker.copy_from(
                    host_conv_n.data_ptr(), dt_conv_state.data_ptr, dt_conv_state.nbytes
                )
                worker.copy_from(
                    host_rec_n.data_ptr(), dt_rec_state.data_ptr, dt_rec_state.nbytes
                )
                d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0

                impl = getattr(worker, "_impl", None)
                aicpu_dlopen = int(getattr(impl, "aicpu_dlopen_count", 0) or 0)
                host_dlopen = int(getattr(impl, "host_dlopen_count", 0) or 0)

                for dt in standalone_temps + [
                    dt_out,
                    dt_rec_state,
                    dt_conv_state,
                    dt_wout,
                    dt_normw,
                    dt_dtbias,
                    dt_alog,
                    dt_convw,
                    dt_wb,
                    dt_wa,
                    dt_wz,
                    dt_wqkv,
                    dt_x,
                ]:
                    worker.free_tensor(dt)
    finally:
        configure_log(prior_level)

    # Separate single-step fresh-state accuracy check (outside timed STRACE capture)
    with ChipWorker(rc, runtime=compiled.runtime_name) as worker:
        handles = {key: worker.register(prog) for key, prog in compiled.programs.items()}
        dt_x = worker.alloc_tensor((1, cfg.hidden_size), torch.bfloat16, init=prepared.x_t)
        dt_wqkv = worker.alloc_tensor(
            tuple(prepared.w_qkv_t.shape), torch.bfloat16, init=prepared.w_qkv_t
        )
        dt_wz = worker.alloc_tensor(tuple(prepared.w_z_t.shape), torch.bfloat16, init=prepared.w_z_t)
        dt_wa = worker.alloc_tensor(tuple(prepared.w_a_t.shape), torch.bfloat16, init=prepared.w_a_t)
        dt_wb = worker.alloc_tensor(tuple(prepared.w_b_t.shape), torch.bfloat16, init=prepared.w_b_t)
        dt_convw = worker.alloc_tensor(
            tuple(prepared.conv_w_4x.shape), torch.bfloat16, init=prepared.conv_w_4x
        )
        dt_alog = worker.alloc_tensor(
            tuple(prepared.a_log_2d.shape), torch.bfloat16, init=prepared.a_log_2d
        )
        dt_dtbias = worker.alloc_tensor(
            tuple(prepared.dt_bias_2d.shape), torch.bfloat16, init=prepared.dt_bias_2d
        )
        dt_normw = worker.alloc_tensor(
            tuple(prepared.norm_w_2d.shape), torch.bfloat16, init=prepared.norm_w_2d
        )
        dt_wout = worker.alloc_tensor(
            tuple(prepared.w_out_t.shape), torch.bfloat16, init=prepared.w_out_t
        )
        dt_conv_state = worker.alloc_tensor(
            tuple(prepared.init_conv_state.shape),
            torch.float32,
            init=prepared.init_conv_state.clone(),
        )
        dt_rec_state = worker.alloc_tensor(
            tuple(prepared.init_rec_state.shape),
            torch.float32,
            init=prepared.init_rec_state.clone(),
        )
        dt_out = worker.alloc_tensor(
            (1, cfg.hidden_size),
            torch.bfloat16,
            init=torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16),
        )
        standalone_temps = []
        if compiled.variant == "standalone":
            dt_qkv = worker.alloc_tensor((1, cfg.qkv_width), torch.float32)
            dt_z = worker.alloc_tensor((1, cfg.value_width), torch.float32)
            dt_a = worker.alloc_tensor((1, cfg.linear_num_value_heads), torch.float32)
            dt_b = worker.alloc_tensor((1, cfg.linear_num_value_heads), torch.float32)
            dt_qkv_conv = worker.alloc_tensor((1, cfg.qkv_width), torch.float32)
            dt_q = worker.alloc_tensor(
                (cfg.linear_num_key_heads, cfg.linear_key_head_dim), torch.float32
            )
            dt_k = worker.alloc_tensor(
                (cfg.linear_num_key_heads, cfg.linear_key_head_dim), torch.float32
            )
            dt_beta = worker.alloc_tensor((1, cfg.linear_num_value_heads), torch.float32)
            dt_decay = worker.alloc_tensor((1, cfg.linear_num_value_heads), torch.float32)
            dt_o = worker.alloc_tensor(
                (cfg.linear_num_value_heads, cfg.linear_value_head_dim), torch.float32
            )
            dt_y = worker.alloc_tensor((1, cfg.value_width), torch.bfloat16)
            standalone_temps = [
                dt_qkv,
                dt_z,
                dt_a,
                dt_b,
                dt_qkv_conv,
                dt_q,
                dt_k,
                dt_beta,
                dt_decay,
                dt_o,
                dt_y,
            ]
            handles["in_proj_qkv"](dt_x, dt_wqkv, dt_qkv, config=rc)
            handles["in_proj_z"](dt_x, dt_wz, dt_z, config=rc)
            handles["in_proj_a"](dt_x, dt_wa, dt_a, config=rc)
            handles["in_proj_b"](dt_x, dt_wb, dt_b, config=rc)
            handles["short_conv"](dt_qkv, dt_convw, dt_conv_state, dt_qkv_conv, config=rc)
            handles["qk_norm_gates"](
                dt_qkv_conv, dt_a, dt_b, dt_alog, dt_dtbias, dt_q, dt_k, dt_beta, dt_decay, config=rc
            )
            handles["delta_rule"](
                dt_q, dt_k, dt_qkv_conv, dt_beta, dt_decay, dt_rec_state, dt_o, config=rc
            )
            handles["gated_rmsnorm"](dt_o, dt_z, dt_normw, dt_y, config=rc)
            handles["out_proj"](dt_y, dt_wout, dt_out, config=rc)
        else:
            handles["main"](
                dt_x,
                dt_wqkv,
                dt_wz,
                dt_wa,
                dt_wb,
                dt_convw,
                dt_alog,
                dt_dtbias,
                dt_normw,
                dt_wout,
                dt_conv_state,
                dt_rec_state,
                dt_out,
                config=rc,
            )
        host_out_1 = torch.empty((1, cfg.hidden_size), dtype=torch.bfloat16)
        host_conv_1 = torch.empty_like(prepared.init_conv_state)
        host_rec_1 = torch.empty_like(prepared.init_rec_state)
        worker.copy_from(host_out_1.data_ptr(), dt_out.data_ptr, dt_out.nbytes)
        worker.copy_from(host_conv_1.data_ptr(), dt_conv_state.data_ptr, dt_conv_state.nbytes)
        worker.copy_from(host_rec_1.data_ptr(), dt_rec_state.data_ptr, dt_rec_state.nbytes)
        for dt in standalone_temps + [
            dt_out,
            dt_rec_state,
            dt_conv_state,
            dt_wout,
            dt_normw,
            dt_dtbias,
            dt_alog,
            dt_convw,
            dt_wb,
            dt_wa,
            dt_wz,
            dt_wqkv,
            dt_x,
        ]:
            worker.free_tensor(dt)

    acc_step1 = evaluate_gdn_outputs(
        out_actual=host_out_1,
        conv_actual=host_conv_1,
        rec_actual_2d=host_rec_1,
        out_golden=out_gold_1,
        conv_golden=conv_gold_1,
        rec_golden_3d=rec_gold_1,
    )
    acc_step_n = evaluate_gdn_outputs(
        out_actual=host_out_n,
        conv_actual=host_conv_n,
        rec_actual_2d=host_rec_n,
        out_golden=out_gold_n,
        conv_golden=conv_gold_n,
        rec_golden_3d=rec_gold_n,
    )
    acc_passed = bool(acc_step1["passed"] and acc_step_n["passed"])

    log_text = strace_path.read_text(encoding="utf-8", errors="replace")
    series = parse_strace_rounds(
        log_text,
        warmup=warmup,
        rounds=rounds,
        launches_per_round=compiled.launch_count,
    )
    split_stats = _split_cold_warmup_steady(
        log_text,
        warmup=warmup,
        rounds=rounds,
        launches_per_round=compiled.launch_count,
    )
    profile = build_profile_trace(
        compile_time_ms=compiled.compile_time_ms,
        init_time_ms=init_time_ms,
        transfer_time_ms=h2d_ms + d2h_ms,
        round_series=series,
        task_count=compiled.task_count,
        raw_trace_path=str(strace_path),
    )

    stats_summary = series.stats_dict()
    host_med_ms = float(stats_summary["host_wall_us"]["median"]) / 1000.0
    dev_med_ms = (
        float(stats_summary["device_wall_us"]["median"]) / 1000.0
        if series.device_wall_us is not None
        else None
    )
    aicore_med_ms = (
        float(stats_summary["aicore_wall_us"]["median"]) / 1000.0
        if series.aicore_wall_us is not None
        else None
    )

    dfx_info: dict[str, Any] | str = "NOT_RUN"
    if compiled.variant in ("normal_auto_tiled", "manual_fine"):
        dfx_dir = out_dir / "dfx" / f"{compiled.variant}_{compiled.runtime_name}"
        host_args = (
            prepared.x_t,
            prepared.w_qkv_t,
            prepared.w_z_t,
            prepared.w_a_t,
            prepared.w_b_t,
            prepared.conv_w_4x,
            prepared.a_log_2d,
            prepared.dt_bias_2d,
            prepared.norm_w_2d,
            prepared.w_out_t,
            prepared.init_conv_state.clone(),
            prepared.init_rec_state.clone(),
            torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16),
        )
        try:
            dfx_ev = collect_npu_dfx_evidence(
                compiled.programs["main"],
                host_args,
                runtime_name=compiled.runtime_name,
                dfx_output_dir=dfx_dir,
                device_id=device_id,
            )
            dfx_info = dfx_ev.to_dict()
        except Exception as dfx_exc:  # noqa: BLE001
            dfx_info = {
                "status": "BLOCKED",
                "error": f"{type(dfx_exc).__name__}: {dfx_exc}",
            }

    dag_dict = build_gdn_decode_dag(compiled.variant).to_dict()
    caps = _classify_variant_capabilities(
        compiled.variant,
        compiled.runtime_name,
        dag_dict,
        accuracy_passed=acc_passed,
        steady_h2d_bytes=0,
        steady_d2h_bytes=0,
    )

    return {
        "variant": compiled.variant,
        "runtime_name": compiled.runtime_name,
        "granularity": compiled.granularity,
        "compiled_runtime_names": {k: str(p.runtime_name) for k, p in compiled.programs.items()},
        "status": "PASS" if acc_passed else "FAIL",
        "passed": acc_passed,
        "compile_time_ms": round(compiled.compile_time_ms, 3),
        "init_time_ms": round(init_time_ms, 3),
        "h2d_ms": round(h2d_ms, 3),
        "d2h_ms": round(d2h_ms, 3),
        "steady_state_host_wall_ms": round(host_med_ms, 4),
        "steady_state_device_wall_ms": round(dev_med_ms, 4) if dev_med_ms is not None else "NOT_RUN",
        "steady_state_aicore_wall_ms": (
            round(aicore_med_ms, 4) if aicore_med_ms is not None else "NOT_RUN"
        ),
        "aicpu_dlopen_count": aicpu_dlopen,
        "host_dlopen_count": host_dlopen,
        "steady_state_copy_bytes_h2d": 0,
        "steady_state_copy_bytes_d2h": 0,
        "task_count": compiled.task_count,
        "launch_count": compiled.launch_count,
        "edge_count": compiled.edge_count,
        "accuracy_step1": acc_step1,
        "accuracy_multistep": acc_step_n,
        "profile_trace": {
            "compile_time_ms": profile.compile_time_ms,
            "init_time_ms": profile.init_time_ms,
            "transfer_time_ms": profile.transfer_time_ms,
            "steady_state_ms": profile.steady_state_ms,
            "task_count": profile.task_count,
            "raw_trace_path": profile.raw_trace_path,
        },
        "strace_stats": stats_summary,
        "cold_warmup_steady": split_stats,
        "capabilities": caps,
        "artifacts": {
            k: inspect_compiled_program_dir(cdir) for k, cdir in compiled.compile_dirs.items()
        },
        "dfx": dfx_info,
    }


def _run_single_npu_case(
    *,
    variant: str,
    runtime_name: str,
    warmup: int,
    rounds: int,
    out_dir: Path,
    device_id: int,
) -> dict[str, Any]:
    compile_root = out_dir / "compiled"
    compile_root.mkdir(parents=True, exist_ok=True)
    strace_path = out_dir / "strace" / f"{variant}_{runtime_name}.log"
    try:
        compiled = compile_mk2_variant(
            variant,
            runtime_name=runtime_name,
            output_dir=compile_root,
            skip_ptoas=False,
        )
        return _benchmark_gdn_npu_case(
            compiled,
            warmup=warmup,
            rounds=rounds,
            out_dir=out_dir,
            device_id=device_id,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "variant": variant,
            "runtime_name": runtime_name,
            "status": "BLOCKED",
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "strace_log_path": str(strace_path),
        }


def run_cpu_probe(
    *,
    variants: tuple[str, ...] = MK2_VARIANT_NAMES,
    runtimes: tuple[str, ...] = RUNTIME_NAMES,
    matrix_mode: str = "standard",
    skip_ptoas: bool = False,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Run pure-CPU Decode GDN golden oracle, DAG checks, MK0, and codegen checks."""
    cfg = load_runtime_config()
    prepared = prepare_gdn_decode_inputs(QWEN3_8_27B_GDN_CONFIG)
    out1, conv1, rec1 = compute_gdn_decode_golden_steps(prepared, num_steps=1)
    self_eval = evaluate_gdn_outputs(
        out_actual=out1,
        conv_actual=conv1,
        rec_actual_2d=rec1.reshape(-1, QWEN3_8_27B_GDN_CONFIG.linear_value_head_dim),
        out_golden=out1,
        conv_golden=conv1,
        rec_golden_3d=rec1,
    )
    dags = analyze_all_gdn_dags(QWEN3_8_27B_GDN_CONFIG)
    mk0_report = run_mk0_static_inspection(cfg)

    matrix = _build_execution_matrix(variants, runtimes, matrix_mode=matrix_mode)
    codegen_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ail-mk2-cpu-") as tmp_dir:
        build_root = Path(tmp_dir)
        for rt_name, variant in matrix:
            try:
                compiled = compile_mk2_variant(
                    variant,
                    runtime_name=rt_name,
                    output_dir=build_root,
                    skip_ptoas=skip_ptoas,
                )
                inspected = {
                    key: inspect_compiled_program_dir(cdir)
                    for key, cdir in compiled.compile_dirs.items()
                }
                codegen_results.append(
                    {
                        "variant": variant,
                        "runtime_name": rt_name,
                        "granularity": compiled.granularity,
                        "status": "PASS",
                        "passed": True,
                        "compile_time_ms": round(compiled.compile_time_ms, 3),
                        "task_count": compiled.task_count,
                        "launch_count": compiled.launch_count,
                        "edge_count": compiled.edge_count,
                        "skip_ptoas": compiled.skip_ptoas,
                        "artifacts": inspected,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                codegen_results.append(
                    {
                        "variant": variant,
                        "runtime_name": rt_name,
                        "status": "FAIL",
                        "passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    all_passed = bool(
        self_eval["passed"]
        and all(d["verification"]["is_valid"] for d in dags.values())
        and all(r["status"] == "PASS" for r in codegen_results)
    )
    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "cpu_only",
        "status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "gdn_config": {
            "name": QWEN3_8_27B_GDN_CONFIG.name,
            "hidden_size": QWEN3_8_27B_GDN_CONFIG.hidden_size,
            "linear_num_value_heads": QWEN3_8_27B_GDN_CONFIG.linear_num_value_heads,
            "linear_num_key_heads": QWEN3_8_27B_GDN_CONFIG.linear_num_key_heads,
            "linear_key_head_dim": QWEN3_8_27B_GDN_CONFIG.linear_key_head_dim,
            "linear_value_head_dim": QWEN3_8_27B_GDN_CONFIG.linear_value_head_dim,
            "linear_conv_kernel_dim": QWEN3_8_27B_GDN_CONFIG.linear_conv_kernel_dim,
            "decode_tokens": 1,
        },
        "oracle_self_check": self_eval,
        "dags": dags,
        "mk0_static": mk0_report,
        "runs": codegen_results,
        "mk2_r5_research_questions": _synthesize_mk2_r5_questions(),
    }
    if evidence_dir is not None:
        _write_reports(evidence_dir, report)
    return report


def run_npu_probe(
    *,
    variants: tuple[str, ...] = MK2_VARIANT_NAMES,
    runtimes: tuple[str, ...] = RUNTIME_NAMES,
    matrix_mode: str = "standard",
    warmup: int = 5,
    rounds: int = 20,
    evidence_dir: Path | None = None,
    isolate_subprocesses: bool = True,
    case_timeout_sec: int = 240,
) -> dict[str, Any]:
    """Run real-device MK2 Decode GDN Block benchmarks on an authorized NPU."""
    visible = require_npu_authorized()
    cfg = load_runtime_config()
    out_dir = (
        evidence_dir
        if evidence_dir is not None
        else ((cfg.evidence_dir / "mk2") if cfg.evidence_dir is not None else Path.cwd() / ".ail_mk2_evidence")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    dags = analyze_all_gdn_dags(QWEN3_8_27B_GDN_CONFIG)
    mk0_report = run_mk0_static_inspection(cfg)
    matrix = _build_execution_matrix(variants, runtimes, matrix_mode=matrix_mode)

    runs: list[dict[str, Any]] = []
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    for rt_name, variant in matrix:
        if not isolate_subprocesses:
            runs.append(
                _run_single_npu_case(
                    variant=variant,
                    runtime_name=rt_name,
                    warmup=warmup,
                    rounds=rounds,
                    out_dir=out_dir,
                    device_id=cfg.logical_device_id,
                )
            )
            continue

        case_json = cases_dir / f"{variant}_{rt_name}.json"
        if case_json.exists():
            case_json.unlink()
        cmd = [
            sys.executable,
            "-m",
            "experiments.megakernel.run_mk2",
            "--npu",
            "--single-case",
            "--variants",
            variant,
            "--runtimes",
            rt_name,
            "--warmup",
            str(warmup),
            "--rounds",
            str(rounds),
            "--evidence-dir",
            str(out_dir),
            "--json-out",
            str(case_json),
        ]
        try:
            repo_root = Path(__file__).resolve().parents[2]
            child_env = dict(os.environ)
            existing_pp = child_env.get("PYTHONPATH", "")
            if str(repo_root) not in existing_pp.split(os.pathsep):
                child_env["PYTHONPATH"] = (
                    f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
                )
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=child_env,
                capture_output=True,
                text=True,
                timeout=case_timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            runs.append(
                {
                    "variant": variant,
                    "runtime_name": rt_name,
                    "status": "BLOCKED",
                    "passed": False,
                    "error": f"TimeoutExpired after {case_timeout_sec}s",
                    "stderr_tail": (exc.stderr or "")[-1000:] if isinstance(exc.stderr, str) else "",
                    "strace_log_path": str(out_dir / "strace" / f"{variant}_{rt_name}.log"),
                }
            )
            continue

        if case_json.is_file():
            row = json.loads(case_json.read_text(encoding="utf-8"))
            row["subprocess_rc"] = proc.returncode
            runs.append(row)
        else:
            runs.append(
                {
                    "variant": variant,
                    "runtime_name": rt_name,
                    "status": "BLOCKED",
                    "passed": False,
                    "subprocess_rc": proc.returncode,
                    "error": (proc.stderr or proc.stdout or f"Subprocess exited rc={proc.returncode}")[-1000:],
                    "strace_log_path": str(out_dir / "strace" / f"{variant}_{rt_name}.log"),
                }
            )

    pass_count = sum(1 for r in runs if r.get("status") == "PASS")
    fail_count = sum(1 for r in runs if r.get("status") == "FAIL")
    blocked_count = sum(1 for r in runs if r.get("status") == "BLOCKED")
    all_passed = bool(runs) and pass_count == len(runs)
    overall_status = "PASS" if all_passed else ("FAIL" if fail_count > 0 else "BLOCKED")

    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "npu",
        "status": overall_status,
        "passed": all_passed,
        "summary_counts": {
            "total": len(runs),
            "pass": pass_count,
            "fail": fail_count,
            "blocked": blocked_count,
        },
        "visible_devices": visible,
        "logical_device_id": cfg.logical_device_id,
        "warmup": warmup,
        "rounds": rounds,
        "matrix_mode": matrix_mode,
        "gdn_config": {
            "name": QWEN3_8_27B_GDN_CONFIG.name,
            "hidden_size": QWEN3_8_27B_GDN_CONFIG.hidden_size,
            "linear_num_value_heads": QWEN3_8_27B_GDN_CONFIG.linear_num_value_heads,
            "linear_num_key_heads": QWEN3_8_27B_GDN_CONFIG.linear_num_key_heads,
            "linear_key_head_dim": QWEN3_8_27B_GDN_CONFIG.linear_key_head_dim,
            "linear_value_head_dim": QWEN3_8_27B_GDN_CONFIG.linear_value_head_dim,
            "linear_conv_kernel_dim": QWEN3_8_27B_GDN_CONFIG.linear_conv_kernel_dim,
            "decode_tokens": 1,
        },
        "dags": dags,
        "mk0_static": mk0_report,
        "runs": runs,
        "mk2_r5_research_questions": _synthesize_mk2_r5_questions(runs),
    }
    _write_reports(out_dir, report)
    return report


def format_summary_markdown(report: dict[str, Any]) -> str:
    """Format a concise Markdown summary for an MK2 Decode GDN report."""
    lines: list[str] = [
        "# MK2 Decode GDN Block (T=1) Report",
        "",
        f"- Generated UTC: `{report.get('generated_utc')}`",
        f"- Mode: `{report.get('mode')}`",
        f"- Overall Status: `{report.get('status')}` (passed=`{report.get('passed')}`)",
        "",
        "## DAG Summary",
        "",
        "| Variant | Granularity | Launches | Tasks (AIC/AIV) | Edges | Spill (KiB) | Valid |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for v_name, d in report.get("dags", {}).items():
        lines.append(
            f"| `{v_name}` | `{d['granularity']}` | {d['host_launch_count']} | "
            f"{d['task_count']} ({d['aic_task_count']}/{d['aiv_task_count']}) | "
            f"{d['edge_count']} | {d['total_gm_spill_bytes'] / 1024:.1f} | "
            f"{d['verification']['is_valid']} |"
        )
    lines.append("")
    if report.get("mode") == "cpu_only":
        lines.extend(
            [
                "## CPU Codegen Matrix",
                "",
                "| Variant | Runtime | Granularity | Status | Compile (ms) | Tasks | Launches |",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for row in report.get("runs", []):
            lines.append(
                f"| `{row.get('variant')}` | `{row.get('runtime_name')}` | `{row.get('granularity', '-')}` | "
                f"{row.get('status')} | {row.get('compile_time_ms', '-')} | "
                f"{row.get('task_count', '-')} | {row.get('launch_count', '-')} |"
            )
    else:
        lines.extend(
            [
                "## NPU Resident Benchmark Results",
                "",
                "| Runtime | Variant | Status | Host Med (ms) | Dev Med (ms) | AICore Med (ms) | Cold R0 Dev (us) | Step1 out rel_l2 | StepN rec rel_l2 | DFX PMU |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in report.get("runs", []):
            if row.get("status") in ("PASS", "FAIL"):
                cold = row.get("cold_warmup_steady", {}).get("cold_start_round0") or {}
                cold_dev = cold.get("device_wall_us", "-")
                s1_l2 = row["accuracy_step1"]["tensors"]["out_t"]["rel_l2_err"]
                sn_l2 = row["accuracy_multistep"]["tensors"]["recurrent_state"]["rel_l2_err"]
                dfx = row.get("dfx", {})
                pmu_st = dfx.get("pmu_status", "NOT_RUN") if isinstance(dfx, dict) else str(dfx)
                lines.append(
                    f"| `{row['runtime_name']}` | `{row['variant']}` | {row['status']} | "
                    f"{row['steady_state_host_wall_ms']} | {row['steady_state_device_wall_ms']} | "
                    f"{row['steady_state_aicore_wall_ms']} | {cold_dev} | "
                    f"{s1_l2:.3e} | {sn_l2:.3e} | {pmu_st} |"
                )
            else:
                lines.append(
                    f"| `{row.get('runtime_name')}` | `{row.get('variant')}` | {row.get('status')} | "
                    f"- | - | - | - | - | - | `{row.get('error', 'blocked')[:80]}` |"
                )
    lines.extend(["", "## MK2-R5 Minimal Auto-Megakernel Research Questions", ""])
    for rq in report.get("mk2_r5_research_questions", []):
        lines.append(f"- **{rq['id']} — {rq['title']}**: {rq['research_question']} ({rq['observation']})")
    lines.append("")
    return "\n".join(lines)


def _write_reports(out_dir: Path, report: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mk2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "mk2_report.md").write_text(format_summary_markdown(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MK2 Decode GDN Block Megakernel probe runner.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--cpu-only", action="store_true", help="Run CPU DAG, golden, and codegen checks."
    )
    mode_group.add_argument(
        "--npu", action="store_true", help="Run authorized NPU benchmarks via ChipWorker."
    )
    parser.add_argument(
        "--variants",
        default="all",
        help=f"Comma-separated variants or 'all' (allowed: {MK2_VARIANT_NAMES}).",
    )
    parser.add_argument(
        "--runtimes",
        default="all",
        help=f"Comma-separated runtimes or 'all' (allowed: {RUNTIME_NAMES}).",
    )
    parser.add_argument(
        "--matrix",
        choices=("standard", "full"),
        default="standard",
        help="'standard': all 5 on TMR + 4 single-program on percounter/HBG; 'full': all 5 x all 3.",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5).")
    parser.add_argument("--rounds", type=int, default=20, help="Measured rounds (default: 20).")
    parser.add_argument("--evidence-dir", type=Path, default=None, help="Evidence output directory.")
    parser.add_argument("--json-out", type=Path, default=None, help="Explicit JSON output file path.")
    parser.add_argument(
        "--skip-ptoas", action="store_true", help="Skip ptoas binary step in --cpu-only mode."
    )
    parser.add_argument(
        "--single-case", action="store_true", help="Internal: run single `(variant, runtime)`."
    )
    parser.add_argument(
        "--no-isolate",
        action="store_true",
        help="Run all NPU cases in-process instead of per-case subprocesses.",
    )
    parser.add_argument(
        "--timeout-sec", type=int, default=240, help="Per-case NPU subprocess timeout in seconds."
    )

    args = parser.parse_args(argv)
    variants = _parse_csv_selection(args.variants, MK2_VARIANT_NAMES, label="variant")
    runtimes = _parse_csv_selection(args.runtimes, RUNTIME_NAMES, label="runtime")

    if args.npu and args.single_case:
        if len(variants) != 1 or len(runtimes) != 1:
            raise ValueError("--single-case requires exactly one variant and one runtime")
        cfg = load_runtime_config()
        out_dir = args.evidence_dir if args.evidence_dir is not None else Path.cwd() / ".ail_mk2_evidence"
        out_dir.mkdir(parents=True, exist_ok=True)
        result: dict[str, Any] = _run_single_npu_case(
            variant=variants[0],
            runtime_name=runtimes[0],
            warmup=args.warmup,
            rounds=args.rounds,
            out_dir=out_dir,
            device_id=cfg.logical_device_id,
        )
    elif args.npu:
        result = run_npu_probe(
            variants=variants,
            runtimes=runtimes,
            matrix_mode=args.matrix,
            warmup=args.warmup,
            rounds=args.rounds,
            evidence_dir=args.evidence_dir,
            isolate_subprocesses=not args.no_isolate,
            case_timeout_sec=args.timeout_sec,
        )
    else:
        result = run_cpu_probe(
            variants=variants,
            runtimes=runtimes,
            matrix_mode=args.matrix,
            skip_ptoas=args.skip_ptoas,
            evidence_dir=args.evidence_dir,
        )

    payload = json.dumps(result, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload, encoding="utf-8")
    print(payload)

    if args.npu and args.single_case:
        return 0 if result.get("status") == "PASS" else 1
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
