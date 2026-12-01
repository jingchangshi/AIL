"""CLI entrypoint for P0-MK0 inspection and P0-MK1 megakernel probe."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from experiments.megakernel.dep_analysis import analyze_all_variants
from experiments.megakernel.mk0_inspect import (
    collect_npu_dfx_evidence,
    inspect_compiled_program_dir,
    require_npu_authorized,
    run_mk0_static_inspection,
)
from experiments.megakernel.programs import (
    RUNTIME_NAMES,
    VARIANT_NAMES,
    compile_variant,
)
from experiments.megakernel.spec import (
    DEFAULT_SPEC,
    compute_golden,
    evaluate_bf16_error,
    make_inputs,
)
from experiments.megakernel.timing import benchmark_resident_variant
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


def run_cpu_probe(
    *,
    variants: tuple[str, ...] = VARIANT_NAMES,
    runtimes: tuple[str, ...] = RUNTIME_NAMES,
    skip_ptoas: bool = False,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Run pure-CPU golden oracle, dep analysis, P0-MK0 inspection, and codegen checks."""
    cfg = load_runtime_config()
    inputs = make_inputs(DEFAULT_SPEC)
    golden = compute_golden(inputs, DEFAULT_SPEC)
    self_err = evaluate_bf16_error(golden.d_bf16, golden.d_bf16)

    dep_report = analyze_all_variants(DEFAULT_SPEC)
    mk0_report = run_mk0_static_inspection(cfg)

    codegen_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ail-mk-cpu-") as tmp_dir:
        build_root = Path(tmp_dir)
        for variant in variants:
            # Verify every variant on primary TMR runtime, plus all requested runtimes on manual_fine
            target_runtimes = runtimes if variant == "manual_fine" else (runtimes[0],)
            for rt_name in target_runtimes:
                try:
                    compiled = compile_variant(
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
                            "status": "PASS",
                            "compile_time_ms": round(compiled.compile_time_ms, 3),
                            "task_count": compiled.task_count,
                            "launch_count": compiled.launch_count,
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
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "cpu_only",
        "spec": DEFAULT_SPEC.to_dict(),
        "oracle_self_check": self_err.to_dict(),
        "golden_summary": {
            "z_fp32_norm": float(golden.z_fp32.norm().item()),
            "s_fp32_norm": float(golden.s_fp32.norm().item()),
            "d_bf16_shape": list(golden.d_bf16.shape),
        },
        "dep_analysis": dep_report,
        "mk0_static": mk0_report,
        "codegen_checks": codegen_results,
    }

    if evidence_dir is not None:
        _write_reports(evidence_dir, report)
    return report


def run_npu_probe(
    *,
    variants: tuple[str, ...] = VARIANT_NAMES,
    runtimes: tuple[str, ...] = RUNTIME_NAMES,
    warmup: int = 5,
    rounds: int = 20,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Run real-device P0-MK0 & P0-MK1 benchmarks on an authorized NPU."""
    visible = require_npu_authorized()
    cfg = load_runtime_config()
    out_dir = evidence_dir if evidence_dir is not None else (
        (cfg.evidence_dir / "mk") if cfg.evidence_dir is not None else Path.cwd() / ".ail_mk_evidence"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = make_inputs(DEFAULT_SPEC)
    golden = compute_golden(inputs, DEFAULT_SPEC)
    dep_report = analyze_all_variants(DEFAULT_SPEC)
    mk0_report = run_mk0_static_inspection(cfg)

    import torch

    runs: list[dict[str, Any]] = []
    compile_root = out_dir / "compiled"
    compile_root.mkdir(parents=True, exist_ok=True)

    for rt_name in runtimes:
        for variant in variants:
            strace_path = out_dir / "strace" / f"{variant}_{rt_name}.log"
            dfx_dir = out_dir / "dfx" / f"{variant}_{rt_name}"
            try:
                compiled = compile_variant(
                    variant,
                    runtime_name=rt_name,
                    output_dir=compile_root,
                    skip_ptoas=False,
                )
                inspected = {
                    key: inspect_compiled_program_dir(cdir)
                    for key, cdir in compiled.compile_dirs.items()
                }
                bench_res = benchmark_resident_variant(
                    compiled,
                    inputs,
                    spec=DEFAULT_SPEC,
                    warmup=warmup,
                    rounds=rounds,
                    device_id=cfg.logical_device_id,
                    strace_log_path=strace_path,
                )
                err = evaluate_bf16_error(bench_res.output_tensor, golden.d_bf16)

                dfx_info: dict[str, Any] | str = "NOT_RUN"
                if variant in ("normal_auto_tiled", "manual_fine"):
                    z_tmp = torch.zeros((DEFAULT_SPEC.m, DEFAULT_SPEC.n), dtype=torch.float32)
                    s_tmp = torch.zeros((DEFAULT_SPEC.m, DEFAULT_SPEC.n), dtype=torch.float32)
                    d_tmp = torch.zeros((DEFAULT_SPEC.m, DEFAULT_SPEC.n), dtype=torch.bfloat16)
                    dfx_ev = collect_npu_dfx_evidence(
                        compiled.programs["main"],
                        (inputs.a, inputs.b, inputs.c, z_tmp, s_tmp, d_tmp),
                        runtime_name=rt_name,
                        dfx_output_dir=dfx_dir,
                        device_id=cfg.logical_device_id,
                    )
                    dfx_info = dfx_ev.to_dict()

                runs.append(
                    {
                        "variant": variant,
                        "runtime_name": rt_name,
                        "status": "PASS" if err.passed else "FAIL",
                        "compile_time_ms": round(bench_res.compile_time_ms, 3),
                        "init_time_ms": round(bench_res.init_time_ms, 3),
                        "h2d_ms": round(bench_res.h2d_ms, 3),
                        "d2h_ms": round(bench_res.d2h_ms, 3),
                        "steady_state_host_wall_ms": round(bench_res.steady_state_host_wall_ms, 4),
                        "steady_state_device_wall_ms": (
                            round(bench_res.steady_state_device_wall_ms, 4)
                            if bench_res.steady_state_device_wall_ms is not None
                            else "NOT_RUN"
                        ),
                        "steady_state_aicore_wall_ms": (
                            round(bench_res.steady_state_aicore_wall_ms, 4)
                            if bench_res.steady_state_aicore_wall_ms is not None
                            else "NOT_RUN"
                        ),
                        "aicpu_dlopen_count": bench_res.aicpu_dlopen_count,
                        "host_dlopen_count": bench_res.host_dlopen_count,
                        "steady_state_copy_bytes_h2d": bench_res.steady_state_copy_bytes_h2d,
                        "steady_state_copy_bytes_d2h": bench_res.steady_state_copy_bytes_d2h,
                        "task_count": compiled.task_count,
                        "launch_count": compiled.launch_count,
                        "error_metrics": err.to_dict(),
                        "strace_stats": bench_res.strace_summary,
                        "artifacts": inspected,
                        "dfx": dfx_info,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                runs.append(
                    {
                        "variant": variant,
                        "runtime_name": rt_name,
                        "status": "BLOCKED",
                        "error": f"{type(exc).__name__}: {exc}",
                        "strace_log_path": str(strace_path),
                    }
                )

    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "npu",
        "visible_devices": visible,
        "logical_device_id": cfg.logical_device_id,
        "warmup": warmup,
        "rounds": rounds,
        "spec": DEFAULT_SPEC.to_dict(),
        "dep_analysis": dep_report,
        "mk0_static": mk0_report,
        "runs": runs,
    }
    _write_reports(out_dir, report)
    return report


def format_summary_markdown(report: dict[str, Any]) -> str:
    """Format a concise human-readable Markdown summary from a MK0/MK1 report."""
    lines: list[str] = [
        f"# P0-MK0 / P0-MK1 Report ({report.get('mode')})",
        "",
        f"- Generated UTC: `{report.get('generated_utc')}`",
        f"- Shape: `M=K=N={DEFAULT_SPEC.m}`, Tile: `[{DEFAULT_SPEC.tile_m}, {DEFAULT_SPEC.tile_n}]`, Seed: `{DEFAULT_SPEC.seed}`",
        "",
    ]

    if report.get("mode") == "cpu_only":
        lines.append("## CPU Codegen Checks")
        lines.append("| Variant | Runtime | Status | Tasks | Compile (ms) |")
        lines.append("|---|---|---|---:|---:|")
        for row in report.get("codegen_checks", []):
            lines.append(
                f"| `{row['variant']}` | `{row['runtime_name']}` | `{row['status']}` | "
                f"{row.get('task_count', '-')} | {row.get('compile_time_ms', '-')} |"
            )
    else:
        lines.append("## NPU Benchmark Results")
        lines.append(
            "| Variant | Runtime | Status | Tasks | Compile (ms) | Init (ms) | H2D+D2H (ms) | "
            "Host Med (ms) | Dev Med (ms) | AICore Med (ms) | Max Abs Err |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in report.get("runs", []):
            if row["status"] == "BLOCKED":
                lines.append(
                    f"| `{row['variant']}` | `{row['runtime_name']}` | `BLOCKED` | - | - | - | - | - | - | - | `{row.get('error', '')[:60]}` |"
                )
            else:
                xfer = round(float(row["h2d_ms"]) + float(row["d2h_ms"]), 3)
                err_abs = row["error_metrics"]["max_abs_err"]
                lines.append(
                    f"| `{row['variant']}` | `{row['runtime_name']}` | `{row['status']}` | "
                    f"{row['task_count']} | {row['compile_time_ms']} | {row['init_time_ms']} | {xfer} | "
                    f"{row['steady_state_host_wall_ms']} | {row['steady_state_device_wall_ms']} | "
                    f"{row['steady_state_aicore_wall_ms']} | {err_abs:.3e} |"
                )
    lines.append("")
    return "\n".join(lines)


def _write_reports(out_dir: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "mk1_report.json"
    md_path = out_dir / "mk1_summary.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_summary_markdown(report), encoding="utf-8")
    return json_path, md_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P0-MK0 / P0-MK1 megakernel probe runner")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU oracle, dep analysis, MK0 static, and codegen checks only")
    parser.add_argument("--npu", action="store_true", help="Run real-device NPU probe (requires ASCEND_RT_VISIBLE_DEVICES)")
    parser.add_argument("--variants", default="all", help="Comma-separated variants or 'all'")
    parser.add_argument("--runtimes", default="all", help="Comma-separated runtimes or 'all'")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup launches before measurement")
    parser.add_argument("--rounds", type=int, default=20, help="Measured launches per variant/runtime")
    parser.add_argument("--evidence-dir", default=None, help="Directory to write JSON/Markdown/raw trace artifacts")
    parser.add_argument("--skip-ptoas", action="store_true", help="In --cpu-only mode, emit raw .pto without running ptoas")
    parser.add_argument("--json-out", default=None, help="Optional explicit file path for JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cpu_only and args.npu:
        parser.error("--cpu-only and --npu are mutually exclusive")

    variants = _parse_csv_selection(args.variants, VARIANT_NAMES, label="variant")
    runtimes = _parse_csv_selection(args.runtimes, RUNTIME_NAMES, label="runtime")
    evidence_dir = Path(args.evidence_dir) if args.evidence_dir else None

    use_npu = args.npu or (
        not args.cpu_only and bool(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip())
    )

    if use_npu:
        report = run_npu_probe(
            variants=variants,
            runtimes=runtimes,
            warmup=args.warmup,
            rounds=args.rounds,
            evidence_dir=evidence_dir,
        )
        ok = any(row.get("status") == "PASS" for row in report.get("runs", []))
    else:
        report = run_cpu_probe(
            variants=variants,
            runtimes=runtimes,
            skip_ptoas=args.skip_ptoas,
            evidence_dir=evidence_dir,
        )
        ok = all(row.get("status") == "PASS" for row in report.get("codegen_checks", []))

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(format_summary_markdown(report))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
