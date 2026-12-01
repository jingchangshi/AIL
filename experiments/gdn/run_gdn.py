"""CLI entrypoint for Milestone M3 (P0-GDN) probe and CPU oracle runs."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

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
from experiments.gdn.probe import run_gdn_probe_suite
from runners.config import load_runtime_config


def _resolve_evidence_root(evidence_dir_arg: str | None) -> Path:
    if evidence_dir_arg:
        return Path(evidence_dir_arg).resolve()
    cfg = load_runtime_config()
    if cfg.evidence_dir is not None:
        return cfg.evidence_dir.resolve()
    env_ev = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
    if env_ev:
        return Path(env_ev).resolve()
    return (cfg.repo_root.parent / ".ail_evidence" / "p0").resolve()


def _run_cpu_oracle_suite(*, with_conv: bool) -> dict[str, Any]:
    configure_cpu_threads()
    cases: list[dict[str, Any]] = []

    for t in (128, 256):
        for resume in (False, True):
            inputs = generate_gdn_chunk_inputs(t=t, resume=resume, seed=42)
            row = int(inputs["state_rows"][0].item())
            init_kv = inputs["final_state"][row].transpose(-2, -1).contiguous()

            # Pure FP64 chunked vs token-by-token decode equivalence
            chunked_fp64 = oracle_chunked_delta_rule(
                inputs["q"], inputs["k"], inputs["v"], inputs["beta"], inputs["g"],
                initial_state_kv=init_kv, narrow_fp16=False,
            )
            decode_o, decode_final_kv = oracle_recurrent_delta_rule(
                inputs["q"], inputs["k"], inputs["v"], inputs["beta"], inputs["g"],
                initial_state_kv=init_kv,
            )
            m_o = evaluate_gdn_metrics(
                chunked_fp64["o"], decode_o, ftol=1e-10, diff_thd=1e-10, pct_thd=0.0
            )
            m_s = evaluate_gdn_metrics(
                chunked_fp64["final_state_kv"], decode_final_kv, ftol=1e-10, diff_thd=1e-10, pct_thd=0.0
            )

            # Stage-narrowed chunk_h recurrence & unowned row sentinel
            snaps, v_new, final_vk = oracle_chunk_h(
                inputs["k"],
                inputs["w"],
                inputs["u"],
                inputs["g_sum"],
                row_base=inputs["row_base"],
                initial_final_state_vk=inputs["final_state"],
                state_rows=inputs["state_rows"],
                row_ends=inputs["row_ends"],
            )
            m_narrow_s = evaluate_gdn_metrics(
                final_vk[row].transpose(-2, -1),
                decode_final_kv,
                ftol=1e-3,
                diff_thd=1e-3,
                pct_thd=1e-5,
            )
            sentinel_ok = bool(
                (final_vk[[0, 1, 3]] == FINAL_STATE_UNOWNED_SENTINEL).all().item()
            )
            passed = bool(m_o.passed and m_s.passed and m_narrow_s.passed and sentinel_ok)
            cases.append(
                {
                    "case_name": f"cpu_oracle_chunk_h_T{t}_resume{int(resume)}",
                    "passed": passed,
                    "shape": {"T": t, "resume": resume},
                    "fp64_equivalence_o": m_o.to_dict(),
                    "fp64_equivalence_final_state": m_s.to_dict(),
                    "fp16_stage_narrowed_final_state": m_narrow_s.to_dict(),
                    "unowned_sentinel_ok": sentinel_ok,
                    "v_new_norm": float(v_new.norm().item()),
                    "state_snapshots_norm": float(snaps.norm().item()),
                }
            )

    # Packed sequence reset isolation (T=512, starts=(0, 256))
    packed_in = generate_gdn_chunk_inputs(t=512, starts=(0, 256), resume=True, seed=42)
    packed_snaps, packed_v, packed_final = oracle_chunk_h(
        packed_in["k"],
        packed_in["w"],
        packed_in["u"],
        packed_in["g_sum"],
        row_base=packed_in["row_base"],
        initial_final_state_vk=packed_in["final_state"],
        state_rows=packed_in["state_rows"],
        row_ends=packed_in["row_ends"],
    )
    second_pool = torch.zeros((1, 48, 128, 128), dtype=torch.float32)
    _, second_v, second_final = oracle_chunk_h(
        packed_in["k"][256:],
        packed_in["w"][256:],
        packed_in["u"][256:],
        packed_in["g_sum"][:, 256:],
        initial_final_state_vk=second_pool,
        state_rows=(0,),
        row_ends=(256,),
    )
    row = int(packed_in["state_rows"][0].item())
    reset_ok = bool(
        torch.equal(packed_v[256:], second_v)
        and torch.equal(packed_final[row], second_final[0])
        and (packed_final[[0, 1, 3]] == FINAL_STATE_UNOWNED_SENTINEL).all().item()
    )
    cases.append(
        {
            "case_name": "cpu_oracle_packed_reset_T512",
            "passed": reset_ok,
            "shape": {"T": 512, "starts": [0, 256], "resume": True},
            "state_snapshots_norm": float(packed_snaps.norm().item()),
        }
    )

    if with_conv:
        conv_in = generate_short_conv_inputs(t=256, resume=True, seed=42)
        y_conv, pool_out = oracle_short_conv(
            conv_in["x_pad"],
            conv_in["w"],
            state_row=conv_in["state_row"],
            conv_state_pool=conv_in["conv_state"],
            row_base=conv_in["row_base"],
        )
        conv_zero = generate_short_conv_inputs(t=256, resume=False, seed=42)
        y_conv_zero, _ = oracle_short_conv(
            conv_zero["x_pad"],
            conv_zero["w"],
            state_row=conv_zero["state_row"],
            conv_state_pool=conv_zero["conv_state"],
            row_base=conv_zero["row_base"],
        )
        history_diff = float((y_conv[:3] - y_conv_zero[:3]).abs().max().item())
        sentinel_conv_ok = bool(
            (pool_out[[0, 1, 3]] == CONV_STATE_UNOWNED_SENTINEL).all().item()
        )
        cases.append(
            {
                "case_name": "cpu_oracle_short_conv_T256",
                "passed": bool(history_diff > 1e-6 and sentinel_conv_ok),
                "shape": {"T": 256, "C": 10240, "K": 4, "resume": True},
                "history_diff_first3_tokens": history_diff,
                "unowned_sentinel_ok": sentinel_conv_ok,
            }
        )

    all_passed = all(c["passed"] for c in cases)
    return {
        "probe_id": "P0-GDN",
        "execution_mode": "cpu_oracle",
        "npu_status": "NOT_RUN",
        "passed": all_passed,
        "weight_source": "synthetic_random",
        "quantization_separation": {
            "chunk_h": "FP64_oracle_over_FP16_io_FP32_state",
            "short_conv": "FP64_oracle_over_BF16_io_FP32_weight",
        },
        "cases": cases,
        "a5_compile_gaps": [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AIL M3 (P0-GDN) probe or CPU oracle.")
    parser.add_argument(
        "--mode",
        choices=("cpu-oracle", "compile-only", "npu"),
        required=True,
        help="Execution mode: pure CPU oracle, A5 compile-only, or Card 2 onboard NPU.",
    )
    parser.add_argument(
        "--with-conv",
        action="store_true",
        default=False,
        help="Also run the secondary short_conv + conv_state probe.",
    )
    parser.add_argument(
        "--record-a5-gaps",
        action="store_true",
        default=False,
        help="Capture A5 compile blockers (gdn_layer/chunk_o_pipe, out_proj, in_proj_qkv, decode gap).",
    )
    parser.add_argument(
        "--evidence-dir",
        type=str,
        default=None,
        help="Override root evidence directory (defaults to AIL_EVIDENCE_DIR).",
    )
    parser.add_argument(
        "--device-id",
        type=int,
        default=None,
        help="Logical device ID for onboard NPU execution (defaults to config).",
    )
    args = parser.parse_args(argv)

    ev_root = _resolve_evidence_root(args.evidence_dir)
    gdn_ev_dir = ev_root / "gdn"
    gdn_ev_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_runtime_config()
    if args.mode == "cpu-oracle":
        report = _run_cpu_oracle_suite(with_conv=args.with_conv)
        if args.record_a5_gaps:
            report["note"] = "record-a5-gaps skipped in cpu-oracle mode (use --mode compile-only)"
    elif args.mode == "compile-only":
        report = run_gdn_probe_suite(
            mode="compile_only",
            with_conv=args.with_conv,
            record_a5_gaps=args.record_a5_gaps,
            device_id=args.device_id,
            evidence_dir=ev_root,
        )
    else:
        report = run_gdn_probe_suite(
            mode="onboard",
            with_conv=args.with_conv,
            record_a5_gaps=args.record_a5_gaps,
            device_id=args.device_id,
            evidence_dir=ev_root,
        )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report["timestamp_utc"] = timestamp
    report["runtime_config"] = cfg.to_sanitized_dict()

    latest_path = gdn_ev_dir / "p0_gdn_latest.json"
    ts_path = gdn_ev_dir / f"p0_gdn_{args.mode}_{timestamp}.json"
    payload = json.dumps(report, indent=2, default=str)
    latest_path.write_text(payload + "\n", encoding="utf-8")
    ts_path.write_text(payload + "\n", encoding="utf-8")

    summary_lines = [
        f"P0-GDN mode={args.mode} passed={report['passed']} npu_status={report['npu_status']}",
        f"evidence={latest_path}",
    ]
    for case in report.get("cases", []):
        summary_lines.append(
            f"  case={case.get('case_name')} passed={case.get('passed')} "
            f"npu_status={case.get('npu_status', 'NOT_RUN')}"
        )
    for gap in report.get("a5_compile_gaps", []):
        summary_lines.append(
            f"  a5_gap={gap.get('target_name')} status={gap.get('status')} "
            f"error_type={gap.get('error_type')}"
        )
    log_text = "\n".join(summary_lines) + "\n"
    (gdn_ev_dir / f"p0_gdn_{args.mode}_latest.log").write_text(log_text, encoding="utf-8")
    print(log_text, end="", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
