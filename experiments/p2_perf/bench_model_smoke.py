"""Current 64-layer Qwen3.8-27B production model smoke runner for Ascend950 PR."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import release_host_memory
from ail.backends.pypto.p2_contracts import P21_FULL_64L_DUAL_REF_CONTRACT
from ail.backends.pypto.qwen3_8_runner import (
    PyPTOQwen38Runner,
    query_live_npu_hbm_info,
    resolve_physical_device_id,
)
from ail.backends.pypto.token_io import deterministic_argmax
from ail.contracts.backend import BackendTarget
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG
from ail.models.qwen3_8_gdn.full_golden import eval_logits_metrics
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ
from ail.models.qwen3_8_gdn.tokenizer import ENDOFTEXT_TOKEN_ID, IM_END_TOKEN_ID, IM_START_TOKEN_ID, Qwen38Tokenizer
from experiments.megakernel.timing import compute_distribution
from experiments.p2_perf.bench_baseline import (
    _callable_resource_snapshot,
    _read_proc_mem_status_bytes,
    _resolve_evidence_dir,
    _resolve_logical_device_id,
    _resolve_weights_dir,
)
from experiments.p2_perf.heldout_sequences import (
    PERF_SEQ_ID_134,
    stream_cpu_golden_for_sequences,
    verify_heldout_checksums,
)
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _seq_t130_ids() -> list[int]:
    """Return frozen 130-token P2.1 parity prompt IDs."""
    ids_130 = [
        IM_START_TOKEN_ID, 8948, 198, 2610, 525, 264, 10950, 17847, 13,
        IM_END_TOKEN_ID, 198, IM_START_TOKEN_ID, 872, 198,
    ]
    while len(ids_130) < 129:
        ids_130.extend([100 + (len(ids_130) % 500), 220, 15, 16, 17, 11])
    return ids_130[:129] + [IM_END_TOKEN_ID]


def run_model_smoke(
    *,
    warmup: int = 3,
    decode_steps: int = 32,
    max_seq: int = DEFAULT_P2_MAX_SEQ,
    weights_dir: Path | None = None,
    evidence_dir: Path | None = None,
    skip_golden: bool = False,
    strace: bool = False,
) -> dict[str, Any]:
    """Run current 64L production smoke (`T=134` prefill + 32-step decode) on default path."""
    wdir = weights_dir or _resolve_weights_dir()
    ev_dir = evidence_dir or _resolve_evidence_dir()
    ev_dir.mkdir(parents=True, exist_ok=True)
    checksums = verify_heldout_checksums(wdir)

    cfg = QWEN3_8_27B_FULL_CONFIG
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    logical_device_id = _resolve_logical_device_id(rt_cfg.logical_device_id)
    phys_id = resolve_physical_device_id(logical_device_id)
    hbm_start = query_live_npu_hbm_info(phys_id)

    tok_json = wdir / "tokenizer.json"
    tok_cfg = wdir / "tokenizer_config.json"
    tokenizer = (
        Qwen38Tokenizer.from_files(tok_json, tok_cfg if tok_cfg.is_file() else None)
        if tok_json.is_file()
        else None
    )

    strace_log_path = ev_dir / "model_smoke_t134_strace.log"
    target = (
        None
        if logical_device_id == 0
        else BackendTarget(
            backend_type=rt_cfg.backend_type,
            execution_mode="onboard",
            runtime_kind="simpler",
            device_id=logical_device_id,
        )
    )
    try:
        from pypto.runtime import configure_log, log_level

        prior_log_level: int | str | None = log_level()
        configure_log("timing" if strace else "warn", sync_pypto=True)
    except Exception:
        prior_log_level = None

    backend = PyPTOBackend(
        target=target,
        compile_root=ev_dir / "build_output",
        save_kernels=False,
    )
    # Use default PyPTOQwen38Runner production path (no runtime or composite overrides).
    runner = PyPTOQwen38Runner(backend, cfg, max_seq=max_seq)
    actual_runtime = getattr(runner, "_runtime", None)
    actual_use_layer_composite = bool(getattr(runner._decoder_runner, "use_layer_composite", False))
    actual_use_llla_block_decode = bool(getattr(runner, "use_llla_block_decode", False))

    caller_decode_steps_ms: list[float] = []
    try:
        runner.prepare()
        runner.load_weights(wdir)
        release_host_memory()
        rss_after_load, hwm_after_load = _read_proc_mem_status_bytes()

        # Warmup pass (excluded from steady-state stats)
        runner.reset()
        warm_logits = runner.prefill(PERF_SEQ_ID_134.token_ids)
        assert isinstance(warm_logits, torch.Tensor)
        warm_tok = deterministic_argmax(warm_logits)
        for _ in range(warmup):
            step_l = runner.decode_step(warm_tok)
            assert isinstance(step_l, torch.Tensor)
            warm_tok = deterministic_argmax(step_l)

        runner.reset()
        runner.reset_profiling_stats(warmup_decode_steps=warmup, warmup_prefill_calls=1)

        strace_ctx = backend.strace_session(strace_log_path) if strace else nullcontext()
        with strace_ctx:
            t_pre0 = time.perf_counter()
            pre_logits = runner.prefill(PERF_SEQ_ID_134.token_ids)
            assert isinstance(pre_logits, torch.Tensor)
            next_tok = deterministic_argmax(pre_logits)
            caller_ttft_ms = (time.perf_counter() - t_pre0) * 1000.0

            dec_inputs: list[int] = []
            dec_logits: list[torch.Tensor] = []
            for _ in range(decode_steps):
                dec_inputs.append(next_tok)
                t_d0 = time.perf_counter()
                step_l = runner.decode_step(next_tok)
                assert isinstance(step_l, torch.Tensor)
                t_sel0 = time.perf_counter()
                next_tok = deterministic_argmax(step_l)
                t_d1 = time.perf_counter()
                runner._decode_acc.record_selection_ms((t_d1 - t_sel0) * 1000.0)
                caller_decode_steps_ms.append((t_d1 - t_d0) * 1000.0)
                dec_logits.append(step_l)

        summary = runner.profile_summary()
        cid_status = _callable_resource_snapshot(backend, runner)
        hbm_after_run = query_live_npu_hbm_info(phys_id)
        rss_final, hwm_final = _read_proc_mem_status_bytes()

        runner.reset()
        gen_ids = runner.generate(
            PERF_SEQ_ID_134.token_ids,
            max_new_tokens=decode_steps,
            eos_token_ids=(),
        )
        greedy_report = {
            "generated_ids": gen_ids,
            "matches_teacher_forced_tokens": gen_ids == dec_inputs,
            "decoded_text": (
                tokenizer.decode(gen_ids, skip_special_tokens=False)
                if tokenizer is not None
                else None
            ),
        }

        # Run frozen P2.1 strict parity sequence seq_t130 (no R0 BF16/FP32 cliff).
        ids_130 = _seq_t130_ids()
        runner.reset()
        pre_l130 = runner.prefill(ids_130)
        assert isinstance(pre_l130, torch.Tensor)
        t130_dec_in: list[int] = []
        t130_dec_l: list[torch.Tensor] = []
        nt130 = deterministic_argmax(pre_l130)
        for _ in range(decode_steps):
            t130_dec_in.append(nt130)
            dl130 = runner.decode_step(nt130)
            assert isinstance(dl130, torch.Tensor)
            t130_dec_l.append(dl130)
            nt130 = deterministic_argmax(dl130)
        runner.reset()
        gen_ids_130 = runner.generate(
            ids_130,
            max_new_tokens=decode_steps,
            eos_token_ids=(),
        )
        t130_greedy_report = {
            "generated_ids": gen_ids_130,
            "matches_teacher_forced_tokens": gen_ids_130 == t130_dec_in,
            "decoded_text": (
                tokenizer.decode(gen_ids_130, skip_special_tokens=False)
                if tokenizer is not None
                else None
            ),
        }
    finally:
        if prior_log_level is not None:
            try:
                from pypto.runtime import configure_log

                configure_log(prior_log_level, sync_pypto=True)
            except Exception:
                pass
        runner.close()
        backend.close()
        release_host_memory()

    nan_inf_count = sum(
        int((~torch.isfinite(t)).sum().item())
        for t in (pre_logits, *dec_logits, pre_l130, *t130_dec_l)
    )

    parity_report: dict[str, Any] | str = "NOT_RUN"
    parity_passed = True
    if not skip_golden:
        golden_reqs = {
            "seq_t130": {
                "prefill_ids": ids_130,
                "decode_ids": t130_dec_in,
                "max_seq": max_seq,
            }
        }
        golden_res = stream_cpu_golden_for_sequences(
            wdir, cfg, golden_reqs, include_bf16=True, max_seq=max_seq
        )
        g = golden_res["seq_t130"]
        p_bf16 = eval_logits_metrics(pre_l130, g["prefill_logits_bf16"])
        p_fp32 = eval_logits_metrics(pre_l130, g["prefill_logits"])
        p_dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(
            p_bf16, p_fp32, is_decode=False
        )
        d_steps: list[dict[str, Any]] = []
        dec_ok = True
        for step in range(decode_steps):
            db = eval_logits_metrics(t130_dec_l[step], g["decode_logits_bf16"][step])
            df = eval_logits_metrics(t130_dec_l[step], g["decode_logits"][step])
            c_bf_fp = eval_logits_metrics(g["decode_logits_bf16"][step], g["decode_logits"][step])
            dd = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(db, df, is_decode=True)
            if not bool(dd["passed"]):
                dec_ok = False
            d_steps.append({
                "step": step,
                "token_id": t130_dec_in[step],
                "passed": bool(dd["passed"]),
                "vs_bf16": db,
                "vs_fp32": df,
                "cpu_bf16_vs_cpu_fp32": c_bf_fp,
            })
        greedy_ok = bool(t130_greedy_report["matches_teacher_forced_tokens"])
        seq_ok = bool(p_dual["passed"]) and dec_ok and greedy_ok
        parity_passed = seq_ok
        parity_report = {
            "passed": parity_passed,
            "sequences": {
                "seq_t130": {
                    "prefill_dual": p_dual,
                    "decode_steps_passed": sum(1 for r in d_steps if r["passed"]),
                    "decode_steps_total": decode_steps,
                    "decode_max_rel_l2_vs_bf16": max(float(r["vs_bf16"]["rel_l2"]) for r in d_steps) if d_steps else 0.0,
                    "decode_min_cos_vs_bf16": min(float(r["vs_bf16"]["cos_sim"]) for r in d_steps) if d_steps else 1.0,
                    "decode_max_rel_l2_vs_fp32": max(float(r["vs_fp32"]["rel_l2"]) for r in d_steps) if d_steps else 0.0,
                    "decode_min_cos_vs_fp32": min(float(r["vs_fp32"]["cos_sim"]) for r in d_steps) if d_steps else 1.0,
                    "decode_max_cpu_bf16_vs_fp32_rel_l2": max(
                        float(r["cpu_bf16_vs_cpu_fp32"]["rel_l2"]) for r in d_steps
                    ) if d_steps else 0.0,
                    "decode_steps": d_steps,
                    "greedy_matches_teacher_forced": greedy_ok,
                    "passed": seq_ok,
                }
            },
        }

    occupied_cids = cid_status.get("worker_occupied_cids")
    active_handles = cid_status.get("active_registered_handles")
    invariants = {
        "runtime_is_percounter": actual_runtime == "percounter",
        "use_layer_composite_is_true": actual_use_layer_composite is True,
        "use_llla_block_decode_is_true": actual_use_llla_block_decode is True,
        "prefill_launches_197": int(summary["last_prefill_host_launches"]) == 197,
        "decode_launches_18": int(summary["last_decode_host_launches"]) == 18,
        "tail_decode_steps_0": int(summary["tail_decode_steps"]) == 0,
        "inter_layer_h2d_0": int(summary["inter_layer_h2d_bytes"]) == 0,
        "inter_layer_d2h_0": int(summary["inter_layer_d2h_bytes"]) == 0,
        "worker_occupied_cids_le_16": (
            occupied_cids is not None
            and int(occupied_cids) <= 16
            and active_handles is not None
            and int(active_handles) <= 16
        ),
        "resident_weights_bytes_exact": int(summary["resident_weights_bytes"]) == 53_791_996_928,
        "zero_nan_inf": nan_inf_count == 0,
        "t134_greedy_matches_teacher_forced": bool(greedy_report["matches_teacher_forced_tokens"]),
        "dual_ref_parity": parity_passed,
    }
    invariants_ok = all(invariants.values())

    caller_dec_total_ms = sum(caller_decode_steps_ms)
    caller_dec_tps = (
        (float(decode_steps) / (caller_dec_total_ms / 1000.0))
        if caller_dec_total_ms > 0.0
        else 0.0
    )

    return {
        "status": "PASS" if invariants_ok else "FAIL",
        "passed": invariants_ok,
        "runtime": actual_runtime,
        "use_layer_composite": actual_use_layer_composite,
        "use_llla_block_decode": actual_use_llla_block_decode,
        "strace_enabled": strace,
        "strace_log_path": str(strace_log_path) if strace else "NOT_RUN",
        "device_logical_id": logical_device_id,
        "device_physical_id": phys_id,
        "device_occupancy_start": hbm_start.occupancy,
        "device_occupancy_end": hbm_after_run.occupancy,
        "weights_dir": str(wdir),
        "heldout_checksums": checksums,
        "callable_resources": cid_status,
        "invariants": invariants,
        "nan_inf_count": nan_inf_count,
        "caller_ttft_ms": caller_ttft_ms,
        "caller_decode_total_ms": caller_dec_total_ms,
        "caller_decode_tps": caller_dec_tps,
        "caller_decode_dist": (
            compute_distribution(caller_decode_steps_ms).to_dict()
            if caller_decode_steps_ms
            else "NOT_RUN"
        ),
        "host_memory_bytes": {
            "vm_rss_after_load": rss_after_load,
            "vm_hwm_after_load": hwm_after_load,
            "vm_rss_final": rss_final,
            "vm_hwm_final": hwm_final,
        },
        "hbm_bytes": {
            "before_load_used": hbm_start.used_bytes,
            "after_load_used": summary.get("hbm_after_load_bytes"),
            "delta_load": summary.get("hbm_delta_load_bytes"),
            "after_run_used": hbm_after_run.used_bytes,
            "total": hbm_start.total_bytes,
        },
        "heldout_greedy_generation": {
            PERF_SEQ_ID_134.name: greedy_report,
            "seq_t130": t130_greedy_report,
        },
        "dual_reference_parity": parity_report,
        "profile_summary": summary,
        "eos_tokens": [IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Current 64L production model smoke runner")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--max-seq", type=int, default=DEFAULT_P2_MAX_SEQ)
    parser.add_argument("--weights-dir", type=str, default=None)
    parser.add_argument("--evidence-dir", type=str, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--skip-golden", action="store_true")
    parser.add_argument("--strace", action="store_true")
    args = parser.parse_args(argv)

    ev_dir = _resolve_evidence_dir(args.evidence_dir)
    report = run_model_smoke(
        warmup=args.warmup,
        decode_steps=args.decode_steps,
        max_seq=args.max_seq,
        weights_dir=_resolve_weights_dir(args.weights_dir) if args.weights_dir else None,
        evidence_dir=ev_dir,
        skip_golden=args.skip_golden,
        strace=args.strace,
    )
    out_path = Path(args.json_out) if args.json_out else (ev_dir / "model_smoke_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, ensure_ascii=False, default=list)
    out_path.write_text(payload, encoding="utf-8")
    if args.json_out:
        mirror = ev_dir / "model_smoke_report.json"
        if mirror.resolve() != out_path.resolve():
            mirror.write_text(payload, encoding="utf-8")
    print(
        f"P2_PERF_MODEL_SMOKE status={report['status']} passed={report['passed']} "
        f"runtime={report['runtime']} pre_launches={report['profile_summary']['last_prefill_host_launches']} "
        f"dec_launches={report['profile_summary']['last_decode_host_launches']} "
        f"ttft_ms={report['caller_ttft_ms']:.2f} "
        f"decode_ms={report['profile_summary']['decode_latency_ms']:.2f} "
        f"tok_s={report['caller_decode_tps']:.2f}",
        flush=True,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
