"""Solo Ascend950 PR 64-layer Qwen3.8-27B baseline measurement with `[STRACE]` grounding."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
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
from ail.models.qwen3_8_gdn.tokenizer import ENDOFTEXT_TOKEN_ID, IM_END_TOKEN_ID, Qwen38Tokenizer
from experiments.megakernel.timing import compute_distribution, parse_strace_invocations
from experiments.p2_perf.heldout_sequences import (
    PERF_SEQ_EN_ARCH,
    PERF_SEQ_ID_134,
    PERF_SEQ_ZH_SCHED,
    stream_cpu_golden_for_sequences,
    verify_heldout_checksums,
)
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_weights_dir(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return p.resolve()
        raise FileNotFoundError(f"Explicit --weights-dir does not exist: {explicit}")
    for var in ("AIL_FULL_WEIGHTS_DIR", "AIL_P2_WEIGHTS_DIR", "AIL_GDN_WEIGHTS_DIR", "AIL_WEIGHTS_DIR"):
        raw = os.environ.get(var, "").strip()
        if raw:
            cand = Path(raw)
            if cand.is_dir():
                return cand.resolve()
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    if cfg.weights_dir is not None and cfg.weights_dir.is_dir():
        return cfg.weights_dir.resolve()
    for anc in (REPO_ROOT.parent, REPO_ROOT.parent.parent, REPO_ROOT.parent.parent.parent):
        cand = anc / ".ail_weights" / "qwen3_8_27b"
        if cand.is_dir():
            return cand.resolve()
    raise FileNotFoundError("Unable to locate Qwen3.8-27B .ail_weights/qwen3_8_27b directory")


def _resolve_evidence_dir(explicit: str | None = None) -> Path:
    if explicit:
        out = Path(explicit)
        out.mkdir(parents=True, exist_ok=True)
        return out
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    if cfg.evidence_dir is not None:
        out = cfg.evidence_dir / "p2_perf"
        out.mkdir(parents=True, exist_ok=True)
        return out
    for anc in (REPO_ROOT.parent, REPO_ROOT.parent.parent, REPO_ROOT.parent.parent.parent):
        ev = anc / ".ail_evidence"
        if ev.is_dir():
            out = ev / "p2_perf" / "r0"
            out.mkdir(parents=True, exist_ok=True)
            return out
    out = REPO_ROOT / ".ail_evidence_tmp" / "p2_perf"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _read_proc_mem_status_bytes() -> tuple[int, int]:
    rss = 0
    hwm = 0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) * 1024
    return rss, hwm


def _callable_resource_snapshot(backend: PyPTOBackend, runner: PyPTOQwen38Runner) -> dict[str, int | None]:
    worker = getattr(backend, "_worker", None)
    cid_cache = getattr(worker, "_cid_cache", None)
    occupied = len(cid_cache) if isinstance(cid_cache, dict) else None
    active_handles = runner.registered_callable_count()
    return {
        "active_registered_handles": active_handles,
        "worker_occupied_cids": occupied,
        "max_registered_callable_ids": 64,
        "remaining_cid_headroom": (64 - occupied) if occupied is not None else None,
    }


def _resolve_logical_device_id(default_id: int) -> int:
    raw = os.environ.get("AIL_LOGICAL_DEVICE_ID", "").strip()
    if raw:
        return int(raw)
    return default_id


def run_baseline(
    *,
    mode: str = "perf",
    warmup: int = 3,
    decode_steps: int = 32,
    max_seq: int = DEFAULT_P2_MAX_SEQ,
    weights_dir: Path | None = None,
    evidence_dir: Path | None = None,
    skip_golden: bool = False,
    all_heldout_golden: bool = False,
    strace: bool = True,
) -> dict[str, Any]:
    """Run solo Ascend950 PR 64L R0 TMR baseline (`T=134` prefill + 32-step decode)."""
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

    strace_log_path = ev_dir / f"baseline_{mode}_t134_strace.log"
    target = BackendTarget(
        backend_type=rt_cfg.backend_type,
        execution_mode="onboard",
        runtime_kind="tensormap_and_ringbuffer",
        device_id=logical_device_id,
    )
    backend = PyPTOBackend(
        target=target,
        compile_root=ev_dir / "build_output",
        save_kernels=False,
    )
    # Historical R0 baseline: explicitly pin TMR and disable all composite paths.
    runner = PyPTOQwen38Runner(
        backend,
        cfg,
        max_seq=max_seq,
        runtime="tensormap_and_ringbuffer",
        use_layer_composite=False,
        use_gdn_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    )
    actual_runtime = getattr(runner, "_runtime", "tensormap_and_ringbuffer")
    actual_use_layer_composite = bool(getattr(runner._decoder_runner, "use_layer_composite", False))
    try:
        from pypto.runtime import configure_log, log_level

        prior_log_level: int | str | None = log_level()
        configure_log("warn")
    except Exception:
        prior_log_level = None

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

        # Steady-state measurement on T=134 + 32-step continuous decode (pos=134..165)
        strace_ctx = backend.strace_session(strace_log_path) if strace else nullcontext()
        with strace_ctx:
            pre_logits = runner.prefill(PERF_SEQ_ID_134.token_ids)
            assert isinstance(pre_logits, torch.Tensor)

            dec_inputs: list[int] = []
            dec_logits: list[torch.Tensor] = []
            next_tok = deterministic_argmax(pre_logits)
            for _ in range(decode_steps):
                dec_inputs.append(next_tok)
                step_l = runner.decode_step(next_tok)
                assert isinstance(step_l, torch.Tensor)
                t_sel0 = time.perf_counter()
                next_tok = deterministic_argmax(step_l)
                sel_ms = (time.perf_counter() - t_sel0) * 1000.0
                runner._decode_acc.record_selection_ms(sel_ms)
                dec_logits.append(step_l)

        summary = runner.profile_summary()
        cid_status = _callable_resource_snapshot(backend, runner)
        hbm_after_run = query_live_npu_hbm_info(phys_id)
        rss_final, hwm_final = _read_proc_mem_status_bytes()

        expected_pre_launches = int(summary["last_prefill_host_launches"])
        expected_dec_launches = int(summary["last_decode_host_launches"])
        expected_total_invs = expected_pre_launches + decode_steps * expected_dec_launches

        mk_invocations = []
        strace_pre_invs = []
        strace_dec_invs = []
        per_step_host_strace_ms: list[float] = []
        per_step_dev_strace_ms: list[float] = []
        per_step_orch_strace_ms: list[float] = []
        per_step_sched_strace_ms: list[float] = []
        if strace:
            # Cross-verify raw [STRACE] log with experiments/megakernel/timing.py
            raw_strace_text = strace_log_path.read_text(encoding="utf-8", errors="replace")
            mk_invocations = parse_strace_invocations(raw_strace_text)
            strace_pre_invs = mk_invocations[:expected_pre_launches]
            strace_dec_invs = mk_invocations[expected_pre_launches:]

            for s_idx in range(decode_steps):
                chunk = strace_dec_invs[
                    s_idx * expected_dec_launches : (s_idx + 1) * expected_dec_launches
                ]
                if len(chunk) == expected_dec_launches:
                    per_step_host_strace_ms.append(sum(inv.host_wall_us for inv in chunk) / 1000.0)
                    if all(inv.device_wall_us is not None for inv in chunk):
                        per_step_dev_strace_ms.append(
                            sum(inv.device_wall_us or 0.0 for inv in chunk) / 1000.0
                        )
                    if all(inv.effective_us is not None for inv in chunk):
                        per_step_orch_strace_ms.append(
                            sum(inv.effective_us or 0.0 for inv in chunk) / 1000.0
                        )
                        per_step_sched_strace_ms.append(
                            sum(
                                (inv.device_wall_us or 0.0) - (inv.effective_us or 0.0)
                                for inv in chunk
                            )
                            / 1000.0
                        )

        # Held-out greedy generation sanity (unprofiled so steady-state T=134 profile stays clean)
        heldout_greedy: dict[str, Any] = {}
        heldout_npu_teacher: dict[str, Any] = {}
        seqs_to_eval = (
            [PERF_SEQ_ID_134, PERF_SEQ_EN_ARCH, PERF_SEQ_ZH_SCHED]
            if all_heldout_golden
            else [PERF_SEQ_ID_134]
        )
        for seq in seqs_to_eval:
            if seq.name == PERF_SEQ_ID_134.name:
                heldout_npu_teacher[seq.name] = {
                    "prefill_logits": pre_logits,
                    "decode_inputs": dec_inputs,
                    "decode_logits": dec_logits,
                }
            else:
                runner.reset()
                s_pre = runner.prefill(seq.token_ids)
                assert isinstance(s_pre, torch.Tensor)
                s_dec_in: list[int] = []
                s_dec_l: list[torch.Tensor] = []
                nt = deterministic_argmax(s_pre)
                for _ in range(seq.decode_steps):
                    s_dec_in.append(nt)
                    sl = runner.decode_step(nt)
                    assert isinstance(sl, torch.Tensor)
                    s_dec_l.append(sl)
                    nt = deterministic_argmax(sl)
                heldout_npu_teacher[seq.name] = {
                    "prefill_logits": s_pre,
                    "decode_inputs": s_dec_in,
                    "decode_logits": s_dec_l,
                }

        runner.reset()
        gen_ids = runner.generate(
            PERF_SEQ_ID_134.token_ids,
            max_new_tokens=PERF_SEQ_ID_134.decode_steps,
            eos_token_ids=(),
        )
        teacher_entry = heldout_npu_teacher.get(PERF_SEQ_ID_134.name)
        heldout_greedy[PERF_SEQ_ID_134.name] = {
            "generated_ids": gen_ids,
            "matches_teacher_forced_tokens": (
                gen_ids == teacher_entry["decode_inputs"]
                if teacher_entry is not None
                else None
            ),
            "decoded_text": (
                tokenizer.decode(gen_ids, skip_special_tokens=False)
                if tokenizer is not None
                else None
            ),
        }
    finally:
        if prior_log_level is not None:
            try:
                from pypto.runtime import configure_log

                configure_log(prior_log_level)
            except Exception:
                pass
        runner.close()
        backend.close()
        release_host_memory()

    parity_report: dict[str, Any] | str = "NOT_RUN"
    parity_passed = True
    if not skip_golden:
        golden_reqs = {
            seq.name: {
                "prefill_ids": list(seq.token_ids),
                "decode_ids": heldout_npu_teacher[seq.name]["decode_inputs"],
                "max_seq": max_seq,
            }
            for seq in seqs_to_eval
        }
        golden_res = stream_cpu_golden_for_sequences(
            wdir, cfg, golden_reqs, include_bf16=True, max_seq=max_seq
        )
        per_seq_parity: dict[str, Any] = {}
        for seq in seqs_to_eval:
            g = golden_res[seq.name]
            n = heldout_npu_teacher[seq.name]
            p_bf16 = eval_logits_metrics(n["prefill_logits"], g["prefill_logits_bf16"])
            p_fp32 = eval_logits_metrics(n["prefill_logits"], g["prefill_logits"])
            p_dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(
                p_bf16, p_fp32, is_decode=False
            )
            d_steps: list[dict[str, Any]] = []
            dec_ok = True
            for step in range(seq.decode_steps):
                db = eval_logits_metrics(n["decode_logits"][step], g["decode_logits_bf16"][step])
                df = eval_logits_metrics(n["decode_logits"][step], g["decode_logits"][step])
                c_bf_fp = eval_logits_metrics(g["decode_logits_bf16"][step], g["decode_logits"][step])
                dd = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(db, df, is_decode=True)
                if not bool(dd["passed"]):
                    dec_ok = False
                d_steps.append({
                    "step": step,
                    "token_id": heldout_npu_teacher[seq.name]["decode_inputs"][step],
                    "passed": bool(dd["passed"]),
                    "vs_bf16": db,
                    "vs_fp32": df,
                    "cpu_bf16_vs_cpu_fp32": c_bf_fp,
                })
            greedy_entry = heldout_greedy.get(seq.name)
            greedy_ok = (
                bool(greedy_entry["matches_teacher_forced_tokens"])
                if greedy_entry is not None
                else True
            )
            seq_ok = bool(p_dual["passed"]) and dec_ok and greedy_ok
            if not seq_ok:
                parity_passed = False
            per_seq_parity[seq.name] = {
                "prefill_dual": p_dual,
                "decode_steps_passed": sum(1 for r in d_steps if r["passed"]),
                "decode_steps_total": seq.decode_steps,
                "decode_max_rel_l2_vs_bf16": max(float(r["vs_bf16"]["rel_l2"]) for r in d_steps),
                "decode_min_cos_vs_bf16": min(float(r["vs_bf16"]["cos_sim"]) for r in d_steps),
                "decode_max_rel_l2_vs_fp32": max(float(r["vs_fp32"]["rel_l2"]) for r in d_steps),
                "decode_min_cos_vs_fp32": min(float(r["vs_fp32"]["cos_sim"]) for r in d_steps),
                "decode_max_cpu_bf16_vs_fp32_rel_l2": max(
                    float(r["cpu_bf16_vs_cpu_fp32"]["rel_l2"]) for r in d_steps
                ),
                "decode_steps": d_steps,
                "greedy_matches_teacher_forced": greedy_ok,
                "passed": seq_ok,
            }
        parity_report = {"passed": parity_passed, "sequences": per_seq_parity}

    invariants_ok = (
        actual_runtime == "tensormap_and_ringbuffer"
        and not actual_use_layer_composite
        and int(summary["last_decode_host_launches"]) == 947
        and int(summary["inter_layer_h2d_bytes"]) == 0
        and int(summary["inter_layer_d2h_bytes"]) == 0
        and (not strace or len(mk_invocations) == expected_total_invs)
        and int(summary["resident_weights_bytes"]) == 53_791_996_928
        and parity_passed
    )

    strace_cross_check: dict[str, Any] | str = (
        {
            "total_invocations_parsed": len(mk_invocations),
            "expected_invocations": expected_total_invs,
            "prefill_invocations": len(strace_pre_invs),
            "decode_invocations": len(strace_dec_invs),
            "decode_step_host_ms": (
                compute_distribution(per_step_host_strace_ms).to_dict()
                if per_step_host_strace_ms
                else "NOT_RUN"
            ),
            "decode_step_device_ms": (
                compute_distribution(per_step_dev_strace_ms).to_dict()
                if per_step_dev_strace_ms
                else "NOT_RUN"
            ),
            "decode_step_effective_ms": (
                compute_distribution(per_step_orch_strace_ms).to_dict()
                if per_step_orch_strace_ms
                else "NOT_RUN"
            ),
            "decode_step_init_teardown_ms": (
                compute_distribution(per_step_sched_strace_ms).to_dict()
                if per_step_sched_strace_ms
                else "NOT_RUN"
            ),
        }
        if strace
        else "NOT_RUN"
    )

    return {
        "status": "PASS" if invariants_ok else "FAIL",
        "passed": invariants_ok,
        "mode": mode,
        "runtime": actual_runtime,
        "use_layer_composite": actual_use_layer_composite,
        "strace_enabled": strace,
        "device_logical_id": logical_device_id,
        "device_physical_id": phys_id,
        "device_occupancy_start": hbm_start.occupancy,
        "device_occupancy_end": hbm_after_run.occupancy,
        "weights_dir": str(wdir),
        "strace_log_path": str(strace_log_path) if strace else "NOT_RUN",
        "heldout_checksums": checksums,
        "callable_resources": cid_status,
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
        "strace_cross_check": strace_cross_check,
        "heldout_greedy_generation": heldout_greedy,
        "dual_reference_parity": parity_report,
        "profile_summary": summary,
        "eos_tokens": [IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Solo Ascend950 PR 64L R0 TMR baseline benchmark")
    parser.add_argument("--mode", choices=("smoke", "perf"), default="perf")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--max-seq", type=int, default=DEFAULT_P2_MAX_SEQ)
    parser.add_argument("--weights-dir", type=str, default=None)
    parser.add_argument("--evidence-dir", type=str, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--skip-golden", action="store_true")
    parser.add_argument("--all-heldout-golden", action="store_true")
    parser.add_argument("--no-strace", action="store_true")
    args = parser.parse_args(argv)

    ev_dir = _resolve_evidence_dir(args.evidence_dir)
    report = run_baseline(
        mode=args.mode,
        warmup=args.warmup,
        decode_steps=args.decode_steps,
        max_seq=args.max_seq,
        weights_dir=_resolve_weights_dir(args.weights_dir) if args.weights_dir else None,
        evidence_dir=ev_dir,
        skip_golden=args.skip_golden,
        all_heldout_golden=args.all_heldout_golden or args.mode == "perf",
        strace=not args.no_strace,
    )
    out_path = Path(args.json_out) if args.json_out else (ev_dir / f"baseline_{args.mode}_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=list), encoding="utf-8")
    if args.json_out:
        mirror = ev_dir / f"baseline_{args.mode}_report.json"
        if mirror.resolve() != out_path.resolve():
            mirror.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=list), encoding="utf-8")
    print(
        f"P2_PERF_BASELINE status={report['status']} passed={report['passed']} "
        f"occupancy={report['device_occupancy_start']} "
        f"prefill_ms={report['profile_summary']['prefill_latency_ms']:.2f} "
        f"decode_ms={report['profile_summary']['decode_latency_ms']:.2f} "
        f"tok_s={report['profile_summary']['tokens_per_sec']:.2f}",
        flush=True,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
