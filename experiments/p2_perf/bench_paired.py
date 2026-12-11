"""Paired same-card, same-caliber Ascend950 PR 64-layer Qwen3.8-27B benchmark harness."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any

import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import release_host_memory
from ail.backends.pypto.qwen3_8_runner import (
    PyPTOQwen38Runner,
    query_live_npu_hbm_info,
    resolve_physical_device_id,
)
from ail.backends.pypto.token_io import deterministic_argmax
from ail.contracts.backend import BackendTarget
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ
from experiments.megakernel.timing import compute_distribution, parse_strace_invocations
from experiments.p2_perf.bench_baseline import (
    _callable_resource_snapshot,
    _read_proc_mem_status_bytes,
    _resolve_evidence_dir,
    _resolve_logical_device_id,
    _resolve_weights_dir,
)
from experiments.p2_perf.heldout_sequences import PERF_SEQ_ID_134, verify_heldout_checksums
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PairedArmSpec:
    """Configuration and invariant expectations for one paired benchmark arm."""

    name: str
    runtime_override: str | None
    use_layer_composite: bool | None
    use_component_composites: bool | None
    strace: bool
    expected_runtime: str
    expected_use_layer_composite: bool
    expected_decode_launches: int | None
    expected_prefill_launches: int | None = None
    expected_tail_decode_steps: int | None = None
    max_occupied_cids: int | None = None


ARM_SPECS: dict[str, PairedArmSpec] = {
    "r0_tmr_uninstrumented": PairedArmSpec(
        name="r0_tmr_uninstrumented",
        runtime_override="tensormap_and_ringbuffer",
        use_layer_composite=False,
        use_component_composites=False,
        strace=False,
        expected_runtime="tensormap_and_ringbuffer",
        expected_use_layer_composite=False,
        expected_decode_launches=947,
    ),
    "percounter_comp_uninstrumented": PairedArmSpec(
        name="percounter_comp_uninstrumented",
        runtime_override="percounter",
        use_layer_composite=False,
        use_component_composites=True,
        strace=False,
        expected_runtime="percounter",
        expected_use_layer_composite=False,
        expected_decode_launches=None,
    ),
    "candidate_uninstrumented": PairedArmSpec(
        name="candidate_uninstrumented",
        runtime_override=None,
        use_layer_composite=None,
        use_component_composites=None,
        strace=False,
        expected_runtime="percounter",
        expected_use_layer_composite=True,
        expected_decode_launches=18,
        expected_prefill_launches=197,
        expected_tail_decode_steps=0,
        max_occupied_cids=16,
    ),
    "r0_tmr_strace": PairedArmSpec(
        name="r0_tmr_strace",
        runtime_override="tensormap_and_ringbuffer",
        use_layer_composite=False,
        use_component_composites=False,
        strace=True,
        expected_runtime="tensormap_and_ringbuffer",
        expected_use_layer_composite=False,
        expected_decode_launches=947,
    ),
    "candidate_strace": PairedArmSpec(
        name="candidate_strace",
        runtime_override=None,
        use_layer_composite=None,
        use_component_composites=None,
        strace=True,
        expected_runtime="percounter",
        expected_use_layer_composite=True,
        expected_decode_launches=18,
        expected_prefill_launches=197,
        expected_tail_decode_steps=0,
        max_occupied_cids=16,
    ),
}

DEFAULT_ARMS: tuple[str, ...] = (
    "r0_tmr_uninstrumented",
    "percounter_comp_uninstrumented",
    "candidate_uninstrumented",
    "r0_tmr_strace",
    "candidate_strace",
)


def _git_revision() -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode == 0:
        return proc.stdout.strip()
    return "unknown"


def _query_aicore_freq_mhz(physical_device_id: int) -> int | None:
    """Query live AICore frequency (MHz) for `physical_device_id` via `npu-smi`."""
    clean_env = dict(os.environ)
    clean_env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    npu_id = physical_device_id
    try:
        map_proc = subprocess.run(
            ["npu-smi", "info", "-m"],
            capture_output=True,
            text=True,
            timeout=10,
            env=clean_env,
            check=False,
        )
        if map_proc.returncode == 0:
            for line in (map_proc.stdout or "").splitlines():
                fields = line.split()
                if len(fields) >= 4 and all(f.isdigit() for f in fields[:4]):
                    if int(fields[3]) == physical_device_id:
                        npu_id = int(fields[0])
                        break
                elif len(fields) >= 3 and all(f.isdigit() for f in fields[:3]):
                    if int(fields[2]) == physical_device_id:
                        npu_id = int(fields[0])
                        break
        proc = subprocess.run(
            ["npu-smi", "info", "-t", "common", "-i", str(npu_id)],
            capture_output=True,
            text=True,
            timeout=10,
            env=clean_env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout or ""
    m_cur = re.search(r"Aicore\s+curFreq\s*\(\s*MHZ\s*\)\s*:\s*(\d+)", text, re.IGNORECASE)
    if m_cur is not None:
        return int(m_cur.group(1))
    m_freq = re.search(r"Aicore\s+Freq\s*\(\s*MHZ\s*\)\s*:\s*(\d+)", text, re.IGNORECASE)
    if m_freq is not None:
        return int(m_freq.group(1))
    return None


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    return float(numerator) / float(denominator)


def _compute_pair_speedup(
    base_arm: dict[str, Any],
    cand_arm: dict[str, Any],
) -> dict[str, float | None]:
    b_dist = base_arm["caller_decode_dist"]
    c_dist = cand_arm["caller_decode_dist"]
    return {
        "ttft_speedup": _safe_ratio(base_arm["caller_ttft_ms"], cand_arm["caller_ttft_ms"]),
        "decode_mean_speedup": _safe_ratio(b_dist["mean"], c_dist["mean"]),
        "decode_median_speedup": _safe_ratio(b_dist["median"], c_dist["median"]),
        "decode_tps_speedup": _safe_ratio(cand_arm["caller_decode_tps"], base_arm["caller_decode_tps"]),
    }


def _compute_strace_speedup(
    base_arm: dict[str, Any],
    cand_arm: dict[str, Any],
) -> dict[str, Any]:
    b_st = base_arm["strace_spans"]
    c_st = cand_arm["strace_spans"]
    if not isinstance(b_st, dict) or not isinstance(c_st, dict):
        return {"status": "NOT_RUN"}

    def _dist_pair(key: str) -> tuple[float | None, float | None]:
        bv = b_st.get(key)
        cv = c_st.get(key)
        if not isinstance(bv, dict) or not isinstance(cv, dict):
            return None, None
        return _safe_ratio(bv.get("mean"), cv.get("mean")), _safe_ratio(bv.get("median"), cv.get("median"))

    host_mean, host_med = _dist_pair("decode_step_host_ms")
    dev_mean, dev_med = _dist_pair("decode_step_device_ms")
    eff_mean, eff_med = _dist_pair("decode_step_effective_ms")
    if eff_mean is None:
        eff_mean, eff_med = _dist_pair("decode_step_aicore_ms")
    return {
        "ttft_speedup": _safe_ratio(base_arm["caller_ttft_ms"], cand_arm["caller_ttft_ms"]),
        "decode_host_mean_speedup": host_mean,
        "decode_host_median_speedup": host_med,
        "decode_device_wall_mean_speedup": dev_mean,
        "decode_device_wall_median_speedup": dev_med,
        "decode_effective_aicore_mean_speedup": eff_mean,
        "decode_effective_aicore_median_speedup": eff_med,
    }


def _build_runner_for_arm(
    spec: PairedArmSpec,
    *,
    backend_type: str,
    logical_device_id: int,
    compile_root: Path,
    max_seq: int,
) -> tuple[PyPTOBackend, PyPTOQwen38Runner]:
    cfg = QWEN3_8_27B_FULL_CONFIG
    if spec.runtime_override is None:
        target = (
            None
            if logical_device_id == 0
            else BackendTarget(
                backend_type=backend_type,
                execution_mode="onboard",
                runtime_kind="simpler",
                device_id=logical_device_id,
            )
        )
        backend = PyPTOBackend(target=target, compile_root=compile_root, save_kernels=False)
        runner = PyPTOQwen38Runner(backend, cfg, max_seq=max_seq)
        return backend, runner

    target = BackendTarget(
        backend_type=backend_type,
        execution_mode="onboard",
        runtime_kind=spec.runtime_override,
        device_id=logical_device_id,
    )
    backend = PyPTOBackend(target=target, compile_root=compile_root, save_kernels=False)
    layer_flag = bool(spec.use_layer_composite)
    comp_flag = bool(spec.use_component_composites)
    runner = PyPTOQwen38Runner(
        backend,
        cfg,
        max_seq=max_seq,
        runtime=spec.runtime_override,
        use_layer_composite=layer_flag,
        use_gdn_composite=comp_flag,
        use_attn_composite=comp_flag,
        use_mlp_composite=comp_flag,
    )
    return backend, runner


def _run_single_arm(
    spec: PairedArmSpec,
    *,
    wdir: Path,
    ev_dir: Path,
    revision: str,
    backend_type: str,
    logical_device_id: int,
    phys_id: int,
    warmup: int,
    decode_steps: int,
    max_seq: int,
    fixed_decode_tokens: list[int] | None,
) -> tuple[dict[str, Any], list[int]]:
    strace_log_path = ev_dir / f"paired_{spec.name}_t134_strace.log"
    try:
        from pypto.runtime import configure_log, log_level

        prior_log_level: int | str | None = log_level()
        configure_log("timing" if spec.strace else "warn", sync_pypto=True)
    except Exception:
        prior_log_level = None

    backend, runner = _build_runner_for_arm(
        spec,
        backend_type=backend_type,
        logical_device_id=logical_device_id,
        compile_root=ev_dir / "build_output",
        max_seq=max_seq,
    )
    actual_runtime = getattr(runner, "_runtime", None)
    actual_use_layer_composite = bool(getattr(runner._decoder_runner, "use_layer_composite", False))

    freq_before = _query_aicore_freq_mhz(phys_id)
    hbm_start = query_live_npu_hbm_info(phys_id)

    caller_decode_steps_ms: list[float] = []
    step_tokens_in: list[int] = []
    step_tokens_out: list[int] = []
    nan_inf_count = 0
    captured_tokens: list[int] = list(fixed_decode_tokens) if fixed_decode_tokens is not None else []
    try:
        runner.prepare()
        runner.load_weights(wdir)
        release_host_memory()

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

        strace_ctx = backend.strace_session(strace_log_path) if spec.strace else nullcontext()
        with strace_ctx:
            t_pre0 = time.perf_counter()
            pre_logits = runner.prefill(PERF_SEQ_ID_134.token_ids)
            assert isinstance(pre_logits, torch.Tensor)
            first_tok = deterministic_argmax(pre_logits)
            caller_ttft_ms = (time.perf_counter() - t_pre0) * 1000.0
            nan_inf_count += int((~torch.isfinite(pre_logits)).sum().item())

            cur_tok = first_tok
            for step_idx in range(decode_steps):
                tok_in = (
                    fixed_decode_tokens[step_idx]
                    if fixed_decode_tokens is not None
                    else cur_tok
                )
                if fixed_decode_tokens is None:
                    captured_tokens.append(tok_in)
                step_tokens_in.append(tok_in)

                t_d0 = time.perf_counter()
                step_l = runner.decode_step(tok_in)
                assert isinstance(step_l, torch.Tensor)
                t_sel0 = time.perf_counter()
                tok_out = deterministic_argmax(step_l)
                t_d1 = time.perf_counter()

                runner._decode_acc.record_selection_ms((t_d1 - t_sel0) * 1000.0)
                caller_decode_steps_ms.append((t_d1 - t_d0) * 1000.0)
                step_tokens_out.append(tok_out)
                nan_inf_count += int((~torch.isfinite(step_l)).sum().item())
                cur_tok = tok_out

        summary = runner.profile_summary()
        cid_status = _callable_resource_snapshot(backend, runner)
        hbm_after_run = query_live_npu_hbm_info(phys_id)
        rss_final, hwm_final = _read_proc_mem_status_bytes()
        runner_step_host_ms = [float(x) for x in runner._decode_acc.step_host_ms_series]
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

    freq_after = _query_aicore_freq_mhz(phys_id)

    expected_pre_launches = int(summary["last_prefill_host_launches"])
    expected_dec_launches = int(summary["last_decode_host_launches"])
    expected_total_invs = expected_pre_launches + decode_steps * expected_dec_launches

    per_step_strace_host: list[float | None] = [None] * decode_steps
    per_step_strace_dev: list[float | None] = [None] * decode_steps
    per_step_strace_eff: list[float | None] = [None] * decode_steps

    strace_spans: dict[str, Any] | str = "NOT_RUN"
    strace_count_ok = True
    if spec.strace:
        raw_strace_text = strace_log_path.read_text(encoding="utf-8", errors="replace")
        mk_invocations = parse_strace_invocations(raw_strace_text)
        strace_count_ok = len(mk_invocations) == expected_total_invs
        strace_pre_invs = mk_invocations[:expected_pre_launches]
        strace_dec_invs = mk_invocations[expected_pre_launches:]

        step_host_vals: list[float] = []
        step_dev_vals: list[float] = []
        step_eff_vals: list[float] = []
        step_core_vals: list[float] = []
        step_itd_vals: list[float] = []

        if strace_count_ok:
            for s_idx in range(decode_steps):
                chunk = strace_dec_invs[
                    s_idx * expected_dec_launches : (s_idx + 1) * expected_dec_launches
                ]
                h_ms = sum(inv.host_wall_us for inv in chunk) / 1000.0
                per_step_strace_host[s_idx] = h_ms
                step_host_vals.append(h_ms)
                if all(inv.device_wall_us is not None for inv in chunk):
                    d_ms = sum(inv.device_wall_us or 0.0 for inv in chunk) / 1000.0
                    per_step_strace_dev[s_idx] = d_ms
                    step_dev_vals.append(d_ms)
                if all(inv.effective_us is not None for inv in chunk):
                    e_ms = sum(inv.effective_us or 0.0 for inv in chunk) / 1000.0
                    per_step_strace_eff[s_idx] = e_ms
                    step_eff_vals.append(e_ms)
                    if all(inv.device_wall_us is not None for inv in chunk):
                        step_itd_vals.append(
                            sum(
                                max(0.0, (inv.device_wall_us or 0.0) - (inv.effective_us or 0.0))
                                for inv in chunk
                            )
                            / 1000.0
                        )
                if all(inv.aicore_wall_us is not None for inv in chunk):
                    step_core_vals.append(sum(inv.aicore_wall_us or 0.0 for inv in chunk) / 1000.0)

        strace_spans = {
            "strace_log_path": str(strace_log_path),
            "total_invocations_parsed": len(mk_invocations),
            "expected_invocations": expected_total_invs,
            "count_matches_expected": strace_count_ok,
            "prefill_invocations": len(strace_pre_invs),
            "decode_invocations": len(strace_dec_invs),
            "prefill_host_ms": (
                sum(inv.host_wall_us for inv in strace_pre_invs) / 1000.0
                if len(strace_pre_invs) == expected_pre_launches
                else "NOT_RUN"
            ),
            "prefill_device_ms": (
                sum(inv.device_wall_us or 0.0 for inv in strace_pre_invs) / 1000.0
                if len(strace_pre_invs) == expected_pre_launches
                and all(inv.device_wall_us is not None for inv in strace_pre_invs)
                else "NOT_RUN"
            ),
            "decode_step_host_ms": (
                compute_distribution(step_host_vals).to_dict() if step_host_vals else "NOT_RUN"
            ),
            "decode_step_device_ms": (
                compute_distribution(step_dev_vals).to_dict() if step_dev_vals else "NOT_RUN"
            ),
            "decode_step_effective_ms": (
                compute_distribution(step_eff_vals).to_dict() if step_eff_vals else "NOT_RUN"
            ),
            "decode_step_aicore_ms": (
                compute_distribution(step_core_vals).to_dict() if step_core_vals else "NOT_RUN"
            ),
            "decode_step_init_teardown_ms": (
                compute_distribution(step_itd_vals).to_dict() if step_itd_vals else "NOT_RUN"
            ),
            "measurement_provenance": {
                "direct_measurement": [
                    "chip.run (host_wall_us)",
                    "chip.run.runner_run.device_wall (device_wall_us)",
                    "chip.run.runner_run.device_wall.orch (orch_us)",
                    "chip.run.runner_run.device_wall.sched (sched_us)",
                    "chip.run.runner_run.aicore_wall (aicore_wall_us)",
                ],
                "derived_within_same_run": [
                    "effective_us (union interval of orch and sched spans)",
                    "device_init_teardown_us (device_wall_us - effective_us)",
                    "per_step_sums (sum across launches in each decode step)",
                ],
            },
        }

    prompt_len = len(PERF_SEQ_ID_134.token_ids)
    per_step_table = [
        {
            "step": s_idx,
            "pos": prompt_len + s_idx,
            "token_in": step_tokens_in[s_idx],
            "token_out": step_tokens_out[s_idx],
            "caller_host_ms": caller_decode_steps_ms[s_idx],
            "runner_host_ms": (
                runner_step_host_ms[s_idx] if s_idx < len(runner_step_host_ms) else None
            ),
            "strace_host_ms": per_step_strace_host[s_idx],
            "strace_device_ms": per_step_strace_dev[s_idx],
            "strace_effective_ms": per_step_strace_eff[s_idx],
        }
        for s_idx in range(decode_steps)
    ]

    caller_dec_total_ms = sum(caller_decode_steps_ms)
    caller_dec_tps = (
        float(decode_steps) / (caller_dec_total_ms / 1000.0)
        if caller_dec_total_ms > 0.0
        else 0.0
    )

    occupied_cids = cid_status.get("worker_occupied_cids")
    decode_launches_ok = (
        expected_dec_launches == spec.expected_decode_launches
        if spec.expected_decode_launches is not None
        else expected_dec_launches > 67
    )
    invariants: dict[str, bool] = {
        "runtime_matches": actual_runtime == spec.expected_runtime,
        "use_layer_composite_matches": actual_use_layer_composite == spec.expected_use_layer_composite,
        "decode_launches_match": decode_launches_ok,
        "inter_layer_h2d_0": int(summary["inter_layer_h2d_bytes"]) == 0,
        "inter_layer_d2h_0": int(summary["inter_layer_d2h_bytes"]) == 0,
        "resident_weights_bytes_exact": int(summary["resident_weights_bytes"]) == 53_791_996_928,
        "zero_nan_inf": nan_inf_count == 0,
        "strace_count_ok": strace_count_ok,
    }
    if spec.expected_prefill_launches is not None:
        invariants["prefill_launches_match"] = expected_pre_launches == spec.expected_prefill_launches
    if spec.expected_tail_decode_steps is not None:
        invariants["tail_decode_steps_match"] = (
            int(summary["tail_decode_steps"]) == spec.expected_tail_decode_steps
        )
    if spec.max_occupied_cids is not None:
        invariants["worker_occupied_cids_within_cap"] = (
            occupied_cids is not None and int(occupied_cids) <= spec.max_occupied_cids
        )

    arm_passed = all(invariants.values())
    arm_report: dict[str, Any] = {
        "arm": spec.name,
        "status": "PASS" if arm_passed else "FAIL",
        "passed": arm_passed,
        "revision": revision,
        "runtime": actual_runtime,
        "use_layer_composite": actual_use_layer_composite,
        "device_logical_id": logical_device_id,
        "device_physical_id": phys_id,
        "device_occupancy_start": hbm_start.occupancy,
        "device_occupancy_end": hbm_after_run.occupancy,
        "aicore_freq_before_mhz": freq_before,
        "aicore_freq_after_mhz": freq_after,
        "strace_enabled": spec.strace,
        "caller_ttft_ms": caller_ttft_ms,
        "caller_decode_steps_ms": caller_decode_steps_ms,
        "caller_decode_total_ms": caller_dec_total_ms,
        "caller_decode_dist": (
            compute_distribution(caller_decode_steps_ms).to_dict()
            if caller_decode_steps_ms
            else "NOT_RUN"
        ),
        "caller_decode_tps": caller_dec_tps,
        "last_prefill_host_launches": expected_pre_launches,
        "last_decode_host_launches": expected_dec_launches,
        "tail_decode_steps": int(summary["tail_decode_steps"]),
        "active_registered_handles": cid_status["active_registered_handles"],
        "worker_occupied_cids": occupied_cids,
        "remaining_cid_headroom": cid_status["remaining_cid_headroom"],
        "inter_layer_h2d_bytes": int(summary["inter_layer_h2d_bytes"]),
        "inter_layer_d2h_bytes": int(summary["inter_layer_d2h_bytes"]),
        "vm_rss_bytes": rss_final,
        "vm_hwm_bytes": hwm_final,
        "hbm_bytes": {
            "before_load_used": hbm_start.used_bytes,
            "after_load_used": summary.get("hbm_after_load_bytes"),
            "delta_load": summary.get("hbm_delta_load_bytes"),
            "after_run_used": hbm_after_run.used_bytes,
            "total": hbm_start.total_bytes,
        },
        "nan_inf_count": nan_inf_count,
        "invariants": invariants,
        "profile_summary": summary,
        "per_step_table": per_step_table,
        "strace_spans": strace_spans,
    }
    return arm_report, captured_tokens


def _resolve_arm_execution_order(selected_arms: list[str], has_explicit_tokens: bool) -> list[str]:
    # Run all percounter arms first (starting with candidate_* to capture tokens), TMR arms last.
    percounter_first = [
        a for a in selected_arms if ARM_SPECS[a].expected_runtime == "percounter"
    ]
    tmr_last = [
        a for a in selected_arms if ARM_SPECS[a].expected_runtime != "percounter"
    ]
    ordered = percounter_first + tmr_last
    if has_explicit_tokens:
        return ordered
    for preferred in ("candidate_uninstrumented", "candidate_strace"):
        if preferred in ordered:
            return [preferred] + [a for a in ordered if a != preferred]
    return ordered


def run_paired(
    *,
    mode: str = "paired",
    arms: list[str] | None = None,
    warmup: int = 3,
    decode_steps: int = 32,
    max_seq: int = DEFAULT_P2_MAX_SEQ,
    weights_dir: Path | None = None,
    evidence_dir: Path | None = None,
    decode_tokens: list[int] | None = None,
) -> dict[str, Any]:
    """Run paired same-card arms on `PERF_SEQ_ID_134` with identical 32 decode tokens."""
    selected = list(arms) if arms is not None else list(DEFAULT_ARMS)
    if not selected:
        raise ValueError("At least one arm must be selected")
    unknown = [a for a in selected if a not in ARM_SPECS]
    if unknown:
        raise ValueError(f"Unknown paired arm(s): {unknown}; expected subset of {tuple(ARM_SPECS)}")
    if decode_tokens is not None and len(decode_tokens) != decode_steps:
        raise ValueError(
            f"Expected {decode_steps} fixed decode tokens, got {len(decode_tokens)}"
        )

    wdir = weights_dir or _resolve_weights_dir()
    ev_dir = evidence_dir or _resolve_evidence_dir()
    ev_dir.mkdir(parents=True, exist_ok=True)
    checksums = verify_heldout_checksums(wdir)

    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    logical_device_id = _resolve_logical_device_id(rt_cfg.logical_device_id)
    phys_id = resolve_physical_device_id(logical_device_id)
    revision = _git_revision()

    exec_order = _resolve_arm_execution_order(selected, decode_tokens is not None)
    fixed_tokens = list(decode_tokens) if decode_tokens is not None else None
    arms_by_name: dict[str, dict[str, Any]] = {}

    for arm_name in exec_order:
        arm_report, captured = _run_single_arm(
            ARM_SPECS[arm_name],
            wdir=wdir,
            ev_dir=ev_dir,
            revision=revision,
            backend_type=rt_cfg.backend_type,
            logical_device_id=logical_device_id,
            phys_id=phys_id,
            warmup=warmup,
            decode_steps=decode_steps,
            max_seq=max_seq,
            fixed_decode_tokens=fixed_tokens,
        )
        if fixed_tokens is None:
            fixed_tokens = captured
        arms_by_name[arm_name] = arm_report

    ordered_arms = {name: arms_by_name[name] for name in selected}

    uninst_speedups: dict[str, Any] | str = "NOT_RUN"
    r0_u = ordered_arms.get("r0_tmr_uninstrumented")
    pc_u = ordered_arms.get("percounter_comp_uninstrumented")
    cand_u = ordered_arms.get("candidate_uninstrumented")
    if r0_u is not None and cand_u is not None:
        uninst_entry: dict[str, Any] = _compute_pair_speedup(r0_u, cand_u)
        if pc_u is not None:
            uninst_entry["decomposition"] = {
                "r0_tmr_to_percounter_comp": _compute_pair_speedup(r0_u, pc_u),
                "percounter_comp_to_candidate": _compute_pair_speedup(pc_u, cand_u),
            }
        uninst_speedups = uninst_entry

    strace_speedups: dict[str, Any] | str = "NOT_RUN"
    r0_s = ordered_arms.get("r0_tmr_strace")
    cand_s = ordered_arms.get("candidate_strace")
    if r0_s is not None and cand_s is not None:
        strace_speedups = _compute_strace_speedup(r0_s, cand_s)

    all_passed = bool(ordered_arms) and all(bool(a["passed"]) for a in ordered_arms.values())
    return {
        "status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "mode": mode,
        "revision": revision,
        "sequence": {
            "name": PERF_SEQ_ID_134.name,
            "length": len(PERF_SEQ_ID_134.token_ids),
            "sha256_16": PERF_SEQ_ID_134.sha256_16,
            "decode_steps": decode_steps,
            "fixed_decode_tokens": fixed_tokens or [],
        },
        "heldout_checksums": checksums,
        "device_logical_id": logical_device_id,
        "device_physical_id": phys_id,
        "weights_dir": str(wdir),
        "warmup": warmup,
        "max_seq": max_seq,
        "selected_arms": selected,
        "arm_execution_order": exec_order,
        "arms": ordered_arms,
        "matched_caliber_speedups": {
            "uninstrumented": uninst_speedups,
            "strace_instrumented": strace_speedups,
        },
    }


def _parse_arms_arg(raw: str | None) -> list[str] | None:
    if raw is None or raw.strip().lower() in ("", "all"):
        return None
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _parse_decode_tokens_arg(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paired same-card Ascend950 PR 64L benchmark harness"
    )
    parser.add_argument("--mode", choices=("smoke", "perf", "paired"), default="paired")
    parser.add_argument(
        "--arms",
        type=str,
        default="all",
        help="Comma-separated arm names or 'all' (default: all 5 arms)",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--max-seq", type=int, default=DEFAULT_P2_MAX_SEQ)
    parser.add_argument("--weights-dir", type=str, default=None)
    parser.add_argument("--evidence-dir", type=str, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument(
        "--decode-tokens",
        type=str,
        default=None,
        help="Optional comma-separated fixed decode token IDs of length --decode-steps",
    )
    args = parser.parse_args(argv)

    ev_dir = _resolve_evidence_dir(args.evidence_dir)
    report = run_paired(
        mode=args.mode,
        arms=_parse_arms_arg(args.arms),
        warmup=args.warmup,
        decode_steps=args.decode_steps,
        max_seq=args.max_seq,
        weights_dir=_resolve_weights_dir(args.weights_dir) if args.weights_dir else None,
        evidence_dir=ev_dir,
        decode_tokens=_parse_decode_tokens_arg(args.decode_tokens),
    )
    out_path = Path(args.json_out) if args.json_out else (ev_dir / f"paired_{args.mode}_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, ensure_ascii=False, default=list)
    out_path.write_text(payload, encoding="utf-8")
    if args.json_out:
        mirror = ev_dir / f"paired_{args.mode}_report.json"
        if mirror.resolve() != out_path.resolve():
            mirror.write_text(payload, encoding="utf-8")
    print(
        f"P2_PERF_PAIRED status={report['status']} passed={report['passed']} "
        f"arms={','.join(report['selected_arms'])}",
        flush=True,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
