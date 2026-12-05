"""Benchmark 4 GDN Decode variants x 3 PyPTO runtimes & T_chunk=64 Prefill on Real Layer 0."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import traceback

import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.decoder_layer import PyPTOGdnSharedExecutor
from ail.backends.pypto.gdn_composite import (
    GDN_DECODE_VARIANT_NAMES,
    PyPTOGdnCompositeExecutor,
    alloc_resident_gdn_weights,
    free_resident_gdn_weights,
)
from ail.backends.pypto.qwen3_8_runner import (
    query_live_npu_hbm_info,
    resolve_physical_device_id,
)
from ail.backends.pypto.strace import StraceInvocation, parse_strace_invocations
from ail.contracts.backend import BackendTarget, BufferHandle, BufferSpec
from ail.models.qwen3_8_gdn.config import QWEN3_8_27B_GDN_CONFIG
from ail.models.qwen3_8_gdn.full_config import FROZEN_P2_THRESHOLDS, QWEN3_8_27B_FULL_CONFIG
from ail.models.qwen3_8_gdn.full_golden import eval_tensor_metrics
from ail.models.qwen3_8_gdn.golden import (
    gdn_block_decode_rollout,
    gdn_block_decode_step,
    gdn_block_prefill,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec
from ail.models.qwen3_8_gdn.weights import GdnLayerWeights, load_gdn_layer_weights
from experiments.megakernel.timing import compute_distribution, parse_strace_rounds
from tests.p1._path_utils import resolve_real_layer0_paths

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIMES: tuple[str, ...] = ("tensormap_and_ringbuffer", "percounter", "host_build_graph")


def _resolve_evidence_dir(explicit: str | None) -> Path:
    if explicit:
        out = Path(explicit)
        out.mkdir(parents=True, exist_ok=True)
        return out
    for anc in (REPO_ROOT.parent, REPO_ROOT.parent.parent, REPO_ROOT.parent.parent.parent):
        ev = anc / ".ail_evidence"
        if ev.is_dir():
            out = ev / "p2_perf" / "r2_gdn"
            out.mkdir(parents=True, exist_ok=True)
            return out
    out = REPO_ROOT / ".ail_evidence_tmp" / "p2_perf" / "r2_gdn"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _make_seeded_state(seed: int = 2026) -> GdnRequestState:
    cfg = QWEN3_8_27B_GDN_CONFIG
    spec = GdnStateSpec.from_config(cfg)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    conv_s = (torch.randn(spec.conv_shape, generator=gen, dtype=torch.float32) * 0.2).contiguous()
    rec_s = (torch.randn(spec.recurrent_shape, generator=gen, dtype=torch.float32) * 0.05).contiguous()
    return GdnRequestState(
        spec=spec,
        conv_state=conv_s,
        recurrent_state=rec_s,
        slot_id=0,
        seq_pos=0,
        is_valid=True,
    )


def _summarize_strace(
    log_path: Path,
    *,
    warmup: int,
    rounds: int,
    launches_per_round: int,
    scale_per_unit: float = 1.0,
) -> dict[str, object]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    series = parse_strace_rounds(
        text, warmup=warmup, rounds=rounds, launches_per_round=launches_per_round
    )
    invs: list[StraceInvocation] = parse_strace_invocations(text)
    expected_total = (warmup + rounds) * launches_per_round
    steady_invs = invs[warmup * launches_per_round : expected_total]

    bind_per_round: list[float] = []
    disp_ov_per_round: list[float] = []
    orch_per_round: list[float] = []
    sched_per_round: list[float] = []
    task_counts: list[int] = []
    kernel_counts: list[int] = []

    for r in range(rounds):
        chunk = steady_invs[r * launches_per_round : (r + 1) * launches_per_round]
        if len(chunk) < launches_per_round:
            break
        b_sum = sum(float(x.bind_us) for x in chunk) * scale_per_unit
        hw = sum(float(x.host_wall_us) for x in chunk) * scale_per_unit
        eff = sum(float(x.effective_us or 0.0) for x in chunk) * scale_per_unit
        bind_per_round.append(b_sum)
        disp_ov_per_round.append(max(0.0, hw - eff))
        if all(x.orch_us is not None for x in chunk):
            orch_per_round.append(sum(float(x.orch_us or 0.0) for x in chunk) * scale_per_unit)
        if all(x.sched_us is not None for x in chunk):
            sched_per_round.append(sum(float(x.sched_us or 0.0) for x in chunk) * scale_per_unit)
        if r == 0:
            task_counts = [int(x.task_count) for x in chunk if x.task_count is not None]
            kernel_counts = [int(x.kernel_count) for x in chunk if x.kernel_count is not None]

    host_vals = [v * scale_per_unit for v in (series.host_wall_us or ())]
    dev_vals = [v * scale_per_unit for v in (series.device_wall_us or ())]
    ai_vals = [v * scale_per_unit for v in (series.aicore_wall_us or ())]
    eff_vals = [v * scale_per_unit for v in (series.effective_us or ())]

    return {
        "strace_log_path": str(log_path),
        "launches_per_round": launches_per_round,
        "total_invocations_parsed": len(invs),
        "expected_invocations": expected_total,
        "task_counts_per_launch": task_counts,
        "kernel_counts_per_launch": kernel_counts,
        "host_wall_us": asdict(compute_distribution(host_vals)) if host_vals else None,
        "device_wall_us": asdict(compute_distribution(dev_vals)) if dev_vals else None,
        "aicore_wall_us": asdict(compute_distribution(ai_vals)) if ai_vals else None,
        "effective_us": asdict(compute_distribution(eff_vals)) if eff_vals else None,
        "bind_us": asdict(compute_distribution(bind_per_round)) if bind_per_round else None,
        "dispatch_overhead_us": (
            asdict(compute_distribution(disp_ov_per_round)) if disp_ov_per_round else None
        ),
        "orch_us": asdict(compute_distribution(orch_per_round)) if orch_per_round else None,
        "sched_us": asdict(compute_distribution(sched_per_round)) if sched_per_round else None,
    }


def _eval_against_step_thresholds(actual: torch.Tensor, golden: torch.Tensor) -> dict[str, object]:
    m = eval_tensor_metrics(
        actual,
        golden,
        rtol=FROZEN_P2_THRESHOLDS.rtol,
        atol=FROZEN_P2_THRESHOLDS.atol,
        max_rel_l2=FROZEN_P2_THRESHOLDS.decode_step_max_rel_l2,
        min_cos_sim=FROZEN_P2_THRESHOLDS.decode_step_min_cos,
        max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
    )
    return {k: v for k, v in m.items()}


def _eval_against_multi_thresholds(actual: torch.Tensor, golden: torch.Tensor) -> dict[str, object]:
    m = eval_tensor_metrics(
        actual,
        golden,
        rtol=FROZEN_P2_THRESHOLDS.rtol,
        atol=FROZEN_P2_THRESHOLDS.atol,
        max_rel_l2=FROZEN_P2_THRESHOLDS.multi_step_max_rel_l2,
        min_cos_sim=FROZEN_P2_THRESHOLDS.multi_step_min_cos,
        max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
    )
    return {k: v for k, v in m.items()}


def _eval_against_prefill_thresholds(actual: torch.Tensor, golden: torch.Tensor) -> dict[str, object]:
    m = eval_tensor_metrics(
        actual,
        golden,
        rtol=FROZEN_P2_THRESHOLDS.rtol,
        atol=FROZEN_P2_THRESHOLDS.atol,
        max_rel_l2=FROZEN_P2_THRESHOLDS.prefill_max_rel_l2,
        min_cos_sim=FROZEN_P2_THRESHOLDS.prefill_min_cos,
        max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
    )
    return {k: v for k, v in m.items()}


def _benchmark_decode_entry(
    *,
    runtime: str,
    variant: str,
    device_id: int,
    w_host: GdnLayerWeights,
    init_state: GdnRequestState,
    xs: torch.Tensor,
    y1_ref: torch.Tensor,
    s1_ref: GdnRequestState,
    y32_ref: torch.Tensor,
    s32_ref: GdnRequestState,
    warmup: int,
    rounds: int,
    decode_steps: int,
    strace_dir: Path,
) -> dict[str, object]:
    cfg = QWEN3_8_27B_GDN_CONFIG
    compile_dir = Path(tempfile.mkdtemp(prefix=f"ail_r2_dec_{variant}_{runtime}_"))
    record: dict[str, object] = {
        "runtime": runtime,
        "variant": variant,
        "status": "FAILED",
        "phase": "init",
        "launches_per_step": 7 if variant == "baseline_7launch" else 1,
        "warmup": warmup,
        "rounds": rounds,
        "decode_steps": decode_steps,
    }
    backend: PyPTOBackend | None = None
    ex: PyPTOGdnCompositeExecutor | None = None
    res_w = None
    x_bufs: list[BufferHandle] = []
    out_buf: BufferHandle | None = None
    try:
        target = BackendTarget(
            backend_type="ascend950",
            execution_mode="onboard",
            runtime_kind=runtime,
            device_id=device_id,
        )
        backend = PyPTOBackend(target=target, compile_root=compile_dir, save_kernels=False)
        res_w = alloc_resident_gdn_weights(backend, w_host, cfg)
        ex = PyPTOGdnCompositeExecutor(
            backend, QWEN3_8_27B_FULL_CONFIG, runtime=runtime, decode_variant=variant
        )

        record["phase"] = "compile_prepare_decode"
        t_comp0 = time.perf_counter()
        ex.prepare_decode()
        record["compile_ms"] = (time.perf_counter() - t_comp0) * 1000.0

        conv_b, rec_b = ex.alloc_layer_state(0, initial_state=init_state)
        x_bufs = [
            backend.alloc_buffer(
                BufferSpec((1, cfg.hidden_size), "bf16", "io"),
                init_data=xs[t : t + 1].contiguous(),
            )
            for t in range(decode_steps)
        ]
        out_buf = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io", zero_init=True))

        # 1-step correctness verification (non-zero initial state)
        record["phase"] = "accuracy_1step"
        out1, res1 = ex.forward_decode_step(
            x_bufs[0], res_w, conv_state=conv_b, recurrent_state=rec_b, return_device_buffer=False
        )
        assert isinstance(out1, torch.Tensor)
        st1 = ex.get_layer_state(0)
        acc_1 = {
            "out": _eval_against_step_thresholds(out1, y1_ref),
            "conv_state": eval_tensor_metrics(
                st1.conv_state, s1_ref.conv_state, max_rel_l2=1e-2, min_cos_sim=0.9995, max_mismatch_ratio=1.0
            ),
            "recurrent_state": eval_tensor_metrics(
                st1.recurrent_state,
                s1_ref.recurrent_state,
                max_rel_l2=2e-2,
                min_cos_sim=0.999,
                max_mismatch_ratio=1.0,
            ),
            "host_launch_count": int(res1.metadata["host_launch_count"]),
        }
        acc_1["all_passed"] = bool(
            acc_1["out"]["passed"] and acc_1["conv_state"]["passed"] and acc_1["recurrent_state"]["passed"]
        )
        record["accuracy_1step"] = acc_1

        # 1-step benchmark with clean non-zero state restored before every round
        record["phase"] = "bench_1step"
        log_1 = strace_dir / f"decode_1step_{variant}_{runtime}.log"
        launches_1 = int(record["launches_per_step"])
        backend.begin_strace_session(log_1)
        try:
            for _ in range(warmup + rounds):
                backend.copy_h2d(conv_b, init_state.conv_state)
                backend.copy_h2d(rec_b, init_state.recurrent_state)
                ex.forward_decode_step(
                    x_bufs[0],
                    res_w,
                    conv_state=conv_b,
                    recurrent_state=rec_b,
                    out_buf=out_buf,
                    return_device_buffer=True,
                )
        finally:
            backend.end_strace_session()
        record["timing_1step"] = _summarize_strace(
            log_1, warmup=warmup, rounds=rounds, launches_per_round=launches_1
        )

        # 32-step continuous accuracy verification from identical non-zero state
        record["phase"] = "accuracy_32step"
        backend.copy_h2d(conv_b, init_state.conv_state)
        backend.copy_h2d(rec_b, init_state.recurrent_state)
        outs_32: list[torch.Tensor] = []
        for t in range(decode_steps):
            yt, _ = ex.forward_decode_step(
                x_bufs[t], res_w, conv_state=conv_b, recurrent_state=rec_b, return_device_buffer=False
            )
            assert isinstance(yt, torch.Tensor)
            outs_32.append(yt)
        out32_t = torch.cat(outs_32, dim=0)
        st32 = ex.get_layer_state(0)
        acc_32 = {
            "out_all": _eval_against_multi_thresholds(out32_t, y32_ref),
            "out_step32": _eval_against_multi_thresholds(
                out32_t[decode_steps - 1 : decode_steps],
                y32_ref[decode_steps - 1 : decode_steps],
            ),
            "conv_state": eval_tensor_metrics(
                st32.conv_state,
                s32_ref.conv_state,
                max_rel_l2=2e-2,
                min_cos_sim=0.999,
                max_mismatch_ratio=1.0,
            ),
            "recurrent_state": eval_tensor_metrics(
                st32.recurrent_state,
                s32_ref.recurrent_state,
                max_rel_l2=3e-2,
                min_cos_sim=0.995,
                max_mismatch_ratio=1.0,
            ),
        }
        acc_32["all_passed"] = bool(
            acc_32["out_all"]["passed"]
            and acc_32["conv_state"]["passed"]
            and acc_32["recurrent_state"]["passed"]
        )
        record["accuracy_32step"] = acc_32

        # 32-step continuous benchmark with clean non-zero state restored before every round
        record["phase"] = "bench_32step"
        log_32 = strace_dir / f"decode_{decode_steps}step_{variant}_{runtime}.log"
        backend.begin_strace_session(log_32)
        try:
            for _ in range(warmup + rounds):
                backend.copy_h2d(conv_b, init_state.conv_state)
                backend.copy_h2d(rec_b, init_state.recurrent_state)
                for t in range(decode_steps):
                    ex.forward_decode_step(
                        x_bufs[t],
                        res_w,
                        conv_state=conv_b,
                        recurrent_state=rec_b,
                        out_buf=out_buf,
                        return_device_buffer=True,
                    )
        finally:
            backend.end_strace_session()
        record["timing_32step_total"] = _summarize_strace(
            log_32,
            warmup=warmup,
            rounds=rounds,
            launches_per_round=decode_steps * launches_1,
            scale_per_unit=1.0,
        )
        record["timing_32step_per_step"] = _summarize_strace(
            log_32,
            warmup=warmup,
            rounds=rounds,
            launches_per_round=decode_steps * launches_1,
            scale_per_unit=1.0 / float(decode_steps),
        )
        record["phase"] = "complete"
        record["status"] = "PASS" if (acc_1["all_passed"] and acc_32["all_passed"]) else "ACCURACY_FAIL"
        return record
    except Exception as exc:
        record["status"] = "FAILED"
        record["error_type"] = type(exc).__name__
        record["error_message"] = str(exc)
        record["traceback"] = traceback.format_exc()
        return record
    finally:
        if backend is not None and not bool(backend.stats().get("poisoned", False)):
            for b in x_bufs:
                if b.is_valid:
                    try:
                        backend.free_buffer(b)
                    except Exception:
                        pass
            if out_buf is not None and out_buf.is_valid:
                try:
                    backend.free_buffer(out_buf)
                except Exception:
                    pass
            if res_w is not None:
                try:
                    free_resident_gdn_weights(backend, res_w)
                except Exception:
                    pass
        if ex is not None:
            try:
                ex.close()
            except Exception:
                pass
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass
        shutil.rmtree(compile_dir, ignore_errors=True)


def _benchmark_prefill_suite(
    *,
    device_id: int,
    w_host: GdnLayerWeights,
    init_state: GdnRequestState,
    x_pref64: torch.Tensor,
    y_pref64_ref: torch.Tensor,
    s_pref64_ref: GdnRequestState,
    y_pref6_ref: torch.Tensor,
    s_pref6_ref: GdnRequestState,
    warmup: int,
    rounds: int,
    strace_dir: Path,
) -> list[dict[str, object]]:
    cfg = QWEN3_8_27B_GDN_CONFIG
    results: list[dict[str, object]] = []
    cases: list[tuple[str, str, int]] = [
        ("shared_baseline_8launch", "shared", 64),
        ("composite_1launch_vt64", "composite", 64),
        ("composite_1launch_vt6", "composite", 6),
    ]
    for label, kind, valid_t in cases:
        compile_dir = Path(tempfile.mkdtemp(prefix=f"ail_r2_pref_{label}_"))
        rec: dict[str, object] = {
            "label": label,
            "kind": kind,
            "runtime": "tensormap_and_ringbuffer",
            "valid_t": valid_t,
            "physical_tokens": 64,
            "launches_per_chunk": 8 if kind == "shared" else 1,
            "status": "FAILED",
            "phase": "init",
        }
        backend: PyPTOBackend | None = None
        ex_comp: PyPTOGdnCompositeExecutor | None = None
        ex_shared: PyPTOGdnSharedExecutor | None = None
        res_w = None
        x_dev: BufferHandle | None = None
        out_dev: BufferHandle | None = None
        try:
            target = BackendTarget(
                backend_type="ascend950",
                execution_mode="onboard",
                runtime_kind="tensormap_and_ringbuffer",
                device_id=device_id,
            )
            backend = PyPTOBackend(target=target, compile_root=compile_dir, save_kernels=False)
            res_w = alloc_resident_gdn_weights(backend, w_host, cfg)

            x_host_padded = torch.full((64, cfg.hidden_size), 2.5, dtype=torch.bfloat16)
            x_host_padded[:valid_t] = x_pref64[:valid_t]
            x_dev = backend.alloc_buffer(
                BufferSpec((64, cfg.hidden_size), "bf16", "io"), init_data=x_host_padded
            )
            out_dev = backend.alloc_buffer(
                BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True)
            )
            conv_b = backend.alloc_buffer(
                BufferSpec(init_state.spec.conv_shape, "fp32", "state"),
                init_data=init_state.conv_state,
            )
            rec_b = backend.alloc_buffer(
                BufferSpec(init_state.spec.recurrent_shape, "fp32", "state"),
                init_data=init_state.recurrent_state,
            )

            rec["phase"] = "compile"
            t_comp0 = time.perf_counter()
            if kind == "shared":
                ex_shared = PyPTOGdnSharedExecutor(
                    backend, QWEN3_8_27B_FULL_CONFIG, prefill_chunk_tokens=64
                )
                ex_shared.prepare_prefill()
            else:
                ex_comp = PyPTOGdnCompositeExecutor(
                    backend, QWEN3_8_27B_FULL_CONFIG, prefill_chunk_tokens=64
                )
                ex_comp.prepare_prefill()
            rec["compile_ms"] = (time.perf_counter() - t_comp0) * 1000.0

            rec["phase"] = "accuracy"
            backend.copy_h2d(conv_b, init_state.conv_state)
            backend.copy_h2d(rec_b, init_state.recurrent_state)
            if kind == "shared":
                assert ex_shared is not None
                out_res, exec_res = ex_shared.forward_prefill_chunk(
                    x_dev,
                    res_w,
                    conv_state=conv_b,
                    recurrent_state=rec_b,
                    out_buf=out_dev,
                    return_device_buffer=True,
                )
            else:
                assert ex_comp is not None
                out_res, exec_res = ex_comp.forward_prefill_chunk(
                    x_dev,
                    res_w,
                    conv_state=conv_b,
                    recurrent_state=rec_b,
                    valid_t=valid_t,
                    out_buf=out_dev,
                    return_device_buffer=True,
                )
            assert isinstance(out_res, BufferHandle)
            out_host = backend.copy_d2h(out_res)[:valid_t].contiguous()
            conv_act = backend.copy_d2h(conv_b)
            rec_act = backend.copy_d2h(rec_b)
            y_ref = y_pref64_ref if valid_t == 64 else y_pref6_ref
            s_ref = s_pref64_ref if valid_t == 64 else s_pref6_ref
            m_out = _eval_against_prefill_thresholds(out_host, y_ref)
            m_conv = eval_tensor_metrics(
                conv_act, s_ref.conv_state, max_rel_l2=1e-2, min_cos_sim=0.9995, max_mismatch_ratio=1.0
            )
            m_rec = eval_tensor_metrics(
                rec_act, s_ref.recurrent_state, max_rel_l2=2e-2, min_cos_sim=0.998, max_mismatch_ratio=1.0
            )
            rec["accuracy"] = {
                "out": m_out,
                "conv_state": m_conv,
                "recurrent_state": m_rec,
                "host_launch_count": int(exec_res.metadata.get("host_launch_count", -1)),
                "all_passed": bool(m_out["passed"] and m_conv["passed"] and m_rec["passed"]),
            }

            rec["phase"] = "bench"
            log_p = strace_dir / f"prefill_{label}.log"
            launches = int(rec["launches_per_chunk"])
            backend.begin_strace_session(log_p)
            try:
                for _ in range(warmup + rounds):
                    backend.copy_h2d(conv_b, init_state.conv_state)
                    backend.copy_h2d(rec_b, init_state.recurrent_state)
                    if kind == "shared":
                        assert ex_shared is not None
                        ex_shared.forward_prefill_chunk(
                            x_dev,
                            res_w,
                            conv_state=conv_b,
                            recurrent_state=rec_b,
                            out_buf=out_dev,
                            return_device_buffer=True,
                        )
                    else:
                        assert ex_comp is not None
                        ex_comp.forward_prefill_chunk(
                            x_dev,
                            res_w,
                            conv_state=conv_b,
                            recurrent_state=rec_b,
                            valid_t=valid_t,
                            out_buf=out_dev,
                            return_device_buffer=True,
                        )
            finally:
                backend.end_strace_session()
            rec["timing"] = _summarize_strace(
                log_p, warmup=warmup, rounds=rounds, launches_per_round=launches
            )
            rec["phase"] = "complete"
            rec["status"] = "PASS" if rec["accuracy"]["all_passed"] else "ACCURACY_FAIL"
        except Exception as exc:
            rec["status"] = "FAILED"
            rec["error_type"] = type(exc).__name__
            rec["error_message"] = str(exc)
            rec["traceback"] = traceback.format_exc()
        finally:
            if backend is not None and not bool(backend.stats().get("poisoned", False)):
                for h in (x_dev, out_dev):
                    if h is not None and h.is_valid:
                        try:
                            backend.free_buffer(h)
                        except Exception:
                            pass
                if res_w is not None:
                    try:
                        free_resident_gdn_weights(backend, res_w)
                    except Exception:
                        pass
            if ex_comp is not None:
                try:
                    ex_comp.close()
                except Exception:
                    pass
            if ex_shared is not None:
                try:
                    ex_shared.close()
                except Exception:
                    pass
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    pass
            shutil.rmtree(compile_dir, ignore_errors=True)
        results.append(rec)
    return results


def _fmt_med(stats_obj: object) -> str:
    if not isinstance(stats_obj, dict):
        return "-"
    val = stats_obj.get("median")
    return f"{float(val):.1f}" if isinstance(val, (int, float)) else "-"


def _render_markdown_report(payload: dict[str, object]) -> str:
    lines: list[str] = [
        "# P2-PERF R2 GDN Program Composition Benchmark",
        "",
        f"- Device ID: `{payload['device_id']}` (Physical ID `{payload['physical_device_id']}`)",
        f"- Warmup: `{payload['warmup']}`, Rounds: `{payload['rounds']}`, Decode Steps: `{payload['decode_steps']}`",
        f"- Recommended Decode Winner (`tensormap_and_ringbuffer`): `{payload['recommended_decode_winner']}`",
        "",
        "## 1. T=1 GDN Decode: 4 Variants x 3 Runtimes (Real Layer 0, non-zero initial state)",
        "",
        "| Runtime | Variant | Launches | Status | 1-Step Host (us) | 1-Step Dev (us) | 1-Step AICore (us) | 1-Step Bind (us) | 32-Step/Step Host (us) | 32-Step/Step Dev (us) | 1-Step Cos | 32-Step Cos |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    decode_records = payload["decode_results"]
    assert isinstance(decode_records, list)
    for r in decode_records:
        assert isinstance(r, dict)
        t1 = r.get("timing_1step")
        t32s = r.get("timing_32step_per_step")
        a1 = r.get("accuracy_1step")
        a32 = r.get("accuracy_32step")
        cos1 = (
            f"{float(a1['out']['cos_sim']):.6f}"
            if isinstance(a1, dict) and isinstance(a1.get("out"), dict)
            else "-"
        )
        cos32 = (
            f"{float(a32['out_all']['cos_sim']):.6f}"
            if isinstance(a32, dict) and isinstance(a32.get("out_all"), dict)
            else "-"
        )
        lines.append(
            f"| {r['runtime']} | {r['variant']} | {r['launches_per_step']} | {r['status']} "
            f"| {_fmt_med(t1.get('host_wall_us') if isinstance(t1, dict) else None)} "
            f"| {_fmt_med(t1.get('device_wall_us') if isinstance(t1, dict) else None)} "
            f"| {_fmt_med(t1.get('aicore_wall_us') if isinstance(t1, dict) else None)} "
            f"| {_fmt_med(t1.get('bind_us') if isinstance(t1, dict) else None)} "
            f"| {_fmt_med(t32s.get('host_wall_us') if isinstance(t32s, dict) else None)} "
            f"| {_fmt_med(t32s.get('device_wall_us') if isinstance(t32s, dict) else None)} "
            f"| {cos1} | {cos32} |"
        )

    pref_records = payload.get("prefill_results", [])
    if isinstance(pref_records, list) and pref_records:
        lines.extend(
            [
                "",
                "## 2. GDN Chunk Prefill (`T_chunk = 64`, `valid_t` Dynamic Guard)",
                "",
                "| Label | Launches | valid_t | Status | Host (us) | Device (us) | AICore (us) | Out Cos | RecState Cos |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for p in pref_records:
            assert isinstance(p, dict)
            pt = p.get("timing")
            pa = p.get("accuracy")
            ocos = (
                f"{float(pa['out']['cos_sim']):.6f}"
                if isinstance(pa, dict) and isinstance(pa.get("out"), dict)
                else "-"
            )
            rcos = (
                f"{float(pa['recurrent_state']['cos_sim']):.6f}"
                if isinstance(pa, dict) and isinstance(pa.get("recurrent_state"), dict)
                else "-"
            )
            lines.append(
                f"| {p['label']} | {p['launches_per_chunk']} | {p['valid_t']} | {p['status']} "
                f"| {_fmt_med(pt.get('host_wall_us') if isinstance(pt, dict) else None)} "
                f"| {_fmt_med(pt.get('device_wall_us') if isinstance(pt, dict) else None)} "
                f"| {_fmt_med(pt.get('aicore_wall_us') if isinstance(pt, dict) else None)} "
                f"| {ocos} | {rcos} |"
            )

    failures = [
        r for r in decode_records if isinstance(r, dict) and r.get("status") not in ("PASS",)
    ]
    if failures:
        lines.extend(["", "## 3. Verbatim Failures", ""])
        for f in failures:
            lines.append(
                f"- `{f['runtime']} / {f['variant']}` (`{f.get('phase')}`): "
                f"`{f.get('error_type')}: {f.get('error_message')}`"
            )
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", default=None)
    parser.add_argument("--device-id", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--runtimes", nargs="+", default=list(RUNTIMES))
    parser.add_argument("--variants", nargs="+", default=list(GDN_DECODE_VARIANT_NAMES))
    parser.add_argument("--skip-prefill", action="store_true")
    return parser.parse_args()


def _step_host_median_us(rec: dict[str, object]) -> float:
    t32 = rec.get("timing_32step_per_step")
    if isinstance(t32, dict):
        hw = t32.get("host_wall_us")
        if isinstance(hw, dict):
            med = hw.get("median")
            if isinstance(med, (int, float)):
                return float(med)
    return float("inf")


def main() -> int:
    args = _parse_args()
    ev_dir = _resolve_evidence_dir(args.evidence_dir)
    strace_dir = ev_dir / "strace"
    strace_dir.mkdir(parents=True, exist_ok=True)

    raw_dev = os.environ.get("AIL_NPU_DEVICE_ID", "0").strip() or "0"
    device_id = int(raw_dev.split(",")[0].strip()) if args.device_id is None else int(args.device_id)
    phys_id = resolve_physical_device_id(device_id)
    hbm_before = query_live_npu_hbm_info(phys_id)

    cfg = QWEN3_8_27B_GDN_CONFIG
    pt_path, manifest_path = resolve_real_layer0_paths(REPO_ROOT)
    w_host = load_gdn_layer_weights(pt_path, cfg, strict_bf16=True)

    init_state = _make_seeded_state(seed=2026)
    gen_dec = torch.Generator(device="cpu").manual_seed(303)
    xs_dec = (
        torch.randn((args.decode_steps, cfg.hidden_size), generator=gen_dec, dtype=torch.bfloat16) * 0.25
    ).contiguous()
    y1_ref, s1_ref = gdn_block_decode_step(xs_dec[0:1], w_host, cfg, init_state)
    y32_ref, s32_ref = gdn_block_decode_rollout(xs_dec, w_host, cfg, init_state)

    gen_pref = torch.Generator(device="cpu").manual_seed(404)
    x_pref64 = (
        torch.randn((64, cfg.hidden_size), generator=gen_pref, dtype=torch.bfloat16) * 0.2
    ).contiguous()
    y_pref64_ref, s_pref64_ref = gdn_block_prefill(
        x_pref64, w_host, cfg, init_state, chunk_size=64
    )
    y_pref6_ref, s_pref6_ref = gdn_block_prefill(
        x_pref64[:6], w_host, cfg, init_state, chunk_size=64
    )

    decode_results: list[dict[str, object]] = []
    for rt in args.runtimes:
        for var in args.variants:
            print(f"[BENCH-DECODE] runtime={rt} variant={var} ...", flush=True)
            rec = _benchmark_decode_entry(
                runtime=rt,
                variant=var,
                device_id=device_id,
                w_host=w_host,
                init_state=init_state,
                xs=xs_dec,
                y1_ref=y1_ref,
                s1_ref=s1_ref,
                y32_ref=y32_ref,
                s32_ref=s32_ref,
                warmup=args.warmup,
                rounds=args.rounds,
                decode_steps=args.decode_steps,
                strace_dir=strace_dir,
            )
            decode_results.append(rec)
            t32 = rec.get("timing_32step_per_step")
            med = (
                t32["host_wall_us"]["median"]
                if isinstance(t32, dict) and isinstance(t32.get("host_wall_us"), dict)
                else None
            )
            print(f"  -> status={rec['status']} 32step_per_step_host_median_us={med}", flush=True)

    prefill_results: list[dict[str, object]] = []
    if not args.skip_prefill:
        print("[BENCH-PREFILL] Running T_chunk=64 composite vs 8-launch baseline ...", flush=True)
        prefill_results = _benchmark_prefill_suite(
            device_id=device_id,
            w_host=w_host,
            init_state=init_state,
            x_pref64=x_pref64,
            y_pref64_ref=y_pref64_ref,
            s_pref64_ref=s_pref64_ref,
            y_pref6_ref=y_pref6_ref,
            s_pref6_ref=s_pref6_ref,
            warmup=args.warmup,
            rounds=args.rounds,
            strace_dir=strace_dir,
        )
        for pr in prefill_results:
            pt = pr.get("timing")
            med = (
                pt["host_wall_us"]["median"]
                if isinstance(pt, dict) and isinstance(pt.get("host_wall_us"), dict)
                else None
            )
            print(f"  -> {pr['label']} status={pr['status']} host_median_us={med}", flush=True)

    passing_tm = [
        r
        for r in decode_results
        if r.get("runtime") == "tensormap_and_ringbuffer" and r.get("status") == "PASS"
    ]
    winner = "NONE"
    if passing_tm:
        best = min(passing_tm, key=_step_host_median_us)
        winner = str(best["variant"])

    hbm_after = query_live_npu_hbm_info(phys_id)
    payload: dict[str, object] = {
        "device_id": device_id,
        "physical_device_id": phys_id,
        "layer0_checkpoint": str(pt_path),
        "layer0_manifest": str(manifest_path),
        "warmup": args.warmup,
        "rounds": args.rounds,
        "decode_steps": args.decode_steps,
        "hbm_before": asdict(hbm_before),
        "hbm_after": asdict(hbm_after),
        "recommended_decode_winner": winner,
        "decode_results": decode_results,
        "prefill_results": prefill_results,
    }
    json_path = ev_dir / "gdn_variants_benchmark.json"
    md_path = ev_dir / "gdn_variants_benchmark.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_path.write_text(_render_markdown_report(payload), encoding="utf-8")
    print(f"[DONE] Winner={winner} JSON={json_path} MD={md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
