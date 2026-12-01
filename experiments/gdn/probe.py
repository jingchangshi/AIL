"""Minimal PyPTO Qwen3.8 GDN probe and A5 compile-gap collector.

Reuses pinned ``pypto-lib/models/qwen3_8_27b/`` kernels (``chunk_h``,
``short_conv``) resolved dynamically via ``runners.config.load_runtime_config()``.
Validates PyPTO outputs strictly against the independent Float64 oracle in
``experiments.gdn.oracle`` (never importing ``pypto-lib`` inside ``oracle.py``).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Literal

import torch

from ail.contracts.backend import BackendTarget, ExecutionResult, ProfileTrace, ProgramSpec
from ail.contracts.errors import UnsupportedShapeError
from experiments.gdn.oracle import (
    CONV_STATE_UNOWNED_SENTINEL,
    DEFAULT_BF16_ATOL,
    DEFAULT_BF16_MAX_ERROR_RATIO,
    DEFAULT_BF16_RTOL,
    FINAL_STATE_UNOWNED_SENTINEL,
    QWEN3_8_GDN_CHUNK_TILE,
    QWEN3_8_GDN_CONV_K,
    QWEN3_8_GDN_D,
    QWEN3_8_GDN_H,
    QWEN3_8_GDN_HG,
    QWEN3_8_GDN_QKV_WIDTH,
    GdnComparisonMetrics,
    configure_cpu_threads,
    evaluate_gdn_metrics,
    generate_gdn_chunk_inputs,
    generate_short_conv_inputs,
    oracle_chunk_h,
    oracle_short_conv,
)
from runners.config import RuntimeConfig, load_runtime_config

type ProbeMode = Literal["compile_only", "onboard"]

SHORT_CONV_TOK_TILE = 16
SHORT_CONV_GROUP = 16
SHORT_CONV_ROW_BLOCK = SHORT_CONV_TOK_TILE * SHORT_CONV_GROUP  # 256
SHORT_CONV_CH_TILE = 256
SHORT_CONV_STATE_TILE = 2048


@dataclass(frozen=True)
class GdnProbeCaseResult:
    """Structured outcome for a single GDN probe case."""

    case_name: str
    kernel_name: str
    execution_mode: str
    npu_status: Literal["PASS", "FAIL", "NOT_RUN"]
    passed: bool
    shape: dict[str, Any]
    precision: str
    weight_source: str
    quantization: str
    program_spec: dict[str, Any]
    backend_target: dict[str, Any]
    execution_result: dict[str, Any]
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    work_dir: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class A5CompileGapRecord:
    """Captured A5 compile blocker or decode-kernel gap in pinned pypto-lib."""

    target_name: str
    source_file: str
    status: Literal["BLOCKED", "PASS", "ERROR"]
    error_type: str | None
    error_message: str
    traceback_tail: str | None = None
    command_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_deps_and_evidence(
    *,
    deps_dir: str | Path | None = None,
    evidence_dir: str | Path | None = None,
) -> tuple[RuntimeConfig, Path, Path]:
    cfg = load_runtime_config()
    resolved_deps = Path(deps_dir) if deps_dir is not None else cfg.deps_dir
    if resolved_deps is None:
        env_deps = os.environ.get("AIL_DEPS_DIR", "").strip()
        if env_deps:
            resolved_deps = Path(env_deps)
    if resolved_deps is None or not (resolved_deps / "pypto-lib").is_dir():
        raise FileNotFoundError(
            "AIL_DEPS_DIR (containing pypto-lib) is not configured or missing"
        )

    resolved_ev = Path(evidence_dir) if evidence_dir is not None else cfg.evidence_dir
    if resolved_ev is None:
        env_ev = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
        if env_ev:
            resolved_ev = Path(env_ev)
    if resolved_ev is None:
        resolved_ev = cfg.repo_root.parent / ".ail_evidence" / "p0"

    if cfg.ptoas_root is not None and not os.environ.get("PTOAS_ROOT"):
        os.environ["PTOAS_ROOT"] = str(cfg.ptoas_root)

    return cfg, resolved_deps.resolve(), resolved_ev.resolve()


@contextmanager
def _pypto_lib_env(
    deps_dir: Path,
    build_dir: Path | None,
) -> Iterator[Path]:
    pypto_lib_root = deps_dir / "pypto-lib"
    qwen_gdn_dir = pypto_lib_root / "models" / "qwen3_8_27b"
    if not qwen_gdn_dir.is_dir():
        raise FileNotFoundError(f"Pinned Qwen3.8 GDN directory not found: {qwen_gdn_dir}")

    added: list[str] = []
    for path_str in (str(qwen_gdn_dir), str(pypto_lib_root)):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
            added.append(path_str)

    old_build_dir = os.environ.get("PYPTO_PROG_BUILD_DIR")
    eff_build_dir = (
        build_dir.resolve()
        if build_dir is not None
        else (Path(old_build_dir).resolve() if old_build_dir else None)
    )
    if eff_build_dir is not None:
        eff_build_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PYPTO_PROG_BUILD_DIR"] = str(eff_build_dir)

    try:
        yield qwen_gdn_dir
    finally:
        if build_dir is not None:
            if old_build_dir is None:
                os.environ.pop("PYPTO_PROG_BUILD_DIR", None)
            else:
                os.environ["PYPTO_PROG_BUILD_DIR"] = old_build_dir
        for path_str in added:
            if path_str in sys.path:
                sys.path.remove(path_str)


def _require_onboard_visible_device(mode: ProbeMode) -> None:
    if mode == "onboard":
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
        if not visible:
            raise RuntimeError(
                "Refusing onboard NPU execution: ASCEND_RT_VISIBLE_DEVICES is empty or unset."
            )


def _validate_chunk_h_contract(
    t: int,
    h: int,
    hg: int,
    d: int,
    starts: Sequence[int],
    owner_starts: Sequence[int],
    state_rows: Sequence[int],
    pool_rows: int,
) -> None:
    if isinstance(t, bool) or not isinstance(t, int) or t <= 0 or t % QWEN3_8_GDN_CHUNK_TILE != 0:
        raise UnsupportedShapeError(
            f"chunk_h requires positive T divisible by CHUNK_TILE={QWEN3_8_GDN_CHUNK_TILE}, got T={t!r}"
        )
    if (h, hg, d) != (QWEN3_8_GDN_H, QWEN3_8_GDN_HG, QWEN3_8_GDN_D):
        raise UnsupportedShapeError(
            f"chunk_h pinned Qwen3.8 kernel requires (H, HG, D)="
            f"({QWEN3_8_GDN_H}, {QWEN3_8_GDN_HG}, {QWEN3_8_GDN_D}), got ({h}, {hg}, {d})"
        )
    if pool_rows <= 0 or not state_rows or len(owner_starts) != len(state_rows):
        raise UnsupportedShapeError("chunk_h requires positive pool_rows and matching owner_starts/state_rows")
    if any(s % 256 != 0 for s in starts):
        raise UnsupportedShapeError(f"chunk_h packed starts must be 256-aligned, got {starts!r}")


def _validate_short_conv_contract(
    t: int,
    c: int,
    k: int,
    state_row: int,
    pool_rows: int,
) -> None:
    if isinstance(t, bool) or not isinstance(t, int) or t <= 0 or t % SHORT_CONV_ROW_BLOCK != 0:
        raise UnsupportedShapeError(
            f"short_conv requires positive T divisible by {SHORT_CONV_ROW_BLOCK}, got T={t!r}"
        )
    if c <= 0 or c % SHORT_CONV_CH_TILE != 0 or c % SHORT_CONV_STATE_TILE != 0:
        raise UnsupportedShapeError(
            f"short_conv requires C divisible by {SHORT_CONV_CH_TILE} and {SHORT_CONV_STATE_TILE}, got C={c}"
        )
    if k != QWEN3_8_GDN_CONV_K:
        raise UnsupportedShapeError(
            f"short_conv requires K={QWEN3_8_GDN_CONV_K}, got K={k}"
        )
    if pool_rows <= 0 or state_row < 0 or state_row >= pool_rows:
        raise UnsupportedShapeError(
            f"short_conv state_row={state_row} out of range for pool_rows={pool_rows}"
        )


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def run_chunk_h_probe(
    mode: ProbeMode = "compile_only",
    *,
    t: int = 256,
    resume: bool = True,
    seed: int = 42,
    starts: Sequence[int] = (0,),
    owner_starts: Sequence[int] = (0,),
    state_rows: Sequence[int] = (2,),
    pool_rows: int = 4,
    g_scale: float = 1.0,
    device_id: int | None = None,
    deps_dir: str | Path | None = None,
    evidence_dir: str | Path | None = None,
    build_dir: str | Path | None = None,
) -> GdnProbeCaseResult:
    """Run pinned ``chunk_h.gdn_chunk_h_final_test`` in compile_only or Card 2 onboard mode."""
    configure_cpu_threads()
    if (
        isinstance(g_scale, bool)
        or not isinstance(g_scale, (int, float))
        or not math.isfinite(g_scale)
    ):
        raise ValueError(f"g_scale must be a finite real number, got {g_scale!r}")
    _validate_chunk_h_contract(
        t, QWEN3_8_GDN_H, QWEN3_8_GDN_HG, QWEN3_8_GDN_D,
        starts, owner_starts, state_rows, pool_rows,
    )
    _require_onboard_visible_device(mode)

    cfg, resolved_deps, resolved_ev = _resolve_deps_and_evidence(
        deps_dir=deps_dir, evidence_dir=evidence_dir
    )
    eff_device = cfg.logical_device_id if device_id is None else device_id
    eff_build = Path(build_dir) if build_dir is not None else (resolved_ev / "gdn" / "build_output")

    inputs = generate_gdn_chunk_inputs(
        t=t,
        h=QWEN3_8_GDN_H,
        hg=QWEN3_8_GDN_HG,
        d=QWEN3_8_GDN_D,
        chunk=QWEN3_8_GDN_CHUNK_TILE,
        seed=seed,
        resume=resume,
        starts=starts,
        owner_starts=owner_starts,
        state_rows=state_rows,
        pool_rows=pool_rows,
        g_scale=g_scale,
    )
    init_final_state = inputs["final_state"].clone()

    g_suffix = "" if abs(g_scale - 1.0) < 1e-12 else f"_gscale{g_scale:g}"
    extra_keys: list[str] = [f"resume={resume}", f"starts={tuple(starts)}"]
    if g_suffix:
        extra_keys.append(f"g_scale={g_scale:g}")
    spec = ProgramSpec(
        program_id=f"p0_gdn_chunk_h_t{t}_resume{int(resume)}{g_suffix}",
        kernel_name="gdn_chunk_h_final_test",
        dtype="fp16_io_fp32_state",
        shape_bucket=(t, QWEN3_8_GDN_H, QWEN3_8_GDN_HG, QWEN3_8_GDN_D),
        extra_key=tuple(extra_keys),
    )
    target = BackendTarget(
        backend_type="ascend950",
        execution_mode="onboard",
        runtime_kind="simpler_tensormap_and_ringbuffer",
        device_id=eff_device,
    )

    nc = t // QWEN3_8_GDN_CHUNK_TILE
    case_name = f"chunk_h_T{t}_resume{int(resume)}_starts{'_'.join(map(str, starts))}{g_suffix}"

    with _pypto_lib_env(resolved_deps, eff_build):
        import chunk_h  # type: ignore[import-not-found]
        from golden import TensorSpec, run  # type: ignore[import-not-found]

        specs = [
            TensorSpec("k", [t, QWEN3_8_GDN_HG, QWEN3_8_GDN_D], torch.float16, init_value=lambda: inputs["k"].clone()),
            TensorSpec("w", [t, QWEN3_8_GDN_H, QWEN3_8_GDN_D], torch.float16, init_value=lambda: inputs["w"].clone()),
            TensorSpec("u", [t, QWEN3_8_GDN_H, QWEN3_8_GDN_D], torch.float16, init_value=lambda: inputs["u"].clone()),
            TensorSpec("g_sum", [QWEN3_8_GDN_H, t], torch.float32, init_value=lambda: inputs["g_sum"].clone()),
            TensorSpec("row_base", [t], torch.int32, init_value=lambda: inputs["row_base"].clone()),
            TensorSpec("state_rows", [len(state_rows)], torch.int32, init_value=lambda: inputs["state_rows"].clone()),
            TensorSpec("row_ends", [len(owner_starts)], torch.int32, init_value=lambda: inputs["row_ends"].clone()),
            TensorSpec("state", [nc * QWEN3_8_GDN_H * QWEN3_8_GDN_D, QWEN3_8_GDN_D], torch.float16),
            TensorSpec("v_new", [t, QWEN3_8_GDN_H, QWEN3_8_GDN_D], torch.float16),
            TensorSpec(
                "final_state",
                [pool_rows, QWEN3_8_GDN_H, QWEN3_8_GDN_D, QWEN3_8_GDN_D],
                torch.float32,
                init_value=lambda: init_final_state.clone(),
            ),
        ]

        t_start = time.perf_counter()
        run_res = run(
            fn=chunk_h.gdn_chunk_h_final_test,
            specs=specs,
            golden_fn=None,
            compile_only=(mode == "compile_only"),
            return_tensors=(mode == "onboard"),
            config=dict(backend_type="a5", execution_mode=False, device_id=eff_device),
        )
        wall_ms = (time.perf_counter() - t_start) * 1000.0

    h2d_bytes = sum(
        _tensor_nbytes(inputs[name])
        for name in ("k", "w", "u", "g_sum", "row_base", "state_rows", "row_ends", "final_state")
    )
    d2h_bytes = (
        _tensor_nbytes(torch.empty((nc * QWEN3_8_GDN_H * QWEN3_8_GDN_D, QWEN3_8_GDN_D), dtype=torch.float16))
        + _tensor_nbytes(torch.empty((t, QWEN3_8_GDN_H, QWEN3_8_GDN_D), dtype=torch.float16))
        + _tensor_nbytes(init_final_state)
    )

    if mode == "compile_only":
        exec_result = ExecutionResult(
            outputs={},
            host_time_ms=wall_ms,
            device_time_ms=None,
            copy_bytes_h2d=0,
            copy_bytes_d2h=0,
            metadata={
                "execution_mode": "compile_only",
                "npu_status": "NOT_RUN",
                "weight_source": "synthetic_random",
                "precision": "FP16_io_FP32_state",
                "quantization": "none_fp16_fp32",
                "resume": bool(resume),
                "work_dir": str(run_res.work_dir) if run_res.work_dir else None,
            },
            profile=ProfileTrace(compile_time_ms=wall_ms),
        )
        return GdnProbeCaseResult(
            case_name=case_name,
            kernel_name="gdn_chunk_h_final_test",
            execution_mode="compile_only",
            npu_status="NOT_RUN",
            passed=bool(run_res.passed),
            shape={
                "T": t,
                "H": QWEN3_8_GDN_H,
                "HG": QWEN3_8_GDN_HG,
                "D": QWEN3_8_GDN_D,
                "chunk": QWEN3_8_GDN_CHUNK_TILE,
                "starts": list(starts),
                "owner_starts": list(owner_starts),
                "state_rows": list(state_rows),
                "pool_rows": pool_rows,
                "resume": resume,
                "g_scale": g_scale,
            },
            precision="FP16_io_FP32_state",
            weight_source="synthetic_random",
            quantization="none_fp16_fp32",
            program_spec=asdict(spec),
            backend_target=asdict(target),
            execution_result={
                "host_time_ms": exec_result.host_time_ms,
                "device_time_ms": exec_result.device_time_ms,
                "copy_bytes_h2d": exec_result.copy_bytes_h2d,
                "copy_bytes_d2h": exec_result.copy_bytes_d2h,
                "metadata": dict(exec_result.metadata),
                "profile": asdict(exec_result.profile) if exec_result.profile else None,
            },
            metrics={},
            work_dir=str(run_res.work_dir) if run_res.work_dir else None,
            error=run_res.error,
        )

    if not run_res.passed or not run_res.tensors:
        return GdnProbeCaseResult(
            case_name=case_name,
            kernel_name="gdn_chunk_h_final_test",
            execution_mode="onboard",
            npu_status="FAIL",
            passed=False,
            shape={
                "T": t,
                "H": QWEN3_8_GDN_H,
                "HG": QWEN3_8_GDN_HG,
                "D": QWEN3_8_GDN_D,
                "chunk": QWEN3_8_GDN_CHUNK_TILE,
                "starts": list(starts),
                "owner_starts": list(owner_starts),
                "state_rows": list(state_rows),
                "pool_rows": pool_rows,
                "resume": resume,
                "g_scale": g_scale,
            },
            precision="FP16_io_FP32_state",
            weight_source="synthetic_random",
            quantization="none_fp16_fp32",
            program_spec=asdict(spec),
            backend_target=asdict(target),
            execution_result={
                "host_time_ms": wall_ms,
                "device_time_ms": None,
                "copy_bytes_h2d": h2d_bytes,
                "copy_bytes_d2h": 0,
                "metadata": {"execution_mode": "onboard", "npu_status": "FAIL"},
            },
            metrics={},
            work_dir=str(run_res.work_dir) if run_res.work_dir else None,
            error=run_res.error or "onboard run failed without tensors",
        )

    oracle_state, oracle_v_new, oracle_final = oracle_chunk_h(
        inputs["k"],
        inputs["w"],
        inputs["u"],
        inputs["g_sum"],
        row_base=inputs["row_base"],
        initial_final_state_vk=init_final_state,
        state_rows=state_rows,
        row_ends=inputs["row_ends"],
        chunk=QWEN3_8_GDN_CHUNK_TILE,
    )

    m_state: GdnComparisonMetrics = evaluate_gdn_metrics(
        run_res.tensors["state"], oracle_state
    )
    m_v_new: GdnComparisonMetrics = evaluate_gdn_metrics(
        run_res.tensors["v_new"], oracle_v_new
    )
    m_final: GdnComparisonMetrics = evaluate_gdn_metrics(
        run_res.tensors["final_state"],
        oracle_final,
        owned_rows=state_rows,
        sentinel_value=FINAL_STATE_UNOWNED_SENTINEL,
    )

    # Also verify nonzero state contrast when resume=True against zero initial state.
    # Note: standard synthetic `logsigmoid(randn)` decays by ~1e-44 per 128-token chunk,
    # so nonzero initial state manifests in entering `state` and chunk-0 `v_new`, while
    # under low decay (`g_scale <= 0.05`) it also shifts exiting `final_state`.
    contrast_ok = True
    delta_state: float | None = None
    delta_v_new: float | None = None
    delta_final_state: float | None = None
    if resume:
        zero_pool = init_final_state.clone()
        for row in state_rows:
            zero_pool[row] = 0.0
        zero_state, zero_v_new, zero_final = oracle_chunk_h(
            inputs["k"],
            inputs["w"],
            inputs["u"],
            inputs["g_sum"],
            row_base=inputs["row_base"],
            initial_final_state_vk=zero_pool,
            state_rows=state_rows,
            row_ends=inputs["row_ends"],
            chunk=QWEN3_8_GDN_CHUNK_TILE,
        )
        delta_state = float(
            (run_res.tensors["state"].double() - zero_state).abs().max().item()
        )
        delta_v_new = float(
            (run_res.tensors["v_new"].double() - zero_v_new).abs().max().item()
        )
        owned_idx = list(state_rows)
        delta_final_state = float(
            (
                run_res.tensors["final_state"][owned_idx].double()
                - zero_final[owned_idx]
            )
            .abs()
            .max()
            .item()
        )
        final_contrast_required = abs(g_scale) <= 0.05
        contrast_ok = (
            delta_state > 1e-4
            and delta_v_new > 1e-4
            and (not final_contrast_required or delta_final_state > 1e-4)
        )

    all_passed = bool(m_state.passed and m_v_new.passed and m_final.passed and contrast_ok)
    exec_result = ExecutionResult(
        outputs={
            "state": run_res.tensors["state"],
            "v_new": run_res.tensors["v_new"],
            "final_state": run_res.tensors["final_state"],
        },
        host_time_ms=wall_ms,
        device_time_ms=None,
        copy_bytes_h2d=h2d_bytes,
        copy_bytes_d2h=d2h_bytes,
        metadata={
            "execution_mode": "onboard",
            "npu_status": "PASS" if all_passed else "FAIL",
            "weight_source": "synthetic_random",
            "precision": "FP16_io_FP32_state",
            "quantization": "none_fp16_fp32",
            "resume": bool(resume),
            "g_scale": g_scale,
            "nonzero_state_contrast_ok": contrast_ok if resume else None,
            "nonzero_state_delta_max": delta_state,
            "nonzero_v_new_delta_max": delta_v_new,
            "nonzero_final_state_delta_max": delta_final_state,
            "work_dir": str(run_res.work_dir) if run_res.work_dir else None,
        },
        profile=ProfileTrace(
            compile_time_ms=None,
            steady_state_ms=None,
            raw_trace_path=str(run_res.work_dir) if run_res.work_dir else None,
        ),
    )

    return GdnProbeCaseResult(
        case_name=case_name,
        kernel_name="gdn_chunk_h_final_test",
        execution_mode="onboard",
        npu_status="PASS" if all_passed else "FAIL",
        passed=all_passed,
        shape={
            "T": t,
            "H": QWEN3_8_GDN_H,
            "HG": QWEN3_8_GDN_HG,
            "D": QWEN3_8_GDN_D,
            "chunk": QWEN3_8_GDN_CHUNK_TILE,
            "starts": list(starts),
            "owner_starts": list(owner_starts),
            "state_rows": list(state_rows),
            "pool_rows": pool_rows,
            "resume": resume,
        },
        precision="FP16_io_FP32_state",
        weight_source="synthetic_random",
        quantization="none_fp16_fp32",
        program_spec=asdict(spec),
        backend_target=asdict(target),
        execution_result={
            "host_time_ms": exec_result.host_time_ms,
            "device_time_ms": exec_result.device_time_ms,
            "copy_bytes_h2d": exec_result.copy_bytes_h2d,
            "copy_bytes_d2h": exec_result.copy_bytes_d2h,
            "metadata": dict(exec_result.metadata),
            "profile": asdict(exec_result.profile) if exec_result.profile else None,
        },
        metrics={
            "state": m_state.to_dict(),
            "v_new": m_v_new.to_dict(),
            "final_state": m_final.to_dict(),
        },
        work_dir=str(run_res.work_dir) if run_res.work_dir else None,
        error=None if all_passed else "numeric validation against independent oracle failed",
    )


def run_chunk_h_packed_reset_probe(
    mode: ProbeMode = "compile_only",
    *,
    t: int = 512,
    starts: Sequence[int] = (0, 256),
    resume: bool = True,
    seed: int = 42,
    device_id: int | None = None,
    deps_dir: str | Path | None = None,
    evidence_dir: str | Path | None = None,
    build_dir: str | Path | None = None,
) -> GdnProbeCaseResult:
    """Probe packed sequence boundary reset (`T=512, starts=(0, 256)`) on chunk_h."""
    return run_chunk_h_probe(
        mode=mode,
        t=t,
        resume=resume,
        seed=seed,
        starts=starts,
        owner_starts=(0,),
        state_rows=(2,),
        pool_rows=4,
        device_id=device_id,
        deps_dir=deps_dir,
        evidence_dir=evidence_dir,
        build_dir=build_dir,
    )


def run_short_conv_probe(
    mode: ProbeMode = "compile_only",
    *,
    t: int = 256,
    c: int = QWEN3_8_GDN_QKV_WIDTH,
    k: int = QWEN3_8_GDN_CONV_K,
    resume: bool = True,
    state_row: int = 2,
    pool_rows: int = 4,
    seed: int = 42,
    device_id: int | None = None,
    deps_dir: str | Path | None = None,
    evidence_dir: str | Path | None = None,
    build_dir: str | Path | None = None,
) -> GdnProbeCaseResult:
    """Run pinned ``short_conv`` + ``short_conv_state`` with nonzero conv history."""
    configure_cpu_threads()
    _validate_short_conv_contract(t, c, k, state_row, pool_rows)
    _require_onboard_visible_device(mode)

    cfg, resolved_deps, resolved_ev = _resolve_deps_and_evidence(
        deps_dir=deps_dir, evidence_dir=evidence_dir
    )
    eff_device = cfg.logical_device_id if device_id is None else device_id
    eff_build = Path(build_dir) if build_dir is not None else (resolved_ev / "gdn" / "build_output")

    inputs = generate_short_conv_inputs(
        t=t,
        c=c,
        k=k,
        seed=seed,
        resume=resume,
        state_row=state_row,
        pool_rows=pool_rows,
    )
    init_conv_state = inputs["conv_state"].clone()

    spec = ProgramSpec(
        program_id=f"p0_gdn_short_conv_t{t}_c{c}_resume{int(resume)}",
        kernel_name="short_conv+short_conv_state",
        dtype="bf16_io_fp32_weight",
        shape_bucket=(t, c, k),
        extra_key=(f"resume={resume}",),
    )
    target = BackendTarget(
        backend_type="ascend950",
        execution_mode="onboard",
        runtime_kind="simpler_tensormap_and_ringbuffer",
        device_id=eff_device,
    )
    case_name = f"short_conv_T{t}_C{c}_resume{int(resume)}"

    with _pypto_lib_env(resolved_deps, eff_build):
        import short_conv  # type: ignore[import-not-found]
        from golden import ScalarSpec, TensorSpec, run  # type: ignore[import-not-found]

        conv_fn = short_conv.build_kernel(t=t, c=c, k=k)
        state_fn = short_conv.build_state_kernel(t=t, c=c, k=k)

        conv_specs = [
            TensorSpec("x_pad", [t + k - 1, c], torch.bfloat16, init_value=lambda: inputs["x_pad"].clone()),
            TensorSpec("w", [k, c], torch.float32, init_value=lambda: inputs["w"].clone()),
            TensorSpec("row_base", [t], torch.int32, init_value=lambda: inputs["row_base"].clone()),
            TensorSpec("y", [t, c], torch.bfloat16),
        ]
        state_specs = [
            TensorSpec("x_pad", [t + k - 1, c], torch.bfloat16, init_value=lambda: inputs["x_pad"].clone()),
            ScalarSpec("state_row", torch.int64, state_row, compile_runtime=True),
            TensorSpec(
                "conv_state",
                [pool_rows, k - 1, c],
                torch.bfloat16,
                init_value=lambda: init_conv_state.clone(),
            ),
        ]

        t0 = time.perf_counter()
        conv_res = run(
            fn=conv_fn,
            specs=conv_specs,
            golden_fn=None,
            compile_only=(mode == "compile_only"),
            return_tensors=(mode == "onboard"),
            config=dict(backend_type="a5", execution_mode=False, device_id=eff_device),
        )
        state_res = run(
            fn=state_fn,
            specs=state_specs,
            golden_fn=None,
            compile_only=(mode == "compile_only"),
            return_tensors=(mode == "onboard"),
            config=dict(backend_type="a5", execution_mode=False, device_id=eff_device),
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0

    if mode == "compile_only":
        passed = bool(conv_res.passed and state_res.passed)
        err = conv_res.error or state_res.error
        return GdnProbeCaseResult(
            case_name=case_name,
            kernel_name="short_conv+short_conv_state",
            execution_mode="compile_only",
            npu_status="NOT_RUN",
            passed=passed,
            shape={"T": t, "C": c, "K": k, "state_row": state_row, "pool_rows": pool_rows, "resume": resume},
            precision="BF16_io_FP32_weight",
            weight_source="synthetic_random",
            quantization="none_bf16_fp32",
            program_spec=asdict(spec),
            backend_target=asdict(target),
            execution_result={
                "host_time_ms": wall_ms,
                "device_time_ms": None,
                "copy_bytes_h2d": 0,
                "copy_bytes_d2h": 0,
                "metadata": {
                    "execution_mode": "compile_only",
                    "npu_status": "NOT_RUN",
                    "conv_work_dir": str(conv_res.work_dir) if conv_res.work_dir else None,
                    "state_work_dir": str(state_res.work_dir) if state_res.work_dir else None,
                },
                "profile": asdict(ProfileTrace(compile_time_ms=wall_ms)),
            },
            metrics={},
            work_dir=str(conv_res.work_dir) if conv_res.work_dir else None,
            error=err,
        )

    if not (conv_res.passed and state_res.passed and conv_res.tensors and state_res.tensors):
        return GdnProbeCaseResult(
            case_name=case_name,
            kernel_name="short_conv+short_conv_state",
            execution_mode="onboard",
            npu_status="FAIL",
            passed=False,
            shape={"T": t, "C": c, "K": k, "state_row": state_row, "pool_rows": pool_rows, "resume": resume},
            precision="BF16_io_FP32_weight",
            weight_source="synthetic_random",
            quantization="none_bf16_fp32",
            program_spec=asdict(spec),
            backend_target=asdict(target),
            execution_result={
                "host_time_ms": wall_ms,
                "device_time_ms": None,
                "copy_bytes_h2d": 0,
                "copy_bytes_d2h": 0,
                "metadata": {"execution_mode": "onboard", "npu_status": "FAIL"},
            },
            metrics={},
            work_dir=str(conv_res.work_dir) if conv_res.work_dir else None,
            error=conv_res.error or state_res.error or "short_conv onboard run failed",
        )

    oracle_y, oracle_pool = oracle_short_conv(
        inputs["x_pad"],
        inputs["w"],
        state_row=state_row,
        conv_state_pool=init_conv_state,
        row_base=inputs["row_base"],
    )

    m_y = evaluate_gdn_metrics(
        conv_res.tensors["y"],
        oracle_y.to(torch.bfloat16),
        ftol=5e-3,
        diff_thd=5e-3,
        pct_thd=0.02,
        bf16_atol=DEFAULT_BF16_ATOL,
        bf16_rtol=DEFAULT_BF16_RTOL,
        bf16_max_error_ratio=DEFAULT_BF16_MAX_ERROR_RATIO,
    )
    m_state = evaluate_gdn_metrics(
        state_res.tensors["conv_state"],
        oracle_pool,
        ftol=0.0,
        diff_thd=1e-6,
        pct_thd=0.0,
        owned_rows=(state_row,),
        sentinel_value=CONV_STATE_UNOWNED_SENTINEL,
    )
    exact_state_match = bool(
        (state_res.tensors["conv_state"][state_row] == oracle_pool[state_row]).all().item()
    )
    contrast_ok = True
    delta_first_tokens: float | None = None
    if resume:
        x_pad_zero_hist = inputs["x_pad"].clone()
        x_pad_zero_hist[: k - 1] = 0
        y_zero_hist, _ = oracle_short_conv(
            x_pad_zero_hist,
            inputs["w"],
            state_row=state_row,
            conv_state_pool=init_conv_state,
            row_base=inputs["row_base"],
        )
        delta_first_tokens = float(
            (conv_res.tensors["y"][: k - 1].double() - y_zero_hist[: k - 1])
            .abs()
            .max()
            .item()
        )
        contrast_ok = delta_first_tokens > 1e-4

    passed = bool(m_y.passed and m_state.passed and exact_state_match and contrast_ok)

    h2d_bytes = (
        _tensor_nbytes(inputs["x_pad"])
        + _tensor_nbytes(inputs["w"])
        + _tensor_nbytes(inputs["row_base"])
        + _tensor_nbytes(inputs["x_pad"])
        + _tensor_nbytes(init_conv_state)
    )
    d2h_bytes = _tensor_nbytes(conv_res.tensors["y"]) + _tensor_nbytes(state_res.tensors["conv_state"])

    return GdnProbeCaseResult(
        case_name=case_name,
        kernel_name="short_conv+short_conv_state",
        execution_mode="onboard",
        npu_status="PASS" if passed else "FAIL",
        passed=passed,
        shape={"T": t, "C": c, "K": k, "state_row": state_row, "pool_rows": pool_rows, "resume": resume},
        precision="BF16_io_FP32_weight",
        weight_source="synthetic_random",
        quantization="none_bf16_fp32",
        program_spec=asdict(spec),
        backend_target=asdict(target),
        execution_result={
            "host_time_ms": wall_ms,
            "device_time_ms": None,
            "copy_bytes_h2d": h2d_bytes,
            "copy_bytes_d2h": d2h_bytes,
            "metadata": {
                "execution_mode": "onboard",
                "npu_status": "PASS" if passed else "FAIL",
                "weight_source": "synthetic_random",
                "precision": "BF16_io_FP32_weight",
                "exact_conv_state_match": exact_state_match,
                "nonzero_history_contrast_ok": contrast_ok if resume else None,
                "nonzero_history_delta_first_tokens": delta_first_tokens,
            },
        },
        metrics={
            "y": m_y.to_dict(),
            "conv_state": m_state.to_dict(),
        },
        work_dir=str(conv_res.work_dir) if conv_res.work_dir else None,
        error=None if passed else "short_conv validation failed",
    )


def probe_a5_compile_gaps(
    *,
    deps_dir: str | Path | None = None,
    evidence_dir: str | Path | None = None,
    build_dir: str | Path | None = None,
    write_artifacts: bool = True,
) -> list[A5CompileGapRecord]:
    """Capture exact A5 compilation gaps in pinned pypto-lib (CPU compile-only)."""
    configure_cpu_threads()
    _, resolved_deps, resolved_ev = _resolve_deps_and_evidence(
        deps_dir=deps_dir, evidence_dir=evidence_dir
    )
    eff_build = Path(build_dir) if build_dir is not None else (resolved_ev / "gdn" / "build_output")

    records: list[A5CompileGapRecord] = []
    gdn_layer_log_lines: list[str] = []

    with _pypto_lib_env(resolved_deps, eff_build) as qwen_gdn_dir:
        import gdn_layer  # type: ignore[import-not-found]
        import in_proj_qkv  # type: ignore[import-not-found]
        import out_proj  # type: ignore[import-not-found]
        from golden import run  # type: ignore[import-not-found]

        # 1. Full GDN layer (blocked on A5 by chunk_o_pipe Direct C2V promotion / pto-isa#612)
        try:
            res = run(
                fn=gdn_layer.build_kernel(rows=1),
                specs=gdn_layer.build_tensor_specs(t=512, resume=True),
                compile_only=True,
                config=dict(backend_type="a5", execution_mode=False, device_id=0),
            )
            if res.passed:
                records.append(
                    A5CompileGapRecord(
                        target_name="gdn_layer(T=512)",
                        source_file="pypto-lib/models/qwen3_8_27b/chunk_o_pipe.py:130",
                        status="PASS",
                        error_type=None,
                        error_message="Unexpectedly passed A5 compile_only",
                        command_hint="python -m gdn_layer -p a5 --seq-len 512 --compile-only",
                    )
                )
            else:
                records.append(
                    A5CompileGapRecord(
                        target_name="gdn_layer(T=512)",
                        source_file="pypto-lib/models/qwen3_8_27b/chunk_o_pipe.py:130",
                        status="BLOCKED",
                        error_type="RunResultError",
                        error_message=res.error or "gdn_layer A5 compile failed",
                        command_hint="python -m gdn_layer -p a5 --seq-len 512 --compile-only",
                    )
                )
        except Exception as exc:
            tb = traceback.format_exc()
            gdn_layer_log_lines.append("=== gdn_layer(T=512) A5 compile_only failure ===")
            gdn_layer_log_lines.append(tb)
            records.append(
                A5CompileGapRecord(
                    target_name="gdn_layer(T=512)",
                    source_file="pypto-lib/models/qwen3_8_27b/chunk_o_pipe.py:130",
                    status="BLOCKED",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    traceback_tail="\n".join(tb.splitlines()[-12:]),
                    command_hint="python -m gdn_layer -p a5 --seq-len 512 --compile-only",
                )
            )

        # 2. BF16 out_proj (blocked on A5 by local_slot_num=1 A2/A3-only cross_core_slot)
        try:
            res = run(
                fn=out_proj.build_kernel(t=512),
                specs=out_proj.build_tensor_specs(t=512),
                compile_only=True,
                config=dict(backend_type="a5", execution_mode=False, device_id=0),
            )
            records.append(
                A5CompileGapRecord(
                    target_name="out_proj(BF16, T=512)",
                    source_file="pypto-lib/models/qwen3_8_27b/out_proj.py:66",
                    status="PASS" if res.passed else "BLOCKED",
                    error_type=None if res.passed else "RunResultError",
                    error_message="PASS" if res.passed else (res.error or "out_proj failed"),
                    command_hint="python -m out_proj -p a5 --seq-len 512 --compile-only",
                )
            )
        except Exception as exc:
            tb = traceback.format_exc()
            gdn_layer_log_lines.append("=== out_proj(BF16, T=512) A5 compile_only failure ===")
            gdn_layer_log_lines.append(tb)
            records.append(
                A5CompileGapRecord(
                    target_name="out_proj(BF16, T=512)",
                    source_file="pypto-lib/models/qwen3_8_27b/out_proj.py:66",
                    status="BLOCKED",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    traceback_tail="\n".join(tb.splitlines()[-10:]),
                    command_hint="python -m out_proj -p a5 --seq-len 512 --compile-only",
                )
            )

        # 3. W8A8 in_proj_qkv (blocked on A5 by local_slot_num=1 A2/A3-only cross_core_slot)
        try:
            res = run(
                fn=in_proj_qkv.build_kernel(t=512),
                specs=in_proj_qkv.build_tensor_specs(t=512),
                compile_only=True,
                config=dict(backend_type="a5", execution_mode=False, device_id=0),
            )
            records.append(
                A5CompileGapRecord(
                    target_name="in_proj_qkv(W8A8, T=512)",
                    source_file="pypto-lib/models/qwen3_8_27b/a8w8_linear.py:104",
                    status="PASS" if res.passed else "BLOCKED",
                    error_type=None if res.passed else "RunResultError",
                    error_message="PASS" if res.passed else (res.error or "in_proj_qkv failed"),
                    command_hint="python -m in_proj_qkv -p a5 --seq-len 512 --compile-only",
                )
            )
        except Exception as exc:
            tb = traceback.format_exc()
            gdn_layer_log_lines.append("=== in_proj_qkv(W8A8, T=512) A5 compile_only failure ===")
            gdn_layer_log_lines.append(tb)
            records.append(
                A5CompileGapRecord(
                    target_name="in_proj_qkv(W8A8, T=512)",
                    source_file="pypto-lib/models/qwen3_8_27b/a8w8_linear.py:104",
                    status="BLOCKED",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    traceback_tail="\n".join(tb.splitlines()[-10:]),
                    command_hint="python -m in_proj_qkv -p a5 --seq-len 512 --compile-only",
                )
            )

        # 4. Document zero PyPTO decode (T=1) kernel implementations in pinned pypto-lib
        decode_files = sorted(p.name for p in qwen_gdn_dir.glob("*decode*.py"))
        records.append(
            A5CompileGapRecord(
                target_name="decode_gdn_kernels(T=1)",
                source_file="pypto-lib/models/qwen3_8_27b/",
                status="BLOCKED" if not decode_files else "PASS",
                error_type="MissingKernelImplementation" if not decode_files else None,
                error_message=(
                    "Zero PyPTO T=1 decode kernel files exist in pinned pypto-lib/models/qwen3_8_27b/ "
                    "(only CPU reference.py::recurrent_delta_rule & recurrent_short_conv)."
                    if not decode_files
                    else f"Found decode kernel files: {decode_files}"
                ),
                command_hint="ls pypto-lib/models/qwen3_8_27b/*decode*.py",
            )
        )

    if write_artifacts:
        gdn_ev = resolved_ev / "gdn"
        gdn_ev.mkdir(parents=True, exist_ok=True)
        (gdn_ev / "a5_compile_gaps.json").write_text(
            json.dumps([r.to_dict() for r in records], indent=2),
            encoding="utf-8",
        )
        if gdn_layer_log_lines:
            (gdn_ev / "a5_gdn_layer_blocker.log").write_text(
                "\n".join(gdn_layer_log_lines) + "\n",
                encoding="utf-8",
            )

    return records


def run_gdn_probe_suite(
    mode: ProbeMode = "compile_only",
    *,
    with_conv: bool = False,
    record_a5_gaps: bool = False,
    device_id: int | None = None,
    deps_dir: str | Path | None = None,
    evidence_dir: str | Path | None = None,
    build_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the complete P0-GDN probe suite (primary chunk_h + optional conv + A5 gaps)."""
    cases: list[GdnProbeCaseResult] = []
    # Primary probe cases:
    # 1. T=128 single chunk, resume=True (nonzero initial state)
    cases.append(
        run_chunk_h_probe(
            mode=mode,
            t=128,
            resume=True,
            device_id=device_id,
            deps_dir=deps_dir,
            evidence_dir=evidence_dir,
            build_dir=build_dir,
        )
    )
    # 2. T=256 multi-chunk recurrence, resume=True (nonzero initial state)
    cases.append(
        run_chunk_h_probe(
            mode=mode,
            t=256,
            resume=True,
            device_id=device_id,
            deps_dir=deps_dir,
            evidence_dir=evidence_dir,
            build_dir=build_dir,
        )
    )
    # 3. T=256 zero-state contrast, resume=False
    cases.append(
        run_chunk_h_probe(
            mode=mode,
            t=256,
            resume=False,
            device_id=device_id,
            deps_dir=deps_dir,
            evidence_dir=evidence_dir,
            build_dir=build_dir,
        )
    )
    # 4. T=256 low-decay multi-chunk recurrence, resume=True (verifies nonzero initial state
    # shifts exiting `final_state` itself across multiple chunks)
    cases.append(
        run_chunk_h_probe(
            mode=mode,
            t=256,
            resume=True,
            g_scale=0.001,
            device_id=device_id,
            deps_dir=deps_dir,
            evidence_dir=evidence_dir,
            build_dir=build_dir,
        )
    )
    # 5. T=512 packed sequence boundary reset, starts=(0, 256), resume=True
    cases.append(
        run_chunk_h_packed_reset_probe(
            mode=mode,
            t=512,
            starts=(0, 256),
            resume=True,
            device_id=device_id,
            deps_dir=deps_dir,
            evidence_dir=evidence_dir,
            build_dir=build_dir,
        )
    )

    if with_conv:
        cases.append(
            run_short_conv_probe(
                mode=mode,
                t=256,
                c=QWEN3_8_GDN_QKV_WIDTH,
                k=QWEN3_8_GDN_CONV_K,
                resume=True,
                device_id=device_id,
                deps_dir=deps_dir,
                evidence_dir=evidence_dir,
                build_dir=build_dir,
            )
        )

    a5_gaps: list[A5CompileGapRecord] = []
    if record_a5_gaps:
        a5_gaps = probe_a5_compile_gaps(
            deps_dir=deps_dir,
            evidence_dir=evidence_dir,
            build_dir=build_dir,
            write_artifacts=True,
        )

    all_cases_passed = all(c.passed for c in cases)
    return {
        "probe_id": "P0-GDN",
        "execution_mode": mode,
        "npu_status": "NOT_RUN" if mode == "compile_only" else ("PASS" if all_cases_passed else "FAIL"),
        "passed": all_cases_passed,
        "weight_source": "synthetic_random",
        "quantization_separation": {
            "chunk_h": "FP16_io_FP32_state (no INT8 quantization)",
            "short_conv": "BF16_io_FP32_weight (no INT8 quantization)",
            "in_proj_qkv_and_z": "W8A8 INT8 (blocked on A5 by local_slot_num)",
            "out_proj": "BF16 (blocked on A5 by local_slot_num)",
        },
        "cases": [c.to_dict() for c in cases],
        "a5_compile_gaps": [g.to_dict() for g in a5_gaps],
    }


__all__ = [
    "A5CompileGapRecord",
    "GdnProbeCaseResult",
    "probe_a5_compile_gaps",
    "run_chunk_h_packed_reset_probe",
    "run_chunk_h_probe",
    "run_gdn_probe_suite",
    "run_short_conv_probe",
]
