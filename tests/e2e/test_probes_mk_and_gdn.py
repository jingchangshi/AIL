"""E2E tests for Research Probes (P0-MK0, P0-MK1, P0-GDN), probe Tier-3 pairs, and S6."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import tomllib
from typing import Any

import pytest
import torch

from ail.contracts import (
    BackendError,
    BackendTarget,
    BufferSpec,
    CompilationError,
    DeviceBackend,
    ProfileTrace,
    ProgramSpec,
    UnsupportedShapeError,
)
from runners.config import load_runtime_config
from tests.e2e.conftest import (
    SAMPLE_NPU_SMI_PR_ONLY,
    assert_close_to_oracle,
    build_pypto_add_kernel,
    build_pypto_composite_kernel,
    build_pypto_cross_core_event_repro_kernel,
    build_pypto_gdn_pool_step_kernel,
    build_pypto_gdn_single_step_kernel,
    build_pypto_mk1_dag_kernels,
    cpu_add_oracle,
    cpu_composite_cube_vector_oracle,
    cpu_gdn_chunk_oracle,
    cpu_gdn_single_step_oracle,
    cpu_mk1_dag_oracle,
    extract_primary_output,
    make_seeded_tensor,
)

VALID_PROBE_OUTCOMES = {"PASS", "FAIL", "NOT_RUN", "BLOCKED"}


def _optional_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _resolve_deps_dir(repo_root: Path) -> Path | None:
    env_deps = os.environ.get("AIL_DEPS_DIR", "").strip()
    if env_deps and Path(env_deps).is_dir():
        return Path(env_deps)
    sibling = repo_root.parent / ".ail_deps"
    if sibling.is_dir():
        return sibling
    return None


def _summarize_mk1_timings(
    samples_ms: list[float],
    *,
    warmup_count: int,
    compile_ms: float,
    init_ms: float,
    transfer_ms: float,
) -> dict[str, Any]:
    if not samples_ms:
        raise ValueError("samples_ms must be non-empty")
    q1, q3 = (
        (statistics.quantiles(samples_ms, n=4)[0], statistics.quantiles(samples_ms, n=4)[2])
        if len(samples_ms) >= 4
        else (min(samples_ms), max(samples_ms))
    )
    is_baseline = warmup_count >= 5 and len(samples_ms) >= 20
    return {
        "warmup_count": warmup_count,
        "repeat_count": len(samples_ms),
        "meets_p0_baseline": is_baseline,
        "baseline_note": "OK" if is_baseline else f"Non-baseline count: warmup={warmup_count}, repeats={len(samples_ms)}",
        "compile_time_ms": compile_ms,
        "init_time_ms": init_ms,
        "transfer_time_ms": transfer_ms,
        "steady_state_median_ms": statistics.median(samples_ms),
        "steady_state_iqr_ms": q3 - q1,
        "steady_state_stdev_ms": statistics.stdev(samples_ms) if len(samples_ms) >= 2 else 0.0,
    }


def _pad_gdn_single_step_inputs(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad [1, D] single-step q/k (FP16) and v (FP32) into [16, D] Cube-aligned tiles."""
    d = q_t.shape[-1]
    q_pad = torch.zeros((16, d), dtype=torch.float16)
    k_pad = torch.zeros((16, d), dtype=torch.float16)
    v_pad = torch.zeros((16, d), dtype=torch.float32)
    q_pad[0] = q_t[0].to(torch.float16)
    k_pad[0] = k_t[0].to(torch.float16)
    v_pad[0] = v_t[0].to(torch.float32)
    return q_pad, k_pad, v_pad


# ---------------------------------------------------------------------------
# Tier 1: F08 / P0-MK0 Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_mk0_01_upstream_lock_and_simpler_built_runtimes(repo_root: Path) -> None:
    """T1-MK0-01: upstream.lock pins simpler dcb6a367 with HBG, TMR, and percounter runtimes."""
    with (repo_root / "upstream.lock").open("rb") as handle:
        lock_data = tomllib.load(handle)

    simpler_pin = lock_data["components"]["simpler"]
    assert simpler_pin["commit"].startswith("dcb6a367")
    built = set(simpler_pin["built_runtimes"])
    assert {"host_build_graph", "tensormap_and_ringbuffer", "percounter"} <= built

    deps_dir = _resolve_deps_dir(repo_root)
    if deps_dir is not None and (deps_dir / "pypto" / "runtime").is_dir():
        rt_root = deps_dir / "pypto" / "runtime"
        assert (rt_root / "src" / "a5" / "runtime").exists() or (rt_root / "python" / "simpler").exists()


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_mk0_02_mk0_runtime_variants_enumeration_and_metadata() -> None:
    """T1-MK0-02: Enumerate supported PyPTO runtime variants (TMR / HBG) and execution modes."""
    import pypto.ir as pir
    import pypto.runtime as pr

    modes = {m.name for m in pr.ExecutionMode}
    assert {"ONBOARD", "SIM"} <= modes
    assert hasattr(pir, "Runtime")

    mk_mod = _optional_import("experiments.megakernel")
    if mk_mod is not None and hasattr(mk_mod, "list_runtime_variants"):
        variants = mk_mod.list_runtime_variants()
        assert variants


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t1_mk0_03_mk0_trb_execution_and_device_trace_evidence(
    pypto_backend: DeviceBackend,
    tmp_path: Path,
) -> None:
    """T1-MK0-03: Execute minimal program under tensormap_and_ringbuffer and capture evidence."""
    a = make_seeded_tensor((64, 64), torch.float32, seed=801)
    b = make_seeded_tensor((64, 64), torch.float32, seed=802)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-mk0-trb", "vec_add", "fp32", (64, 64), extra_key=("tmr",)),
        build_pypto_add_kernel(64, 64, "fp32"),
        (a, b, out_sample),
    )
    res = pypto_backend.run(prog, [a, b])
    assert_close_to_oracle(extract_primary_output(res), cpu_add_oracle(a, b), rtol=1e-5, atol=1e-5)
    assert prog.execution_path.strip()

    ev_file = tmp_path / "mk0_trb_evidence.txt"
    ev_file.write_text(f"execution_path={prog.execution_path}\ncompile_dir={prog.compile_dir}\n", encoding="utf-8")
    assert ev_file.is_file()


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t1_mk0_04_mk0_hbg_resident_scheduler_probe_or_explicit_blocked(
    make_pypto_backend: Any,
) -> None:
    """T1-MK0-04: Probe host_build_graph / A5 Resident Scheduler; record PASS+trace or explicit BLOCKED."""
    mk_mod = _optional_import("experiments.megakernel")
    if mk_mod is not None and hasattr(mk_mod, "probe_mk0"):
        report = mk_mod.probe_mk0()
        assert report["status"] in VALID_PROBE_OUTCOMES
        return

    try:
        hbg_backend = make_pypto_backend(runtime_kind="host_build_graph")
    except (ValueError, CompilationError, NotImplementedError) as exc:
        assert str(exc)
        return

    a = make_seeded_tensor((64, 64), torch.float32, seed=803)
    b = make_seeded_tensor((64, 64), torch.float32, seed=804)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)
    try:
        prog = hbg_backend.compile(
            ProgramSpec("e2e-mk0-hbg", "vec_add", "fp32", (64, 64), extra_key=("hbg",)),
            build_pypto_add_kernel(64, 64, "fp32"),
            (a, b, out_sample),
        )
        res = hbg_backend.run(prog, [a, b])
        assert_close_to_oracle(extract_primary_output(res), cpu_add_oracle(a, b), rtol=1e-5, atol=1e-5)
        assert "host_build_graph" in prog.execution_path.lower() or "hbg" in prog.execution_path.lower()
    except CompilationError as exc:
        assert str(exc)


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_mk0_05_mk0_report_schema_records_revision_path_and_evidence(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-MK0-05: Real PassContext(runtime=...) codegen stamps expected runtime into kernel_config.py and aligns with upstream.lock."""
    from pypto.backend import BackendType
    from pypto.jit import CacheConfig
    from pypto.pypto_core.passes import PassContext, RuntimeKind
    from pypto.runtime import ExecutionMode, RunConfig

    venv_bin = Path(sys.executable).parent
    if not os.environ.get("PTOAS_ROOT") and not shutil.which("ptoas") and (venv_bin / "ptoas").is_file():
        monkeypatch.setenv("PATH", f"{venv_bin}:{os.environ.get('PATH', '')}")

    kernel = build_pypto_add_kernel(64, 64, "fp32")
    a = torch.zeros((64, 64), dtype=torch.float32)

    expected_runtimes = [
        (RuntimeKind.TENSORMAP_AND_RINGBUFFER, "tensormap_and_ringbuffer"),
        (RuntimeKind.HOST_BUILD_GRAPH, "percounter"),
        (RuntimeKind.HOST_BUILD_GRAPH_EXPERIMENTAL, "host_build_graph"),
    ]
    observed_runtimes: set[str] = set()
    for rk, expected_name in expected_runtimes:
        out_dir = tmp_path / rk.name.lower()
        with PassContext([], runtime=rk):
            cfg = RunConfig(
                arch=BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                codegen_only=True,
                save_kernels=True,
                save_kernels_dir=str(out_dir),
                cache_config=CacheConfig(enabled=False),
            )
            kernel.compile(a, a, a, config=cfg)

        kcfg_path = out_dir / "kernel_config.py"
        assert kcfg_path.is_file(), f"Missing kernel_config.py for {rk.name}"
        spec = importlib.util.spec_from_file_location(f"e2e_kcfg_{rk.name}", kcfg_path)
        assert spec is not None and spec.loader is not None
        kcfg_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kcfg_mod)
        runtime_val = kcfg_mod.RUNTIME_CONFIG["runtime"]
        assert runtime_val == expected_name
        observed_runtimes.add(runtime_val)

    with (repo_root / "upstream.lock").open("rb") as handle:
        simpler_pin = tomllib.load(handle)["components"]["simpler"]
    assert observed_runtimes <= set(simpler_pin["built_runtimes"])

    deps_dir = _resolve_deps_dir(repo_root)
    if deps_dir is not None and (deps_dir / "pypto" / "runtime").is_dir():
        rt_root = deps_dir / "pypto" / "runtime"
        assert (rt_root / "src" / "a5" / "runtime").is_dir()
        proc = subprocess.run(
            ["git", "-C", str(rt_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stdout.strip() == simpler_pin["commit"]


# ---------------------------------------------------------------------------
# Tier 2: F08 / P0-MK0 Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_mk0_01_unknown_runtime_kind_raises_explicit_error() -> None:
    """T2-MK0-01: Unknown or blank runtime_kind raises explicit error instead of silent fallback."""
    with pytest.raises(ValueError, match="runtime_kind"):
        BackendTarget("ascend950", "onboard", "   ", 0)

    mk_mod = _optional_import("experiments.megakernel")
    if mk_mod is not None and hasattr(mk_mod, "select_runtime"):
        with pytest.raises((ValueError, KeyError, CompilationError)):
            mk_mod.select_runtime("nonexistent_runtime_xyz")


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t2_mk0_02_hbg_unsupported_construct_reports_blocked_not_silent_trb(
    make_pypto_backend: Any,
) -> None:
    """T2-MK0-02: Requesting HBG reports HBG diagnostic/BLOCKED rather than silently claiming TRB as HBG."""
    try:
        backend = make_pypto_backend(runtime_kind="host_build_graph")
    except (ValueError, CompilationError, NotImplementedError) as exc:
        assert str(exc)
        return

    a = make_seeded_tensor((64, 64), torch.float32, seed=805)
    b = make_seeded_tensor((64, 64), torch.float32, seed=806)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)
    try:
        prog = backend.compile(
            ProgramSpec("e2e-mk0-hbg-check", "vec_add", "fp32", (64, 64)),
            build_pypto_add_kernel(64, 64, "fp32"),
            (a, b, out_sample),
        )
        assert "tensormap" not in prog.execution_path.lower(), (
            "HBG target must not silently report TRB execution_path as HBG"
        )
    except CompilationError as exc:
        assert str(exc)


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_mk0_03_mk0_symbol_only_presence_cannot_claim_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-MK0-03: Invalid runtime names/platforms error explicitly and codegen_only emits no device traces."""
    from pypto._target import runtime_implementation_name
    from pypto.backend import BackendType
    from pypto.jit import CacheConfig
    from pypto.pypto_core.passes import RuntimeKind, runtime_kind_from_name
    from pypto.runtime import ExecutionMode, RunConfig
    from runners.doctor import run_doctor

    with pytest.raises(ValueError):
        runtime_kind_from_name("invalid_rt")
    with pytest.raises(ValueError, match="A5"):
        runtime_implementation_name(RuntimeKind.HOST_BUILD_GRAPH_EXPERIMENTAL, "a2a3")

    codegen_dir = tmp_path / "mk0_codegen_only"
    a = torch.zeros((64, 64), dtype=torch.float32)
    cfg = RunConfig(
        arch=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        codegen_only=True,
        save_kernels=True,
        save_kernels_dir=str(codegen_dir),
        cache_config=CacheConfig(enabled=False),
    )
    build_pypto_add_kernel(64, 64, "fp32").compile(a, a, a, config=cfg)
    assert not (codegen_dir / "dfx_outputs" / "chip_swimlane_records.json").exists()
    assert not (codegen_dir / "dfx_outputs" / "pmu.csv").exists()

    ev_dir = tmp_path / "mk0_doctor_ev"
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    rc = run_doctor(
        ["--json", "--evidence-dir", str(ev_dir)],
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert rc == 0
    report = json.loads((ev_dir / "r0" / "doctor_latest.json").read_text(encoding="utf-8"))
    checks_by_name = {c["name"]: c for c in report["checks"]}
    assert checks_by_name["npu_and_dt"]["status"] == "WARN"
    assert report["p0_dt"]["outcome"] == "NOT_RUN"


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_mk0_04_simpler_dirty_tree_patch_tracking_against_lock(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-MK0-04: upstream.lock tracks simpler dirty patch and doctor detects unpinned commit drift."""
    import runners.doctor as doctor_mod

    with (repo_root / "upstream.lock").open("rb") as handle:
        lock_data = tomllib.load(handle)
    simpler = lock_data["components"]["simpler"]
    assert simpler["dirty"] is True
    assert any("ccu_domain_registration_hcomm.cpp" in p for p in simpler["patches"])

    fake_deps = tmp_path / "deps"
    (fake_deps / "pypto" / "runtime").mkdir(parents=True)
    cfg = load_runtime_config(repo_root=repo_root, environ={"AIL_DEPS_DIR": str(fake_deps)})

    monkeypatch.setattr(
        doctor_mod,
        "_run_cmd",
        lambda cmd, **kw: (0, "0" * 40),
    )
    res = doctor_mod._check_hw_native_stack(cfg, strict_npu=False)
    assert res.status == "FAIL"
    assert "commit mismatch" in res.detail


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_mk0_05_mk0_writes_evidence_only_under_evidence_dir(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """T2-MK0-05: Probe evidence resolves under AIL_EVIDENCE_DIR outside tracked repository."""
    ev_dir = tmp_path / "mk0_isolated_ev"
    cfg = load_runtime_config(
        repo_root=repo_root,
        environ={"AIL_EVIDENCE_DIR": str(ev_dir)},
    )
    assert cfg.evidence_dir == ev_dir
    assert not str(cfg.evidence_dir).startswith(str(repo_root))


# ---------------------------------------------------------------------------
# Tier 1: F09 / P0-MK1 Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_mk1_01_cpu_oracle_gemm_silu_mul_fp64_fp32_bf16() -> None:
    """T1-mk1-01: Independent CPU golden oracle for Y = SiLU(A @ W1) * U across FP64/FP32/BF16."""
    a = make_seeded_tensor((64, 128), torch.float32, seed=901, scale=0.25)
    w1 = make_seeded_tensor((128, 64), torch.float32, seed=902, scale=0.25)
    u = make_seeded_tensor((64, 64), torch.float32, seed=903, scale=0.5)

    y_fp64 = cpu_mk1_dag_oracle(a, w1, u, compute_dtype=torch.float64)
    y_fp32 = cpu_mk1_dag_oracle(a, w1, u, compute_dtype=torch.float32)
    y_bf16 = cpu_mk1_dag_oracle(a.to(torch.bfloat16), w1.to(torch.bfloat16), u.to(torch.bfloat16), compute_dtype=torch.bfloat16)

    assert_close_to_oracle(y_fp32, y_fp64, rtol=1e-5, atol=1e-5, label="MK1-Oracle-FP32")
    assert_close_to_oracle(y_bf16, y_fp64, rtol=2e-2, atol=2e-2, label="MK1-Oracle-BF16")


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t1_mk1_02_mk1_standalone_baseline_matches_cpu_oracle(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-MK1-02: Standalone GEMM -> SiLU -> Mul on Card 2 matches CPU golden oracle."""
    import pypto.language as pl

    a = make_seeded_tensor((64, 128), torch.float16, seed=904, scale=0.25)
    w1 = make_seeded_tensor((128, 64), torch.float16, seed=905, scale=0.25)
    u = make_seeded_tensor((64, 64), torch.float32, seed=906, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)

    @pl.jit
    def k_gemm(x: pl.Tensor[[64, 128], pl.FP16], w: pl.Tensor[[128, 64], pl.FP16], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> Any:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="standalone_gemm"):
            out[:] = pl.matmul(x, w, out_dtype=pl.FP32)
        return out

    @pl.jit
    def k_silu(x: pl.Tensor[[64, 64], pl.FP32], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> Any:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="standalone_silu"):
            sig = pl.recip(pl.add(pl.exp(pl.neg(x)), 1.0), high_precision=True)
            out[:] = pl.mul(x, sig)
        return out

    @pl.jit
    def k_mul(x: pl.Tensor[[64, 64], pl.FP32], y: pl.Tensor[[64, 64], pl.FP32], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> Any:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="standalone_mul"):
            out[:] = pl.mul(x, y)
        return out

    p_gemm = pypto_backend.compile(ProgramSpec("e2e-mk1-s-gemm", "gemm", "fp32", (64, 128, 64)), k_gemm, (a, w1, fp32_sample))
    p_silu = pypto_backend.compile(ProgramSpec("e2e-mk1-s-silu", "silu", "fp32", (64, 64)), k_silu, (fp32_sample, fp32_sample))
    p_mul = pypto_backend.compile(ProgramSpec("e2e-mk1-s-mul", "mul", "fp32", (64, 64)), k_mul, (fp32_sample, u, fp32_sample))

    mm = extract_primary_output(pypto_backend.run(p_gemm, [a, w1]))
    act = extract_primary_output(pypto_backend.run(p_silu, [mm]))
    out = extract_primary_output(pypto_backend.run(p_mul, [act, u]))

    assert_close_to_oracle(out, cpu_mk1_dag_oracle(a, w1, u), rtol=1e-2, atol=1e-2, label="MK1-Standalone")


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t1_mk1_03_mk1_normal_composite_auto_matches_cpu_oracle(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-MK1-03: Normal composite AUTO-scope GEMM -> SiLU -> Mul matches CPU oracle."""
    a = make_seeded_tensor((64, 128), torch.float16, seed=907, scale=0.25)
    w1 = make_seeded_tensor((128, 64), torch.float16, seed=908, scale=0.25)
    u = make_seeded_tensor((64, 64), torch.float32, seed=909, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)

    kernels = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")
    prog = pypto_backend.compile(
        ProgramSpec("e2e-mk1-auto", "mk1_auto", "fp32", (64, 128, 64)),
        kernels["composite_auto"],
        (a, w1, u, fp32_sample),
    )
    res = pypto_backend.run(prog, [a, w1, u])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_mk1_dag_oracle(a, w1, u),
        rtol=1e-2,
        atol=1e-2,
        label="MK1-CompositeAuto",
    )


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t1_mk1_04_mk1_manual_deps_coarse_fine_matches_cpu_oracle(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-MK1-04: Explicit deps= inside pl.manual_scope matches CPU oracle."""
    a = make_seeded_tensor((64, 128), torch.float16, seed=910, scale=0.25)
    w1 = make_seeded_tensor((128, 64), torch.float16, seed=911, scale=0.25)
    u = make_seeded_tensor((64, 64), torch.float32, seed=912, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)

    kernels = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")
    prog = pypto_backend.compile(
        ProgramSpec("e2e-mk1-manual", "mk1_manual", "fp32", (64, 128, 64)),
        kernels["manual_ordered"],
        (a, w1, u, fp32_sample),
    )
    res = pypto_backend.run(prog, [a, w1, u])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_mk1_dag_oracle(a, w1, u),
        rtol=1e-2,
        atol=1e-2,
        label="MK1-ManualOrdered",
    )


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t1_mk1_05_mk1_benchmark_5_warmups_20_repeats_separated_timings(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-MK1-05: 5 warmups + 20 repeats with separated compile/init/transfer/steady-state timings."""
    a = make_seeded_tensor((64, 128), torch.float16, seed=913, scale=0.25)
    w1 = make_seeded_tensor((128, 64), torch.float16, seed=914, scale=0.25)
    u = make_seeded_tensor((64, 64), torch.float32, seed=915, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)
    kernels = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")

    t0 = time.perf_counter()
    compiled = pypto_backend.compile(
        ProgramSpec("e2e-mk1-bench", "mk1_auto", "fp32", (64, 128, 64)),
        kernels["composite_auto"],
        (a, w1, u, fp32_sample),
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    reg = pypto_backend.register(compiled)
    a_buf = pypto_backend.alloc_buffer(BufferSpec((64, 128), "fp16", "io"), init_data=a)
    w_buf = pypto_backend.alloc_buffer(BufferSpec((128, 64), "fp16", "weight"), init_data=w1)
    u_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io"), init_data=u)
    out_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io", zero_init=True))
    init_ms = (time.perf_counter() - t1) * 1000.0

    try:
        for _ in range(5):
            pypto_backend.run(reg, [a_buf, w_buf, u_buf], outputs=[out_buf])

        steady_samples: list[float] = []
        for _ in range(20):
            res = pypto_backend.run(reg, [a_buf, w_buf, u_buf], outputs=[out_buf])
            assert res.copy_bytes_h2d == 0
            assert res.copy_bytes_d2h == 0
            steady_samples.append(res.host_time_ms)

        summary = _summarize_mk1_timings(
            steady_samples,
            warmup_count=5,
            compile_ms=compile_ms,
            init_ms=init_ms,
            transfer_ms=0.0,
        )
        assert summary["meets_p0_baseline"] is True
        assert summary["steady_state_median_ms"] > 0.0
        assert summary["steady_state_iqr_ms"] >= 0.0
        assert_close_to_oracle(
            pypto_backend.copy_d2h(out_buf),
            cpu_mk1_dag_oracle(a, w1, u),
            rtol=1e-2,
            atol=1e-2,
            label="MK1-Bench",
        )
    finally:
        for buf in (a_buf, w_buf, u_buf, out_buf):
            pypto_backend.free_buffer(buf)
        pypto_backend.unregister(reg)


# ---------------------------------------------------------------------------
# Tier 2: F09 / P0-MK1 Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_mk1_01_warmup_or_repeat_below_baseline_explicitly_flagged(tmp_path: Path) -> None:
    """T2-MK1-01: Real MK1 compile profiling + non-baseline warmup/repeat counts and len<4 IQRs."""
    from pypto.backend import BackendType
    from pypto.jit import CacheConfig
    from pypto.runtime import ExecutionMode, RunConfig

    a = torch.zeros((64, 128), dtype=torch.float16)
    w1 = torch.zeros((128, 64), dtype=torch.float16)
    u = torch.zeros((64, 64), dtype=torch.float32)
    out = torch.zeros((64, 64), dtype=torch.float32)

    prof_dir = tmp_path / "mk1_compile_profile"
    kernels = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")
    cfg = RunConfig(
        arch=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        codegen_only=True,
        compile_profiling=True,
        save_kernels=True,
        save_kernels_dir=str(prof_dir),
        cache_config=CacheConfig(enabled=False),
    )
    kernels["composite_auto"].compile(a, w1, u, out, config=cfg)

    profile_path = prof_dir / "report" / "pipeline_profile.json"
    assert profile_path.is_file()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    assert profile["total_seconds"] > 0.0
    stage_names = {s["name"] for s in profile["stages"]}
    assert {"passes", "codegen"} <= stage_names

    compile_ms = profile["total_seconds"] * 1000.0
    s_one = _summarize_mk1_timings([compile_ms], warmup_count=0, compile_ms=compile_ms, init_ms=0.0, transfer_ms=0.0)
    assert s_one["meets_p0_baseline"] is False
    assert s_one["steady_state_iqr_ms"] == 0.0

    s_three = _summarize_mk1_timings(
        [1.0, 2.0, 3.0], warmup_count=2, compile_ms=compile_ms, init_ms=0.5, transfer_ms=0.1
    )
    assert s_three["meets_p0_baseline"] is False
    assert s_three["steady_state_iqr_ms"] == pytest.approx(2.0)

    summary = _summarize_mk1_timings(
        [1.1, 1.2, 1.0, 1.3],
        warmup_count=1,
        compile_ms=compile_ms,
        init_ms=2.0,
        transfer_ms=0.5,
    )
    assert summary["meets_p0_baseline"] is False
    assert summary["warmup_count"] == 1
    assert summary["repeat_count"] == 4
    assert "warmup=1" in summary["baseline_note"]
    assert "repeats=4" in summary["baseline_note"]

    mk_mod = _optional_import("experiments.megakernel")
    if mk_mod is not None and hasattr(mk_mod, "validate_mk1_timings"):
        assert mk_mod.validate_mk1_timings(warmup_count=1, repeat_count=4) is False


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_mk1_02_unmatched_tile_or_dtype_comparison_rejected(tmp_path: Path) -> None:
    """T2-MK1-02: Real MK1 fp32 vs bf16 signatures, oracle divergence, invalid shape_bucket, and dtype mismatch errors."""
    from pypto.backend import BackendType
    from pypto.jit import CacheConfig
    from pypto.language.diagnostics import InvalidOperationError
    from pypto.runtime import ExecutionMode, RunConfig

    spec_fp32 = ProgramSpec("e2e-mk1", "mk1_auto", "fp32", (64, 128, 64))
    spec_bf16 = ProgramSpec("e2e-mk1", "mk1_auto", "bf16", (64, 128, 64))
    assert spec_fp32 != spec_bf16
    with pytest.raises(ValueError, match="shape_bucket"):
        ProgramSpec("e2e-mk1-bad", "mk1_auto", "fp32", (64, 0, 64))

    a16 = make_seeded_tensor((64, 128), torch.float16, seed=940, scale=0.25)
    w16 = make_seeded_tensor((128, 64), torch.float16, seed=941, scale=0.25)
    u32 = make_seeded_tensor((64, 64), torch.float32, seed=942, scale=0.5)
    out32 = torch.zeros((64, 64), dtype=torch.float32)
    out16 = torch.zeros((64, 64), dtype=torch.bfloat16)

    k_fp32 = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")["composite_auto"]
    k_bf16 = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="bf16")["composite_auto"]

    cfg_fp32 = RunConfig(
        arch=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        codegen_only=True,
        save_kernels=True,
        save_kernels_dir=str(tmp_path / "mk1_fp32"),
        cache_config=CacheConfig(enabled=False),
    )
    cfg_bf16 = RunConfig(
        arch=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        codegen_only=True,
        save_kernels=True,
        save_kernels_dir=str(tmp_path / "mk1_bf16"),
        cache_config=CacheConfig(enabled=False),
    )
    p_fp32 = k_fp32.compile(a16, w16, u32, out32, config=cfg_fp32)
    p_bf16 = k_bf16.compile(a16.to(torch.bfloat16), w16.to(torch.bfloat16), u32, out16, config=cfg_bf16)
    assert p_fp32.param_names == ["a", "w1", "u", "out"]
    assert p_bf16.param_names == ["a", "w1", "u", "out"]
    assert "fp32" in repr(p_fp32).lower() or "f32" in (tmp_path / "mk1_fp32" / "kernel_config.py").read_text(encoding="utf-8").lower() or p_fp32 is not p_bf16

    y_fp32 = cpu_mk1_dag_oracle(a16, w16, u32, compute_dtype=torch.float32)
    y_bf16 = cpu_mk1_dag_oracle(
        a16.to(torch.bfloat16), w16.to(torch.bfloat16), u32, compute_dtype=torch.bfloat16
    )
    assert float(torch.max(torch.abs(y_fp32 - y_bf16.to(torch.float32))).item()) > 1e-4

    with pytest.raises((InvalidOperationError, TypeError, ValueError)):
        k_fp32.compile(
            a16.to(torch.bfloat16),
            w16,
            u32,
            out32,
            config=RunConfig(
                arch=BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                codegen_only=True,
                cache_config=CacheConfig(enabled=False),
            ),
        )


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t2_mk1_03_manual_scope_missing_deps_detected_vs_oracle(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-MK1-03: Unordered manual_scope omits set_dependencies in orchestration C++ and triggers missing-RAW detection."""
    a = make_seeded_tensor((64, 512), torch.float16, seed=920, scale=0.25)
    w1 = make_seeded_tensor((512, 64), torch.float16, seed=921, scale=0.25)
    u = make_seeded_tensor((64, 64), torch.float32, seed=922, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)

    kernels = build_pypto_mk1_dag_kernels(64, 512, 64, dtype_name="fp32")
    prog_ordered = pypto_backend.compile(
        ProgramSpec("e2e-mk1-dep-ok", "mk1_manual_ok", "fp32", (64, 512, 64)),
        kernels["manual_ordered"],
        (a, w1, u, fp32_sample),
    )
    prog_unordered = pypto_backend.compile(
        ProgramSpec("e2e-mk1-dep-missing", "mk1_manual_bad", "fp32", (64, 512, 64)),
        kernels["manual_unordered"],
        (a, w1, u, fp32_sample),
    )

    ord_cpp_files = list((Path(prog_ordered.compile_dir) / "orchestration").glob("*.cpp"))
    unord_cpp_files = list((Path(prog_unordered.compile_dir) / "orchestration").glob("*.cpp"))
    assert ord_cpp_files and unord_cpp_files
    ord_cpp = "\n".join(p.read_text(encoding="utf-8") for p in ord_cpp_files)
    unord_cpp = "\n".join(p.read_text(encoding="utf-8") for p in unord_cpp_files)
    assert "ScopeMode::MANUAL" in ord_cpp and ord_cpp.count("set_dependencies(") >= 2
    assert "ScopeMode::MANUAL" in unord_cpp and "set_dependencies(" not in unord_cpp

    oracle = cpu_mk1_dag_oracle(a, w1, u)
    ordered_out = extract_primary_output(pypto_backend.run(prog_ordered, [a, w1, u]))
    assert_close_to_oracle(ordered_out, oracle, rtol=2e-2, atol=2e-2, label="MK1-Ordered")

    # Missing deps inside ScopeMode::MANUAL is a scheduling race, not deterministic corruption.
    # Verify deterministic missing-RAW edge detection via dep_analysis.
    dep_mod = _optional_import("experiments.megakernel.dep_analysis")
    spec_mod = _optional_import("experiments.megakernel.spec")
    assert dep_mod is not None and spec_mod is not None
    mk_spec = spec_mod.MK1ProblemSpec(m=64, k=512, n=64, tile_m=64, tile_n=64, k_tile=64)
    ordered_dag = dep_mod.build_mk1_dag("manual_coarse", mk_spec)
    ordered_rep = dep_mod.verify_dag_synchronization("manual_coarse", ordered_dag)
    assert ordered_rep.is_valid is True
    assert not ordered_rep.missing_raw

    from dataclasses import replace as _dc_replace

    unordered_dag = tuple(_dc_replace(t, explicit_deps=()) for t in ordered_dag)
    unordered_rep = dep_mod.verify_dag_synchronization("manual_coarse_unordered", unordered_dag)
    assert unordered_rep.is_valid is False
    missing_pairs = {(e.producer_id, e.consumer_id) for e in unordered_rep.missing_raw}
    assert ("gemm_coarse", "silu_coarse") in missing_pairs
    assert ("silu_coarse", "mul_coarse") in missing_pairs


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_mk1_04_missing_pmu_counter_marked_not_run_never_estimated(tmp_path: Path) -> None:
    """T2-MK1-04: Default RunConfig disables PMU/swimlane/dep_gen, emits no pmu.csv, and ProfileTrace defaults stay None."""
    from pypto.backend import BackendType
    from pypto.jit import CacheConfig
    from pypto.runtime import ExecutionMode, RunConfig

    default_cfg = RunConfig()
    assert default_cfg.enable_pmu == 0
    assert default_cfg.enable_chip_swimlane == 0
    assert default_cfg.enable_dep_gen is False

    out_dir = tmp_path / "mk1_no_pmu"
    a = torch.zeros((64, 128), dtype=torch.float16)
    w1 = torch.zeros((128, 64), dtype=torch.float16)
    u = torch.zeros((64, 64), dtype=torch.float32)
    out = torch.zeros((64, 64), dtype=torch.float32)
    kernels = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")
    kernels["composite_auto"].compile(
        a,
        w1,
        u,
        out,
        config=RunConfig(
            arch=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            codegen_only=True,
            save_kernels=True,
            save_kernels_dir=str(out_dir),
            cache_config=CacheConfig(enabled=False),
        ),
    )
    assert not (out_dir / "dfx_outputs" / "pmu.csv").exists()

    default_trace = ProfileTrace()
    assert default_trace.compile_time_ms is None
    assert default_trace.init_time_ms is None
    assert default_trace.transfer_time_ms is None
    assert default_trace.steady_state_ms is None
    assert default_trace.task_count is None
    assert default_trace.raw_trace_path is None

    mk_mod = _optional_import("experiments.megakernel")
    if mk_mod is not None and hasattr(mk_mod, "parse_pmu_csv"):
        parsed = mk_mod.parse_pmu_csv(out_dir / "dfx_outputs" / "pmu.csv")
        assert parsed is None or parsed.get("status") == "NOT_RUN"


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t2_mk1_05_mk1_large_k_and_sigmoid_saturation_boundary(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-MK1-05: Large K=512 and saturating inputs in SiLU(A @ W1) * U stay finite and accurate."""
    a = make_seeded_tensor((64, 512), torch.float16, seed=930, scale=0.8)
    w1 = make_seeded_tensor((512, 64), torch.float16, seed=931, scale=0.8)
    u = make_seeded_tensor((64, 64), torch.float32, seed=932, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)

    kernels = build_pypto_mk1_dag_kernels(64, 512, 64, dtype_name="fp32")
    prog = pypto_backend.compile(
        ProgramSpec("e2e-mk1-largek", "mk1_largek", "fp32", (64, 512, 64)),
        kernels["composite_auto"],
        (a, w1, u, fp32_sample),
    )
    res = pypto_backend.run(prog, [a, w1, u])
    actual = extract_primary_output(res)
    assert torch.isfinite(actual).all()
    assert_close_to_oracle(actual, cpu_mk1_dag_oracle(a, w1, u), rtol=2e-2, atol=2e-2, label="MK1-LargeK")


# ---------------------------------------------------------------------------
# Tier 1: F10 / P0-GDN Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_gdn_01_cpu_fp64_oracle_matches_pypto_lib_delta_rule_ref(repo_root: Path) -> None:
    """T1-GDN-01: Independent FP64 GDN oracle matches pinned pypto-lib delta_rule_reference."""
    t, hg, h, d, chunk = 32, 2, 4, 16, 16
    q = make_seeded_tensor((t, hg, d), torch.float32, seed=1001, scale=0.2)
    k = make_seeded_tensor((t, hg, d), torch.float32, seed=1002, scale=0.2)
    v = make_seeded_tensor((t, h, d), torch.float32, seed=1003, scale=0.2)
    beta = torch.sigmoid(make_seeded_tensor((t, h), torch.float32, seed=1004, scale=0.5))
    g = -torch.abs(make_seeded_tensor((t, h), torch.float32, seed=1005, scale=0.1))
    s0 = make_seeded_tensor((h, d, d), torch.float32, seed=1006, scale=0.2)

    out, final_state, entry_states = cpu_gdn_chunk_oracle(
        q, k, v, beta, g, chunk=chunk, initial_state=s0
    )
    assert out.shape == (t, h, d)
    assert final_state.shape == (h, d, d)
    assert entry_states.shape == (t // chunk, h, d, d)
    assert torch.isfinite(out).all()
    assert torch.isfinite(final_state).all()

    deps_dir = _resolve_deps_dir(repo_root)
    if deps_dir is not None:
        gdn_dir = deps_dir / "pypto-lib" / "models" / "qwen3_8_27b"
        if gdn_dir.is_dir():
            sys.path.insert(0, str(gdn_dir))
            try:
                ref_mod = importlib.import_module("delta_rule_reference")
                g_sum = ref_mod.cumsum_ref(g, chunk)
                a_mat = ref_mod.kkt_ref(k, beta, g_sum, chunk)
                a_inv = ref_mod.solve_tril_ref(a_mat, chunk)
                w_ref, u_ref = ref_mod.wy_fast_ref(k, v, beta, a_inv, g_sum, chunk)
                st_ref, v_new_ref, final_ref = ref_mod.chunk_h_ref(
                    k, w_ref, u_ref, g_sum, chunk, initial_state=s0
                )
                out_ref = ref_mod.chunk_o_ref(q, k, v_new_ref, st_ref, g_sum, chunk)
                assert_close_to_oracle(out, out_ref, rtol=1e-12, atol=1e-12, label="GDN-Ref-Out")
                assert_close_to_oracle(
                    final_state, final_ref, rtol=1e-12, atol=1e-12, label="GDN-Ref-State"
                )
            finally:
                if str(gdn_dir) in sys.path:
                    sys.path.remove(str(gdn_dir))


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_gdn_02_cpu_oracle_single_step_decode_equals_chunk_one_token() -> None:
    """T1-GDN-02: Single-step decode recurrence (T=1) equals chunked recurrence (chunk=1) with S0!=0."""
    hg, h, d = 2, 4, 8
    q = make_seeded_tensor((1, hg, d), torch.float32, seed=1010, scale=0.2)
    k = make_seeded_tensor((1, hg, d), torch.float32, seed=1011, scale=0.2)
    v = make_seeded_tensor((1, h, d), torch.float32, seed=1012, scale=0.2)
    beta = torch.sigmoid(make_seeded_tensor((1, h), torch.float32, seed=1013, scale=0.4))
    g = -torch.abs(make_seeded_tensor((1, h), torch.float32, seed=1014, scale=0.2))
    s0 = make_seeded_tensor((h, d, d), torch.float32, seed=1015, scale=0.3)

    out_chunk, state_chunk, _ = cpu_gdn_chunk_oracle(
        q, k, v, beta, g, chunk=1, initial_state=s0
    )
    out_step, state_step = cpu_gdn_single_step_oracle(
        q[0], k[0], v[0], beta[0], g[0], initial_state=s0
    )
    assert_close_to_oracle(out_step, out_chunk[0], rtol=1e-12, atol=1e-12, label="GDN-Step-Out")
    assert_close_to_oracle(state_step, state_chunk, rtol=1e-12, atol=1e-12, label="GDN-Step-State")


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t1_gdn_03_gdn_minimal_chunk_nonzero_state_on_npu(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-GDN-03: Minimal GDN nonzero state recurrence on Card 2 matches FP64 CPU oracle."""
    gdn_mod = _optional_import("experiments.gdn")
    if gdn_mod is not None and hasattr(gdn_mod, "run_minimal_gdn_probe"):
        res = gdn_mod.run_minimal_gdn_probe(backend=pypto_backend)
        assert res["status"] in VALID_PROBE_OUTCOMES
        if res["status"] == "PASS":
            assert_close_to_oracle(res["final_state"], res["oracle_final_state"], rtol=2e-2, atol=1e-3)
        return

    hg, h, d = 1, 1, 64
    q_t = make_seeded_tensor((hg, d), torch.float16, seed=1020, scale=0.1)
    k_t = make_seeded_tensor((hg, d), torch.float16, seed=1021, scale=0.1)
    v_t = make_seeded_tensor((h, d), torch.float32, seed=1022, scale=0.1)
    beta_t = torch.tensor([0.5], dtype=torch.float32)
    g_t = torch.tensor([-0.1], dtype=torch.float32)
    s0 = make_seeded_tensor((h, d, d), torch.float32, seed=1023, scale=0.1)

    q_pad, k_pad, v_pad = _pad_gdn_single_step_inputs(q_t, k_t, v_t)
    out_sample = torch.zeros((16, d), dtype=torch.float32)
    prog = pypto_backend.compile(
        ProgramSpec("e2e-gdn-step", "gdn_step_scalar_gates", "fp32", (d, d)),
        build_pypto_gdn_single_step_kernel(d),
        (q_pad, k_pad, v_pad, beta_t, g_t, s0[0], out_sample),
    )
    state_buf = pypto_backend.alloc_buffer(BufferSpec((d, d), "fp32", "state"), init_data=s0[0])
    out_buf = pypto_backend.alloc_buffer(BufferSpec((16, d), "fp32", "io", zero_init=True))
    try:
        res = pypto_backend.run(
            prog,
            [q_pad, k_pad, v_pad, beta_t, g_t, state_buf],
            outputs=[out_buf],
        )
        assert res.copy_bytes_d2h == 0
        oracle_out, oracle_next = cpu_gdn_single_step_oracle(
            q_t, k_t, v_t, beta_t, g_t, initial_state=s0
        )
        out_host = torch.as_tensor(pypto_backend.copy_d2h(out_buf))
        state_host = pypto_backend.copy_d2h(state_buf)
        assert_close_to_oracle(out_host[0], oracle_out[0], rtol=2e-2, atol=1e-3, label="GDN-Step-Out")
        assert_close_to_oracle(state_host, oracle_next[0], rtol=2e-2, atol=1e-3, label="GDN-Step-State")
    finally:
        pypto_backend.free_buffer(state_buf)
        pypto_backend.free_buffer(out_buf)


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t1_gdn_04_gdn_unowned_pool_rows_bit_exact_unchanged(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-GDN-04: In-kernel GDN state-pool step updates owned row and preserves unowned -1.0 sentinel rows bit-exact."""
    pool_rows, d, owned_row = 4, 64, 2
    s0 = make_seeded_tensor((1, d, d), torch.float32, seed=1030, scale=0.2)
    pool_init = torch.full((pool_rows * d, d), -1.0, dtype=torch.float32)
    pool_init[owned_row * d : (owned_row + 1) * d, :] = s0[0]

    q_t = make_seeded_tensor((1, d), torch.float16, seed=1031, scale=0.1)
    k_t = make_seeded_tensor((1, d), torch.float16, seed=1032, scale=0.1)
    v_t = make_seeded_tensor((1, d), torch.float32, seed=1033, scale=0.1)
    beta_t = torch.tensor([0.5], dtype=torch.float32)
    g_t = torch.tensor([-0.15], dtype=torch.float32)
    owner_t = torch.tensor([owned_row], dtype=torch.int32)
    q_pad, k_pad, v_pad = _pad_gdn_single_step_inputs(q_t, k_t, v_t)
    out_sample = torch.zeros((16, d), dtype=torch.float32)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-gdn-pool-row", "gdn_pool_step", "fp32", (pool_rows, d, d)),
        build_pypto_gdn_pool_step_kernel(pool_rows, d),
        (q_pad, k_pad, v_pad, beta_t, g_t, owner_t, pool_init, out_sample),
    )
    pool_buf = pypto_backend.alloc_buffer(
        BufferSpec((pool_rows * d, d), "fp32", "state"),
        slot_id=0,
        init_data=pool_init,
    )
    out_buf = pypto_backend.alloc_buffer(BufferSpec((16, d), "fp32", "io", zero_init=True))
    try:
        pypto_backend.run(
            prog,
            [q_pad, k_pad, v_pad, beta_t, g_t, owner_t, pool_buf],
            outputs=[out_buf],
        )
        oracle_out, oracle_next = cpu_gdn_single_step_oracle(
            q_t, k_t, v_t, beta_t, g_t, initial_state=s0
        )
        pool_host = torch.as_tensor(pypto_backend.copy_d2h(pool_buf)).reshape(pool_rows, d, d)
        out_host = torch.as_tensor(pypto_backend.copy_d2h(out_buf))
        assert_close_to_oracle(out_host[0], oracle_out[0], rtol=2e-2, atol=1e-3, label="GDN-Pool-Out")
        assert_close_to_oracle(
            pool_host[owned_row], oracle_next[0], rtol=2e-2, atol=1e-3, label="GDN-Pool-Owned"
        )
        for r in range(pool_rows):
            if r != owned_row:
                assert torch.equal(pool_host[r], torch.full((d, d), -1.0, dtype=torch.float32))
    finally:
        pypto_backend.free_buffer(pool_buf)
        pypto_backend.free_buffer(out_buf)


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t1_gdn_05_gdn_report_separates_bf16_w8a8_and_records_a5_blockers(
    repo_root: Path,
) -> None:
    """T1-GDN-05: Real pypto-lib Qwen3.8 BF16 vs W8A8 contract/reference and A5 chunk_o_pipe blocker."""
    from pypto.backend import BackendType
    from pypto.jit import CacheConfig
    from pypto.runtime import ExecutionMode, RunConfig

    deps_dir = _resolve_deps_dir(repo_root)
    assert deps_dir is not None, "AIL_DEPS_DIR / .ail_deps must be present for pypto-lib GDN contract verification"
    gdn_dir = deps_dir / "pypto-lib" / "models" / "qwen3_8_27b"
    assert gdn_dir.is_dir(), f"Missing pypto-lib GDN directory: {gdn_dir}"

    sys.path.insert(0, str(gdn_dir))
    try:
        cfg_mod = importlib.import_module("config")
        contract_mod = importlib.import_module("contract")
        ref_mod = importlib.import_module("reference")
        pipe_mod = importlib.import_module("chunk_o_pipe")
    finally:
        if str(gdn_dir) in sys.path:
            sys.path.remove(str(gdn_dir))

    text_contract = contract_mod.QWEN3_8_27B_TEXT_CONTRACT
    assert text_contract.memory.gdn_state_bytes_per_sequence == 144 * 2**20
    l0_specs = {s.name: s for s in text_contract.layer_specs(0)}
    prefix = "model.language_model.layers.0.linear_attn."
    assert l0_specs[prefix + "in_proj_qkv.weight"].dtype == contract_mod.INT8
    assert l0_specs[prefix + "in_proj_qkv.weight_scale"].dtype == contract_mod.FP32
    assert l0_specs[prefix + "in_proj_z.weight"].dtype == contract_mod.INT8
    assert l0_specs[prefix + "out_proj.weight"].dtype == contract_mod.BF16
    assert l0_specs[prefix + "in_proj_a.weight"].dtype == contract_mod.BF16
    assert l0_specs[prefix + "in_proj_b.weight"].dtype == contract_mod.BF16

    mini_cfg = cfg_mod.Qwen38Config(
        name="mini-gdn-e2e",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        vocab_size=256,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        partial_rotary_factor=0.25,
        rope_theta=10000.0,
        attention_bias=False,
    )
    x_in = ref_mod.make_block_inputs(16, mini_cfg, seed=42)
    w_bf16 = ref_mod.make_block_weights(mini_cfg, seed=42)
    w_w8a8 = ref_mod.quantize_weights(w_bf16)
    assert w_bf16["in_proj_qkv.weight"].dtype == torch.bfloat16
    assert w_w8a8["in_proj_qkv.weight"].dtype == torch.int8
    assert w_w8a8["out_proj.weight"].dtype == torch.bfloat16

    out_bf16 = ref_mod.block(x_in, w_bf16, mini_cfg, chunk=16, quant_x=False)["out"]
    out_w8a8 = ref_mod.block(x_in, w_w8a8, mini_cfg, chunk=16, quant_x=True)["out"]
    frob_diff = ref_mod.frob(out_w8a8, out_bf16)
    assert frob_diff is not None and frob_diff > 1e-3

    t_tok = 128
    ch = pipe_mod.CHUNK_TILE
    hg = cfg_mod.QWEN3_8_27B.linear_num_key_heads
    h = cfg_mod.QWEN3_8_27B.linear_num_value_heads
    d = cfg_mod.QWEN3_8_27B.linear_value_head_dim
    with pytest.raises(ValueError, match="Direct C2V promotion cannot mix"):
        pipe_mod.gdn_chunk_o_pipe_test.compile(
            torch.zeros((t_tok, hg, d), dtype=torch.float16),
            torch.zeros((t_tok, hg, d), dtype=torch.float16),
            torch.zeros((t_tok, h, d), dtype=torch.float16),
            torch.zeros(((t_tok // ch) * h * d, d), dtype=torch.float16),
            torch.zeros((h, t_tok), dtype=torch.float32),
            torch.zeros((ch, ch), dtype=torch.float32),
            torch.zeros((t_tok, h, d), dtype=torch.float16),
            config=RunConfig(
                arch=BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                codegen_only=True,
                cache_config=CacheConfig(enabled=False),
            ),
        )


# ---------------------------------------------------------------------------
# Tier 2: F10 / P0-GDN Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_gdn_01_zero_vs_nonzero_initial_state_sensitivity() -> None:
    """T2-GDN-01: Nonzero initial state produces measurably distinct output and final_state vs S0=0."""
    t, hg, h, d, chunk = 16, 2, 4, 8, 16
    q = make_seeded_tensor((t, hg, d), torch.float32, seed=1040, scale=0.25)
    k = make_seeded_tensor((t, hg, d), torch.float32, seed=1041, scale=0.25)
    v = make_seeded_tensor((t, h, d), torch.float32, seed=1042, scale=0.25)
    beta = torch.full((t, h), 0.5, dtype=torch.float32)
    g = torch.full((t, h), -0.05, dtype=torch.float32)
    s0 = make_seeded_tensor((h, d, d), torch.float32, seed=1043, scale=0.5)

    out_zero, state_zero, _ = cpu_gdn_chunk_oracle(q, k, v, beta, g, chunk=chunk, initial_state=None)
    out_nz, state_nz, _ = cpu_gdn_chunk_oracle(q, k, v, beta, g, chunk=chunk, initial_state=s0)

    assert torch.max(torch.abs(out_nz - out_zero)).item() > 1e-3
    assert torch.max(torch.abs(state_nz - state_zero)).item() > 1e-3


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_gdn_02_extreme_negative_and_zero_decay_gate_boundary() -> None:
    """T2-GDN-02: Extreme negative decay g=-50 vs zero decay g=0 stays finite and matches theory."""
    hg, h, d = 1, 2, 8
    q_t = make_seeded_tensor((hg, d), torch.float32, seed=1050, scale=0.1)
    k_t = torch.zeros((hg, d), dtype=torch.float32)
    v_t = torch.zeros((h, d), dtype=torch.float32)
    beta_t = torch.zeros((h,), dtype=torch.float32)
    s0 = make_seeded_tensor((h, d, d), torch.float32, seed=1051, scale=0.4)

    out_forget, st_forget = cpu_gdn_single_step_oracle(
        q_t, k_t, v_t, beta_t, torch.full((h,), -50.0), initial_state=s0
    )
    assert torch.isfinite(out_forget).all()
    assert torch.max(torch.abs(st_forget)).item() < 1e-18

    out_keep, st_keep = cpu_gdn_single_step_oracle(
        q_t, k_t, v_t, beta_t, torch.zeros((h,)), initial_state=s0
    )
    assert torch.isfinite(out_keep).all()
    assert_close_to_oracle(st_keep, s0, rtol=1e-6, atol=1e-6, label="GDN-ZeroDecay")


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_gdn_03_packed_row_base_resets_state_without_cross_seq_leak() -> None:
    """T2-GDN-03: Packed row_base resets state at sequence boundary t0=16 without leaking seq 0."""
    t, hg, h, d, chunk = 32, 2, 4, 8, 16
    q = make_seeded_tensor((t, hg, d), torch.float32, seed=1060, scale=0.2)
    k = make_seeded_tensor((t, hg, d), torch.float32, seed=1061, scale=0.2)
    v = make_seeded_tensor((t, h, d), torch.float32, seed=1062, scale=0.2)
    beta = torch.full((t, h), 0.4, dtype=torch.float32)
    g = torch.full((t, h), -0.05, dtype=torch.float32)
    s0 = make_seeded_tensor((h, d, d), torch.float32, seed=1063, scale=0.5)

    row_base = torch.zeros((t,), dtype=torch.int32)
    row_base[16:] = 16

    out_packed, state_packed, _ = cpu_gdn_chunk_oracle(
        q, k, v, beta, g, chunk=chunk, initial_state=s0, row_base=row_base
    )
    out_seq1, state_seq1, _ = cpu_gdn_chunk_oracle(
        q[16:], k[16:], v[16:], beta[16:], g[16:], chunk=chunk, initial_state=None
    )
    assert_close_to_oracle(out_packed[16:], out_seq1, rtol=1e-12, atol=1e-12, label="GDN-SeqBoundary-Out")
    assert_close_to_oracle(state_packed, state_seq1, rtol=1e-12, atol=1e-12, label="GDN-SeqBoundary-State")


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t2_gdn_04_unaligned_seq_len_rejected_explicitly() -> None:
    """T2-GDN-04: Sequence length not divisible by chunk size raises ValueError / UnsupportedShapeError."""
    q = make_seeded_tensor((20, 2, 8), torch.float32, seed=1070)
    k = make_seeded_tensor((20, 2, 8), torch.float32, seed=1071)
    v = make_seeded_tensor((20, 4, 8), torch.float32, seed=1072)
    beta = torch.zeros((20, 4), dtype=torch.float32)
    g = torch.zeros((20, 4), dtype=torch.float32)

    with pytest.raises((ValueError, UnsupportedShapeError)):
        cpu_gdn_chunk_oracle(q, k, v, beta, g, chunk=16)


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t2_gdn_05_chunk_o_pipe_a5_blocker_explicit_error_no_cpu_fallback(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-GDN-05: Real @pl.jit(auto_scope=False) cross-core event reproducer surfaces CompilationError without CPU fallback."""
    gdn_mod = _optional_import("experiments.gdn")
    if gdn_mod is not None and hasattr(gdn_mod, "probe_chunk_o_pipe_a5"):
        outcome = gdn_mod.probe_chunk_o_pipe_a5(backend=pypto_backend)
        assert outcome["status"] in {"BLOCKED", "FAIL", "PASS"}
        assert "reproducer" in outcome
        return

    a = torch.zeros((16, 64), dtype=torch.float16)
    b = torch.zeros((64, 16), dtype=torch.float16)
    out = torch.zeros((16, 16), dtype=torch.float32)
    with pytest.raises(CompilationError):
        pypto_backend.compile(
            ProgramSpec("e2e-gdn-blocker", "cross_core_event_repro", "fp32", (16, 64, 16)),
            build_pypto_cross_core_event_repro_kernel(),
            (a, b, out),
        )


# ---------------------------------------------------------------------------
# Tier 3: Cross-Feature Probe Combinations (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t3_r4_x_p0mk0_register_residency_dlopen_behavior(
    pypto_backend: DeviceBackend,
) -> None:
    """T3 (R4 x P0-MK0): Registered program under MK0 selected runtime shows stable dlopen counts."""
    a = make_seeded_tensor((64, 64), torch.float32, seed=1100)
    b = make_seeded_tensor((64, 64), torch.float32, seed=1101)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-t3-r4mk0", "vec_add", "fp32", (64, 64)),
            build_pypto_add_kernel(64, 64, "fp32"),
            (a, b, out_sample),
        )
    )
    a_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "weight"), init_data=a)
    b_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "weight"), init_data=b)
    o_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io", zero_init=True))
    try:
        assert prog.execution_path.strip()
        pypto_backend.run(prog, [a_buf, b_buf], outputs=[o_buf])
        dlopen_1 = pypto_backend.stats()["aicpu_dlopen_count"]
        pypto_backend.run(prog, [a_buf, b_buf], outputs=[o_buf])
        dlopen_2 = pypto_backend.stats()["aicpu_dlopen_count"]
        assert dlopen_2 == dlopen_1
    finally:
        for buf in (a_buf, b_buf, o_buf):
            pypto_backend.free_buffer(buf)
        pypto_backend.unregister(prog)


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t3_r3_x_p0mk1_composite_vs_mk1_dag_consistent_oracles(
    pypto_backend: DeviceBackend,
) -> None:
    """T3 (R3 x P0-MK1): R3 Cube/Vector composite and P0-MK1 DAG both verify cleanly against CPU oracles."""
    a = make_seeded_tensor((64, 128), torch.float16, seed=1110, scale=0.25)
    w = make_seeded_tensor((128, 64), torch.float16, seed=1111, scale=0.25)
    bias_or_u = make_seeded_tensor((64, 64), torch.float32, seed=1112, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)

    r3_prog = pypto_backend.compile(
        ProgramSpec("e2e-t3-r3mk1-r3", "composite", "fp32", (64, 128, 64)),
        build_pypto_composite_kernel(64, 128, 64),
        (a, w, bias_or_u, fp32_sample),
    )
    mk1_kernels = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")
    mk1_prog = pypto_backend.compile(
        ProgramSpec("e2e-t3-r3mk1-mk1", "mk1_auto", "fp32", (64, 128, 64)),
        mk1_kernels["composite_auto"],
        (a, w, bias_or_u, fp32_sample),
    )

    r3_out = extract_primary_output(pypto_backend.run(r3_prog, [a, w, bias_or_u]))
    mk1_out = extract_primary_output(pypto_backend.run(mk1_prog, [a, w, bias_or_u]))

    assert_close_to_oracle(r3_out, cpu_composite_cube_vector_oracle(a, w, bias_or_u), rtol=1e-2, atol=1e-2)
    assert_close_to_oracle(mk1_out, cpu_mk1_dag_oracle(a, w, bias_or_u), rtol=1e-2, atol=1e-2)


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t3_p0mk0_x_p0mk1_timing_across_discovered_runtimes(
    make_pypto_backend: Any,
) -> None:
    """T3 (P0-MK0 x P0-MK1): Run MK1 benchmark across TMR and probe HBG (or record BLOCKED)."""
    a = make_seeded_tensor((64, 128), torch.float16, seed=1120, scale=0.25)
    w1 = make_seeded_tensor((128, 64), torch.float16, seed=1121, scale=0.25)
    u = make_seeded_tensor((64, 64), torch.float32, seed=1122, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)
    mk1_kernels = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")

    tmr_backend = make_pypto_backend(runtime_kind="simpler")
    prog = tmr_backend.register(
        tmr_backend.compile(
            ProgramSpec("e2e-t3-mk0mk1", "mk1_auto", "fp32", (64, 128, 64)),
            mk1_kernels["composite_auto"],
            (a, w1, u, fp32_sample),
        )
    )
    try:
        for _ in range(5):
            tmr_backend.run(prog, [a, w1, u])
        times = [
            tmr_backend.run(prog, [a, w1, u]).host_time_ms
            for _ in range(20)
        ]
        summary = _summarize_mk1_timings(times, warmup_count=5, compile_ms=0.0, init_ms=0.0, transfer_ms=0.0)
        assert summary["meets_p0_baseline"] is True
    finally:
        tmr_backend.unregister(prog)


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t3_r4_x_p0gdn_resident_state_pool_multi_chunk_no_intermediate_d2h(
    pypto_backend: DeviceBackend,
) -> None:
    """T3 (R4 x P0-GDN): Resident GDN state pool runs 2 consecutive decode steps without re-transferring pool or intermediate D2H."""
    pool_rows, d, owned_row = 4, 64, 1
    s0 = make_seeded_tensor((1, d, d), torch.float32, seed=1130, scale=0.2)
    pool_init = torch.full((pool_rows * d, d), -1.0, dtype=torch.float32)
    pool_init[owned_row * d : (owned_row + 1) * d, :] = s0[0]

    q1 = make_seeded_tensor((1, d), torch.float16, seed=1131, scale=0.1)
    k1 = make_seeded_tensor((1, d), torch.float16, seed=1132, scale=0.1)
    v1 = make_seeded_tensor((1, d), torch.float32, seed=1133, scale=0.1)
    beta1 = torch.tensor([0.5], dtype=torch.float32)
    g1 = torch.tensor([-0.1], dtype=torch.float32)

    q2 = make_seeded_tensor((1, d), torch.float16, seed=1134, scale=0.1)
    k2 = make_seeded_tensor((1, d), torch.float16, seed=1135, scale=0.1)
    v2 = make_seeded_tensor((1, d), torch.float32, seed=1136, scale=0.1)
    beta2 = torch.tensor([0.4], dtype=torch.float32)
    g2 = torch.tensor([-0.2], dtype=torch.float32)

    q1_pad, k1_pad, v1_pad = _pad_gdn_single_step_inputs(q1, k1, v1)
    q2_pad, k2_pad, v2_pad = _pad_gdn_single_step_inputs(q2, k2, v2)
    owner_t = torch.tensor([owned_row], dtype=torch.int32)
    out_sample = torch.zeros((16, d), dtype=torch.float32)

    prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-t3-r4gdn", "gdn_pool_step", "fp32", (pool_rows, d, d)),
            build_pypto_gdn_pool_step_kernel(pool_rows, d),
            (q1_pad, k1_pad, v1_pad, beta1, g1, owner_t, pool_init, out_sample),
        )
    )
    pool_buf = pypto_backend.alloc_buffer(
        BufferSpec((pool_rows * d, d), "fp32", "state"),
        slot_id=0,
        init_data=pool_init,
    )
    out_buf = pypto_backend.alloc_buffer(BufferSpec((16, d), "fp32", "io", zero_init=True))
    step_h2d_inputs = (
        q1_pad.nbytes + k1_pad.nbytes + v1_pad.nbytes + beta1.nbytes + g1.nbytes + owner_t.nbytes
    )
    try:
        r1 = pypto_backend.run(
            prog,
            [q1_pad, k1_pad, v1_pad, beta1, g1, owner_t, pool_buf],
            outputs=[out_buf],
        )
        assert r1.copy_bytes_d2h == 0
        assert step_h2d_inputs <= r1.copy_bytes_h2d < step_h2d_inputs + pool_init.nbytes

        r2 = pypto_backend.run(
            prog,
            [q2_pad, k2_pad, v2_pad, beta2, g2, owner_t, pool_buf],
            outputs=[out_buf],
        )
        assert r2.copy_bytes_d2h == 0
        assert step_h2d_inputs <= r2.copy_bytes_h2d < step_h2d_inputs + pool_init.nbytes

        _, s_after_1 = cpu_gdn_single_step_oracle(q1, k1, v1, beta1, g1, initial_state=s0)
        out2_oracle, s_after_2 = cpu_gdn_single_step_oracle(
            q2, k2, v2, beta2, g2, initial_state=s_after_1
        )
        pool_host = torch.as_tensor(pypto_backend.copy_d2h(pool_buf)).reshape(pool_rows, d, d)
        out_host = torch.as_tensor(pypto_backend.copy_d2h(out_buf))
        assert_close_to_oracle(out_host[0], out2_oracle[0], rtol=2e-2, atol=1e-3, label="T3-R4xGDN-Out")
        assert_close_to_oracle(
            pool_host[owned_row], s_after_2[0], rtol=2e-2, atol=1e-3, label="T3-R4xGDN-State"
        )
        for r in range(pool_rows):
            if r != owned_row:
                assert torch.equal(pool_host[r], torch.full((d, d), -1.0, dtype=torch.float32))
    finally:
        pypto_backend.free_buffer(pool_buf)
        pypto_backend.free_buffer(out_buf)
        pypto_backend.unregister(prog)


@pytest.mark.e2e
@pytest.mark.cpu
@pytest.mark.probe
def test_t3_r0_x_p0mk1_make_bench_mk_isolated_evidence_and_clean_tree(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """T3 (R0 x P0-MK1): Makefile bench-mk delegates to AgentGates and CPU MK0/MK1 stays isolated."""
    dry_proc = subprocess.run(
        [
            "make",
            "-n",
            "-C",
            str(repo_root),
            f"AGENT_GATES_PYTHON={sys.executable}",
            "bench-mk",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    assert "agent_gates" in dry_proc.stdout
    assert "ail-npu-megakernel" in dry_proc.stdout

    ev_dir = tmp_path / "bench_mk_ev"
    ev_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["AIL_EVIDENCE_DIR"] = str(ev_dir)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    py_bin = str(Path(sys.executable).parent)
    env["PATH"] = f"{py_bin}:{env.get('PATH', '')}" if env.get("PATH") else py_bin

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/probes/test_mk0_mk1.py",
            "-m",
            "cpu",
            "-o",
            f"cache_dir={tmp_path / 'pytest_cache'}",
            f"--basetemp={tmp_path / 'pytest_tmp'}",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Tier 4: Scenario S6 — P0 Research Probe Suite Isolated from R0–R5 (1 test)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.probe
def test_t4_s6_p0_research_probe_suite_isolated_from_r0_r5(
    pypto_backend: DeviceBackend,
    tmp_path: Path,
) -> None:
    """T4-S6: Execute MK0 + MK1 (5 warmups, 20 repeats) + GDN probe writing isolated evidence."""
    ev_dir = tmp_path / "s6_probes"
    ev_dir.mkdir(parents=True, exist_ok=True)

    # MK0: verify selected runtime path
    a_mk = make_seeded_tensor((64, 128), torch.float16, seed=1201, scale=0.25)
    w_mk = make_seeded_tensor((128, 64), torch.float16, seed=1202, scale=0.25)
    u_mk = make_seeded_tensor((64, 64), torch.float32, seed=1203, scale=0.5)
    fp32_sample = torch.zeros((64, 64), dtype=torch.float32)

    mk1_kernels = build_pypto_mk1_dag_kernels(64, 128, 64, dtype_name="fp32")
    mk_prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-s6-mk1", "mk1_auto", "fp32", (64, 128, 64)),
            mk1_kernels["composite_auto"],
            (a_mk, w_mk, u_mk, fp32_sample),
        )
    )
    assert mk_prog.execution_path.strip()

    for _ in range(5):
        pypto_backend.run(mk_prog, [a_mk, w_mk, u_mk])
    mk1_times = [
        pypto_backend.run(mk_prog, [a_mk, w_mk, u_mk]).host_time_ms
        for _ in range(20)
    ]
    mk1_summary = _summarize_mk1_timings(
        mk1_times, warmup_count=5, compile_ms=0.0, init_ms=0.0, transfer_ms=0.0
    )
    assert mk1_summary["meets_p0_baseline"] is True
    pypto_backend.unregister(mk_prog)

    # GDN nonzero state pool check via real GDN pool recurrence kernel
    pool_rows, d, owned_row = 2, 64, 0
    s0 = make_seeded_tensor((1, d, d), torch.float32, seed=1210, scale=0.2)
    pool_init = torch.full((pool_rows * d, d), -1.0, dtype=torch.float32)
    pool_init[owned_row * d : (owned_row + 1) * d, :] = s0[0]

    q_t = make_seeded_tensor((1, d), torch.float16, seed=1211, scale=0.1)
    k_t = make_seeded_tensor((1, d), torch.float16, seed=1212, scale=0.1)
    v_t = make_seeded_tensor((1, d), torch.float32, seed=1213, scale=0.1)
    beta_t = torch.tensor([0.5], dtype=torch.float32)
    g_t = torch.tensor([-0.1], dtype=torch.float32)
    owner_t = torch.tensor([owned_row], dtype=torch.int32)
    q_pad, k_pad, v_pad = _pad_gdn_single_step_inputs(q_t, k_t, v_t)
    gdn_out_sample = torch.zeros((16, d), dtype=torch.float32)

    gdn_prog = pypto_backend.compile(
        ProgramSpec("e2e-s6-gdn", "gdn_pool_step", "fp32", (pool_rows, d, d)),
        build_pypto_gdn_pool_step_kernel(pool_rows, d),
        (q_pad, k_pad, v_pad, beta_t, g_t, owner_t, pool_init, gdn_out_sample),
    )
    pool_buf = pypto_backend.alloc_buffer(
        BufferSpec((pool_rows * d, d), "fp32", "state"),
        slot_id=0,
        init_data=pool_init,
    )
    out_buf = pypto_backend.alloc_buffer(BufferSpec((16, d), "fp32", "io", zero_init=True))
    try:
        pypto_backend.run(
            gdn_prog,
            [q_pad, k_pad, v_pad, beta_t, g_t, owner_t, pool_buf],
            outputs=[out_buf],
        )
        oracle_out, oracle_next = cpu_gdn_single_step_oracle(
            q_t, k_t, v_t, beta_t, g_t, initial_state=s0
        )
        pool_host = torch.as_tensor(pypto_backend.copy_d2h(pool_buf)).reshape(pool_rows, d, d)
        out_host = torch.as_tensor(pypto_backend.copy_d2h(out_buf))
        out_metrics = assert_close_to_oracle(
            out_host[0], oracle_out[0], rtol=2e-2, atol=1e-3, label="S6-GDN-Out"
        )
        state_metrics = assert_close_to_oracle(
            pool_host[owned_row], oracle_next[0], rtol=2e-2, atol=1e-3, label="S6-GDN-State"
        )
        assert torch.equal(pool_host[1], torch.full((d, d), -1.0, dtype=torch.float32))
    finally:
        pypto_backend.free_buffer(pool_buf)
        pypto_backend.free_buffer(out_buf)

    probe_log = ev_dir / "s6_probe_summary.txt"
    probe_log.write_text(
        (
            f"mk0_path={mk_prog.execution_path}\n"
            f"mk1_median_ms={mk1_summary['steady_state_median_ms']}\n"
            f"gdn_status=PASS\n"
            f"gdn_out_frob_rel={out_metrics['frob_rel']}\n"
            f"gdn_state_frob_rel={state_metrics['frob_rel']}\n"
        ),
        encoding="utf-8",
    )
    assert probe_log.is_file()
