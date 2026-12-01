"""E2E tests for R1 (PyPTO Add on Ascend 950 PR) plus R1xR2 and S1 scenarios."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re

import pytest
import torch

from ail.contracts import (
    BackendTarget,
    CompilationError,
    DeviceBackend,
    ProgramSpec,
    UnsupportedShapeError,
)
from runners.config import load_runtime_config
from runners.doctor import run_doctor
from tests.e2e.conftest import (
    SAMPLE_NPU_SMI_PR_ONLY,
    assert_close_to_oracle,
    build_pypto_add_kernel,
    build_pypto_bf16_gemm_kernel,
    cpu_add_oracle,
    cpu_bf16_gemm_oracle,
    extract_primary_output,
    make_seeded_tensor,
)


# ---------------------------------------------------------------------------
# Tier 1: F03 / R1 Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r1_01_add_fp32_128x128_matches_cpu_oracle(pypto_backend: DeviceBackend) -> None:
    """T1-R1-01: Compiled FP32 [128, 128] PyPTO Add matches CPU oracle within 1e-5."""
    a = make_seeded_tensor((128, 128), torch.float32, seed=101)
    b = make_seeded_tensor((128, 128), torch.float32, seed=102)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    kernel = build_pypto_add_kernel(128, 128, "fp32")
    spec = ProgramSpec("e2e-r1-fp32", "vec_add", "fp32", (128, 128))
    prog = pypto_backend.compile(spec, kernel, (a, b, out_sample))
    res = pypto_backend.run(prog, [a, b])

    actual = extract_primary_output(res)
    expected = cpu_add_oracle(a, b)
    assert_close_to_oracle(actual, expected, rtol=1e-5, atol=1e-5, label="R1-FP32-128x128")


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r1_02_add_bf16_128x128_matches_cpu_oracle(pypto_backend: DeviceBackend) -> None:
    """T1-R1-02: Compiled BF16 [128, 128] PyPTO Add matches CPU oracle within BF16 tolerance."""
    a = make_seeded_tensor((128, 128), torch.bfloat16, seed=103)
    b = make_seeded_tensor((128, 128), torch.bfloat16, seed=104)
    out_sample = torch.zeros((128, 128), dtype=torch.bfloat16)

    kernel = build_pypto_add_kernel(128, 128, "bf16")
    spec = ProgramSpec("e2e-r1-bf16", "vec_add", "bf16", (128, 128))
    prog = pypto_backend.compile(spec, kernel, (a, b, out_sample))
    res = pypto_backend.run(prog, [a, b])

    actual = extract_primary_output(res)
    expected = cpu_add_oracle(a, b)
    assert_close_to_oracle(actual, expected, rtol=1e-2, atol=1e-2, label="R1-BF16-128x128")


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r1_03_add_fp16_64x256_rectangular_matches_cpu_oracle(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R1-03: Compiled FP16 [64, 256] rectangular PyPTO Add matches CPU oracle."""
    a = make_seeded_tensor((64, 256), torch.float16, seed=105)
    b = make_seeded_tensor((64, 256), torch.float16, seed=106)
    out_sample = torch.zeros((64, 256), dtype=torch.float16)

    kernel = build_pypto_add_kernel(64, 256, "fp16")
    spec = ProgramSpec("e2e-r1-fp16-rect", "vec_add", "fp16", (64, 256))
    prog = pypto_backend.compile(spec, kernel, (a, b, out_sample))
    res = pypto_backend.run(prog, [a, b])

    actual = extract_primary_output(res)
    expected = cpu_add_oracle(a, b)
    assert_close_to_oracle(actual, expected, rtol=1e-3, atol=1e-3, label="R1-FP16-64x256")


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r1_04_compiled_program_handle_metadata_and_artifacts(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R1-04: CompiledProgramHandle exposes valid program_id, compile_dir, and onboard path."""
    a = make_seeded_tensor((128, 128), torch.float32, seed=107)
    b = make_seeded_tensor((128, 128), torch.float32, seed=108)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    kernel = build_pypto_add_kernel(128, 128, "fp32")
    spec = ProgramSpec("e2e-r1-meta", "vec_add", "fp32", (128, 128))
    prog = pypto_backend.compile(spec, kernel, (a, b, out_sample))

    assert prog.program_id == spec.program_id
    assert prog.compile_dir and Path(prog.compile_dir).exists()
    assert any(Path(prog.compile_dir).rglob("*"))
    assert prog.execution_path.strip()
    assert not re.search(r"(?<![a-z])(sim|simulator|mock)(?![a-z])", prog.execution_path.lower())


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r1_05_execution_result_telemetry_bytes_and_timing(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R1-05: ExecutionResult reports positive host_time_ms and non-zero H2D/D2H copy bytes."""
    a = make_seeded_tensor((128, 128), torch.float32, seed=109)
    b = make_seeded_tensor((128, 128), torch.float32, seed=110)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    kernel = build_pypto_add_kernel(128, 128, "fp32")
    spec = ProgramSpec("e2e-r1-telemetry", "vec_add", "fp32", (128, 128))
    prog = pypto_backend.compile(spec, kernel, (a, b, out_sample))
    res = pypto_backend.run(prog, [a, b])

    assert res.host_time_ms > 0.0
    assert res.copy_bytes_h2d >= a.nbytes + b.nbytes
    assert res.copy_bytes_d2h >= out_sample.nbytes
    assert len(res.outputs) >= 1


# ---------------------------------------------------------------------------
# Tier 2: F03 / R1 Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r1_01_add_boundary_minimal_and_rectangular_tiles(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R1-01: Minimal tile [16, 16] and wide rectangular [32, 512] Add match CPU oracle."""
    for shape in ((16, 16), (32, 512)):
        rows, cols = shape
        a = make_seeded_tensor(shape, torch.float32, seed=111)
        b = make_seeded_tensor(shape, torch.float32, seed=112)
        out_sample = torch.zeros(shape, dtype=torch.float32)

        kernel = build_pypto_add_kernel(rows, cols, "fp32")
        spec = ProgramSpec(f"e2e-r1-bva-{rows}x{cols}", "vec_add", "fp32", shape)
        prog = pypto_backend.compile(spec, kernel, (a, b, out_sample))
        res = pypto_backend.run(prog, [a, b])

        assert_close_to_oracle(
            extract_primary_output(res),
            cpu_add_oracle(a, b),
            rtol=1e-5,
            atol=1e-5,
            label=f"R1-BVA-{shape}",
        )


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r1_02_add_extreme_values_zeros_cancellation_and_range(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R1-02: Zeros, exact cancellation (A + (-A)), and large magnitudes stay accurate and finite."""
    shape = (64, 64)
    out_sample = torch.zeros(shape, dtype=torch.float32)
    kernel = build_pypto_add_kernel(64, 64, "fp32")
    spec = ProgramSpec("e2e-r1-extreme", "vec_add", "fp32", shape)
    prog = pypto_backend.compile(spec, kernel, (out_sample, out_sample, out_sample))

    zeros = torch.zeros(shape, dtype=torch.float32)
    res_zero = pypto_backend.run(prog, [zeros, zeros])
    assert torch.equal(extract_primary_output(res_zero), zeros)

    base = make_seeded_tensor(shape, torch.float32, seed=113, scale=100.0)
    res_cancel = pypto_backend.run(prog, [base, -base])
    assert_close_to_oracle(
        extract_primary_output(res_cancel),
        zeros,
        rtol=1e-5,
        atol=1e-5,
        label="R1-Cancel",
    )

    large_a = torch.full(shape, 1.0e4, dtype=torch.float32)
    large_b = torch.full(shape, -2.5e3, dtype=torch.float32)
    res_large = pypto_backend.run(prog, [large_a, large_b])
    assert_close_to_oracle(
        extract_primary_output(res_large),
        cpu_add_oracle(large_a, large_b),
        rtol=1e-5,
        atol=1e-5,
        label="R1-Large",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r1_03_add_mismatched_shape_or_dtype_raises_unsupported_shape(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R1-03: Mismatched input shape or dtype raises UnsupportedShapeError explicitly."""
    a = make_seeded_tensor((128, 128), torch.float32, seed=114)
    b = make_seeded_tensor((128, 128), torch.float32, seed=115)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    kernel = build_pypto_add_kernel(128, 128, "fp32")
    spec = ProgramSpec("e2e-r1-mismatch", "vec_add", "fp32", (128, 128))
    prog = pypto_backend.compile(spec, kernel, (a, b, out_sample))

    bad_shape_b = make_seeded_tensor((128, 64), torch.float32, seed=116)
    with pytest.raises(UnsupportedShapeError):
        pypto_backend.run(prog, [a, bad_shape_b])

    bad_dtype_b = make_seeded_tensor((128, 128), torch.bfloat16, seed=117)
    with pytest.raises(UnsupportedShapeError):
        pypto_backend.run(prog, [a, bad_dtype_b])


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r1_04_add_zero_or_negative_shape_rejected(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R1-04: Zero-sized or negative shape in ProgramSpec / host inputs is rejected."""
    with pytest.raises(ValueError):
        ProgramSpec("e2e-r1-zero", "vec_add", "fp32", (0, 128))
    with pytest.raises(ValueError):
        ProgramSpec("e2e-r1-neg", "vec_add", "fp32", (-16, 128))

    a = make_seeded_tensor((128, 128), torch.float32, seed=118)
    b = make_seeded_tensor((128, 128), torch.float32, seed=119)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)
    kernel = build_pypto_add_kernel(128, 128, "fp32")
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r1-empty-arg", "vec_add", "fp32", (128, 128)),
        kernel,
        (a, b, out_sample),
    )
    empty_in = torch.zeros((0, 128), dtype=torch.float32)
    with pytest.raises((UnsupportedShapeError, ValueError)):
        pypto_backend.run(prog, [a, empty_in])


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r1_05_add_malformed_callable_raises_compilation_error(
    make_pypto_backend: Callable[..., DeviceBackend],
) -> None:
    """T2-R1-05: Uncompilable callable raises CompilationError without poisoning subsequent instances."""
    backend1 = make_pypto_backend()
    a = make_seeded_tensor((64, 64), torch.float32, seed=120)
    b = make_seeded_tensor((64, 64), torch.float32, seed=121)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    def not_a_pypto_kernel(x: object, y: object, z: object) -> object:
        raise RuntimeError("invalid non-PyPTO callable")

    with pytest.raises(CompilationError):
        backend1.compile(
            ProgramSpec("e2e-r1-bad-fn", "bad", "fp32", (64, 64)),
            not_a_pypto_kernel,
            (a, b, out_sample),
        )
    assert backend1.stats().get("poisoned", False) is False
    backend1.close()

    backend2 = make_pypto_backend()
    kernel = build_pypto_add_kernel(64, 64, "fp32")
    prog = backend2.compile(
        ProgramSpec("e2e-r1-recover", "vec_add", "fp32", (64, 64)),
        kernel,
        (a, b, out_sample),
    )
    res = backend2.run(prog, [a, b])
    assert_close_to_oracle(extract_primary_output(res), cpu_add_oracle(a, b), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Tier 3: R1 x R2 Cross-Feature Pair (1 test)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t3_r1_x_r2_sequential_gemm_then_add_no_contamination(
    pypto_backend: DeviceBackend,
) -> None:
    """T3 (R1 x R2): Execute BF16 GEMM then PyPTO Add on same DeviceBackend with no contamination."""
    a = make_seeded_tensor((64, 128), torch.bfloat16, seed=130)
    b = make_seeded_tensor((128, 64), torch.bfloat16, seed=131)
    bias = make_seeded_tensor((64, 64), torch.bfloat16, seed=132)
    gemm_out_sample = torch.zeros((64, 64), dtype=torch.bfloat16)

    gemm_prog = pypto_backend.compile(
        ProgramSpec("e2e-t3-gemm", "bf16_gemm", "bf16", (64, 128, 64)),
        build_pypto_bf16_gemm_kernel(64, 128, 64),
        (a, b, gemm_out_sample),
    )
    add_prog = pypto_backend.compile(
        ProgramSpec("e2e-t3-add", "vec_add", "bf16", (64, 64)),
        build_pypto_add_kernel(64, 64, "bf16"),
        (gemm_out_sample, bias, gemm_out_sample),
    )

    gemm_res = pypto_backend.run(gemm_prog, [a, b])
    gemm_out = extract_primary_output(gemm_res)
    gemm_oracle = cpu_bf16_gemm_oracle(a, b)
    assert_close_to_oracle(gemm_out, gemm_oracle, rtol=1e-2, atol=1e-2, label="T3-R1xR2-GEMM")

    add_res = pypto_backend.run(add_prog, [gemm_out, bias])
    add_out = extract_primary_output(add_res)
    add_oracle = cpu_add_oracle(gemm_oracle, bias)
    assert_close_to_oracle(add_out, add_oracle, rtol=2e-2, atol=2e-2, label="T3-R1xR2-Add")


# ---------------------------------------------------------------------------
# Tier 4: Scenario S1 — End-to-End Config -> Doctor -> DT -> Run Pipeline (1 test)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t4_s1_e2e_config_doctor_dt_to_r1_add_pipeline(
    repo_root: Path,
    tmp_path: Path,
    make_pypto_backend: Callable[..., DeviceBackend],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T4-S1: Config -> strict doctor + P0-DT log -> BackendTarget -> R1 Add on Card 2 -> close."""
    cfg = load_runtime_config(repo_root=repo_root)
    assert cfg.require_no_usersite is True

    mode = "onboard" if cfg.execution_mode == "onboard" else "sim"
    target = BackendTarget(
        backend_type=cfg.backend_type,
        execution_mode=mode,
        runtime_kind=cfg.runtime_kind,
        device_id=cfg.logical_device_id,
    )
    backend = make_pypto_backend(
        runtime_kind=target.runtime_kind,
        execution_mode=target.execution_mode,
        device_id=target.device_id,
    )
    assert cfg.visible_devices, "ASCEND_RT_VISIBLE_DEVICES must be configured for NPU S1"

    ev_dir = tmp_path / "s1_ev"
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    rc = run_doctor(
        ["--dt-only", "--json", "--evidence-dir", str(ev_dir)],
        npu_smi_output=SAMPLE_NPU_SMI_PR_ONLY,
    )
    assert rc == 0
    assert "NOT_RUN / BLOCKED" in (ev_dir / "r0" / "dt_check.log").read_text(encoding="utf-8")

    a = make_seeded_tensor((128, 128), torch.float32, seed=140)
    b = make_seeded_tensor((128, 128), torch.float32, seed=141)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    prog = backend.compile(
        ProgramSpec("e2e-s1-add", "vec_add", "fp32", (128, 128)),
        build_pypto_add_kernel(128, 128, "fp32"),
        (a, b, out_sample),
    )
    res = backend.run(prog, [a, b])
    assert_close_to_oracle(extract_primary_output(res), cpu_add_oracle(a, b), rtol=1e-5, atol=1e-5)
    assert backend.stats().get("poisoned", False) is False
