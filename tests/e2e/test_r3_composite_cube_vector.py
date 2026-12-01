"""E2E tests for R3 (Composite Cube/Vector Program) and Scenario S5."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ail.contracts import (
    BufferSpec,
    CompilationError,
    DeviceBackend,
    ProgramSpec,
    UnsupportedShapeError,
)
from tests.e2e.conftest import (
    assert_close_to_oracle,
    build_pypto_bf16_gemm_kernel,
    build_pypto_bf16_gemm_validshape_kernel,
    build_pypto_composite_kernel,
    cpu_bf16_gemm_oracle,
    cpu_composite_cube_vector_oracle,
    extract_primary_output,
    make_seeded_tensor,
)


# ---------------------------------------------------------------------------
# Tier 1: F05 / R3 Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r3_01_composite_cube_vector_up_down_split_full_output(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R3-01: Cube+Vector UP_DOWN split with cross_core_slot(1) matches full CPU oracle."""
    a = make_seeded_tensor((128, 256), torch.float16, seed=301, scale=0.2)
    b = make_seeded_tensor((256, 128), torch.float16, seed=302, scale=0.2)
    bias = make_seeded_tensor((128, 128), torch.float32, seed=303, scale=0.5)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    kernel = build_pypto_composite_kernel(
        128, 256, 128, in_dtype_name="fp16", out_dtype_name="fp32", split_mode_name="UP_DOWN", slot_num=1
    )
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r3-updown", "composite_cube_vec", "fp32", (128, 256, 128)),
        kernel,
        (a, b, bias, out_sample),
    )
    res = pypto_backend.run(prog, [a, b, bias])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_composite_cube_vector_oracle(a, b, bias, op="add", out_dtype=torch.float32),
        rtol=1e-2,
        atol=1e-2,
        label="R3-UP_DOWN",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r3_02_composite_cube_vector_left_right_split_full_output(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R3-02: Cube+Vector LEFT_RIGHT split matches full CPU oracle."""
    a = make_seeded_tensor((128, 256), torch.float16, seed=304, scale=0.2)
    b = make_seeded_tensor((256, 128), torch.float16, seed=305, scale=0.2)
    bias = make_seeded_tensor((128, 128), torch.float32, seed=306, scale=0.5)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    kernel = build_pypto_composite_kernel(
        128, 256, 128, in_dtype_name="fp16", out_dtype_name="fp32", split_mode_name="LEFT_RIGHT", slot_num=1
    )
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r3-leftright", "composite_cube_vec", "fp32", (128, 256, 128)),
        kernel,
        (a, b, bias, out_sample),
    )
    res = pypto_backend.run(prog, [a, b, bias])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_composite_cube_vector_oracle(a, b, bias, op="add", out_dtype=torch.float32),
        rtol=1e-2,
        atol=1e-2,
        label="R3-LEFT_RIGHT",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r3_03_composite_cube_vector_multi_op_gemm_bias_relu(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R3-03: Composite GEMM -> bias -> ReLU matches full CPU oracle."""
    a = make_seeded_tensor((128, 256), torch.float16, seed=307, scale=0.2)
    b = make_seeded_tensor((256, 128), torch.float16, seed=308, scale=0.2)
    bias = make_seeded_tensor((128, 128), torch.float32, seed=309, scale=0.5)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    kernel = build_pypto_composite_kernel(
        128, 256, 128, in_dtype_name="fp16", out_dtype_name="fp32", split_mode_name="UP_DOWN", slot_num=1, apply_relu=True
    )
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r3-relu", "composite_gemm_bias_relu", "fp32", (128, 256, 128)),
        kernel,
        (a, b, bias, out_sample),
    )
    res = pypto_backend.run(prog, [a, b, bias])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_composite_cube_vector_oracle(a, b, bias, op="relu", out_dtype=torch.float32),
        rtol=1e-2,
        atol=1e-2,
        label="R3-MultiOp-ReLU",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r3_04_composite_execution_path_and_compile_dir_artifacts(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R3-04: Composite program documents execution_path and produces compile_dir artifacts."""
    a = make_seeded_tensor((128, 256), torch.float16, seed=310, scale=0.2)
    b = make_seeded_tensor((256, 128), torch.float16, seed=311, scale=0.2)
    bias = make_seeded_tensor((128, 128), torch.float32, seed=312, scale=0.2)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    kernel = build_pypto_composite_kernel(128, 256, 128)
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r3-path", "composite_cube_vec", "fp32", (128, 256, 128)),
        kernel,
        (a, b, bias, out_sample),
    )
    res = pypto_backend.run(prog, [a, b, bias])
    assert prog.execution_path.strip()
    assert prog.compile_dir and Path(prog.compile_dir).exists()
    assert any(Path(prog.compile_dir).rglob("*"))
    assert res.host_time_ms > 0.0


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r3_05_composite_bf16_input_and_rint_cast_output(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R3-05: Composite Cube/Vector with BF16 inputs and BF16 rint cast output matches oracle."""
    a = make_seeded_tensor((128, 256), torch.bfloat16, seed=313, scale=0.2)
    b = make_seeded_tensor((256, 128), torch.bfloat16, seed=314, scale=0.2)
    bias = make_seeded_tensor((128, 128), torch.float32, seed=315, scale=0.5)
    out_sample = torch.zeros((128, 128), dtype=torch.bfloat16)

    kernel = build_pypto_composite_kernel(
        128, 256, 128, in_dtype_name="bf16", out_dtype_name="bf16", split_mode_name="UP_DOWN", slot_num=1
    )
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r3-bf16", "composite_cube_vec_bf16", "bf16", (128, 256, 128)),
        kernel,
        (a, b, bias, out_sample),
    )
    res = pypto_backend.run(prog, [a, b, bias])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_composite_cube_vector_oracle(a, b, bias, op="add", out_dtype=torch.bfloat16),
        rtol=2e-2,
        atol=2e-2,
        label="R3-BF16-Composite",
    )


# ---------------------------------------------------------------------------
# Tier 2: F05 / R3 Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r3_01_composite_minimal_split_aiv_m32_boundary(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R3-01: Smallest legal split_aiv(2) height boundary M=32 (16 rows/lane) matches oracle."""
    a = make_seeded_tensor((32, 64), torch.float16, seed=316, scale=0.25)
    b = make_seeded_tensor((64, 64), torch.float16, seed=317, scale=0.25)
    bias = make_seeded_tensor((32, 64), torch.float32, seed=318, scale=0.5)
    out_sample = torch.zeros((32, 64), dtype=torch.float32)

    kernel = build_pypto_composite_kernel(32, 64, 64, split_mode_name="UP_DOWN", slot_num=1)
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r3-m32", "composite_m32", "fp32", (32, 64, 64)),
        kernel,
        (a, b, bias, out_sample),
    )
    res = pypto_backend.run(prog, [a, b, bias])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_composite_cube_vector_oracle(a, b, bias, op="add", out_dtype=torch.float32),
        rtol=1e-2,
        atol=1e-2,
        label="R3-M32-Boundary",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r3_02_composite_negative_and_zero_sign_propagation(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R3-02: Negative/zero inputs verify sign propagation across Cube->Vector->ReLU boundary."""
    a = -torch.abs(make_seeded_tensor((64, 64), torch.float16, seed=319, scale=0.3))
    b = torch.abs(make_seeded_tensor((64, 64), torch.float16, seed=320, scale=0.3))
    bias = torch.zeros((64, 64), dtype=torch.float32)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    kernel = build_pypto_composite_kernel(
        64, 64, 64, split_mode_name="UP_DOWN", slot_num=1, apply_relu=True
    )
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r3-sign", "composite_sign", "fp32", (64, 64, 64)),
        kernel,
        (a, b, bias, out_sample),
    )
    res = pypto_backend.run(prog, [a, b, bias])
    actual = extract_primary_output(res)
    expected = cpu_composite_cube_vector_oracle(a, b, bias, op="relu", out_dtype=torch.float32)
    assert torch.all(expected == 0.0)
    assert_close_to_oracle(actual, expected, rtol=1e-5, atol=1e-5, label="R3-NegReLU")


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r3_03_composite_ub_ring_overflow_raises_compilation_error(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R3-03: Exceeding Ascend 950 240 KiB (245,760 B) Vec UB budget (slot_num=4 on 128x128 FP32) raises CompilationError."""
    a = make_seeded_tensor((128, 256), torch.float16, seed=321)
    b = make_seeded_tensor((256, 128), torch.float16, seed=322)
    bias = make_seeded_tensor((128, 128), torch.float32, seed=323)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    overflow_kernel = build_pypto_composite_kernel(
        128, 256, 128, split_mode_name="UP_DOWN", slot_num=4
    )
    with pytest.raises(CompilationError):
        pypto_backend.compile(
            ProgramSpec("e2e-r3-ub-overflow", "composite_overflow", "fp32", (128, 256, 128)),
            overflow_kernel,
            (a, b, bias, out_sample),
        )


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r3_04_composite_mismatched_bias_shape_raises_unsupported(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R3-04: Mismatched bias tensor shape raises UnsupportedShapeError."""
    a = make_seeded_tensor((128, 256), torch.float16, seed=324)
    b = make_seeded_tensor((256, 128), torch.float16, seed=325)
    bias = make_seeded_tensor((128, 128), torch.float32, seed=326)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r3-bad-bias", "composite_cube_vec", "fp32", (128, 256, 128)),
        build_pypto_composite_kernel(128, 256, 128),
        (a, b, bias, out_sample),
    )
    bad_bias = make_seeded_tensor((128, 64), torch.float32, seed=327)
    with pytest.raises(UnsupportedShapeError):
        pypto_backend.run(prog, [a, b, bad_bias])


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r3_05_composite_odd_split_dimension_rejected(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R3-05: Indivisible split dimension (M=30 -> 15 rows/lane not 16-aligned) is rejected."""
    a = make_seeded_tensor((30, 64), torch.float16, seed=328)
    b = make_seeded_tensor((64, 64), torch.float16, seed=329)
    bias = make_seeded_tensor((30, 64), torch.float32, seed=330)
    out_sample = torch.zeros((30, 64), dtype=torch.float32)

    with pytest.raises((UnsupportedShapeError, CompilationError)):
        pypto_backend.compile(
            ProgramSpec("e2e-r3-odd-split", "composite_odd", "fp32", (30, 64, 64)),
            build_pypto_composite_kernel(30, 64, 64),
            (a, b, bias, out_sample),
        )


# ---------------------------------------------------------------------------
# Tier 4: Scenario S5 — BF16 GEMM + Vector Composite Residency Workload (1 test)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t4_s5_bf16_gemm_plus_vector_composite_residency_workload(
    pypto_backend: DeviceBackend,
) -> None:
    """T4-S5: Two-stage resident BF16 weights + aligned/valid_shape GEMM + Cube/Vector composite."""
    w1 = make_seeded_tensor((128, 128), torch.bfloat16, seed=350, scale=0.2)
    w2 = make_seeded_tensor((128, 128), torch.bfloat16, seed=351, scale=0.2)
    bias = make_seeded_tensor((64, 128), torch.float32, seed=352, scale=0.3)

    x_sample = torch.zeros((64, 128), dtype=torch.bfloat16)
    out_sample = torch.zeros((64, 128), dtype=torch.bfloat16)

    # Stage 1: boundary valid_shape GEMM (48 valid rows inside 64x128 tile)
    gemm_prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-s5-gemm", "bf16_gemm_validshape", "bf16", (64, 128, 128)),
            build_pypto_bf16_gemm_validshape_kernel(64, 128, 128, 48, 128),
            (x_sample, w1, out_sample),
        )
    )
    # Stage 2: Composite Cube+Vector ReLU projection using resident W2
    comp_prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-s5-comp", "composite_bf16_relu", "bf16", (64, 128, 128)),
            build_pypto_composite_kernel(
                64, 128, 128, in_dtype_name="bf16", out_dtype_name="bf16", apply_relu=True
            ),
            (x_sample, w2, bias, out_sample),
        )
    )
    assert comp_prog.execution_path.strip()

    w1_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "bf16", "weight"), init_data=w1)
    w2_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "bf16", "weight"), init_data=w2)
    bias_buf = pypto_backend.alloc_buffer(BufferSpec((64, 128), "fp32", "weight"), init_data=bias)

    try:
        for batch in range(2):
            x_in = make_seeded_tensor((64, 128), torch.bfloat16, seed=360 + batch, scale=0.25)
            r1 = pypto_backend.run(gemm_prog, [x_in, w1_buf])
            assert x_in.nbytes <= r1.copy_bytes_h2d < x_in.nbytes + w1.nbytes
            h1 = extract_primary_output(r1)
            h1[48:, :] = 0

            r2 = pypto_backend.run(comp_prog, [h1, w2_buf, bias_buf])
            assert h1.nbytes <= r2.copy_bytes_h2d < h1.nbytes + w2.nbytes
            actual = extract_primary_output(r2)

            h1_oracle = torch.zeros((64, 128), dtype=torch.bfloat16)
            h1_oracle[:48, :] = cpu_bf16_gemm_oracle(x_in[:48, :], w1)
            expected = cpu_composite_cube_vector_oracle(
                h1_oracle, w2, bias, op="relu", out_dtype=torch.bfloat16
            )
            assert_close_to_oracle(
                actual[:48, :],
                expected[:48, :],
                rtol=2e-2,
                atol=2e-2,
                label=f"T4-S5-batch-{batch}",
            )
    finally:
        for buf in (w1_buf, w2_buf, bias_buf):
            pypto_backend.free_buffer(buf)
        pypto_backend.unregister(comp_prog)
        pypto_backend.unregister(gemm_prog)
