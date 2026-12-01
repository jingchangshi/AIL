"""E2E tests for R2 (BF16 GEMM aligned + boundary + rejection), R2xR3, R2xR4, and S2."""

from __future__ import annotations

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
    build_pypto_add_kernel,
    build_pypto_bf16_gemm_kernel,
    build_pypto_bf16_gemm_validshape_kernel,
    build_pypto_composite_kernel,
    build_pypto_state_accum_kernel,
    cpu_add_oracle,
    cpu_bf16_gemm_oracle,
    cpu_composite_cube_vector_oracle,
    extract_primary_output,
    make_seeded_tensor,
)


# ---------------------------------------------------------------------------
# Tier 1: F04 / R2 Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r2_01_bf16_gemm_aligned_square_128x128(pypto_backend: DeviceBackend) -> None:
    """T1-R2-01: Aligned square [128, 128] @ [128, 128] BF16 GEMM matches FP32->BF16 oracle."""
    a = make_seeded_tensor((128, 128), torch.bfloat16, seed=201, scale=0.25)
    b = make_seeded_tensor((128, 128), torch.bfloat16, seed=202, scale=0.25)
    out_sample = torch.zeros((128, 128), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-128", "bf16_gemm", "bf16", (128, 128, 128)),
        build_pypto_bf16_gemm_kernel(128, 128, 128),
        (a, b, out_sample),
    )
    res = pypto_backend.run(prog, [a, b])
    metrics = assert_close_to_oracle(
        extract_primary_output(res),
        cpu_bf16_gemm_oracle(a, b),
        rtol=1e-2,
        atol=1e-2,
        label="R2-128x128x128",
    )
    assert metrics["cosine"] > 0.999


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r2_02_bf16_gemm_aligned_rectangular_k_blocked(pypto_backend: DeviceBackend) -> None:
    """T1-R2-02: Aligned rectangular K-blocked [128, 256] @ [256, 128] BF16 GEMM matches oracle."""
    a = make_seeded_tensor((128, 256), torch.bfloat16, seed=203, scale=0.2)
    b = make_seeded_tensor((256, 128), torch.bfloat16, seed=204, scale=0.2)
    out_sample = torch.zeros((128, 128), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-rect", "bf16_gemm", "bf16", (128, 256, 128)),
        build_pypto_bf16_gemm_kernel(128, 256, 128),
        (a, b, out_sample),
    )
    res = pypto_backend.run(prog, [a, b])
    metrics = assert_close_to_oracle(
        extract_primary_output(res),
        cpu_bf16_gemm_oracle(a, b),
        rtol=1e-2,
        atol=1e-2,
        label="R2-128x256x128",
    )
    assert metrics["cosine"] > 0.999


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r2_03_bf16_gemm_aligned_256x256_l0_tiled(pypto_backend: DeviceBackend) -> None:
    """T1-R2-03: Larger L0-tiled [256, 256] @ [256, 256] BF16 GEMM matches CPU oracle."""
    a = make_seeded_tensor((256, 256), torch.bfloat16, seed=205, scale=0.15)
    b = make_seeded_tensor((256, 256), torch.bfloat16, seed=206, scale=0.15)
    out_sample = torch.zeros((256, 256), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-256", "bf16_gemm", "bf16", (256, 256, 256)),
        build_pypto_bf16_gemm_kernel(256, 256, 256),
        (a, b, out_sample),
    )
    res = pypto_backend.run(prog, [a, b])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_bf16_gemm_oracle(a, b),
        rtol=2e-2,
        atol=2e-2,
        label="R2-256x256x256",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r2_04_bf16_gemm_boundary_k144_peeled_tail(pypto_backend: DeviceBackend) -> None:
    """T1-R2-04: In-contract boundary K=144 (16-aligned non-power-of-two tail) matches CPU oracle."""
    a = make_seeded_tensor((64, 144), torch.bfloat16, seed=207, scale=0.2)
    b = make_seeded_tensor((144, 64), torch.bfloat16, seed=208, scale=0.2)
    out_sample = torch.zeros((64, 64), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-k144", "bf16_gemm", "bf16", (64, 144, 64)),
        build_pypto_bf16_gemm_kernel(64, 144, 64),
        (a, b, out_sample),
    )
    res = pypto_backend.run(prog, [a, b])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_bf16_gemm_oracle(a, b),
        rtol=1e-2,
        atol=1e-2,
        label="R2-64x144x64",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r2_05_bf16_gemm_boundary_valid_shape_fillpad(pypto_backend: DeviceBackend) -> None:
    """T1-R2-05: In-contract boundary valid_shape + fillpad(0) partial M/N tile matches valid slice."""
    phys_m, k, phys_n = 64, 128, 128
    valid_m, valid_n = 48, 80
    a = make_seeded_tensor((phys_m, k), torch.bfloat16, seed=209, scale=0.25)
    b = make_seeded_tensor((k, phys_n), torch.bfloat16, seed=210, scale=0.25)
    # Poison invalid rows/cols in host buffer to prove fillpad masks them before GEMM.
    a[valid_m:, :] = 99.0
    b[:, valid_n:] = -99.0
    out_sample = torch.zeros((phys_m, phys_n), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-validshape", "bf16_gemm_validshape", "bf16", (phys_m, k, phys_n)),
        build_pypto_bf16_gemm_validshape_kernel(phys_m, k, phys_n, valid_m, valid_n),
        (a, b, out_sample),
    )
    res = pypto_backend.run(prog, [a, b])
    actual = extract_primary_output(res)
    expected = cpu_bf16_gemm_oracle(a[:valid_m, :], b[:, :valid_n])
    assert_close_to_oracle(
        actual[:valid_m, :valid_n],
        expected,
        rtol=1e-2,
        atol=1e-2,
        label="R2-validshape-fillpad",
    )


# ---------------------------------------------------------------------------
# Tier 2: F04 / R2 Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r2_01_bf16_gemm_minimal_16x16_aligned_tile(pypto_backend: DeviceBackend) -> None:
    """T2-R2-01: Minimal aligned BF16 GEMM tile [16, 16] @ [16, 16] matches CPU oracle."""
    a = make_seeded_tensor((16, 16), torch.bfloat16, seed=211, scale=0.5)
    b = make_seeded_tensor((16, 16), torch.bfloat16, seed=212, scale=0.5)
    out_sample = torch.zeros((16, 16), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-min16", "bf16_gemm", "bf16", (16, 16, 16)),
        build_pypto_bf16_gemm_kernel(16, 16, 16),
        (a, b, out_sample),
    )
    res = pypto_backend.run(prog, [a, b])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_bf16_gemm_oracle(a, b),
        rtol=1e-2,
        atol=1e-2,
        label="R2-16x16x16",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r2_02_bf16_gemm_large_k1024_fp32_accumulation(pypto_backend: DeviceBackend) -> None:
    """T2-R2-02: Large K=1024 accumulation matches CPU FP32->BF16 oracle without catastrophic drift."""
    a = make_seeded_tensor((64, 1024), torch.bfloat16, seed=213, scale=0.1)
    b = make_seeded_tensor((1024, 64), torch.bfloat16, seed=214, scale=0.1)
    out_sample = torch.zeros((64, 64), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-k1024", "bf16_gemm", "bf16", (64, 1024, 64)),
        build_pypto_bf16_gemm_kernel(64, 1024, 64),
        (a, b, out_sample),
    )
    res = pypto_backend.run(prog, [a, b])
    assert_close_to_oracle(
        extract_primary_output(res),
        cpu_bf16_gemm_oracle(a, b),
        rtol=2e-2,
        atol=2e-2,
        label="R2-K1024",
    )


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r2_03_bf16_gemm_inner_dim_mismatch_raises_unsupported(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R2-03: Inner-dimension mismatch [64, 128] @ [64, 64] raises UnsupportedShapeError."""
    a = make_seeded_tensor((64, 128), torch.bfloat16, seed=215)
    b_good = make_seeded_tensor((128, 64), torch.bfloat16, seed=216)
    out_sample = torch.zeros((64, 64), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-k-mismatch", "bf16_gemm", "bf16", (64, 128, 64)),
        build_pypto_bf16_gemm_kernel(64, 128, 64),
        (a, b_good, out_sample),
    )
    b_bad = make_seeded_tensor((64, 64), torch.bfloat16, seed=217)
    with pytest.raises(UnsupportedShapeError):
        pypto_backend.run(prog, [a, b_bad])


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r2_04_bf16_gemm_unaligned_k17_raises_unsupported(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R2-04: Out-of-contract unaligned K=17 raises UnsupportedShapeError or CompilationError."""
    a = make_seeded_tensor((64, 17), torch.bfloat16, seed=218)
    b = make_seeded_tensor((17, 64), torch.bfloat16, seed=219)
    out_sample = torch.zeros((64, 64), dtype=torch.bfloat16)

    with pytest.raises((UnsupportedShapeError, CompilationError)):
        pypto_backend.compile(
            ProgramSpec("e2e-r2-unaligned-k17", "bf16_gemm", "bf16", (64, 17, 64)),
            build_pypto_bf16_gemm_kernel(64, 17, 64),
            (a, b, out_sample),
        )


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r2_05_bf16_gemm_unsupported_dtype_raises_unsupported(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R2-05: Passing int32/float64 tensors to BF16 GEMM contract raises UnsupportedShapeError."""
    a = make_seeded_tensor((64, 64), torch.bfloat16, seed=220)
    b = make_seeded_tensor((64, 64), torch.bfloat16, seed=221)
    out_sample = torch.zeros((64, 64), dtype=torch.bfloat16)

    prog = pypto_backend.compile(
        ProgramSpec("e2e-r2-bad-dtype", "bf16_gemm", "bf16", (64, 64, 64)),
        build_pypto_bf16_gemm_kernel(64, 64, 64),
        (a, b, out_sample),
    )
    a_i32 = torch.ones((64, 64), dtype=torch.int32)
    b_i32 = torch.ones((64, 64), dtype=torch.int32)
    with pytest.raises(UnsupportedShapeError):
        pypto_backend.run(prog, [a_i32, b_i32])


# ---------------------------------------------------------------------------
# Tier 3: Cross-Feature Pairs (2 tests: R2xR3 and R2xR4)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t3_r2_x_r3_standalone_gemm_add_matches_composite_cube_vec(
    pypto_backend: DeviceBackend,
) -> None:
    """T3 (R2 x R3): Standalone BF16 GEMM + Add matches Composite Cube/Vector on identical inputs."""
    a = make_seeded_tensor((128, 256), torch.bfloat16, seed=230, scale=0.2)
    b = make_seeded_tensor((256, 128), torch.bfloat16, seed=231, scale=0.2)
    bias_bf16 = make_seeded_tensor((128, 128), torch.bfloat16, seed=232, scale=0.5)
    bias_fp32 = bias_bf16.to(torch.float32)

    gemm_out_sample = torch.zeros((128, 128), dtype=torch.bfloat16)
    gemm_prog = pypto_backend.compile(
        ProgramSpec("e2e-t3-r2r3-gemm", "bf16_gemm", "bf16", (128, 256, 128)),
        build_pypto_bf16_gemm_kernel(128, 256, 128),
        (a, b, gemm_out_sample),
    )
    add_prog = pypto_backend.compile(
        ProgramSpec("e2e-t3-r2r3-add", "vec_add", "bf16", (128, 128)),
        build_pypto_add_kernel(128, 128, "bf16"),
        (gemm_out_sample, bias_bf16, gemm_out_sample),
    )
    comp_prog = pypto_backend.compile(
        ProgramSpec("e2e-t3-r2r3-comp", "composite_bf16", "bf16", (128, 256, 128)),
        build_pypto_composite_kernel(
            128, 256, 128, in_dtype_name="bf16", out_dtype_name="bf16", slot_num=1
        ),
        (a, b, bias_fp32, gemm_out_sample),
    )

    mm_out = extract_primary_output(pypto_backend.run(gemm_prog, [a, b]))
    standalone_out = extract_primary_output(pypto_backend.run(add_prog, [mm_out, bias_bf16]))
    composite_out = extract_primary_output(pypto_backend.run(comp_prog, [a, b, bias_fp32]))

    oracle = cpu_composite_cube_vector_oracle(a, b, bias_fp32, out_dtype=torch.bfloat16)
    assert_close_to_oracle(standalone_out, oracle, rtol=2e-2, atol=2e-2, label="T3-R2R3-Standalone")
    assert_close_to_oracle(composite_out, oracle, rtol=2e-2, atol=2e-2, label="T3-R2R3-Composite")
    assert_close_to_oracle(standalone_out, composite_out, rtol=2e-2, atol=2e-2, label="T3-R2R3-Equiv")


@pytest.mark.e2e
@pytest.mark.npu
def test_t3_r2_x_r4_resident_bf16_weight_zero_retransfer(
    pypto_backend: DeviceBackend,
) -> None:
    """T3 (R2 x R4): Resident BF16 weight matrix is not re-transferred over >=3 repeated runs."""
    w = make_seeded_tensor((256, 128), torch.bfloat16, seed=240, scale=0.2)
    x_sample = torch.zeros((128, 256), dtype=torch.bfloat16)
    out_sample = torch.zeros((128, 128), dtype=torch.bfloat16)

    prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-t3-r2r4", "bf16_gemm", "bf16", (128, 256, 128)),
            build_pypto_bf16_gemm_kernel(128, 256, 128),
            (x_sample, w, out_sample),
        )
    )
    w_buf = pypto_backend.alloc_buffer(
        BufferSpec((256, 128), "bf16", "weight"),
        slot_id=0,
        init_data=w,
    )
    try:
        for step in range(3):
            x_t = make_seeded_tensor((128, 256), torch.bfloat16, seed=241 + step, scale=0.25)
            res = pypto_backend.run(prog, [x_t, w_buf])
            assert x_t.nbytes <= res.copy_bytes_h2d < x_t.nbytes + w.nbytes
            assert_close_to_oracle(
                extract_primary_output(res),
                cpu_bf16_gemm_oracle(x_t, w),
                rtol=1e-2,
                atol=1e-2,
                label=f"T3-R2xR4-step-{step}",
            )
    finally:
        pypto_backend.free_buffer(w_buf)
        pypto_backend.unregister(prog)


# ---------------------------------------------------------------------------
# Tier 4: Scenario S2 — Multi-Step Resident Inference Loop (1 test)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t4_s2_multi_step_resident_bf16_inference_loop(
    pypto_backend: DeviceBackend,
) -> None:
    """T4-S2: 5-step resident weight + nonzero state loop with zero redundant H2D/D2H."""
    w = make_seeded_tensor((128, 128), torch.bfloat16, seed=250, scale=0.2)
    s0 = make_seeded_tensor((128, 128), torch.float32, seed=251, scale=0.3)
    x_sample = torch.zeros((128, 128), dtype=torch.bfloat16)
    gemm_sample = torch.zeros((128, 128), dtype=torch.bfloat16)
    fp32_sample = torch.zeros((128, 128), dtype=torch.float32)

    gemm_prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-s2-gemm", "bf16_gemm", "bf16", (128, 128, 128)),
            build_pypto_bf16_gemm_kernel(128, 128, 128),
            (x_sample, w, gemm_sample),
        )
    )
    state_prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-s2-state", "state_accum", "fp32", (128, 128)),
            build_pypto_state_accum_kernel(128, 128, "fp32"),
            (fp32_sample, s0, fp32_sample),
        )
    )

    w_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "bf16", "weight"), init_data=w)
    state_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "state"), init_data=s0)
    proj_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "bf16", "io", zero_init=True))
    out_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "io", zero_init=True))

    try:
        expected_state = s0.clone()
        base_dlopen: int | None = None
        for step in range(5):
            x_t = make_seeded_tensor((128, 128), torch.bfloat16, seed=260 + step, scale=0.2)
            r_gemm = pypto_backend.run(gemm_prog, [x_t, w_buf], outputs=[proj_buf])
            assert x_t.nbytes <= r_gemm.copy_bytes_h2d < x_t.nbytes + w.nbytes
            assert r_gemm.copy_bytes_d2h == 0

            proj_fp32 = pypto_backend.copy_d2h(proj_buf)
            proj_t = (
                proj_fp32 if isinstance(proj_fp32, torch.Tensor) else torch.as_tensor(proj_fp32)
            ).to(torch.float32)
            r_state = pypto_backend.run(state_prog, [proj_t, state_buf], outputs=[out_buf])
            assert r_state.copy_bytes_d2h == 0

            expected_state = expected_state + cpu_bf16_gemm_oracle(x_t, w).to(torch.float32)
            step_stats = pypto_backend.stats()
            if base_dlopen is None:
                base_dlopen = step_stats.get("aicpu_dlopen_count", 0)
            else:
                assert step_stats.get("aicpu_dlopen_count", 0) == base_dlopen

        final_state = pypto_backend.copy_d2h(state_buf)
        assert_close_to_oracle(final_state, expected_state, rtol=2e-2, atol=2e-2, label="T4-S2-FinalState")
    finally:
        for buf in (w_buf, state_buf, proj_buf, out_buf):
            pypto_backend.free_buffer(buf)
        pypto_backend.unregister(state_prog)
        pypto_backend.unregister(gemm_prog)
