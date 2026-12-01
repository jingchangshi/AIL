"""R2 NPU tests: BF16 GEMM (aligned + boundary valid_shape + out-of-contract rejection)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.dtypes import compute_numeric_metrics
from ail.backends.pypto.kernels import (
    bf16_gemm_golden,
    make_bf16_gemm_aligned_kernel,
    make_bf16_gemm_boundary_kernel,
)
from ail.contracts.backend import ProgramSpec
from ail.contracts.errors import UnsupportedShapeError
from tests.foundation.conftest import get_git_head, write_evidence_json


@pytest.mark.npu
def test_r2_bf16_gemm_aligned_boundary_and_rejection(
    npu_backend: PyPTOBackend,
    evidence_r1_r4_dir: Path,
) -> None:
    rtol, atol = 2e-2, 2e-2

    # 1. Aligned BF16 GEMM: 128x128 @ 128x128 -> BF16
    m_a, k_a, n_a = 128, 128, 128
    seed_a = 202
    torch.manual_seed(seed_a)
    a_aligned = torch.randn((m_a, k_a), dtype=torch.bfloat16) * 0.25
    b_aligned = torch.randn((k_a, n_a), dtype=torch.bfloat16) * 0.25
    out_aligned = torch.zeros((m_a, n_a), dtype=torch.bfloat16)
    golden_aligned = bf16_gemm_golden(a_aligned, b_aligned, out_dtype="bf16")

    prog_aligned = npu_backend.compile(
        ProgramSpec("r2_bf16_gemm_aligned", "bf16_gemm_aligned", "bf16", (m_a, k_a, n_a)),
        make_bf16_gemm_aligned_kernel(m_a, k_a, n_a, out_dtype="bf16"),
        (a_aligned, b_aligned, out_aligned),
    )
    prog_aligned = npu_backend.register(prog_aligned)
    res_aligned = npu_backend.run(prog_aligned, [a_aligned, b_aligned], [out_aligned])
    torch.testing.assert_close(out_aligned, golden_aligned, rtol=rtol, atol=atol)
    metrics_aligned = compute_numeric_metrics(out_aligned, golden_aligned)

    # 2. In-contract boundary BF16 GEMM: 17x128 @ 128x24 -> BF16 (non-16 M and N)
    m_b, k_b, n_b = 17, 128, 24
    seed_b = 203
    torch.manual_seed(seed_b)
    a_bound = torch.randn((m_b, k_b), dtype=torch.bfloat16) * 0.25
    b_bound = torch.randn((k_b, n_b), dtype=torch.bfloat16) * 0.25
    out_bound = torch.zeros((m_b, n_b), dtype=torch.bfloat16)
    golden_bound = bf16_gemm_golden(a_bound, b_bound, out_dtype="bf16")

    prog_bound = npu_backend.compile(
        ProgramSpec("r2_bf16_gemm_boundary", "bf16_gemm_boundary", "bf16", (m_b, k_b, n_b)),
        make_bf16_gemm_boundary_kernel(m_b, k_b, n_b, out_dtype="bf16"),
        (a_bound, b_bound, out_bound),
    )
    prog_bound = npu_backend.register(prog_bound)
    res_bound = npu_backend.run(prog_bound, [a_bound, b_bound], [out_bound])
    torch.testing.assert_close(out_bound, golden_bound, rtol=rtol, atol=atol)
    metrics_bound = compute_numeric_metrics(out_bound, golden_bound)

    # 3. Explicit rejection outside contract
    rejected_cases: list[str] = []
    with pytest.raises(UnsupportedShapeError):
        make_bf16_gemm_boundary_kernel(17, 20, 24)
    rejected_cases.append("k_unaligned_20")

    with pytest.raises(UnsupportedShapeError):
        make_bf16_gemm_aligned_kernel(17, 64, 64)
    rejected_cases.append("aligned_kernel_non16_m17")

    with pytest.raises(UnsupportedShapeError):
        make_bf16_gemm_boundary_kernel(17, 64, 1)
    rejected_cases.append("n_equals_1")

    with pytest.raises(UnsupportedShapeError):
        npu_backend.run(
            prog_aligned,
            [torch.randn((m_a, 64), dtype=torch.bfloat16), b_aligned],
            [out_aligned],
        )
    rejected_cases.append("runtime_k_mismatch")

    with pytest.raises(UnsupportedShapeError):
        npu_backend.run(
            prog_aligned,
            [a_aligned.float(), b_aligned],
            [out_aligned],
        )
    rejected_cases.append("runtime_dtype_mismatch")

    write_evidence_json(
        evidence_r1_r4_dir,
        "r2_bf16_gemm.json",
        {
            "requirement": "R2",
            "status": "PASS",
            "exit_status": 0,
            "git_commit": get_git_head(),
            "tolerance": {"rtol": rtol, "atol": atol, "notes": "BF16 FIXPIPE RNE downcast"},
            "aligned": {
                "shape": [m_a, k_a, n_a],
                "dtype": "bf16",
                "seed": seed_a,
                "execution_path": prog_aligned.execution_path,
                "compile_dir": prog_aligned.compile_dir,
                "host_time_ms": res_aligned.host_time_ms,
                **metrics_aligned,
            },
            "boundary": {
                "shape": [m_b, k_b, n_b],
                "physical_box_m_n": [32, 32],
                "dtype": "bf16",
                "seed": seed_b,
                "execution_path": prog_bound.execution_path,
                "compile_dir": prog_bound.compile_dir,
                "host_time_ms": res_bound.host_time_ms,
                **metrics_bound,
            },
            "rejected_out_of_contract": rejected_cases,
            "stats": dict(npu_backend.stats()),
        },
    )
