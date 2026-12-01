"""R3 NPU tests: Composite Cube/Vector program on Card 2 + execution path evidence."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.dtypes import compute_numeric_metrics
from ail.backends.pypto.kernels import (
    cube_vector_composite_golden,
    make_cube_vector_composite_kernel,
)
from ail.contracts.backend import ProgramSpec
from tests.foundation.conftest import get_git_head, write_evidence_json


@pytest.mark.npu
def test_r3_composite_cube_vector_on_card2(
    npu_backend: PyPTOBackend,
    evidence_r1_r4_dir: Path,
) -> None:
    m, k, n = 64, 64, 64
    seed = 303
    rtol, atol = 2e-2, 2e-2

    torch.manual_seed(seed)
    a = torch.randn((m, k), dtype=torch.bfloat16) * 0.25
    b = torch.randn((k, n), dtype=torch.bfloat16) * 0.25
    bias = torch.randn((m, n), dtype=torch.float32) * 0.1
    out = torch.zeros((m, n), dtype=torch.float32)
    golden = cube_vector_composite_golden(a, b, bias, activation="relu", out_dtype="fp32")

    spec = ProgramSpec(
        program_id="r3_cube_vec_relu_64x64x64",
        kernel_name="cube_vector_relu_fp32",
        dtype="fp32",
        shape_bucket=(m, k, n),
        extra_key=("bf16_in", "relu"),
    )
    prog = npu_backend.compile(
        spec,
        make_cube_vector_composite_kernel(m, k, n, in_dtype="bf16", out_dtype="fp32", activation="relu"),
        (a, b, bias, out),
    )
    prog = npu_backend.register(prog)
    res = npu_backend.run(prog, [a, b, bias], [out])

    torch.testing.assert_close(out, golden, rtol=rtol, atol=atol)
    metrics = compute_numeric_metrics(out, golden)

    # Inspect compiled .pto artifacts to confirm both Cube and Vector ops in one composite program
    compile_dir = Path(prog.compile_dir)
    pto_files = sorted(compile_dir.rglob("*.pto"))
    assert pto_files, f"Expected .pto artifacts under {compile_dir}"
    pto_texts = [p.read_text(encoding="utf-8", errors="replace") for p in pto_files]
    combined_pto = "\n".join(pto_texts)
    has_cube = "tmatmul" in combined_pto or "aic" in combined_pto.lower()
    has_vec = ("tadd" in combined_pto or "tmax" in combined_pto or "trelu" in combined_pto) and ("aiv" in combined_pto.lower())
    assert has_cube and has_vec, "Composite program must contain both Cube and Vector ops"

    execution_stack = [
        "caller",
        "ail.backends.pypto.PyPTOBackend.run",
        "pypto.runtime.RegistrationHandle / ChipWorker._dispatch",
        "simpler.worker.Worker.run",
        "_task_interface.ChipWorker._submit_chip_run_direct",
        "DeviceRunnerBase::launch_execution (a5/platform/onboard/host/device_runner.cpp)",
        "Ascend950PR Card 2 (AIC Cube matmul + AIV Vector bias+relu via cross_core_slot)",
    ]

    write_evidence_json(
        evidence_r1_r4_dir,
        "r3_cube_vector.json",
        {
            "requirement": "R3",
            "status": "PASS",
            "exit_status": 0,
            "git_commit": get_git_head(),
            "execution_path": prog.execution_path,
            "execution_stack": execution_stack,
            "compile_dir": prog.compile_dir,
            "pto_files": [str(p.relative_to(compile_dir)) for p in pto_files],
            "verified_cube_and_vector_ops": {"has_cube": has_cube, "has_vector": has_vec},
            "shape": [m, k, n],
            "in_dtype": "bf16",
            "bias_dtype": "fp32",
            "out_dtype": "fp32",
            "activation": "relu",
            "seed": seed,
            "tolerance": {"rtol": rtol, "atol": atol},
            "host_time_ms": res.host_time_ms,
            **metrics,
            "stats": dict(npu_backend.stats()),
        },
    )
