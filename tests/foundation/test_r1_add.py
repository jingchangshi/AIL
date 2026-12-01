"""R1 NPU tests: PyPTO Add via PyPTOBackend on Card 2 vs independent CPU golden."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.dtypes import compute_numeric_metrics
from ail.backends.pypto.kernels import make_vec_add_kernel, vec_add_golden
from ail.contracts.backend import BufferSpec, ProgramSpec
from tests.foundation.conftest import get_git_head, write_evidence_json


@pytest.mark.npu
def test_r1_pypto_add_on_card2(
    npu_backend: PyPTOBackend,
    evidence_r1_r4_dir: Path,
) -> None:
    rows, cols = 128, 128
    seed = 101
    rtol, atol = 1e-5, 1e-5

    torch.manual_seed(seed)
    a = torch.randn((rows, cols), dtype=torch.float32)
    b = torch.randn((rows, cols), dtype=torch.float32)
    out = torch.zeros((rows, cols), dtype=torch.float32)
    golden = vec_add_golden(a, b)

    spec = ProgramSpec(
        program_id="r1_vec_add_128x128_fp32",
        kernel_name="vec_add_kernel",
        dtype="fp32",
        shape_bucket=(rows, cols),
    )
    prog = npu_backend.compile(spec, make_vec_add_kernel(rows, cols, dtype="fp32"), (a, b, out))
    prog = npu_backend.register(prog)
    assert prog.is_registered is True

    # Host-tensor run
    host_res = npu_backend.run(prog, [a, b], [out])
    assert host_res.copy_bytes_h2d == 2 * rows * cols * 4
    assert host_res.copy_bytes_d2h == rows * cols * 4
    torch.testing.assert_close(out, golden, rtol=rtol, atol=atol)
    host_metrics = compute_numeric_metrics(out, golden)

    # Resident buffer run (zero H2D/D2H during run)
    a_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io"), init_data=a)
    b_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io"), init_data=b)
    out_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io", zero_init=True))
    res_run = npu_backend.run(prog, [a_dev, b_dev], [out_dev])
    assert res_run.copy_bytes_h2d == 0
    assert res_run.copy_bytes_d2h == 0
    res_out = npu_backend.copy_d2h(out_dev)
    torch.testing.assert_close(res_out, golden, rtol=rtol, atol=atol)
    res_metrics = compute_numeric_metrics(res_out, golden)

    npu_backend.free_buffer(a_dev)
    npu_backend.free_buffer(b_dev)
    npu_backend.free_buffer(out_dev)

    write_evidence_json(
        evidence_r1_r4_dir,
        "r1_add.json",
        {
            "requirement": "R1",
            "status": "PASS",
            "exit_status": 0,
            "git_commit": get_git_head(),
            "execution_path": prog.execution_path,
            "compile_dir": prog.compile_dir,
            "shape": [rows, cols],
            "dtype": "fp32",
            "seed": seed,
            "tolerance": {"rtol": rtol, "atol": atol},
            "host_run": {
                "host_time_ms": host_res.host_time_ms,
                "copy_bytes_h2d": host_res.copy_bytes_h2d,
                "copy_bytes_d2h": host_res.copy_bytes_d2h,
                **host_metrics,
            },
            "resident_run": {
                "host_time_ms": res_run.host_time_ms,
                "copy_bytes_h2d": res_run.copy_bytes_h2d,
                "copy_bytes_d2h": res_run.copy_bytes_d2h,
                "metadata": res_run.metadata,
                **res_metrics,
            },
            "stats": dict(npu_backend.stats()),
        },
    )
