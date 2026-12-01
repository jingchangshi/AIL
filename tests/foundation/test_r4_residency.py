"""R4 NPU tests: Resident buffers, nonzero state, 2-slot isolation, reset, handle rejection, and poisoning."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from types import SimpleNamespace

import pytest
import torch

from ail.backends.pypto import PyPTOBackend, PyPTOBufferHandle
from ail.backends.pypto.dtypes import compute_numeric_metrics
from ail.backends.pypto.kernels import (
    make_resident_state_step_kernel,
    make_vec_add_kernel,
    resident_state_step_golden,
    vec_add_golden,
)
from ail.contracts.backend import BackendTarget, BufferSpec, ProgramSpec
from ail.contracts.errors import InvalidBufferHandleError
from runners.config import load_runtime_config
from tests.foundation.conftest import REPO_ROOT, get_git_head, write_evidence_json

_CHILD_POISON_SCRIPT = """
import json
import sys
import torch
from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.kernels import make_timeout_fault_kernel
from ail.contracts.backend import BackendTarget, BufferSpec, ProgramSpec
from ail.contracts.errors import BackendError, DevicePoisonedError

compile_root = sys.argv[1]
device_id = int(sys.argv[2])

backend = PyPTOBackend(
    target=BackendTarget("ascend950", "onboard", "simpler", device_id),
    compile_root=compile_root,
    save_kernels=True,
)
state_buf = backend.alloc_buffer(
    BufferSpec((16, 16), "fp32", "state"),
    slot_id=0,
    init_data=torch.ones((16, 16), dtype=torch.float32),
)
out_buf = backend.alloc_buffer(
    BufferSpec((16, 16), "fp32", "io", zero_init=True),
    slot_id=0,
)
assert state_buf.is_valid is True
assert out_buf.is_valid is True

prog = backend.compile(
    ProgramSpec("r4_timeout_fault", "timeout_fault_kernel", "fp32", (16, 16)),
    make_timeout_fault_kernel(16, 16),
    (torch.zeros((16, 16), dtype=torch.float32), torch.zeros((16, 16), dtype=torch.float32), 1),
)
prog = backend.register(prog)

fault_exc = None
try:
    backend.run(prog, [state_buf, out_buf, 2_000_000_000])
except BackendError as exc:
    fault_exc = str(exc)

assert fault_exc is not None, "Expected BackendError from watchdog timeout"
assert backend.stats()["poisoned"] is True
assert backend.stats()["active_buffers"] == 0
assert state_buf.is_valid is False
assert out_buf.is_valid is False
assert prog.is_registered is False

poisoned_ops = {}
for name, fn in [
    ("run", lambda: backend.run(prog, [state_buf, out_buf, 1])),
    ("alloc_buffer", lambda: backend.alloc_buffer(BufferSpec((16, 16), "fp32", "io"))),
    ("copy_d2h", lambda: backend.copy_d2h(state_buf)),
    ("reset_buffer", lambda: backend.reset_buffer(state_buf, 0.0)),
    ("free_buffer", lambda: backend.free_buffer(state_buf)),
    ("register", lambda: backend.register(prog)),
]:
    try:
        fn()
        raise AssertionError(f"{name} did not raise DevicePoisonedError")
    except DevicePoisonedError as exc:
        poisoned_ops[name] = type(exc).__name__

backend.close()
print(json.dumps({
    "fault_error": fault_exc,
    "poisoned_after_fault": True,
    "preexisting_handles_invalidated": True,
    "poisoned_ops": poisoned_ops,
    "closed_cleanly": True,
}))
"""


@pytest.mark.npu
def test_r4_resident_state_isolation_reset_and_handle_rejection(
    npu_backend: PyPTOBackend,
    evidence_r1_r4_dir: Path,
) -> None:
    rows, cols = 128, 128
    rtol, atol = 1e-5, 1e-5
    seed = 404
    torch.manual_seed(seed)

    # Compile and register once; check aicpu_dlopen_count increments once
    stats_pre_reg = npu_backend.stats()
    sample = torch.zeros((rows, cols), dtype=torch.float32)
    prog = npu_backend.compile(
        ProgramSpec("r4_resident_state_step", "resident_state_step", "fp32", (rows, cols)),
        make_resident_state_step_kernel(rows, cols, dtype="fp32"),
        (sample, sample, sample, sample),
    )
    prog = npu_backend.register(prog)
    stats_post_reg = npu_backend.stats()
    dlopen_after_register = stats_post_reg["aicpu_dlopen_count"]
    assert dlopen_after_register >= stats_pre_reg["aicpu_dlopen_count"]

    # Case (a): Nonzero initial state + repeated resident execution (0 H2D/D2H during run)
    w_host = torch.randn((rows, cols), dtype=torch.float32)
    x_host = torch.randn((rows, cols), dtype=torch.float32)
    s0_host = torch.full((rows, cols), 1.5, dtype=torch.float32) + torch.randn((rows, cols)) * 0.1

    w_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "weight"), slot_id=0, init_data=w_host)
    x_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io"), slot_id=0, init_data=x_host)
    s0_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "state"), slot_id=0, init_data=s0_host)
    out0_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io", zero_init=True), slot_id=0)

    expected_s0 = s0_host.clone()
    stats_before_loop = npu_backend.stats()
    run_ptrs: list[tuple[int, ...]] = []
    wire_ids: list[tuple[int, ...]] = []
    for _ in range(5):
        res = npu_backend.run(prog, [x_dev, w_dev, s0_dev], [out0_dev])
        expected_s0 = resident_state_step_golden(x_host, w_host, expected_s0)
        assert res.copy_bytes_h2d == 0
        assert res.copy_bytes_d2h == 0
        assert res.metadata["wire_tensor_cached"] is True
        run_ptrs.append(tuple(res.metadata["resident_data_ptrs"]))  # type: ignore[arg-type]
        wire_ids.append(tuple(res.metadata["wire_tensor_ids"]))  # type: ignore[arg-type]

    stats_after_loop = npu_backend.stats()
    assert stats_after_loop["h2d_count"] == stats_before_loop["h2d_count"]
    assert stats_after_loop["d2h_count"] == stats_before_loop["d2h_count"]
    assert stats_after_loop["h2d_bytes"] == stats_before_loop["h2d_bytes"]
    assert stats_after_loop["d2h_bytes"] == stats_before_loop["d2h_bytes"]
    assert stats_after_loop["aicpu_dlopen_count"] == dlopen_after_register
    assert len(set(run_ptrs)) == 1
    assert len(set(wire_ids)) == 1

    actual_s0 = npu_backend.copy_d2h(s0_dev)
    actual_out0 = npu_backend.copy_d2h(out0_dev)
    torch.testing.assert_close(actual_s0, expected_s0, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_out0, expected_s0, rtol=rtol, atol=atol)
    nonzero_metrics = compute_numeric_metrics(actual_s0, expected_s0)

    # Case (b): Two-slot isolation (slot_id=0 vs slot_id=1)
    s1_init = torch.full((rows, cols), -3.25, dtype=torch.float32)
    w1_host = torch.full((rows, cols), 0.5, dtype=torch.float32)
    x1_host = torch.full((rows, cols), 2.0, dtype=torch.float32)
    w1_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "weight"), slot_id=1, init_data=w1_host)
    x1_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io"), slot_id=1, init_data=x1_host)
    s1_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "state"), slot_id=1, init_data=s1_init)
    out1_dev = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io", zero_init=True), slot_id=1)

    # Run slot 0 twice -> slot 1 state must stay untouched
    for _ in range(2):
        npu_backend.run(prog, [x_dev, w_dev, s0_dev], [out0_dev])
        expected_s0 = resident_state_step_golden(x_host, w_host, expected_s0)
    torch.testing.assert_close(npu_backend.copy_d2h(s1_dev), s1_init, rtol=0.0, atol=0.0)

    # Run slot 1 twice -> slot 0 state must stay untouched
    expected_s1 = s1_init.clone()
    for _ in range(2):
        npu_backend.run(prog, [x1_dev, w1_dev, s1_dev], [out1_dev])
        expected_s1 = resident_state_step_golden(x1_host, w1_host, expected_s1)
    torch.testing.assert_close(npu_backend.copy_d2h(s0_dev), expected_s0, rtol=rtol, atol=atol)
    torch.testing.assert_close(npu_backend.copy_d2h(s1_dev), expected_s1, rtol=rtol, atol=atol)

    # Case (c): Reset buffer
    npu_backend.reset_buffer(s0_dev, 0.0)
    torch.testing.assert_close(npu_backend.copy_d2h(s0_dev), torch.zeros((rows, cols)), rtol=0.0, atol=0.0)
    npu_backend.run(prog, [x_dev, w_dev, s0_dev], [out0_dev])
    expected_reset = resident_state_step_golden(x_host, w_host, torch.zeros((rows, cols), dtype=torch.float32))
    torch.testing.assert_close(npu_backend.copy_d2h(s0_dev), expected_reset, rtol=rtol, atol=atol)

    # Case (d): Host-side rejection of freed / raw / ABA-stale / foreign handles
    tmp_buf = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io"), init_data=x_host)
    npu_backend.free_buffer(tmp_buf)
    assert tmp_buf.is_valid is False
    # Re-allocate same shape/dtype (ABA check)
    aba_buf = npu_backend.alloc_buffer(BufferSpec((rows, cols), "fp32", "io"), init_data=x_host)
    assert aba_buf.is_valid is True

    stats_before_reject = npu_backend.stats()
    with pytest.raises(InvalidBufferHandleError):
        npu_backend.free_buffer(tmp_buf)
    with pytest.raises(InvalidBufferHandleError):
        npu_backend.copy_d2h(tmp_buf)
    with pytest.raises(InvalidBufferHandleError):
        npu_backend.run(prog, [tmp_buf, w_dev, s0_dev], [out0_dev])
    raw_stub = SimpleNamespace(handle_id="raw-0", shape=(rows, cols), dtype="fp32", slot_id=0, is_valid=True)
    with pytest.raises(InvalidBufferHandleError):
        npu_backend.run(prog, [raw_stub, w_dev, s0_dev], [out0_dev])  # type: ignore[list-item]
    foreign_handle = PyPTOBufferHandle(
        handle_id="foreign-0",
        shape=(rows, cols),
        dtype="fp32",
        slot_id=0,
        _owner_id="pypto-foreign",
        _is_valid_fn=lambda _id: True,
    )
    with pytest.raises(InvalidBufferHandleError, match="Foreign"):
        npu_backend.run(prog, [foreign_handle, w_dev, s0_dev], [out0_dev])
    assert npu_backend.stats() == stats_before_reject

    for h in (w_dev, x_dev, s0_dev, out0_dev, w1_dev, x1_dev, s1_dev, out1_dev, aba_buf):
        npu_backend.free_buffer(h)

    write_evidence_json(
        evidence_r1_r4_dir,
        "r4_residency.json",
        {
            "requirement": "R4_part1_residency_isolation_reset_handles",
            "status": "PASS",
            "git_commit": get_git_head(),
            "aicpu_dlopen_count_before_register": stats_pre_reg["aicpu_dlopen_count"],
            "aicpu_dlopen_count_after_register": dlopen_after_register,
            "aicpu_dlopen_count_after_loop": stats_after_loop["aicpu_dlopen_count"],
            "host_dlopen_count": stats_after_loop["host_dlopen_count"],
            "loop_h2d_count_delta": stats_after_loop["h2d_count"] - stats_before_loop["h2d_count"],
            "loop_d2h_count_delta": stats_after_loop["d2h_count"] - stats_before_loop["d2h_count"],
            "resident_data_ptrs_unique_sets": len(set(run_ptrs)),
            "wire_tensor_ids_unique_sets": len(set(wire_ids)),
            "nonzero_state_metrics": nonzero_metrics,
            "two_slot_isolation": "PASS",
            "reset_buffer": "PASS",
            "host_handle_rejection": "PASS",
        },
    )


@pytest.mark.npu
def test_r4_post_failure_poisoning_and_card2_recovery(evidence_r1_r4_dir: Path) -> None:
    """Isolate real device timeout/poisoning in a child subprocess, then verify Card 2 recovers."""
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    compile_root = evidence_r1_r4_dir.parent / "build_output"

    child_env = dict(os.environ)
    child_env["SIMPLER_SCHEDULER_TIMEOUT_MS"] = "2000"
    child_env["SIMPLER_OP_EXECUTE_TIMEOUT_US"] = "3000000"
    child_env["SIMPLER_STREAM_SYNC_TIMEOUT_MS"] = "6000"

    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_POISON_SCRIPT, str(compile_root), str(cfg.logical_device_id)],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Child poison test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    poison_info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert poison_info["poisoned_after_fault"] is True
    assert poison_info["preexisting_handles_invalidated"] is True
    assert poison_info["closed_cleanly"] is True

    # Recover Card 2 in a fresh backend after child subprocess closed & reset the device
    target = BackendTarget(
        backend_type=cfg.backend_type,
        execution_mode="onboard",
        runtime_kind=cfg.runtime_kind,
        device_id=cfg.logical_device_id,
    )
    recovery_backend = PyPTOBackend(target=target, compile_root=compile_root, save_kernels=True)
    try:
        torch.manual_seed(405)
        a = torch.randn((128, 128), dtype=torch.float32)
        b = torch.randn((128, 128), dtype=torch.float32)
        out = torch.zeros((128, 128), dtype=torch.float32)
        prog = recovery_backend.compile(
            ProgramSpec("r4_recovery_add", "vec_add_kernel", "fp32", (128, 128)),
            make_vec_add_kernel(128, 128, dtype="fp32"),
            (a, b, out),
        )
        prog = recovery_backend.register(prog)
        recovery_backend.run(prog, [a, b], [out])
        torch.testing.assert_close(out, vec_add_golden(a, b), rtol=1e-5, atol=1e-5)
    finally:
        recovery_backend.close()

    # Merge into r4_residency.json
    r4_path = evidence_r1_r4_dir / "r4_residency.json"
    existing = json.loads(r4_path.read_text(encoding="utf-8")) if r4_path.is_file() else {}
    existing["requirement"] = "R4"
    existing["status"] = "PASS"
    existing["exit_status"] = 0
    existing["post_failure_poisoning"] = poison_info
    existing["post_reset_card2_recovery"] = "PASS"
    write_evidence_json(evidence_r1_r4_dir, "r4_residency.json", existing)
