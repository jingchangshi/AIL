"""E2E tests for R4 (Residency, Isolation, Handle Safety, Poisoning) + R3xR4, R4xT0, S3, S4."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch

from ail.contracts import (
    AILError,
    BackendError,
    BufferHandle,
    BufferSpec,
    DeviceBackend,
    DevicePoisonedError,
    InvalidBufferHandleError,
    ProgramSpec,
)
from tests.e2e.conftest import (
    REPO_ROOT,
    assert_close_to_oracle,
    build_pypto_add_kernel,
    build_pypto_composite_kernel,
    build_pypto_state_accum_kernel,
    build_sanitized_subprocess_env,
    cpu_add_oracle,
    cpu_composite_cube_vector_oracle,
    extract_primary_output,
    make_seeded_tensor,
)


def _trigger_controlled_device_failure(backend: DeviceBackend) -> None:
    """Trigger a controlled runtime execution failure that poisons the worker."""
    import pypto.language as pl

    @pl.jit
    def runtime_fault_kernel(
        a: pl.Tensor[[64, 64], pl.FP32],
        idx: pl.INDEX,
        out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
    ) -> object:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="e2e_fault"):
            tile = pl.load(a, [idx, 0], [64, 64])
            pl.store(tile, [0, 0], out)
        return out

    a = make_seeded_tensor((64, 64), torch.float32, seed=499)
    out = torch.zeros((64, 64), dtype=torch.float32)
    prog = backend.compile(
        ProgramSpec("e2e-r4-fault", "runtime_fault", "fp32", (64, 64)),
        runtime_fault_kernel,
        (a, 0, out),
    )
    # Trigger out-of-bounds/runtime fault via invalid negative/huge runtime scalar or device fault
    with pytest.raises(BackendError):
        backend.run(prog, [a, 10**9])


def _run_r4_subprocess(tmp_path: Path, script: str, *, name: str) -> dict[str, Any]:
    """Run an opaque-box R4 fault-isolation step in a child process (Simpler TeardownProof)."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not visible:
        pytest.skip("ASCEND_RT_VISIBLE_DEVICES is empty; NPU execution skipped.")

    ev_dir = tmp_path / f"ev_{name}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    env = build_sanitized_subprocess_env(
        ev_dir,
        visible_devices=visible,
        extra_env={
            "SIMPLER_SCHEDULER_TIMEOUT_MS": "2000",
            "SIMPLER_OP_EXECUTE_TIMEOUT_US": "3000000",
            "SIMPLER_STREAM_SYNC_TIMEOUT_MS": "6000",
        },
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"R4 child subprocess {name!r} failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    assert lines, f"R4 child subprocess {name!r} produced no JSON output"
    return dict(json.loads(lines[-1]))


# ---------------------------------------------------------------------------
# Tier 1: F06 / R4 Isolated Happy-Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r4_01_register_repeated_run_and_unregister_weight_residency(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R4-01: register + 5 repeated runs with resident weight + unregister matches CPU oracle."""
    w = make_seeded_tensor((64, 64), torch.float32, seed=401)
    x_sample = torch.zeros((64, 64), dtype=torch.float32)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    compiled = pypto_backend.compile(
        ProgramSpec("e2e-r4-reg", "vec_add", "fp32", (64, 64)),
        build_pypto_add_kernel(64, 64, "fp32"),
        (x_sample, w, out_sample),
    )
    reg = pypto_backend.register(compiled)
    assert reg.is_registered is True

    w_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "weight"), init_data=w)
    try:
        for step in range(5):
            x = make_seeded_tensor((64, 64), torch.float32, seed=410 + step)
            res = pypto_backend.run(reg, [x, w_buf])
            assert_close_to_oracle(
                extract_primary_output(res),
                cpu_add_oracle(x, w),
                rtol=1e-5,
                atol=1e-5,
                label=f"R4-step-{step}",
            )
    finally:
        pypto_backend.free_buffer(w_buf)
        pypto_backend.unregister(reg)

    re_reg = pypto_backend.register(compiled)
    assert re_reg.is_registered is True
    try:
        x_re = make_seeded_tensor((64, 64), torch.float32, seed=415)
        res_re = pypto_backend.run(re_reg, [x_re, w])
        assert_close_to_oracle(
            extract_primary_output(res_re),
            cpu_add_oracle(x_re, w),
            rtol=1e-5,
            atol=1e-5,
            label="R4-re-register",
        )
    finally:
        pypto_backend.unregister(re_reg)


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r4_02_zero_redundant_h2d_d2h_and_stable_aicpu_dlopen_count(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R4-02: Prove resident weight/output incur zero redundant H2D/D2H and stable dlopen."""
    w = make_seeded_tensor((128, 128), torch.float32, seed=402)
    x_sample = torch.zeros((128, 128), dtype=torch.float32)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-r4-residency", "vec_add", "fp32", (128, 128)),
            build_pypto_add_kernel(128, 128, "fp32"),
            (x_sample, w, out_sample),
        )
    )
    w_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "weight"), init_data=w)
    x_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "io", zero_init=True))
    out_buf = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "io", zero_init=True))

    try:
        x0 = make_seeded_tensor((128, 128), torch.float32, seed=403)
        pypto_backend.copy_h2d(x_buf, x0)
        stats_before = pypto_backend.stats()

        res1 = pypto_backend.run(prog, [x_buf, w_buf], outputs=[out_buf])
        assert res1.copy_bytes_h2d == 0
        assert res1.copy_bytes_d2h == 0
        stats_after_1 = pypto_backend.stats()

        res2 = pypto_backend.run(prog, [x_buf, w_buf], outputs=[out_buf])
        assert res2.copy_bytes_h2d == 0
        assert res2.copy_bytes_d2h == 0
        stats_after_2 = pypto_backend.stats()

        assert stats_after_1["h2d_count"] == stats_before["h2d_count"]
        assert stats_after_2["h2d_count"] == stats_after_1["h2d_count"]
        assert stats_after_1["d2h_count"] == stats_before["d2h_count"]
        assert stats_after_2["d2h_count"] == stats_after_1["d2h_count"]
        assert stats_after_2["aicpu_dlopen_count"] == stats_after_1["aicpu_dlopen_count"]

        out_host = pypto_backend.copy_d2h(out_buf)
        assert_close_to_oracle(out_host, cpu_add_oracle(x0, w), rtol=1e-5, atol=1e-5)
    finally:
        for buf in (w_buf, x_buf, out_buf):
            pypto_backend.free_buffer(buf)
        pypto_backend.unregister(prog)


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r4_03_nonzero_initial_state_accumulates_across_steps(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R4-03: Nonzero initial state S0 accumulates S0 + 3*dS across 3 consecutive runs."""
    s0 = make_seeded_tensor((64, 64), torch.float32, seed=420, scale=1.0)
    ds = make_seeded_tensor((64, 64), torch.float32, seed=421, scale=0.25)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-r4-state", "state_accum", "fp32", (64, 64)),
            build_pypto_state_accum_kernel(64, 64, "fp32"),
            (ds, s0, out_sample),
        )
    )
    state_buf = pypto_backend.alloc_buffer(
        BufferSpec((64, 64), "fp32", "state"),
        slot_id=0,
        init_data=s0,
    )
    out_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io", zero_init=True))

    try:
        for _ in range(3):
            res = pypto_backend.run(prog, [ds, state_buf], outputs=[out_buf])
            assert res.copy_bytes_d2h == 0

        final_state = pypto_backend.copy_d2h(state_buf)
        assert_close_to_oracle(final_state, s0 + 3.0 * ds, rtol=1e-5, atol=1e-5, label="R4-StateAccum")
    finally:
        pypto_backend.free_buffer(state_buf)
        pypto_backend.free_buffer(out_buf)
        pypto_backend.unregister(prog)


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r4_04_two_slot_state_isolation_bit_exact(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R4-04: Two-slot isolation preserves un-updated slot state bit-exact."""
    s0_a = make_seeded_tensor((64, 64), torch.float32, seed=430)
    s0_b = make_seeded_tensor((64, 64), torch.float32, seed=431)
    ds_a = make_seeded_tensor((64, 64), torch.float32, seed=432)
    ds_b = make_seeded_tensor((64, 64), torch.float32, seed=433)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-r4-2slot", "state_accum", "fp32", (64, 64)),
            build_pypto_state_accum_kernel(64, 64, "fp32"),
            (ds_a, s0_a, out_sample),
        )
    )
    slot0 = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "state"), slot_id=0, init_data=s0_a)
    slot1 = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "state"), slot_id=1, init_data=s0_b)
    out_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io", zero_init=True))

    try:
        pypto_backend.run(prog, [ds_a, slot0], outputs=[out_buf])
        assert_close_to_oracle(pypto_backend.copy_d2h(slot0), s0_a + ds_a, rtol=1e-5, atol=1e-5)
        slot1_after_0 = torch.as_tensor(pypto_backend.copy_d2h(slot1))
        assert torch.equal(slot1_after_0, s0_b), "Slot 1 mutated when updating Slot 0"

        pypto_backend.run(prog, [ds_b, slot1], outputs=[out_buf])
        assert_close_to_oracle(pypto_backend.copy_d2h(slot1), s0_b + ds_b, rtol=1e-5, atol=1e-5)
        slot0_after_1 = torch.as_tensor(pypto_backend.copy_d2h(slot0))
        assert_close_to_oracle(slot0_after_1, s0_a + ds_a, rtol=1e-5, atol=1e-5)
    finally:
        for buf in (slot0, slot1, out_buf):
            pypto_backend.free_buffer(buf)
        pypto_backend.unregister(prog)


@pytest.mark.e2e
@pytest.mark.npu
def test_t1_r4_05_reset_buffer_zero_and_nonzero_values(
    pypto_backend: DeviceBackend,
) -> None:
    """T1-R4-05: reset_buffer(0.0) and reset_buffer(2.5) reset device memory accurately."""
    s0 = make_seeded_tensor((64, 64), torch.float32, seed=440)
    ds = make_seeded_tensor((64, 64), torch.float32, seed=441)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-r4-reset", "state_accum", "fp32", (64, 64)),
            build_pypto_state_accum_kernel(64, 64, "fp32"),
            (ds, s0, out_sample),
        )
    )
    buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "state"), init_data=s0)
    out_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io", zero_init=True))

    try:
        pypto_backend.reset_buffer(buf, 0.0)
        assert torch.equal(torch.as_tensor(pypto_backend.copy_d2h(buf)), torch.zeros_like(s0))

        pypto_backend.reset_buffer(buf, 2.5)
        assert torch.equal(torch.as_tensor(pypto_backend.copy_d2h(buf)), torch.full_like(s0, 2.5))

        pypto_backend.run(prog, [ds, buf], outputs=[out_buf])
        assert_close_to_oracle(pypto_backend.copy_d2h(buf), 2.5 + ds, rtol=1e-5, atol=1e-5)
    finally:
        pypto_backend.free_buffer(buf)
        pypto_backend.free_buffer(out_buf)
        pypto_backend.unregister(prog)


# ---------------------------------------------------------------------------
# Tier 2: F06 / R4 Boundary / Negative (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r4_01_freed_handle_rejected_before_device_submit(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R4-01: Freed BufferHandle raises InvalidBufferHandleError on host before device submit."""
    x = make_seeded_tensor((64, 64), torch.float32, seed=450)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r4-freed", "vec_add", "fp32", (64, 64)),
        build_pypto_add_kernel(64, 64, "fp32"),
        (x, x, out_sample),
    )
    freed = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "weight"), init_data=x)
    pypto_backend.free_buffer(freed)
    assert freed.is_valid is False

    stats_before = pypto_backend.stats()
    with pytest.raises(InvalidBufferHandleError):
        pypto_backend.run(prog, [x, freed])
    with pytest.raises(InvalidBufferHandleError):
        pypto_backend.copy_h2d(freed, x)
    with pytest.raises(InvalidBufferHandleError):
        pypto_backend.copy_d2h(freed)
    with pytest.raises(InvalidBufferHandleError):
        pypto_backend.reset_buffer(freed, 0.0)
    with pytest.raises(InvalidBufferHandleError):
        pypto_backend.free_buffer(freed)

    stats_after = pypto_backend.stats()
    assert stats_after["h2d_count"] == stats_before["h2d_count"]
    assert stats_after["d2h_count"] == stats_before["d2h_count"]


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r4_02_raw_forged_handle_rejected_before_device_submit(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R4-02: Raw forged BufferHandle object raises InvalidBufferHandleError."""

    class ForgedHandle:
        handle_id = "forged-000"
        shape = (64, 64)
        dtype = "fp32"
        slot_id = 0
        is_valid = True

    forged = ForgedHandle()
    assert isinstance(forged, BufferHandle)

    x = make_seeded_tensor((64, 64), torch.float32, seed=451)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)
    prog = pypto_backend.compile(
        ProgramSpec("e2e-r4-raw", "vec_add", "fp32", (64, 64)),
        build_pypto_add_kernel(64, 64, "fp32"),
        (x, x, out_sample),
    )

    with pytest.raises(InvalidBufferHandleError):
        pypto_backend.run(prog, [x, forged])
    with pytest.raises(InvalidBufferHandleError):
        pypto_backend.copy_d2h(forged)
    with pytest.raises(InvalidBufferHandleError):
        pypto_backend.free_buffer(forged)


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r4_03_aba_stale_handle_rejected_without_corrupting_new_buffer(
    pypto_backend: DeviceBackend,
) -> None:
    """T2-R4-03: ABA stale handle rejected with InvalidBufferHandleError without corrupting h2."""
    d1 = make_seeded_tensor((64, 64), torch.float32, seed=452)
    d2 = make_seeded_tensor((64, 64), torch.float32, seed=453)
    spec = BufferSpec((64, 64), "fp32", "state")

    h1 = pypto_backend.alloc_buffer(spec, init_data=d1)
    pypto_backend.free_buffer(h1)
    h2 = pypto_backend.alloc_buffer(spec, init_data=d2)

    try:
        with pytest.raises(InvalidBufferHandleError):
            pypto_backend.reset_buffer(h1, 99.0)
        with pytest.raises(InvalidBufferHandleError):
            pypto_backend.copy_d2h(h1)

        assert h2.is_valid is True
        assert torch.equal(torch.as_tensor(pypto_backend.copy_d2h(h2)), d2)
    finally:
        pypto_backend.free_buffer(h2)


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r4_04_foreign_backend_handle_rejected(
    make_pypto_backend: Callable[..., DeviceBackend],
) -> None:
    """T2-R4-04: Handle allocated by backend1 is rejected by backend2 with InvalidBufferHandleError."""
    x = make_seeded_tensor((64, 64), torch.float32, seed=454)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    b1 = make_pypto_backend()
    h_b1 = b1.alloc_buffer(BufferSpec((64, 64), "fp32", "weight"), init_data=x)
    assert h_b1.is_valid is True
    b1.close()

    b2 = make_pypto_backend()
    prog2 = b2.compile(
        ProgramSpec("e2e-r4-foreign", "vec_add", "fp32", (64, 64)),
        build_pypto_add_kernel(64, 64, "fp32"),
        (x, x, out_sample),
    )
    h_b2 = b2.alloc_buffer(BufferSpec((64, 64), "fp32", "weight"), init_data=x)
    try:
        with pytest.raises(InvalidBufferHandleError, match="Foreign"):
            b2.run(prog2, [x, h_b1])
        with pytest.raises(InvalidBufferHandleError, match="Foreign"):
            b2.copy_d2h(h_b1)
        with pytest.raises(InvalidBufferHandleError, match="Foreign"):
            b2.free_buffer(h_b1)
        assert h_b2.is_valid is True
        assert torch.equal(torch.as_tensor(b2.copy_d2h(h_b2)), x)
    finally:
        b2.free_buffer(h_b2)


@pytest.mark.e2e
@pytest.mark.npu
def test_t2_r4_05_post_failure_device_poisoned_error_and_close(tmp_path: Path) -> None:
    """T2-R4-05: Device failure poisons backend; subsequent calls raise DevicePoisonedError."""
    script = """
import json
import torch
from ail.contracts import BackendTarget, BufferSpec, DevicePoisonedError, ProgramSpec
from tests.e2e.conftest import build_pypto_add_kernel, make_seeded_tensor, resolve_pypto_backend
from tests.e2e.test_r4_residency_and_lifecycle import _trigger_controlled_device_failure

backend = resolve_pypto_backend(BackendTarget("ascend950", "onboard", "simpler", 0))
x = make_seeded_tensor((64, 64), torch.float32, seed=455)
out_sample = torch.zeros((64, 64), dtype=torch.float32)

healthy_prog = backend.compile(
    ProgramSpec("e2e-r4-healthy-before-poison", "vec_add", "fp32", (64, 64)),
    build_pypto_add_kernel(64, 64, "fp32"),
    (x, x, out_sample),
)
buf = backend.alloc_buffer(BufferSpec((64, 64), "fp32", "state"), init_data=x)

_trigger_controlled_device_failure(backend)
assert backend.stats().get("poisoned") is True

for op in (
    lambda: backend.run(healthy_prog, [x, buf]),
    lambda: backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io")),
    lambda: backend.copy_h2d(buf, x),
    lambda: backend.reset_buffer(buf, 0.0),
):
    try:
        op()
    except DevicePoisonedError:
        pass
    else:
        raise AssertionError("Expected DevicePoisonedError")

backend.close()
print(json.dumps({"poisoned": True, "closed_cleanly": True}))
"""
    res = _run_r4_subprocess(tmp_path, script, name="t2_r4_05")
    assert res["poisoned"] is True
    assert res["closed_cleanly"] is True


# ---------------------------------------------------------------------------
# Tier 3: Cross-Feature Pairs (2 tests: R3xR4 and R4xT0)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t3_r3_x_r4_composite_cube_vector_two_slot_residency(
    pypto_backend: DeviceBackend,
) -> None:
    """T3 (R3 x R4): Composite Cube/Vector with 2-slot resident buffers and reset_buffer."""
    a = make_seeded_tensor((128, 256), torch.float16, seed=460, scale=0.2)
    b = make_seeded_tensor((256, 128), torch.float16, seed=461, scale=0.2)
    bias0 = make_seeded_tensor((128, 128), torch.float32, seed=462, scale=0.4)
    bias1 = make_seeded_tensor((128, 128), torch.float32, seed=463, scale=0.4)
    out_sample = torch.zeros((128, 128), dtype=torch.float32)

    prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-t3-r3r4", "composite_cube_vec", "fp32", (128, 256, 128)),
            build_pypto_composite_kernel(128, 256, 128),
            (a, b, bias0, out_sample),
        )
    )
    b_buf = pypto_backend.alloc_buffer(BufferSpec((256, 128), "fp16", "weight"), init_data=b)
    s0 = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "state"), slot_id=0, init_data=bias0)
    s1 = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "state"), slot_id=1, init_data=bias1)
    out0 = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "io", zero_init=True), slot_id=0)
    out1 = pypto_backend.alloc_buffer(BufferSpec((128, 128), "fp32", "io", zero_init=True), slot_id=1)

    try:
        r0 = pypto_backend.run(prog, [a, b_buf, s0], outputs=[out0])
        assert r0.copy_bytes_d2h == 0
        r1 = pypto_backend.run(prog, [a, b_buf, s1], outputs=[out1])
        assert r1.copy_bytes_d2h == 0

        assert_close_to_oracle(
            pypto_backend.copy_d2h(out0),
            cpu_composite_cube_vector_oracle(a, b, bias0),
            rtol=1e-2,
            atol=1e-2,
        )
        assert_close_to_oracle(
            pypto_backend.copy_d2h(out1),
            cpu_composite_cube_vector_oracle(a, b, bias1),
            rtol=1e-2,
            atol=1e-2,
        )

        pypto_backend.reset_buffer(s0, 0.0)
        assert torch.equal(torch.as_tensor(pypto_backend.copy_d2h(s1)), bias1)
    finally:
        for buf in (b_buf, s0, s1, out0, out1):
            pypto_backend.free_buffer(buf)
        pypto_backend.unregister(prog)


@pytest.mark.e2e
@pytest.mark.npu
def test_t3_r4_x_t0_invalid_handle_and_poisoned_inherit_ail_error(
    tmp_path: Path,
    make_pypto_backend: Callable[..., DeviceBackend],
) -> None:
    """T3 (R4 x T0): All R4 handle/poison exceptions satisfy BackendError -> AILError contract."""
    x = make_seeded_tensor((64, 64), torch.float32, seed=470)

    b2 = make_pypto_backend()
    h2 = b2.alloc_buffer(BufferSpec((64, 64), "fp32", "state"), init_data=x)
    assert h2.is_valid is True
    b2.close()

    b1 = make_pypto_backend()
    h1 = b1.alloc_buffer(BufferSpec((64, 64), "fp32", "state"), init_data=x)
    b1.free_buffer(h1)

    with pytest.raises(InvalidBufferHandleError) as exc_freed:
        b1.copy_d2h(h1)
    assert isinstance(exc_freed.value, BackendError)
    assert isinstance(exc_freed.value, AILError)

    with pytest.raises(InvalidBufferHandleError, match="Foreign") as exc_foreign:
        b1.copy_d2h(h2)
    assert isinstance(exc_foreign.value, BackendError)
    assert isinstance(exc_foreign.value, AILError)
    b1.close()

    script = """
import json
from ail.contracts import AILError, BackendError, BackendTarget, BufferSpec, DevicePoisonedError
from tests.e2e.conftest import resolve_pypto_backend
from tests.e2e.test_r4_residency_and_lifecycle import _trigger_controlled_device_failure

b1 = resolve_pypto_backend(BackendTarget("ascend950", "onboard", "simpler", 0))
_trigger_controlled_device_failure(b1)
try:
    b1.alloc_buffer(BufferSpec((64, 64), "fp32", "io"))
except DevicePoisonedError as exc:
    assert isinstance(exc, BackendError)
    assert isinstance(exc, AILError)
else:
    raise AssertionError("Expected DevicePoisonedError")
b1.close()
print(json.dumps({"poison_inherits_ail": True, "closed_cleanly": True}))
"""
    res = _run_r4_subprocess(tmp_path, script, name="t3_r4_x_t0")
    assert res["poison_inherits_ail"] is True
    assert res["closed_cleanly"] is True


# ---------------------------------------------------------------------------
# Tier 4: Scenarios S3 and S4 (2 tests)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.npu
def test_t4_s3_multi_slot_concurrent_session_isolation_and_reset(
    pypto_backend: DeviceBackend,
) -> None:
    """T4-S3: Interleaved 2-slot stateful sessions + reset_buffer match independent CPU oracles."""
    a = make_seeded_tensor((64, 64), torch.float16, seed=480, scale=0.2)
    b = make_seeded_tensor((64, 64), torch.float16, seed=481, scale=0.2)
    s0_init = make_seeded_tensor((64, 64), torch.float32, seed=482, scale=0.5)
    s1_init = make_seeded_tensor((64, 64), torch.float32, seed=483, scale=0.5)
    zero_bias = torch.zeros((64, 64), dtype=torch.float32)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    comp_prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-s3-comp", "composite_cube_vec", "fp32", (64, 64, 64)),
            build_pypto_composite_kernel(64, 64, 64),
            (a, b, zero_bias, out_sample),
        )
    )
    state_prog = pypto_backend.register(
        pypto_backend.compile(
            ProgramSpec("e2e-s3-state", "state_accum", "fp32", (64, 64)),
            build_pypto_state_accum_kernel(64, 64, "fp32"),
            (out_sample, s0_init, out_sample),
        )
    )

    b_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp16", "weight"), init_data=b)
    slot0 = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "state"), slot_id=0, init_data=s0_init)
    slot1 = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "state"), slot_id=1, init_data=s1_init)
    delta_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io", zero_init=True))
    out_buf = pypto_backend.alloc_buffer(BufferSpec((64, 64), "fp32", "io", zero_init=True))

    try:
        delta = extract_primary_output(pypto_backend.run(comp_prog, [a, b_buf, zero_bias]))
        pypto_backend.copy_h2d(delta_buf, delta)
        oracle_delta = cpu_composite_cube_vector_oracle(a, b, zero_bias)

        # Sequence: slot 0, slot 0, slot 1, reset slot 0, slot 0, slot 1
        pypto_backend.run(state_prog, [delta_buf, slot0], outputs=[out_buf])
        pypto_backend.run(state_prog, [delta_buf, slot0], outputs=[out_buf])
        pypto_backend.run(state_prog, [delta_buf, slot1], outputs=[out_buf])
        assert_close_to_oracle(pypto_backend.copy_d2h(slot1), s1_init + oracle_delta, rtol=1e-2, atol=1e-2)

        pypto_backend.reset_buffer(slot0, 0.0)
        assert_close_to_oracle(pypto_backend.copy_d2h(slot1), s1_init + oracle_delta, rtol=1e-2, atol=1e-2)

        pypto_backend.run(state_prog, [delta_buf, slot0], outputs=[out_buf])
        pypto_backend.run(state_prog, [delta_buf, slot1], outputs=[out_buf])

        assert_close_to_oracle(pypto_backend.copy_d2h(slot0), oracle_delta, rtol=1e-2, atol=1e-2, label="S3-Slot0")
        assert_close_to_oracle(
            pypto_backend.copy_d2h(slot1),
            s1_init + 2.0 * oracle_delta,
            rtol=2e-2,
            atol=2e-2,
            label="S3-Slot1",
        )
    finally:
        for buf in (b_buf, slot0, slot1, delta_buf, out_buf):
            pypto_backend.free_buffer(buf)
        pypto_backend.unregister(state_prog)
        pypto_backend.unregister(comp_prog)


@pytest.mark.e2e
@pytest.mark.npu
def test_t4_s4_device_failure_poisoning_handle_safety_and_recovery(
    tmp_path: Path,
    make_pypto_backend: Callable[..., DeviceBackend],
) -> None:
    """T4-S4: Healthy step -> freed/ABA safety -> device failure -> poisoned -> close -> fresh recovery."""
    script = """
import json
import torch
from ail.contracts import BackendTarget, BufferSpec, DevicePoisonedError, InvalidBufferHandleError, ProgramSpec
from tests.e2e.conftest import assert_close_to_oracle, build_pypto_add_kernel, make_seeded_tensor, resolve_pypto_backend
from tests.e2e.test_r4_residency_and_lifecycle import _trigger_controlled_device_failure

b_bad = resolve_pypto_backend(BackendTarget("ascend950", "onboard", "simpler", 0))
x = make_seeded_tensor((64, 64), torch.float32, seed=490)
y = make_seeded_tensor((64, 64), torch.float32, seed=491)
out_sample = torch.zeros((64, 64), dtype=torch.float32)

prog = b_bad.compile(
    ProgramSpec("e2e-s4-add", "vec_add", "fp32", (64, 64)),
    build_pypto_add_kernel(64, 64, "fp32"),
    (x, y, out_sample),
)
h1 = b_bad.alloc_buffer(BufferSpec((64, 64), "fp32", "weight"), init_data=x)
b_bad.free_buffer(h1)
h2 = b_bad.alloc_buffer(BufferSpec((64, 64), "fp32", "weight"), init_data=y)

try:
    b_bad.run(prog, [x, h1])
except InvalidBufferHandleError:
    pass
else:
    raise AssertionError("Expected InvalidBufferHandleError for freed handle h1")

assert_close_to_oracle(b_bad.copy_d2h(h2), y, rtol=1e-5, atol=1e-5)

_trigger_controlled_device_failure(b_bad)
assert b_bad.stats().get("poisoned") is True
try:
    b_bad.run(prog, [x, h2])
except DevicePoisonedError:
    pass
else:
    raise AssertionError("Expected DevicePoisonedError after device failure")

b_bad.close()
print(json.dumps({"aba_ok": True, "poisoned": True, "closed_cleanly": True}))
"""
    res_child = _run_r4_subprocess(tmp_path, script, name="t4_s4")
    assert res_child["aba_ok"] is True
    assert res_child["poisoned"] is True
    assert res_child["closed_cleanly"] is True

    x = make_seeded_tensor((64, 64), torch.float32, seed=490)
    y = make_seeded_tensor((64, 64), torch.float32, seed=491)
    out_sample = torch.zeros((64, 64), dtype=torch.float32)

    b_fresh = make_pypto_backend()
    prog_fresh = b_fresh.compile(
        ProgramSpec("e2e-s4-recover", "vec_add", "fp32", (64, 64)),
        build_pypto_add_kernel(64, 64, "fp32"),
        (x, y, out_sample),
    )
    res = b_fresh.run(prog_fresh, [x, y])
    assert_close_to_oracle(extract_primary_output(res), cpu_add_oracle(x, y), rtol=1e-5, atol=1e-5)
    assert b_fresh.stats().get("poisoned", False) is False
