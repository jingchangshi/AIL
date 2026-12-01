"""Shared fixtures, opaque-box backend resolvers, and CPU oracles for AIL P0 E2E tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch

from ail.contracts import (
    BackendTarget,
    CompiledProgramHandle,
    DeviceBackend,
    ExecutionResult,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_NPU_SMI_PR_ONLY = """
+------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1                 Version: 25.7.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     | Ascend950PR      | OK            | 90.0        61                0    / 0             |
|       | 0000:0E:00.0     | 0             | 0    / 0          4000 / 65536                     |
+===========================+===============+====================================================+
| 1     | Ascend950PR      | Alarm         | 75.0        58                0    / 0             |
|       | 0000:55:00.0     | 0             | 0    / 0          2500 / 65536                     |
+===========================+===============+====================================================+
| 2     | Ascend950PR      | OK            | 65.0        42                0    / 0             |
|       | 0000:8B:00.0     | 0             | 0    / 0          128  / 65536                     |
+===========================+===============+====================================================+
"""

SAMPLE_NPU_SMI_WITH_DT = """
+------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1                 Version: 25.7.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     | Ascend950DT      | OK            | 82.0        50                0    / 0             |
|       | 0000:0E:00.0     | 0             | 0    / 0          512  / 65536                     |
+===========================+===============+====================================================+
"""

SAMPLE_NPU_SMI_DT_ALARM = """
+------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1                 Version: 25.7.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     | Ascend950DT      | Alarm         | 82.0        50                0    / 0             |
|       | 0000:0E:00.0     | 0             | 0    / 0          512  / 65536                     |
+===========================+===============+====================================================+
"""

SAMPLE_NPU_SMI_MIXED_PR_DT = """
+------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1                 Version: 25.7.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     | Ascend950PR      | OK            | 70.0        45                0    / 0             |
|       | 0000:0E:00.0     | 0             | 0    / 0          256  / 65536                     |
+===========================+===============+====================================================+
| 1     | Ascend950DT      | OK            | 72.0        48                0    / 0             |
|       | 0000:55:00.0     | 0             | 0    / 0          256  / 65536                     |
+===========================+===============+====================================================+
"""

SAMPLE_NPU_SMI_EMPTY = """
+------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1                 Version: 25.7.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
"""


@dataclass(frozen=True)
class CliRunOutcome:
    """Captured subprocess CLI execution result."""

    returncode: int
    stdout: str
    stderr: str
    evidence_dir: Path


def build_sanitized_subprocess_env(
    evidence_dir: Path,
    *,
    visible_devices: str = "",
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct an isolated subprocess env targeting the active worktree."""
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)
    env["AIL_REPO_ROOT"] = str(REPO_ROOT)
    env["AIL_EVIDENCE_DIR"] = str(evidence_dir)
    env["ASCEND_RT_VISIBLE_DEVICES"] = visible_devices
    if extra_env:
        env.update(extra_env)
    return env


@pytest.fixture
def repo_root() -> Path:
    """Return the active repository/worktree root."""
    return REPO_ROOT


@pytest.fixture
def sanitized_env(tmp_path: Path) -> dict[str, str]:
    """Return a clean CPU-safe subprocess environment scoped to tmp_path evidence."""
    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    return build_sanitized_subprocess_env(ev_dir, visible_devices="")


@pytest.fixture
def run_cli_subprocess(
    tmp_path: Path,
) -> Callable[..., CliRunOutcome]:
    """Run a Python module (e.g. runners.cli / runners.doctor) in the active worktree."""

    def _run(
        module_name: str,
        args: list[str] | None = None,
        *,
        visible_devices: str = "",
        extra_env: dict[str, str] | None = None,
        timeout: int = 30,
    ) -> CliRunOutcome:
        ev_dir = tmp_path / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        env = build_sanitized_subprocess_env(
            ev_dir,
            visible_devices=visible_devices,
            extra_env=extra_env,
        )
        cmd = [sys.executable, "-m", module_name, *(args or [])]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return CliRunOutcome(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            evidence_dir=ev_dir,
        )

    return _run


def resolve_pypto_backend(target: BackendTarget) -> DeviceBackend:
    """Resolve and instantiate the public PyPTO DeviceBackend opaque-box style."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not visible:
        pytest.skip("ASCEND_RT_VISIBLE_DEVICES is empty; NPU execution skipped.")

    try:
        mod = importlib.import_module("ail.backends.pypto")
    except ImportError as exc:
        pytest.skip(f"ail.backends.pypto is not integrated yet: {exc}")

    if hasattr(mod, "create_backend"):
        backend = mod.create_backend(target)
    elif hasattr(mod, "PyPTOBackend"):
        backend = mod.PyPTOBackend(target)
    else:
        pytest.fail("ail.backends.pypto must export create_backend or PyPTOBackend")

    assert isinstance(backend, DeviceBackend)
    return backend


@pytest.fixture
def make_pypto_backend() -> Iterator[Callable[..., DeviceBackend]]:
    """Factory fixture creating opaque-box DeviceBackend instances and closing them."""
    created: list[DeviceBackend] = []

    def _factory(
        *,
        runtime_kind: str = "simpler",
        execution_mode: str = "onboard",
        device_id: int = 0,
    ) -> DeviceBackend:
        mode = "onboard" if execution_mode == "onboard" else "sim"
        target = BackendTarget(
            backend_type="ascend950",
            execution_mode=mode,
            runtime_kind=runtime_kind,
            device_id=device_id,
        )
        backend = resolve_pypto_backend(target)
        created.append(backend)
        return backend

    yield _factory

    for backend in reversed(created):
        try:
            backend.close()
        except Exception:
            pass


@pytest.fixture
def pypto_backend(
    make_pypto_backend: Callable[..., DeviceBackend],
) -> DeviceBackend:
    """Default healthy Ascend950PR onboard DeviceBackend fixture."""
    return make_pypto_backend(runtime_kind="simpler", execution_mode="onboard", device_id=0)


# ---------------------------------------------------------------------------
# Numeric & Output Extraction Helpers
# ---------------------------------------------------------------------------


def to_torch_tensor(value: Any) -> torch.Tensor:
    """Convert HostArray (torch.Tensor / numpy.ndarray / sequence) into torch.Tensor."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    return torch.as_tensor(value)


def extract_primary_output(result: ExecutionResult) -> torch.Tensor:
    """Extract the primary output tensor from ExecutionResult.outputs opaque-box style."""
    assert isinstance(result, ExecutionResult)
    assert result.outputs, "ExecutionResult.outputs must not be empty"
    for preferred in ("out", "output", "c", "y", "result"):
        if preferred in result.outputs:
            return to_torch_tensor(result.outputs[preferred])
    first_key = next(iter(result.outputs))
    return to_torch_tensor(result.outputs[first_key])


def compute_error_metrics(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> dict[str, float]:
    """Compute max abs, max rel, RMSE, and cosine similarity in FP64."""
    act = actual.detach().cpu().to(torch.float64).reshape(-1)
    exp = expected.detach().cpu().to(torch.float64).reshape(-1)
    assert act.shape == exp.shape, f"Shape mismatch: {actual.shape} vs {expected.shape}"
    assert torch.isfinite(act).all(), "Actual output contains NaN or Inf"
    assert torch.isfinite(exp).all(), "Expected oracle contains NaN or Inf"

    diff = torch.abs(act - exp)
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = torch.clamp(torch.abs(exp), min=1e-12)
    max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item()) if diff.numel() > 0 else 0.0
    norm_a = float(torch.linalg.vector_norm(act).item())
    norm_e = float(torch.linalg.vector_norm(exp).item())
    if norm_a > 0.0 and norm_e > 0.0:
        cosine = float(torch.dot(act, exp).item() / (norm_a * norm_e))
    else:
        cosine = 1.0 if max_abs == 0.0 else 0.0
    frob_rel = float(torch.linalg.vector_norm(act - exp).item() / max(norm_e, 1e-12))
    return {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rmse": rmse,
        "cosine": cosine,
        "frob_rel": frob_rel,
    }


def assert_close_to_oracle(
    actual: Any,
    expected: Any,
    *,
    rtol: float,
    atol: float,
    label: str = "",
) -> dict[str, float]:
    """Assert elementwise closeness against CPU oracle and return error metrics."""
    act_t = to_torch_tensor(actual)
    exp_t = to_torch_tensor(expected)
    assert act_t.shape == exp_t.shape, (
        f"{label} shape mismatch: got {tuple(act_t.shape)}, expected {tuple(exp_t.shape)}"
    )
    metrics = compute_error_metrics(act_t, exp_t)
    torch.testing.assert_close(
        act_t.to(torch.float32),
        exp_t.to(torch.float32),
        rtol=rtol,
        atol=atol,
        msg=lambda msg: f"{label} tolerance failure (metrics={metrics}): {msg}",
    )
    return metrics


def make_seeded_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    seed: int,
    scale: float = 0.5,
) -> torch.Tensor:
    """Create a deterministic fixed-seed host tensor."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)


# ---------------------------------------------------------------------------
# Independent CPU Golden Oracles (never invoke ail.backends)
# ---------------------------------------------------------------------------


def cpu_add_oracle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Independent CPU golden oracle for elementwise Add."""
    target_dtype = a.dtype
    return (a.to(torch.float32) + b.to(torch.float32)).to(target_dtype)


def cpu_bf16_gemm_oracle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Independent CPU golden oracle for BF16 GEMM (FP32 accumulate -> BF16 cast)."""
    return (a.to(torch.float32) @ b.to(torch.float32)).to(torch.bfloat16)


def cpu_composite_cube_vector_oracle(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    *,
    op: str = "add",
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Independent CPU golden oracle for Cube->Vector composite programs."""
    mm = a.to(torch.float32) @ b.to(torch.float32)
    added = mm + bias.to(torch.float32)
    if op == "add":
        res = added
    elif op == "relu":
        res = torch.relu(added)
    elif op == "silu":
        res = torch.nn.functional.silu(added)
    else:
        raise ValueError(f"Unsupported composite oracle op: {op!r}")
    return res.to(out_dtype)


def cpu_mk1_dag_oracle(
    a: torch.Tensor,
    w1: torch.Tensor,
    u: torch.Tensor,
    *,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Independent CPU golden oracle for Y = SiLU(A @ W1) * U."""
    mm = a.to(torch.float64) @ w1.to(torch.float64)
    silu = mm * torch.sigmoid(mm)
    out = silu * u.to(torch.float64)
    return out.to(compute_dtype)


def cpu_gdn_chunk_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    *,
    chunk: int,
    initial_state: torch.Tensor | None = None,
    row_base: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standalone FP64 chunked Gated DeltaNet mathematical oracle.

    Inputs:
      q, k: [T, Hg, D]
      v:    [T, H, D]
      beta: [T, H]
      g:    [T, H]
      initial_state: optional [H, D, D]
      row_base: optional [T] packed sequence-start offset table
    Returns:
      (out [T, H, D], final_state [H, D, D], chunk_entry_states [NCHUNK, H, D, D]) in float64.
    """
    t, hg, d = q.shape
    h = v.shape[1]
    if t % chunk != 0:
        raise ValueError(f"Sequence length T={t} must be divisible by chunk={chunk}")
    grp = h // hg
    nc = t // chunk

    qf, kf, vf, bf, gf = (
        x.detach().cpu().to(torch.float64) for x in (q, k, v, beta, g)
    )

    g_sum = torch.zeros_like(gf)
    for t0 in range(0, t, chunk):
        g_sum[t0 : t0 + chunk] = gf[t0 : t0 + chunk].cumsum(dim=0)

    rows = torch.arange(chunk)[:, None]
    cols = torch.arange(chunk)[None, :]
    strict_lower = (rows > cols).to(torch.float64)
    causal = (rows >= cols).to(torch.float64)
    eye = torch.eye(chunk, dtype=torch.float64)
    zero_mat = torch.zeros(chunk, chunk, dtype=torch.float64)

    w = torch.zeros(t, h, d, dtype=torch.float64)
    u = torch.zeros(t, h, d, dtype=torch.float64)
    for t0 in range(0, t, chunk):
        for hh in range(h):
            kc = kf[t0 : t0 + chunk, hh // grp, :]
            gc = g_sum[t0 : t0 + chunk, hh]
            bc = bf[t0 : t0 + chunk, hh]
            diff = gc[:, None] - gc[None, :]
            decay = torch.where(diff <= 0, torch.exp(diff), zero_mat)
            a_mat = ((kc @ kc.T) * decay * bc[:, None]) * strict_lower
            a_inv = torch.linalg.inv(eye + a_mat)
            u[t0 : t0 + chunk, hh, :] = a_inv @ (vf[t0 : t0 + chunk, hh, :] * bc[:, None])
            kg = kc * bc[:, None] * torch.exp(gc[:, None])
            w[t0 : t0 + chunk, hh, :] = a_inv @ kg

    entry_states = torch.zeros(nc, h, d, d, dtype=torch.float64)
    v_new = torch.zeros(t, h, d, dtype=torch.float64)
    final_state = torch.zeros(h, d, d, dtype=torch.float64)
    for hh in range(h):
        s = (
            torch.zeros(d, d, dtype=torch.float64)
            if initial_state is None
            else initial_state[hh].detach().cpu().to(torch.float64).clone()
        )
        for ci in range(nc):
            t0 = ci * chunk
            if ci and row_base is not None and int(row_base[t0]) == t0:
                s.zero_()
            gc = g_sum[t0 : t0 + chunk, hh]
            g_last = gc[-1]
            entry_states[ci, hh] = s
            vc = u[t0 : t0 + chunk, hh, :] - w[t0 : t0 + chunk, hh, :] @ s
            v_new[t0 : t0 + chunk, hh, :] = vc
            kv = kf[t0 : t0 + chunk, hh // grp, :].T @ (
                vc * torch.exp(g_last - gc)[:, None]
            )
            s = torch.exp(g_last) * s + kv
        final_state[hh] = s

    out = torch.zeros(t, h, d, dtype=torch.float64)
    for ci in range(nc):
        t0 = ci * chunk
        for hh in range(h):
            qc = qf[t0 : t0 + chunk, hh // grp, :]
            kc = kf[t0 : t0 + chunk, hh // grp, :]
            gc = g_sum[t0 : t0 + chunk, hh]
            inter = (qc @ entry_states[ci, hh]) * torch.exp(gc)[:, None]
            gate = torch.exp(torch.minimum(gc[:, None] - gc[None, :], zero_mat))
            intra = ((qc @ kc.T) * gate * causal) @ v_new[t0 : t0 + chunk, hh, :]
            out[t0 : t0 + chunk, hh, :] = inter + intra

    return out, final_state, entry_states


def cpu_gdn_single_step_oracle(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    beta_t: torch.Tensor,
    g_t: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token (T=1) recurrent Gated DeltaNet step oracle in FP64.

    Inputs: q_t, k_t [Hg, D]; v_t [H, D]; beta_t, g_t [H]; initial_state [H, D, D].
    Returns: (out_t [H, D], next_state [H, D, D]).
    """
    hg, d = q_t.shape
    h = v_t.shape[0]
    grp = h // hg
    qf, kf, vf, bf, gf = (
        x.detach().cpu().to(torch.float64) for x in (q_t, k_t, v_t, beta_t, g_t)
    )
    out_t = torch.zeros(h, d, dtype=torch.float64)
    next_state = torch.zeros(h, d, d, dtype=torch.float64)
    for hh in range(h):
        s_prev = (
            torch.zeros(d, d, dtype=torch.float64)
            if initial_state is None
            else initial_state[hh].detach().cpu().to(torch.float64).clone()
        )
        qh = qf[hh // grp]
        kh = kf[hh // grp]
        vh = vf[hh]
        decay = torch.exp(gf[hh])
        s_decayed = decay * s_prev
        v_pred = kh @ s_decayed
        delta = bf[hh] * (vh - v_pred)
        s_new = s_decayed + torch.outer(kh, delta)
        next_state[hh] = s_new
        out_t[hh] = qh @ s_new
    return out_t, next_state


# ---------------------------------------------------------------------------
# Public PyPTO Language Minimal Test Callables (lazy import, opaque-box)
# ---------------------------------------------------------------------------


def _pl_dtype(dtype_name: str) -> Any:
    import pypto.language as pl

    mapping = {
        "fp32": pl.FP32,
        "float32": pl.FP32,
        "fp16": pl.FP16,
        "float16": pl.FP16,
        "bf16": pl.BF16,
        "bfloat16": pl.BF16,
        "int32": pl.INT32,
        "fp64": pl.FP64 if hasattr(pl, "FP64") else None,
    }
    res = mapping.get(dtype_name.lower())
    if res is None:
        raise ValueError(f"Unsupported pl dtype: {dtype_name!r}")
    return res


def build_pypto_add_kernel(rows: int, cols: int, dtype_name: str = "fp32") -> Any:
    """Build a minimal public pypto.language elementwise Add @pl.jit kernel."""
    import pypto.language as pl

    dt = _pl_dtype(dtype_name)

    @pl.jit
    def e2e_vec_add(
        a: pl.Tensor[[rows, cols], dt],
        b: pl.Tensor[[rows, cols], dt],
        out: pl.Out[pl.Tensor[[rows, cols], dt]],
    ) -> Any:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="e2e_add"):
            out[:] = pl.add(a, b)
        return out

    return e2e_vec_add


def build_pypto_bf16_gemm_kernel(m: int, k: int, n: int) -> Any:
    """Build a public pypto.language BF16 GEMM (FP32 acc -> BF16 rint cast) kernel."""
    import pypto.language as pl

    if (m > 128 or n > 128) and m % 128 == 0 and n % 128 == 0:
        tile_m = 128 if m > 128 else m
        tile_n = 128 if n > 128 else n
        m_blocks = m // tile_m
        n_blocks = n // tile_n

        @pl.jit
        def e2e_bf16_gemm_tiled(
            a: pl.Tensor[[m, k], pl.BF16],
            b: pl.Tensor[[k, n], pl.BF16],
            out: pl.Out[pl.Tensor[[m, n], pl.BF16]],
        ) -> Any:
            for mi in pl.range(m_blocks):
                for ni in pl.range(n_blocks):
                    m0 = mi * tile_m
                    n0 = ni * tile_n
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="e2e_bf16_gemm_tile"):
                        acc = pl.matmul(
                            a[m0 : m0 + tile_m, :],
                            b[:, n0 : n0 + tile_n],
                            out_dtype=pl.FP32,
                        )
                        out[m0 : m0 + tile_m, n0 : n0 + tile_n] = pl.cast(acc, pl.BF16, mode="rint")
            return out

        return e2e_bf16_gemm_tiled

    @pl.jit
    def e2e_bf16_gemm(
        a: pl.Tensor[[m, k], pl.BF16],
        b: pl.Tensor[[k, n], pl.BF16],
        out: pl.Out[pl.Tensor[[m, n], pl.BF16]],
    ) -> Any:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="e2e_bf16_gemm"):
            acc = pl.matmul(a, b, out_dtype=pl.FP32)
            out[:] = pl.cast(acc, pl.BF16, mode="rint")
        return out

    return e2e_bf16_gemm


def build_pypto_bf16_gemm_validshape_kernel(
    phys_m: int,
    k: int,
    phys_n: int,
    valid_m: int,
    valid_n: int,
) -> Any:
    """Build a BF16 GEMM kernel applying valid_shape + fillpad(0) for boundary tiles."""
    import pypto.language as pl

    @pl.jit
    def e2e_bf16_gemm_validshape(
        a: pl.Tensor[[phys_m, k], pl.BF16],
        b: pl.Tensor[[k, phys_n], pl.BF16],
        out: pl.Out[pl.Tensor[[phys_m, phys_n], pl.BF16]],
    ) -> Any:
        a_ddr = pl.create_tensor([phys_m, k], dtype=pl.BF16)
        b_ddr = pl.create_tensor([k, phys_n], dtype=pl.BF16)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="e2e_bf16_gemm_fillpad"):
            a_tile = pl.load(
                a,
                [0, 0],
                [phys_m, k],
                valid_shape=[valid_m, k],
                target_memory=pl.MemorySpace.Vec,
            )
            a_pad = pl.tile.fillpad(a_tile, pad_value=pl.PadValue.zero)
            pl.store(a_pad, [0, 0], a_ddr)
            b_tile = pl.load(
                b,
                [0, 0],
                [k, phys_n],
                valid_shape=[k, valid_n],
                target_memory=pl.MemorySpace.Vec,
            )
            b_pad = pl.tile.fillpad(b_tile, pad_value=pl.PadValue.zero)
            pl.store(b_pad, [0, 0], b_ddr)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="e2e_bf16_gemm_validshape"):
            acc = pl.matmul(a_ddr, b_ddr, out_dtype=pl.FP32)
            out[:] = pl.cast(acc, pl.BF16, mode="rint")
        return out

    return e2e_bf16_gemm_validshape


def build_pypto_composite_kernel(
    m: int,
    k: int,
    n: int,
    *,
    in_dtype_name: str = "fp16",
    out_dtype_name: str = "fp32",
    split_mode_name: str = "UP_DOWN",
    slot_num: int = 1,
    apply_relu: bool = False,
) -> Any:
    """Build a Cube+Vector composite kernel with split_aiv + aiv_shard + cross_core_slot."""
    import pypto.language as pl

    in_dt = _pl_dtype(in_dtype_name)
    out_dt = _pl_dtype(out_dtype_name)
    split_mode = getattr(pl.SplitMode, split_mode_name)
    half_m = m // 2
    half_n = n // 2

    @pl.jit
    def e2e_composite_cube_vec(
        a: pl.Tensor[[m, k], in_dt],
        b: pl.Tensor[[k, n], in_dt],
        bias: pl.Tensor[[m, n], pl.FP32],
        out: pl.Out[pl.Tensor[[m, n], out_dt]],
    ) -> Any:
        with pl.at(
            level=pl.Level.CORE_GROUP,
            optimizations=[pl.cross_core_slot(slot_num=slot_num)],
            name_hint="e2e_composite",
        ):
            acc = pl.matmul(a, b, out_dtype=pl.FP32)
            for lane in pl.split_aiv(2, mode=split_mode):
                half = pl.aiv_shard(acc)
                if split_mode_name == "UP_DOWN":
                    row = lane * half_m
                    vec = pl.add(half, bias[row : row + half_m, :])
                    if apply_relu:
                        vec = pl.maximum(vec, 0.0)
                    if out_dtype_name == "bf16":
                        vec = pl.cast(vec, pl.BF16, mode="rint")
                    out[row : row + half_m, :] = vec
                else:
                    col = lane * half_n
                    vec = pl.add(half, bias[:, col : col + half_n])
                    if apply_relu:
                        vec = pl.maximum(vec, 0.0)
                    if out_dtype_name == "bf16":
                        vec = pl.cast(vec, pl.BF16, mode="rint")
                    out[:, col : col + half_n] = vec
        return out

    return e2e_composite_cube_vec


def build_pypto_state_accum_kernel(rows: int, cols: int, dtype_name: str = "fp32") -> Any:
    """Build an InOut stateful accumulation kernel: state = state + delta; out = state."""
    import pypto.language as pl

    dt = _pl_dtype(dtype_name)

    @pl.jit
    def e2e_state_accum(
        delta: pl.Tensor[[rows, cols], dt],
        state: pl.InOut[pl.Tensor[[rows, cols], dt]],
        out: pl.Out[pl.Tensor[[rows, cols], dt]],
    ) -> Any:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="e2e_state_accum"):
            updated = pl.add(state, delta)
            state[:] = updated
            out[:] = updated
        return state, out

    return e2e_state_accum


def build_pypto_mk1_dag_kernels(m: int, k: int, n: int, *, dtype_name: str = "fp32") -> dict[str, Any]:
    """Build composite and manual-scope GEMM -> SiLU -> Mul DAG kernels."""
    import pypto.language as pl

    is_bf16 = dtype_name == "bf16"
    in_dt = pl.BF16 if is_bf16 else pl.FP16
    out_dt = _pl_dtype(dtype_name)

    @pl.jit
    def mk1_composite_auto(
        a: pl.Tensor[[m, k], in_dt],
        w1: pl.Tensor[[k, n], in_dt],
        u: pl.Tensor[[m, n], pl.FP32],
        out: pl.Out[pl.Tensor[[m, n], out_dt]],
    ) -> Any:
        mm_buf = pl.create_tensor([m, n], dtype=pl.FP32)
        act_buf = pl.create_tensor([m, n], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mk1_gemm"):
            mm_buf[:] = pl.matmul(a, w1, out_dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mk1_silu"):
            sig = pl.recip(pl.add(pl.exp(pl.neg(mm_buf)), 1.0), high_precision=True)
            act_buf[:] = pl.mul(mm_buf, sig)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mk1_mul"):
            res = pl.mul(act_buf, u)
            if is_bf16:
                out[:] = pl.cast(res, pl.BF16, mode="rint")
            else:
                out[:] = res
        return out

    @pl.jit
    def mk1_manual_ordered(
        a: pl.Tensor[[m, k], in_dt],
        w1: pl.Tensor[[k, n], in_dt],
        u: pl.Tensor[[m, n], pl.FP32],
        out: pl.Out[pl.Tensor[[m, n], out_dt]],
    ) -> Any:
        mm_buf = pl.create_tensor([m, n], dtype=pl.FP32)
        act_buf = pl.create_tensor([m, n], dtype=pl.FP32)
        with pl.manual_scope(name_hint="mk1_manual"):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="mk1_gemm") as t_gemm:
                mm_buf[:] = pl.matmul(a, w1, out_dtype=pl.FP32)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[t_gemm], name_hint="mk1_silu") as t_silu:
                sig = pl.recip(pl.add(pl.exp(pl.neg(mm_buf)), 1.0), high_precision=True)
                act_buf[:] = pl.mul(mm_buf, sig)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[t_silu], name_hint="mk1_mul"):
                res = pl.mul(act_buf, u)
                if is_bf16:
                    out[:] = pl.cast(res, pl.BF16, mode="rint")
                else:
                    out[:] = res
        return out

    @pl.jit
    def mk1_manual_unordered_buggy(
        a: pl.Tensor[[m, k], in_dt],
        w1: pl.Tensor[[k, n], in_dt],
        u: pl.Tensor[[m, n], pl.FP32],
        out: pl.Out[pl.Tensor[[m, n], out_dt]],
    ) -> Any:
        mm_buf = pl.create_tensor([m, n], dtype=pl.FP32)
        act_buf = pl.create_tensor([m, n], dtype=pl.FP32)
        with pl.manual_scope(name_hint="mk1_manual_unordered"):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="mk1_gemm"):
                mm_buf[:] = pl.matmul(a, w1, out_dtype=pl.FP32)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="mk1_silu"):
                sig = pl.recip(pl.add(pl.exp(pl.neg(mm_buf)), 1.0), high_precision=True)
                act_buf[:] = pl.mul(mm_buf, sig)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="mk1_mul"):
                res = pl.mul(act_buf, u)
                if is_bf16:
                    out[:] = pl.cast(res, pl.BF16, mode="rint")
                else:
                    out[:] = res
        return out

    return {
        "composite_auto": mk1_composite_auto,
        "manual_ordered": mk1_manual_ordered,
        "manual_unordered": mk1_manual_unordered_buggy,
    }


def build_pypto_gdn_single_step_kernel(d: int = 64) -> Any:
    """Build a Cube+Vec single-step GDN recurrence @pl.jit kernel (scalar beta, g)."""
    import pypto.language as pl

    @pl.jit
    def gdn_step_scalar_gates(
        q_pad: pl.Tensor[[16, d], pl.FP16],
        k_pad: pl.Tensor[[16, d], pl.FP16],
        v_pad: pl.Tensor[[16, d], pl.FP32],
        beta_vec: pl.Tensor[[1], pl.FP32],
        g_vec: pl.Tensor[[1], pl.FP32],
        state: pl.InOut[pl.Tensor[[d, d], pl.FP32]],
        out_pad: pl.Out[pl.Tensor[[16, d], pl.FP32]],
    ) -> Any:
        s_dec_buf = pl.create_tensor([d, d], dtype=pl.FP32)
        s_dec16_buf = pl.create_tensor([d, d], dtype=pl.FP16)
        v_pred_buf = pl.create_tensor([16, d], dtype=pl.FP32)
        delta16_buf = pl.create_tensor([16, d], dtype=pl.FP16)
        s_new16_buf = pl.create_tensor([d, d], dtype=pl.FP16)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_decay"):
            g_scalar = pl.read(g_vec, [0])
            zero_mat = pl.full([d, d], dtype=pl.FP32, value=0.0)
            decay_mat = pl.exp(pl.add(zero_mat, g_scalar))
            s_dec = pl.mul(state, decay_mat)
            s_dec_buf[:] = s_dec
            s_dec16_buf[:] = pl.cast(s_dec, pl.FP16, mode="rint")
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_v_pred"):
            v_pred_buf[:] = pl.matmul(k_pad, s_dec16_buf, out_dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_delta"):
            beta_scalar = pl.read(beta_vec, [0])
            diff = pl.sub(v_pad, v_pred_buf)
            delta = pl.mul(diff, beta_scalar)
            delta16_buf[:] = pl.cast(delta, pl.FP16, mode="rint")
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_update"):
            outer = pl.matmul(k_pad, delta16_buf, a_trans=True, out_dtype=pl.FP32)
            s_new = pl.add(s_dec_buf, outer)
            state[:] = s_new
            s_new16_buf[:] = pl.cast(s_new, pl.FP16, mode="rint")
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_out"):
            out_pad[:] = pl.matmul(q_pad, s_new16_buf, out_dtype=pl.FP32)
        return state, out_pad

    return gdn_step_scalar_gates


def build_pypto_gdn_pool_step_kernel(pool_rows: int = 4, d: int = 64) -> Any:
    """Build an in-kernel state-pool single-step GDN recurrence @pl.jit kernel."""
    import pypto.language as pl

    @pl.jit
    def gdn_pool_step(
        q_pad: pl.Tensor[[16, d], pl.FP16],
        k_pad: pl.Tensor[[16, d], pl.FP16],
        v_pad: pl.Tensor[[16, d], pl.FP32],
        beta_vec: pl.Tensor[[1], pl.FP32],
        g_vec: pl.Tensor[[1], pl.FP32],
        owner_row: pl.Tensor[[1], pl.INT32],
        state_pool: pl.InOut[pl.Tensor[[pool_rows * d, d], pl.FP32]],
        out_pad: pl.Out[pl.Tensor[[16, d], pl.FP32]],
    ) -> Any:
        row_idx = pl.cast(pl.read(owner_row, [0]), pl.INDEX)
        row_start = row_idx * d
        s_dec_buf = pl.create_tensor([d, d], dtype=pl.FP32)
        s_dec16_buf = pl.create_tensor([d, d], dtype=pl.FP16)
        v_pred_buf = pl.create_tensor([16, d], dtype=pl.FP32)
        delta16_buf = pl.create_tensor([16, d], dtype=pl.FP16)
        s_new16_buf = pl.create_tensor([d, d], dtype=pl.FP16)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_pool_decay"):
            s_cur = state_pool[row_start : row_start + d, 0:d]
            g_scalar = pl.read(g_vec, [0])
            zero_mat = pl.full([d, d], dtype=pl.FP32, value=0.0)
            decay_mat = pl.exp(pl.add(zero_mat, g_scalar))
            s_dec = pl.mul(s_cur, decay_mat)
            s_dec_buf[:] = s_dec
            s_dec16_buf[:] = pl.cast(s_dec, pl.FP16, mode="rint")
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_pool_v_pred"):
            v_pred_buf[:] = pl.matmul(k_pad, s_dec16_buf, out_dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_pool_delta"):
            beta_scalar = pl.read(beta_vec, [0])
            delta = pl.mul(pl.sub(v_pad, v_pred_buf), beta_scalar)
            delta16_buf[:] = pl.cast(delta, pl.FP16, mode="rint")
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_pool_update"):
            outer = pl.matmul(k_pad, delta16_buf, a_trans=True, out_dtype=pl.FP32)
            s_new = pl.add(s_dec_buf, outer)
            state_pool[row_start : row_start + d, 0:d] = s_new
            s_new16_buf[:] = pl.cast(s_new, pl.FP16, mode="rint")
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_pool_out"):
            out_pad[:] = pl.matmul(q_pad, s_new16_buf, out_dtype=pl.FP32)
        return state_pool, out_pad

    return gdn_pool_step


def build_pypto_cross_core_event_repro_kernel() -> Any:
    """Build an @pl.jit(auto_scope=False) reproducer of the A5 pto-isa#612 event blocker."""
    import pypto.language as pl

    @pl.jit(auto_scope=False)
    def cross_core_event_repro(
        a: pl.Tensor[[16, 64], pl.FP16],
        b: pl.Tensor[[64, 16], pl.FP16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> Any:
        mb = pl.create_tensor([16, 16], dtype=pl.FP32)
        ffts = pl.create_tensor([256], dtype=pl.INT64)
        for _ in pl.spmd(1, name_hint="cross_core_repro"):
            pl.system.set_ffts(ffts)
            a_t = pl.load(a, [0, 0], [16, 64], target_memory=pl.MemorySpace.Mat)
            b_t = pl.load(b, [0, 0], [64, 16], target_memory=pl.MemorySpace.Mat)
            c_t = pl.matmul(a_t, b_t, out_dtype=pl.FP32)
            pl.store(c_t, [0, 0], mb)
            pl.system.sync_set(0, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                pl.system.set_ffts(ffts)
                pl.system.sync_wait(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                v_t = pl.load(mb, [0, 0], [16, 16], target_memory=pl.MemorySpace.Vec)
                pl.store(v_t, [0, 0], out)
        return out

    return cross_core_event_repro
