"""PyPTO kernels and independent CPU golden oracles for M1 (R1-R4)."""

from __future__ import annotations

from typing import Any

import pypto.language as pl
import torch
import torch.nn.functional as F

from ail.backends.pypto.dtypes import (
    A5_CUBE_FRACTAL_ALIGN,
    ail_dtype_to_pypto,
    normalize_dtype_name,
    validate_bf16_gemm_shapes,
    validate_shape,
)
from ail.contracts.errors import UnsupportedShapeError


def make_vec_add_kernel(rows: int = 128, cols: int = 128, *, dtype: str = "fp32") -> Any:
    """Build a compiled-ready R1 elementwise add @pl.jit kernel."""
    r, c = validate_shape((rows, cols))
    if r % A5_CUBE_FRACTAL_ALIGN != 0 or c % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"vec_add requires 16-aligned dimensions, got {(r, c)}"
        )
    norm_dtype = normalize_dtype_name(dtype)
    if norm_dtype not in ("fp32", "bf16", "fp16"):
        raise UnsupportedShapeError(f"vec_add supports fp32/bf16/fp16, got {dtype!r}")
    pl_dtype = ail_dtype_to_pypto(norm_dtype)

    @pl.jit
    def vec_add_kernel(
        a: pl.Tensor[[r, c], pl_dtype],
        b: pl.Tensor[[r, c], pl_dtype],
        out: pl.Out[pl.Tensor[[r, c], pl_dtype]],
    ) -> pl.Tensor[[r, c], pl_dtype]:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="vec_add"):
            ta = pl.load(a, [0, 0], [r, c])
            tb = pl.load(b, [0, 0], [r, c])
            tc = pl.add(ta, tb)
            out = pl.store(tc, [0, 0], out)
        return out

    return vec_add_kernel


def vec_add_golden(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Independent CPU golden oracle for R1 elementwise add."""
    return (a.detach().cpu().to(torch.float32) + b.detach().cpu().to(torch.float32)).to(a.dtype)


def make_bf16_gemm_aligned_kernel(
    m: int = 64,
    k: int = 64,
    n: int = 64,
    *,
    out_dtype: str = "bf16",
) -> Any:
    """Build an R2 aligned BF16 GEMM kernel (FP32 accumulate + optional RNE BF16 cast)."""
    m, k, n = validate_bf16_gemm_shapes(
        (m, k),
        (k, n),
        (m, n),
        out_dtype=out_dtype,
        require_aligned_mn=True,
    )
    norm_out = normalize_dtype_name(out_dtype)

    if norm_out == "bf16":

        @pl.jit
        def bf16_gemm_aligned_bf16(
            a: pl.Tensor[[m, k], pl.BF16],
            b: pl.Tensor[[k, n], pl.BF16],
            out: pl.Out[pl.Tensor[[m, n], pl.BF16]],
        ) -> pl.Tensor[[m, n], pl.BF16]:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="bf16_gemm_aligned"):
                acc = pl.matmul(a, b, out_dtype=pl.FP32)
                res = pl.cast(acc, pl.BF16, mode="rint")
                out = pl.assemble(out, res, [0, 0])
            return out

        return bf16_gemm_aligned_bf16

    @pl.jit
    def bf16_gemm_aligned_fp32(
        a: pl.Tensor[[m, k], pl.BF16],
        b: pl.Tensor[[k, n], pl.BF16],
        out: pl.Out[pl.Tensor[[m, n], pl.FP32]],
    ) -> pl.Tensor[[m, n], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="bf16_gemm_aligned_fp32"):
            acc = pl.matmul(a, b, out_dtype=pl.FP32)
            out = pl.assemble(out, acc, [0, 0])
        return out

    return bf16_gemm_aligned_fp32


def make_bf16_gemm_boundary_kernel(
    m: int = 17,
    k: int = 64,
    n: int = 64,
    *,
    out_dtype: str = "bf16",
) -> Any:
    """Build an R2 in-contract boundary BF16 GEMM kernel using 16-aligned physical boxing."""
    m, k, n = validate_bf16_gemm_shapes(
        (m, k),
        (k, n),
        (m, n),
        out_dtype=out_dtype,
        require_aligned_mn=False,
    )
    m_pad = ((m + A5_CUBE_FRACTAL_ALIGN - 1) // A5_CUBE_FRACTAL_ALIGN) * A5_CUBE_FRACTAL_ALIGN
    n_pad = ((n + A5_CUBE_FRACTAL_ALIGN - 1) // A5_CUBE_FRACTAL_ALIGN) * A5_CUBE_FRACTAL_ALIGN
    norm_out = normalize_dtype_name(out_dtype)

    if norm_out == "bf16":

        @pl.jit
        def bf16_gemm_boundary_bf16(
            a: pl.Tensor[[m, k], pl.BF16],
            b: pl.Tensor[[k, n], pl.BF16],
            out: pl.Out[pl.Tensor[[m, n], pl.BF16]],
        ) -> pl.Tensor[[m, n], pl.BF16]:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="bf16_gemm_boundary"):
                av = pl.slice(a, [m_pad, k], [0, 0], valid_shape=[m, k], clamp=True)
                bv = pl.slice(b, [k, n_pad], [0, 0], valid_shape=[k, n], clamp=True)
                acc = pl.matmul(av, bv, out_dtype=pl.FP32)
                res = pl.cast(acc, pl.BF16, mode="rint")
                res_valid = pl.set_validshape(res, m, n)
                out = pl.assemble(out, res_valid, [0, 0])
            return out

        return bf16_gemm_boundary_bf16

    @pl.jit
    def bf16_gemm_boundary_fp32(
        a: pl.Tensor[[m, k], pl.BF16],
        b: pl.Tensor[[k, n], pl.BF16],
        out: pl.Out[pl.Tensor[[m, n], pl.FP32]],
    ) -> pl.Tensor[[m, n], pl.FP32]:
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="bf16_gemm_boundary_fp32",
        ):
            av = pl.slice(a, [m_pad, k], [0, 0], valid_shape=[m, k], clamp=True)
            bv = pl.slice(b, [k, n_pad], [0, 0], valid_shape=[k, n], clamp=True)
            acc = pl.matmul(av, bv, out_dtype=pl.FP32)
            out = pl.assemble(out, acc, [0, 0])
        return out

    return bf16_gemm_boundary_fp32


def bf16_gemm_golden(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: str = "bf16",
) -> torch.Tensor:
    """Independent CPU golden oracle for R2 BF16 GEMM."""
    validate_bf16_gemm_shapes(
        tuple(a.shape),
        tuple(b.shape),
        out_dtype=out_dtype,
        require_aligned_mn=False,
    )
    acc = a.detach().cpu().to(torch.float32) @ b.detach().cpu().to(torch.float32)
    if normalize_dtype_name(out_dtype) == "bf16":
        return acc.to(torch.bfloat16)
    return acc


def make_cube_vector_composite_kernel(
    m: int = 64,
    k: int = 64,
    n: int = 64,
    *,
    in_dtype: str = "bf16",
    out_dtype: str = "fp32",
    activation: str = "relu",
) -> Any:
    """Build an R3 composite Cube+Vector @pl.jit program in a single CORE_GROUP scope.

    Uses Ascend950-compliant ``pl.cross_core_slot(slot_num=1)`` (omitting
    ``local_slot_num``) and ``pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN)`` with
    ``pl.aiv_shard(acc)`` so both AIC (Cube matmul) and AIV (Vector bias+activation)
    run in one fused program.
    """
    m, k, n = validate_shape((m, k, n))
    if m % (2 * A5_CUBE_FRACTAL_ALIGN) != 0:
        raise UnsupportedShapeError(
            f"Cube/Vector UP_DOWN composite requires M % 32 == 0, got M={m}"
        )
    if k % A5_CUBE_FRACTAL_ALIGN != 0 or n % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"Cube/Vector composite requires K, N % 16 == 0, got K={k}, N={n}"
        )
    norm_in = normalize_dtype_name(in_dtype)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_in not in ("bf16", "fp16", "fp32"):
        raise UnsupportedShapeError(f"Unsupported input dtype {in_dtype!r}")
    if norm_out not in ("fp32", "bf16"):
        raise UnsupportedShapeError(f"Unsupported output dtype {out_dtype!r}")
    if activation not in ("relu", "silu"):
        raise UnsupportedShapeError(f"Unsupported activation {activation!r}")

    pl_in = ail_dtype_to_pypto(norm_in)
    pl_out = ail_dtype_to_pypto(norm_out)
    half_m = m // 2

    if activation == "relu" and norm_out == "fp32":

        @pl.jit
        def cube_vector_relu_fp32(
            a: pl.Tensor[[m, k], pl_in],
            b: pl.Tensor[[k, n], pl_in],
            bias: pl.Tensor[[m, n], pl.FP32],
            out: pl.Out[pl.Tensor[[m, n], pl.FP32]],
        ) -> pl.Tensor[[m, n], pl.FP32]:
            with pl.at(
                level=pl.Level.CORE_GROUP,
                optimizations=[pl.cross_core_slot(slot_num=1)],
                name_hint="cube_vec_relu",
            ):
                acc = pl.matmul(a, b, out_dtype=pl.FP32)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    half = pl.aiv_shard(acc)
                    row = lane * half_m
                    biased = pl.add(half, bias[row : row + half_m, :])
                    out[row : row + half_m, :] = pl.maximum(biased, 0.0)
            return out

        return cube_vector_relu_fp32

    if activation == "relu" and norm_out == "bf16":

        @pl.jit
        def cube_vector_relu_bf16(
            a: pl.Tensor[[m, k], pl_in],
            b: pl.Tensor[[k, n], pl_in],
            bias: pl.Tensor[[m, n], pl.FP32],
            out: pl.Out[pl.Tensor[[m, n], pl_out]],
        ) -> pl.Tensor[[m, n], pl_out]:
            with pl.at(
                level=pl.Level.CORE_GROUP,
                optimizations=[pl.cross_core_slot(slot_num=1)],
                name_hint="cube_vec_relu_bf16",
            ):
                acc = pl.matmul(a, b, out_dtype=pl.FP32)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    half = pl.aiv_shard(acc)
                    row = lane * half_m
                    biased = pl.add(half, bias[row : row + half_m, :])
                    out[row : row + half_m, :] = pl.cast(pl.maximum(biased, 0.0), pl.BF16, mode="rint")
            return out

        return cube_vector_relu_bf16

    if activation == "silu" and norm_out == "fp32":

        @pl.jit
        def cube_vector_silu_fp32(
            a: pl.Tensor[[m, k], pl_in],
            b: pl.Tensor[[k, n], pl_in],
            bias: pl.Tensor[[m, n], pl.FP32],
            out: pl.Out[pl.Tensor[[m, n], pl.FP32]],
        ) -> pl.Tensor[[m, n], pl.FP32]:
            with pl.at(
                level=pl.Level.CORE_GROUP,
                optimizations=[pl.cross_core_slot(slot_num=1)],
                name_hint="cube_vec_silu",
            ):
                acc = pl.matmul(a, b, out_dtype=pl.FP32)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    half = pl.aiv_shard(acc)
                    row = lane * half_m
                    biased = pl.add(half, bias[row : row + half_m, :])
                    sig = pl.recip(pl.add(pl.exp(pl.neg(biased)), 1.0))
                    out[row : row + half_m, :] = pl.mul(biased, sig)
            return out

        return cube_vector_silu_fp32

    @pl.jit
    def cube_vector_silu_bf16(
        a: pl.Tensor[[m, k], pl_in],
        b: pl.Tensor[[k, n], pl_in],
        bias: pl.Tensor[[m, n], pl.FP32],
        out: pl.Out[pl.Tensor[[m, n], pl_out]],
    ) -> pl.Tensor[[m, n], pl_out]:
        with pl.at(
            level=pl.Level.CORE_GROUP,
            optimizations=[pl.cross_core_slot(slot_num=1)],
            name_hint="cube_vec_silu_bf16",
        ):
            acc = pl.matmul(a, b, out_dtype=pl.FP32)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                half = pl.aiv_shard(acc)
                row = lane * half_m
                biased = pl.add(half, bias[row : row + half_m, :])
                sig = pl.recip(pl.add(pl.exp(pl.neg(biased)), 1.0))
                out[row : row + half_m, :] = pl.cast(pl.mul(biased, sig), pl.BF16, mode="rint")
        return out

    return cube_vector_silu_bf16


def cube_vector_composite_golden(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    *,
    activation: str = "relu",
    out_dtype: str = "fp32",
) -> torch.Tensor:
    """Independent CPU golden oracle for R3 Cube/Vector composite program."""
    acc = a.detach().cpu().to(torch.float32) @ b.detach().cpu().to(torch.float32)
    biased = acc + bias.detach().cpu().to(torch.float32)
    if activation == "relu":
        act = torch.relu(biased)
    elif activation == "silu":
        act = F.silu(biased)
    else:
        raise UnsupportedShapeError(f"Unsupported activation {activation!r}")
    if normalize_dtype_name(out_dtype) == "bf16":
        return act.to(torch.bfloat16)
    return act


def make_resident_state_step_kernel(
    rows: int = 128,
    cols: int = 128,
    *,
    dtype: str = "fp32",
) -> Any:
    """Build an R4 resident stateful step kernel: state += x * w; out = state."""
    r, c = validate_shape((rows, cols))
    if r % A5_CUBE_FRACTAL_ALIGN != 0 or c % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"resident_state_step requires 16-aligned dimensions, got {(r, c)}"
        )
    norm_dtype = normalize_dtype_name(dtype)
    if norm_dtype not in ("fp32", "bf16", "fp16"):
        raise UnsupportedShapeError(f"Unsupported dtype {dtype!r}")
    pl_dtype = ail_dtype_to_pypto(norm_dtype)

    @pl.jit
    def resident_state_step(
        x: pl.Tensor[[r, c], pl_dtype],
        w: pl.Tensor[[r, c], pl_dtype],
        state: pl.InOut[pl.Tensor[[r, c], pl_dtype]],
        out: pl.Out[pl.Tensor[[r, c], pl_dtype]],
    ) -> pl.Tensor[[r, c], pl_dtype]:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="resident_state_step"):
            tx = pl.load(x, [0, 0], [r, c])
            tw = pl.load(w, [0, 0], [r, c])
            ts = pl.load(state, [0, 0], [r, c])
            next_state = pl.add(ts, pl.mul(tx, tw))
            state = pl.store(next_state, [0, 0], state)
            out = pl.store(next_state, [0, 0], out)
        return out

    return resident_state_step


def resident_state_step_golden(
    x: torch.Tensor,
    w: torch.Tensor,
    state: torch.Tensor,
) -> torch.Tensor:
    """Independent CPU golden oracle for one step of resident_state_step."""
    res = (
        state.detach().cpu().to(torch.float32)
        + x.detach().cpu().to(torch.float32) * w.detach().cpu().to(torch.float32)
    )
    return res.to(state.dtype)


def make_timeout_fault_kernel(rows: int = 16, cols: int = 16) -> Any:
    """Build a test kernel with a runtime loop count to exercise watchdog timeouts."""
    r, c = validate_shape((rows, cols))

    @pl.jit
    def timeout_fault_kernel(
        a: pl.Tensor[[r, c], pl.FP32],
        out: pl.Out[pl.Tensor[[r, c], pl.FP32]],
        n_iters: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[r, c], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="timeout_fault"):
            tile = pl.load(a, [0, 0], [r, c])
            for _ in pl.range(n_iters):
                tile = pl.add(tile, 0.0)
            out = pl.store(tile, [0, 0], out)
        return out

    return timeout_fault_kernel


__all__ = [
    "bf16_gemm_golden",
    "cube_vector_composite_golden",
    "make_bf16_gemm_aligned_kernel",
    "make_bf16_gemm_boundary_kernel",
    "make_cube_vector_composite_kernel",
    "make_resident_state_step_kernel",
    "make_timeout_fault_kernel",
    "make_vec_add_kernel",
    "resident_state_step_golden",
    "vec_add_golden",
]
