"""Dtype conversion, shape validation, and numeric error helpers for PyPTOBackend."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from ail.contracts.errors import UnsupportedShapeError

_AIL_DTYPE_ALIASES: dict[str, str] = {
    "fp32": "fp32",
    "float32": "fp32",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "int32": "int32",
    "int64": "int64",
    "int16": "int16",
    "int8": "int8",
    "uint8": "uint8",
    "bool": "bool",
}

_AIL_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "int32": torch.int32,
    "int64": torch.int64,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}

_TORCH_TO_AIL_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _AIL_TO_TORCH_DTYPE.items()}

_DTYPE_BYTES: dict[str, int] = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "int32": 4,
    "int64": 8,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}

# Ascend950 L0 fractal alignment for BF16/FP16/FP32 cube operands.
A5_CUBE_FRACTAL_ALIGN = 16


def normalize_dtype_name(dtype: str) -> str:
    """Normalize an AIL dtype name or raise UnsupportedShapeError."""
    if not isinstance(dtype, str):
        raise UnsupportedShapeError(f"Expected string dtype, got {type(dtype).__name__}")
    key = dtype.strip().lower()
    canonical = _AIL_DTYPE_ALIASES.get(key)
    if canonical is None:
        raise UnsupportedShapeError(f"Unsupported dtype {dtype!r}")
    return canonical


def ail_dtype_to_torch(dtype: str) -> torch.dtype:
    """Map an AIL canonical dtype string to torch.dtype."""
    canonical = normalize_dtype_name(dtype)
    return _AIL_TO_TORCH_DTYPE[canonical]


def torch_dtype_to_ail(dtype: torch.dtype) -> str:
    """Map a torch.dtype to an AIL canonical dtype string."""
    ail_name = _TORCH_TO_AIL_DTYPE.get(dtype)
    if ail_name is None:
        raise UnsupportedShapeError(f"Unsupported torch dtype {dtype!r}")
    return ail_name


def ail_dtype_to_pypto(dtype: str) -> Any:
    """Map an AIL canonical dtype string to pypto.language DataType."""
    import pypto.language as pl

    canonical = normalize_dtype_name(dtype)
    mapping = {
        "fp32": pl.FP32,
        "bf16": pl.BF16,
        "fp16": pl.FP16,
        "int32": pl.INT32,
        "int64": pl.INT64,
        "int16": pl.INT16,
        "int8": pl.INT8,
        "uint8": pl.UINT8,
        "bool": pl.BOOL,
    }
    return mapping[canonical]


def dtype_nbytes(dtype: str) -> int:
    """Return byte size per element for an AIL dtype."""
    return _DTYPE_BYTES[normalize_dtype_name(dtype)]


def validate_shape(shape: Sequence[int]) -> tuple[int, ...]:
    """Validate that shape is a non-empty tuple of positive non-bool ints."""
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise UnsupportedShapeError(f"Expected sequence shape, got {type(shape).__name__}")
    dims = tuple(shape)
    if not dims:
        raise UnsupportedShapeError("Shape must be non-empty")
    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise UnsupportedShapeError(f"Shape dimensions must be positive ints, got {dims!r}")
    return dims


def tensor_nbytes(shape: Sequence[int], dtype: str) -> int:
    """Compute total byte size of a contiguous tensor."""
    dims = validate_shape(shape)
    elems = 1
    for dim in dims:
        elems *= dim
    return elems * dtype_nbytes(dtype)


def to_host_torch_tensor(
    host_array: Any,
    *,
    expected_shape: tuple[int, ...] | None = None,
    expected_dtype: str | None = None,
) -> torch.Tensor:
    """Convert a CPU host array (torch.Tensor or np.ndarray) to contiguous CPU torch.Tensor."""
    if isinstance(host_array, torch.Tensor):
        tensor = host_array
        if tensor.device.type != "cpu":
            raise UnsupportedShapeError(
                f"Expected CPU host tensor, got device={tensor.device}"
            )
    elif isinstance(host_array, np.ndarray):
        if expected_shape is not None:
            exp_shape = validate_shape(expected_shape)
            if tuple(host_array.shape) != exp_shape:
                raise UnsupportedShapeError(
                    f"Expected shape {exp_shape}, got {tuple(host_array.shape)}"
                )
        arr = host_array
        if not arr.flags.c_contiguous or not arr.flags.writeable:
            arr = np.array(arr, copy=True, order="C")
        try:
            tensor = torch.from_numpy(arr)
        except (TypeError, ValueError) as exc:
            raise UnsupportedShapeError(
                f"Unsupported numpy dtype {host_array.dtype!r}: {exc}"
            ) from exc
    else:
        raise UnsupportedShapeError(
            f"Expected CPU torch.Tensor or numpy.ndarray, got {type(host_array).__name__}"
        )

    validate_shape(tuple(tensor.shape))
    if expected_shape is not None:
        exp_shape = validate_shape(expected_shape)
        if tuple(tensor.shape) != exp_shape:
            raise UnsupportedShapeError(
                f"Expected shape {exp_shape}, got {tuple(tensor.shape)}"
            )

    torch_dtype_to_ail(tensor.dtype)
    if expected_dtype is not None:
        exp_torch = ail_dtype_to_torch(expected_dtype)
        if tensor.dtype != exp_torch:
            raise UnsupportedShapeError(
                f"Expected dtype {expected_dtype} ({exp_torch}), got {tensor.dtype}"
            )

    return tensor.contiguous()


def validate_bf16_gemm_shapes(
    a_shape: Sequence[int],
    b_shape: Sequence[int],
    out_shape: Sequence[int] | None = None,
    *,
    a_dtype: str = "bf16",
    b_dtype: str = "bf16",
    out_dtype: str = "bf16",
    require_aligned_mn: bool = False,
) -> tuple[int, int, int]:
    """Validate Ascend950 BF16 GEMM shape and dtype contract.

    Contract:
      - a_dtype == b_dtype == 'bf16', out_dtype in ('bf16', 'fp32')
      - 2D positive shapes: A=(M, K), B=(K, N), optional Out=(M, N)
      - K % 16 == 0 (required by Ascend950 L0 fractal K alignment)
      - N >= 2 (Ascend950 PTO-ISA TStore Acc2GM / Layout::DN requires N >= 2 for 2D BF16 GEMM)
      - When require_aligned_mn=True: M % 16 == 0 and N % 16 == 0
    """
    norm_a = normalize_dtype_name(a_dtype)
    norm_b = normalize_dtype_name(b_dtype)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_a != "bf16" or norm_b != "bf16":
        raise UnsupportedShapeError(
            f"BF16 GEMM requires bf16 inputs, got a_dtype={a_dtype!r}, b_dtype={b_dtype!r}"
        )
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(
            f"BF16 GEMM supports 'bf16' or 'fp32' output, got out_dtype={out_dtype!r}"
        )

    a_dims = validate_shape(a_shape)
    b_dims = validate_shape(b_shape)
    if len(a_dims) != 2 or len(b_dims) != 2:
        raise UnsupportedShapeError(
            f"BF16 GEMM requires 2D tensors, got a_shape={a_dims!r}, b_shape={b_dims!r}"
        )
    m, k_a = a_dims
    k_b, n = b_dims
    if k_a != k_b:
        raise UnsupportedShapeError(
            f"BF16 GEMM inner dimension mismatch: A={a_dims!r}, B={b_dims!r}"
        )
    if k_a % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"BF16 GEMM requires K % {A5_CUBE_FRACTAL_ALIGN} == 0 on Ascend950, got K={k_a}"
        )
    if n < 2:
        raise UnsupportedShapeError(
            f"BF16 GEMM requires N >= 2 (Ascend950 PTO-ISA TStore Acc2GM / Layout::DN "
            f"does not support 2D N=1 output), got N={n}"
        )
    if require_aligned_mn and (m % A5_CUBE_FRACTAL_ALIGN != 0 or n % A5_CUBE_FRACTAL_ALIGN != 0):
        raise UnsupportedShapeError(
            f"Aligned BF16 GEMM requires M and N multiples of {A5_CUBE_FRACTAL_ALIGN}, "
            f"got M={m}, N={n}"
        )
    if out_shape is not None:
        o_dims = validate_shape(out_shape)
        if o_dims != (m, n):
            raise UnsupportedShapeError(
                f"BF16 GEMM output shape must be {(m, n)}, got {o_dims!r}"
            )
    return m, k_a, n


def compute_numeric_metrics(actual: torch.Tensor, golden: torch.Tensor) -> dict[str, float]:
    """Compute max_abs_err, max_rel_err, rel_l2_err, and cosine_sim on CPU."""
    a_f = actual.detach().cpu().to(torch.float64)
    g_f = golden.detach().cpu().to(torch.float64)
    if a_f.shape != g_f.shape:
        raise UnsupportedShapeError(
            f"Numeric comparison shape mismatch: actual={tuple(a_f.shape)}, "
            f"golden={tuple(g_f.shape)}"
        )
    diff = (a_f - g_f).abs()
    max_abs_err = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = g_f.abs().clamp(min=1e-8)
    max_rel_err = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    g_norm = float(g_f.norm().item())
    d_norm = float(diff.norm().item())
    rel_l2_err = d_norm / max(g_norm, 1e-12)
    a_flat = a_f.reshape(-1)
    g_flat = g_f.reshape(-1)
    a_norm = float(a_flat.norm().item())
    if a_norm == 0.0 and g_norm == 0.0:
        cosine_sim = 1.0
    elif a_norm == 0.0 or g_norm == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = float((torch.dot(a_flat, g_flat) / (a_norm * g_norm)).item())
    return {
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "rel_l2_err": rel_l2_err,
        "cosine_sim": cosine_sim,
    }


__all__ = [
    "A5_CUBE_FRACTAL_ALIGN",
    "ail_dtype_to_pypto",
    "ail_dtype_to_torch",
    "compute_numeric_metrics",
    "dtype_nbytes",
    "normalize_dtype_name",
    "tensor_nbytes",
    "to_host_torch_tensor",
    "torch_dtype_to_ail",
    "validate_bf16_gemm_shapes",
    "validate_shape",
]
