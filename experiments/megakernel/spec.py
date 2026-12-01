"""Fixed mathematical specification and pure-PyTorch CPU golden oracle for P0-MK1.

Workload: GEMM -> SiLU -> Elementwise Mul
  Z = A @ B                  (FP32 accumulation, A: bf16 [M, K], B: bf16 [K, N])
  S = SiLU(Z) = Z * sigm(Z)  (FP32)
  D = cast_bf16(S * C_fp32)  (C: bf16 [M, N], D: bf16 [M, N])

This module intentionally has zero PyPTO/Simpler/ACL imports so it serves as an
independent CPU oracle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch

M = 256
K = 256
N = 256
TILE_M = 64
TILE_N = 64
K_TILE = 64
FIXED_SEED = 20261201
INPUT_SCALE = 0.25

RATIO_ATOL = 3e-3
RATIO_RTOL = 3e-3
MAX_MISMATCH_RATIO = 0.02
ALLCLOSE_ATOL = 2e-2
ALLCLOSE_RTOL = 2e-2


@dataclass(frozen=True)
class MK1ProblemSpec:
    """Matched problem dimensions, tiling, and RNG configuration for P0-MK1."""

    m: int = M
    k: int = K
    n: int = N
    tile_m: int = TILE_M
    tile_n: int = TILE_N
    k_tile: int = K_TILE
    seed: int = FIXED_SEED
    input_scale: float = INPUT_SCALE

    def __post_init__(self) -> None:
        for name, val in (
            ("m", self.m),
            ("k", self.k),
            ("n", self.n),
            ("tile_m", self.tile_m),
            ("tile_n", self.tile_n),
            ("k_tile", self.k_tile),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive int, got {val!r}")
        if self.m % self.tile_m != 0:
            raise ValueError(f"m={self.m} must be divisible by tile_m={self.tile_m}")
        if self.n % self.tile_n != 0:
            raise ValueError(f"n={self.n} must be divisible by tile_n={self.tile_n}")
        if self.k % self.k_tile != 0:
            raise ValueError(f"k={self.k} must be divisible by k_tile={self.k_tile}")
        for tile_name, tile_val in (
            ("tile_m", self.tile_m),
            ("tile_n", self.tile_n),
            ("k_tile", self.k_tile),
        ):
            if tile_val % 16 != 0:
                raise ValueError(
                    f"{tile_name}={tile_val} must be a multiple of A5 fractal alignment (16)"
                )
        if (
            isinstance(self.input_scale, bool)
            or not math.isfinite(self.input_scale)
            or self.input_scale <= 0.0
        ):
            raise ValueError(f"input_scale must be finite and > 0, got {self.input_scale!r}")

    @property
    def num_m_tiles(self) -> int:
        return self.m // self.tile_m

    @property
    def num_n_tiles(self) -> int:
        return self.n // self.tile_n

    @property
    def num_k_tiles(self) -> int:
        return self.k // self.k_tile

    @property
    def num_output_tiles(self) -> int:
        return self.num_m_tiles * self.num_n_tiles

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["num_m_tiles"] = self.num_m_tiles
        data["num_n_tiles"] = self.num_n_tiles
        data["num_k_tiles"] = self.num_k_tiles
        data["num_output_tiles"] = self.num_output_tiles
        data["input_dtype"] = "bf16"
        data["intermediate_dtype"] = "fp32"
        data["output_dtype"] = "bf16"
        return data


DEFAULT_SPEC = MK1ProblemSpec()


@dataclass(frozen=True)
class MK1Inputs:
    """Fixed BF16 inputs for P0-MK1."""

    a: torch.Tensor
    b: torch.Tensor
    c: torch.Tensor


@dataclass(frozen=True)
class MK1Golden:
    """Pure-PyTorch CPU golden reference outputs."""

    z_fp32: torch.Tensor
    s_fp32: torch.Tensor
    d_bf16: torch.Tensor


@dataclass(frozen=True)
class ErrorReport:
    """BF16 numerical error and tolerance evaluation against CPU golden."""

    max_abs_err: float
    max_rel_err: float
    mismatch_ratio: float
    mismatch_count: int
    total_elements: int
    allclose_pass: bool
    ratio_pass: bool
    finite_pass: bool
    passed: bool
    ratio_atol: float
    ratio_rtol: float
    max_mismatch_ratio: float
    allclose_atol: float
    allclose_rtol: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def make_inputs(spec: MK1ProblemSpec = DEFAULT_SPEC) -> MK1Inputs:
    """Generate deterministic BF16 inputs `(randn * scale).to(bfloat16)`."""
    gen = torch.Generator(device="cpu").manual_seed(spec.seed)
    a = (torch.randn((spec.m, spec.k), generator=gen, dtype=torch.float32) * spec.input_scale).to(
        torch.bfloat16
    )
    b = (torch.randn((spec.k, spec.n), generator=gen, dtype=torch.float32) * spec.input_scale).to(
        torch.bfloat16
    )
    c = (torch.randn((spec.m, spec.n), generator=gen, dtype=torch.float32) * spec.input_scale).to(
        torch.bfloat16
    )
    return MK1Inputs(a=a, b=b, c=c)


def compute_golden(inputs: MK1Inputs, spec: MK1ProblemSpec = DEFAULT_SPEC) -> MK1Golden:
    """Compute independent CPU golden oracle for GEMM -> SiLU -> Elementwise Mul."""
    expected_shapes = {
        "a": (spec.m, spec.k),
        "b": (spec.k, spec.n),
        "c": (spec.m, spec.n),
    }
    for name, tensor in (("a", inputs.a), ("b", inputs.b), ("c", inputs.c)):
        if tuple(tensor.shape) != expected_shapes[name]:
            raise ValueError(
                f"Input {name!r} shape {tuple(tensor.shape)} != expected {expected_shapes[name]}"
            )
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"Input {name!r} dtype {tensor.dtype} != torch.bfloat16")

    a_fp32 = inputs.a.to(device="cpu", dtype=torch.float32)
    b_fp32 = inputs.b.to(device="cpu", dtype=torch.float32)
    c_fp32 = inputs.c.to(device="cpu", dtype=torch.float32)

    z_fp32 = torch.matmul(a_fp32, b_fp32)
    s_fp32 = z_fp32 * torch.sigmoid(z_fp32)
    d_bf16 = (s_fp32 * c_fp32).to(torch.bfloat16)
    return MK1Golden(z_fp32=z_fp32, s_fp32=s_fp32, d_bf16=d_bf16)


def evaluate_bf16_error(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    ratio_atol: float = RATIO_ATOL,
    ratio_rtol: float = RATIO_RTOL,
    max_mismatch_ratio: float = MAX_MISMATCH_RATIO,
    allclose_atol: float = ALLCLOSE_ATOL,
    allclose_rtol: float = ALLCLOSE_RTOL,
) -> ErrorReport:
    """Evaluate BF16 numerical accuracy against an independent reference tensor."""
    if tuple(actual.shape) != tuple(expected.shape):
        raise ValueError(
            f"Shape mismatch: actual {tuple(actual.shape)} vs expected {tuple(expected.shape)}"
        )
    if actual.numel() == 0:
        raise ValueError("Cannot evaluate error on empty tensor")

    actual_f = actual.detach().to(device="cpu", dtype=torch.float32)
    exp_f = expected.detach().to(device="cpu", dtype=torch.float32)

    finite_pass = bool(torch.isfinite(actual_f).all().item() and torch.isfinite(exp_f).all().item())
    abs_err = (actual_f - exp_f).abs()
    nonzero_exp = exp_f.abs() > 0
    rel_err = torch.where(
        nonzero_exp,
        abs_err / exp_f.abs().clamp_min(1e-12),
        torch.where(abs_err == 0, torch.zeros_like(abs_err), torch.full_like(abs_err, float("inf"))),
    )

    within_ratio = torch.isclose(actual_f, exp_f, rtol=ratio_rtol, atol=ratio_atol)
    total_elements = int(actual_f.numel())
    mismatch_count = int((~within_ratio).sum().item())
    mismatch_ratio = mismatch_count / total_elements

    allclose_pass = bool(
        finite_pass and torch.allclose(actual_f, exp_f, rtol=allclose_rtol, atol=allclose_atol)
    )
    ratio_pass = bool(finite_pass and mismatch_ratio <= max_mismatch_ratio)
    passed = allclose_pass and ratio_pass

    max_abs = float(abs_err.max().item()) if finite_pass else float("inf")
    max_rel = float(rel_err.max().item()) if finite_pass else float("inf")

    return ErrorReport(
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        mismatch_ratio=mismatch_ratio,
        mismatch_count=mismatch_count,
        total_elements=total_elements,
        allclose_pass=allclose_pass,
        ratio_pass=ratio_pass,
        finite_pass=finite_pass,
        passed=passed,
        ratio_atol=ratio_atol,
        ratio_rtol=ratio_rtol,
        max_mismatch_ratio=max_mismatch_ratio,
        allclose_atol=allclose_atol,
        allclose_rtol=allclose_rtol,
    )


__all__ = [
    "ALLCLOSE_ATOL",
    "ALLCLOSE_RTOL",
    "DEFAULT_SPEC",
    "ErrorReport",
    "FIXED_SEED",
    "INPUT_SCALE",
    "K",
    "K_TILE",
    "M",
    "MAX_MISMATCH_RATIO",
    "MK1Golden",
    "MK1Inputs",
    "MK1ProblemSpec",
    "N",
    "RATIO_ATOL",
    "RATIO_RTOL",
    "TILE_M",
    "TILE_N",
    "compute_golden",
    "evaluate_bf16_error",
    "make_inputs",
]
