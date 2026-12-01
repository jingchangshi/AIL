"""P0-MK0 and P0-MK1 megakernel research probe package.

Strictly separated from R0-R5 foundation pass/fail acceptance.
"""

from experiments.megakernel.spec import (
    ALLCLOSE_ATOL,
    ALLCLOSE_RTOL,
    DEFAULT_SPEC,
    FIXED_SEED,
    INPUT_SCALE,
    K,
    K_TILE,
    M,
    MAX_MISMATCH_RATIO,
    N,
    RATIO_ATOL,
    RATIO_RTOL,
    TILE_M,
    TILE_N,
    ErrorReport,
    MK1Golden,
    MK1Inputs,
    MK1ProblemSpec,
    compute_golden,
    evaluate_bf16_error,
    make_inputs,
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
