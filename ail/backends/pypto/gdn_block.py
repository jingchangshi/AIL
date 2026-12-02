"""Ascend950 (A5) PyPTO BF16 projections, out_proj fix, and gated_rmsnorm for Qwen3.8 GDN."""

from __future__ import annotations

import math
from typing import Any

import pypto.language as pl
import torch

from ail.backends.pypto.dtypes import (
    A5_CUBE_FRACTAL_ALIGN,
    ail_dtype_to_pypto,
    compute_numeric_metrics,
    normalize_dtype_name,
    validate_bf16_gemm_shapes,
)
from ail.contracts.errors import UnsupportedShapeError
from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig

_K_TILE_CANDIDATES = (256, 128, 64, 32, 16)
_MN_TILE_CANDIDATES = (128, 64, 32, 16)


def _select_largest_divisor(dim: int, candidates: tuple[int, ...]) -> int:
    for cand in candidates:
        if dim % cand == 0:
            return cand
    return A5_CUBE_FRACTAL_ALIGN


def describe_linear_tiling(m: int, k: int, n: int) -> dict[str, Any]:
    """Describe logical shape, physical A5 fractal tile box, and padding for Y = X @ W^T."""
    validate_bf16_gemm_shapes((m, k), (k, n), (m, n), out_dtype="bf16", require_aligned_mn=False)
    k_tile = _select_largest_divisor(k, _K_TILE_CANDIDATES)
    aligned = (m % A5_CUBE_FRACTAL_ALIGN == 0) and (n % A5_CUBE_FRACTAL_ALIGN == 0)
    if m == 1:
        m_tile = A5_CUBE_FRACTAL_ALIGN
        n_tile = _select_largest_divisor(n, _MN_TILE_CANDIDATES) if n % A5_CUBE_FRACTAL_ALIGN == 0 else A5_CUBE_FRACTAL_ALIGN
    elif aligned:
        m_tile = _select_largest_divisor(m, _MN_TILE_CANDIDATES)
        n_tile = _select_largest_divisor(n, _MN_TILE_CANDIDATES)
    else:
        m_tile = A5_CUBE_FRACTAL_ALIGN
        n_tile = _select_largest_divisor(n, _MN_TILE_CANDIDATES) if n % A5_CUBE_FRACTAL_ALIGN == 0 else A5_CUBE_FRACTAL_ALIGN

    m_pad = ((m + A5_CUBE_FRACTAL_ALIGN - 1) // A5_CUBE_FRACTAL_ALIGN) * A5_CUBE_FRACTAL_ALIGN
    n_pad = ((n + A5_CUBE_FRACTAL_ALIGN - 1) // A5_CUBE_FRACTAL_ALIGN) * A5_CUBE_FRACTAL_ALIGN
    return {
        "logical_shape": (m, k, n),
        "m_tile": m_tile,
        "n_tile": n_tile,
        "k_tile": k_tile,
        "physical_box_mn": (m_pad, n_pad),
        "padding_rows": m_pad - m,
        "padding_cols": n_pad - n,
        "aligned_mn": aligned,
        "is_decode_t1": m == 1,
        "cross_core_slot_num": 1,
        "local_slot_num_omitted": True,
    }


def make_bf16_linear_kernel(
    m: int,
    k: int,
    n: int,
    *,
    out_dtype: str = "bf16",
    name: str = "bf16_linear",
) -> Any:
    """Build an A5-compatible BF16 linear projection Y[M, N] = X[M, K] @ W[N, K]^T.

    Accumulates in FP32 via Cube ``pl.matmul`` / ``pl.matmul_acc`` and omits
    ``local_slot_num`` from ``pl.cross_core_slot(slot_num=1)`` (required on Ascend950 A5).
    Supports both aligned/unaligned Prefill (``M >= 1``) and ``M=1`` Decode via
    minimal 16-row fractal L1 padding (``valid_shape=[1, k_tile]``) with
    ``set_validshape`` writeback of only the valid ``[1, n_eff]`` row.
    """
    m, k, n = validate_bf16_gemm_shapes(
        (m, k), (k, n), (m, n), out_dtype=out_dtype, require_aligned_mn=False
    )
    norm_out = normalize_dtype_name(out_dtype)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    tiling = describe_linear_tiling(m, k, n)
    m_tile: int = tiling["m_tile"]
    n_tile: int = tiling["n_tile"]
    k_tile: int = tiling["k_tile"]
    k_steps = k // k_tile
    mb = (m + m_tile - 1) // m_tile
    nb = (n + n_tile - 1) // n_tile
    aligned_tiles = (m % m_tile == 0) and (n % n_tile == 0)

    if aligned_tiles and norm_out == "bf16":

        @pl.jit
        def bf16_linear_aligned_bf16(
            x: pl.Tensor[[m, k], pl.BF16],
            w: pl.Tensor[[n, k], pl.BF16],
            y: pl.Out[pl.Tensor[[m, n], pl.BF16]],
        ) -> pl.Tensor[[m, n], pl.BF16]:
            for blk in pl.spmd(
                mb * nb,
                name_hint="gdn_bf16_linear_aligned",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mi = blk // nb
                ni = blk % nb
                m0 = mi * m_tile
                n0 = ni * n_tile
                acc = pl.matmul(
                    x[m0 : m0 + m_tile, 0:k_tile],
                    w[n0 : n0 + n_tile, 0:k_tile],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_steps, stage=2):
                    k0 = kb * k_tile
                    acc = pl.matmul_acc(
                        acc,
                        x[m0 : m0 + m_tile, k0 : k0 + k_tile],
                        w[n0 : n0 + n_tile, k0 : k0 + k_tile],
                        b_trans=True,
                    )
                y[m0 : m0 + m_tile, n0 : n0 + n_tile] = pl.cast(acc, pl.BF16, mode="rint")
            return y

        return bf16_linear_aligned_bf16

    if aligned_tiles and norm_out == "fp32":

        @pl.jit
        def bf16_linear_aligned_fp32(
            x: pl.Tensor[[m, k], pl.BF16],
            w: pl.Tensor[[n, k], pl.BF16],
            y: pl.Out[pl.Tensor[[m, n], pl.FP32]],
        ) -> pl.Tensor[[m, n], pl.FP32]:
            for blk in pl.spmd(
                mb * nb,
                name_hint="gdn_bf16_linear_aligned_fp32",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mi = blk // nb
                ni = blk % nb
                m0 = mi * m_tile
                n0 = ni * n_tile
                acc = pl.matmul(
                    x[m0 : m0 + m_tile, 0:k_tile],
                    w[n0 : n0 + n_tile, 0:k_tile],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_steps, stage=2):
                    k0 = kb * k_tile
                    acc = pl.matmul_acc(
                        acc,
                        x[m0 : m0 + m_tile, k0 : k0 + k_tile],
                        w[n0 : n0 + n_tile, k0 : k0 + k_tile],
                        b_trans=True,
                    )
                y[m0 : m0 + m_tile, n0 : n0 + n_tile] = acc
            return y

        return bf16_linear_aligned_fp32

    if norm_out == "bf16":

        @pl.jit
        def bf16_linear_boundary_bf16(
            x: pl.Tensor[[m, k], pl.BF16],
            w: pl.Tensor[[n, k], pl.BF16],
            y: pl.Out[pl.Tensor[[m, n], pl.BF16]],
        ) -> pl.Tensor[[m, n], pl.BF16]:
            for blk in pl.spmd(
                mb * nb,
                name_hint="gdn_bf16_linear_boundary",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mi = blk // nb
                ni = blk % nb
                m0 = mi * m_tile
                n0 = ni * n_tile
                m_eff = pl.min(m_tile, m - m0)
                n_eff = pl.min(n_tile, n - n0)
                xv0 = pl.slice(x, [m_tile, k_tile], [m0, 0], valid_shape=[m_eff, k_tile], clamp=True)
                wv0 = pl.slice(w, [n_tile, k_tile], [n0, 0], valid_shape=[n_eff, k_tile], clamp=True)
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, k_steps, stage=2):
                    k0 = kb * k_tile
                    xv = pl.slice(
                        x, [m_tile, k_tile], [m0, k0], valid_shape=[m_eff, k_tile], clamp=True
                    )
                    wv = pl.slice(
                        w, [n_tile, k_tile], [n0, k0], valid_shape=[n_eff, k_tile], clamp=True
                    )
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                res = pl.cast(acc, pl.BF16, mode="rint")
                res_valid = pl.set_validshape(res, m_eff, n_eff)
                y = pl.assemble(y, res_valid, [m0, n0])
            return y

        return bf16_linear_boundary_bf16

    @pl.jit
    def bf16_linear_boundary_fp32(
        x: pl.Tensor[[m, k], pl.BF16],
        w: pl.Tensor[[n, k], pl.BF16],
        y: pl.Out[pl.Tensor[[m, n], pl.FP32]],
    ) -> pl.Tensor[[m, n], pl.FP32]:
        for blk in pl.spmd(
            mb * nb,
            name_hint="gdn_bf16_linear_boundary_fp32",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mi = blk // nb
            ni = blk % nb
            m0 = mi * m_tile
            n0 = ni * n_tile
            m_eff = pl.min(m_tile, m - m0)
            n_eff = pl.min(n_tile, n - n0)
            xv0 = pl.slice(x, [m_tile, k_tile], [m0, 0], valid_shape=[m_eff, k_tile], clamp=True)
            wv0 = pl.slice(w, [n_tile, k_tile], [n0, 0], valid_shape=[n_eff, k_tile], clamp=True)
            acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps, stage=2):
                k0 = kb * k_tile
                xv = pl.slice(
                    x, [m_tile, k_tile], [m0, k0], valid_shape=[m_eff, k_tile], clamp=True
                )
                wv = pl.slice(
                    w, [n_tile, k_tile], [n0, k0], valid_shape=[n_eff, k_tile], clamp=True
                )
                acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
            res_valid = pl.set_validshape(acc, m_eff, n_eff)
            y = pl.assemble(y, res_valid, [m0, n0])
        return y

    return bf16_linear_boundary_fp32


def make_in_proj_qkv_kernel(t: int, cfg: Qwen38GdnConfig, *, out_dtype: str = "bf16") -> Any:
    """Build A5 BF16 ``in_proj_qkv`` kernel: ``[T, hidden] @ [qkv_width, hidden]^T``."""
    return make_bf16_linear_kernel(t, cfg.hidden_size, cfg.qkv_width, out_dtype=out_dtype, name="in_proj_qkv")


def make_in_proj_z_kernel(t: int, cfg: Qwen38GdnConfig, *, out_dtype: str = "bf16") -> Any:
    """Build A5 BF16 ``in_proj_z`` kernel: ``[T, hidden] @ [value_width, hidden]^T``."""
    return make_bf16_linear_kernel(t, cfg.hidden_size, cfg.value_width, out_dtype=out_dtype, name="in_proj_z")


def make_in_proj_a_kernel(t: int, cfg: Qwen38GdnConfig, *, out_dtype: str = "bf16") -> Any:
    """Build A5 BF16 ``in_proj_a`` kernel: ``[T, hidden] @ [H, hidden]^T``."""
    return make_bf16_linear_kernel(
        t, cfg.hidden_size, cfg.linear_num_value_heads, out_dtype=out_dtype, name="in_proj_a"
    )


def make_in_proj_b_kernel(t: int, cfg: Qwen38GdnConfig, *, out_dtype: str = "bf16") -> Any:
    """Build A5 BF16 ``in_proj_b`` kernel: ``[T, hidden] @ [H, hidden]^T``."""
    return make_bf16_linear_kernel(
        t, cfg.hidden_size, cfg.linear_num_value_heads, out_dtype=out_dtype, name="in_proj_b"
    )


def make_in_proj_ab_kernel(t: int, cfg: Qwen38GdnConfig, *, out_dtype: str = "bf16") -> Any:
    """Build fused A5 BF16 ``in_proj_ab`` kernel: ``[T, hidden] @ [2*H, hidden]^T -> (a_proj, b_proj)``."""
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out != "bf16":
        raise UnsupportedShapeError(f"in_proj_ab supports 'bf16' output, got {out_dtype!r}")
    h = cfg.linear_num_value_heads
    k = cfg.hidden_size
    ab_w = 2 * h
    tiling = describe_linear_tiling(t, k, ab_w)
    m_tile: int = tiling["m_tile"]
    k_tile: int = tiling["k_tile"]
    if ab_w > 128:
        raise UnsupportedShapeError(f"in_proj_ab expects 2*H <= 128, got {ab_w}")
    k_steps = k // k_tile
    mb = (t + m_tile - 1) // m_tile

    if h % A5_CUBE_FRACTAL_ALIGN == 0:
        n_tile = ((ab_w + A5_CUBE_FRACTAL_ALIGN - 1) // A5_CUBE_FRACTAL_ALIGN) * A5_CUBE_FRACTAL_ALIGN

        @pl.jit
        def gdn_in_proj_ab(
            x: pl.Tensor[[t, k], pl.BF16],
            w_ab: pl.Tensor[[ab_w, k], pl.BF16],
            a_proj: pl.Out[pl.Tensor[[t, h], pl.BF16]],
            b_proj: pl.Out[pl.Tensor[[t, h], pl.BF16]],
        ) -> tuple[pl.Tensor[[t, h], pl.BF16], pl.Tensor[[t, h], pl.BF16]]:
            for blk in pl.spmd(
                mb,
                name_hint="gdn_in_proj_ab",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                m0 = blk * m_tile
                m_eff = pl.min(m_tile, t - m0)
                xv0 = pl.slice(x, [m_tile, k_tile], [m0, 0], valid_shape=[m_eff, k_tile], clamp=True)
                wv0 = pl.slice(w_ab, [n_tile, k_tile], [0, 0], valid_shape=[ab_w, k_tile], clamp=True)
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, k_steps, stage=2):
                    k0 = kb * k_tile
                    xv = pl.slice(x, [m_tile, k_tile], [m0, k0], valid_shape=[m_eff, k_tile], clamp=True)
                    wv = pl.slice(w_ab, [n_tile, k_tile], [0, k0], valid_shape=[ab_w, k_tile], clamp=True)
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                ab_bf = pl.cast(acc, target_type=pl.BF16, mode="rint")
                a_bf = pl.slice(ab_bf, [m_tile, h], [0, 0], valid_shape=[m_eff, h])
                b_bf = pl.slice(ab_bf, [m_tile, h], [0, h], valid_shape=[m_eff, h])
                a_proj = pl.assemble(a_proj, a_bf, [m0, 0])
                b_proj = pl.assemble(b_proj, b_bf, [m0, 0])
            return a_proj, b_proj

        return gdn_in_proj_ab

    h_pad = ((h + A5_CUBE_FRACTAL_ALIGN - 1) // A5_CUBE_FRACTAL_ALIGN) * A5_CUBE_FRACTAL_ALIGN

    @pl.jit
    def gdn_in_proj_ab_split(
        x: pl.Tensor[[t, k], pl.BF16],
        w_ab: pl.Tensor[[ab_w, k], pl.BF16],
        a_proj: pl.Out[pl.Tensor[[t, h], pl.BF16]],
        b_proj: pl.Out[pl.Tensor[[t, h], pl.BF16]],
    ) -> tuple[pl.Tensor[[t, h], pl.BF16], pl.Tensor[[t, h], pl.BF16]]:
        for blk in pl.spmd(
            mb,
            name_hint="gdn_in_proj_ab_split",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            m0 = blk * m_tile
            m_eff = pl.min(m_tile, t - m0)
            xv0 = pl.slice(x, [m_tile, k_tile], [m0, 0], valid_shape=[m_eff, k_tile], clamp=True)
            wa0 = pl.slice(w_ab, [h_pad, k_tile], [0, 0], valid_shape=[h, k_tile], clamp=True)
            wb0 = pl.slice(w_ab, [h_pad, k_tile], [h, 0], valid_shape=[h, k_tile], clamp=True)
            acc_a = pl.matmul(xv0, wa0, b_trans=True, out_dtype=pl.FP32)
            acc_b = pl.matmul(xv0, wb0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps, stage=2):
                k0 = kb * k_tile
                xv = pl.slice(x, [m_tile, k_tile], [m0, k0], valid_shape=[m_eff, k_tile], clamp=True)
                wa = pl.slice(w_ab, [h_pad, k_tile], [0, k0], valid_shape=[h, k_tile], clamp=True)
                wb = pl.slice(w_ab, [h_pad, k_tile], [h, k0], valid_shape=[h, k_tile], clamp=True)
                acc_a = pl.matmul_acc(acc_a, xv, wa, b_trans=True)
                acc_b = pl.matmul_acc(acc_b, xv, wb, b_trans=True)
            a_bf = pl.cast(acc_a, target_type=pl.BF16, mode="rint")
            b_bf = pl.cast(acc_b, target_type=pl.BF16, mode="rint")
            a_proj = pl.assemble(a_proj, pl.set_validshape(a_bf, m_eff, h), [m0, 0])
            b_proj = pl.assemble(b_proj, pl.set_validshape(b_bf, m_eff, h), [m0, 0])
        return a_proj, b_proj

    return gdn_in_proj_ab_split


def make_out_proj_kernel(t: int, cfg: Qwen38GdnConfig, *, out_dtype: str = "bf16") -> Any:
    """Build A5 BF16 ``out_proj`` kernel omitting ``local_slot_num`` (fixes cross_core_pipe.cpp:480)."""
    return make_bf16_linear_kernel(
        t, cfg.value_width, cfg.hidden_size, out_dtype=out_dtype, name="out_proj"
    )


def make_gated_rmsnorm_kernel(
    t: int,
    h: int,
    d: int,
    *,
    eps: float = 1e-6,
    o_dtype: str = "bf16",
    out_dtype: str = "bf16",
) -> Any:
    """Build A5 Gated RMSNorm kernel: ``o * rsqrt(mean(o^2) + eps) * norm_w * silu(z)``.

    Operates on flattened ``[T, H*D]`` buffers (matching ``PyPTOGdnPrefill``/``PyPTOGdnDecode``
    ``out_o`` and ``in_proj_z`` output ``z``), reshaping each token to ``[H, D]`` on Vec.
    """
    if isinstance(t, bool) or not isinstance(t, int) or t <= 0:
        raise UnsupportedShapeError(f"t must be a positive int, got {t!r}")
    if isinstance(h, bool) or not isinstance(h, int) or h <= 0:
        raise UnsupportedShapeError(f"h must be a positive int, got {h!r}")
    if isinstance(d, bool) or not isinstance(d, int) or d < 16 or d % 16 != 0:
        raise UnsupportedShapeError(
            f"d must be a positive multiple of 16 for A5 32-byte BF16 Vec alignment, got {d!r}"
        )
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or eps <= 0 or not math.isfinite(eps):
        raise UnsupportedShapeError(f"eps must be a finite positive float, got {eps!r}")

    norm_o = normalize_dtype_name(o_dtype)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_o not in ("bf16", "fp32"):
        raise UnsupportedShapeError(f"gated_rmsnorm o_dtype must be bf16/fp32, got {o_dtype!r}")
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(f"gated_rmsnorm out_dtype must be bf16/fp32, got {out_dtype!r}")

    val_w = h * d
    h_pad = ((h + 7) // 8) * 8
    pad_w = h_pad * d
    need_h_pad = h_pad != h
    tok_tile = 1 if t < 16 else 8
    n_blk = (t + tok_tile - 1) // tok_tile
    eps_f = float(eps)
    inv_d = 1.0 / float(d)
    o_pl = ail_dtype_to_pypto(norm_o)
    out_pl = ail_dtype_to_pypto(norm_out)

    if not need_h_pad and norm_o == "bf16" and norm_out == "bf16":

        @pl.jit
        def gated_rmsnorm_bf16_to_bf16(
            o: pl.Tensor[[t, val_w], pl.BF16],
            z: pl.Tensor[[t, val_w], pl.BF16],
            norm_w: pl.Tensor[[d], pl.BF16],
            y: pl.Out[pl.Tensor[[t, val_w], pl.BF16]],
        ) -> pl.Tensor[[t, val_w], pl.BF16]:
            for blk in pl.spmd(n_blk, name_hint="gdn_gated_rmsnorm"):
                t0 = blk * tok_tile
                w_row = pl.cast(pl.reshape(norm_w[:], [1, d]), target_type=pl.FP32)
                for i in pl.pipeline(tok_tile, stage=2):
                    r0 = pl.min(t0 + i, t - 1)
                    of = pl.reshape(pl.cast(o[r0 : r0 + 1, :], target_type=pl.FP32), [h, d])
                    inv_rms = pl.rsqrt(
                        pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_d), eps_f),
                        high_precision=True,
                    )
                    weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                    zf = pl.reshape(pl.cast(z[r0 : r0 + 1, :], target_type=pl.FP32), [h, d])
                    gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                    res = pl.cast(pl.mul(weighted, gate), target_type=pl.BF16, mode="rint")
                    y[r0 : r0 + 1, :] = pl.reshape(res, [1, val_w])
            return y

        return gated_rmsnorm_bf16_to_bf16

    if not need_h_pad and norm_o == "fp32" and norm_out == "bf16":

        @pl.jit
        def gated_rmsnorm_fp32_to_bf16(
            o: pl.Tensor[[t, val_w], pl.FP32],
            z: pl.Tensor[[t, val_w], pl.BF16],
            norm_w: pl.Tensor[[d], pl.BF16],
            y: pl.Out[pl.Tensor[[t, val_w], pl.BF16]],
        ) -> pl.Tensor[[t, val_w], pl.BF16]:
            for blk in pl.spmd(n_blk, name_hint="gdn_gated_rmsnorm_f32"):
                t0 = blk * tok_tile
                w_row = pl.cast(pl.reshape(norm_w[:], [1, d]), target_type=pl.FP32)
                for i in pl.pipeline(tok_tile, stage=2):
                    r0 = pl.min(t0 + i, t - 1)
                    of = pl.reshape(o[r0 : r0 + 1, :], [h, d])
                    inv_rms = pl.rsqrt(
                        pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_d), eps_f),
                        high_precision=True,
                    )
                    weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                    zf = pl.reshape(pl.cast(z[r0 : r0 + 1, :], target_type=pl.FP32), [h, d])
                    gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                    res = pl.cast(pl.mul(weighted, gate), target_type=pl.BF16, mode="rint")
                    y[r0 : r0 + 1, :] = pl.reshape(res, [1, val_w])
            return y

        return gated_rmsnorm_fp32_to_bf16

    if not need_h_pad and norm_o == "bf16" and norm_out == "fp32":

        @pl.jit
        def gated_rmsnorm_bf16_to_fp32(
            o: pl.Tensor[[t, val_w], pl.BF16],
            z: pl.Tensor[[t, val_w], pl.BF16],
            norm_w: pl.Tensor[[d], pl.BF16],
            y: pl.Out[pl.Tensor[[t, val_w], pl.FP32]],
        ) -> pl.Tensor[[t, val_w], pl.FP32]:
            for blk in pl.spmd(n_blk, name_hint="gdn_gated_rmsnorm_out_f32"):
                t0 = blk * tok_tile
                w_row = pl.cast(pl.reshape(norm_w[:], [1, d]), target_type=pl.FP32)
                for i in pl.pipeline(tok_tile, stage=2):
                    r0 = pl.min(t0 + i, t - 1)
                    of = pl.reshape(pl.cast(o[r0 : r0 + 1, :], target_type=pl.FP32), [h, d])
                    inv_rms = pl.rsqrt(
                        pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_d), eps_f),
                        high_precision=True,
                    )
                    weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                    zf = pl.reshape(pl.cast(z[r0 : r0 + 1, :], target_type=pl.FP32), [h, d])
                    gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                    res = pl.mul(weighted, gate)
                    y[r0 : r0 + 1, :] = pl.reshape(res, [1, val_w])
            return y

        return gated_rmsnorm_bf16_to_fp32

    if not need_h_pad and norm_o == "fp32" and norm_out == "fp32":

        @pl.jit
        def gated_rmsnorm_fp32_to_fp32(
            o: pl.Tensor[[t, val_w], pl.FP32],
            z: pl.Tensor[[t, val_w], pl.BF16],
            norm_w: pl.Tensor[[d], pl.BF16],
            y: pl.Out[pl.Tensor[[t, val_w], pl.FP32]],
        ) -> pl.Tensor[[t, val_w], pl.FP32]:
            for blk in pl.spmd(n_blk, name_hint="gdn_gated_rmsnorm_f32_f32"):
                t0 = blk * tok_tile
                w_row = pl.cast(pl.reshape(norm_w[:], [1, d]), target_type=pl.FP32)
                for i in pl.pipeline(tok_tile, stage=2):
                    r0 = pl.min(t0 + i, t - 1)
                    of = pl.reshape(o[r0 : r0 + 1, :], [h, d])
                    inv_rms = pl.rsqrt(
                        pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_d), eps_f),
                        high_precision=True,
                    )
                    weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                    zf = pl.reshape(pl.cast(z[r0 : r0 + 1, :], target_type=pl.FP32), [h, d])
                    gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                    res = pl.mul(weighted, gate)
                    y[r0 : r0 + 1, :] = pl.reshape(res, [1, val_w])
            return y

        return gated_rmsnorm_fp32_to_fp32

    # Padded head count path (e.g., H=6 -> H_pad=8 for 32-byte Vec alignment in small test configs).
    if norm_o == "bf16" and norm_out == "bf16":

        @pl.jit
        def gated_rmsnorm_pad_bf16(
            o: pl.Tensor[[t, val_w], o_pl],
            z: pl.Tensor[[t, val_w], pl.BF16],
            norm_w: pl.Tensor[[d], pl.BF16],
            y: pl.Out[pl.Tensor[[t, val_w], out_pl]],
        ) -> pl.Tensor[[t, val_w], out_pl]:
            for blk in pl.spmd(n_blk, name_hint="gdn_gated_rmsnorm_pad"):
                t0 = blk * tok_tile
                w_row = pl.cast(pl.reshape(norm_w[:], [1, d]), target_type=pl.FP32)
                for i in pl.pipeline(tok_tile, stage=2):
                    r0 = pl.min(t0 + i, t - 1)
                    o_flat = pl.set_validshape(
                        pl.slice(o, [1, pad_w], [r0, 0], valid_shape=[1, val_w], clamp=True),
                        1,
                        pad_w,
                    )
                    of = pl.reshape(pl.cast(o_flat, target_type=pl.FP32), [h_pad, d])
                    inv_rms = pl.rsqrt(
                        pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_d), eps_f),
                        high_precision=True,
                    )
                    weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                    z_flat = pl.set_validshape(
                        pl.slice(z, [1, pad_w], [r0, 0], valid_shape=[1, val_w], clamp=True),
                        1,
                        pad_w,
                    )
                    zf = pl.reshape(pl.cast(z_flat, target_type=pl.FP32), [h_pad, d])
                    gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                    res_flat = pl.reshape(pl.cast(pl.mul(weighted, gate), target_type=pl.BF16, mode="rint"), [1, pad_w])
                    y = pl.assemble(y, pl.set_validshape(res_flat, 1, val_w), [r0, 0])
            return y

        return gated_rmsnorm_pad_bf16

    if norm_o == "fp32" and norm_out == "bf16":

        @pl.jit
        def gated_rmsnorm_pad_o32_bf16(
            o: pl.Tensor[[t, val_w], o_pl],
            z: pl.Tensor[[t, val_w], pl.BF16],
            norm_w: pl.Tensor[[d], pl.BF16],
            y: pl.Out[pl.Tensor[[t, val_w], out_pl]],
        ) -> pl.Tensor[[t, val_w], out_pl]:
            for blk in pl.spmd(n_blk, name_hint="gdn_gated_rmsnorm_pad_o32"):
                t0 = blk * tok_tile
                w_row = pl.cast(pl.reshape(norm_w[:], [1, d]), target_type=pl.FP32)
                for i in pl.pipeline(tok_tile, stage=2):
                    r0 = pl.min(t0 + i, t - 1)
                    o_flat = pl.set_validshape(
                        pl.slice(o, [1, pad_w], [r0, 0], valid_shape=[1, val_w], clamp=True),
                        1,
                        pad_w,
                    )
                    of = pl.reshape(o_flat, [h_pad, d])
                    inv_rms = pl.rsqrt(
                        pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_d), eps_f),
                        high_precision=True,
                    )
                    weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                    z_flat = pl.set_validshape(
                        pl.slice(z, [1, pad_w], [r0, 0], valid_shape=[1, val_w], clamp=True),
                        1,
                        pad_w,
                    )
                    zf = pl.reshape(pl.cast(z_flat, target_type=pl.FP32), [h_pad, d])
                    gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                    res_flat = pl.reshape(pl.cast(pl.mul(weighted, gate), target_type=pl.BF16, mode="rint"), [1, pad_w])
                    y = pl.assemble(y, pl.set_validshape(res_flat, 1, val_w), [r0, 0])
            return y

        return gated_rmsnorm_pad_o32_bf16

    if norm_o == "bf16" and norm_out == "fp32":

        @pl.jit
        def gated_rmsnorm_pad_bf16_o_f32(
            o: pl.Tensor[[t, val_w], o_pl],
            z: pl.Tensor[[t, val_w], pl.BF16],
            norm_w: pl.Tensor[[d], pl.BF16],
            y: pl.Out[pl.Tensor[[t, val_w], out_pl]],
        ) -> pl.Tensor[[t, val_w], out_pl]:
            for blk in pl.spmd(n_blk, name_hint="gdn_gated_rmsnorm_pad_of32"):
                t0 = blk * tok_tile
                w_row = pl.cast(pl.reshape(norm_w[:], [1, d]), target_type=pl.FP32)
                for i in pl.pipeline(tok_tile, stage=2):
                    r0 = pl.min(t0 + i, t - 1)
                    o_flat = pl.set_validshape(
                        pl.slice(o, [1, pad_w], [r0, 0], valid_shape=[1, val_w], clamp=True),
                        1,
                        pad_w,
                    )
                    of = pl.reshape(pl.cast(o_flat, target_type=pl.FP32), [h_pad, d])
                    inv_rms = pl.rsqrt(
                        pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_d), eps_f),
                        high_precision=True,
                    )
                    weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                    z_flat = pl.set_validshape(
                        pl.slice(z, [1, pad_w], [r0, 0], valid_shape=[1, val_w], clamp=True),
                        1,
                        pad_w,
                    )
                    zf = pl.reshape(pl.cast(z_flat, target_type=pl.FP32), [h_pad, d])
                    gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                    res_flat = pl.reshape(pl.mul(weighted, gate), [1, pad_w])
                    y = pl.assemble(y, pl.set_validshape(res_flat, 1, val_w), [r0, 0])
            return y

        return gated_rmsnorm_pad_bf16_o_f32

    @pl.jit
    def gated_rmsnorm_pad_fp32(
        o: pl.Tensor[[t, val_w], o_pl],
        z: pl.Tensor[[t, val_w], pl.BF16],
        norm_w: pl.Tensor[[d], pl.BF16],
        y: pl.Out[pl.Tensor[[t, val_w], out_pl]],
    ) -> pl.Tensor[[t, val_w], out_pl]:
        for blk in pl.spmd(n_blk, name_hint="gdn_gated_rmsnorm_pad_f32"):
            t0 = blk * tok_tile
            w_row = pl.cast(pl.reshape(norm_w[:], [1, d]), target_type=pl.FP32)
            for i in pl.pipeline(tok_tile, stage=2):
                r0 = pl.min(t0 + i, t - 1)
                o_flat = pl.set_validshape(
                    pl.slice(o, [1, pad_w], [r0, 0], valid_shape=[1, val_w], clamp=True),
                    1,
                    pad_w,
                )
                of = pl.reshape(o_flat, [h_pad, d])
                inv_rms = pl.rsqrt(
                    pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_d), eps_f),
                    high_precision=True,
                )
                weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                z_flat = pl.set_validshape(
                    pl.slice(z, [1, pad_w], [r0, 0], valid_shape=[1, val_w], clamp=True),
                    1,
                    pad_w,
                )
                zf = pl.reshape(pl.cast(z_flat, target_type=pl.FP32), [h_pad, d])
                gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                res_flat = pl.reshape(pl.mul(weighted, gate), [1, pad_w])
                y = pl.assemble(y, pl.set_validshape(res_flat, 1, val_w), [r0, 0])
        return y

    return gated_rmsnorm_pad_fp32


def evaluate_block_metrics(
    actual: torch.Tensor,
    golden: torch.Tensor,
    *,
    rtol: float = 3e-2,
    atol: float = 3e-2,
    min_cos_sim: float = 0.999,
    max_rel_l2: float = 2e-2,
) -> dict[str, Any]:
    """Compute frozen P1 numerical metrics and threshold checks against an independent oracle."""
    a_cpu = actual.detach().cpu()
    g_cpu = golden.detach().cpu()
    if tuple(a_cpu.shape) != tuple(g_cpu.shape):
        raise UnsupportedShapeError(
            f"Metric shape mismatch: actual={tuple(a_cpu.shape)}, golden={tuple(g_cpu.shape)}"
        )
    a_f = a_cpu.to(torch.float64)
    g_f = g_cpu.to(torch.float64)
    nan_count = int(torch.isnan(a_f).sum().item())
    inf_count = int(torch.isinf(a_f).sum().item())
    base = compute_numeric_metrics(a_f, g_f)
    tol = atol + rtol * g_f.abs()
    diff = (a_f - g_f).abs()
    mismatch_mask = (diff > tol) | torch.isnan(a_f) | torch.isinf(a_f)
    mismatch_count = int(mismatch_mask.sum().item())
    first_mismatch_index: tuple[int, ...] | None = None
    if mismatch_count > 0:
        first_flat = int(torch.nonzero(mismatch_mask.reshape(-1), as_tuple=False)[0].item())
        first_mismatch_index = tuple(int(v) for v in torch.unravel_index(torch.tensor(first_flat), a_f.shape))
    passed = (
        nan_count == 0
        and inf_count == 0
        and mismatch_count == 0
        and base["cosine_sim"] >= min_cos_sim
        and base["rel_l2_err"] <= max_rel_l2
    )
    return {
        "max_abs_error": base["max_abs_err"],
        "max_rel_error": base["max_rel_err"],
        "relative_l2_error": base["rel_l2_err"],
        "cosine_similarity": base["cosine_sim"],
        "mismatch_count": mismatch_count,
        "numel": int(a_f.numel()),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "first_mismatch_index": first_mismatch_index,
        "shape": list(a_cpu.shape),
        "dtype": str(a_cpu.dtype),
        "thresholds": {
            "rtol": rtol,
            "atol": atol,
            "min_cos_sim": min_cos_sim,
            "max_rel_l2": max_rel_l2,
        },
        "passed": passed,
    }


__all__ = [
    "describe_linear_tiling",
    "evaluate_block_metrics",
    "make_bf16_linear_kernel",
    "make_gated_rmsnorm_kernel",
    "make_in_proj_a_kernel",
    "make_in_proj_ab_kernel",
    "make_in_proj_b_kernel",
    "make_in_proj_qkv_kernel",
    "make_in_proj_z_kernel",
    "make_out_proj_kernel",
]
