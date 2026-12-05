"""Ascend950 (A5) PyPTO Zero-Centered RMSNorm, Residual Add, and SwiGLU MLP runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
import time
from weakref import WeakKeyDictionary, WeakValueDictionary

import pypto.language as pl
import torch

from ail.backends.pypto.backend import PyPTOBackend, _resolve_runtime_name
from ail.backends.pypto.dtypes import (
    A5_CUBE_FRACTAL_ALIGN,
    normalize_dtype_name,
    to_host_torch_tensor,
)
from ail.backends.pypto.gdn_block import make_bf16_linear_kernel
from ail.backends.pypto.p2_contracts import DEFAULT_PREFILL_CHUNK_TOKENS
from ail.contracts.backend import (
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    ExecutionResult,
    HostArray,
    MetadataValue,
    ProgramSpec,
)
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.full_config import Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_weights import MlpLayerWeights

_MLP_NORM_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()

_T_DYN = pl.dynamic("T_DYN")
_VEC_ROW_TILE = 8
_MAX_DYN_WORKERS = 32
_SUPPORTED_MLP_RUNTIMES: tuple[str, ...] = (
    "tensormap_and_ringbuffer",
    "percounter",
    "host_build_graph",
)


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_aligned_dim(name: str, value: int) -> int:
    _validate_positive_int(name, value)
    if value < A5_CUBE_FRACTAL_ALIGN or value % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"{name} must be a multiple of {A5_CUBE_FRACTAL_ALIGN} for Ascend950 A5 alignment, "
            f"got {value}"
        )
    return value


def _eps_id(eps: float) -> str:
    return f"{float(eps):.17g}".replace("-", "m").replace("+", "p").replace(".", "d")


def _backend_runtime_name(backend: PyPTOBackend) -> str:
    runtime = getattr(backend, "_runtime_name", None)
    if isinstance(runtime, str) and runtime.strip():
        return _resolve_runtime_name(runtime)
    target = getattr(backend, "_target", None)
    if target is not None and hasattr(target, "runtime_kind"):
        return _resolve_runtime_name(str(target.runtime_kind))
    raise CompilationError("Unable to determine PyPTOBackend runtime")


def make_rmsnorm_kernel(
    seq_len: int,
    hidden_size: int,
    *,
    eps: float = 1e-6,
    zero_centered: bool = True,
) -> Callable[..., object]:
    """Build A5 BF16 RMSNorm kernel in FP32 accumulation.

    When ``zero_centered=True`` (Qwen3.5/3.8 standard pre/post/final/qk norm),
    computes ``(x_fp32 * rsqrt(mean(x_fp32^2) + eps) * (1.0 + weight_fp32)).bf16``.
    When ``zero_centered=False``, computes ``(... * weight_fp32).bf16``.
    Supports ``seq_len == 1`` (Decode) and chunked ``seq_len % 8 == 0`` (Prefill
    with runtime scalar ``valid_t <= seq_len``).
    """
    _validate_positive_int("seq_len", seq_len)
    _validate_aligned_dim("hidden_size", hidden_size)
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(float(eps))
        or float(eps) <= 0.0
    ):
        raise UnsupportedShapeError(f"eps must be a finite positive float, got {eps!r}")

    h_tile = math.gcd(512, hidden_size)
    n_h = hidden_size // h_tile
    row_tile = _VEC_ROW_TILE
    inv_h = 1.0 / float(hidden_size)
    eps_f = float(eps)

    if seq_len == 1:
        sub_rows = 8
        sub_cols = h_tile // sub_rows

        @pl.jit
        def rmsnorm_decode(
            x: pl.Tensor[[1, hidden_size], pl.BF16],
            weight: pl.Tensor[[hidden_size], pl.BF16],
            y: pl.Out[pl.Tensor[[1, hidden_size], pl.BF16]],
        ) -> pl.Tensor[[1, hidden_size], pl.BF16]:
            w_2d = pl.reshape(weight, [1, hidden_size])
            with_spmd_zero = 0
            for blk in pl.spmd(1, name_hint="rmsnorm_t1"):
                if blk == with_spmd_zero:
                    sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                    for hb in pl.range(n_h):
                        h0 = hb * h_tile
                        xf_r = pl.reshape(
                            pl.cast(x[0:1, h0 : h0 + h_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        sq_part = pl.reshape(pl.row_sum(pl.mul(xf_r, xf_r)), [1, sub_rows])
                        sq_8 = pl.add(sq_8, sq_part)
                    sq_8x8 = pl.col_expand_add(
                        pl.full([sub_rows, sub_rows], dtype=pl.FP32, value=0.0), sq_8
                    )
                    sum_1x8 = pl.reshape(pl.row_sum(sq_8x8), [1, sub_rows])
                    inv_rms_8 = pl.rsqrt(
                        pl.add(pl.mul(sum_1x8, inv_h), eps_f), high_precision=True
                    )
                    inv_rms_col = pl.reshape(inv_rms_8, [sub_rows, 1])
                    for hb in pl.range(n_h):
                        h0 = hb * h_tile
                        xf_r = pl.reshape(
                            pl.cast(x[0:1, h0 : h0 + h_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        w_r = pl.reshape(
                            pl.cast(w_2d[0:1, h0 : h0 + h_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        if zero_centered:
                            scale = pl.add(w_r, 1.0)
                        else:
                            scale = w_r
                        normed = pl.row_expand_mul(xf_r, inv_rms_col)
                        scaled = pl.mul(normed, scale)
                        out_bf = pl.cast(scaled, target_type=pl.BF16, mode="rint")
                        y[0:1, h0 : h0 + h_tile] = pl.reshape(out_bf, [1, h_tile])
            return y

        return rmsnorm_decode

    if seq_len % row_tile != 0:
        raise UnsupportedShapeError(
            f"Prefill RMSNorm capacity seq_len must be 1 or a multiple of {row_tile}, got {seq_len}"
        )
    n_blk = seq_len // row_tile

    @pl.jit
    def rmsnorm_prefill(
        x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
        weight: pl.Tensor[[hidden_size], pl.BF16],
        valid_t: pl.Scalar[pl.INT32],
        y: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
    ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
        w_2d = pl.reshape(weight, [1, hidden_size])
        for blk in pl.spmd(n_blk, name_hint="rmsnorm_prefill"):
            t0 = blk * row_tile
            if t0 < valid_t:
                t_eff = pl.min(row_tile, valid_t - t0)
                sq_sum = pl.full([1, row_tile], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h):
                    h0 = hb * h_tile
                    xf = pl.cast(x[t0 : t0 + row_tile, h0 : h0 + h_tile], target_type=pl.FP32)
                    sq_part = pl.reshape(pl.row_sum(pl.mul(xf, xf)), [1, row_tile])
                    sq_sum = pl.add(sq_sum, sq_part)
                inv_rms = pl.reshape(
                    pl.rsqrt(pl.add(pl.mul(sq_sum, inv_h), eps_f), high_precision=True),
                    [row_tile, 1],
                )
                for hb in pl.range(n_h):
                    h0 = hb * h_tile
                    xf = pl.cast(x[t0 : t0 + row_tile, h0 : h0 + h_tile], target_type=pl.FP32)
                    w_ch = pl.cast(w_2d[0:1, h0 : h0 + h_tile], target_type=pl.FP32)
                    if zero_centered:
                        scale = pl.add(w_ch, 1.0)
                    else:
                        scale = w_ch
                    normed = pl.row_expand_mul(xf, inv_rms)
                    scaled = pl.col_expand_mul(normed, scale)
                    out_bf = pl.cast(scaled, target_type=pl.BF16, mode="rint")
                    y = pl.assemble(y, pl.set_validshape(out_bf, t_eff, h_tile), [t0, h0])
        return y

    return rmsnorm_prefill


def make_residual_add_kernel(hidden_size: int) -> Callable[..., object]:
    """Build dynamic-T A5 BF16 residual add kernel: ``(x_fp32 + y_fp32).bf16``."""
    _validate_aligned_dim("hidden_size", hidden_size)
    h_tile = math.gcd(512, hidden_size)
    n_h = hidden_size // h_tile

    @pl.jit
    def residual_add_dyn(
        x: pl.Tensor[[_T_DYN, hidden_size], pl.BF16],
        y: pl.Tensor[[_T_DYN, hidden_size], pl.BF16],
        out: pl.Out[pl.Tensor[[_T_DYN, hidden_size], pl.BF16]],
    ) -> pl.Tensor[[_T_DYN, hidden_size], pl.BF16]:
        x.bind_dynamic(0, _T_DYN)
        y.bind_dynamic(0, _T_DYN)
        out.bind_dynamic(0, _T_DYN)
        t_dim = pl.tensor.dim(x, 0)
        n_work = t_dim * n_h
        workers = pl.min(n_work, _MAX_DYN_WORKERS)
        for blk in pl.spmd(workers, name_hint="residual_add_dyn"):
            for work_id in pl.range(blk, n_work, workers):
                ti = work_id // n_h
                h0 = (work_id % n_h) * h_tile
                xf = pl.cast(x[ti : ti + 1, h0 : h0 + h_tile], target_type=pl.FP32)
                yf = pl.cast(y[ti : ti + 1, h0 : h0 + h_tile], target_type=pl.FP32)
                out[ti : ti + 1, h0 : h0 + h_tile] = pl.cast(
                    pl.add(xf, yf), target_type=pl.BF16, mode="rint"
                )
        return out

    return residual_add_dyn


def make_swiglu_kernel(intermediate_size: int) -> Callable[..., object]:
    """Build dynamic-T A5 SwiGLU kernel: ``(silu(gate_fp32) * up_fp32).bf16``."""
    _validate_aligned_dim("intermediate_size", intermediate_size)
    c_tile = math.gcd(256, intermediate_size)
    n_c = intermediate_size // c_tile

    @pl.jit
    def swiglu_dyn(
        gate: pl.Tensor[[_T_DYN, intermediate_size], pl.BF16],
        up: pl.Tensor[[_T_DYN, intermediate_size], pl.BF16],
        out: pl.Out[pl.Tensor[[_T_DYN, intermediate_size], pl.BF16]],
    ) -> pl.Tensor[[_T_DYN, intermediate_size], pl.BF16]:
        gate.bind_dynamic(0, _T_DYN)
        up.bind_dynamic(0, _T_DYN)
        out.bind_dynamic(0, _T_DYN)
        t_dim = pl.tensor.dim(gate, 0)
        n_work = t_dim * n_c
        workers = pl.min(n_work, _MAX_DYN_WORKERS)
        for blk in pl.spmd(workers, name_hint="swiglu_dyn"):
            for work_id in pl.range(blk, n_work, workers):
                ti = work_id // n_c
                c0 = (work_id % n_c) * c_tile
                gf = pl.cast(gate[ti : ti + 1, c0 : c0 + c_tile], target_type=pl.FP32)
                uf = pl.cast(up[ti : ti + 1, c0 : c0 + c_tile], target_type=pl.FP32)
                sig = pl.recip(pl.add(pl.exp(pl.neg(gf)), 1.0), high_precision=True)
                act = pl.mul(pl.mul(gf, sig), uf)
                out[ti : ti + 1, c0 : c0 + c_tile] = pl.cast(
                    act, target_type=pl.BF16, mode="rint"
                )
        return out

    return swiglu_dyn


def pack_ffn_gate_up_weights(w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """Interleave ``[inter, hidden]`` gate & up weights by ``n_tile`` into ``[2*inter, hidden]``.

    Each output block ``nb`` stores ``w_gate[nb*n_tile:(nb+1)*n_tile]`` followed by
    ``w_up[nb*n_tile:(nb+1)*n_tile]`` contiguously. Net extra HBM bytes is 0 if this
    replaces separate ``w_gate``/``w_up``, or ``+2 * inter * hidden * 2`` bytes if kept
    alongside the standard ``[N, K]`` weights.
    """
    if w_gate.ndim != 2 or w_up.ndim != 2 or tuple(w_gate.shape) != tuple(w_up.shape):
        raise UnsupportedShapeError(
            f"w_gate and w_up must be matching 2D tensors, got {tuple(w_gate.shape)} and {tuple(w_up.shape)}"
        )
    inter = int(w_gate.shape[0])
    hidden = int(w_gate.shape[1])
    _validate_aligned_dim("intermediate_size", inter)
    _validate_aligned_dim("hidden_size", hidden)
    n_tile = math.gcd(128, inter)
    n_blocks = inter // n_tile
    stacked = torch.stack(
        [w_gate.reshape(n_blocks, n_tile, hidden), w_up.reshape(n_blocks, n_tile, hidden)],
        dim=1,
    )
    return stacked.reshape(2 * inter, hidden).contiguous()


def make_ffn_swiglu_composite_kernel(
    seq_len: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    with_residual: bool = False,
) -> Callable[..., object]:
    """Step 1 baseline composite FFN: ``gate_proj -> up_proj -> swiglu -> down_proj (+ res)`` in 1 launch."""
    _validate_positive_int("seq_len", seq_len)
    _validate_aligned_dim("hidden_size", hidden_size)
    _validate_aligned_dim("intermediate_size", intermediate_size)
    if seq_len != 1 and seq_len % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"Composite FFN seq_len must be 1 or a multiple of {A5_CUBE_FRACTAL_ALIGN}, got {seq_len}"
        )

    is_t1 = seq_len == 1
    m_tile = A5_CUBE_FRACTAL_ALIGN if is_t1 else min(64, seq_len)
    m_blocks = 1 if is_t1 else seq_len // m_tile
    k_hs = math.gcd(256, hidden_size)
    k_hs_steps = hidden_size // k_hs
    k_inter = math.gcd(256, intermediate_size)
    k_inter_steps = intermediate_size // k_inter
    n_inter = math.gcd(128, intermediate_size)
    n_inter_blocks = intermediate_size // n_inter
    n_hs = math.gcd(128, hidden_size)
    n_hs_blocks = hidden_size // n_hs
    sw_vec_tile = math.gcd(256, intermediate_size)
    sw_vec_blocks = intermediate_size // sw_vec_tile
    sw_row_tile = 1 if is_t1 else min(_VEC_ROW_TILE, seq_len)
    sw_row_blocks = 1 if is_t1 else seq_len // sw_row_tile

    if with_residual:

        @pl.jit
        def ffn_step1_res(
            x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
            w_gate: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
            w_up: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
            w_down: pl.Tensor[[hidden_size, intermediate_size], pl.BF16],
            residual: pl.Tensor[[seq_len, hidden_size], pl.BF16],
            out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
        ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
            gate_gm = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
            up_gm = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
            act_gm = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)

            for blk in pl.spmd(
                m_blocks * n_inter_blocks,
                name_hint="ffn_s1_gate",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_inter_blocks
                nb = blk % n_inter_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_inter
                if is_t1:
                    acc_g = pl.matmul(
                        pl.slice(x, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True),
                        pl.slice(w_gate, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        acc_g = pl.matmul_acc(
                            acc_g,
                            pl.slice(x, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                            pl.slice(w_gate, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                            b_trans=True,
                        )
                    gate_gm = pl.assemble(
                        gate_gm, pl.set_validshape(pl.cast(acc_g, pl.BF16, mode="rint"), 1, n_inter), [0, n0]
                    )
                else:
                    acc_g = pl.matmul(
                        x[m0 : m0 + m_tile, 0:k_hs],
                        w_gate[n0 : n0 + n_inter, 0:k_hs],
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        acc_g = pl.matmul_acc(
                            acc_g,
                            x[m0 : m0 + m_tile, k0 : k0 + k_hs],
                            w_gate[n0 : n0 + n_inter, k0 : k0 + k_hs],
                            b_trans=True,
                        )
                    gate_gm[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(acc_g, pl.BF16, mode="rint")

            for blk in pl.spmd(
                m_blocks * n_inter_blocks,
                name_hint="ffn_s1_up",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_inter_blocks
                nb = blk % n_inter_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_inter
                if is_t1:
                    acc_u = pl.matmul(
                        pl.slice(x, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True),
                        pl.slice(w_up, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        acc_u = pl.matmul_acc(
                            acc_u,
                            pl.slice(x, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                            pl.slice(w_up, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                            b_trans=True,
                        )
                    up_gm = pl.assemble(
                        up_gm, pl.set_validshape(pl.cast(acc_u, pl.BF16, mode="rint"), 1, n_inter), [0, n0]
                    )
                else:
                    acc_u = pl.matmul(
                        x[m0 : m0 + m_tile, 0:k_hs],
                        w_up[n0 : n0 + n_inter, 0:k_hs],
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        acc_u = pl.matmul_acc(
                            acc_u,
                            x[m0 : m0 + m_tile, k0 : k0 + k_hs],
                            w_up[n0 : n0 + n_inter, k0 : k0 + k_hs],
                            b_trans=True,
                        )
                    up_gm[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(acc_u, pl.BF16, mode="rint")

            for blk in pl.spmd(sw_row_blocks * sw_vec_blocks, name_hint="ffn_s1_swiglu"):
                rb = blk // sw_vec_blocks
                cb = blk % sw_vec_blocks
                r0 = rb * sw_row_tile
                c0 = cb * sw_vec_tile
                gf = pl.cast(gate_gm[r0 : r0 + sw_row_tile, c0 : c0 + sw_vec_tile], target_type=pl.FP32)
                uf = pl.cast(up_gm[r0 : r0 + sw_row_tile, c0 : c0 + sw_vec_tile], target_type=pl.FP32)
                sig = pl.recip(pl.add(pl.exp(pl.neg(gf)), 1.0), high_precision=True)
                act_gm[r0 : r0 + sw_row_tile, c0 : c0 + sw_vec_tile] = pl.cast(
                    pl.mul(pl.mul(gf, sig), uf), target_type=pl.BF16, mode="rint"
                )

            for blk in pl.spmd(
                m_blocks * n_hs_blocks,
                name_hint="ffn_s1_down_res",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_hs_blocks
                nb = blk % n_hs_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_hs
                if is_t1:
                    acc_d = pl.matmul(
                        pl.slice(act_gm, [m_tile, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                        pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_inter_steps, stage=2):
                        k0 = kb * k_inter
                        acc_d = pl.matmul_acc(
                            acc_d,
                            pl.slice(act_gm, [m_tile, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                            pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                            b_trans=True,
                        )
                    rv = pl.cast(
                        pl.slice(residual, [m_tile, n_hs], [0, n0], valid_shape=[1, n_hs], clamp=True),
                        target_type=pl.FP32,
                    )
                    out = pl.assemble(
                        out,
                        pl.set_validshape(pl.cast(pl.add(acc_d, rv), pl.BF16, mode="rint"), 1, n_hs),
                        [0, n0],
                    )
                else:
                    acc_d = pl.matmul(
                        act_gm[m0 : m0 + m_tile, 0:k_inter],
                        w_down[n0 : n0 + n_hs, 0:k_inter],
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_inter_steps, stage=2):
                        k0 = kb * k_inter
                        acc_d = pl.matmul_acc(
                            acc_d,
                            act_gm[m0 : m0 + m_tile, k0 : k0 + k_inter],
                            w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                            b_trans=True,
                        )
                    rv = pl.cast(residual[m0 : m0 + m_tile, n0 : n0 + n_hs], target_type=pl.FP32)
                    out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(
                        pl.add(acc_d, rv), target_type=pl.BF16, mode="rint"
                    )
            return out

        return ffn_step1_res

    @pl.jit
    def ffn_step1_nores(
        x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
        w_gate: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
        w_up: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
        w_down: pl.Tensor[[hidden_size, intermediate_size], pl.BF16],
        out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
    ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
        gate_gm = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
        up_gm = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
        act_gm = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)

        for blk in pl.spmd(
            m_blocks * n_inter_blocks,
            name_hint="ffn_s1_gate",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_inter_blocks
            nb = blk % n_inter_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_inter
            if is_t1:
                acc_g = pl.matmul(
                    pl.slice(x, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True),
                    pl.slice(w_gate, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    acc_g = pl.matmul_acc(
                        acc_g,
                        pl.slice(x, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                        pl.slice(w_gate, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                    )
                gate_gm = pl.assemble(
                    gate_gm, pl.set_validshape(pl.cast(acc_g, pl.BF16, mode="rint"), 1, n_inter), [0, n0]
                )
            else:
                acc_g = pl.matmul(
                    x[m0 : m0 + m_tile, 0:k_hs],
                    w_gate[n0 : n0 + n_inter, 0:k_hs],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    acc_g = pl.matmul_acc(
                        acc_g,
                        x[m0 : m0 + m_tile, k0 : k0 + k_hs],
                        w_gate[n0 : n0 + n_inter, k0 : k0 + k_hs],
                        b_trans=True,
                    )
                gate_gm[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(acc_g, pl.BF16, mode="rint")

        for blk in pl.spmd(
            m_blocks * n_inter_blocks,
            name_hint="ffn_s1_up",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_inter_blocks
            nb = blk % n_inter_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_inter
            if is_t1:
                acc_u = pl.matmul(
                    pl.slice(x, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True),
                    pl.slice(w_up, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    acc_u = pl.matmul_acc(
                        acc_u,
                        pl.slice(x, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                        pl.slice(w_up, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                    )
                up_gm = pl.assemble(
                    up_gm, pl.set_validshape(pl.cast(acc_u, pl.BF16, mode="rint"), 1, n_inter), [0, n0]
                )
            else:
                acc_u = pl.matmul(
                    x[m0 : m0 + m_tile, 0:k_hs],
                    w_up[n0 : n0 + n_inter, 0:k_hs],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    acc_u = pl.matmul_acc(
                        acc_u,
                        x[m0 : m0 + m_tile, k0 : k0 + k_hs],
                        w_up[n0 : n0 + n_inter, k0 : k0 + k_hs],
                        b_trans=True,
                    )
                up_gm[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(acc_u, pl.BF16, mode="rint")

        for blk in pl.spmd(sw_row_blocks * sw_vec_blocks, name_hint="ffn_s1_swiglu"):
            rb = blk // sw_vec_blocks
            cb = blk % sw_vec_blocks
            r0 = rb * sw_row_tile
            c0 = cb * sw_vec_tile
            gf = pl.cast(gate_gm[r0 : r0 + sw_row_tile, c0 : c0 + sw_vec_tile], target_type=pl.FP32)
            uf = pl.cast(up_gm[r0 : r0 + sw_row_tile, c0 : c0 + sw_vec_tile], target_type=pl.FP32)
            sig = pl.recip(pl.add(pl.exp(pl.neg(gf)), 1.0), high_precision=True)
            act_gm[r0 : r0 + sw_row_tile, c0 : c0 + sw_vec_tile] = pl.cast(
                pl.mul(pl.mul(gf, sig), uf), target_type=pl.BF16, mode="rint"
            )

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="ffn_s1_down",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_hs
            if is_t1:
                acc_d = pl.matmul(
                    pl.slice(act_gm, [m_tile, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                    pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_inter_steps, stage=2):
                    k0 = kb * k_inter
                    acc_d = pl.matmul_acc(
                        acc_d,
                        pl.slice(act_gm, [m_tile, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                        pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                        b_trans=True,
                    )
                out = pl.assemble(
                    out,
                    pl.set_validshape(pl.cast(acc_d, pl.BF16, mode="rint"), 1, n_hs),
                    [0, n0],
                )
            else:
                acc_d = pl.matmul(
                    act_gm[m0 : m0 + m_tile, 0:k_inter],
                    w_down[n0 : n0 + n_hs, 0:k_inter],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_inter_steps, stage=2):
                    k0 = kb * k_inter
                    acc_d = pl.matmul_acc(
                        acc_d,
                        act_gm[m0 : m0 + m_tile, k0 : k0 + k_inter],
                        w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                        b_trans=True,
                    )
                out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(acc_d, pl.BF16, mode="rint")
        return out

    return ffn_step1_nores


def make_ffn_shared_input_swiglu_kernel(
    seq_len: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    with_residual: bool = False,
) -> Callable[..., object]:
    """Step 2A optimized composite FFN: shared-input ``gate+up+swiglu -> down (+ res)`` in 1 launch.

    Shares L1 input loads across ``w_gate`` and ``w_up``, fuses SwiGLU in-place without
    materializing intermediate ``[T, intermediate_size]`` gate/up GM tensors, and fuses
    optional residual add on ``down_proj`` writeback.
    """
    _validate_positive_int("seq_len", seq_len)
    _validate_aligned_dim("hidden_size", hidden_size)
    _validate_aligned_dim("intermediate_size", intermediate_size)
    if seq_len != 1 and seq_len % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"Composite FFN seq_len must be 1 or a multiple of {A5_CUBE_FRACTAL_ALIGN}, got {seq_len}"
        )

    is_t1 = seq_len == 1
    m_tile = A5_CUBE_FRACTAL_ALIGN if is_t1 else min(64, seq_len)
    m_blocks = 1 if is_t1 else seq_len // m_tile
    k_hs = math.gcd(256, hidden_size)
    k_hs_steps = hidden_size // k_hs
    k_inter = math.gcd(256, intermediate_size)
    k_inter_steps = intermediate_size // k_inter
    n_inter = math.gcd(128, intermediate_size)
    n_inter_blocks = intermediate_size // n_inter
    n_hs = math.gcd(128, hidden_size)
    n_hs_blocks = hidden_size // n_hs

    if with_residual:

        @pl.jit
        def ffn_shared_res(
            x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
            w_gate: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
            w_up: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
            w_down: pl.Tensor[[hidden_size, intermediate_size], pl.BF16],
            residual: pl.Tensor[[seq_len, hidden_size], pl.BF16],
            out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
        ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
            act = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
            for blk in pl.spmd(
                m_blocks * n_inter_blocks,
                name_hint="ffn_s2_gu_swiglu",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_inter_blocks
                nb = blk % n_inter_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_inter
                if is_t1:
                    xv0 = pl.slice(x, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
                    acc_g = pl.matmul(
                        xv0,
                        pl.slice(w_gate, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    acc_u = pl.matmul(
                        xv0,
                        pl.slice(w_up, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        xv = pl.slice(x, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                        acc_g = pl.matmul_acc(
                            acc_g,
                            xv,
                            pl.slice(w_gate, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                            b_trans=True,
                        )
                        acc_u = pl.matmul_acc(
                            acc_u,
                            xv,
                            pl.slice(w_up, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                            b_trans=True,
                        )
                    sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                    act_t = pl.set_validshape(
                        pl.cast(pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"), 1, n_inter
                    )
                    act = pl.assemble(act, act_t, [0, n0])
                else:
                    xv0 = x[m0 : m0 + m_tile, 0:k_hs]
                    acc_g = pl.matmul(
                        xv0, w_gate[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                    )
                    acc_u = pl.matmul(
                        xv0, w_up[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        xv = x[m0 : m0 + m_tile, k0 : k0 + k_hs]
                        acc_g = pl.matmul_acc(
                            acc_g, xv, w_gate[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True
                        )
                        acc_u = pl.matmul_acc(
                            acc_u, xv, w_up[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True
                        )
                    sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                    act[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(
                        pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"
                    )

            for blk in pl.spmd(
                m_blocks * n_hs_blocks,
                name_hint="ffn_s2_down_res",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_hs_blocks
                nb = blk % n_hs_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_hs
                if is_t1:
                    acc_d = pl.matmul(
                        pl.slice(act, [m_tile, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                        pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_inter_steps, stage=2):
                        k0 = kb * k_inter
                        acc_d = pl.matmul_acc(
                            acc_d,
                            pl.slice(act, [m_tile, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                            pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                            b_trans=True,
                        )
                    rv = pl.cast(
                        pl.slice(residual, [m_tile, n_hs], [0, n0], valid_shape=[1, n_hs], clamp=True),
                        target_type=pl.FP32,
                    )
                    out = pl.assemble(
                        out,
                        pl.set_validshape(pl.cast(pl.add(acc_d, rv), pl.BF16, mode="rint"), 1, n_hs),
                        [0, n0],
                    )
                else:
                    acc_d = pl.matmul(
                        act[m0 : m0 + m_tile, 0:k_inter],
                        w_down[n0 : n0 + n_hs, 0:k_inter],
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_inter_steps, stage=2):
                        k0 = kb * k_inter
                        acc_d = pl.matmul_acc(
                            acc_d,
                            act[m0 : m0 + m_tile, k0 : k0 + k_inter],
                            w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                            b_trans=True,
                        )
                    rv = pl.cast(residual[m0 : m0 + m_tile, n0 : n0 + n_hs], target_type=pl.FP32)
                    out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(
                        pl.add(acc_d, rv), target_type=pl.BF16, mode="rint"
                    )
            return out

        return ffn_shared_res

    @pl.jit
    def ffn_shared_nores(
        x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
        w_gate: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
        w_up: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
        w_down: pl.Tensor[[hidden_size, intermediate_size], pl.BF16],
        out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
    ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
        act = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
        for blk in pl.spmd(
            m_blocks * n_inter_blocks,
            name_hint="ffn_s2_gu_swiglu",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_inter_blocks
            nb = blk % n_inter_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_inter
            if is_t1:
                xv0 = pl.slice(x, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
                acc_g = pl.matmul(
                    xv0,
                    pl.slice(w_gate, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                acc_u = pl.matmul(
                    xv0,
                    pl.slice(w_up, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    xv = pl.slice(x, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                    acc_g = pl.matmul_acc(
                        acc_g,
                        xv,
                        pl.slice(w_gate, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                    )
                    acc_u = pl.matmul_acc(
                        acc_u,
                        xv,
                        pl.slice(w_up, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                    )
                sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                act_t = pl.set_validshape(
                    pl.cast(pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"), 1, n_inter
                )
                act = pl.assemble(act, act_t, [0, n0])
            else:
                xv0 = x[m0 : m0 + m_tile, 0:k_hs]
                acc_g = pl.matmul(
                    xv0, w_gate[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                )
                acc_u = pl.matmul(
                    xv0, w_up[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    xv = x[m0 : m0 + m_tile, k0 : k0 + k_hs]
                    acc_g = pl.matmul_acc(
                        acc_g, xv, w_gate[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True
                    )
                    acc_u = pl.matmul_acc(
                        acc_u, xv, w_up[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True
                    )
                sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                act[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(
                    pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"
                )

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="ffn_s2_down",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_hs
            if is_t1:
                acc_d = pl.matmul(
                    pl.slice(act, [m_tile, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                    pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_inter_steps, stage=2):
                    k0 = kb * k_inter
                    acc_d = pl.matmul_acc(
                        acc_d,
                        pl.slice(act, [m_tile, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                        pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                        b_trans=True,
                    )
                out = pl.assemble(
                    out, pl.set_validshape(pl.cast(acc_d, pl.BF16, mode="rint"), 1, n_hs), [0, n0]
                )
            else:
                acc_d = pl.matmul(
                    act[m0 : m0 + m_tile, 0:k_inter],
                    w_down[n0 : n0 + n_hs, 0:k_inter],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_inter_steps, stage=2):
                    k0 = kb * k_inter
                    acc_d = pl.matmul_acc(
                        acc_d,
                        act[m0 : m0 + m_tile, k0 : k0 + k_inter],
                        w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                        b_trans=True,
                    )
                out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(acc_d, pl.BF16, mode="rint")
        return out

    return ffn_shared_nores


def make_ffn_packed_gate_up_swiglu_kernel(
    seq_len: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    with_residual: bool = False,
) -> Callable[..., object]:
    """Step 2B opt-in ablation kernel reading block-interleaved ``w_gu_packed [2*inter, hidden]``."""
    _validate_positive_int("seq_len", seq_len)
    _validate_aligned_dim("hidden_size", hidden_size)
    _validate_aligned_dim("intermediate_size", intermediate_size)
    if seq_len != 1 and seq_len % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"Composite FFN seq_len must be 1 or a multiple of {A5_CUBE_FRACTAL_ALIGN}, got {seq_len}"
        )

    is_t1 = seq_len == 1
    m_tile = A5_CUBE_FRACTAL_ALIGN if is_t1 else min(64, seq_len)
    m_blocks = 1 if is_t1 else seq_len // m_tile
    k_hs = math.gcd(256, hidden_size)
    k_hs_steps = hidden_size // k_hs
    k_inter = math.gcd(256, intermediate_size)
    k_inter_steps = intermediate_size // k_inter
    n_inter = math.gcd(128, intermediate_size)
    n_inter_blocks = intermediate_size // n_inter
    n_hs = math.gcd(128, hidden_size)
    n_hs_blocks = hidden_size // n_hs
    packed_n = 2 * intermediate_size

    if with_residual:

        @pl.jit
        def ffn_packed_res(
            x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
            w_gu_packed: pl.Tensor[[packed_n, hidden_size], pl.BF16],
            w_down: pl.Tensor[[hidden_size, intermediate_size], pl.BF16],
            residual: pl.Tensor[[seq_len, hidden_size], pl.BF16],
            out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
        ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
            act = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
            for blk in pl.spmd(
                m_blocks * n_inter_blocks,
                name_hint="ffn_s2_packed_gu",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_inter_blocks
                nb = blk % n_inter_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_inter
                pn0 = nb * (2 * n_inter)
                if is_t1:
                    xv0 = pl.slice(x, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
                    acc_g = pl.matmul(
                        xv0,
                        pl.slice(w_gu_packed, [n_inter, k_hs], [pn0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    acc_u = pl.matmul(
                        xv0,
                        pl.slice(w_gu_packed, [n_inter, k_hs], [pn0 + n_inter, 0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        xv = pl.slice(x, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                        acc_g = pl.matmul_acc(
                            acc_g,
                            xv,
                            pl.slice(w_gu_packed, [n_inter, k_hs], [pn0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                            b_trans=True,
                        )
                        acc_u = pl.matmul_acc(
                            acc_u,
                            xv,
                            pl.slice(w_gu_packed, [n_inter, k_hs], [pn0 + n_inter, k0], valid_shape=[n_inter, k_hs], clamp=True),
                            b_trans=True,
                        )
                    sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                    act_t = pl.set_validshape(
                        pl.cast(pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"), 1, n_inter
                    )
                    act = pl.assemble(act, act_t, [0, n0])
                else:
                    xv0 = x[m0 : m0 + m_tile, 0:k_hs]
                    acc_g = pl.matmul(
                        xv0, w_gu_packed[pn0 : pn0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                    )
                    acc_u = pl.matmul(
                        xv0,
                        w_gu_packed[pn0 + n_inter : pn0 + 2 * n_inter, 0:k_hs],
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        xv = x[m0 : m0 + m_tile, k0 : k0 + k_hs]
                        acc_g = pl.matmul_acc(
                            acc_g, xv, w_gu_packed[pn0 : pn0 + n_inter, k0 : k0 + k_hs], b_trans=True
                        )
                        acc_u = pl.matmul_acc(
                            acc_u,
                            xv,
                            w_gu_packed[pn0 + n_inter : pn0 + 2 * n_inter, k0 : k0 + k_hs],
                            b_trans=True,
                        )
                    sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                    act[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(
                        pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"
                    )

            for blk in pl.spmd(
                m_blocks * n_hs_blocks,
                name_hint="ffn_s2_packed_down",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_hs_blocks
                nb = blk % n_hs_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_hs
                if is_t1:
                    acc_d = pl.matmul(
                        pl.slice(act, [m_tile, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                        pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_inter_steps, stage=2):
                        k0 = kb * k_inter
                        acc_d = pl.matmul_acc(
                            acc_d,
                            pl.slice(act, [m_tile, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                            pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                            b_trans=True,
                        )
                    rv = pl.cast(
                        pl.slice(residual, [m_tile, n_hs], [0, n0], valid_shape=[1, n_hs], clamp=True),
                        target_type=pl.FP32,
                    )
                    out = pl.assemble(
                        out,
                        pl.set_validshape(pl.cast(pl.add(acc_d, rv), pl.BF16, mode="rint"), 1, n_hs),
                        [0, n0],
                    )
                else:
                    acc_d = pl.matmul(
                        act[m0 : m0 + m_tile, 0:k_inter],
                        w_down[n0 : n0 + n_hs, 0:k_inter],
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_inter_steps, stage=2):
                        k0 = kb * k_inter
                        acc_d = pl.matmul_acc(
                            acc_d,
                            act[m0 : m0 + m_tile, k0 : k0 + k_inter],
                            w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                            b_trans=True,
                        )
                    rv = pl.cast(residual[m0 : m0 + m_tile, n0 : n0 + n_hs], target_type=pl.FP32)
                    out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(
                        pl.add(acc_d, rv), target_type=pl.BF16, mode="rint"
                    )
            return out

        return ffn_packed_res

    @pl.jit
    def ffn_packed_nores(
        x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
        w_gu_packed: pl.Tensor[[packed_n, hidden_size], pl.BF16],
        w_down: pl.Tensor[[hidden_size, intermediate_size], pl.BF16],
        out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
    ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
        act = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
        for blk in pl.spmd(
            m_blocks * n_inter_blocks,
            name_hint="ffn_s2_packed_gu",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_inter_blocks
            nb = blk % n_inter_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_inter
            pn0 = nb * (2 * n_inter)
            if is_t1:
                xv0 = pl.slice(x, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
                acc_g = pl.matmul(
                    xv0,
                    pl.slice(w_gu_packed, [n_inter, k_hs], [pn0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                acc_u = pl.matmul(
                    xv0,
                    pl.slice(w_gu_packed, [n_inter, k_hs], [pn0 + n_inter, 0], valid_shape=[n_inter, k_hs], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    xv = pl.slice(x, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                    acc_g = pl.matmul_acc(
                        acc_g,
                        xv,
                        pl.slice(w_gu_packed, [n_inter, k_hs], [pn0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                    )
                    acc_u = pl.matmul_acc(
                        acc_u,
                        xv,
                        pl.slice(w_gu_packed, [n_inter, k_hs], [pn0 + n_inter, k0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                    )
                sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                act_t = pl.set_validshape(
                    pl.cast(pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"), 1, n_inter
                )
                act = pl.assemble(act, act_t, [0, n0])
            else:
                xv0 = x[m0 : m0 + m_tile, 0:k_hs]
                acc_g = pl.matmul(
                    xv0, w_gu_packed[pn0 : pn0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                )
                acc_u = pl.matmul(
                    xv0,
                    w_gu_packed[pn0 + n_inter : pn0 + 2 * n_inter, 0:k_hs],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    xv = x[m0 : m0 + m_tile, k0 : k0 + k_hs]
                    acc_g = pl.matmul_acc(
                        acc_g, xv, w_gu_packed[pn0 : pn0 + n_inter, k0 : k0 + k_hs], b_trans=True
                    )
                    acc_u = pl.matmul_acc(
                        acc_u,
                        xv,
                        w_gu_packed[pn0 + n_inter : pn0 + 2 * n_inter, k0 : k0 + k_hs],
                        b_trans=True,
                    )
                sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                act[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(
                    pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"
                )

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="ffn_s2_packed_down",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_hs
            if is_t1:
                acc_d = pl.matmul(
                    pl.slice(act, [m_tile, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                    pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_inter_steps, stage=2):
                    k0 = kb * k_inter
                    acc_d = pl.matmul_acc(
                        acc_d,
                        pl.slice(act, [m_tile, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                        pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                        b_trans=True,
                    )
                out = pl.assemble(
                    out, pl.set_validshape(pl.cast(acc_d, pl.BF16, mode="rint"), 1, n_hs), [0, n0]
                )
            else:
                acc_d = pl.matmul(
                    act[m0 : m0 + m_tile, 0:k_inter],
                    w_down[n0 : n0 + n_hs, 0:k_inter],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_inter_steps, stage=2):
                    k0 = kb * k_inter
                    acc_d = pl.matmul_acc(
                        acc_d,
                        act[m0 : m0 + m_tile, k0 : k0 + k_inter],
                        w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                        b_trans=True,
                    )
                out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(acc_d, pl.BF16, mode="rint")
        return out

    return ffn_packed_nores


def make_post_norm_ffn_kernel(
    seq_len: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    eps: float = 1e-6,
    zero_centered: bool = True,
    with_residual: bool = True,
) -> Callable[..., object]:
    """Step 2C fused ``post_attention_layernorm + SwiGLU FFN (+ residual)`` in 1 launch."""
    _validate_positive_int("seq_len", seq_len)
    _validate_aligned_dim("hidden_size", hidden_size)
    _validate_aligned_dim("intermediate_size", intermediate_size)
    if seq_len != 1 and seq_len % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"Fused post_norm+FFN seq_len must be 1 or a multiple of {A5_CUBE_FRACTAL_ALIGN}, got {seq_len}"
        )

    is_t1 = seq_len == 1
    m_tile = A5_CUBE_FRACTAL_ALIGN if is_t1 else min(64, seq_len)
    m_blocks = 1 if is_t1 else seq_len // m_tile
    k_hs = math.gcd(256, hidden_size)
    k_hs_steps = hidden_size // k_hs
    k_inter = math.gcd(256, intermediate_size)
    k_inter_steps = intermediate_size // k_inter
    n_inter = math.gcd(128, intermediate_size)
    n_inter_blocks = intermediate_size // n_inter
    n_hs = math.gcd(128, hidden_size)
    n_hs_blocks = hidden_size // n_hs
    h_norm_tile = math.gcd(512, hidden_size)
    n_h_norm = hidden_size // h_norm_tile
    sub_rows = 8
    sub_cols = h_norm_tile // sub_rows
    row_tile_p = 16
    n_norm_blk = 1 if is_t1 else seq_len // row_tile_p
    eps_f = float(eps)
    inv_h = 1.0 / float(hidden_size)

    if with_residual:

        @pl.jit
        def post_norm_ffn_res(
            x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
            norm_w: pl.Tensor[[hidden_size], pl.BF16],
            w_gate: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
            w_up: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
            w_down: pl.Tensor[[hidden_size, intermediate_size], pl.BF16],
            out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
        ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
            normed = pl.create_tensor([seq_len, hidden_size], dtype=pl.BF16)
            act = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
            w_2d = pl.reshape(norm_w, [1, hidden_size])

            for blk in pl.spmd(n_norm_blk, name_hint="pn_ffn_norm"):
                if is_t1:
                    if blk == 0:
                        sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                        for hb in pl.range(n_h_norm):
                            h0 = hb * h_norm_tile
                            xf_r = pl.reshape(
                                pl.cast(x[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                                [sub_rows, sub_cols],
                            )
                            sq_8 = pl.add(sq_8, pl.reshape(pl.row_sum(pl.mul(xf_r, xf_r)), [1, sub_rows]))
                        sq_8x8 = pl.col_expand_add(
                            pl.full([sub_rows, sub_rows], dtype=pl.FP32, value=0.0), sq_8
                        )
                        inv_rms = pl.reshape(
                            pl.rsqrt(
                                pl.add(pl.mul(pl.reshape(pl.row_sum(sq_8x8), [1, sub_rows]), inv_h), eps_f),
                                high_precision=True,
                            ),
                            [sub_rows, 1],
                        )
                        for hb in pl.range(n_h_norm):
                            h0 = hb * h_norm_tile
                            xf_r = pl.reshape(
                                pl.cast(x[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                                [sub_rows, sub_cols],
                            )
                            w_r = pl.reshape(
                                pl.cast(w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                                [sub_rows, sub_cols],
                            )
                            if zero_centered:
                                sc = pl.add(w_r, 1.0)
                            else:
                                sc = w_r
                            normed[0:1, h0 : h0 + h_norm_tile] = pl.reshape(
                                pl.cast(pl.mul(pl.row_expand_mul(xf_r, inv_rms), sc), target_type=pl.BF16, mode="rint"),
                                [1, h_norm_tile],
                            )
                else:
                    t0 = blk * row_tile_p
                    sq_sum = pl.full([1, row_tile_p], dtype=pl.FP32, value=0.0)
                    for hb in pl.range(n_h_norm):
                        h0 = hb * h_norm_tile
                        xf = pl.cast(x[t0 : t0 + row_tile_p, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                        sq_sum = pl.add(sq_sum, pl.reshape(pl.row_sum(pl.mul(xf, xf)), [1, row_tile_p]))
                    inv_rms = pl.reshape(
                        pl.rsqrt(pl.add(pl.mul(sq_sum, inv_h), eps_f), high_precision=True),
                        [row_tile_p, 1],
                    )
                    for hb in pl.range(n_h_norm):
                        h0 = hb * h_norm_tile
                        xf = pl.cast(x[t0 : t0 + row_tile_p, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                        w_ch = pl.cast(w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                        if zero_centered:
                            sc = pl.add(w_ch, 1.0)
                        else:
                            sc = w_ch
                        normed[t0 : t0 + row_tile_p, h0 : h0 + h_norm_tile] = pl.cast(
                            pl.col_expand_mul(pl.row_expand_mul(xf, inv_rms), sc),
                            target_type=pl.BF16,
                            mode="rint",
                        )

            for blk in pl.spmd(
                m_blocks * n_inter_blocks,
                name_hint="pn_ffn_gu",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_inter_blocks
                nb = blk % n_inter_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_inter
                if is_t1:
                    xv0 = pl.slice(normed, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
                    acc_g = pl.matmul(
                        xv0,
                        pl.slice(w_gate, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    acc_u = pl.matmul(
                        xv0,
                        pl.slice(w_up, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        xv = pl.slice(normed, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                        acc_g = pl.matmul_acc(
                            acc_g,
                            xv,
                            pl.slice(w_gate, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                            b_trans=True,
                        )
                        acc_u = pl.matmul_acc(
                            acc_u,
                            xv,
                            pl.slice(w_up, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                            b_trans=True,
                        )
                    sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                    act = pl.assemble(
                        act,
                        pl.set_validshape(pl.cast(pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"), 1, n_inter),
                        [0, n0],
                    )
                else:
                    xv0 = normed[m0 : m0 + m_tile, 0:k_hs]
                    acc_g = pl.matmul(
                        xv0, w_gate[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                    )
                    acc_u = pl.matmul(
                        xv0, w_up[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                    )
                    for kb in pl.pipeline(1, k_hs_steps, stage=2):
                        k0 = kb * k_hs
                        xv = normed[m0 : m0 + m_tile, k0 : k0 + k_hs]
                        acc_g = pl.matmul_acc(
                            acc_g, xv, w_gate[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True
                        )
                        acc_u = pl.matmul_acc(
                            acc_u, xv, w_up[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True
                        )
                    sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                    act[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(
                        pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"
                    )

            for blk in pl.spmd(
                m_blocks * n_hs_blocks,
                name_hint="pn_ffn_down",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                mb = blk // n_hs_blocks
                nb = blk % n_hs_blocks
                if is_t1:
                    m0 = 0
                else:
                    m0 = mb * m_tile
                n0 = nb * n_hs
                if is_t1:
                    acc_d = pl.matmul(
                        pl.slice(act, [m_tile, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                        pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_inter_steps, stage=2):
                        k0 = kb * k_inter
                        acc_d = pl.matmul_acc(
                            acc_d,
                            pl.slice(act, [m_tile, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                            pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                            b_trans=True,
                        )
                    rv = pl.cast(
                        pl.slice(x, [m_tile, n_hs], [0, n0], valid_shape=[1, n_hs], clamp=True),
                        target_type=pl.FP32,
                    )
                    out = pl.assemble(
                        out,
                        pl.set_validshape(pl.cast(pl.add(acc_d, rv), pl.BF16, mode="rint"), 1, n_hs),
                        [0, n0],
                    )
                else:
                    acc_d = pl.matmul(
                        act[m0 : m0 + m_tile, 0:k_inter],
                        w_down[n0 : n0 + n_hs, 0:k_inter],
                        b_trans=True,
                        out_dtype=pl.FP32,
                    )
                    for kb in pl.pipeline(1, k_inter_steps, stage=2):
                        k0 = kb * k_inter
                        acc_d = pl.matmul_acc(
                            acc_d,
                            act[m0 : m0 + m_tile, k0 : k0 + k_inter],
                            w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                            b_trans=True,
                        )
                    rv = pl.cast(x[m0 : m0 + m_tile, n0 : n0 + n_hs], target_type=pl.FP32)
                    out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(
                        pl.add(acc_d, rv), target_type=pl.BF16, mode="rint"
                    )
            return out

        return post_norm_ffn_res

    @pl.jit
    def post_norm_ffn_nores(
        x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
        norm_w: pl.Tensor[[hidden_size], pl.BF16],
        w_gate: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
        w_up: pl.Tensor[[intermediate_size, hidden_size], pl.BF16],
        w_down: pl.Tensor[[hidden_size, intermediate_size], pl.BF16],
        out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
    ) -> pl.Tensor[[seq_len, hidden_size], pl.BF16]:
        normed = pl.create_tensor([seq_len, hidden_size], dtype=pl.BF16)
        act = pl.create_tensor([seq_len, intermediate_size], dtype=pl.BF16)
        w_2d = pl.reshape(norm_w, [1, hidden_size])

        for blk in pl.spmd(n_norm_blk, name_hint="pn_ffn_norm"):
            if is_t1:
                if blk == 0:
                    sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                    for hb in pl.range(n_h_norm):
                        h0 = hb * h_norm_tile
                        xf_r = pl.reshape(
                            pl.cast(x[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        sq_8 = pl.add(sq_8, pl.reshape(pl.row_sum(pl.mul(xf_r, xf_r)), [1, sub_rows]))
                    sq_8x8 = pl.col_expand_add(
                        pl.full([sub_rows, sub_rows], dtype=pl.FP32, value=0.0), sq_8
                    )
                    inv_rms = pl.reshape(
                        pl.rsqrt(
                            pl.add(pl.mul(pl.reshape(pl.row_sum(sq_8x8), [1, sub_rows]), inv_h), eps_f),
                            high_precision=True,
                        ),
                        [sub_rows, 1],
                    )
                    for hb in pl.range(n_h_norm):
                        h0 = hb * h_norm_tile
                        xf_r = pl.reshape(
                            pl.cast(x[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        w_r = pl.reshape(
                            pl.cast(w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        if zero_centered:
                            sc = pl.add(w_r, 1.0)
                        else:
                            sc = w_r
                        normed[0:1, h0 : h0 + h_norm_tile] = pl.reshape(
                            pl.cast(pl.mul(pl.row_expand_mul(xf_r, inv_rms), sc), target_type=pl.BF16, mode="rint"),
                            [1, h_norm_tile],
                        )
            else:
                t0 = blk * row_tile_p
                sq_sum = pl.full([1, row_tile_p], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf = pl.cast(x[t0 : t0 + row_tile_p, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                    sq_sum = pl.add(sq_sum, pl.reshape(pl.row_sum(pl.mul(xf, xf)), [1, row_tile_p]))
                inv_rms = pl.reshape(
                    pl.rsqrt(pl.add(pl.mul(sq_sum, inv_h), eps_f), high_precision=True),
                    [row_tile_p, 1],
                )
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf = pl.cast(x[t0 : t0 + row_tile_p, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                    w_ch = pl.cast(w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                    if zero_centered:
                        sc = pl.add(w_ch, 1.0)
                    else:
                        sc = w_ch
                    normed[t0 : t0 + row_tile_p, h0 : h0 + h_norm_tile] = pl.cast(
                        pl.col_expand_mul(pl.row_expand_mul(xf, inv_rms), sc),
                        target_type=pl.BF16,
                        mode="rint",
                    )

        for blk in pl.spmd(
            m_blocks * n_inter_blocks,
            name_hint="pn_ffn_gu",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_inter_blocks
            nb = blk % n_inter_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_inter
            if is_t1:
                xv0 = pl.slice(normed, [m_tile, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
                acc_g = pl.matmul(
                    xv0,
                    pl.slice(w_gate, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                acc_u = pl.matmul(
                    xv0,
                    pl.slice(w_up, [n_inter, k_hs], [n0, 0], valid_shape=[n_inter, k_hs], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    xv = pl.slice(normed, [m_tile, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                    acc_g = pl.matmul_acc(
                        acc_g,
                        xv,
                        pl.slice(w_gate, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                    )
                    acc_u = pl.matmul_acc(
                        acc_u,
                        xv,
                        pl.slice(w_up, [n_inter, k_hs], [n0, k0], valid_shape=[n_inter, k_hs], clamp=True),
                        b_trans=True,
                    )
                sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                act = pl.assemble(
                    act,
                    pl.set_validshape(pl.cast(pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"), 1, n_inter),
                    [0, n0],
                )
            else:
                xv0 = normed[m0 : m0 + m_tile, 0:k_hs]
                acc_g = pl.matmul(
                    xv0, w_gate[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                )
                acc_u = pl.matmul(
                    xv0, w_up[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
                )
                for kb in pl.pipeline(1, k_hs_steps, stage=2):
                    k0 = kb * k_hs
                    xv = normed[m0 : m0 + m_tile, k0 : k0 + k_hs]
                    acc_g = pl.matmul_acc(
                        acc_g, xv, w_gate[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True
                    )
                    acc_u = pl.matmul_acc(
                        acc_u, xv, w_up[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True
                    )
                sig = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
                act[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(
                    pl.mul(pl.mul(acc_g, sig), acc_u), pl.BF16, mode="rint"
                )

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="pn_ffn_down",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            if is_t1:
                m0 = 0
            else:
                m0 = mb * m_tile
            n0 = nb * n_hs
            if is_t1:
                acc_d = pl.matmul(
                    pl.slice(act, [m_tile, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                    pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_inter_steps, stage=2):
                    k0 = kb * k_inter
                    acc_d = pl.matmul_acc(
                        acc_d,
                        pl.slice(act, [m_tile, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                        pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                        b_trans=True,
                    )
                out = pl.assemble(
                    out, pl.set_validshape(pl.cast(acc_d, pl.BF16, mode="rint"), 1, n_hs), [0, n0]
                )
            else:
                acc_d = pl.matmul(
                    act[m0 : m0 + m_tile, 0:k_inter],
                    w_down[n0 : n0 + n_hs, 0:k_inter],
                    b_trans=True,
                    out_dtype=pl.FP32,
                )
                for kb in pl.pipeline(1, k_inter_steps, stage=2):
                    k0 = kb * k_inter
                    acc_d = pl.matmul_acc(
                        acc_d,
                        act[m0 : m0 + m_tile, k0 : k0 + k_inter],
                        w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                        b_trans=True,
                    )
                out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(acc_d, pl.BF16, mode="rint")
        return out

    return post_norm_ffn_nores


def make_residual_add_rmsnorm_kernel(
    seq_len: int,
    hidden_size: int,
    *,
    eps: float = 1e-6,
    zero_centered: bool = True,
) -> Callable[..., object]:
    """Step 2D fused ``res = (x + y).bf16; normed = rmsnorm(res, w)`` in 1 launch."""
    _validate_positive_int("seq_len", seq_len)
    _validate_aligned_dim("hidden_size", hidden_size)
    if seq_len != 1 and seq_len % 16 != 0:
        raise UnsupportedShapeError(
            f"residual_add_rmsnorm seq_len must be 1 or a multiple of 16, got {seq_len}"
        )
    h_tile = math.gcd(512, hidden_size)
    n_h = hidden_size // h_tile
    eps_f = float(eps)
    inv_h = 1.0 / float(hidden_size)

    if seq_len == 1:
        sub_rows = 8
        sub_cols = h_tile // sub_rows

        @pl.jit
        def residual_add_rmsnorm_dec(
            x: pl.Tensor[[1, hidden_size], pl.BF16],
            y: pl.Tensor[[1, hidden_size], pl.BF16],
            weight: pl.Tensor[[hidden_size], pl.BF16],
            res_out: pl.Out[pl.Tensor[[1, hidden_size], pl.BF16]],
            norm_out: pl.Out[pl.Tensor[[1, hidden_size], pl.BF16]],
        ) -> tuple[pl.Tensor[[1, hidden_size], pl.BF16], pl.Tensor[[1, hidden_size], pl.BF16]]:
            w_2d = pl.reshape(weight, [1, hidden_size])
            for blk in pl.spmd(1, name_hint="res_add_rmsnorm_dec"):
                if blk == 0:
                    sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                    for hb in pl.range(n_h):
                        h0 = hb * h_tile
                        xv = pl.cast(x[0:1, h0 : h0 + h_tile], target_type=pl.FP32)
                        yv = pl.cast(y[0:1, h0 : h0 + h_tile], target_type=pl.FP32)
                        sum_bf = pl.cast(pl.add(xv, yv), target_type=pl.BF16, mode="rint")
                        res_out[0:1, h0 : h0 + h_tile] = sum_bf
                        sum_r = pl.reshape(pl.cast(sum_bf, target_type=pl.FP32), [sub_rows, sub_cols])
                        sq_8 = pl.add(sq_8, pl.reshape(pl.row_sum(pl.mul(sum_r, sum_r)), [1, sub_rows]))
                    sq_8x8 = pl.col_expand_add(
                        pl.full([sub_rows, sub_rows], dtype=pl.FP32, value=0.0), sq_8
                    )
                    inv_rms = pl.reshape(
                        pl.rsqrt(
                            pl.add(pl.mul(pl.reshape(pl.row_sum(sq_8x8), [1, sub_rows]), inv_h), eps_f),
                            high_precision=True,
                        ),
                        [sub_rows, 1],
                    )
                    for hb in pl.range(n_h):
                        h0 = hb * h_tile
                        rr = pl.reshape(
                            pl.cast(res_out[0:1, h0 : h0 + h_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        wr = pl.reshape(
                            pl.cast(w_2d[0:1, h0 : h0 + h_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        if zero_centered:
                            sc = pl.add(wr, 1.0)
                        else:
                            sc = wr
                        norm_out[0:1, h0 : h0 + h_tile] = pl.reshape(
                            pl.cast(pl.mul(pl.row_expand_mul(rr, inv_rms), sc), target_type=pl.BF16, mode="rint"),
                            [1, h_tile],
                        )
            return res_out, norm_out

        return residual_add_rmsnorm_dec

    row_tile = 16
    n_blk = seq_len // row_tile

    @pl.jit
    def residual_add_rmsnorm_prefill(
        x: pl.Tensor[[seq_len, hidden_size], pl.BF16],
        y: pl.Tensor[[seq_len, hidden_size], pl.BF16],
        weight: pl.Tensor[[hidden_size], pl.BF16],
        res_out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
        norm_out: pl.Out[pl.Tensor[[seq_len, hidden_size], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[seq_len, hidden_size], pl.BF16],
        pl.Tensor[[seq_len, hidden_size], pl.BF16],
    ]:
        w_2d = pl.reshape(weight, [1, hidden_size])
        for blk in pl.spmd(n_blk, name_hint="res_add_rmsnorm_p"):
            t0 = blk * row_tile
            sq_sum = pl.full([1, row_tile], dtype=pl.FP32, value=0.0)
            for hb in pl.range(n_h):
                h0 = hb * h_tile
                xv = pl.cast(x[t0 : t0 + row_tile, h0 : h0 + h_tile], target_type=pl.FP32)
                yv = pl.cast(y[t0 : t0 + row_tile, h0 : h0 + h_tile], target_type=pl.FP32)
                sum_bf = pl.cast(pl.add(xv, yv), target_type=pl.BF16, mode="rint")
                res_out[t0 : t0 + row_tile, h0 : h0 + h_tile] = sum_bf
                sf = pl.cast(sum_bf, target_type=pl.FP32)
                sq_sum = pl.add(sq_sum, pl.reshape(pl.row_sum(pl.mul(sf, sf)), [1, row_tile]))
            inv_rms = pl.reshape(
                pl.rsqrt(pl.add(pl.mul(sq_sum, inv_h), eps_f), high_precision=True), [row_tile, 1]
            )
            for hb in pl.range(n_h):
                h0 = hb * h_tile
                rf = pl.cast(res_out[t0 : t0 + row_tile, h0 : h0 + h_tile], target_type=pl.FP32)
                w_ch = pl.cast(w_2d[0:1, h0 : h0 + h_tile], target_type=pl.FP32)
                if zero_centered:
                    sc = pl.add(w_ch, 1.0)
                else:
                    sc = w_ch
                norm_out[t0 : t0 + row_tile, h0 : h0 + h_tile] = pl.cast(
                    pl.col_expand_mul(pl.row_expand_mul(rf, inv_rms), sc),
                    target_type=pl.BF16,
                    mode="rint",
                )
        return res_out, norm_out

    return residual_add_rmsnorm_prefill


@dataclass(frozen=True)
class ResidentMlpWeights:
    """Device-resident BF16 weight BufferHandles for one Qwen3.8 SwiGLU MLP block."""

    gate_proj: BufferHandle
    up_proj: BufferHandle
    down_proj: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (self.gate_proj, self.up_proj, self.down_proj)

    @classmethod
    def from_host(
        cls,
        backend: PyPTOBackend,
        weights: MlpLayerWeights | Mapping[str, torch.Tensor],
        config: Qwen38FullConfig,
    ) -> ResidentMlpWeights:
        gate, up, down = _coerce_host_mlp_weights(weights, config)
        return cls(
            gate_proj=backend.alloc_buffer(
                BufferSpec((config.intermediate_size, config.hidden_size), "bf16", "weight"),
                init_data=gate,
            ),
            up_proj=backend.alloc_buffer(
                BufferSpec((config.intermediate_size, config.hidden_size), "bf16", "weight"),
                init_data=up,
            ),
            down_proj=backend.alloc_buffer(
                BufferSpec((config.hidden_size, config.intermediate_size), "bf16", "weight"),
                init_data=down,
            ),
        )


@dataclass(frozen=True)
class _MlpModePrograms:
    seq_len: int
    rmsnorm_zc: CompiledProgramHandle
    gate_up_linear: CompiledProgramHandle
    down_linear: CompiledProgramHandle


@dataclass(frozen=True)
class _MlpWorkspace:
    seq_len: int
    x: BufferHandle
    y: BufferHandle
    out: BufferHandle
    gate: BufferHandle
    up: BufferHandle
    act: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (self.x, self.y, self.out, self.gate, self.up, self.act)


def _coerce_host_mlp_weights(
    weights: MlpLayerWeights | Mapping[str, torch.Tensor],
    config: Qwen38FullConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(weights, MlpLayerWeights):
        g_raw, u_raw, d_raw = weights.gate_proj, weights.up_proj, weights.down_proj
    elif isinstance(weights, Mapping):
        if "gate_proj.weight" in weights:
            g_raw = weights["gate_proj.weight"]
            u_raw = weights["up_proj.weight"]
            d_raw = weights["down_proj.weight"]
        else:
            g_raw = weights["gate_proj"]
            u_raw = weights["up_proj"]
            d_raw = weights["down_proj"]
    else:
        raise TypeError(
            f"weights must be ResidentMlpWeights, MlpLayerWeights, or Mapping; "
            f"got {type(weights).__name__}"
        )
    h = config.hidden_size
    inter = config.intermediate_size
    gate = to_host_torch_tensor(g_raw, expected_shape=(inter, h), expected_dtype="bf16")
    up = to_host_torch_tensor(u_raw, expected_shape=(inter, h), expected_dtype="bf16")
    down = to_host_torch_tensor(d_raw, expected_shape=(h, inter), expected_dtype="bf16")
    return gate, up, down


def _validate_resident_mlp_weights(
    weights: ResidentMlpWeights,
    config: Qwen38FullConfig,
) -> ResidentMlpWeights:
    h = config.hidden_size
    inter = config.intermediate_size
    expected = (
        ("gate_proj", weights.gate_proj, (inter, h)),
        ("up_proj", weights.up_proj, (inter, h)),
        ("down_proj", weights.down_proj, (h, inter)),
    )
    for name, buf, shape in expected:
        if not isinstance(buf, BufferHandle):
            raise UnsupportedShapeError(f"{name} must be BufferHandle, got {type(buf).__name__}")
        if not buf.is_valid:
            raise UnsupportedShapeError(f"{name} BufferHandle {buf.handle_id!r} is invalidated")
        if tuple(buf.shape) != shape or normalize_dtype_name(buf.dtype) != "bf16":
            raise UnsupportedShapeError(
                f"{name} must have shape {shape} and dtype 'bf16', "
                f"got shape={tuple(buf.shape)} dtype={buf.dtype!r}"
            )
    return weights


def _merge_results(results: list[ExecutionResult], *, host_time_ms: float) -> ExecutionResult:
    last_meta: dict[str, MetadataValue] = dict(results[-1].metadata) if results else {}
    return ExecutionResult(
        outputs={},
        host_time_ms=host_time_ms,
        device_time_ms=None,
        copy_bytes_h2d=sum(int(r.copy_bytes_h2d) for r in results),
        copy_bytes_d2h=sum(int(r.copy_bytes_d2h) for r in results),
        metadata=last_meta,
        profile=None,
    )


class PyPTOMlpNormRunner:
    """Shared-program Ascend950 PR runner for Zero-Centered RMSNorm, Residual Add, and SwiGLU MLP.

    All layers share the same compiled programs by swapping external ``BufferHandle``
    weights at dispatch time, keeping registered callables strictly bounded (`<= 8`
    for 1 Prefill chunk mode + ``T=1`` Decode).
    """

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig,
        *,
        runtime: str = "tensormap_and_ringbuffer",
        prefill_chunk_tokens: int = DEFAULT_PREFILL_CHUNK_TOKENS,
        use_composite: bool = False,
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(runtime, str):
            raise TypeError(f"runtime must be a str, got {type(runtime).__name__}")
        try:
            req_rt = _resolve_runtime_name(runtime)
        except CompilationError:
            req_rt = runtime
        if req_rt not in _SUPPORTED_MLP_RUNTIMES:
            raise CompilationError(
                f"PyPTOMlpNormRunner requires runtime in {_SUPPORTED_MLP_RUNTIMES!r} "
                f"(default 'tensormap_and_ringbuffer'), got {runtime!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOMlpNormRunner on a poisoned backend")
        backend_rt = _backend_runtime_name(backend)
        if backend_rt != req_rt:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match runner runtime {req_rt!r}"
            )
        _validate_aligned_dim("hidden_size", config.hidden_size)
        _validate_aligned_dim("intermediate_size", config.intermediate_size)
        _validate_positive_int("prefill_chunk_tokens", prefill_chunk_tokens)
        if prefill_chunk_tokens != 1 and prefill_chunk_tokens % _VEC_ROW_TILE != 0:
            raise UnsupportedShapeError(
                f"prefill_chunk_tokens must be 1 or a multiple of {_VEC_ROW_TILE}, "
                f"got {prefill_chunk_tokens}"
            )

        self._backend = backend
        self._config = config
        self._runtime = req_rt
        self._prefill_chunk_tokens = prefill_chunk_tokens
        self._use_composite = bool(use_composite)
        self._owns_backend = bool(owns_backend)
        self._closed = False

        self._mode_programs: dict[int, _MlpModePrograms] = {}
        self._rmsnorm_zc_programs: dict[int, CompiledProgramHandle] = {}
        self._rmsnorm_1c_programs: dict[int, CompiledProgramHandle] = {}
        self._residual_program: CompiledProgramHandle | None = None
        self._swiglu_program: CompiledProgramHandle | None = None
        self._composite_programs: dict[tuple[int, str, bool], CompiledProgramHandle] = {}
        self._res_rmsnorm_programs: dict[tuple[int, bool], CompiledProgramHandle] = {}
        self._workspaces: dict[int, _MlpWorkspace] = {}
        self._registered_handles: dict[str, CompiledProgramHandle] = {}

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def config(self) -> Qwen38FullConfig:
        return self._config

    @property
    def prefill_chunk_tokens(self) -> int:
        return self._prefill_chunk_tokens

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOMlpNormRunner is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Underlying PyPTOBackend is poisoned")

    def _compile_and_register(
        self,
        program_id: str,
        kernel_name: str,
        shape_bucket: tuple[int, ...],
        callable_fn: Callable[..., object],
        sample_args: tuple[object, ...],
    ) -> CompiledProgramHandle:
        spec = ProgramSpec(
            program_id=program_id,
            kernel_name=kernel_name,
            dtype="bf16",
            shape_bucket=shape_bucket,
            extra_key=(f"cfg={self._config.name}", f"rt={self._runtime}"),
        )
        backend_cache = _MLP_NORM_PROGRAM_CACHE.get(self._backend)
        if backend_cache is None:
            backend_cache = WeakValueDictionary()
            _MLP_NORM_PROGRAM_CACHE[self._backend] = backend_cache
        cached = backend_cache.get(spec.program_id)
        if cached is not None:
            if cached.is_registered:
                self._registered_handles[spec.program_id] = cached
                return cached
            try:
                reg = self._backend.register(cached)
                self._registered_handles[spec.program_id] = reg
                return reg
            except CompilationError as exc:
                if "Unknown compiled program" not in str(exc):
                    raise
        prog = self._backend.compile(spec, callable_fn, sample_args)
        handle = self._backend.register(prog)
        backend_cache[spec.program_id] = handle
        self._registered_handles[spec.program_id] = handle
        return handle

    def _cfg_tag(self) -> str:
        c = self._config
        return f"h{c.hidden_size}_i{c.intermediate_size}_eps{_eps_id(c.rms_norm_eps)}"

    def _ensure_residual_program(self) -> CompiledProgramHandle:
        if self._residual_program is not None and self._residual_program.is_registered:
            return self._residual_program
        h = self._config.hidden_size
        tag = self._cfg_tag()
        sample_t = min(16, self._prefill_chunk_tokens)
        prog = self._compile_and_register(
            f"p2_residual_add_{tag}",
            "residual_add_dyn",
            (h,),
            make_residual_add_kernel(h),
            (
                torch.empty((sample_t, h), dtype=torch.bfloat16),
                torch.empty((sample_t, h), dtype=torch.bfloat16),
                torch.empty((sample_t, h), dtype=torch.bfloat16),
            ),
        )
        self._residual_program = prog
        return prog

    def _ensure_swiglu_program(self) -> CompiledProgramHandle:
        if self._swiglu_program is not None and self._swiglu_program.is_registered:
            return self._swiglu_program
        inter = self._config.intermediate_size
        tag = self._cfg_tag()
        sample_t = min(16, self._prefill_chunk_tokens)
        prog = self._compile_and_register(
            f"p2_ffn_swiglu_{tag}",
            "swiglu_dyn",
            (inter,),
            make_swiglu_kernel(inter),
            (
                torch.empty((sample_t, inter), dtype=torch.bfloat16),
                torch.empty((sample_t, inter), dtype=torch.bfloat16),
                torch.empty((sample_t, inter), dtype=torch.bfloat16),
            ),
        )
        self._swiglu_program = prog
        return prog

    def _ensure_rmsnorm_zc(self, seq_len: int) -> CompiledProgramHandle:
        cached = self._rmsnorm_zc_programs.get(seq_len)
        if cached is not None and cached.is_registered:
            return cached
        c = self._config
        h = c.hidden_size
        tag = f"{self._cfg_tag()}_t{seq_len}"
        x_s = torch.empty((seq_len, h), dtype=torch.bfloat16)
        w_norm_s = torch.empty((h,), dtype=torch.bfloat16)
        rms_samples: tuple[object, ...] = (
            (x_s, w_norm_s, x_s) if seq_len == 1 else (x_s, w_norm_s, seq_len, x_s)
        )
        prog = self._compile_and_register(
            f"p2_rmsnorm_zc_{tag}",
            "rmsnorm_zc",
            (seq_len, h),
            make_rmsnorm_kernel(seq_len, h, eps=c.rms_norm_eps, zero_centered=True),
            rms_samples,
        )
        self._rmsnorm_zc_programs[seq_len] = prog
        return prog

    def _ensure_mode_programs(self, seq_len: int) -> _MlpModePrograms:
        cached = self._mode_programs.get(seq_len)
        if cached is not None and (
            cached.rmsnorm_zc.is_registered
            and cached.gate_up_linear.is_registered
            and cached.down_linear.is_registered
        ):
            return cached

        c = self._config
        h = c.hidden_size
        inter = c.intermediate_size
        tag = f"{self._cfg_tag()}_t{seq_len}"

        x_s = torch.empty((seq_len, h), dtype=torch.bfloat16)
        w_gu_s = torch.empty((inter, h), dtype=torch.bfloat16)
        gu_out_s = torch.empty((seq_len, inter), dtype=torch.bfloat16)
        w_down_s = torch.empty((h, inter), dtype=torch.bfloat16)

        p_rms = self._ensure_rmsnorm_zc(seq_len)
        p_gu = self._compile_and_register(
            f"p2_ffn_gate_up_linear_{tag}",
            "ffn_gate_up_proj",
            (seq_len, h, inter),
            make_bf16_linear_kernel(seq_len, h, inter, out_dtype="bf16", name="ffn_gate_up_proj"),
            (x_s, w_gu_s, gu_out_s),
        )
        p_down = self._compile_and_register(
            f"p2_ffn_down_linear_{tag}",
            "ffn_down_proj",
            (seq_len, inter, h),
            make_bf16_linear_kernel(seq_len, inter, h, out_dtype="bf16", name="ffn_down_proj"),
            (gu_out_s, w_down_s, x_s),
        )
        bundle = _MlpModePrograms(
            seq_len=seq_len,
            rmsnorm_zc=p_rms,
            gate_up_linear=p_gu,
            down_linear=p_down,
        )
        self._mode_programs[seq_len] = bundle
        return bundle

    def _ensure_rmsnorm_1c(self, seq_len: int) -> CompiledProgramHandle:
        cached = self._rmsnorm_1c_programs.get(seq_len)
        if cached is not None and cached.is_registered:
            return cached
        c = self._config
        h = c.hidden_size
        tag = f"{self._cfg_tag()}_t{seq_len}"
        x_s = torch.empty((seq_len, h), dtype=torch.bfloat16)
        w_s = torch.empty((h,), dtype=torch.bfloat16)
        samples: tuple[object, ...] = (x_s, w_s, x_s) if seq_len == 1 else (x_s, w_s, seq_len, x_s)
        prog = self._compile_and_register(
            f"p2_rmsnorm_1c_{tag}",
            "rmsnorm_1c",
            (seq_len, h),
            make_rmsnorm_kernel(seq_len, h, eps=c.rms_norm_eps, zero_centered=False),
            samples,
        )
        self._rmsnorm_1c_programs[seq_len] = prog
        return prog

    def _ensure_workspace(self, seq_len: int) -> _MlpWorkspace:
        ws = self._workspaces.get(seq_len)
        if ws is not None and all(buf.is_valid for buf in ws.all_handles()):
            return ws
        h = self._config.hidden_size
        inter = self._config.intermediate_size
        ws = _MlpWorkspace(
            seq_len=seq_len,
            x=self._backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io", zero_init=True)),
            y=self._backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io", zero_init=True)),
            out=self._backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io", zero_init=True)),
            gate=self._backend.alloc_buffer(
                BufferSpec((seq_len, inter), "bf16", "io", zero_init=True)
            ),
            up=self._backend.alloc_buffer(
                BufferSpec((seq_len, inter), "bf16", "io", zero_init=True)
            ),
            act=self._backend.alloc_buffer(
                BufferSpec((seq_len, inter), "bf16", "io", zero_init=True)
            ),
        )
        self._workspaces[seq_len] = ws
        return ws

    def prepare_decode(self) -> None:
        """Compile and register shared T=1 Decode programs and workspace."""
        self._require_open()
        self._ensure_mode_programs(1)
        self._ensure_residual_program()
        self._ensure_swiglu_program()
        self._ensure_workspace(1)

    def prepare_prefill(self, chunk_tokens: int | None = None) -> None:
        """Compile and register shared chunked Prefill programs and workspace."""
        self._require_open()
        cap = self._prefill_chunk_tokens if chunk_tokens is None else chunk_tokens
        _validate_positive_int("chunk_tokens", cap)
        if cap != 1 and cap % _VEC_ROW_TILE != 0:
            raise UnsupportedShapeError(
                f"chunk_tokens must be 1 or a multiple of {_VEC_ROW_TILE}, got {cap}"
            )
        self._ensure_mode_programs(cap)
        self._ensure_residual_program()
        self._ensure_swiglu_program()
        self._ensure_workspace(cap)

    def prepare(self, *, prefill: bool = True, decode: bool = True) -> None:
        """Compile and register requested execution modes upfront."""
        if decode:
            self.prepare_decode()
        if prefill:
            self.prepare_prefill()

    def prepare_rmsnorm_only(self, *, prefill: bool = True, decode: bool = True) -> None:
        """Compile only zero-centered RMSNorm callables + workspaces (for layer composite mode)."""
        self._require_open()
        if decode:
            self._ensure_rmsnorm_zc(1)
            self._ensure_workspace(1)
        if prefill:
            cap = self._prefill_chunk_tokens
            self._ensure_rmsnorm_zc(cap)
            self._ensure_workspace(cap)

    def registered_program_handles(self) -> dict[str, CompiledProgramHandle]:
        """Return currently registered shared program handles owned/used by this runner."""
        return {k: v for k, v in self._registered_handles.items() if v.is_registered}

    def alloc_mlp_weights(
        self,
        weights: MlpLayerWeights | Mapping[str, torch.Tensor],
    ) -> ResidentMlpWeights:
        """Allocate device-resident BF16 weight BufferHandles for one MLP layer."""
        self._require_open()
        return ResidentMlpWeights.from_host(self._backend, weights, self._config)

    def alloc_norm_weight(self, weight: HostArray) -> BufferHandle:
        """Allocate a device-resident BF16 1D RMSNorm weight BufferHandle."""
        self._require_open()
        w_t = to_host_torch_tensor(
            weight, expected_shape=(self._config.hidden_size,), expected_dtype="bf16"
        )
        return self._backend.alloc_buffer(
            BufferSpec((self._config.hidden_size,), "bf16", "weight"),
            init_data=w_t,
        )

    def _stage_norm_weight(self, weight: BufferHandle | HostArray) -> tuple[BufferHandle, bool]:
        h = self._config.hidden_size
        if isinstance(weight, BufferHandle):
            if not weight.is_valid:
                raise UnsupportedShapeError(f"Norm weight {weight.handle_id!r} is invalidated")
            if tuple(weight.shape) != (h,) or normalize_dtype_name(weight.dtype) != "bf16":
                raise UnsupportedShapeError(
                    f"Norm weight BufferHandle must have shape ({h},) and dtype 'bf16', "
                    f"got shape={tuple(weight.shape)} dtype={weight.dtype!r}"
                )
            return weight, False
        return self.alloc_norm_weight(weight), True

    def _resolve_mode_for_device_t(self, t: int) -> int:
        if t == 1:
            return 1
        if t == self._prefill_chunk_tokens:
            return self._prefill_chunk_tokens
        raise UnsupportedShapeError(
            f"Device BufferHandle input length must be 1 (Decode) or {self._prefill_chunk_tokens} "
            f"(Prefill chunk); got T={t}. Pass a HostArray for arbitrary T."
        )

    def rmsnorm_zero_centered(
        self,
        x: BufferHandle | HostArray,
        weight: BufferHandle | HostArray,
        *,
        out: BufferHandle | None = None,
        valid_t: int | None = None,
        zero_centered: bool = True,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run RMSNorm (`zero_centered=True` -> `(1 + weight)`) over `[T, hidden_size]`."""
        self._require_open()
        h = self._config.hidden_size
        t0 = time.perf_counter()
        w_buf, owns_w = self._stage_norm_weight(weight)
        results: list[ExecutionResult] = []
        try:
            if isinstance(x, BufferHandle):
                if not x.is_valid:
                    raise UnsupportedShapeError(f"x BufferHandle {x.handle_id!r} is invalidated")
                if len(x.shape) != 2 or x.shape[1] != h or normalize_dtype_name(x.dtype) != "bf16":
                    raise UnsupportedShapeError(
                        f"x BufferHandle must have shape [T, {h}] bf16, got {tuple(x.shape)} {x.dtype}"
                    )
                t_cap = int(x.shape[0])
                mode_t = self._resolve_mode_for_device_t(t_cap)
                eff_t = mode_t if valid_t is None else _validate_positive_int("valid_t", valid_t)
                if eff_t > mode_t:
                    raise UnsupportedShapeError(f"valid_t={eff_t} exceeds buffer capacity {mode_t}")
                ws = self._ensure_workspace(mode_t)
                prog = (
                    self._ensure_rmsnorm_zc(mode_t)
                    if zero_centered
                    else self._ensure_rmsnorm_1c(mode_t)
                )
                target_out = ws.out if out is None else out
                if (
                    not isinstance(target_out, BufferHandle)
                    or not target_out.is_valid
                    or tuple(target_out.shape) != (mode_t, h)
                    or normalize_dtype_name(target_out.dtype) != "bf16"
                ):
                    raise UnsupportedShapeError(
                        f"out must be valid BufferHandle ({mode_t}, {h}) bf16"
                    )
                args: list[BufferHandle | int] = [x, w_buf] if mode_t == 1 else [x, w_buf, eff_t]
                res = self._backend.run(prog, args, [target_out])
                results.append(res)
                if return_device_buffer:
                    return target_out, _merge_results(
                        results, host_time_ms=(time.perf_counter() - t0) * 1000.0
                    )
                out_t = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(mode_t, h),
                    expected_dtype="bf16",
                )
                d2h = int(out_t.numel() * out_t.element_size())
                merged = ExecutionResult(
                    outputs={},
                    host_time_ms=(time.perf_counter() - t0) * 1000.0,
                    device_time_ms=None,
                    copy_bytes_h2d=sum(int(r.copy_bytes_h2d) for r in results),
                    copy_bytes_d2h=sum(int(r.copy_bytes_d2h) for r in results) + d2h,
                    metadata=dict(res.metadata),
                )
                return out_t[:eff_t].clone() if valid_t is not None else out_t, merged

            if return_device_buffer or out is not None:
                raise UnsupportedShapeError(
                    "return_device_buffer=True / out=BufferHandle requires device BufferHandle x"
                )
            host_x = to_host_torch_tensor(x, expected_dtype="bf16")
            if host_x.ndim != 2 or host_x.shape[0] <= 0 or host_x.shape[1] != h:
                raise UnsupportedShapeError(
                    f"x must have shape [T>0, {h}] bf16, got {tuple(host_x.shape)}"
                )
            total_t = int(host_x.shape[0])
            if total_t == 1:
                ws = self._ensure_workspace(1)
                prog = self._ensure_rmsnorm_zc(1) if zero_centered else self._ensure_rmsnorm_1c(1)
                self._backend.copy_h2d(ws.x, host_x)
                h2d_bytes = int(host_x.numel() * host_x.element_size())
                res = self._backend.run(prog, [ws.x, w_buf], [ws.out])
                results.append(res)
                out_t = to_host_torch_tensor(
                    self._backend.copy_d2h(ws.out), expected_shape=(1, h), expected_dtype="bf16"
                )
                d2h_bytes = int(out_t.numel() * out_t.element_size())
                return out_t, ExecutionResult(
                    outputs={},
                    host_time_ms=(time.perf_counter() - t0) * 1000.0,
                    device_time_ms=None,
                    copy_bytes_h2d=h2d_bytes + res.copy_bytes_h2d,
                    copy_bytes_d2h=d2h_bytes + res.copy_bytes_d2h,
                    metadata=dict(res.metadata),
                )

            cap = self._prefill_chunk_tokens
            ws = self._ensure_workspace(cap)
            prog = self._ensure_rmsnorm_zc(cap) if zero_centered else self._ensure_rmsnorm_1c(cap)
            chunks: list[torch.Tensor] = []
            h2d_bytes = 0
            d2h_bytes = 0
            padded = torch.zeros((cap, h), dtype=torch.bfloat16)
            for start in range(0, total_t, cap):
                eff = min(cap, total_t - start)
                if eff < cap:
                    padded.zero_()
                padded[:eff].copy_(host_x[start : start + eff])
                self._backend.copy_h2d(ws.x, padded)
                h2d_bytes += int(padded.numel() * padded.element_size())
                rmsnorm_args: list[BufferHandle | int] = (
                    [ws.x, w_buf] if cap == 1 else [ws.x, w_buf, eff]
                )
                res = self._backend.run(prog, rmsnorm_args, [ws.out])
                results.append(res)
                chunk_out = to_host_torch_tensor(
                    self._backend.copy_d2h(ws.out), expected_shape=(cap, h), expected_dtype="bf16"
                )
                d2h_bytes += int(chunk_out.numel() * chunk_out.element_size())
                chunks.append(chunk_out[:eff].clone())
            out_full = torch.cat(chunks, dim=0)
            return out_full, ExecutionResult(
                outputs={},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=sum(int(r.copy_bytes_h2d) for r in results) + h2d_bytes,
                copy_bytes_d2h=sum(int(r.copy_bytes_d2h) for r in results) + d2h_bytes,
                metadata=dict(results[-1].metadata),
            )
        finally:
            if owns_w:
                self._backend.free_buffer(w_buf)

    def residual_add(
        self,
        x: BufferHandle | HostArray,
        y: BufferHandle | HostArray,
        *,
        out: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run BF16 residual add ``(x_fp32 + y_fp32).bf16`` via dynamic-T program."""
        self._require_open()
        h = self._config.hidden_size
        t0 = time.perf_counter()
        prog = self._ensure_residual_program()

        if isinstance(x, BufferHandle) or isinstance(y, BufferHandle):
            if not (isinstance(x, BufferHandle) and isinstance(y, BufferHandle)):
                raise UnsupportedShapeError("residual_add requires both x and y to be BufferHandles or HostArrays")
            if not x.is_valid or not y.is_valid:
                raise UnsupportedShapeError("residual_add received an invalidated BufferHandle")
            if (
                len(x.shape) != 2
                or x.shape[1] != h
                or tuple(x.shape) != tuple(y.shape)
                or normalize_dtype_name(x.dtype) != "bf16"
                or normalize_dtype_name(y.dtype) != "bf16"
            ):
                raise UnsupportedShapeError(
                    f"residual_add expects matching [T, {h}] bf16 buffers, "
                    f"got {tuple(x.shape)}/{x.dtype} and {tuple(y.shape)}/{y.dtype}"
                )
            t_len = int(x.shape[0])
            temp_out: BufferHandle | None = None
            if out is not None:
                if (
                    not isinstance(out, BufferHandle)
                    or not out.is_valid
                    or tuple(out.shape) != (t_len, h)
                    or normalize_dtype_name(out.dtype) != "bf16"
                ):
                    raise UnsupportedShapeError(
                        f"out must be valid BufferHandle ({t_len}, {h}) bf16"
                    )
                target_out = out
            elif t_len in self._workspaces and self._workspaces[t_len].out.is_valid:
                target_out = self._workspaces[t_len].out
            elif t_len in (1, self._prefill_chunk_tokens):
                target_out = self._ensure_workspace(t_len).out
            else:
                temp_out = self._backend.alloc_buffer(
                    BufferSpec((t_len, h), "bf16", "io", zero_init=True)
                )
                target_out = temp_out

            try:
                res = self._backend.run(prog, [x, y], [target_out])
                if return_device_buffer:
                    return target_out, ExecutionResult(
                        outputs={},
                        host_time_ms=(time.perf_counter() - t0) * 1000.0,
                        device_time_ms=None,
                        copy_bytes_h2d=res.copy_bytes_h2d,
                        copy_bytes_d2h=res.copy_bytes_d2h,
                        metadata=dict(res.metadata),
                    )
                host_out = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(t_len, h),
                    expected_dtype="bf16",
                )
                d2h = int(host_out.numel() * host_out.element_size())
                return host_out, ExecutionResult(
                    outputs={},
                    host_time_ms=(time.perf_counter() - t0) * 1000.0,
                    device_time_ms=None,
                    copy_bytes_h2d=res.copy_bytes_h2d,
                    copy_bytes_d2h=res.copy_bytes_d2h + d2h,
                    metadata=dict(res.metadata),
                )
            finally:
                if temp_out is not None and not return_device_buffer:
                    self._backend.free_buffer(temp_out)

        if return_device_buffer or out is not None:
            raise UnsupportedShapeError(
                "return_device_buffer=True / out=BufferHandle requires device BufferHandle inputs"
            )
        hx = to_host_torch_tensor(x, expected_dtype="bf16")
        if hx.ndim != 2 or hx.shape[0] <= 0 or hx.shape[1] != h:
            raise UnsupportedShapeError(f"x must have shape [T>0, {h}] bf16, got {tuple(hx.shape)}")
        hy = to_host_torch_tensor(y, expected_shape=tuple(hx.shape), expected_dtype="bf16")
        t_len = int(hx.shape[0])
        bx = self._backend.alloc_buffer(BufferSpec((t_len, h), "bf16", "io"), init_data=hx)
        by = self._backend.alloc_buffer(BufferSpec((t_len, h), "bf16", "io"), init_data=hy)
        bo = self._backend.alloc_buffer(BufferSpec((t_len, h), "bf16", "io", zero_init=True))
        try:
            res = self._backend.run(prog, [bx, by], [bo])
            host_out = to_host_torch_tensor(
                self._backend.copy_d2h(bo), expected_shape=(t_len, h), expected_dtype="bf16"
            )
            nbytes = int(hx.numel() * hx.element_size())
            return host_out, ExecutionResult(
                outputs={},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=res.copy_bytes_h2d + 2 * nbytes,
                copy_bytes_d2h=res.copy_bytes_d2h + nbytes,
                metadata=dict(res.metadata),
            )
        finally:
            self._backend.free_buffer(bx)
            self._backend.free_buffer(by)
            self._backend.free_buffer(bo)

    def _ensure_composite_mlp_program(
        self,
        seq_len: int,
        *,
        variant: str = "shared_input",
        with_residual: bool = False,
    ) -> CompiledProgramHandle:
        if variant not in ("step1", "shared_input", "packed", "post_norm_ffn"):
            raise UnsupportedShapeError(f"Unsupported FFN composite variant {variant!r}")
        key = (seq_len, variant, bool(with_residual))
        cached = self._composite_programs.get(key)
        if cached is not None and cached.is_registered:
            return cached

        c = self._config
        h = c.hidden_size
        inter = c.intermediate_size
        res_tag = "res" if with_residual else "nores"
        tag = f"{self._cfg_tag()}_t{seq_len}_{variant}_{res_tag}"
        x_s = torch.empty((seq_len, h), dtype=torch.bfloat16)
        w_down_s = torch.empty((h, inter), dtype=torch.bfloat16)

        if variant == "step1":
            w_g = torch.empty((inter, h), dtype=torch.bfloat16)
            w_u = torch.empty((inter, h), dtype=torch.bfloat16)
            fn = make_ffn_swiglu_composite_kernel(seq_len, h, inter, with_residual=with_residual)
            samples: tuple[object, ...] = (
                (x_s, w_g, w_u, w_down_s, x_s, x_s)
                if with_residual
                else (x_s, w_g, w_u, w_down_s, x_s)
            )
            prog = self._compile_and_register(
                f"p2_ffn_comp_{tag}", "ffn_step1_composite", (seq_len, h, inter), fn, samples
            )
        elif variant == "shared_input":
            w_g = torch.empty((inter, h), dtype=torch.bfloat16)
            w_u = torch.empty((inter, h), dtype=torch.bfloat16)
            fn = make_ffn_shared_input_swiglu_kernel(seq_len, h, inter, with_residual=with_residual)
            samples = (
                (x_s, w_g, w_u, w_down_s, x_s, x_s)
                if with_residual
                else (x_s, w_g, w_u, w_down_s, x_s)
            )
            prog = self._compile_and_register(
                f"p2_ffn_comp_{tag}", "ffn_shared_composite", (seq_len, h, inter), fn, samples
            )
        elif variant == "packed":
            w_packed = torch.empty((2 * inter, h), dtype=torch.bfloat16)
            fn = make_ffn_packed_gate_up_swiglu_kernel(
                seq_len, h, inter, with_residual=with_residual
            )
            samples = (
                (x_s, w_packed, w_down_s, x_s, x_s)
                if with_residual
                else (x_s, w_packed, w_down_s, x_s)
            )
            prog = self._compile_and_register(
                f"p2_ffn_comp_{tag}", "ffn_packed_composite", (seq_len, h, inter), fn, samples
            )
        else:
            w_norm_s = torch.empty((h,), dtype=torch.bfloat16)
            w_g = torch.empty((inter, h), dtype=torch.bfloat16)
            w_u = torch.empty((inter, h), dtype=torch.bfloat16)
            fn = make_post_norm_ffn_kernel(
                seq_len,
                h,
                inter,
                eps=c.rms_norm_eps,
                zero_centered=c.zero_centered_rmsnorm,
                with_residual=with_residual,
            )
            samples = (x_s, w_norm_s, w_g, w_u, w_down_s, x_s)
            prog = self._compile_and_register(
                f"p2_ffn_comp_{tag}_zc{int(c.zero_centered_rmsnorm)}",
                "post_norm_ffn",
                (seq_len, h, inter),
                fn,
                samples,
            )

        self._composite_programs[key] = prog
        return prog

    def _ensure_residual_add_rmsnorm_program(
        self,
        seq_len: int,
        *,
        zero_centered: bool = True,
    ) -> CompiledProgramHandle:
        key = (seq_len, bool(zero_centered))
        cached = self._res_rmsnorm_programs.get(key)
        if cached is not None and cached.is_registered:
            return cached
        c = self._config
        h = c.hidden_size
        x_s = torch.empty((seq_len, h), dtype=torch.bfloat16)
        w_s = torch.empty((h,), dtype=torch.bfloat16)
        zc_tag = "zc" if zero_centered else "1c"
        prog = self._compile_and_register(
            f"p2_res_rmsnorm_{self._cfg_tag()}_t{seq_len}_{zc_tag}",
            "residual_add_rmsnorm",
            (seq_len, h),
            make_residual_add_rmsnorm_kernel(
                seq_len, h, eps=c.rms_norm_eps, zero_centered=zero_centered
            ),
            (x_s, x_s, w_s, x_s, x_s),
        )
        self._res_rmsnorm_programs[key] = prog
        return prog

    def _run_mlp_chunk_device(
        self,
        x_buf: BufferHandle,
        res_w: ResidentMlpWeights,
        ws: _MlpWorkspace,
        programs: _MlpModePrograms | None,
        swiglu_prog: CompiledProgramHandle | None,
        out_buf: BufferHandle,
        residual_buf: BufferHandle | None,
    ) -> list[ExecutionResult]:
        if self._use_composite:
            comp_prog = self._ensure_composite_mlp_program(
                ws.seq_len, variant="shared_input", with_residual=residual_buf is not None
            )
            inputs: list[BufferHandle | int] = [
                x_buf,
                res_w.gate_proj,
                res_w.up_proj,
                res_w.down_proj,
            ]
            if residual_buf is not None:
                inputs.append(residual_buf)
            return [self._backend.run(comp_prog, inputs, [out_buf])]
        assert programs is not None and swiglu_prog is not None
        res_list: list[ExecutionResult] = []
        # gate_proj & up_proj share the single compiled gate_up_linear program via BufferHandle swap.
        res_list.append(
            self._backend.run(programs.gate_up_linear, [x_buf, res_w.gate_proj], [ws.gate])
        )
        res_list.append(
            self._backend.run(programs.gate_up_linear, [x_buf, res_w.up_proj], [ws.up])
        )
        res_list.append(self._backend.run(swiglu_prog, [ws.gate, ws.up], [ws.act]))
        if residual_buf is None:
            res_list.append(
                self._backend.run(programs.down_linear, [ws.act, res_w.down_proj], [out_buf])
            )
        else:
            res_list.append(
                self._backend.run(programs.down_linear, [ws.act, res_w.down_proj], [ws.y])
            )
            res_prog = self._ensure_residual_program()
            res_list.append(self._backend.run(res_prog, [residual_buf, ws.y], [out_buf]))
        return res_list

    def run_swiglu_mlp_composite(
        self,
        x: BufferHandle,
        weights: ResidentMlpWeights,
        out: BufferHandle,
        *,
        residual: BufferHandle | None = None,
        packed_gate_up: BufferHandle | None = None,
        variant: str = "shared_input",
    ) -> ExecutionResult:
        """Execute 1-launch composite SwiGLU MLP on device-resident buffers (for Step 1 vs Step 2 ablation)."""
        self._require_open()
        h = self._config.hidden_size
        inter = self._config.intermediate_size
        if not x.is_valid or len(x.shape) != 2 or x.shape[1] != h or normalize_dtype_name(x.dtype) != "bf16":
            raise UnsupportedShapeError(f"x must be valid BufferHandle [T, {h}] bf16")
        t_cap = int(x.shape[0])
        if not out.is_valid or tuple(out.shape) != (t_cap, h) or normalize_dtype_name(out.dtype) != "bf16":
            raise UnsupportedShapeError(f"out must be valid BufferHandle ({t_cap}, {h}) bf16")
        _validate_resident_mlp_weights(weights, self._config)
        with_res = residual is not None
        if residual is not None:
            if not residual.is_valid or tuple(residual.shape) != (t_cap, h) or normalize_dtype_name(residual.dtype) != "bf16":
                raise UnsupportedShapeError(f"residual must be valid BufferHandle ({t_cap}, {h}) bf16")
        prog = self._ensure_composite_mlp_program(t_cap, variant=variant, with_residual=with_res)
        if variant == "packed":
            if packed_gate_up is None or not packed_gate_up.is_valid:
                raise UnsupportedShapeError("variant='packed' requires valid packed_gate_up BufferHandle")
            if tuple(packed_gate_up.shape) != (2 * inter, h) or normalize_dtype_name(packed_gate_up.dtype) != "bf16":
                raise UnsupportedShapeError(
                    f"packed_gate_up must have shape ({2 * inter}, {h}) bf16, got {tuple(packed_gate_up.shape)}"
                )
            inputs: list[BufferHandle | int] = [x, packed_gate_up, weights.down_proj]
        else:
            inputs = [x, weights.gate_proj, weights.up_proj, weights.down_proj]
        if residual is not None:
            inputs.append(residual)
        return self._backend.run(prog, inputs, [out])

    def run_post_norm_ffn(
        self,
        x: BufferHandle,
        norm_w: BufferHandle,
        weights: ResidentMlpWeights,
        out: BufferHandle,
        *,
        with_residual: bool = True,
    ) -> ExecutionResult:
        """Execute 1-launch fused ``post_attention_layernorm + SwiGLU FFN (+ residual)`` on device."""
        self._require_open()
        h = self._config.hidden_size
        if not x.is_valid or len(x.shape) != 2 or x.shape[1] != h or normalize_dtype_name(x.dtype) != "bf16":
            raise UnsupportedShapeError(f"x must be valid BufferHandle [T, {h}] bf16")
        t_cap = int(x.shape[0])
        if not norm_w.is_valid or tuple(norm_w.shape) != (h,) or normalize_dtype_name(norm_w.dtype) != "bf16":
            raise UnsupportedShapeError(f"norm_w must be valid BufferHandle ({h},) bf16")
        if not out.is_valid or tuple(out.shape) != (t_cap, h) or normalize_dtype_name(out.dtype) != "bf16":
            raise UnsupportedShapeError(f"out must be valid BufferHandle ({t_cap}, {h}) bf16")
        _validate_resident_mlp_weights(weights, self._config)
        prog = self._ensure_composite_mlp_program(
            t_cap, variant="post_norm_ffn", with_residual=with_residual
        )
        return self._backend.run(
            prog,
            [x, norm_w, weights.gate_proj, weights.up_proj, weights.down_proj],
            [out],
        )

    def run_residual_add_rmsnorm(
        self,
        x: BufferHandle,
        y: BufferHandle,
        norm_w: BufferHandle,
        res_out: BufferHandle,
        norm_out: BufferHandle,
        *,
        zero_centered: bool = True,
    ) -> ExecutionResult:
        """Execute 1-launch fused ``res_out = x + y; norm_out = rmsnorm(res_out, norm_w)``."""
        self._require_open()
        h = self._config.hidden_size
        if not x.is_valid or len(x.shape) != 2 or x.shape[1] != h or normalize_dtype_name(x.dtype) != "bf16":
            raise UnsupportedShapeError(f"x must be valid BufferHandle [T, {h}] bf16")
        t_cap = int(x.shape[0])
        for name, handle in (("y", y), ("res_out", res_out), ("norm_out", norm_out)):
            if not handle.is_valid or tuple(handle.shape) != (t_cap, h) or normalize_dtype_name(handle.dtype) != "bf16":
                raise UnsupportedShapeError(f"{name} must be valid BufferHandle ({t_cap}, {h}) bf16")
        if not norm_w.is_valid or tuple(norm_w.shape) != (h,) or normalize_dtype_name(norm_w.dtype) != "bf16":
            raise UnsupportedShapeError(f"norm_w must be valid BufferHandle ({h},) bf16")
        prog = self._ensure_residual_add_rmsnorm_program(t_cap, zero_centered=zero_centered)
        return self._backend.run(prog, [x, y, norm_w], [res_out, norm_out])

    def swiglu_mlp(
        self,
        x: BufferHandle | HostArray,
        weights: ResidentMlpWeights | MlpLayerWeights | Mapping[str, torch.Tensor],
        *,
        residual: BufferHandle | HostArray | None = None,
        out: BufferHandle | None = None,
        valid_t: int | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Execute ``down_proj(silu(gate_proj(x)) * up_proj(x))`` (+ optional residual add)."""
        self._require_open()
        h = self._config.hidden_size
        t0 = time.perf_counter()

        owns_weights = False
        if isinstance(weights, ResidentMlpWeights):
            res_w = _validate_resident_mlp_weights(weights, self._config)
        else:
            res_w = self.alloc_mlp_weights(weights)
            owns_weights = True

        results: list[ExecutionResult] = []
        try:
            swiglu_prog = None if self._use_composite else self._ensure_swiglu_program()
            if isinstance(x, BufferHandle):
                if not x.is_valid:
                    raise UnsupportedShapeError(f"x BufferHandle {x.handle_id!r} is invalidated")
                if len(x.shape) != 2 or x.shape[1] != h or normalize_dtype_name(x.dtype) != "bf16":
                    raise UnsupportedShapeError(
                        f"x BufferHandle must have shape [T, {h}] bf16, got {tuple(x.shape)} {x.dtype}"
                    )
                t_cap = int(x.shape[0])
                mode_t = self._resolve_mode_for_device_t(t_cap)
                eff_t = mode_t if valid_t is None else _validate_positive_int("valid_t", valid_t)
                if eff_t > mode_t:
                    raise UnsupportedShapeError(f"valid_t={eff_t} exceeds buffer capacity {mode_t}")

                ws = self._ensure_workspace(mode_t)
                programs = None if self._use_composite else self._ensure_mode_programs(mode_t)
                target_out = ws.out if out is None else out
                if (
                    not isinstance(target_out, BufferHandle)
                    or not target_out.is_valid
                    or tuple(target_out.shape) != (mode_t, h)
                    or normalize_dtype_name(target_out.dtype) != "bf16"
                ):
                    raise UnsupportedShapeError(
                        f"out must be valid BufferHandle ({mode_t}, {h}) bf16"
                    )

                res_buf: BufferHandle | None = None
                extra_h2d = 0
                if residual is not None:
                    if isinstance(residual, BufferHandle):
                        if (
                            not residual.is_valid
                            or tuple(residual.shape) != (mode_t, h)
                            or normalize_dtype_name(residual.dtype) != "bf16"
                        ):
                            raise UnsupportedShapeError(
                                f"residual BufferHandle must have shape ({mode_t}, {h}) bf16"
                            )
                        res_buf = residual
                    else:
                        h_res = to_host_torch_tensor(
                            residual, expected_shape=(mode_t, h), expected_dtype="bf16"
                        )
                        self._backend.copy_h2d(ws.x, h_res)
                        extra_h2d += int(h_res.numel() * h_res.element_size())
                        res_buf = ws.x

                results.extend(
                    self._run_mlp_chunk_device(
                        x, res_w, ws, programs, swiglu_prog, target_out, res_buf
                    )
                )
                if return_device_buffer:
                    merged = _merge_results(
                        results, host_time_ms=(time.perf_counter() - t0) * 1000.0
                    )
                    return target_out, ExecutionResult(
                        outputs=merged.outputs,
                        host_time_ms=merged.host_time_ms,
                        device_time_ms=None,
                        copy_bytes_h2d=merged.copy_bytes_h2d + extra_h2d,
                        copy_bytes_d2h=merged.copy_bytes_d2h,
                        metadata=merged.metadata,
                    )
                out_t = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(mode_t, h),
                    expected_dtype="bf16",
                )
                d2h = int(out_t.numel() * out_t.element_size())
                merged = _merge_results(results, host_time_ms=(time.perf_counter() - t0) * 1000.0)
                return (out_t[:eff_t].clone() if valid_t is not None else out_t), ExecutionResult(
                    outputs={},
                    host_time_ms=merged.host_time_ms,
                    device_time_ms=None,
                    copy_bytes_h2d=merged.copy_bytes_h2d + extra_h2d,
                    copy_bytes_d2h=merged.copy_bytes_d2h + d2h,
                    metadata=merged.metadata,
                )

            if return_device_buffer or out is not None:
                raise UnsupportedShapeError(
                    "return_device_buffer=True / out=BufferHandle requires device BufferHandle x"
                )
            host_x = to_host_torch_tensor(x, expected_dtype="bf16")
            if host_x.ndim != 2 or host_x.shape[0] <= 0 or host_x.shape[1] != h:
                raise UnsupportedShapeError(
                    f"x must have shape [T>0, {h}] bf16, got {tuple(host_x.shape)}"
                )
            total_t = int(host_x.shape[0])
            host_res: torch.Tensor | None = None
            if residual is not None:
                if isinstance(residual, BufferHandle):
                    raise UnsupportedShapeError(
                        "Cannot mix HostArray x with BufferHandle residual"
                    )
                host_res = to_host_torch_tensor(
                    residual, expected_shape=(total_t, h), expected_dtype="bf16"
                )

            if total_t == 1:
                ws = self._ensure_workspace(1)
                programs = None if self._use_composite else self._ensure_mode_programs(1)
                self._backend.copy_h2d(ws.x, host_x)
                h2d_bytes = int(host_x.numel() * host_x.element_size())
                res_buf = None
                if host_res is not None:
                    res_tmp = self._backend.alloc_buffer(
                        BufferSpec((1, h), "bf16", "io"), init_data=host_res
                    )
                    h2d_bytes += int(host_res.numel() * host_res.element_size())
                    res_buf = res_tmp
                else:
                    res_tmp = None
                try:
                    results.extend(
                        self._run_mlp_chunk_device(
                            ws.x, res_w, ws, programs, swiglu_prog, ws.out, res_buf
                        )
                    )
                    out_t = to_host_torch_tensor(
                        self._backend.copy_d2h(ws.out),
                        expected_shape=(1, h),
                        expected_dtype="bf16",
                    )
                    d2h_bytes = int(out_t.numel() * out_t.element_size())
                finally:
                    if res_tmp is not None:
                        self._backend.free_buffer(res_tmp)
                merged = _merge_results(results, host_time_ms=(time.perf_counter() - t0) * 1000.0)
                return out_t, ExecutionResult(
                    outputs={},
                    host_time_ms=merged.host_time_ms,
                    device_time_ms=None,
                    copy_bytes_h2d=merged.copy_bytes_h2d + h2d_bytes,
                    copy_bytes_d2h=merged.copy_bytes_d2h + d2h_bytes,
                    metadata=merged.metadata,
                )

            cap = self._prefill_chunk_tokens
            ws = self._ensure_workspace(cap)
            programs = None if self._use_composite else self._ensure_mode_programs(cap)
            padded_x = torch.zeros((cap, h), dtype=torch.bfloat16)
            padded_res = torch.zeros((cap, h), dtype=torch.bfloat16) if host_res is not None else None
            res_tmp = (
                self._backend.alloc_buffer(BufferSpec((cap, h), "bf16", "io", zero_init=True))
                if host_res is not None
                else None
            )
            h2d_bytes = 0
            d2h_bytes = 0
            chunks: list[torch.Tensor] = []
            try:
                for start in range(0, total_t, cap):
                    eff = min(cap, total_t - start)
                    if eff < cap:
                        padded_x.zero_()
                    padded_x[:eff].copy_(host_x[start : start + eff])
                    self._backend.copy_h2d(ws.x, padded_x)
                    h2d_bytes += int(padded_x.numel() * padded_x.element_size())
                    if res_tmp is not None and padded_res is not None and host_res is not None:
                        if eff < cap:
                            padded_res.zero_()
                        padded_res[:eff].copy_(host_res[start : start + eff])
                        self._backend.copy_h2d(res_tmp, padded_res)
                        h2d_bytes += int(padded_res.numel() * padded_res.element_size())
                    results.extend(
                        self._run_mlp_chunk_device(
                            ws.x, res_w, ws, programs, swiglu_prog, ws.out, res_tmp
                        )
                    )
                    chunk_out = to_host_torch_tensor(
                        self._backend.copy_d2h(ws.out),
                        expected_shape=(cap, h),
                        expected_dtype="bf16",
                    )
                    d2h_bytes += int(chunk_out.numel() * chunk_out.element_size())
                    chunks.append(chunk_out[:eff].clone())
            finally:
                if res_tmp is not None:
                    self._backend.free_buffer(res_tmp)
            out_full = torch.cat(chunks, dim=0)
            merged = _merge_results(results, host_time_ms=(time.perf_counter() - t0) * 1000.0)
            return out_full, ExecutionResult(
                outputs={},
                host_time_ms=merged.host_time_ms,
                device_time_ms=None,
                copy_bytes_h2d=merged.copy_bytes_h2d + h2d_bytes,
                copy_bytes_d2h=merged.copy_bytes_d2h + d2h_bytes,
                metadata=merged.metadata,
            )
        finally:
            if owns_weights:
                for handle in res_w.all_handles():
                    if handle.is_valid:
                        self._backend.free_buffer(handle)

    def close(self) -> None:
        """Free runner-owned workspace buffers and optionally close owned backend."""
        if self._closed:
            return
        for ws in self._workspaces.values():
            for handle in ws.all_handles():
                if handle.is_valid:
                    self._backend.free_buffer(handle)
        self._workspaces.clear()
        self._mode_programs.clear()
        self._rmsnorm_zc_programs.clear()
        self._rmsnorm_1c_programs.clear()
        self._composite_programs.clear()
        self._res_rmsnorm_programs.clear()
        self._residual_program = None
        self._swiglu_program = None
        self._registered_handles.clear()
        self._closed = True
        if self._owns_backend:
            self._backend.close()


__all__ = [
    "PyPTOMlpNormRunner",
    "ResidentMlpWeights",
    "make_ffn_packed_gate_up_swiglu_kernel",
    "make_ffn_shared_input_swiglu_kernel",
    "make_ffn_swiglu_composite_kernel",
    "make_post_norm_ffn_kernel",
    "make_residual_add_kernel",
    "make_residual_add_rmsnorm_kernel",
    "make_rmsnorm_kernel",
    "make_swiglu_kernel",
    "pack_ffn_gate_up_weights",
]
