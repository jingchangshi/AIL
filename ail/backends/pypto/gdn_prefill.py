"""Ascend950 (A5) PyPTO Gated DeltaNet (GDN) prefill kernels and runner.

Implements the complete Qwen3.8 GDN prefill pipeline on Ascend950 without
manual FFTS cross-core events or A2/A3-only ``local_slot_num`` parameters:
  1. ``short_conv_prefill`` + ``qk_norm_gates``:
     - Reads/updates canonical ``conv_state [K - 1, qkv_width]`` in FP32
       (pre-convolution, pre-SiLU, oldest-first).
     - Applies causal depthwise conv1d + SiLU in FP32 and computes
       ``q = l2norm(q_conv, eps) * D_k^-0.5``, ``k = l2norm(k_conv, eps)``,
       ``beta = sigmoid(b_proj)``, ``g = -exp(A_log) * softplus(a_proj + dt_bias)``.
  2. ``delta_rule_prefill`` (6-stage chunked WY recurrence with ``CHUNK_TILE=128``):
     - ``chunk_cumsum`` -> ``scaled_dot_kkt`` -> ``solve_tril`` -> ``wy_fast``
       -> ``chunk_h`` -> ``chunk_o`` (A5-compatible explicit C2V ``cross_core_slot``
       + ``split_aiv`` + ``aiv_shard``/``aic_gather``, replacing ``chunk_o_pipe.py``).
     - Reads/updates canonical ``recurrent_state [H, D_k, D_v]`` in FP32
       (``[K, V]`` orientation matching ``ail.models.qwen3_8_gdn.state``).
     - Supports arbitrary ``seq_len >= 1`` (chunk-aligned and non-aligned) by
       internally zero-padding delta-rule inputs to ``t_pad = ceil(T / 128) * 128``
       without corrupting ``conv_state``, ``recurrent_state``, or ``out_o``.

FP16 IO Subpath Disclosure:
  Consistent with ``pypto-lib/models/qwen3_8_27b`` Cube/Vector kernels, the
  internal delta-rule stage boundaries narrow ``q``, ``k``, ``v``, ``A``,
  ``A_inv``, ``W``, ``U``, ``state`` snapshots, ``v_new``, ``vs16`` (in
  ``chunk_h``), and ``gate_scores`` (in ``chunk_o``) to ``FP16`` while keeping
  Cube matmul accumulation, ``g``, ``beta``, ``g_sum``, ``solve_tril`` internal
  inversion, ``conv_state``, and ``recurrent_state`` in ``FP32``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from weakref import WeakKeyDictionary, WeakValueDictionary

import pypto.language as pl
import torch

from ail.backends.pypto.backend import PyPTOBackend, _resolve_runtime_name
from ail.backends.pypto.dtypes import (
    A5_CUBE_FRACTAL_ALIGN,
    ail_dtype_to_pypto,
    normalize_dtype_name,
)
from ail.contracts.backend import BufferHandle, BufferSpec, CompiledProgramHandle, ExecutionResult, ProgramSpec
from ail.contracts.errors import CompilationError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig

CHUNK_TILE = 128
AIV_LANES = 2
LANE_ROWS = CHUNK_TILE // AIV_LANES
BLOCK_TILE = 16
ND_IN = BLOCK_TILE.bit_length() - 2
SOFTPLUS_LINEAR = 20.0
_COMPILED_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()

FP16_IO_BOUNDARIES: tuple[str, ...] = (
    "v_conv (short_conv -> wy_fast): FP32 -> FP16",
    "q_norm, k_norm (qk_norm -> scaled_dot_kkt/wy_fast/chunk_h/chunk_o): FP32 -> FP16",
    "a_out (scaled_dot_kkt -> solve_tril): FP32 -> FP16",
    "a_inv (solve_tril -> wy_fast): FP32 -> FP16",
    "w_out, u_out (wy_fast -> chunk_h): FP16",
    "state snapshots (chunk_h -> chunk_o): FP32 -> FP16",
    "v_new (chunk_h -> chunk_o): FP32 -> FP16",
    "vs16 (chunk_h K^T @ V_scaled): FP32 -> FP16",
    "gate_scores (chunk_o gated @ V_new): FP32 -> FP16",
)


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_gdn_a5_config(cfg: Qwen38GdnConfig) -> None:
    if not isinstance(cfg, Qwen38GdnConfig):
        raise TypeError(f"Expected Qwen38GdnConfig, got {type(cfg).__name__}")
    if cfg.linear_value_head_dim % (2 * A5_CUBE_FRACTAL_ALIGN) != 0:
        raise UnsupportedShapeError(
            f"A5 GDN prefill requires linear_value_head_dim % 32 == 0, got {cfg.linear_value_head_dim}"
        )
    if cfg.linear_key_head_dim % (2 * A5_CUBE_FRACTAL_ALIGN) != 0:
        raise UnsupportedShapeError(
            f"A5 GDN prefill requires linear_key_head_dim % 32 == 0, got {cfg.linear_key_head_dim}"
        )
    if cfg.linear_num_value_heads % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"A5 GDN prefill requires linear_num_value_heads % 16 == 0, got {cfg.linear_num_value_heads}"
        )
    if cfg.linear_conv_kernel_dim < 2:
        raise UnsupportedShapeError(
            f"linear_conv_kernel_dim must be >= 2, got {cfg.linear_conv_kernel_dim}"
        )
    if (
        isinstance(cfg.rms_norm_eps, bool)
        or not isinstance(cfg.rms_norm_eps, (int, float))
        or not math.isfinite(float(cfg.rms_norm_eps))
        or float(cfg.rms_norm_eps) <= 0.0
    ):
        raise UnsupportedShapeError(f"rms_norm_eps must be finite and > 0, got {cfg.rms_norm_eps!r}")


def _backend_runtime_name(backend: PyPTOBackend) -> str:
    target = getattr(backend, "target", None) or getattr(backend, "_target", None)
    target_rt: str | None = None
    if target is not None and hasattr(target, "runtime_kind"):
        target_rt = _resolve_runtime_name(str(target.runtime_kind))
    raw_rt = getattr(backend, "_runtime_name", None)
    runtime_name: str | None = None
    if isinstance(raw_rt, str) and raw_rt.strip():
        runtime_name = _resolve_runtime_name(raw_rt)
    if runtime_name is not None and target_rt is not None and runtime_name != target_rt:
        raise CompilationError(
            f"PyPTOBackend runtime mismatch: _runtime_name={runtime_name!r} "
            f"!= target.runtime_kind={target_rt!r}"
        )
    resolved = runtime_name or target_rt
    if resolved is None:
        raise CompilationError("Unable to determine PyPTOBackend runtime_kind")
    return resolved


def _padded_seq_len(seq_len: int) -> int:
    return ((seq_len + CHUNK_TILE - 1) // CHUNK_TILE) * CHUNK_TILE


def _validate_handle_shape_dtype(
    handle: BufferHandle,
    name: str,
    expected_shape: tuple[int, ...],
    allowed_dtypes: tuple[str, ...],
) -> str:
    if not isinstance(handle, BufferHandle):
        raise UnsupportedShapeError(f"{name} must be a BufferHandle, got {type(handle).__name__}")
    if tuple(handle.shape) != expected_shape:
        raise UnsupportedShapeError(
            f"{name} shape {tuple(handle.shape)} != expected {expected_shape}"
        )
    norm = normalize_dtype_name(handle.dtype)
    if norm not in allowed_dtypes:
        raise UnsupportedShapeError(
            f"{name} dtype {norm!r} not in supported dtypes {allowed_dtypes}"
        )
    return norm


def build_conv_norm_gate_program(
    cfg: Qwen38GdnConfig,
    seq_len: int,
    *,
    dynamic_valid_t: bool = False,
) -> Callable[..., object]:
    """Build A5 @pl.jit program for causal short_conv + conv_state update + qk_norm + gates."""
    _validate_gdn_a5_config(cfg)
    _validate_positive_int("seq_len", seq_len)

    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim
    key_width = cfg.key_width
    val_width = cfg.value_width
    qkv_width = cfg.qkv_width
    eps = float(cfg.rms_norm_eps)
    q_scale = float(dk**-0.5)

    t_pad = _padded_seq_len(seq_len)
    tok_tile = 16
    ch_tile = math.gcd(256, math.gcd(key_width, val_width))
    state_tile = math.gcd(2048, qkv_width)
    k_align = ((k_conv + 15) // 16) * 16

    rem_16 = seq_len % tok_tile
    full_16 = seq_len - rem_16
    n_tok_tiles = (seq_len + tok_tile - 1) // tok_tile
    n_pad_tiles = t_pad // tok_tile
    qk_rows = t_pad * hg
    norm_row_tile = math.gcd(64, qk_rows)
    norm_group = math.gcd(8, qk_rows // norm_row_tile)
    norm_rows_tile = norm_row_tile * norm_group
    nchunk = t_pad // CHUNK_TILE

    if dynamic_valid_t:

        @pl.jit
        def gdn_prefill_conv_norm_gate_dyn(
            qkv_raw: pl.Tensor[[seq_len, qkv_width], pl.BF16],
            a_proj: pl.Tensor[[seq_len, h], pl.BF16],
            b_proj: pl.Tensor[[seq_len, h], pl.BF16],
            conv1d_weight: pl.Tensor[[qkv_width, 1, k_conv], pl.BF16],
            a_log: pl.Tensor[[h], pl.BF16],
            dt_bias: pl.Tensor[[h], pl.BF16],
            conv_state: pl.InOut[pl.Tensor[[k_conv - 1, qkv_width], pl.FP32]],
            q_out: pl.Out[pl.Tensor[[t_pad, hg, dk], pl.FP16]],
            k_out: pl.Out[pl.Tensor[[t_pad, hg, dk], pl.FP16]],
            v_out: pl.Out[pl.Tensor[[t_pad, h, dv], pl.FP16]],
            beta_out: pl.Out[pl.Tensor[[h, t_pad], pl.FP32]],
            g_out: pl.Out[pl.Tensor[[t_pad, h], pl.FP32]],
            valid_t: pl.Scalar[pl.INT32],
        ) -> tuple[
            pl.Tensor[[t_pad, hg, dk], pl.FP16],
            pl.Tensor[[t_pad, hg, dk], pl.FP16],
            pl.Tensor[[t_pad, h, dv], pl.FP16],
            pl.Tensor[[h, t_pad], pl.FP32],
            pl.Tensor[[t_pad, h], pl.FP32],
        ]:
            qkv_pad = pl.create_tensor([t_pad + k_conv - 1, qkv_width], dtype=pl.FP32)
            q_conv = pl.create_tensor([t_pad, key_width], dtype=pl.FP32)
            k_conv_t = pl.create_tensor([t_pad, key_width], dtype=pl.FP32)
            v_flat = pl.reshape(v_out, [t_pad, val_width])
            w_2d = pl.reshape(conv1d_weight, [qkv_width, k_conv])

            for band in pl.spmd(qkv_width // state_tile, name_hint="build_qkv_pad"):
                c0 = band * state_tile
                qkv_pad[0 : k_conv - 1, c0 : c0 + state_tile] = conv_state[
                    0 : k_conv - 1, c0 : c0 + state_tile
                ]
                for r in pl.range(0, full_16, tok_tile):
                    qkv_pad[
                        k_conv - 1 + r : k_conv - 1 + r + tok_tile,
                        c0 : c0 + state_tile,
                    ] = pl.cast(
                        qkv_raw[r : r + tok_tile, c0 : c0 + state_tile],
                        target_type=pl.FP32,
                    )
                if rem_16 > 0:
                    tail = pl.slice(
                        qkv_raw,
                        [tok_tile, state_tile],
                        [full_16, c0],
                        valid_shape=[rem_16, state_tile],
                        pad_value=0,
                        clamp=True,
                    )
                    tail_fp32 = pl.fillpad(pl.cast(tail, target_type=pl.FP32), pad_value=0)
                    qkv_pad[
                        k_conv - 1 + full_16 : k_conv - 1 + full_16 + tok_tile,
                        c0 : c0 + state_tile,
                    ] = tail_fp32
                conv_state[0 : k_conv - 1, c0 : c0 + state_tile] = qkv_pad[
                    valid_t : valid_t + k_conv - 1, c0 : c0 + state_tile
                ]

            n_ch_blocks = qkv_width // ch_tile
            for blk in pl.spmd(n_pad_tiles * n_ch_blocks, name_hint="short_conv_prefill"):
                ti = blk // n_ch_blocks
                cb = blk % n_ch_blocks
                t0 = ti * tok_tile
                c0 = cb * ch_tile
                if ti < n_tok_tiles:
                    if t0 < valid_t:
                        w_pad = pl.cast(
                            pl.slice(
                                w_2d,
                                [ch_tile, k_align],
                                [c0, 0],
                                valid_shape=[ch_tile, k_conv],
                                pad_value=0,
                                clamp=True,
                            ),
                            target_type=pl.FP32,
                        )
                        w_t = pl.transpose(w_pad, 0, 1)
                        acc = pl.full([tok_tile, ch_tile], dtype=pl.FP32, value=0.0)
                        for j in pl.unroll(k_conv):
                            src = qkv_pad[t0 + j : t0 + j + tok_tile, c0 : c0 + ch_tile]
                            acc = pl.add(acc, pl.col_expand_mul(src, w_t[j : j + 1, :]))
                        den = pl.add(pl.exp(pl.neg(acc)), 1.0)
                        y_tile = pl.div(acc, den)
                        if t0 + tok_tile > valid_t:
                            t_eff = valid_t - t0
                            y_tile = pl.fillpad(
                                pl.set_validshape(y_tile, t_eff, ch_tile),
                                pad_value=0,
                            )
                    else:
                        y_tile = pl.full([tok_tile, ch_tile], dtype=pl.FP32, value=0.0)
                else:
                    y_tile = pl.full([tok_tile, ch_tile], dtype=pl.FP32, value=0.0)

                if c0 < key_width:
                    q_conv[t0 : t0 + tok_tile, c0 : c0 + ch_tile] = y_tile
                elif c0 < 2 * key_width:
                    k_conv_t[t0 : t0 + tok_tile, c0 - key_width : c0 - key_width + ch_tile] = y_tile
                else:
                    v_flat[t0 : t0 + tok_tile, c0 - 2 * key_width : c0 - 2 * key_width + ch_tile] = (
                        pl.cast(y_tile, target_type=pl.FP16, mode="rint")
                    )

            qo_rows = pl.reshape(q_out, [qk_rows, dk])
            ko_rows = pl.reshape(k_out, [qk_rows, dk])
            q_rows = pl.reshape(q_conv, [qk_rows, dk])
            k_rows = pl.reshape(k_conv_t, [qk_rows, dk])
            for blk in pl.spmd(qk_rows // norm_rows_tile, name_hint="qk_norm"):
                r00 = blk * norm_rows_tile
                for i in pl.pipeline(norm_group, stage=2):
                    r0 = r00 + i * norm_row_tile
                    qf = q_rows[r0 : r0 + norm_row_tile, :]
                    q_inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(qf, qf)), eps), high_precision=True)
                    q_normed = pl.mul(pl.row_expand_mul(qf, q_inv), q_scale)
                    qo_rows[r0 : r0 + norm_row_tile, :] = pl.cast(
                        q_normed, target_type=pl.FP16, mode="rint"
                    )

                    kf = k_rows[r0 : r0 + norm_row_tile, :]
                    k_inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(kf, kf)), eps), high_precision=True)
                    k_normed = pl.row_expand_mul(kf, k_inv)
                    ko_rows[r0 : r0 + norm_row_tile, :] = pl.cast(
                        k_normed, target_type=pl.FP16, mode="rint"
                    )

            for blk in pl.spmd(nchunk, name_hint="gate"):
                t0 = blk * CHUNK_TILE
                log_row = pl.cast(pl.reshape(a_log[:], [1, h]), target_type=pl.FP32)
                bias_row = pl.cast(pl.reshape(dt_bias[:], [1, h]), target_type=pl.FP32)
                decay_row = pl.neg(pl.exp(log_row))

                if t0 + CHUNK_TILE <= seq_len:
                    if t0 + CHUNK_TILE <= valid_t:
                        bf = pl.cast(b_proj[t0 : t0 + CHUNK_TILE, :], target_type=pl.FP32)
                        af = pl.cast(a_proj[t0 : t0 + CHUNK_TILE, :], target_type=pl.FP32)
                        beta_tile = pl.recip(pl.add(pl.exp(pl.neg(bf)), 1.0))
                        shifted = pl.col_expand_add(af, bias_row)
                        soft = pl.log(pl.add(pl.exp(pl.minimum(shifted, SOFTPLUS_LINEAR)), 1.0))
                        soft = pl.maximum(soft, shifted)
                        g_tile = pl.col_expand_mul(soft, decay_row)
                    elif t0 < valid_t:
                        valid_rows = valid_t - t0
                        bf = pl.cast(
                            pl.slice(
                                b_proj,
                                [CHUNK_TILE, h],
                                [t0, 0],
                                valid_shape=[valid_rows, h],
                                pad_value=0,
                                clamp=True,
                            ),
                            target_type=pl.FP32,
                        )
                        af = pl.cast(
                            pl.slice(
                                a_proj,
                                [CHUNK_TILE, h],
                                [t0, 0],
                                valid_shape=[valid_rows, h],
                                pad_value=0,
                                clamp=True,
                            ),
                            target_type=pl.FP32,
                        )
                        beta_raw = pl.recip(pl.add(pl.exp(pl.neg(bf)), 1.0))
                        beta_tile = pl.fillpad(
                            pl.set_validshape(beta_raw, valid_rows, h),
                            pad_value=0,
                        )
                        shifted = pl.col_expand_add(af, bias_row)
                        soft = pl.log(pl.add(pl.exp(pl.minimum(shifted, SOFTPLUS_LINEAR)), 1.0))
                        soft = pl.maximum(soft, shifted)
                        g_raw = pl.col_expand_mul(soft, decay_row)
                        g_tile = pl.fillpad(
                            pl.set_validshape(g_raw, valid_rows, h),
                            pad_value=0,
                        )
                    else:
                        beta_tile = pl.full([CHUNK_TILE, h], dtype=pl.FP32, value=0.0)
                        g_tile = pl.full([CHUNK_TILE, h], dtype=pl.FP32, value=0.0)
                elif t0 < valid_t:
                    valid_rows = pl.min(CHUNK_TILE, valid_t - t0)
                    bf = pl.cast(
                        pl.slice(
                            b_proj,
                            [CHUNK_TILE, h],
                            [t0, 0],
                            valid_shape=[valid_rows, h],
                            pad_value=0,
                            clamp=True,
                        ),
                        target_type=pl.FP32,
                    )
                    af = pl.cast(
                        pl.slice(
                            a_proj,
                            [CHUNK_TILE, h],
                            [t0, 0],
                            valid_shape=[valid_rows, h],
                            pad_value=0,
                            clamp=True,
                        ),
                        target_type=pl.FP32,
                    )
                    beta_raw = pl.recip(pl.add(pl.exp(pl.neg(bf)), 1.0))
                    beta_tile = pl.fillpad(
                        pl.set_validshape(beta_raw, valid_rows, h),
                        pad_value=0,
                    )
                    shifted = pl.col_expand_add(af, bias_row)
                    soft = pl.log(pl.add(pl.exp(pl.minimum(shifted, SOFTPLUS_LINEAR)), 1.0))
                    soft = pl.maximum(soft, shifted)
                    g_raw = pl.col_expand_mul(soft, decay_row)
                    g_tile = pl.fillpad(
                        pl.set_validshape(g_raw, valid_rows, h),
                        pad_value=0,
                    )
                else:
                    beta_tile = pl.full([CHUNK_TILE, h], dtype=pl.FP32, value=0.0)
                    g_tile = pl.full([CHUNK_TILE, h], dtype=pl.FP32, value=0.0)

                beta_out[:, t0 : t0 + CHUNK_TILE] = pl.transpose(beta_tile, 0, 1)
                g_out[t0 : t0 + CHUNK_TILE, :] = g_tile

            return q_out, k_out, v_out, beta_out, g_out

        return gdn_prefill_conv_norm_gate_dyn

    @pl.jit
    def gdn_prefill_conv_norm_gate(
        qkv_raw: pl.Tensor[[seq_len, qkv_width], pl.BF16],
        a_proj: pl.Tensor[[seq_len, h], pl.BF16],
        b_proj: pl.Tensor[[seq_len, h], pl.BF16],
        conv1d_weight: pl.Tensor[[qkv_width, 1, k_conv], pl.BF16],
        a_log: pl.Tensor[[h], pl.BF16],
        dt_bias: pl.Tensor[[h], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[k_conv - 1, qkv_width], pl.FP32]],
        q_out: pl.Out[pl.Tensor[[t_pad, hg, dk], pl.FP16]],
        k_out: pl.Out[pl.Tensor[[t_pad, hg, dk], pl.FP16]],
        v_out: pl.Out[pl.Tensor[[t_pad, h, dv], pl.FP16]],
        beta_out: pl.Out[pl.Tensor[[h, t_pad], pl.FP32]],
        g_out: pl.Out[pl.Tensor[[t_pad, h], pl.FP32]],
    ) -> tuple[
        pl.Tensor[[t_pad, hg, dk], pl.FP16],
        pl.Tensor[[t_pad, hg, dk], pl.FP16],
        pl.Tensor[[t_pad, h, dv], pl.FP16],
        pl.Tensor[[h, t_pad], pl.FP32],
        pl.Tensor[[t_pad, h], pl.FP32],
    ]:
        qkv_pad = pl.create_tensor([t_pad + k_conv - 1, qkv_width], dtype=pl.FP32)
        q_conv = pl.create_tensor([t_pad, key_width], dtype=pl.FP32)
        k_conv_t = pl.create_tensor([t_pad, key_width], dtype=pl.FP32)
        v_flat = pl.reshape(v_out, [t_pad, val_width])
        w_2d = pl.reshape(conv1d_weight, [qkv_width, k_conv])

        for band in pl.spmd(qkv_width // state_tile, name_hint="build_qkv_pad"):
            c0 = band * state_tile
            qkv_pad[0 : k_conv - 1, c0 : c0 + state_tile] = conv_state[
                0 : k_conv - 1, c0 : c0 + state_tile
            ]
            for r in pl.range(0, full_16, tok_tile):
                qkv_pad[
                    k_conv - 1 + r : k_conv - 1 + r + tok_tile,
                    c0 : c0 + state_tile,
                ] = pl.cast(
                    qkv_raw[r : r + tok_tile, c0 : c0 + state_tile],
                    target_type=pl.FP32,
                )
            if rem_16 > 0:
                tail = pl.slice(
                    qkv_raw,
                    [tok_tile, state_tile],
                    [full_16, c0],
                    valid_shape=[rem_16, state_tile],
                    pad_value=0,
                    clamp=True,
                )
                tail_fp32 = pl.fillpad(pl.cast(tail, target_type=pl.FP32), pad_value=0)
                qkv_pad[
                    k_conv - 1 + full_16 : k_conv - 1 + full_16 + tok_tile,
                    c0 : c0 + state_tile,
                ] = tail_fp32
            conv_state[0 : k_conv - 1, c0 : c0 + state_tile] = qkv_pad[
                seq_len : seq_len + k_conv - 1, c0 : c0 + state_tile
            ]

        n_ch_blocks = qkv_width // ch_tile
        for blk in pl.spmd(n_pad_tiles * n_ch_blocks, name_hint="short_conv_prefill"):
            ti = blk // n_ch_blocks
            cb = blk % n_ch_blocks
            t0 = ti * tok_tile
            c0 = cb * ch_tile
            if ti < n_tok_tiles:
                w_pad = pl.cast(
                    pl.slice(
                        w_2d,
                        [ch_tile, k_align],
                        [c0, 0],
                        valid_shape=[ch_tile, k_conv],
                        pad_value=0,
                        clamp=True,
                    ),
                    target_type=pl.FP32,
                )
                w_t = pl.transpose(w_pad, 0, 1)
                acc = pl.full([tok_tile, ch_tile], dtype=pl.FP32, value=0.0)
                for j in pl.unroll(k_conv):
                    src = qkv_pad[t0 + j : t0 + j + tok_tile, c0 : c0 + ch_tile]
                    acc = pl.add(acc, pl.col_expand_mul(src, w_t[j : j + 1, :]))
                den = pl.add(pl.exp(pl.neg(acc)), 1.0)
                y_tile = pl.div(acc, den)
                if rem_16 > 0 and ti == n_tok_tiles - 1:
                    y_tile = pl.fillpad(
                        pl.set_validshape(y_tile, rem_16, ch_tile),
                        pad_value=0,
                    )
            else:
                y_tile = pl.full([tok_tile, ch_tile], dtype=pl.FP32, value=0.0)

            if c0 < key_width:
                q_conv[t0 : t0 + tok_tile, c0 : c0 + ch_tile] = y_tile
            elif c0 < 2 * key_width:
                k_conv_t[t0 : t0 + tok_tile, c0 - key_width : c0 - key_width + ch_tile] = y_tile
            else:
                v_flat[t0 : t0 + tok_tile, c0 - 2 * key_width : c0 - 2 * key_width + ch_tile] = (
                    pl.cast(y_tile, target_type=pl.FP16, mode="rint")
                )

        qo_rows = pl.reshape(q_out, [qk_rows, dk])
        ko_rows = pl.reshape(k_out, [qk_rows, dk])
        q_rows = pl.reshape(q_conv, [qk_rows, dk])
        k_rows = pl.reshape(k_conv_t, [qk_rows, dk])
        for blk in pl.spmd(qk_rows // norm_rows_tile, name_hint="qk_norm"):
            r00 = blk * norm_rows_tile
            for i in pl.pipeline(norm_group, stage=2):
                r0 = r00 + i * norm_row_tile
                qf = q_rows[r0 : r0 + norm_row_tile, :]
                q_inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(qf, qf)), eps), high_precision=True)
                q_normed = pl.mul(pl.row_expand_mul(qf, q_inv), q_scale)
                qo_rows[r0 : r0 + norm_row_tile, :] = pl.cast(
                    q_normed, target_type=pl.FP16, mode="rint"
                )

                kf = k_rows[r0 : r0 + norm_row_tile, :]
                k_inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(kf, kf)), eps), high_precision=True)
                k_normed = pl.row_expand_mul(kf, k_inv)
                ko_rows[r0 : r0 + norm_row_tile, :] = pl.cast(
                    k_normed, target_type=pl.FP16, mode="rint"
                )

        for blk in pl.spmd(nchunk, name_hint="gate"):
            t0 = blk * CHUNK_TILE
            log_row = pl.cast(pl.reshape(a_log[:], [1, h]), target_type=pl.FP32)
            bias_row = pl.cast(pl.reshape(dt_bias[:], [1, h]), target_type=pl.FP32)
            decay_row = pl.neg(pl.exp(log_row))

            if t0 + CHUNK_TILE <= seq_len:
                bf = pl.cast(b_proj[t0 : t0 + CHUNK_TILE, :], target_type=pl.FP32)
                af = pl.cast(a_proj[t0 : t0 + CHUNK_TILE, :], target_type=pl.FP32)
                beta_tile = pl.recip(pl.add(pl.exp(pl.neg(bf)), 1.0))
                shifted = pl.col_expand_add(af, bias_row)
                soft = pl.log(pl.add(pl.exp(pl.minimum(shifted, SOFTPLUS_LINEAR)), 1.0))
                soft = pl.maximum(soft, shifted)
                g_tile = pl.col_expand_mul(soft, decay_row)
            else:
                valid_rows = seq_len - t0
                bf = pl.cast(
                    pl.slice(
                        b_proj,
                        [CHUNK_TILE, h],
                        [t0, 0],
                        valid_shape=[valid_rows, h],
                        pad_value=0,
                        clamp=True,
                    ),
                    target_type=pl.FP32,
                )
                af = pl.cast(
                    pl.slice(
                        a_proj,
                        [CHUNK_TILE, h],
                        [t0, 0],
                        valid_shape=[valid_rows, h],
                        pad_value=0,
                        clamp=True,
                    ),
                    target_type=pl.FP32,
                )
                beta_raw = pl.recip(pl.add(pl.exp(pl.neg(bf)), 1.0))
                beta_tile = pl.fillpad(
                    pl.set_validshape(beta_raw, valid_rows, h),
                    pad_value=0,
                )
                shifted = pl.col_expand_add(af, bias_row)
                soft = pl.log(pl.add(pl.exp(pl.minimum(shifted, SOFTPLUS_LINEAR)), 1.0))
                soft = pl.maximum(soft, shifted)
                g_raw = pl.col_expand_mul(soft, decay_row)
                g_tile = pl.fillpad(
                    pl.set_validshape(g_raw, valid_rows, h),
                    pad_value=0,
                )

            beta_out[:, t0 : t0 + CHUNK_TILE] = pl.transpose(beta_tile, 0, 1)
            g_out[t0 : t0 + CHUNK_TILE, :] = g_tile

        return q_out, k_out, v_out, beta_out, g_out

    return gdn_prefill_conv_norm_gate


def build_delta_rule_pack_program(
    cfg: Qwen38GdnConfig,
    seq_len: int,
    *,
    q_dtype: str = "bf16",
    k_dtype: str = "bf16",
    v_dtype: str = "bf16",
    beta_dtype: str = "fp32",
    g_dtype: str = "fp32",
) -> Callable[..., object]:
    """Build @pl.jit adapter packing unpadded ``[seq_len, ...]`` delta-rule inputs to ``t_pad``."""
    _validate_gdn_a5_config(cfg)
    _validate_positive_int("seq_len", seq_len)

    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    key_width = cfg.key_width
    val_width = cfg.value_width
    t_pad = _padded_seq_len(seq_len)
    nchunk = t_pad // CHUNK_TILE

    norm_q = normalize_dtype_name(q_dtype)
    norm_k = normalize_dtype_name(k_dtype)
    norm_v = normalize_dtype_name(v_dtype)
    norm_beta = normalize_dtype_name(beta_dtype)
    norm_g = normalize_dtype_name(g_dtype)

    pl_q = ail_dtype_to_pypto(norm_q)
    pl_k = ail_dtype_to_pypto(norm_k)
    pl_v = ail_dtype_to_pypto(norm_v)
    pl_beta = ail_dtype_to_pypto(norm_beta)
    pl_g = ail_dtype_to_pypto(norm_g)

    cast_q = norm_q != "fp16"
    cast_k = norm_k != "fp16"
    cast_v = norm_v != "fp16"
    cast_beta = norm_beta != "fp32"
    cast_g = norm_g != "fp32"

    q_ch_tile = math.gcd(256, key_width)
    v_ch_tile = math.gcd(256, val_width)

    @pl.jit
    def gdn_delta_rule_pack(
        q_in: pl.Tensor[[seq_len, hg, dk], pl_q],
        k_in: pl.Tensor[[seq_len, hg, dk], pl_k],
        v_in: pl.Tensor[[seq_len, h, dv], pl_v],
        beta_in: pl.Tensor[[seq_len, h], pl_beta],
        g_in: pl.Tensor[[seq_len, h], pl_g],
        q_pad: pl.Out[pl.Tensor[[t_pad, hg, dk], pl.FP16]],
        k_pad: pl.Out[pl.Tensor[[t_pad, hg, dk], pl.FP16]],
        v_pad: pl.Out[pl.Tensor[[t_pad, h, dv], pl.FP16]],
        beta_pad: pl.Out[pl.Tensor[[h, t_pad], pl.FP32]],
        g_pad: pl.Out[pl.Tensor[[t_pad, h], pl.FP32]],
    ) -> tuple[
        pl.Tensor[[t_pad, hg, dk], pl.FP16],
        pl.Tensor[[t_pad, hg, dk], pl.FP16],
        pl.Tensor[[t_pad, h, dv], pl.FP16],
        pl.Tensor[[h, t_pad], pl.FP32],
        pl.Tensor[[t_pad, h], pl.FP32],
    ]:
        q_in_flat = pl.reshape(q_in, [seq_len, key_width])
        k_in_flat = pl.reshape(k_in, [seq_len, key_width])
        v_in_flat = pl.reshape(v_in, [seq_len, val_width])
        q_out_flat = pl.reshape(q_pad, [t_pad, key_width])
        k_out_flat = pl.reshape(k_pad, [t_pad, key_width])
        v_out_flat = pl.reshape(v_pad, [t_pad, val_width])

        nq_cols = key_width // q_ch_tile
        for blk in pl.spmd(nchunk * nq_cols, name_hint="pack_qk"):
            c0_idx = blk // nq_cols
            col = (blk % nq_cols) * q_ch_tile
            t0 = c0_idx * CHUNK_TILE
            if t0 + CHUNK_TILE <= seq_len:
                q_raw_tile = q_in_flat[t0 : t0 + CHUNK_TILE, col : col + q_ch_tile]
                k_raw_tile = k_in_flat[t0 : t0 + CHUNK_TILE, col : col + q_ch_tile]
                if cast_q:
                    q_out_flat[t0 : t0 + CHUNK_TILE, col : col + q_ch_tile] = pl.cast(
                        q_raw_tile, target_type=pl.FP16, mode="rint"
                    )
                else:
                    q_out_flat[t0 : t0 + CHUNK_TILE, col : col + q_ch_tile] = q_raw_tile
                if cast_k:
                    k_out_flat[t0 : t0 + CHUNK_TILE, col : col + q_ch_tile] = pl.cast(
                        k_raw_tile, target_type=pl.FP16, mode="rint"
                    )
                else:
                    k_out_flat[t0 : t0 + CHUNK_TILE, col : col + q_ch_tile] = k_raw_tile
            else:
                valid_rows = seq_len - t0
                q_sl = pl.slice(
                    q_in_flat,
                    [CHUNK_TILE, q_ch_tile],
                    [t0, col],
                    valid_shape=[valid_rows, q_ch_tile],
                    pad_value=0,
                    clamp=True,
                )
                k_sl = pl.slice(
                    k_in_flat,
                    [CHUNK_TILE, q_ch_tile],
                    [t0, col],
                    valid_shape=[valid_rows, q_ch_tile],
                    pad_value=0,
                    clamp=True,
                )
                if cast_q:
                    q_c = pl.cast(q_sl, target_type=pl.FP16, mode="rint")
                else:
                    q_c = q_sl
                if cast_k:
                    k_c = pl.cast(k_sl, target_type=pl.FP16, mode="rint")
                else:
                    k_c = k_sl
                q_out_flat[t0 : t0 + CHUNK_TILE, col : col + q_ch_tile] = pl.fillpad(
                    q_c, pad_value=0
                )
                k_out_flat[t0 : t0 + CHUNK_TILE, col : col + q_ch_tile] = pl.fillpad(
                    k_c, pad_value=0
                )

        nv_cols = val_width // v_ch_tile
        for blk in pl.spmd(nchunk * nv_cols, name_hint="pack_v"):
            c0_idx = blk // nv_cols
            col = (blk % nv_cols) * v_ch_tile
            t0 = c0_idx * CHUNK_TILE
            if t0 + CHUNK_TILE <= seq_len:
                v_raw_tile = v_in_flat[t0 : t0 + CHUNK_TILE, col : col + v_ch_tile]
                if cast_v:
                    v_out_flat[t0 : t0 + CHUNK_TILE, col : col + v_ch_tile] = pl.cast(
                        v_raw_tile, target_type=pl.FP16, mode="rint"
                    )
                else:
                    v_out_flat[t0 : t0 + CHUNK_TILE, col : col + v_ch_tile] = v_raw_tile
            else:
                valid_rows = seq_len - t0
                v_sl = pl.slice(
                    v_in_flat,
                    [CHUNK_TILE, v_ch_tile],
                    [t0, col],
                    valid_shape=[valid_rows, v_ch_tile],
                    pad_value=0,
                    clamp=True,
                )
                if cast_v:
                    v_c = pl.cast(v_sl, target_type=pl.FP16, mode="rint")
                else:
                    v_c = v_sl
                v_out_flat[t0 : t0 + CHUNK_TILE, col : col + v_ch_tile] = pl.fillpad(
                    v_c, pad_value=0
                )

        for c0_idx in pl.spmd(nchunk, name_hint="pack_bg"):
            t0 = c0_idx * CHUNK_TILE
            if t0 + CHUNK_TILE <= seq_len:
                b_raw_tile = beta_in[t0 : t0 + CHUNK_TILE, :]
                g_raw_tile = g_in[t0 : t0 + CHUNK_TILE, :]
                if cast_beta:
                    b_tile_full = pl.cast(b_raw_tile, target_type=pl.FP32)
                else:
                    b_tile_full = b_raw_tile
                if cast_g:
                    g_tile_full = pl.cast(g_raw_tile, target_type=pl.FP32)
                else:
                    g_tile_full = g_raw_tile
                beta_pad[:, t0 : t0 + CHUNK_TILE] = pl.transpose(b_tile_full, 0, 1)
                g_pad[t0 : t0 + CHUNK_TILE, :] = g_tile_full
            else:
                valid_rows = seq_len - t0
                b_sl = pl.slice(
                    beta_in,
                    [CHUNK_TILE, h],
                    [t0, 0],
                    valid_shape=[valid_rows, h],
                    pad_value=0,
                    clamp=True,
                )
                g_sl = pl.slice(
                    g_in,
                    [CHUNK_TILE, h],
                    [t0, 0],
                    valid_shape=[valid_rows, h],
                    pad_value=0,
                    clamp=True,
                )
                if cast_beta:
                    b_c = pl.cast(b_sl, target_type=pl.FP32)
                else:
                    b_c = b_sl
                if cast_g:
                    g_c = pl.cast(g_sl, target_type=pl.FP32)
                else:
                    g_c = g_sl
                b_tile_pad = pl.fillpad(b_c, pad_value=0)
                g_tile_pad = pl.fillpad(g_c, pad_value=0)
                beta_pad[:, t0 : t0 + CHUNK_TILE] = pl.transpose(b_tile_pad, 0, 1)
                g_pad[t0 : t0 + CHUNK_TILE, :] = g_tile_pad

        return q_pad, k_pad, v_pad, beta_pad, g_pad

    return gdn_delta_rule_pack


def build_delta_rule_prefill_program(
    cfg: Qwen38GdnConfig,
    seq_len: int,
    *,
    out_dtype: str = "bf16",
    flat_out: bool = True,
) -> Callable[..., object]:
    """Build A5 @pl.jit program for 6-stage GDN chunked delta rule.

    Reuses ``chunk_h`` logic (canonical ``[H, D_k, D_v]`` FP32 ``InOut`` state)
    and replaces ``chunk_o_pipe.py`` with an A5-compatible ``chunk_o`` using
    ``pl.cross_core_slot(slot_num=1)``, ``pl.split_aiv``, ``pl.aiv_shard``, and
    ``pl.aic_gather`` without manual FFTS events.
    """
    _validate_gdn_a5_config(cfg)
    _validate_positive_int("seq_len", seq_len)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp16", "fp32"):
        raise UnsupportedShapeError(f"Unsupported out_dtype {out_dtype!r}")

    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    grp = cfg.head_groups
    key_width = cfg.key_width
    val_width = cfg.value_width
    a_width = h * CHUNK_TILE
    state_tile = dk // AIV_LANES

    t_pad = _padded_seq_len(seq_len)
    nchunk = t_pad // CHUNK_TILE
    cumsum_group = math.gcd(4, nchunk)
    dispatch_tokens = CHUNK_TILE * cumsum_group
    pl_out = ail_dtype_to_pypto(norm_out)
    is_fp32_out = norm_out == "fp32"
    out_shape = [seq_len, val_width] if flat_out else [seq_len, h, dv]

    @pl.jit.inline
    def _chunk_cumsum(
        g: pl.Tensor[[t_pad, h], pl.FP32],
        tril: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        g_sum: pl.Tensor[[h, t_pad], pl.FP32],
    ) -> pl.Tensor[[h, t_pad], pl.FP32]:
        for c0 in pl.spmd(t_pad // dispatch_tokens, name_hint="chunk_cumsum"):
            t0 = c0 * dispatch_tokens
            tl = tril[:, :]
            for c in pl.unroll(cumsum_group):
                s0 = t0 + c * CHUNK_TILE
                g_chunk = pl.matmul(
                    g[s0 : s0 + CHUNK_TILE, :],
                    tl,
                    a_trans=True,
                    b_trans=True,
                )
                g_sum[:, s0 : s0 + CHUNK_TILE] = g_chunk
        return g_sum

    @pl.jit.inline
    def _scaled_dot_kkt(
        k: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        beta: pl.Tensor[[h, t_pad], pl.FP32],
        g_sum: pl.Tensor[[h, t_pad], pl.FP32],
        mask_strict: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        a_out: pl.Tensor[[t_pad, h, CHUNK_TILE], pl.FP16],
    ) -> pl.Tensor[[t_pad, h, CHUNK_TILE], pl.FP16]:
        k_flat = pl.reshape(k, [t_pad, key_width])
        a_flat = pl.reshape(a_out, [t_pad, a_width])
        for c0 in pl.spmd(
            nchunk,
            name_hint="scaled_dot_kkt",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            t0 = c0 * CHUNK_TILE
            msk = mask_strict[:, :]
            for hh in pl.range(h):
                d0 = (hh // grp) * dk
                kc = k_flat[t0 : t0 + CHUNK_TILE, d0 : d0 + dk]
                scores = pl.matmul(kc, kc, b_trans=True)
                g_row = g_sum[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                for score_aiv in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = score_aiv * LANE_ROWS
                    g_col = pl.reshape(
                        g_sum[hh : hh + 1, t0 + r0 : t0 + r0 + LANE_ROWS],
                        [LANE_ROWS, 1],
                    )
                    beta_col = pl.reshape(
                        beta[hh : hh + 1, t0 + r0 : t0 + r0 + LANE_ROWS],
                        [LANE_ROWS, 1],
                    )
                    diff = pl.full([LANE_ROWS, CHUNK_TILE], dtype=pl.FP32, value=0.0)
                    diff = pl.row_expand_add(diff, g_col)
                    diff = pl.col_expand_sub(diff, g_row)
                    decay = pl.exp(pl.minimum(diff, 0.0))
                    gated = pl.mul(pl.aiv_shard(scores), decay)
                    gated = pl.row_expand_mul(gated, beta_col)
                    masked = pl.mul(gated, msk[r0 : r0 + LANE_ROWS, 0:CHUNK_TILE])
                    masked16 = pl.cast(masked, target_type=pl.FP16, mode="rint")
                    col = hh * CHUNK_TILE
                    a_flat[t0 + r0 : t0 + r0 + LANE_ROWS, col : col + CHUNK_TILE] = masked16
        return a_out

    @pl.jit.inline
    def _solve_tril(
        a_in: pl.Tensor[[t_pad, h, CHUNK_TILE], pl.FP16],
        eye: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        m_diag: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        t_out: pl.Tensor[[t_pad, h, CHUNK_TILE], pl.FP16],
    ) -> pl.Tensor[[t_pad, h, CHUNK_TILE], pl.FP16]:
        a_flat = pl.reshape(a_in, [t_pad, a_width])
        t_flat = pl.reshape(t_out, [t_pad, a_width])
        inverse = pl.create_tensor([t_pad, a_width], dtype=pl.FP32)
        for c0 in pl.spmd(nchunk, name_hint="solve_zero"):
            t0 = c0 * CHUNK_TILE
            for hh in pl.range(h):
                col = hh * CHUNK_TILE
                inverse[t0 : t0 + CHUNK_TILE, col : col + CHUNK_TILE] = pl.full(
                    [CHUNK_TILE, CHUNK_TILE], dtype=pl.FP32, value=0.0
                )
        for c0 in pl.spmd(
            nchunk,
            name_hint="solve_diag",
            optimizations=[pl.cross_core_slot(slot_num=32)],
        ):
            t0 = c0 * CHUNK_TILE
            for hh in pl.range(h):
                col = hh * CHUNK_TILE
                for b0 in pl.range(0, CHUNK_TILE, BLOCK_TILE):
                    ident32 = pl.cast(eye[:BLOCK_TILE, :BLOCK_TILE], target_type=pl.FP32)
                    row0 = t0 + b0
                    col0 = col + b0
                    block16 = a_flat[row0 : row0 + BLOCK_TILE, col0 : col0 + BLOCK_TILE]
                    dm16 = pl.mul(block16, m_diag[:BLOCK_TILE, :BLOCK_TILE])
                    dm = pl.cast(dm16, target_type=pl.FP32)
                    nd = pl.matmul(dm, ident32, out_dtype=pl.FP32)
                    xa = pl.matmul_acc(nd, ident32, ident32)
                    xc = pl.add(xa, 0.0)
                    yb = pl.matmul(dm, dm, out_dtype=pl.FP32)
                    yc = pl.add(yb, 0.0)
                    for _ in pl.unroll(ND_IN - 1):
                        xa = pl.matmul_acc(xa, xc, yc)
                        xc = pl.add(xa, 0.0)
                        yb = pl.matmul(yc, yc, out_dtype=pl.FP32)
                        yc = pl.add(yb, 0.0)
                    xd = pl.matmul_acc(xa, xc, yc)
                    inverse[row0 : row0 + BLOCK_TILE, col0 : col0 + BLOCK_TILE] = xd
        for distance in pl.unroll(1, CHUNK_TILE // BLOCK_TILE):
            for c0 in pl.spmd(
                nchunk,
                name_hint="solve_lower",
                optimizations=[pl.cross_core_slot(slot_num=4)],
            ):
                t0 = c0 * CHUNK_TILE
                for hh in pl.range(h):
                    col = hh * CHUNK_TILE
                    for jj in pl.range(CHUNK_TILE // BLOCK_TILE - distance):
                        ii = jj + distance
                        i0 = ii * BLOCK_TILE
                        j0 = jj * BLOCK_TILE
                        row0 = t0 + i0
                        diag_col = col + i0
                        target_col = col + j0
                        a_row_half = a_flat[row0 : row0 + BLOCK_TILE, col : col + CHUNK_TILE]
                        a_row = pl.cast(a_row_half, target_type=pl.FP32)
                        inv_col = inverse[
                            t0 : t0 + CHUNK_TILE, target_col : target_col + BLOCK_TILE
                        ]
                        accum = pl.matmul(a_row, inv_col, out_dtype=pl.FP32)
                        neg_sum = pl.mul(accum, -1.0)
                        inv_ii = inverse[row0 : row0 + BLOCK_TILE, diag_col : diag_col + BLOCK_TILE]
                        inv_ij = pl.matmul(inv_ii, neg_sum, out_dtype=pl.FP32)
                        inverse[row0 : row0 + BLOCK_TILE, target_col : target_col + BLOCK_TILE] = (
                            inv_ij
                        )
        for c0 in pl.spmd(nchunk, name_hint="solve_store"):
            t0 = c0 * CHUNK_TILE
            for hh in pl.range(h):
                col = hh * CHUNK_TILE
                inv32 = inverse[t0 : t0 + CHUNK_TILE, col : col + CHUNK_TILE]
                t_flat[t0 : t0 + CHUNK_TILE, col : col + CHUNK_TILE] = pl.cast(
                    inv32, target_type=pl.FP16, mode="rint"
                )
        return t_out

    @pl.jit.inline
    def _wy_fast(
        k: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        v: pl.Tensor[[t_pad, h, dv], pl.FP16],
        a_in: pl.Tensor[[t_pad, h, CHUNK_TILE], pl.FP16],
        beta: pl.Tensor[[h, t_pad], pl.FP32],
        g_sum: pl.Tensor[[h, t_pad], pl.FP32],
        w_out: pl.Tensor[[t_pad, h, dk], pl.FP16],
        u_out: pl.Tensor[[t_pad, h, dv], pl.FP16],
    ) -> tuple[pl.Tensor[[t_pad, h, dk], pl.FP16], pl.Tensor[[t_pad, h, dv], pl.FP16]]:
        k_flat = pl.reshape(k, [t_pad, key_width])
        v_flat = pl.reshape(v, [t_pad, val_width])
        a_flat = pl.reshape(a_in, [t_pad, a_width])
        w_flat = pl.reshape(w_out, [t_pad, h * dk])
        u_flat = pl.reshape(u_out, [t_pad, val_width])
        for c0 in pl.spmd(nchunk, name_hint="wy_fast"):
            t0 = c0 * CHUNK_TILE
            for hh in pl.range(h):
                col = hh * CHUNK_TILE
                a_chunk = a_flat[t0 : t0 + CHUNK_TILE, col : col + CHUNK_TILE]
                beta_row = beta[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                g_row = g_sum[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                beta16 = pl.cast(beta_row, target_type=pl.FP16, mode="rint")
                gate = pl.mul(pl.exp(g_row), beta_row)
                gate16 = pl.cast(gate, target_type=pl.FP16, mode="rint")
                a2 = pl.col_expand_mul(a_chunk, beta16)
                a1 = pl.col_expand_mul(a_chunk, gate16)
                dv0 = hh * dv
                dk0 = hh * dk
                dg0 = (hh // grp) * dk
                v_blk = v_flat[t0 : t0 + CHUNK_TILE, dv0 : dv0 + dv]
                k_blk = k_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + dk]
                u_flat[t0 : t0 + CHUNK_TILE, dv0 : dv0 + dv] = pl.matmul(a2, v_blk)
                w_flat[t0 : t0 + CHUNK_TILE, dk0 : dk0 + dk] = pl.matmul(a1, k_blk)
        return w_out, u_out

    @pl.jit.inline
    def _chunk_h(
        k: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        w: pl.Tensor[[t_pad, h, dk], pl.FP16],
        u: pl.Tensor[[t_pad, h, dv], pl.FP16],
        g_sum: pl.Tensor[[h, t_pad], pl.FP32],
        state: pl.Tensor[[nchunk * h * dk, dv], pl.FP16],
        v_new: pl.Tensor[[t_pad, h, dv], pl.FP16],
        recurrent_state: pl.Tensor[[h, dk, dv], pl.FP32],
    ) -> tuple[
        pl.Tensor[[nchunk * h * dk, dv], pl.FP16],
        pl.Tensor[[t_pad, h, dv], pl.FP16],
        pl.Tensor[[h, dk, dv], pl.FP32],
    ]:
        k_flat = pl.reshape(k, [t_pad, key_width])
        w_flat = pl.reshape(w, [t_pad, h * dk])
        u_flat = pl.reshape(u, [t_pad, val_width])
        v_flat = pl.reshape(v_new, [t_pad, val_width])
        rs_2d = pl.reshape(recurrent_state, [h * dk, dv])

        for hh in pl.spmd(
            h,
            name_hint="chunk_h",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.NONE):
                row_start = hh * dk + lane * state_tile
                s0 = rs_2d[row_start : row_start + state_tile, 0:dv]
            for c, (s_cur,) in pl.range(nchunk, init_values=(s0,)):
                t0 = c * CHUNK_TILE
                row = (c * h + hh) * dk
                dk0 = hh * dk
                dv0 = hh * dv
                dg0 = (hh // grp) * dk
                g_last = pl.read(g_sum, [hh, t0 + CHUNK_TILE - 1])

                for state_aiv in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    sr0 = state_aiv * state_tile
                    s16 = pl.cast(s_cur, target_type=pl.FP16, mode="rint")
                    state[row + sr0 : row + sr0 + state_tile, 0:dv] = s16
                    s16_full = pl.aic_gather(s16)
                wc = w_flat[t0 : t0 + CHUNK_TILE, dk0 : dk0 + dk]
                ws = pl.matmul(wc, s16_full, out_dtype=pl.FP32)

                for v_aiv in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = v_aiv * LANE_ROWS
                    g_lane = g_sum[hh : hh + 1, t0 + r0 : t0 + r0 + LANE_ROWS]
                    zero_row = pl.full([1, LANE_ROWS], dtype=pl.FP32, value=0.0)
                    neg_g = pl.sub(zero_row, g_lane)
                    coeff = pl.reshape(pl.exp(pl.add(neg_g, g_last)), [LANE_ROWS, 1])
                    uc = u_flat[t0 + r0 : t0 + r0 + LANE_ROWS, dv0 : dv0 + dv]
                    vc = pl.sub(pl.cast(uc, target_type=pl.FP32), pl.aiv_shard(ws))
                    vc16 = pl.cast(vc, target_type=pl.FP16, mode="rint")
                    v_flat[t0 + r0 : t0 + r0 + LANE_ROWS, dv0 : dv0 + dv] = vc16
                    vs = pl.row_expand_mul(vc, coeff)
                    vs16 = pl.cast(vs, target_type=pl.FP16, mode="rint")
                    vs16_full = pl.aic_gather(vs16)
                kc = k_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + dk]
                kv = pl.matmul(kc, vs16_full, a_trans=True, out_dtype=pl.FP32)

                for _ in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    zero_d = pl.full([1, state_tile], dtype=pl.FP32, value=0.0)
                    decay = pl.reshape(pl.exp(pl.add(zero_d, g_last)), [state_tile, 1])
                    s_next = pl.add(pl.row_expand_mul(s_cur, decay), pl.aiv_shard(kv))
                s_end, = pl.yield_(s_next)
            for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.NONE):
                row_start = hh * dk + lane * state_tile
                rs_2d[row_start : row_start + state_tile, 0:dv] = s_end
        return state, v_new, recurrent_state

    @pl.jit.inline
    def _chunk_o(
        q: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        k: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        v: pl.Tensor[[t_pad, h, dv], pl.FP16],
        state: pl.Tensor[[nchunk * h * dk, dv], pl.FP16],
        g_sum: pl.Tensor[[h, t_pad], pl.FP32],
        mask_causal: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        o_out: pl.Tensor[out_shape, pl_out],
    ) -> pl.Tensor[out_shape, pl_out]:
        q_flat = pl.reshape(q, [t_pad, key_width])
        k_flat = pl.reshape(k, [t_pad, key_width])
        v_flat = pl.reshape(v, [t_pad, val_width])
        o_flat = pl.reshape(o_out, [seq_len, val_width])
        inter_buf = pl.create_tensor([t_pad, val_width], dtype=pl.FP32)

        for c0 in pl.spmd(
            nchunk,
            name_hint="chunk_o_a5",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            t0 = c0 * CHUNK_TILE
            msk = mask_causal[:, :]
            for hh in pl.range(h):
                dg0 = (hh // grp) * dk
                dv0 = hh * dv
                s_row = (c0 * h + hh) * dk
                qc = q_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + dk]
                kc = k_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + dk]
                vc = v_flat[t0 : t0 + CHUNK_TILE, dv0 : dv0 + dv]
                s_blk = state[s_row : s_row + dk, 0:dv]

                # Compute inter = (qc @ s_blk) * exp(g) first so every C2V TPOP tile is
                # consumed by a PIPE_V op (row_expand_mul) before TFREE, avoiding direct
                # TPOP->TSTORE MTE3 races against the next TPUSH.
                qs = pl.matmul(qc, s_blk, out_dtype=pl.FP32)
                for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * LANE_ROWS
                    lane_t0 = t0 + r0
                    g_step = g_sum[hh : hh + 1, lane_t0 : lane_t0 + LANE_ROWS]
                    eg = pl.reshape(pl.exp(g_step), [LANE_ROWS, 1])
                    inter = pl.row_expand_mul(pl.aiv_shard(qs), eg)
                    inter_buf[t0 + r0 : t0 + r0 + LANE_ROWS, dv0 : dv0 + dv] = inter

                qk = pl.matmul(qc, kc, b_trans=True, out_dtype=pl.FP32)
                for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * LANE_ROWS
                    lane_t0 = t0 + r0
                    g_full = g_sum[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                    g_lane = g_sum[hh : hh + 1, lane_t0 : lane_t0 + LANE_ROWS]
                    g_col = pl.reshape(g_lane, [LANE_ROWS, 1])
                    zero = pl.full([LANE_ROWS, CHUNK_TILE], dtype=pl.FP32, value=0.0)
                    diff = pl.col_expand_sub(pl.row_expand_add(zero, g_col), g_full)
                    decay = pl.exp(pl.minimum(diff, 0.0))
                    gate = pl.mul(decay, msk[r0 : r0 + LANE_ROWS, 0:CHUNK_TILE])
                    gate_scores = pl.cast(
                        pl.mul(pl.aiv_shard(qk), gate), target_type=pl.FP16, mode="rint"
                    )
                    gated_full = pl.aic_gather(gate_scores)

                intra = pl.matmul(gated_full, vc, out_dtype=pl.FP32)
                for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * LANE_ROWS
                    lane_t0 = t0 + r0
                    inter_tile = inter_buf[t0 + r0 : t0 + r0 + LANE_ROWS, dv0 : dv0 + dv]
                    o_fp32 = pl.add(inter_tile, pl.aiv_shard(intra))
                    if is_fp32_out:
                        o_val = o_fp32
                    else:
                        o_val = pl.cast(o_fp32, target_type=pl_out, mode="rint")
                    if lane_t0 + LANE_ROWS <= seq_len:
                        o_flat[lane_t0 : lane_t0 + LANE_ROWS, dv0 : dv0 + dv] = o_val
                    elif lane_t0 < seq_len:
                        valid_rows = seq_len - lane_t0
                        o_valid = pl.set_validshape(o_val, valid_rows, dv)
                        o_flat = pl.assemble(o_flat, o_valid, [lane_t0, dv0])
        return o_out

    @pl.jit
    def gdn_delta_rule_prefill(
        q: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        k: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        v: pl.Tensor[[t_pad, h, dv], pl.FP16],
        beta: pl.Tensor[[h, t_pad], pl.FP32],
        g: pl.Tensor[[t_pad, h], pl.FP32],
        tril: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        mask_strict: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        eye: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        m_diag: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        recurrent_state: pl.InOut[pl.Tensor[[h, dk, dv], pl.FP32]],
        o_out: pl.Out[pl.Tensor[out_shape, pl_out]],
    ) -> tuple[pl.Tensor[out_shape, pl_out], pl.Tensor[[h, dk, dv], pl.FP32]]:
        g_sum = pl.create_tensor([h, t_pad], dtype=pl.FP32)
        _chunk_cumsum(g, tril, g_sum)
        a = pl.create_tensor([t_pad, h, CHUNK_TILE], dtype=pl.FP16)
        _scaled_dot_kkt(k, beta, g_sum, mask_strict, a)
        a_inv = pl.create_tensor([t_pad, h, CHUNK_TILE], dtype=pl.FP16)
        _solve_tril(a, eye, m_diag, a_inv)
        w = pl.create_tensor([t_pad, h, dk], dtype=pl.FP16)
        u = pl.create_tensor([t_pad, h, dv], dtype=pl.FP16)
        _wy_fast(k, v, a_inv, beta, g_sum, w, u)
        state = pl.create_tensor([nchunk * h * dk, dv], dtype=pl.FP16)
        v_new = pl.create_tensor([t_pad, h, dv], dtype=pl.FP16)
        _chunk_h(k, w, u, g_sum, state, v_new, recurrent_state)
        _chunk_o(q, k, v_new, state, g_sum, tril, o_out)
        return o_out, recurrent_state

    return gdn_delta_rule_prefill


@dataclass
class _DeltaScratch:
    q_pad: BufferHandle
    k_pad: BufferHandle
    v_pad: BufferHandle
    beta_pad: BufferHandle
    g_pad: BufferHandle


class PyPTOGdnPrefill:
    """Ascend950 (A5) GDN prefill runner over ``PyPTOBackend``."""

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38GdnConfig,
        *,
        runtime: str = "tensormap_and_ringbuffer",
        out_dtype: str = "bf16",
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        _validate_gdn_a5_config(config)

        if not isinstance(runtime, str):
            raise TypeError(f"runtime must be a str, got {type(runtime).__name__}")
        req_rt = _resolve_runtime_name(runtime)
        if req_rt != "tensormap_and_ringbuffer":
            raise CompilationError(
                f"PyPTOGdnPrefill supports runtime='tensormap_and_ringbuffer', got {runtime!r}"
            )
        backend_runtime = _backend_runtime_name(backend)
        if backend_runtime != req_rt:
            raise CompilationError(
                f"PyPTOGdnPrefill requires backend runtime {req_rt!r}, "
                f"got PyPTOBackend runtime {backend_runtime!r}"
            )

        norm_out = normalize_dtype_name(out_dtype)
        if norm_out not in ("bf16", "fp32"):
            raise UnsupportedShapeError(
                f"PyPTOGdnPrefill default out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}"
            )

        self._backend = backend
        self._config = config
        self._runtime = req_rt
        self._default_out_dtype = norm_out

        self._conv_programs: dict[int, CompiledProgramHandle] = {}
        self._conv_dyn_programs: dict[int, CompiledProgramHandle] = {}
        self._delta_programs: dict[tuple[int, str, bool], CompiledProgramHandle] = {}
        self._pack_programs: dict[
            tuple[int, str, str, str, str, str], CompiledProgramHandle
        ] = {}
        self._scratch_by_tpad: dict[int, _DeltaScratch] = {}
        self._constants: tuple[BufferHandle, BufferHandle, BufferHandle, BufferHandle] | None = None

    @property
    def config(self) -> Qwen38GdnConfig:
        return self._config

    @property
    def runtime(self) -> str:
        return self._runtime

    @property
    def out_dtype(self) -> str:
        return self._default_out_dtype

    def _ensure_constants(self) -> tuple[BufferHandle, BufferHandle, BufferHandle, BufferHandle]:
        if self._constants is not None and all(h.is_valid for h in self._constants):
            return self._constants

        tril_t = torch.tril(torch.ones((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32)).contiguous()
        rows = torch.arange(CHUNK_TILE)[:, None]
        cols = torch.arange(CHUNK_TILE)[None, :]
        mask_strict_t = (rows > cols).to(torch.float32).contiguous()
        eye_t = torch.eye(CHUNK_TILE, dtype=torch.float16).contiguous()
        blk_i = rows // BLOCK_TILE
        blk_j = cols // BLOCK_TILE
        m_diag_t = (-(blk_i == blk_j).to(torch.float16)).contiguous()

        b_tril = self._backend.alloc_buffer(
            BufferSpec(shape=(CHUNK_TILE, CHUNK_TILE), dtype="fp32", role="weight"),
            slot_id=0,
            init_data=tril_t,
        )
        b_mask = self._backend.alloc_buffer(
            BufferSpec(shape=(CHUNK_TILE, CHUNK_TILE), dtype="fp32", role="weight"),
            slot_id=0,
            init_data=mask_strict_t,
        )
        b_eye = self._backend.alloc_buffer(
            BufferSpec(shape=(CHUNK_TILE, CHUNK_TILE), dtype="fp16", role="weight"),
            slot_id=0,
            init_data=eye_t,
        )
        b_mdiag = self._backend.alloc_buffer(
            BufferSpec(shape=(CHUNK_TILE, CHUNK_TILE), dtype="fp16", role="weight"),
            slot_id=0,
            init_data=m_diag_t,
        )
        self._constants = (b_tril, b_mask, b_eye, b_mdiag)
        return self._constants

    def _ensure_scratch(self, t_pad: int) -> _DeltaScratch:
        cached = self._scratch_by_tpad.get(t_pad)
        if cached is not None and all(
            buf.is_valid
            for buf in (cached.q_pad, cached.k_pad, cached.v_pad, cached.beta_pad, cached.g_pad)
        ):
            return cached

        cfg = self._config
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        scratch = _DeltaScratch(
            q_pad=self._backend.alloc_buffer(
                BufferSpec(shape=(t_pad, hg, dk), dtype="fp16", role="io"), slot_id=0
            ),
            k_pad=self._backend.alloc_buffer(
                BufferSpec(shape=(t_pad, hg, dk), dtype="fp16", role="io"), slot_id=0
            ),
            v_pad=self._backend.alloc_buffer(
                BufferSpec(shape=(t_pad, h, dv), dtype="fp16", role="io"), slot_id=0
            ),
            beta_pad=self._backend.alloc_buffer(
                BufferSpec(shape=(h, t_pad), dtype="fp32", role="io"), slot_id=0
            ),
            g_pad=self._backend.alloc_buffer(
                BufferSpec(shape=(t_pad, h), dtype="fp32", role="io"), slot_id=0
            ),
        )
        self._scratch_by_tpad[t_pad] = scratch
        return scratch

    def _get_or_compile_program(
        self,
        spec: ProgramSpec,
        build_fn: Callable[[], Callable[..., object]],
        build_samples: Callable[[], tuple[object, ...]],
    ) -> CompiledProgramHandle:
        backend_cache = _COMPILED_PROGRAM_CACHE.get(self._backend)
        if backend_cache is None:
            backend_cache = WeakValueDictionary()
            _COMPILED_PROGRAM_CACHE[self._backend] = backend_cache
        cached = backend_cache.get(spec.program_id)
        if cached is not None:
            if cached.is_registered:
                return cached
            try:
                return self._backend.register(cached)
            except CompilationError as exc:
                if "Unknown compiled program" not in str(exc):
                    raise
        prog = self._backend.compile(spec, build_fn(), build_samples())
        handle = self._backend.register(prog)
        backend_cache[spec.program_id] = handle
        return handle

    def _ensure_conv_program(
        self,
        seq_len: int,
        *,
        dynamic_valid_t: bool = False,
    ) -> CompiledProgramHandle:
        cache = self._conv_dyn_programs if dynamic_valid_t else self._conv_programs
        cached = cache.get(seq_len)
        if cached is not None and cached.is_registered:
            return cached

        cfg = self._config
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        k_conv = cfg.linear_conv_kernel_dim
        qkv_width = cfg.qkv_width
        t_pad = _padded_seq_len(seq_len)
        eps_key = f"{float(cfg.rms_norm_eps):.17g}"
        eps_id = eps_key.replace("-", "m").replace("+", "p").replace(".", "d")

        if dynamic_valid_t:
            program_id = (
                f"p2_gdn_conv_norm_gate_dyn_t{seq_len}_h{h}_hg{hg}_d{dk}x{dv}"
                f"_k{k_conv}_eps{eps_id}_{self._runtime}"
            )
            extra_key: tuple[str, ...] = (
                f"t_pad={t_pad}",
                f"rms_norm_eps={eps_key}",
                "io_state=bf16_io_fp32_state",
                "dynamic_valid_t=1",
                f"runtime={self._runtime}",
            )
        else:
            program_id = (
                f"p1_gdn_conv_norm_gate_t{seq_len}_h{h}_hg{hg}_d{dk}x{dv}"
                f"_k{k_conv}_eps{eps_id}_{self._runtime}"
            )
            extra_key = (
                f"t_pad={t_pad}",
                f"rms_norm_eps={eps_key}",
                "io_state=bf16_io_fp32_state",
                f"runtime={self._runtime}",
            )

        spec = ProgramSpec(
            program_id=program_id,
            kernel_name="gdn_prefill_conv_norm_gate",
            dtype="bf16",
            shape_bucket=(seq_len, qkv_width, h, hg, dk, dv),
            extra_key=extra_key,
        )

        def _build_callable() -> Callable[..., object]:
            if dynamic_valid_t:
                return build_conv_norm_gate_program(cfg, seq_len, dynamic_valid_t=True)
            return build_conv_norm_gate_program(cfg, seq_len)

        def _build_samples() -> tuple[object, ...]:
            base: tuple[object, ...] = (
                torch.empty((seq_len, qkv_width), dtype=torch.bfloat16),
                torch.empty((seq_len, h), dtype=torch.bfloat16),
                torch.empty((seq_len, h), dtype=torch.bfloat16),
                torch.empty((qkv_width, 1, k_conv), dtype=torch.bfloat16),
                torch.empty((h,), dtype=torch.bfloat16),
                torch.empty((h,), dtype=torch.bfloat16),
                torch.empty((k_conv - 1, qkv_width), dtype=torch.float32),
                torch.empty((t_pad, hg, dk), dtype=torch.float16),
                torch.empty((t_pad, hg, dk), dtype=torch.float16),
                torch.empty((t_pad, h, dv), dtype=torch.float16),
                torch.empty((h, t_pad), dtype=torch.float32),
                torch.empty((t_pad, h), dtype=torch.float32),
            )
            return (*base, seq_len) if dynamic_valid_t else base

        handle = self._get_or_compile_program(spec, _build_callable, _build_samples)
        cache[seq_len] = handle
        return handle

    def _ensure_delta_program(
        self,
        seq_len: int,
        *,
        out_dtype: str,
        flat_out: bool,
    ) -> CompiledProgramHandle:
        key = (seq_len, out_dtype, flat_out)
        cached = self._delta_programs.get(key)
        if cached is not None and cached.is_registered:
            return cached

        cfg = self._config
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        val_width = cfg.value_width
        t_pad = _padded_seq_len(seq_len)
        out_torch = torch.bfloat16 if out_dtype == "bf16" else (
            torch.float16 if out_dtype == "fp16" else torch.float32
        )
        out_shape = (seq_len, val_width) if flat_out else (seq_len, h, dv)

        spec = ProgramSpec(
            program_id=(
                f"p1_gdn_delta_rule_t{seq_len}_out{out_dtype}_flat{int(flat_out)}"
                f"_h{h}_hg{hg}_d{dk}x{dv}_{self._runtime}"
            ),
            kernel_name="gdn_delta_rule_prefill",
            dtype=out_dtype,
            shape_bucket=(seq_len, h, hg, dk, dv),
            extra_key=(
                f"t_pad={t_pad}",
                f"flat_out={flat_out}",
                "io_state=fp16_io_fp32_state",
                f"runtime={self._runtime}",
            ),
        )
        handle = self._get_or_compile_program(
            spec,
            lambda: build_delta_rule_prefill_program(
                cfg, seq_len, out_dtype=out_dtype, flat_out=flat_out
            ),
            lambda: (
                torch.empty((t_pad, hg, dk), dtype=torch.float16),
                torch.empty((t_pad, hg, dk), dtype=torch.float16),
                torch.empty((t_pad, h, dv), dtype=torch.float16),
                torch.empty((h, t_pad), dtype=torch.float32),
                torch.empty((t_pad, h), dtype=torch.float32),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
                torch.empty((h, dk, dv), dtype=torch.float32),
                torch.empty(out_shape, dtype=out_torch),
            ),
        )
        self._delta_programs[key] = handle
        return handle

    def _ensure_pack_program(
        self,
        seq_len: int,
        *,
        q_dtype: str,
        k_dtype: str,
        v_dtype: str,
        beta_dtype: str,
        g_dtype: str,
    ) -> CompiledProgramHandle:
        key = (seq_len, q_dtype, k_dtype, v_dtype, beta_dtype, g_dtype)
        cached = self._pack_programs.get(key)
        if cached is not None and cached.is_registered:
            return cached

        cfg = self._config
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        t_pad = _padded_seq_len(seq_len)

        def _torch_dt(dt: str) -> torch.dtype:
            return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dt]

        spec = ProgramSpec(
            program_id=(
                f"p1_gdn_delta_pack_t{seq_len}_{q_dtype}_{k_dtype}_{v_dtype}"
                f"_{beta_dtype}_{g_dtype}_h{h}_hg{hg}_d{dk}x{dv}_{self._runtime}"
            ),
            kernel_name="gdn_delta_rule_pack",
            dtype=q_dtype,
            shape_bucket=(seq_len, h, hg, dk, dv),
            extra_key=(
                f"t_pad={t_pad}",
                f"pack={q_dtype}_{k_dtype}_{v_dtype}_{beta_dtype}_{g_dtype}_to_fp16_pad",
                f"runtime={self._runtime}",
            ),
        )
        handle = self._get_or_compile_program(
            spec,
            lambda: build_delta_rule_pack_program(
                cfg,
                seq_len,
                q_dtype=q_dtype,
                k_dtype=k_dtype,
                v_dtype=v_dtype,
                beta_dtype=beta_dtype,
                g_dtype=g_dtype,
            ),
            lambda: (
                torch.empty((seq_len, hg, dk), dtype=_torch_dt(q_dtype)),
                torch.empty((seq_len, hg, dk), dtype=_torch_dt(k_dtype)),
                torch.empty((seq_len, h, dv), dtype=_torch_dt(v_dtype)),
                torch.empty((seq_len, h), dtype=_torch_dt(beta_dtype)),
                torch.empty((seq_len, h), dtype=_torch_dt(g_dtype)),
                torch.empty((t_pad, hg, dk), dtype=torch.float16),
                torch.empty((t_pad, hg, dk), dtype=torch.float16),
                torch.empty((t_pad, h, dv), dtype=torch.float16),
                torch.empty((h, t_pad), dtype=torch.float32),
                torch.empty((t_pad, h), dtype=torch.float32),
            ),
        )
        self._pack_programs[key] = handle
        return handle

    def prepare(
        self,
        seq_len: int,
        *,
        out_dtype: str | None = None,
        dynamic_valid_t: bool = False,
    ) -> None:
        """Compile and register prefill programs and allocate constants/scratch for ``seq_len``."""
        _validate_positive_int("seq_len", seq_len)
        eff_out = self._default_out_dtype if out_dtype is None else normalize_dtype_name(out_dtype)
        if eff_out not in ("bf16", "fp32"):
            raise UnsupportedShapeError(f"Unsupported prefill out_dtype {eff_out!r}")
        t_pad = _padded_seq_len(seq_len)
        self._ensure_constants()
        self._ensure_scratch(t_pad)
        self._ensure_conv_program(seq_len, dynamic_valid_t=dynamic_valid_t)
        self._ensure_delta_program(seq_len, out_dtype=eff_out, flat_out=True)

    def run_prefill_core(
        self,
        *,
        qkv_raw: BufferHandle,
        a_proj: BufferHandle,
        b_proj: BufferHandle,
        conv1d_weight: BufferHandle,
        a_log: BufferHandle,
        dt_bias: BufferHandle,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        out_o: BufferHandle,
        seq_len: int,
        valid_t: int | None = None,
    ) -> ExecutionResult:
        """Execute full prefill core (`short_conv` + `qk_norm_gates` + `delta_rule`) on device.

        When ``valid_t`` is provided (``1 <= valid_t <= seq_len``), executes on fixed physical
        workspace ``seq_len`` (e.g. ``64``) while updating ``conv_state`` from
        ``qkv_pad[valid_t : valid_t + k_conv - 1]`` and zeroing padded rows ``[valid_t : t_pad)``
        so ``delta_rule_prefill`` performs an exact identity transform on ``recurrent_state``
        without recompiling.
        """
        _validate_positive_int("seq_len", seq_len)
        if valid_t is not None:
            _validate_positive_int("valid_t", valid_t)
            if valid_t > seq_len:
                raise UnsupportedShapeError(
                    f"valid_t ({valid_t}) exceeds physical seq_len ({seq_len})"
                )
        cfg = self._config
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        k_conv = cfg.linear_conv_kernel_dim
        qkv_width = cfg.qkv_width
        val_width = cfg.value_width

        _validate_handle_shape_dtype(qkv_raw, "qkv_raw", (seq_len, qkv_width), ("bf16",))
        _validate_handle_shape_dtype(a_proj, "a_proj", (seq_len, h), ("bf16",))
        _validate_handle_shape_dtype(b_proj, "b_proj", (seq_len, h), ("bf16",))
        _validate_handle_shape_dtype(conv1d_weight, "conv1d_weight", (qkv_width, 1, k_conv), ("bf16",))
        _validate_handle_shape_dtype(a_log, "a_log", (h,), ("bf16",))
        _validate_handle_shape_dtype(dt_bias, "dt_bias", (h,), ("bf16",))
        _validate_handle_shape_dtype(conv_state, "conv_state", (k_conv - 1, qkv_width), ("fp32",))
        _validate_handle_shape_dtype(recurrent_state, "recurrent_state", (h, dk, dv), ("fp32",))
        out_dtype = _validate_handle_shape_dtype(
            out_o, "out_o", (seq_len, val_width), ("bf16", "fp32")
        )

        t_pad = _padded_seq_len(seq_len)
        b_tril, b_mask, b_eye, b_mdiag = self._ensure_constants()
        scratch = self._ensure_scratch(t_pad)

        dyn_cached = self._conv_dyn_programs.get(seq_len)
        static_cached = self._conv_programs.get(seq_len)
        use_dynamic = valid_t is not None or (
            dyn_cached is not None
            and dyn_cached.is_registered
            and not (static_cached is not None and static_cached.is_registered)
        )
        eff_valid_t = seq_len if valid_t is None else valid_t
        conv_prog = self._ensure_conv_program(seq_len, dynamic_valid_t=use_dynamic)
        delta_prog = self._ensure_delta_program(seq_len, out_dtype=out_dtype, flat_out=True)

        conv_inputs: list[BufferHandle | int] = [
            qkv_raw,
            a_proj,
            b_proj,
            conv1d_weight,
            a_log,
            dt_bias,
            conv_state,
        ]
        if use_dynamic:
            conv_inputs.append(eff_valid_t)

        res_conv = self._backend.run(
            conv_prog,
            inputs=conv_inputs,
            outputs=[
                scratch.q_pad,
                scratch.k_pad,
                scratch.v_pad,
                scratch.beta_pad,
                scratch.g_pad,
            ],
        )
        res_delta = self._backend.run(
            delta_prog,
            inputs=[
                scratch.q_pad,
                scratch.k_pad,
                scratch.v_pad,
                scratch.beta_pad,
                scratch.g_pad,
                b_tril,
                b_mask,
                b_eye,
                b_mdiag,
                recurrent_state,
            ],
            outputs=[out_o],
        )
        return ExecutionResult(
            outputs={},
            host_time_ms=res_conv.host_time_ms + res_delta.host_time_ms,
            device_time_ms=None,
            copy_bytes_h2d=res_conv.copy_bytes_h2d + res_delta.copy_bytes_h2d,
            copy_bytes_d2h=res_conv.copy_bytes_d2h + res_delta.copy_bytes_d2h,
            metadata={
                "execution_path": res_delta.metadata.get("execution_path", ""),
                "seq_len": seq_len,
                "valid_t": eff_valid_t,
                "padded_seq_len": t_pad,
                "chunk_tile": CHUNK_TILE,
                "out_dtype": out_dtype,
                "fp16_io_subpath": True,
                "programs": (conv_prog.program_id, delta_prog.program_id),
            },
            profile=None,
        )

    def run_delta_rule_prefill(
        self,
        *,
        q: BufferHandle,
        k: BufferHandle,
        v: BufferHandle,
        beta: BufferHandle,
        g: BufferHandle,
        recurrent_state: BufferHandle,
        out_o: BufferHandle,
        seq_len: int,
    ) -> ExecutionResult:
        """Execute isolated post-conv GDN delta-rule prefill on device."""
        _validate_positive_int("seq_len", seq_len)
        cfg = self._config
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        val_width = cfg.value_width

        q_dtype = _validate_handle_shape_dtype(q, "q", (seq_len, hg, dk), ("fp16", "bf16", "fp32"))
        k_dtype = _validate_handle_shape_dtype(k, "k", (seq_len, hg, dk), ("fp16", "bf16", "fp32"))
        v_dtype = _validate_handle_shape_dtype(v, "v", (seq_len, h, dv), ("fp16", "bf16", "fp32"))
        beta_dtype = _validate_handle_shape_dtype(
            beta, "beta", (seq_len, h), ("fp32", "bf16", "fp16")
        )
        g_dtype = _validate_handle_shape_dtype(g, "g", (seq_len, h), ("fp32", "bf16", "fp16"))
        _validate_handle_shape_dtype(recurrent_state, "recurrent_state", (h, dk, dv), ("fp32",))

        if tuple(out_o.shape) == (seq_len, val_width):
            flat_out = True
        elif tuple(out_o.shape) == (seq_len, h, dv):
            flat_out = False
        else:
            raise UnsupportedShapeError(
                f"out_o shape {tuple(out_o.shape)} != {(seq_len, h, dv)} or {(seq_len, val_width)}"
            )
        out_dtype = _validate_handle_shape_dtype(
            out_o, "out_o", tuple(out_o.shape), ("bf16", "fp16", "fp32")
        )

        t_pad = _padded_seq_len(seq_len)
        b_tril, b_mask, b_eye, b_mdiag = self._ensure_constants()
        scratch = self._ensure_scratch(t_pad)
        pack_prog = self._ensure_pack_program(
            seq_len,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
            v_dtype=v_dtype,
            beta_dtype=beta_dtype,
            g_dtype=g_dtype,
        )
        delta_prog = self._ensure_delta_program(seq_len, out_dtype=out_dtype, flat_out=flat_out)

        res_pack = self._backend.run(
            pack_prog,
            inputs=[q, k, v, beta, g],
            outputs=[
                scratch.q_pad,
                scratch.k_pad,
                scratch.v_pad,
                scratch.beta_pad,
                scratch.g_pad,
            ],
        )
        res_delta = self._backend.run(
            delta_prog,
            inputs=[
                scratch.q_pad,
                scratch.k_pad,
                scratch.v_pad,
                scratch.beta_pad,
                scratch.g_pad,
                b_tril,
                b_mask,
                b_eye,
                b_mdiag,
                recurrent_state,
            ],
            outputs=[out_o],
        )
        return ExecutionResult(
            outputs={},
            host_time_ms=res_pack.host_time_ms + res_delta.host_time_ms,
            device_time_ms=None,
            copy_bytes_h2d=res_pack.copy_bytes_h2d + res_delta.copy_bytes_h2d,
            copy_bytes_d2h=res_pack.copy_bytes_d2h + res_delta.copy_bytes_d2h,
            metadata={
                "execution_path": res_delta.metadata.get("execution_path", ""),
                "seq_len": seq_len,
                "padded_seq_len": t_pad,
                "chunk_tile": CHUNK_TILE,
                "out_dtype": out_dtype,
                "fp16_io_subpath": True,
                "programs": (pack_prog.program_id, delta_prog.program_id),
            },
            profile=None,
        )


__all__ = [
    "CHUNK_TILE",
    "FP16_IO_BOUNDARIES",
    "PyPTOGdnPrefill",
    "build_conv_norm_gate_program",
    "build_delta_rule_pack_program",
    "build_delta_rule_prefill_program",
]
