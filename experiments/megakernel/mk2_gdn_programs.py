"""MK2-R2..R4: PyPTO programs for Decode GDN Block (`T=1`, Qwen3.8 Gated DeltaNet).

All five variants implement identical mathematical semantics matching
`ail/models/qwen3_8_gdn/golden.py` (`QWEN3_8_27B_GDN_CONFIG`, `T=1`):
- `standalone`: 9 separate `@pl.program`s (9 host launches, 9 coarse tasks)
- `normal_auto_coarse`: 1 program, AUTO scope, 9 coarse tasks
- `normal_auto_tiled`: 1 program, AUTO scope, 118 tile-level tasks (`pl.parallel` + `slice`/`assemble`)
- `manual_coarse`: 1 program, `pl.manual_scope()` + `pl.submit(..., deps=...)`, 9 coarse tasks
- `manual_fine`: 1 program, `pl.manual_scope()` + `pl.submit(..., deps=...)`, 118 tile-level tasks
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import pypto.language as pl
from pypto import ir
from pypto.backend import BackendType
from pypto.pypto_core import passes
from pypto.runtime import ExecutionMode

from experiments.megakernel.mk2_gdn_dag import (
    GDN_CONV_TILE_C,
    GDN_OUT_PROJ_TILE_N,
    GDN_PROJ_TILE_N,
    GDN_QKNORM_HEADS_PER_TASK,
    GDN_RMSNORM_HEADS_PER_TASK,
    MK2_VARIANT_NAMES,
    build_gdn_decode_dag,
)
from experiments.megakernel.programs import (
    RUNTIME_KIND_BY_NAME,
    RUNTIME_NAMES,
    _normalized_ptoas_env,
    resolve_runtime_kind,
)

# Frozen QWEN3_8_27B_GDN_CONFIG constants (module-level ints for PyPTO AST parser)
HS = 5120
QW = 10240
VW = 6144
KW = 2048
H_VAL = 48
H_KEY = 16
HEAD_GRP = 3
DK = 128
DV = 128
CONV_K = 4
CONV_STATE_R = 3
Q_SCALE = 0.08838834764831845  # 128 ** -0.5

TILE_N_PROJ = GDN_PROJ_TILE_N  # 512
TILE_C_CONV = GDN_CONV_TILE_C  # 512
TILE_N_OUT = GDN_OUT_PROJ_TILE_N  # 512
QK_HEAD_TILE = GDN_QKNORM_HEADS_PER_TASK  # 8
RMS_HEAD_TILE = GDN_RMSNORM_HEADS_PER_TASK  # 16
CUBE_TILE_N = 128
CUBE_TILE_K = 128
M_PAD = 16
DELTA_DK_SUB = 32
RMS_SPAN = RMS_HEAD_TILE * DV  # 2048
QK_SPAN = QK_HEAD_TILE * DK  # 1024


# ---------------------------------------------------------------------------
# Reusable coarse InCore kernels (shared between Standalone / AutoCoarse / ManualCoarse)
# ---------------------------------------------------------------------------


@pl.function(type=pl.FunctionType.InCore)
def gdn_in_proj_qkv_coarse(
    x: pl.Tensor[[1, HS], pl.BF16],
    w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
    qkv: pl.Out[pl.Tensor[[1, QW], pl.FP32]],
) -> pl.Tensor[[1, QW], pl.FP32]:
    for c0 in pl.range(0, QW, CUBE_TILE_N):
        acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, HS, CUBE_TILE_K):
            a_mat = pl.load(
                x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                target_memory=pl.MemorySpace.Mat, clamp=True,
            )
            b_mat = pl.load(
                w_qkv_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
            )
            acc = pl.matmul_acc(
                acc,
                pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                init_cond=(k0 == 0),
            )
        qkv = pl.store(pl.set_validshape(acc, 1, CUBE_TILE_N), [0, c0], qkv)
    return qkv


@pl.function(type=pl.FunctionType.InCore)
def gdn_in_proj_z_coarse(
    x: pl.Tensor[[1, HS], pl.BF16],
    w_z_t: pl.Tensor[[HS, VW], pl.BF16],
    z_out: pl.Out[pl.Tensor[[1, VW], pl.FP32]],
) -> pl.Tensor[[1, VW], pl.FP32]:
    for c0 in pl.range(0, VW, CUBE_TILE_N):
        acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, HS, CUBE_TILE_K):
            a_mat = pl.load(
                x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                target_memory=pl.MemorySpace.Mat, clamp=True,
            )
            b_mat = pl.load(
                w_z_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
            )
            acc = pl.matmul_acc(
                acc,
                pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                init_cond=(k0 == 0),
            )
        z_out = pl.store(pl.set_validshape(acc, 1, CUBE_TILE_N), [0, c0], z_out)
    return z_out


@pl.function(type=pl.FunctionType.InCore)
def gdn_in_proj_h_coarse(
    x: pl.Tensor[[1, HS], pl.BF16],
    w_h_t: pl.Tensor[[HS, H_VAL], pl.BF16],
    out_h: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
) -> pl.Tensor[[1, H_VAL], pl.FP32]:
    acc: pl.Tile[[M_PAD, H_VAL], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
        [M_PAD, H_VAL], pl.FP32, target_memory=pl.MemorySpace.Acc
    )
    for k0 in pl.range(0, HS, CUBE_TILE_K):
        a_mat = pl.load(
            x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
            target_memory=pl.MemorySpace.Mat, clamp=True,
        )
        b_mat = pl.load(w_h_t, [k0, 0], [CUBE_TILE_K, H_VAL], target_memory=pl.MemorySpace.Mat)
        acc = pl.matmul_acc(
            acc,
            pl.move(a_mat, target_memory=pl.MemorySpace.Left),
            pl.move(b_mat, target_memory=pl.MemorySpace.Right),
            init_cond=(k0 == 0),
        )
    out_h = pl.store(pl.set_validshape(acc, 1, H_VAL), [0, 0], out_h)
    return out_h


@pl.function(type=pl.FunctionType.InCore)
def gdn_short_conv_coarse(
    qkv: pl.Tensor[[1, QW], pl.FP32],
    conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
    conv_state: pl.InOut[pl.Tensor[[CONV_STATE_R, QW], pl.FP32]],
    qkv_conv: pl.Out[pl.Tensor[[1, QW], pl.FP32]],
) -> tuple[pl.Tensor[[CONV_STATE_R, QW], pl.FP32], pl.Tensor[[1, QW], pl.FP32]]:
    for c0 in pl.range(0, QW, TILE_C_CONV):
        s0 = pl.load(conv_state, [0, c0], [1, TILE_C_CONV])
        s1 = pl.load(conv_state, [1, c0], [1, TILE_C_CONV])
        s2 = pl.load(conv_state, [2, c0], [1, TILE_C_CONV])
        x0 = pl.load(qkv, [0, c0], [1, TILE_C_CONV])
        w0 = pl.cast(pl.load(conv_w, [0, c0], [1, TILE_C_CONV]), pl.FP32)
        w1 = pl.cast(pl.load(conv_w, [1, c0], [1, TILE_C_CONV]), pl.FP32)
        w2 = pl.cast(pl.load(conv_w, [2, c0], [1, TILE_C_CONV]), pl.FP32)
        w3 = pl.cast(pl.load(conv_w, [3, c0], [1, TILE_C_CONV]), pl.FP32)
        acc = pl.add(pl.add(pl.mul(s0, w0), pl.mul(s1, w1)), pl.add(pl.mul(s2, w2), pl.mul(x0, w3)))
        silu = pl.mul(acc, pl.recip(pl.add(pl.exp(pl.neg(acc)), 1.0), high_precision=True))
        qkv_conv = pl.store(silu, [0, c0], qkv_conv)
        conv_state = pl.store(s1, [0, c0], conv_state)
        conv_state = pl.store(s2, [1, c0], conv_state)
        conv_state = pl.store(x0, [2, c0], conv_state)
    return conv_state, qkv_conv


@pl.function(type=pl.FunctionType.InCore)
def gdn_qk_norm_and_gates_coarse(
    qkv_conv: pl.Tensor[[1, QW], pl.FP32],
    a_proj: pl.Tensor[[1, H_VAL], pl.FP32],
    b_proj: pl.Tensor[[1, H_VAL], pl.FP32],
    a_log: pl.Tensor[[1, H_VAL], pl.BF16],
    dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
    q_out: pl.Out[pl.Tensor[[H_KEY, DK], pl.FP32]],
    k_out: pl.Out[pl.Tensor[[H_KEY, DK], pl.FP32]],
    beta_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    decay_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
) -> tuple[
    pl.Tensor[[H_KEY, DK], pl.FP32],
    pl.Tensor[[H_KEY, DK], pl.FP32],
    pl.Tensor[[1, H_VAL], pl.FP32],
    pl.Tensor[[1, H_VAL], pl.FP32],
]:
    qt = pl.tile.reshape(pl.load(qkv_conv, [0, 0], [1, KW]), [H_KEY, DK])
    kt = pl.tile.reshape(pl.load(qkv_conv, [0, KW], [1, KW]), [H_KEY, DK])
    tmp_qk: pl.Tile[[H_KEY, DK], pl.FP32] = pl.tile.create([H_KEY, DK], pl.FP32)
    q_ss = pl.add(pl.row_sum(pl.mul(qt, qt), tmp_qk), 1e-6)
    k_ss = pl.add(pl.row_sum(pl.mul(kt, kt), tmp_qk), 1e-6)
    q_norm = pl.mul(pl.row_expand_mul(qt, pl.rsqrt(q_ss)), Q_SCALE)
    k_norm = pl.row_expand_mul(kt, pl.rsqrt(k_ss))
    q_out = pl.store(q_norm, [0, 0], q_out)
    k_out = pl.store(k_norm, [0, 0], k_out)

    ap = pl.load(a_proj, [0, 0], [1, H_VAL])
    bp = pl.load(b_proj, [0, 0], [1, H_VAL])
    al = pl.cast(pl.load(a_log, [0, 0], [1, H_VAL]), pl.FP32)
    db = pl.cast(pl.load(dt_bias, [0, 0], [1, H_VAL]), pl.FP32)
    zero48: pl.Tile[[1, H_VAL], pl.FP32] = pl.tile.full([1, H_VAL], pl.FP32, 0.0)
    beta = pl.recip(pl.add(pl.exp(pl.neg(bp)), 1.0), high_precision=True)
    u = pl.add(ap, db)
    sp = pl.add(pl.maximum(u, zero48), pl.log(pl.add(pl.exp(pl.neg(pl.abs(u))), 1.0), high_precision=True))
    g = pl.mul(pl.neg(pl.exp(al)), sp)
    decay = pl.exp(g)
    beta_out = pl.store(beta, [0, 0], beta_out)
    decay_out = pl.store(decay, [0, 0], decay_out)
    return q_out, k_out, beta_out, decay_out


@pl.function(type=pl.FunctionType.InCore)
def gdn_delta_rule_coarse(
    q_all: pl.Tensor[[H_KEY, DK], pl.FP32],
    k_all: pl.Tensor[[H_KEY, DK], pl.FP32],
    qkv_conv: pl.Tensor[[1, QW], pl.FP32],
    beta_all: pl.Tensor[[1, H_VAL], pl.FP32],
    decay_all: pl.Tensor[[1, H_VAL], pl.FP32],
    rec_state: pl.InOut[pl.Tensor[[VW, DV], pl.FP32]],
    o_all: pl.Out[pl.Tensor[[H_VAL, DV], pl.FP32]],
) -> tuple[pl.Tensor[[VW, DV], pl.FP32], pl.Tensor[[H_VAL, DV], pl.FP32]]:
    tmp_red: pl.Tile[[DV, DELTA_DK_SUB], pl.FP32] = pl.tile.create([DV, DELTA_DK_SUB], pl.FP32)
    ones_sub: pl.Tile[[DV, DELTA_DK_SUB], pl.FP32] = pl.tile.full([DV, DELTA_DK_SUB], pl.FP32, 1.0)
    ones_8_dv: pl.Tile[[8, DV], pl.FP32] = pl.tile.full([8, DV], pl.FP32, 0.125)
    tmp_dv_8: pl.Tile[[DV, 8], pl.FP32] = pl.tile.create([DV, 8], pl.FP32)

    for hh in pl.range(H_VAL):
        kh: pl.Scalar[pl.INDEX] = hh // HEAD_GRP
        row0: pl.Scalar[pl.INDEX] = hh * DK
        vcol0: pl.Scalar[pl.INDEX] = 2 * KW + hh * DV
        v_vec = pl.load(qkv_conv, [0, vcol0], [1, DV])
        decay_val: pl.Scalar[pl.FP32] = pl.read(decay_all, [0, hh])
        beta_val: pl.Scalar[pl.FP32] = pl.read(beta_all, [0, hh])

        v_pred_acc: pl.Tile[[1, DV], pl.FP32] = pl.tile.full([1, DV], pl.FP32, 0.0)
        for dk0 in pl.range(0, DK, DELTA_DK_SUB):
            k_sub = pl.load(k_all, [kh, dk0], [1, DELTA_DK_SUB])
            s_sub = pl.load(rec_state, [row0 + dk0, 0], [DELTA_DK_SUB, DV])
            s_sub_t = pl.transpose(pl.mul(s_sub, decay_val), 0, 1)
            vp_col = pl.row_sum(pl.col_expand_mul(s_sub_t, k_sub), tmp_red)
            v_pred_acc = pl.add(v_pred_acc, pl.tile.reshape(vp_col, [1, DV]))

        delta_row = pl.mul(pl.sub(v_vec, v_pred_acc), beta_val)
        delta_dv_8 = pl.transpose(pl.col_expand_mul(ones_8_dv, delta_row), 0, 1)
        delta_col = pl.row_sum(delta_dv_8, tmp_dv_8)

        o_acc: pl.Tile[[1, DV], pl.FP32] = pl.tile.full([1, DV], pl.FP32, 0.0)
        for dk0 in pl.range(0, DK, DELTA_DK_SUB):
            k_sub = pl.load(k_all, [kh, dk0], [1, DELTA_DK_SUB])
            q_sub = pl.load(q_all, [kh, dk0], [1, DELTA_DK_SUB])
            s_sub = pl.mul(pl.load(rec_state, [row0 + dk0, 0], [DELTA_DK_SUB, DV]), decay_val)
            upd_t = pl.row_expand_mul(pl.col_expand_mul(ones_sub, k_sub), delta_col)
            s_new = pl.add(s_sub, pl.transpose(upd_t, 0, 1))
            rec_state = pl.store(s_new, [row0 + dk0, 0], rec_state)
            o_col = pl.row_sum(pl.col_expand_mul(pl.transpose(s_new, 0, 1), q_sub), tmp_red)
            o_acc = pl.add(o_acc, pl.tile.reshape(o_col, [1, DV]))

        o_all = pl.store(o_acc, [hh, 0], o_all)
    return rec_state, o_all


@pl.function(type=pl.FunctionType.InCore)
def gdn_gated_rmsnorm_coarse(
    o_all: pl.Tensor[[H_VAL, DV], pl.FP32],
    z_all: pl.Tensor[[1, VW], pl.FP32],
    norm_w: pl.Tensor[[1, DV], pl.BF16],
    y_out: pl.Out[pl.Tensor[[1, VW], pl.BF16]],
) -> pl.Tensor[[1, VW], pl.BF16]:
    wt = pl.cast(pl.load(norm_w, [0, 0], [1, DV]), pl.FP32)
    tmp_o: pl.Tile[[RMS_HEAD_TILE, DV], pl.FP32] = pl.tile.create([RMS_HEAD_TILE, DV], pl.FP32)
    for h0 in pl.range(0, H_VAL, RMS_HEAD_TILE):
        col0: pl.Scalar[pl.INDEX] = h0 * DV
        ot = pl.load(o_all, [h0, 0], [RMS_HEAD_TILE, DV])
        zt = pl.tile.reshape(pl.load(z_all, [0, col0], [1, RMS_SPAN]), [RMS_HEAD_TILE, DV])
        var = pl.mul(pl.row_sum(pl.mul(ot, ot), tmp_o), 1.0 / 128.0)
        inv_rms = pl.rsqrt(pl.add(var, 1e-6))
        normed = pl.col_expand_mul(pl.row_expand_mul(ot, inv_rms), wt)
        silu_z = pl.mul(zt, pl.recip(pl.add(pl.exp(pl.neg(zt)), 1.0), high_precision=True))
        y_fp32 = pl.mul(normed, silu_z)
        y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
        y_out = pl.store(pl.tile.reshape(y_bf16, [1, RMS_SPAN]), [0, col0], y_out)
    return y_out


@pl.function(type=pl.FunctionType.InCore)
def gdn_out_proj_coarse(
    y_in: pl.Tensor[[1, VW], pl.BF16],
    w_out_t: pl.Tensor[[VW, HS], pl.BF16],
    out_t: pl.Out[pl.Tensor[[1, HS], pl.BF16]],
) -> pl.Tensor[[1, HS], pl.BF16]:
    for c0 in pl.range(0, HS, CUBE_TILE_N):
        acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, VW, CUBE_TILE_K):
            a_mat = pl.load(
                y_in, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                target_memory=pl.MemorySpace.Mat, clamp=True,
            )
            b_mat = pl.load(
                w_out_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
            )
            acc = pl.matmul_acc(
                acc,
                pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                init_cond=(k0 == 0),
            )
        out_bf16 = pl.cast(acc, pl.BF16, mode="rint")
        out_t = pl.store(pl.set_validshape(out_bf16, 1, CUBE_TILE_N), [0, c0], out_t)
    return out_t


# ---------------------------------------------------------------------------
# Reusable tiled InCore kernels (shared between AutoTiled & ManualFine)
# ---------------------------------------------------------------------------


@pl.function(type=pl.FunctionType.InCore)
def gdn_in_proj_qkv_tile(
    x: pl.Tensor[[1, HS], pl.BF16],
    w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
    qkv_tile: pl.Out[pl.Tensor[[1, TILE_N_PROJ], pl.FP32]],
    c0_base: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[1, TILE_N_PROJ], pl.FP32]:
    for c_sub in pl.range(0, TILE_N_PROJ, CUBE_TILE_N):
        c0: pl.Scalar[pl.INDEX] = c0_base + c_sub
        acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, HS, CUBE_TILE_K):
            a_mat = pl.load(
                x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                target_memory=pl.MemorySpace.Mat, clamp=True,
            )
            b_mat = pl.load(
                w_qkv_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
            )
            acc = pl.matmul_acc(
                acc,
                pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                init_cond=(k0 == 0),
            )
        qkv_tile = pl.store(pl.set_validshape(acc, 1, CUBE_TILE_N), [0, c_sub], qkv_tile)
    return qkv_tile


@pl.function(type=pl.FunctionType.InCore)
def gdn_in_proj_z_tile(
    x: pl.Tensor[[1, HS], pl.BF16],
    w_z_t: pl.Tensor[[HS, VW], pl.BF16],
    z_tile: pl.Out[pl.Tensor[[1, TILE_N_PROJ], pl.FP32]],
    c0_base: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[1, TILE_N_PROJ], pl.FP32]:
    for c_sub in pl.range(0, TILE_N_PROJ, CUBE_TILE_N):
        c0: pl.Scalar[pl.INDEX] = c0_base + c_sub
        acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, HS, CUBE_TILE_K):
            a_mat = pl.load(
                x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                target_memory=pl.MemorySpace.Mat, clamp=True,
            )
            b_mat = pl.load(
                w_z_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
            )
            acc = pl.matmul_acc(
                acc,
                pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                init_cond=(k0 == 0),
            )
        z_tile = pl.store(pl.set_validshape(acc, 1, CUBE_TILE_N), [0, c_sub], z_tile)
    return z_tile


@pl.function(type=pl.FunctionType.InCore)
def gdn_short_conv_tile(
    qkv_tile: pl.Tensor[[1, TILE_C_CONV], pl.FP32],
    conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
    cs_r0: pl.InOut[pl.Tensor[[1, TILE_C_CONV], pl.FP32]],
    cs_r1: pl.InOut[pl.Tensor[[1, TILE_C_CONV], pl.FP32]],
    cs_r2: pl.InOut[pl.Tensor[[1, TILE_C_CONV], pl.FP32]],
    qkv_conv_tile: pl.Out[pl.Tensor[[1, TILE_C_CONV], pl.FP32]],
    c0: pl.Scalar[pl.INDEX],
) -> tuple[
    pl.Tensor[[1, TILE_C_CONV], pl.FP32],
    pl.Tensor[[1, TILE_C_CONV], pl.FP32],
    pl.Tensor[[1, TILE_C_CONV], pl.FP32],
    pl.Tensor[[1, TILE_C_CONV], pl.FP32],
]:
    s0 = pl.load(cs_r0, [0, 0], [1, TILE_C_CONV])
    s1 = pl.load(cs_r1, [0, 0], [1, TILE_C_CONV])
    s2 = pl.load(cs_r2, [0, 0], [1, TILE_C_CONV])
    x0 = pl.load(qkv_tile, [0, 0], [1, TILE_C_CONV])
    w0 = pl.cast(pl.load(conv_w, [0, c0], [1, TILE_C_CONV]), pl.FP32)
    w1 = pl.cast(pl.load(conv_w, [1, c0], [1, TILE_C_CONV]), pl.FP32)
    w2 = pl.cast(pl.load(conv_w, [2, c0], [1, TILE_C_CONV]), pl.FP32)
    w3 = pl.cast(pl.load(conv_w, [3, c0], [1, TILE_C_CONV]), pl.FP32)
    acc = pl.add(pl.add(pl.mul(s0, w0), pl.mul(s1, w1)), pl.add(pl.mul(s2, w2), pl.mul(x0, w3)))
    silu = pl.mul(acc, pl.recip(pl.add(pl.exp(pl.neg(acc)), 1.0), high_precision=True))
    qkv_conv_tile = pl.store(silu, [0, 0], qkv_conv_tile)
    cs_r0 = pl.store(s1, [0, 0], cs_r0)
    cs_r1 = pl.store(s2, [0, 0], cs_r1)
    cs_r2 = pl.store(x0, [0, 0], cs_r2)
    return cs_r0, cs_r1, cs_r2, qkv_conv_tile


@pl.function(type=pl.FunctionType.InCore)
def gdn_qk_norm_tile(
    q_src: pl.Tensor[[1, QK_SPAN], pl.FP32],
    k_src: pl.Tensor[[1, QK_SPAN], pl.FP32],
    q_tile: pl.Out[pl.Tensor[[QK_HEAD_TILE, DK], pl.FP32]],
    k_tile: pl.Out[pl.Tensor[[QK_HEAD_TILE, DK], pl.FP32]],
) -> tuple[pl.Tensor[[QK_HEAD_TILE, DK], pl.FP32], pl.Tensor[[QK_HEAD_TILE, DK], pl.FP32]]:
    qt = pl.tile.reshape(pl.load(q_src, [0, 0], [1, QK_SPAN]), [QK_HEAD_TILE, DK])
    kt = pl.tile.reshape(pl.load(k_src, [0, 0], [1, QK_SPAN]), [QK_HEAD_TILE, DK])
    tmp_qk: pl.Tile[[QK_HEAD_TILE, DK], pl.FP32] = pl.tile.create([QK_HEAD_TILE, DK], pl.FP32)
    q_ss = pl.add(pl.row_sum(pl.mul(qt, qt), tmp_qk), 1e-6)
    k_ss = pl.add(pl.row_sum(pl.mul(kt, kt), tmp_qk), 1e-6)
    q_norm = pl.mul(pl.row_expand_mul(qt, pl.rsqrt(q_ss)), Q_SCALE)
    k_norm = pl.row_expand_mul(kt, pl.rsqrt(k_ss))
    q_tile = pl.store(q_norm, [0, 0], q_tile)
    k_tile = pl.store(k_norm, [0, 0], k_tile)
    return q_tile, k_tile


@pl.function(type=pl.FunctionType.InCore)
def gdn_gates_task(
    a_proj: pl.Tensor[[1, H_VAL], pl.FP32],
    b_proj: pl.Tensor[[1, H_VAL], pl.FP32],
    a_log: pl.Tensor[[1, H_VAL], pl.BF16],
    dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
    beta_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    decay_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
) -> tuple[pl.Tensor[[1, H_VAL], pl.FP32], pl.Tensor[[1, H_VAL], pl.FP32]]:
    ap = pl.load(a_proj, [0, 0], [1, H_VAL])
    bp = pl.load(b_proj, [0, 0], [1, H_VAL])
    al = pl.cast(pl.load(a_log, [0, 0], [1, H_VAL]), pl.FP32)
    db = pl.cast(pl.load(dt_bias, [0, 0], [1, H_VAL]), pl.FP32)
    zero48: pl.Tile[[1, H_VAL], pl.FP32] = pl.tile.full([1, H_VAL], pl.FP32, 0.0)
    beta = pl.recip(pl.add(pl.exp(pl.neg(bp)), 1.0), high_precision=True)
    u = pl.add(ap, db)
    sp = pl.add(pl.maximum(u, zero48), pl.log(pl.add(pl.exp(pl.neg(pl.abs(u))), 1.0), high_precision=True))
    g = pl.mul(pl.neg(pl.exp(al)), sp)
    decay = pl.exp(g)
    beta_out = pl.store(beta, [0, 0], beta_out)
    decay_out = pl.store(decay, [0, 0], decay_out)
    return beta_out, decay_out


@pl.function(type=pl.FunctionType.InCore)
def gdn_delta_rule_head_tile(
    q_row_t: pl.Tensor[[1, DK], pl.FP32],
    k_row_t: pl.Tensor[[1, DK], pl.FP32],
    v_row_t: pl.Tensor[[1, DV], pl.FP32],
    beta_all: pl.Tensor[[1, H_VAL], pl.FP32],
    decay_all: pl.Tensor[[1, H_VAL], pl.FP32],
    rec_head_state: pl.InOut[pl.Tensor[[DK, DV], pl.FP32]],
    o_head_tile: pl.Out[pl.Tensor[[1, DV], pl.FP32]],
    hh: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor[[DK, DV], pl.FP32], pl.Tensor[[1, DV], pl.FP32]]:
    v_vec = pl.load(v_row_t, [0, 0], [1, DV])
    decay_val: pl.Scalar[pl.FP32] = pl.read(decay_all, [0, hh])
    beta_val: pl.Scalar[pl.FP32] = pl.read(beta_all, [0, hh])

    tmp_red: pl.Tile[[DV, DELTA_DK_SUB], pl.FP32] = pl.tile.create([DV, DELTA_DK_SUB], pl.FP32)
    v_pred_acc: pl.Tile[[1, DV], pl.FP32] = pl.tile.full([1, DV], pl.FP32, 0.0)
    for dk0 in pl.range(0, DK, DELTA_DK_SUB):
        k_sub = pl.load(k_row_t, [0, dk0], [1, DELTA_DK_SUB])
        s_sub = pl.load(rec_head_state, [dk0, 0], [DELTA_DK_SUB, DV])
        s_sub_t = pl.transpose(pl.mul(s_sub, decay_val), 0, 1)
        vp_col = pl.row_sum(pl.col_expand_mul(s_sub_t, k_sub), tmp_red)
        v_pred_acc = pl.add(v_pred_acc, pl.tile.reshape(vp_col, [1, DV]))

    delta_row = pl.mul(pl.sub(v_vec, v_pred_acc), beta_val)
    ones_8_dv: pl.Tile[[8, DV], pl.FP32] = pl.tile.full([8, DV], pl.FP32, 0.125)
    tmp_dv_8: pl.Tile[[DV, 8], pl.FP32] = pl.tile.create([DV, 8], pl.FP32)
    delta_col = pl.row_sum(pl.transpose(pl.col_expand_mul(ones_8_dv, delta_row), 0, 1), tmp_dv_8)

    ones_sub: pl.Tile[[DV, DELTA_DK_SUB], pl.FP32] = pl.tile.full([DV, DELTA_DK_SUB], pl.FP32, 1.0)
    o_acc: pl.Tile[[1, DV], pl.FP32] = pl.tile.full([1, DV], pl.FP32, 0.0)
    for dk0 in pl.range(0, DK, DELTA_DK_SUB):
        k_sub = pl.load(k_row_t, [0, dk0], [1, DELTA_DK_SUB])
        q_sub = pl.load(q_row_t, [0, dk0], [1, DELTA_DK_SUB])
        s_sub = pl.mul(pl.load(rec_head_state, [dk0, 0], [DELTA_DK_SUB, DV]), decay_val)
        upd_t = pl.row_expand_mul(pl.col_expand_mul(ones_sub, k_sub), delta_col)
        s_new = pl.add(s_sub, pl.transpose(upd_t, 0, 1))
        rec_head_state = pl.store(s_new, [dk0, 0], rec_head_state)
        o_col = pl.row_sum(pl.col_expand_mul(pl.transpose(s_new, 0, 1), q_sub), tmp_red)
        o_acc = pl.add(o_acc, pl.tile.reshape(o_col, [1, DV]))

    o_head_tile = pl.store(o_acc, [0, 0], o_head_tile)
    return rec_head_state, o_head_tile


@pl.function(type=pl.FunctionType.InCore)
def gdn_gated_rmsnorm_tile(
    o_tile: pl.Tensor[[RMS_HEAD_TILE, DV], pl.FP32],
    z_tile: pl.Tensor[[1, RMS_SPAN], pl.FP32],
    norm_w: pl.Tensor[[1, DV], pl.BF16],
    y_tile: pl.Out[pl.Tensor[[1, RMS_SPAN], pl.BF16]],
) -> pl.Tensor[[1, RMS_SPAN], pl.BF16]:
    wt = pl.cast(pl.load(norm_w, [0, 0], [1, DV]), pl.FP32)
    tmp_o: pl.Tile[[RMS_HEAD_TILE, DV], pl.FP32] = pl.tile.create([RMS_HEAD_TILE, DV], pl.FP32)
    ot = pl.load(o_tile, [0, 0], [RMS_HEAD_TILE, DV])
    zt = pl.tile.reshape(pl.load(z_tile, [0, 0], [1, RMS_SPAN]), [RMS_HEAD_TILE, DV])
    var = pl.mul(pl.row_sum(pl.mul(ot, ot), tmp_o), 1.0 / 128.0)
    inv_rms = pl.rsqrt(pl.add(var, 1e-6))
    normed = pl.col_expand_mul(pl.row_expand_mul(ot, inv_rms), wt)
    silu_z = pl.mul(zt, pl.recip(pl.add(pl.exp(pl.neg(zt)), 1.0), high_precision=True))
    y_fp32 = pl.mul(normed, silu_z)
    y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
    y_tile = pl.store(pl.tile.reshape(y_bf16, [1, RMS_SPAN]), [0, 0], y_tile)
    return y_tile


@pl.function(type=pl.FunctionType.InCore)
def gdn_out_proj_tile(
    y_in: pl.Tensor[[1, VW], pl.BF16],
    w_out_t: pl.Tensor[[VW, HS], pl.BF16],
    out_tile: pl.Out[pl.Tensor[[1, TILE_N_OUT], pl.BF16]],
    c0_base: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[1, TILE_N_OUT], pl.BF16]:
    acc: pl.Tile[[M_PAD, TILE_N_OUT], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
        [M_PAD, TILE_N_OUT], pl.FP32, target_memory=pl.MemorySpace.Acc
    )
    for k0 in pl.range(0, VW, CUBE_TILE_K):
        a_mat = pl.load(
            y_in, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
            target_memory=pl.MemorySpace.Mat, clamp=True,
        )
        b_mat = pl.load(
            w_out_t, [k0, c0_base], [CUBE_TILE_K, TILE_N_OUT], target_memory=pl.MemorySpace.Mat
        )
        acc = pl.matmul_acc(acc, a_mat, b_mat, init_cond=(k0 == 0))
    out_bf16 = pl.cast(acc, pl.BF16, mode="rint")
    return pl.store(pl.set_validshape(out_bf16, 1, TILE_N_OUT), [0, 0], out_tile)


# ---------------------------------------------------------------------------
# Variant A: 9 standalone PyPTO Programs (9 host launches)
# ---------------------------------------------------------------------------


@pl.program
class StandaloneGdnInProjQkvProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
        qkv: pl.Out[pl.Tensor[[1, QW], pl.FP32]],
    ) -> pl.Tensor[[1, QW], pl.FP32]:
        return gdn_in_proj_qkv_coarse(x, w_qkv_t, qkv)


@pl.program
class StandaloneGdnInProjZProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_z_t: pl.Tensor[[HS, VW], pl.BF16],
        z_out: pl.Out[pl.Tensor[[1, VW], pl.FP32]],
    ) -> pl.Tensor[[1, VW], pl.FP32]:
        return gdn_in_proj_z_coarse(x, w_z_t, z_out)


@pl.program
class StandaloneGdnInProjAProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_a_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        a_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    ) -> pl.Tensor[[1, H_VAL], pl.FP32]:
        return gdn_in_proj_h_coarse(x, w_a_t, a_out)


@pl.program
class StandaloneGdnInProjBProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_b_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        b_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    ) -> pl.Tensor[[1, H_VAL], pl.FP32]:
        return gdn_in_proj_h_coarse(x, w_b_t, b_out)


@pl.program
class StandaloneGdnShortConvProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        qkv: pl.Tensor[[1, QW], pl.FP32],
        conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[CONV_STATE_R, QW], pl.FP32]],
        qkv_conv: pl.Out[pl.Tensor[[1, QW], pl.FP32]],
    ) -> tuple[pl.Tensor[[CONV_STATE_R, QW], pl.FP32], pl.Tensor[[1, QW], pl.FP32]]:
        return gdn_short_conv_coarse(qkv, conv_w, conv_state, qkv_conv)


@pl.program
class StandaloneGdnQkNormGatesProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        qkv_conv: pl.Tensor[[1, QW], pl.FP32],
        a_proj: pl.Tensor[[1, H_VAL], pl.FP32],
        b_proj: pl.Tensor[[1, H_VAL], pl.FP32],
        a_log: pl.Tensor[[1, H_VAL], pl.BF16],
        dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
        q_out: pl.Out[pl.Tensor[[H_KEY, DK], pl.FP32]],
        k_out: pl.Out[pl.Tensor[[H_KEY, DK], pl.FP32]],
        beta_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
        decay_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    ) -> tuple[
        pl.Tensor[[H_KEY, DK], pl.FP32],
        pl.Tensor[[H_KEY, DK], pl.FP32],
        pl.Tensor[[1, H_VAL], pl.FP32],
        pl.Tensor[[1, H_VAL], pl.FP32],
    ]:
        return gdn_qk_norm_and_gates_coarse(
            qkv_conv, a_proj, b_proj, a_log, dt_bias, q_out, k_out, beta_out, decay_out
        )


@pl.program
class StandaloneGdnDeltaRuleProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        q_all: pl.Tensor[[H_KEY, DK], pl.FP32],
        k_all: pl.Tensor[[H_KEY, DK], pl.FP32],
        qkv_conv: pl.Tensor[[1, QW], pl.FP32],
        beta_all: pl.Tensor[[1, H_VAL], pl.FP32],
        decay_all: pl.Tensor[[1, H_VAL], pl.FP32],
        rec_state: pl.InOut[pl.Tensor[[VW, DV], pl.FP32]],
        o_all: pl.Out[pl.Tensor[[H_VAL, DV], pl.FP32]],
    ) -> tuple[pl.Tensor[[VW, DV], pl.FP32], pl.Tensor[[H_VAL, DV], pl.FP32]]:
        return gdn_delta_rule_coarse(q_all, k_all, qkv_conv, beta_all, decay_all, rec_state, o_all)


@pl.program
class StandaloneGdnGatedRmsNormProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        o_all: pl.Tensor[[H_VAL, DV], pl.FP32],
        z_all: pl.Tensor[[1, VW], pl.FP32],
        norm_w: pl.Tensor[[1, DV], pl.BF16],
        y_out: pl.Out[pl.Tensor[[1, VW], pl.BF16]],
    ) -> pl.Tensor[[1, VW], pl.BF16]:
        return gdn_gated_rmsnorm_coarse(o_all, z_all, norm_w, y_out)


@pl.program
class StandaloneGdnOutProjProgram:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        y_in: pl.Tensor[[1, VW], pl.BF16],
        w_out_t: pl.Tensor[[VW, HS], pl.BF16],
        out_t: pl.Out[pl.Tensor[[1, HS], pl.BF16]],
    ) -> pl.Tensor[[1, HS], pl.BF16]:
        return gdn_out_proj_coarse(y_in, w_out_t, out_t)


# ---------------------------------------------------------------------------
# Variant B: Single Program, AUTO scope, 9 coarse tasks
# ---------------------------------------------------------------------------


@pl.program
class GdnAutoCoarseProgram:
    """Single-launch Decode GDN Block, AUTO scope, 9 coarse tasks."""

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
        w_z_t: pl.Tensor[[HS, VW], pl.BF16],
        w_a_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        w_b_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
        a_log: pl.Tensor[[1, H_VAL], pl.BF16],
        dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
        norm_w: pl.Tensor[[1, DV], pl.BF16],
        w_out_t: pl.Tensor[[VW, HS], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[CONV_STATE_R, QW], pl.FP32]],
        rec_state: pl.InOut[pl.Tensor[[VW, DV], pl.FP32]],
        out_t: pl.Out[pl.Tensor[[1, HS], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[CONV_STATE_R, QW], pl.FP32],
        pl.Tensor[[VW, DV], pl.FP32],
        pl.Tensor[[1, HS], pl.BF16],
    ]:
        qkv = pl.tensor.create([1, QW], pl.FP32)
        z_buf = pl.tensor.create([1, VW], pl.FP32)
        a_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        b_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        qkv_conv = pl.tensor.create([1, QW], pl.FP32)
        q_buf = pl.tensor.create([H_KEY, DK], pl.FP32)
        k_buf = pl.tensor.create([H_KEY, DK], pl.FP32)
        beta_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        decay_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        o_buf = pl.tensor.create([H_VAL, DV], pl.FP32)
        y_buf = pl.tensor.create([1, VW], pl.BF16)

        qkv = gdn_in_proj_qkv_coarse(x, w_qkv_t, qkv)
        z_buf = gdn_in_proj_z_coarse(x, w_z_t, z_buf)
        a_buf = gdn_in_proj_h_coarse(x, w_a_t, a_buf)
        b_buf = gdn_in_proj_h_coarse(x, w_b_t, b_buf)
        conv_state, qkv_conv = gdn_short_conv_coarse(qkv, conv_w, conv_state, qkv_conv)
        q_buf, k_buf, beta_buf, decay_buf = gdn_qk_norm_and_gates_coarse(
            qkv_conv, a_buf, b_buf, a_log, dt_bias, q_buf, k_buf, beta_buf, decay_buf
        )
        rec_state, o_buf = gdn_delta_rule_coarse(
            q_buf, k_buf, qkv_conv, beta_buf, decay_buf, rec_state, o_buf
        )
        y_buf = gdn_gated_rmsnorm_coarse(o_buf, z_buf, norm_w, y_buf)
        out_t = gdn_out_proj_coarse(y_buf, w_out_t, out_t)
        return conv_state, rec_state, out_t


# ---------------------------------------------------------------------------
# Variant C: Single Program, AUTO scope, 118 tile-level tasks
# ---------------------------------------------------------------------------


@pl.program
class GdnAutoTiledProgram:
    """Single-launch Decode GDN Block, AUTO scope, 118 tile-level tasks."""

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
        w_z_t: pl.Tensor[[HS, VW], pl.BF16],
        w_a_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        w_b_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
        a_log: pl.Tensor[[1, H_VAL], pl.BF16],
        dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
        norm_w: pl.Tensor[[1, DV], pl.BF16],
        w_out_t: pl.Tensor[[VW, HS], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[CONV_STATE_R, QW], pl.FP32]],
        rec_state: pl.InOut[pl.Tensor[[VW, DV], pl.FP32]],
        out_t: pl.Out[pl.Tensor[[1, HS], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[CONV_STATE_R, QW], pl.FP32],
        pl.Tensor[[VW, DV], pl.FP32],
        pl.Tensor[[1, HS], pl.BF16],
    ]:
        qkv = pl.tensor.create([1, QW], pl.FP32)
        z_buf = pl.tensor.create([1, VW], pl.FP32)
        a_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        b_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        qkv_conv = pl.tensor.create([1, QW], pl.FP32)
        q_buf = pl.tensor.create([H_KEY, DK], pl.FP32)
        k_buf = pl.tensor.create([H_KEY, DK], pl.FP32)
        beta_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        decay_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        o_buf = pl.tensor.create([H_VAL, DV], pl.FP32)
        y_buf = pl.tensor.create([1, VW], pl.BF16)

        for ti in pl.parallel(QW // TILE_N_PROJ):
            c0: pl.Scalar[pl.INDEX] = ti * TILE_N_PROJ
            qkv_tile = pl.tensor.create([1, TILE_N_PROJ], pl.FP32)
            qkv_res = gdn_in_proj_qkv_tile(x, w_qkv_t, qkv_tile, c0)
            qkv = pl.tensor.assemble(qkv, qkv_res, [0, c0])

        for zi in pl.parallel(VW // TILE_N_PROJ):
            c0: pl.Scalar[pl.INDEX] = zi * TILE_N_PROJ
            z_tile = pl.tensor.create([1, TILE_N_PROJ], pl.FP32)
            z_res = gdn_in_proj_z_tile(x, w_z_t, z_tile, c0)
            z_buf = pl.tensor.assemble(z_buf, z_res, [0, c0])

        a_buf = gdn_in_proj_h_coarse(x, w_a_t, a_buf)
        b_buf = gdn_in_proj_h_coarse(x, w_b_t, b_buf)

        for ci in pl.parallel(QW // TILE_C_CONV):
            c0: pl.Scalar[pl.INDEX] = ci * TILE_C_CONV
            qkv_view = pl.tensor.slice(qkv, [1, TILE_C_CONV], [0, c0])
            cs_r0 = pl.tensor.slice(conv_state, [1, TILE_C_CONV], [0, c0])
            cs_r1 = pl.tensor.slice(conv_state, [1, TILE_C_CONV], [1, c0])
            cs_r2 = pl.tensor.slice(conv_state, [1, TILE_C_CONV], [2, c0])
            conv_tile = pl.tensor.create([1, TILE_C_CONV], pl.FP32)
            cs0_upd, cs1_upd, cs2_upd, conv_res = gdn_short_conv_tile(
                qkv_view, conv_w, cs_r0, cs_r1, cs_r2, conv_tile, c0
            )
            conv_state = pl.tensor.assemble(conv_state, cs0_upd, [0, c0])
            conv_state = pl.tensor.assemble(conv_state, cs1_upd, [1, c0])
            conv_state = pl.tensor.assemble(conv_state, cs2_upd, [2, c0])
            qkv_conv = pl.tensor.assemble(qkv_conv, conv_res, [0, c0])

        for qki in pl.parallel(H_KEY // QK_HEAD_TILE):
            h0: pl.Scalar[pl.INDEX] = qki * QK_HEAD_TILE
            q_src = pl.tensor.slice(qkv_conv, [1, QK_SPAN], [0, h0 * DK])
            k_src = pl.tensor.slice(qkv_conv, [1, QK_SPAN], [0, KW + h0 * DK])
            qt = pl.tensor.create([QK_HEAD_TILE, DK], pl.FP32)
            kt = pl.tensor.create([QK_HEAD_TILE, DK], pl.FP32)
            qt_res, kt_res = gdn_qk_norm_tile(q_src, k_src, qt, kt)
            q_buf = pl.tensor.assemble(q_buf, qt_res, [h0, 0])
            k_buf = pl.tensor.assemble(k_buf, kt_res, [h0, 0])

        beta_buf, decay_buf = gdn_gates_task(a_buf, b_buf, a_log, dt_bias, beta_buf, decay_buf)

        for hh in pl.parallel(H_VAL):
            kh: pl.Scalar[pl.INDEX] = hh // HEAD_GRP
            q_row = pl.tensor.slice(q_buf, [1, DK], [kh, 0])
            k_row = pl.tensor.slice(k_buf, [1, DK], [kh, 0])
            v_row = pl.tensor.slice(qkv_conv, [1, DV], [0, 2 * KW + hh * DV])
            rec_view = pl.tensor.slice(rec_state, [DK, DV], [hh * DK, 0])
            o_tile = pl.tensor.create([1, DV], pl.FP32)
            rec_upd, o_res = gdn_delta_rule_head_tile(
                q_row, k_row, v_row, beta_buf, decay_buf, rec_view, o_tile, hh
            )
            rec_state = pl.tensor.assemble(rec_state, rec_upd, [hh * DK, 0])
            o_buf = pl.tensor.assemble(o_buf, o_res, [hh, 0])

        for ri in pl.parallel(H_VAL // RMS_HEAD_TILE):
            h0: pl.Scalar[pl.INDEX] = ri * RMS_HEAD_TILE
            o_rms_view = pl.tensor.slice(o_buf, [RMS_HEAD_TILE, DV], [h0, 0])
            z_rms_view = pl.tensor.slice(z_buf, [1, RMS_SPAN], [0, h0 * DV])
            y_tile = pl.tensor.create([1, RMS_SPAN], pl.BF16)
            y_res = gdn_gated_rmsnorm_tile(o_rms_view, z_rms_view, norm_w, y_tile)
            y_buf = pl.tensor.assemble(y_buf, y_res, [0, h0 * DV])

        for oi in pl.parallel(HS // TILE_N_OUT):
            c0: pl.Scalar[pl.INDEX] = oi * TILE_N_OUT
            out_tile = pl.tensor.create([1, TILE_N_OUT], pl.BF16)
            out_res = gdn_out_proj_tile(y_buf, w_out_t, out_tile, c0)
            out_t = pl.tensor.assemble(out_t, out_res, [0, c0])

        return conv_state, rec_state, out_t


# ---------------------------------------------------------------------------
# Variant D1: Single Program, pl.manual_scope(), 9 coarse tasks
# ---------------------------------------------------------------------------


@pl.program
class GdnManualCoarseProgram:
    """Single-launch Decode GDN Block, `pl.manual_scope()`, 9 coarse tasks."""

    @pl.function(type=pl.FunctionType.InCore)
    def in_proj_qkv_coarse(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
        qkv: pl.Out[pl.Tensor[[1, QW], pl.FP32]],
    ) -> pl.Tensor[[1, QW], pl.FP32]:
        for c0 in pl.range(0, QW, CUBE_TILE_N):
            acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
                [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
            )
            for k0 in pl.range(0, HS, CUBE_TILE_K):
                a_mat = pl.load(
                    x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                    target_memory=pl.MemorySpace.Mat, clamp=True,
                )
                b_mat = pl.load(
                    w_qkv_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
                )
                acc = pl.matmul_acc(
                    acc,
                    pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                    pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                    init_cond=(k0 == 0),
                )
            qkv = pl.store(pl.set_validshape(acc, 1, CUBE_TILE_N), [0, c0], qkv)
        return qkv

    @pl.function(type=pl.FunctionType.InCore)
    def in_proj_z_coarse(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_z_t: pl.Tensor[[HS, VW], pl.BF16],
        z_out: pl.Out[pl.Tensor[[1, VW], pl.FP32]],
    ) -> pl.Tensor[[1, VW], pl.FP32]:
        for c0 in pl.range(0, VW, CUBE_TILE_N):
            acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
                [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
            )
            for k0 in pl.range(0, HS, CUBE_TILE_K):
                a_mat = pl.load(
                    x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                    target_memory=pl.MemorySpace.Mat, clamp=True,
                )
                b_mat = pl.load(
                    w_z_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
                )
                acc = pl.matmul_acc(
                    acc,
                    pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                    pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                    init_cond=(k0 == 0),
                )
            z_out = pl.store(pl.set_validshape(acc, 1, CUBE_TILE_N), [0, c0], z_out)
        return z_out

    @pl.function(type=pl.FunctionType.InCore)
    def in_proj_h_coarse(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_h_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        out_h: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    ) -> pl.Tensor[[1, H_VAL], pl.FP32]:
        acc: pl.Tile[[M_PAD, H_VAL], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [M_PAD, H_VAL], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, HS, CUBE_TILE_K):
            a_mat = pl.load(
                x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                target_memory=pl.MemorySpace.Mat, clamp=True,
            )
            b_mat = pl.load(w_h_t, [k0, 0], [CUBE_TILE_K, H_VAL], target_memory=pl.MemorySpace.Mat)
            acc = pl.matmul_acc(
                acc,
                pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                init_cond=(k0 == 0),
            )
        out_h = pl.store(pl.set_validshape(acc, 1, H_VAL), [0, 0], out_h)
        return out_h

    @pl.function(type=pl.FunctionType.InCore)
    def short_conv_coarse(
        self,
        qkv: pl.Tensor[[1, QW], pl.FP32],
        conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[CONV_STATE_R, QW], pl.FP32]],
        qkv_conv: pl.Out[pl.Tensor[[1, QW], pl.FP32]],
    ) -> tuple[pl.Tensor[[CONV_STATE_R, QW], pl.FP32], pl.Tensor[[1, QW], pl.FP32]]:
        for c0 in pl.range(0, QW, TILE_C_CONV):
            s0 = pl.load(conv_state, [0, c0], [1, TILE_C_CONV])
            s1 = pl.load(conv_state, [1, c0], [1, TILE_C_CONV])
            s2 = pl.load(conv_state, [2, c0], [1, TILE_C_CONV])
            x0 = pl.load(qkv, [0, c0], [1, TILE_C_CONV])
            w0 = pl.cast(pl.load(conv_w, [0, c0], [1, TILE_C_CONV]), pl.FP32)
            w1 = pl.cast(pl.load(conv_w, [1, c0], [1, TILE_C_CONV]), pl.FP32)
            w2 = pl.cast(pl.load(conv_w, [2, c0], [1, TILE_C_CONV]), pl.FP32)
            w3 = pl.cast(pl.load(conv_w, [3, c0], [1, TILE_C_CONV]), pl.FP32)
            acc = pl.add(pl.add(pl.mul(s0, w0), pl.mul(s1, w1)), pl.add(pl.mul(s2, w2), pl.mul(x0, w3)))
            silu = pl.mul(acc, pl.recip(pl.add(pl.exp(pl.neg(acc)), 1.0), high_precision=True))
            qkv_conv = pl.store(silu, [0, c0], qkv_conv)
            conv_state = pl.store(s1, [0, c0], conv_state)
            conv_state = pl.store(s2, [1, c0], conv_state)
            conv_state = pl.store(x0, [2, c0], conv_state)
        return conv_state, qkv_conv

    @pl.function(type=pl.FunctionType.InCore)
    def qk_norm_and_gates_coarse(
        self,
        qkv_conv: pl.Tensor[[1, QW], pl.FP32],
        a_proj: pl.Tensor[[1, H_VAL], pl.FP32],
        b_proj: pl.Tensor[[1, H_VAL], pl.FP32],
        a_log: pl.Tensor[[1, H_VAL], pl.BF16],
        dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
        q_out: pl.Out[pl.Tensor[[H_KEY, DK], pl.FP32]],
        k_out: pl.Out[pl.Tensor[[H_KEY, DK], pl.FP32]],
        beta_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
        decay_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    ) -> tuple[
        pl.Tensor[[H_KEY, DK], pl.FP32],
        pl.Tensor[[H_KEY, DK], pl.FP32],
        pl.Tensor[[1, H_VAL], pl.FP32],
        pl.Tensor[[1, H_VAL], pl.FP32],
    ]:
        qt = pl.tile.reshape(pl.load(qkv_conv, [0, 0], [1, KW]), [H_KEY, DK])
        kt = pl.tile.reshape(pl.load(qkv_conv, [0, KW], [1, KW]), [H_KEY, DK])
        tmp_qk: pl.Tile[[H_KEY, DK], pl.FP32] = pl.tile.create([H_KEY, DK], pl.FP32)
        q_ss = pl.add(pl.row_sum(pl.mul(qt, qt), tmp_qk), 1e-6)
        k_ss = pl.add(pl.row_sum(pl.mul(kt, kt), tmp_qk), 1e-6)
        q_norm = pl.mul(pl.row_expand_mul(qt, pl.rsqrt(q_ss)), Q_SCALE)
        k_norm = pl.row_expand_mul(kt, pl.rsqrt(k_ss))
        q_out = pl.store(q_norm, [0, 0], q_out)
        k_out = pl.store(k_norm, [0, 0], k_out)

        ap = pl.load(a_proj, [0, 0], [1, H_VAL])
        bp = pl.load(b_proj, [0, 0], [1, H_VAL])
        al = pl.cast(pl.load(a_log, [0, 0], [1, H_VAL]), pl.FP32)
        db = pl.cast(pl.load(dt_bias, [0, 0], [1, H_VAL]), pl.FP32)
        zero48: pl.Tile[[1, H_VAL], pl.FP32] = pl.tile.full([1, H_VAL], pl.FP32, 0.0)
        beta = pl.recip(pl.add(pl.exp(pl.neg(bp)), 1.0), high_precision=True)
        u = pl.add(ap, db)
        sp = pl.add(pl.maximum(u, zero48), pl.log(pl.add(pl.exp(pl.neg(pl.abs(u))), 1.0), high_precision=True))
        g = pl.mul(pl.neg(pl.exp(al)), sp)
        decay = pl.exp(g)
        beta_out = pl.store(beta, [0, 0], beta_out)
        decay_out = pl.store(decay, [0, 0], decay_out)
        return q_out, k_out, beta_out, decay_out

    @pl.function(type=pl.FunctionType.InCore)
    def delta_rule_coarse(
        self,
        q_all: pl.Tensor[[H_KEY, DK], pl.FP32],
        k_all: pl.Tensor[[H_KEY, DK], pl.FP32],
        qkv_conv: pl.Tensor[[1, QW], pl.FP32],
        beta_all: pl.Tensor[[1, H_VAL], pl.FP32],
        decay_all: pl.Tensor[[1, H_VAL], pl.FP32],
        rec_state: pl.InOut[pl.Tensor[[VW, DV], pl.FP32]],
        o_all: pl.Out[pl.Tensor[[H_VAL, DV], pl.FP32]],
    ) -> tuple[pl.Tensor[[VW, DV], pl.FP32], pl.Tensor[[H_VAL, DV], pl.FP32]]:
        tmp_red: pl.Tile[[DV, DELTA_DK_SUB], pl.FP32] = pl.tile.create([DV, DELTA_DK_SUB], pl.FP32)
        ones_sub: pl.Tile[[DV, DELTA_DK_SUB], pl.FP32] = pl.tile.full([DV, DELTA_DK_SUB], pl.FP32, 1.0)
        ones_8_dv: pl.Tile[[8, DV], pl.FP32] = pl.tile.full([8, DV], pl.FP32, 0.125)
        tmp_dv_8: pl.Tile[[DV, 8], pl.FP32] = pl.tile.create([DV, 8], pl.FP32)

        for hh in pl.range(H_VAL):
            kh: pl.Scalar[pl.INDEX] = hh // HEAD_GRP
            row0: pl.Scalar[pl.INDEX] = hh * DK
            vcol0: pl.Scalar[pl.INDEX] = 2 * KW + hh * DV
            v_vec = pl.load(qkv_conv, [0, vcol0], [1, DV])
            decay_val: pl.Scalar[pl.FP32] = pl.read(decay_all, [0, hh])
            beta_val: pl.Scalar[pl.FP32] = pl.read(beta_all, [0, hh])

            v_pred_acc: pl.Tile[[1, DV], pl.FP32] = pl.tile.full([1, DV], pl.FP32, 0.0)
            for dk0 in pl.range(0, DK, DELTA_DK_SUB):
                k_sub = pl.load(k_all, [kh, dk0], [1, DELTA_DK_SUB])
                s_sub = pl.load(rec_state, [row0 + dk0, 0], [DELTA_DK_SUB, DV])
                s_sub_t = pl.transpose(pl.mul(s_sub, decay_val), 0, 1)
                vp_col = pl.row_sum(pl.col_expand_mul(s_sub_t, k_sub), tmp_red)
                v_pred_acc = pl.add(v_pred_acc, pl.tile.reshape(vp_col, [1, DV]))

            delta_row = pl.mul(pl.sub(v_vec, v_pred_acc), beta_val)
            delta_dv_8 = pl.transpose(pl.col_expand_mul(ones_8_dv, delta_row), 0, 1)
            delta_col = pl.row_sum(delta_dv_8, tmp_dv_8)

            o_acc: pl.Tile[[1, DV], pl.FP32] = pl.tile.full([1, DV], pl.FP32, 0.0)
            for dk0 in pl.range(0, DK, DELTA_DK_SUB):
                k_sub = pl.load(k_all, [kh, dk0], [1, DELTA_DK_SUB])
                q_sub = pl.load(q_all, [kh, dk0], [1, DELTA_DK_SUB])
                s_sub = pl.mul(pl.load(rec_state, [row0 + dk0, 0], [DELTA_DK_SUB, DV]), decay_val)
                upd_t = pl.row_expand_mul(pl.col_expand_mul(ones_sub, k_sub), delta_col)
                s_new = pl.add(s_sub, pl.transpose(upd_t, 0, 1))
                rec_state = pl.store(s_new, [row0 + dk0, 0], rec_state)
                o_col = pl.row_sum(pl.col_expand_mul(pl.transpose(s_new, 0, 1), q_sub), tmp_red)
                o_acc = pl.add(o_acc, pl.tile.reshape(o_col, [1, DV]))

            o_all = pl.store(o_acc, [hh, 0], o_all)
        return rec_state, o_all

    @pl.function(type=pl.FunctionType.InCore)
    def gated_rmsnorm_coarse(
        self,
        o_all: pl.Tensor[[H_VAL, DV], pl.FP32],
        z_all: pl.Tensor[[1, VW], pl.FP32],
        norm_w: pl.Tensor[[1, DV], pl.BF16],
        y_out: pl.Out[pl.Tensor[[1, VW], pl.BF16]],
    ) -> pl.Tensor[[1, VW], pl.BF16]:
        wt = pl.cast(pl.load(norm_w, [0, 0], [1, DV]), pl.FP32)
        tmp_o: pl.Tile[[RMS_HEAD_TILE, DV], pl.FP32] = pl.tile.create([RMS_HEAD_TILE, DV], pl.FP32)
        for h0 in pl.range(0, H_VAL, RMS_HEAD_TILE):
            col0: pl.Scalar[pl.INDEX] = h0 * DV
            ot = pl.load(o_all, [h0, 0], [RMS_HEAD_TILE, DV])
            zt = pl.tile.reshape(pl.load(z_all, [0, col0], [1, RMS_SPAN]), [RMS_HEAD_TILE, DV])
            var = pl.mul(pl.row_sum(pl.mul(ot, ot), tmp_o), 1.0 / 128.0)
            inv_rms = pl.rsqrt(pl.add(var, 1e-6))
            normed = pl.col_expand_mul(pl.row_expand_mul(ot, inv_rms), wt)
            silu_z = pl.mul(zt, pl.recip(pl.add(pl.exp(pl.neg(zt)), 1.0), high_precision=True))
            y_fp32 = pl.mul(normed, silu_z)
            y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
            y_out = pl.store(pl.tile.reshape(y_bf16, [1, RMS_SPAN]), [0, col0], y_out)
        return y_out

    @pl.function(type=pl.FunctionType.InCore)
    def out_proj_coarse(
        self,
        y_in: pl.Tensor[[1, VW], pl.BF16],
        w_out_t: pl.Tensor[[VW, HS], pl.BF16],
        out_t: pl.Out[pl.Tensor[[1, HS], pl.BF16]],
    ) -> pl.Tensor[[1, HS], pl.BF16]:
        for c0 in pl.range(0, HS, CUBE_TILE_N):
            acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
                [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
            )
            for k0 in pl.range(0, VW, CUBE_TILE_K):
                a_mat = pl.load(
                    y_in, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                    target_memory=pl.MemorySpace.Mat, clamp=True,
                )
                b_mat = pl.load(
                    w_out_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
                )
                acc = pl.matmul_acc(
                    acc,
                    pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                    pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                    init_cond=(k0 == 0),
                )
            out_bf16 = pl.cast(acc, pl.BF16, mode="rint")
            out_t = pl.store(pl.set_validshape(out_bf16, 1, CUBE_TILE_N), [0, c0], out_t)
        return out_t

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
        w_z_t: pl.Tensor[[HS, VW], pl.BF16],
        w_a_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        w_b_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
        a_log: pl.Tensor[[1, H_VAL], pl.BF16],
        dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
        norm_w: pl.Tensor[[1, DV], pl.BF16],
        w_out_t: pl.Tensor[[VW, HS], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[CONV_STATE_R, QW], pl.FP32]],
        rec_state: pl.InOut[pl.Tensor[[VW, DV], pl.FP32]],
        out_t: pl.Out[pl.Tensor[[1, HS], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[CONV_STATE_R, QW], pl.FP32],
        pl.Tensor[[VW, DV], pl.FP32],
        pl.Tensor[[1, HS], pl.BF16],
    ]:
        qkv = pl.tensor.create([1, QW], pl.FP32)
        z_buf = pl.tensor.create([1, VW], pl.FP32)
        a_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        b_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        qkv_conv = pl.tensor.create([1, QW], pl.FP32)
        q_buf = pl.tensor.create([H_KEY, DK], pl.FP32)
        k_buf = pl.tensor.create([H_KEY, DK], pl.FP32)
        beta_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        decay_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        o_buf = pl.tensor.create([H_VAL, DV], pl.FP32)
        y_buf = pl.tensor.create([1, VW], pl.BF16)

        with pl.manual_scope():
            qkv, qkv_tid = pl.submit(self.in_proj_qkv_coarse, x, w_qkv_t, qkv)
            z_buf, z_tid = pl.submit(self.in_proj_z_coarse, x, w_z_t, z_buf)
            a_buf, a_tid = pl.submit(self.in_proj_h_coarse, x, w_a_t, a_buf)
            b_buf, b_tid = pl.submit(self.in_proj_h_coarse, x, w_b_t, b_buf)
            (conv_state, qkv_conv), conv_tid = pl.submit(
                self.short_conv_coarse, qkv, conv_w, conv_state, qkv_conv, deps=[qkv_tid]
            )
            (q_buf, k_buf, beta_buf, decay_buf), qk_tid = pl.submit(
                self.qk_norm_and_gates_coarse,
                qkv_conv,
                a_buf,
                b_buf,
                a_log,
                dt_bias,
                q_buf,
                k_buf,
                beta_buf,
                decay_buf,
                deps=[conv_tid, a_tid, b_tid],
            )
            (rec_state, o_buf), delta_tid = pl.submit(
                self.delta_rule_coarse,
                q_buf,
                k_buf,
                qkv_conv,
                beta_buf,
                decay_buf,
                rec_state,
                o_buf,
                deps=[conv_tid, qk_tid],
            )
            y_buf, rms_tid = pl.submit(
                self.gated_rmsnorm_coarse,
                o_buf,
                z_buf,
                norm_w,
                y_buf,
                deps=[delta_tid, z_tid],
            )
            out_t, _out_tid = pl.submit(self.out_proj_coarse, y_buf, w_out_t, out_t, deps=[rms_tid])
        return conv_state, rec_state, out_t


# ---------------------------------------------------------------------------
# Variant D2: Single Program, pl.manual_scope(), 118 tile-level tasks
# ---------------------------------------------------------------------------


@pl.program
class GdnManualFineProgram:
    """Single-launch Decode GDN Block, `pl.manual_scope()`, 118 fine-grained tasks."""

    @pl.function(type=pl.FunctionType.InCore)
    def in_proj_qkv_tile(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
        qkv_tile: pl.Out[pl.Tensor[[1, TILE_N_PROJ], pl.FP32]],
        c0_base: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[1, TILE_N_PROJ], pl.FP32]:
        for c_sub in pl.range(0, TILE_N_PROJ, CUBE_TILE_N):
            c0: pl.Scalar[pl.INDEX] = c0_base + c_sub
            acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
                [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
            )
            for k0 in pl.range(0, HS, CUBE_TILE_K):
                a_mat = pl.load(
                    x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                    target_memory=pl.MemorySpace.Mat, clamp=True,
                )
                b_mat = pl.load(
                    w_qkv_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
                )
                acc = pl.matmul_acc(
                    acc,
                    pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                    pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                    init_cond=(k0 == 0),
                )
            qkv_tile = pl.store(pl.set_validshape(acc, 1, CUBE_TILE_N), [0, c_sub], qkv_tile)
        return qkv_tile

    @pl.function(type=pl.FunctionType.InCore)
    def in_proj_z_tile(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_z_t: pl.Tensor[[HS, VW], pl.BF16],
        z_tile: pl.Out[pl.Tensor[[1, TILE_N_PROJ], pl.FP32]],
        c0_base: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[1, TILE_N_PROJ], pl.FP32]:
        for c_sub in pl.range(0, TILE_N_PROJ, CUBE_TILE_N):
            c0: pl.Scalar[pl.INDEX] = c0_base + c_sub
            acc: pl.Tile[[M_PAD, CUBE_TILE_N], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
                [M_PAD, CUBE_TILE_N], pl.FP32, target_memory=pl.MemorySpace.Acc
            )
            for k0 in pl.range(0, HS, CUBE_TILE_K):
                a_mat = pl.load(
                    x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                    target_memory=pl.MemorySpace.Mat, clamp=True,
                )
                b_mat = pl.load(
                    w_z_t, [k0, c0], [CUBE_TILE_K, CUBE_TILE_N], target_memory=pl.MemorySpace.Mat
                )
                acc = pl.matmul_acc(
                    acc,
                    pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                    pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                    init_cond=(k0 == 0),
                )
            z_tile = pl.store(pl.set_validshape(acc, 1, CUBE_TILE_N), [0, c_sub], z_tile)
        return z_tile

    @pl.function(type=pl.FunctionType.InCore)
    def in_proj_h_coarse(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_h_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        out_h: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    ) -> pl.Tensor[[1, H_VAL], pl.FP32]:
        acc: pl.Tile[[M_PAD, H_VAL], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [M_PAD, H_VAL], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, HS, CUBE_TILE_K):
            a_mat = pl.load(
                x, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                target_memory=pl.MemorySpace.Mat, clamp=True,
            )
            b_mat = pl.load(w_h_t, [k0, 0], [CUBE_TILE_K, H_VAL], target_memory=pl.MemorySpace.Mat)
            acc = pl.matmul_acc(
                acc,
                pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                pl.move(b_mat, target_memory=pl.MemorySpace.Right),
                init_cond=(k0 == 0),
            )
        out_h = pl.store(pl.set_validshape(acc, 1, H_VAL), [0, 0], out_h)
        return out_h

    @pl.function(type=pl.FunctionType.InCore)
    def short_conv_tile(
        self,
        qkv_tile: pl.Tensor[[1, TILE_C_CONV], pl.FP32],
        conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
        cs_r0: pl.InOut[pl.Tensor[[1, TILE_C_CONV], pl.FP32]],
        cs_r1: pl.InOut[pl.Tensor[[1, TILE_C_CONV], pl.FP32]],
        cs_r2: pl.InOut[pl.Tensor[[1, TILE_C_CONV], pl.FP32]],
        qkv_conv_tile: pl.Out[pl.Tensor[[1, TILE_C_CONV], pl.FP32]],
        c0: pl.Scalar[pl.INDEX],
    ) -> tuple[
        pl.Tensor[[1, TILE_C_CONV], pl.FP32],
        pl.Tensor[[1, TILE_C_CONV], pl.FP32],
        pl.Tensor[[1, TILE_C_CONV], pl.FP32],
        pl.Tensor[[1, TILE_C_CONV], pl.FP32],
    ]:
        s0 = pl.load(cs_r0, [0, 0], [1, TILE_C_CONV])
        s1 = pl.load(cs_r1, [0, 0], [1, TILE_C_CONV])
        s2 = pl.load(cs_r2, [0, 0], [1, TILE_C_CONV])
        x0 = pl.load(qkv_tile, [0, 0], [1, TILE_C_CONV])
        w0 = pl.cast(pl.load(conv_w, [0, c0], [1, TILE_C_CONV]), pl.FP32)
        w1 = pl.cast(pl.load(conv_w, [1, c0], [1, TILE_C_CONV]), pl.FP32)
        w2 = pl.cast(pl.load(conv_w, [2, c0], [1, TILE_C_CONV]), pl.FP32)
        w3 = pl.cast(pl.load(conv_w, [3, c0], [1, TILE_C_CONV]), pl.FP32)
        acc = pl.add(pl.add(pl.mul(s0, w0), pl.mul(s1, w1)), pl.add(pl.mul(s2, w2), pl.mul(x0, w3)))
        silu = pl.mul(acc, pl.recip(pl.add(pl.exp(pl.neg(acc)), 1.0), high_precision=True))
        qkv_conv_tile = pl.store(silu, [0, 0], qkv_conv_tile)
        cs_r0 = pl.store(s1, [0, 0], cs_r0)
        cs_r1 = pl.store(s2, [0, 0], cs_r1)
        cs_r2 = pl.store(x0, [0, 0], cs_r2)
        return cs_r0, cs_r1, cs_r2, qkv_conv_tile

    @pl.function(type=pl.FunctionType.InCore)
    def qk_norm_tile(
        self,
        q_src: pl.Tensor[[1, QK_SPAN], pl.FP32],
        k_src: pl.Tensor[[1, QK_SPAN], pl.FP32],
        q_tile: pl.Out[pl.Tensor[[QK_HEAD_TILE, DK], pl.FP32]],
        k_tile: pl.Out[pl.Tensor[[QK_HEAD_TILE, DK], pl.FP32]],
    ) -> tuple[pl.Tensor[[QK_HEAD_TILE, DK], pl.FP32], pl.Tensor[[QK_HEAD_TILE, DK], pl.FP32]]:
        qt = pl.tile.reshape(pl.load(q_src, [0, 0], [1, QK_SPAN]), [QK_HEAD_TILE, DK])
        kt = pl.tile.reshape(pl.load(k_src, [0, 0], [1, QK_SPAN]), [QK_HEAD_TILE, DK])
        tmp_qk: pl.Tile[[QK_HEAD_TILE, DK], pl.FP32] = pl.tile.create([QK_HEAD_TILE, DK], pl.FP32)
        q_ss = pl.add(pl.row_sum(pl.mul(qt, qt), tmp_qk), 1e-6)
        k_ss = pl.add(pl.row_sum(pl.mul(kt, kt), tmp_qk), 1e-6)
        q_norm = pl.mul(pl.row_expand_mul(qt, pl.rsqrt(q_ss)), Q_SCALE)
        k_norm = pl.row_expand_mul(kt, pl.rsqrt(k_ss))
        q_tile = pl.store(q_norm, [0, 0], q_tile)
        k_tile = pl.store(k_norm, [0, 0], k_tile)
        return q_tile, k_tile

    @pl.function(type=pl.FunctionType.InCore)
    def gates_task(
        self,
        a_proj: pl.Tensor[[1, H_VAL], pl.FP32],
        b_proj: pl.Tensor[[1, H_VAL], pl.FP32],
        a_log: pl.Tensor[[1, H_VAL], pl.BF16],
        dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
        beta_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
        decay_out: pl.Out[pl.Tensor[[1, H_VAL], pl.FP32]],
    ) -> tuple[pl.Tensor[[1, H_VAL], pl.FP32], pl.Tensor[[1, H_VAL], pl.FP32]]:
        ap = pl.load(a_proj, [0, 0], [1, H_VAL])
        bp = pl.load(b_proj, [0, 0], [1, H_VAL])
        al = pl.cast(pl.load(a_log, [0, 0], [1, H_VAL]), pl.FP32)
        db = pl.cast(pl.load(dt_bias, [0, 0], [1, H_VAL]), pl.FP32)
        zero48: pl.Tile[[1, H_VAL], pl.FP32] = pl.tile.full([1, H_VAL], pl.FP32, 0.0)
        beta = pl.recip(pl.add(pl.exp(pl.neg(bp)), 1.0), high_precision=True)
        u = pl.add(ap, db)
        sp = pl.add(pl.maximum(u, zero48), pl.log(pl.add(pl.exp(pl.neg(pl.abs(u))), 1.0), high_precision=True))
        g = pl.mul(pl.neg(pl.exp(al)), sp)
        decay = pl.exp(g)
        beta_out = pl.store(beta, [0, 0], beta_out)
        decay_out = pl.store(decay, [0, 0], decay_out)
        return beta_out, decay_out

    @pl.function(type=pl.FunctionType.InCore)
    def delta_rule_head_tile(
        self,
        q_row_t: pl.Tensor[[1, DK], pl.FP32],
        k_row_t: pl.Tensor[[1, DK], pl.FP32],
        v_row_t: pl.Tensor[[1, DV], pl.FP32],
        beta_all: pl.Tensor[[1, H_VAL], pl.FP32],
        decay_all: pl.Tensor[[1, H_VAL], pl.FP32],
        rec_head_state: pl.InOut[pl.Tensor[[DK, DV], pl.FP32]],
        o_head_tile: pl.Out[pl.Tensor[[1, DV], pl.FP32]],
        hh: pl.Scalar[pl.INDEX],
    ) -> tuple[pl.Tensor[[DK, DV], pl.FP32], pl.Tensor[[1, DV], pl.FP32]]:
        v_vec = pl.load(v_row_t, [0, 0], [1, DV])
        decay_val: pl.Scalar[pl.FP32] = pl.read(decay_all, [0, hh])
        beta_val: pl.Scalar[pl.FP32] = pl.read(beta_all, [0, hh])

        tmp_red: pl.Tile[[DV, DELTA_DK_SUB], pl.FP32] = pl.tile.create([DV, DELTA_DK_SUB], pl.FP32)
        v_pred_acc: pl.Tile[[1, DV], pl.FP32] = pl.tile.full([1, DV], pl.FP32, 0.0)
        for dk0 in pl.range(0, DK, DELTA_DK_SUB):
            k_sub = pl.load(k_row_t, [0, dk0], [1, DELTA_DK_SUB])
            s_sub = pl.load(rec_head_state, [dk0, 0], [DELTA_DK_SUB, DV])
            s_sub_t = pl.transpose(pl.mul(s_sub, decay_val), 0, 1)
            vp_col = pl.row_sum(pl.col_expand_mul(s_sub_t, k_sub), tmp_red)
            v_pred_acc = pl.add(v_pred_acc, pl.tile.reshape(vp_col, [1, DV]))

        delta_row = pl.mul(pl.sub(v_vec, v_pred_acc), beta_val)
        ones_8_dv: pl.Tile[[8, DV], pl.FP32] = pl.tile.full([8, DV], pl.FP32, 0.125)
        tmp_dv_8: pl.Tile[[DV, 8], pl.FP32] = pl.tile.create([DV, 8], pl.FP32)
        delta_col = pl.row_sum(pl.transpose(pl.col_expand_mul(ones_8_dv, delta_row), 0, 1), tmp_dv_8)

        ones_sub: pl.Tile[[DV, DELTA_DK_SUB], pl.FP32] = pl.tile.full([DV, DELTA_DK_SUB], pl.FP32, 1.0)
        o_acc: pl.Tile[[1, DV], pl.FP32] = pl.tile.full([1, DV], pl.FP32, 0.0)
        for dk0 in pl.range(0, DK, DELTA_DK_SUB):
            k_sub = pl.load(k_row_t, [0, dk0], [1, DELTA_DK_SUB])
            q_sub = pl.load(q_row_t, [0, dk0], [1, DELTA_DK_SUB])
            s_sub = pl.mul(pl.load(rec_head_state, [dk0, 0], [DELTA_DK_SUB, DV]), decay_val)
            upd_t = pl.row_expand_mul(pl.col_expand_mul(ones_sub, k_sub), delta_col)
            s_new = pl.add(s_sub, pl.transpose(upd_t, 0, 1))
            rec_head_state = pl.store(s_new, [dk0, 0], rec_head_state)
            o_col = pl.row_sum(pl.col_expand_mul(pl.transpose(s_new, 0, 1), q_sub), tmp_red)
            o_acc = pl.add(o_acc, pl.tile.reshape(o_col, [1, DV]))

        o_head_tile = pl.store(o_acc, [0, 0], o_head_tile)
        return rec_head_state, o_head_tile

    @pl.function(type=pl.FunctionType.InCore)
    def gated_rmsnorm_tile(
        self,
        o_tile: pl.Tensor[[RMS_HEAD_TILE, DV], pl.FP32],
        z_tile: pl.Tensor[[1, RMS_SPAN], pl.FP32],
        norm_w: pl.Tensor[[1, DV], pl.BF16],
        y_tile: pl.Out[pl.Tensor[[1, RMS_SPAN], pl.BF16]],
    ) -> pl.Tensor[[1, RMS_SPAN], pl.BF16]:
        wt = pl.cast(pl.load(norm_w, [0, 0], [1, DV]), pl.FP32)
        tmp_o: pl.Tile[[RMS_HEAD_TILE, DV], pl.FP32] = pl.tile.create([RMS_HEAD_TILE, DV], pl.FP32)
        ot = pl.load(o_tile, [0, 0], [RMS_HEAD_TILE, DV])
        zt = pl.tile.reshape(pl.load(z_tile, [0, 0], [1, RMS_SPAN]), [RMS_HEAD_TILE, DV])
        var = pl.mul(pl.row_sum(pl.mul(ot, ot), tmp_o), 1.0 / 128.0)
        inv_rms = pl.rsqrt(pl.add(var, 1e-6))
        normed = pl.col_expand_mul(pl.row_expand_mul(ot, inv_rms), wt)
        silu_z = pl.mul(zt, pl.recip(pl.add(pl.exp(pl.neg(zt)), 1.0), high_precision=True))
        y_fp32 = pl.mul(normed, silu_z)
        y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
        y_tile = pl.store(pl.tile.reshape(y_bf16, [1, RMS_SPAN]), [0, 0], y_tile)
        return y_tile

    @pl.function(type=pl.FunctionType.InCore)
    def out_proj_tile(
        self,
        y_in: pl.Tensor[[1, VW], pl.BF16],
        w_out_t: pl.Tensor[[VW, HS], pl.BF16],
        out_tile: pl.Out[pl.Tensor[[1, TILE_N_OUT], pl.BF16]],
        c0_base: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[1, TILE_N_OUT], pl.BF16]:
        acc: pl.Tile[[M_PAD, TILE_N_OUT], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [M_PAD, TILE_N_OUT], pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        for k0 in pl.range(0, VW, CUBE_TILE_K):
            a_mat = pl.load(
                y_in, [0, k0], [M_PAD, CUBE_TILE_K], valid_shape=[1, CUBE_TILE_K],
                target_memory=pl.MemorySpace.Mat, clamp=True,
            )
            b_mat = pl.load(
                w_out_t, [k0, c0_base], [CUBE_TILE_K, TILE_N_OUT], target_memory=pl.MemorySpace.Mat
            )
            acc = pl.matmul_acc(acc, a_mat, b_mat, init_cond=(k0 == 0))
        out_bf16 = pl.cast(acc, pl.BF16, mode="rint")
        return pl.store(pl.set_validshape(out_bf16, 1, TILE_N_OUT), [0, 0], out_tile)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, HS], pl.BF16],
        w_qkv_t: pl.Tensor[[HS, QW], pl.BF16],
        w_z_t: pl.Tensor[[HS, VW], pl.BF16],
        w_a_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        w_b_t: pl.Tensor[[HS, H_VAL], pl.BF16],
        conv_w: pl.Tensor[[CONV_K, QW], pl.BF16],
        a_log: pl.Tensor[[1, H_VAL], pl.BF16],
        dt_bias: pl.Tensor[[1, H_VAL], pl.BF16],
        norm_w: pl.Tensor[[1, DV], pl.BF16],
        w_out_t: pl.Tensor[[VW, HS], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[CONV_STATE_R, QW], pl.FP32]],
        rec_state: pl.InOut[pl.Tensor[[VW, DV], pl.FP32]],
        out_t: pl.Out[pl.Tensor[[1, HS], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[CONV_STATE_R, QW], pl.FP32],
        pl.Tensor[[VW, DV], pl.FP32],
        pl.Tensor[[1, HS], pl.BF16],
    ]:
        qkv = pl.tensor.create([1, QW], pl.FP32)
        z_buf = pl.tensor.create([1, VW], pl.FP32)
        a_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        b_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        qkv_conv = pl.tensor.create([1, QW], pl.FP32)
        q_buf = pl.tensor.create([H_KEY, DK], pl.FP32)
        k_buf = pl.tensor.create([H_KEY, DK], pl.FP32)
        beta_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        decay_buf = pl.tensor.create([1, H_VAL], pl.FP32)
        o_buf = pl.tensor.create([H_VAL, DV], pl.FP32)
        y_buf = pl.tensor.create([1, VW], pl.BF16)

        with pl.manual_scope():
            qkv_tids = pl.array.create(QW // TILE_N_PROJ, pl.TASK_ID)
            for ti in pl.parallel(QW // TILE_N_PROJ):
                c0: pl.Scalar[pl.INDEX] = ti * TILE_N_PROJ
                qkv_view = pl.tensor.slice(qkv, [1, TILE_N_PROJ], [0, c0])
                qkv_res, tid = pl.submit(self.in_proj_qkv_tile, x, w_qkv_t, qkv_view, c0)
                qkv = pl.tensor.assemble(qkv, qkv_res, [0, c0])
                qkv_tids = pl.array.update_element(qkv_tids, ti, tid)

            z_tids = pl.array.create(VW // TILE_N_PROJ, pl.TASK_ID)
            for zi in pl.parallel(VW // TILE_N_PROJ):
                c0: pl.Scalar[pl.INDEX] = zi * TILE_N_PROJ
                z_view = pl.tensor.slice(z_buf, [1, TILE_N_PROJ], [0, c0])
                z_res, tid = pl.submit(self.in_proj_z_tile, x, w_z_t, z_view, c0)
                z_buf = pl.tensor.assemble(z_buf, z_res, [0, c0])
                z_tids = pl.array.update_element(z_tids, zi, tid)

            a_buf, a_tid = pl.submit(self.in_proj_h_coarse, x, w_a_t, a_buf)
            b_buf, b_tid = pl.submit(self.in_proj_h_coarse, x, w_b_t, b_buf)

            conv_tids = pl.array.create(QW // TILE_C_CONV, pl.TASK_ID)
            for ci in pl.parallel(QW // TILE_C_CONV):
                c0: pl.Scalar[pl.INDEX] = ci * TILE_C_CONV
                qkv_view = pl.tensor.slice(qkv, [1, TILE_C_CONV], [0, c0])
                cs_r0 = pl.tensor.slice(conv_state, [1, TILE_C_CONV], [0, c0])
                cs_r1 = pl.tensor.slice(conv_state, [1, TILE_C_CONV], [1, c0])
                cs_r2 = pl.tensor.slice(conv_state, [1, TILE_C_CONV], [2, c0])
                conv_view = pl.tensor.slice(qkv_conv, [1, TILE_C_CONV], [0, c0])
                (cs0_upd, cs1_upd, cs2_upd, conv_res), tid = pl.submit(
                    self.short_conv_tile,
                    qkv_view,
                    conv_w,
                    cs_r0,
                    cs_r1,
                    cs_r2,
                    conv_view,
                    c0,
                    deps=[pl.array.get_element(qkv_tids, ci)],
                )
                conv_state = pl.tensor.assemble(conv_state, cs0_upd, [0, c0])
                conv_state = pl.tensor.assemble(conv_state, cs1_upd, [1, c0])
                conv_state = pl.tensor.assemble(conv_state, cs2_upd, [2, c0])
                qkv_conv = pl.tensor.assemble(qkv_conv, conv_res, [0, c0])
                conv_tids = pl.array.update_element(conv_tids, ci, tid)

            qk_tids = pl.array.create(H_KEY // QK_HEAD_TILE, pl.TASK_ID)
            for qki in pl.parallel(H_KEY // QK_HEAD_TILE):
                h0: pl.Scalar[pl.INDEX] = qki * QK_HEAD_TILE
                q_c0: pl.Scalar[pl.INDEX] = h0 * DK
                k_c0: pl.Scalar[pl.INDEX] = KW + h0 * DK
                q_src = pl.tensor.slice(qkv_conv, [1, QK_SPAN], [0, q_c0])
                k_src = pl.tensor.slice(qkv_conv, [1, QK_SPAN], [0, k_c0])
                q_dst = pl.tensor.slice(q_buf, [QK_HEAD_TILE, DK], [h0, 0])
                k_dst = pl.tensor.slice(k_buf, [QK_HEAD_TILE, DK], [h0, 0])
                qc0: pl.Scalar[pl.INDEX] = q_c0 // TILE_C_CONV
                kc0: pl.Scalar[pl.INDEX] = k_c0 // TILE_C_CONV
                (qt_res, kt_res), tid = pl.submit(
                    self.qk_norm_tile,
                    q_src,
                    k_src,
                    q_dst,
                    k_dst,
                    deps=[
                        pl.array.get_element(conv_tids, qc0),
                        pl.array.get_element(conv_tids, qc0 + 1),
                        pl.array.get_element(conv_tids, kc0),
                        pl.array.get_element(conv_tids, kc0 + 1),
                    ],
                )
                q_buf = pl.tensor.assemble(q_buf, qt_res, [h0, 0])
                k_buf = pl.tensor.assemble(k_buf, kt_res, [h0, 0])
                qk_tids = pl.array.update_element(qk_tids, qki, tid)

            (beta_buf, decay_buf), gates_tid = pl.submit(
                self.gates_task, a_buf, b_buf, a_log, dt_bias, beta_buf, decay_buf, deps=[a_tid, b_tid]
            )

            delta_tids = pl.array.create(H_VAL, pl.TASK_ID)
            for hh in pl.parallel(H_VAL):
                kh: pl.Scalar[pl.INDEX] = hh // HEAD_GRP
                qk_idx: pl.Scalar[pl.INDEX] = kh // QK_HEAD_TILE
                vc0: pl.Scalar[pl.INDEX] = 2 * KW + hh * DV
                vc_idx: pl.Scalar[pl.INDEX] = vc0 // TILE_C_CONV
                q_row = pl.tensor.slice(q_buf, [1, DK], [kh, 0])
                k_row = pl.tensor.slice(k_buf, [1, DK], [kh, 0])
                v_row = pl.tensor.slice(qkv_conv, [1, DV], [0, vc0])
                rec_view = pl.tensor.slice(rec_state, [DK, DV], [hh * DK, 0])
                o_view = pl.tensor.slice(o_buf, [1, DV], [hh, 0])
                (rec_upd, o_res), tid = pl.submit(
                    self.delta_rule_head_tile,
                    q_row,
                    k_row,
                    v_row,
                    beta_buf,
                    decay_buf,
                    rec_view,
                    o_view,
                    hh,
                    deps=[
                        pl.array.get_element(qk_tids, qk_idx),
                        pl.array.get_element(conv_tids, vc_idx),
                        gates_tid,
                    ],
                )
                rec_state = pl.tensor.assemble(rec_state, rec_upd, [hh * DK, 0])
                o_buf = pl.tensor.assemble(o_buf, o_res, [hh, 0])
                delta_tids = pl.array.update_element(delta_tids, hh, tid)

            rms_tids = pl.array.create(H_VAL // RMS_HEAD_TILE, pl.TASK_ID)
            for ri in pl.parallel(H_VAL // RMS_HEAD_TILE):
                h0: pl.Scalar[pl.INDEX] = ri * RMS_HEAD_TILE
                o_rms_view = pl.tensor.slice(o_buf, [RMS_HEAD_TILE, DV], [h0, 0])
                z_rms_view = pl.tensor.slice(z_buf, [1, RMS_SPAN], [0, h0 * DV])
                y_rms_view = pl.tensor.slice(y_buf, [1, RMS_SPAN], [0, h0 * DV])
                z_idx: pl.Scalar[pl.INDEX] = (h0 * DV) // TILE_N_PROJ
                y_res, tid = pl.submit(
                    self.gated_rmsnorm_tile,
                    o_rms_view,
                    z_rms_view,
                    norm_w,
                    y_rms_view,
                    deps=[
                        pl.array.get_element(z_tids, z_idx),
                        pl.array.get_element(z_tids, z_idx + 1),
                        pl.array.get_element(z_tids, z_idx + 2),
                        pl.array.get_element(z_tids, z_idx + 3),
                        pl.array.get_element(delta_tids, h0 + 0),
                        pl.array.get_element(delta_tids, h0 + 1),
                        pl.array.get_element(delta_tids, h0 + 2),
                        pl.array.get_element(delta_tids, h0 + 3),
                        pl.array.get_element(delta_tids, h0 + 4),
                        pl.array.get_element(delta_tids, h0 + 5),
                        pl.array.get_element(delta_tids, h0 + 6),
                        pl.array.get_element(delta_tids, h0 + 7),
                        pl.array.get_element(delta_tids, h0 + 8),
                        pl.array.get_element(delta_tids, h0 + 9),
                        pl.array.get_element(delta_tids, h0 + 10),
                        pl.array.get_element(delta_tids, h0 + 11),
                        pl.array.get_element(delta_tids, h0 + 12),
                        pl.array.get_element(delta_tids, h0 + 13),
                        pl.array.get_element(delta_tids, h0 + 14),
                        pl.array.get_element(delta_tids, h0 + 15),
                    ],
                )
                y_buf = pl.tensor.assemble(y_buf, y_res, [0, h0 * DV])
                rms_tids = pl.array.update_element(rms_tids, ri, tid)

            for oi in pl.parallel(HS // TILE_N_OUT):
                c0: pl.Scalar[pl.INDEX] = oi * TILE_N_OUT
                out_view = pl.tensor.slice(out_t, [1, TILE_N_OUT], [0, c0])
                out_res, _out_tid = pl.submit(
                    self.out_proj_tile,
                    y_buf,
                    w_out_t,
                    out_view,
                    c0,
                    deps=[
                        pl.array.get_element(rms_tids, 0),
                        pl.array.get_element(rms_tids, 1),
                        pl.array.get_element(rms_tids, 2),
                    ],
                )
                out_t = pl.tensor.assemble(out_t, out_res, [0, c0])

        return conv_state, rec_state, out_t


@dataclass(frozen=True)
class CompiledMk2Variant:
    """Compiled PyPTO program bundle for one MK2 Decode GDN Block variant & runtime."""

    variant: str
    runtime_name: str
    runtime_kind: passes.RuntimeKind
    programs: dict[str, Any]
    compile_dirs: dict[str, Path]
    compile_time_ms: float
    task_count: int
    launch_count: int
    edge_count: int
    explicit_edge_count: int
    granularity: str
    skip_ptoas: bool


STANDALONE_PROGRAM_CLASSES: dict[str, Any] = {
    "in_proj_qkv": StandaloneGdnInProjQkvProgram,
    "in_proj_z": StandaloneGdnInProjZProgram,
    "in_proj_a": StandaloneGdnInProjAProgram,
    "in_proj_b": StandaloneGdnInProjBProgram,
    "short_conv": StandaloneGdnShortConvProgram,
    "qk_norm_gates": StandaloneGdnQkNormGatesProgram,
    "delta_rule": StandaloneGdnDeltaRuleProgram,
    "gated_rmsnorm": StandaloneGdnGatedRmsNormProgram,
    "out_proj": StandaloneGdnOutProjProgram,
}


def _mk2_variant_program_specs(variant: str) -> tuple[dict[str, Any], int, int, int, int, str]:
    dag = build_gdn_decode_dag(variant)
    if variant == "standalone":
        return (
            dict(STANDALONE_PROGRAM_CLASSES),
            dag.task_count,
            dag.host_launch_count,
            dag.edge_count,
            dag.explicit_edge_count,
            dag.granularity,
        )
    cls_map = {
        "normal_auto_coarse": GdnAutoCoarseProgram,
        "normal_auto_tiled": GdnAutoTiledProgram,
        "manual_coarse": GdnManualCoarseProgram,
        "manual_fine": GdnManualFineProgram,
    }
    return (
        {"main": cls_map[variant]},
        dag.task_count,
        dag.host_launch_count,
        dag.edge_count,
        dag.explicit_edge_count,
        dag.granularity,
    )


def compile_mk2_variant(
    variant: str,
    *,
    runtime_name: str = "tensormap_and_ringbuffer",
    output_dir: str | Path | None = None,
    skip_ptoas: bool = False,
    profiling: bool = False,
) -> CompiledMk2Variant:
    """Compile an MK2 Decode GDN Block variant for Ascend950 onboard execution."""
    if variant not in MK2_VARIANT_NAMES:
        raise ValueError(f"Unsupported MK2 variant {variant!r}; expected {MK2_VARIANT_NAMES}")
    runtime_kind = resolve_runtime_kind(runtime_name)
    prog_map, task_count, launch_count, edge_count, explicit_edge_count, granularity = (
        _mk2_variant_program_specs(variant)
    )

    base_out = Path(output_dir) if output_dir is not None else None
    compiled_programs: dict[str, Any] = {}
    compile_dirs: dict[str, Path] = {}

    t0 = time.perf_counter()
    with _normalized_ptoas_env():
        for key, prog_cls in prog_map.items():
            sub_out = (base_out / f"mk2_{variant}_{runtime_name}_{key}") if base_out is not None else None
            compiled = ir.compile(
                prog_cls,
                output_dir=str(sub_out) if sub_out is not None else None,
                backend_type=BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                runtime=runtime_kind,
                skip_ptoas=skip_ptoas,
                profiling=profiling,
                dump_passes=False,
            )
            compiled_programs[key] = compiled
            compile_dirs[key] = Path(str(compiled))
    compile_time_ms = (time.perf_counter() - t0) * 1000.0

    return CompiledMk2Variant(
        variant=variant,
        runtime_name=runtime_name,
        runtime_kind=runtime_kind,
        programs=compiled_programs,
        compile_dirs=compile_dirs,
        compile_time_ms=compile_time_ms,
        task_count=task_count,
        launch_count=launch_count,
        edge_count=edge_count,
        explicit_edge_count=explicit_edge_count,
        granularity=granularity,
        skip_ptoas=skip_ptoas,
    )


__all__ = [
    "CompiledMk2Variant",
    "GdnAutoCoarseProgram",
    "GdnAutoTiledProgram",
    "GdnManualCoarseProgram",
    "GdnManualFineProgram",
    "MK2_VARIANT_NAMES",
    "RUNTIME_KIND_BY_NAME",
    "RUNTIME_NAMES",
    "STANDALONE_PROGRAM_CLASSES",
    "compile_mk2_variant",
    "resolve_runtime_kind",
]
