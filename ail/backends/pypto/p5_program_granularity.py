"""Ascend950 (A5) P5.1 Program Granularity: 4-Layer LLLA Decode & Fused FinalNorm+LMHead."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time
from weakref import WeakKeyDictionary, WeakValueDictionary

import pypto.language as pl
import torch

from ail.backends.pypto.attn_block import make_rope_inv_freq_tensor
from ail.backends.pypto.attn_runner import validate_attn_weight_handles
from ail.backends.pypto.backend import PyPTOBackend, _resolve_runtime_name
from ail.backends.pypto.checkpoint import (
    ResidentAttnLayerWeights,
    ResidentGdnLayerWeights,
)
from ail.backends.pypto.decoder_layer import (
    HybridDeviceState,
    _validate_resident_gdn_weights,
)
from ail.backends.pypto.dtypes import (
    A5_CUBE_FRACTAL_ALIGN,
    ail_dtype_to_pypto,
    normalize_dtype_name,
    to_host_torch_tensor,
)
from ail.backends.pypto.layer_composite import (
    _config_tag as _layer_config_tag,
    _validate_handle,
    _validate_resident_norm_weights,
    make_attn_decoder_layer_decode_inline,
    make_gdn_decoder_layer_decode_inline,
)
from ail.backends.pypto.mlp_norm import _backend_runtime_name, _validate_resident_mlp_weights
from ail.backends.pypto.token_io import _LM_HEAD_CORES, _select_largest_divisor
from ail.contracts.backend import (
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    ExecutionResult,
    ProgramSpec,
)
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.full_config import Qwen38FullConfig

LLLA_PATTERN: tuple[str, str, str, str] = (
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
)

_LLLA_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_aligned_dim(name: str, value: int) -> int:
    _validate_positive_int(name, value)
    if value < A5_CUBE_FRACTAL_ALIGN or value % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"{name} must be a multiple of {A5_CUBE_FRACTAL_ALIGN} for A5 alignment, got {value}"
        )
    return value


def partition_llla_blocks(layer_types: Sequence[str]) -> tuple[tuple[int, int, int, int], ...]:
    """Partition contiguous `(linear, linear, linear, full)` 4-layer groups by layer type."""
    total = len(layer_types)
    if total == 0 or total % len(LLLA_PATTERN) != 0:
        raise UnsupportedShapeError(
            f"LLLA block partition requires non-empty layer count divisible by {len(LLLA_PATTERN)}, "
            f"got {total}"
        )
    blocks: list[tuple[int, int, int, int]] = []
    for base in range(0, total, len(LLLA_PATTERN)):
        window = tuple(layer_types[base : base + len(LLLA_PATTERN)])
        if window != LLLA_PATTERN:
            raise UnsupportedShapeError(
                f"Layer group [{base}..{base + 3}] has pattern {window!r}, "
                f"expected {LLLA_PATTERN!r}"
            )
        blocks.append((base, base + 1, base + 2, base + 3))
    return tuple(blocks)


def make_fused_final_norm_lm_head_kernel(
    hidden_size: int,
    vocab_size: int,
    *,
    rms_norm_eps: float = 1e-6,
    zero_centered_rms_norm: bool = True,
    batch_size: int = 1,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build 1-launch @pl.jit DAG fusing final RMSNorm (`T=1`) and LM head projection."""
    hs = _validate_aligned_dim("hidden_size", hidden_size)
    _validate_positive_int("vocab_size", vocab_size)
    if vocab_size < 2:
        raise UnsupportedShapeError(f"vocab_size must be >= 2 for A5 BF16 GEMM, got {vocab_size}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size != 1:
        raise UnsupportedShapeError(
            f"P5-1 fused final_norm+lm_head currently requires batch_size == 1, got {batch_size!r}"
        )
    if isinstance(rms_norm_eps, bool) or not isinstance(rms_norm_eps, (int, float)):
        raise UnsupportedShapeError(f"rms_norm_eps must be float > 0, got {rms_norm_eps!r}")
    eps_f = float(rms_norm_eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise UnsupportedShapeError(f"rms_norm_eps must be finite > 0, got {rms_norm_eps!r}")
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(
            f"fused_final_norm_lm_head out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}"
        )

    inv_hs = 1.0 / float(hs)
    zero_centered = bool(zero_centered_rms_norm)
    h_norm_tile = math.gcd(512, hs)
    n_h_norm = hs // h_norm_tile
    sub_rows = 8
    sub_cols = h_norm_tile // sub_rows

    m_t = A5_CUBE_FRACTAL_ALIGN
    k_tile = _select_largest_divisor(hs, (256, 128, 64, 32, 16))
    k_steps = hs // k_tile
    n_tile = (
        _select_largest_divisor(vocab_size, (128, 64, 32, 16))
        if vocab_size % A5_CUBE_FRACTAL_ALIGN == 0
        else A5_CUBE_FRACTAL_ALIGN
    )
    nb = (vocab_size + n_tile - 1) // n_tile
    n_cores = min(_LM_HEAD_CORES, nb)
    aligned_vocab = vocab_size % n_tile == 0
    out_pl = ail_dtype_to_pypto(norm_out)

    if aligned_vocab:

        @pl.jit
        def fused_final_norm_lm_head_t1_aligned(
            x: pl.Tensor[[1, hs], pl.BF16],
            norm_w: pl.Tensor[[hs], pl.BF16],
            lm_head_w: pl.Tensor[[vocab_size, hs], pl.BF16],
            y: pl.Out[pl.Tensor[[1, vocab_size], out_pl]],
        ) -> pl.Tensor[[1, vocab_size], out_pl]:
            normed = pl.create_tensor([1, hs], dtype=pl.BF16)
            w_2d = pl.reshape(norm_w, [1, hs])
            for blk in pl.spmd(1, name_hint="p5_fused_final_norm"):
                if blk == 0:
                    sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                    for hb in pl.range(n_h_norm):
                        h0 = hb * h_norm_tile
                        xf_r = pl.reshape(
                            pl.cast(x[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                            [sub_rows, sub_cols],
                        )
                        sq_8 = pl.add(
                            sq_8, pl.reshape(pl.row_sum(pl.mul(xf_r, xf_r)), [1, sub_rows])
                        )
                    sq_8x8 = pl.col_expand_add(
                        pl.full([sub_rows, sub_rows], dtype=pl.FP32, value=0.0), sq_8
                    )
                    inv_rms = pl.reshape(
                        pl.rsqrt(
                            pl.add(
                                pl.mul(pl.reshape(pl.row_sum(sq_8x8), [1, sub_rows]), inv_hs),
                                eps_f,
                            ),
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
                            scale = pl.add(w_r, 1.0)
                        else:
                            scale = w_r
                        normed[0:1, h0 : h0 + h_norm_tile] = pl.reshape(
                            pl.cast(
                                pl.mul(pl.row_expand_mul(xf_r, inv_rms), scale),
                                target_type=pl.BF16,
                                mode="rint",
                            ),
                            [1, h_norm_tile],
                        )

            for blk in pl.spmd(
                n_cores,
                name_hint="p5_fused_lm_head",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                for ni in pl.range(blk, nb, n_cores):
                    n0 = ni * n_tile
                    xv0 = pl.slice(normed, [m_t, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
                    wv0 = lm_head_w[n0 : n0 + n_tile, 0:k_tile]
                    acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                    for kb in pl.pipeline(1, k_steps, stage=2):
                        k0 = kb * k_tile
                        xv = pl.slice(
                            normed, [m_t, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True
                        )
                        wv = lm_head_w[n0 : n0 + n_tile, k0 : k0 + k_tile]
                        acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                    if norm_out == "bf16":
                        res = pl.cast(acc, pl.BF16, mode="rint")
                    else:
                        res = acc
                    y = pl.assemble(y, pl.set_validshape(res, 1, n_tile), [0, n0])
            return y

        return fused_final_norm_lm_head_t1_aligned

    @pl.jit
    def fused_final_norm_lm_head_t1_boundary(
        x: pl.Tensor[[1, hs], pl.BF16],
        norm_w: pl.Tensor[[hs], pl.BF16],
        lm_head_w: pl.Tensor[[vocab_size, hs], pl.BF16],
        y: pl.Out[pl.Tensor[[1, vocab_size], out_pl]],
    ) -> pl.Tensor[[1, vocab_size], out_pl]:
        normed = pl.create_tensor([1, hs], dtype=pl.BF16)
        w_2d = pl.reshape(norm_w, [1, hs])
        for blk in pl.spmd(1, name_hint="p5_fused_final_norm"):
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
                        pl.add(
                            pl.mul(pl.reshape(pl.row_sum(sq_8x8), [1, sub_rows]), inv_hs),
                            eps_f,
                        ),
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
                        scale = pl.add(w_r, 1.0)
                    else:
                        scale = w_r
                    normed[0:1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(
                            pl.mul(pl.row_expand_mul(xf_r, inv_rms), scale),
                            target_type=pl.BF16,
                            mode="rint",
                        ),
                        [1, h_norm_tile],
                    )

        for blk in pl.spmd(
            n_cores,
            name_hint="p5_fused_lm_head",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            for ni in pl.range(blk, nb, n_cores):
                n0 = ni * n_tile
                n_eff = pl.min(n_tile, vocab_size - n0)
                xv0 = pl.slice(normed, [m_t, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
                wv0 = pl.slice(
                    lm_head_w, [n_tile, k_tile], [n0, 0], valid_shape=[n_eff, k_tile], clamp=True
                )
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, k_steps, stage=2):
                    k0 = kb * k_tile
                    xv = pl.slice(
                        normed, [m_t, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True
                    )
                    wv = pl.slice(
                        lm_head_w, [n_tile, k_tile], [n0, k0], valid_shape=[n_eff, k_tile], clamp=True
                    )
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                if norm_out == "bf16":
                    res = pl.cast(acc, pl.BF16, mode="rint")
                else:
                    res = acc
                y = pl.assemble(y, pl.set_validshape(res, 1, n_eff), [0, n0])
        return y

    return fused_final_norm_lm_head_t1_boundary


def make_llla_block_decode_kernel(
    cfg: Qwen38FullConfig,
    *,
    max_seq: int,
) -> Callable[..., object]:
    """Build 1-launch @pl.jit DAG for 4-layer T=1 decode (3x GDN + 1x FullAttn)."""
    _validate_positive_int("max_seq", max_seq)
    gdn0_fn = make_gdn_decoder_layer_decode_inline(cfg, name_prefix="llla0_")
    gdn1_fn = make_gdn_decoder_layer_decode_inline(cfg, name_prefix="llla1_")
    gdn2_fn = make_gdn_decoder_layer_decode_inline(cfg, name_prefix="llla2_")
    attn3_fn = make_attn_decoder_layer_decode_inline(cfg, max_seq=max_seq, name_prefix="llla3_")

    gdn_cfg = cfg.gdn_config
    hs = cfg.hidden_size
    inter_dim = cfg.intermediate_size
    h_v = gdn_cfg.linear_num_value_heads
    dk = gdn_cfg.linear_key_head_dim
    dv = gdn_cfg.linear_value_head_dim
    qkv_w = gdn_cfg.qkv_width
    val_w = gdn_cfg.value_width
    k_conv = gdn_cfg.linear_conv_kernel_dim
    hist_rows = k_conv - 1

    hkv = cfg.num_key_value_heads
    d = cfg.head_dim
    half_rot = cfg.rotary_dim // 2
    q_w = cfg.q_width
    qg_w = cfg.q_gate_width
    kv_w = cfg.kv_width

    @pl.jit
    def llla_block_decode(
        x: pl.Tensor[[1, hs], pl.BF16],
        # GDN Layer 0 (14 weights + 2 InOut states)
        g0_in_ln_w: pl.Tensor[[hs], pl.BF16],
        g0_w_qkv: pl.Tensor[[qkv_w, hs], pl.BF16],
        g0_w_z: pl.Tensor[[val_w, hs], pl.BF16],
        g0_w_a: pl.Tensor[[h_v, hs], pl.BF16],
        g0_w_b: pl.Tensor[[h_v, hs], pl.BF16],
        g0_conv1d_weight: pl.Tensor[[qkv_w, 1, k_conv], pl.BF16],
        g0_a_log: pl.Tensor[[h_v], pl.BF16],
        g0_dt_bias: pl.Tensor[[h_v], pl.BF16],
        g0_norm_w: pl.Tensor[[dv], pl.BF16],
        g0_w_out_proj: pl.Tensor[[hs, val_w], pl.BF16],
        g0_post_ln_w: pl.Tensor[[hs], pl.BF16],
        g0_w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        g0_w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        g0_w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        g0_conv_state: pl.InOut[pl.Tensor[[hist_rows, qkv_w], pl.FP32]],
        g0_recurrent_state: pl.InOut[pl.Tensor[[h_v, dk, dv], pl.FP32]],
        # GDN Layer 1 (14 weights + 2 InOut states)
        g1_in_ln_w: pl.Tensor[[hs], pl.BF16],
        g1_w_qkv: pl.Tensor[[qkv_w, hs], pl.BF16],
        g1_w_z: pl.Tensor[[val_w, hs], pl.BF16],
        g1_w_a: pl.Tensor[[h_v, hs], pl.BF16],
        g1_w_b: pl.Tensor[[h_v, hs], pl.BF16],
        g1_conv1d_weight: pl.Tensor[[qkv_w, 1, k_conv], pl.BF16],
        g1_a_log: pl.Tensor[[h_v], pl.BF16],
        g1_dt_bias: pl.Tensor[[h_v], pl.BF16],
        g1_norm_w: pl.Tensor[[dv], pl.BF16],
        g1_w_out_proj: pl.Tensor[[hs, val_w], pl.BF16],
        g1_post_ln_w: pl.Tensor[[hs], pl.BF16],
        g1_w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        g1_w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        g1_w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        g1_conv_state: pl.InOut[pl.Tensor[[hist_rows, qkv_w], pl.FP32]],
        g1_recurrent_state: pl.InOut[pl.Tensor[[h_v, dk, dv], pl.FP32]],
        # GDN Layer 2 (14 weights + 2 InOut states)
        g2_in_ln_w: pl.Tensor[[hs], pl.BF16],
        g2_w_qkv: pl.Tensor[[qkv_w, hs], pl.BF16],
        g2_w_z: pl.Tensor[[val_w, hs], pl.BF16],
        g2_w_a: pl.Tensor[[h_v, hs], pl.BF16],
        g2_w_b: pl.Tensor[[h_v, hs], pl.BF16],
        g2_conv1d_weight: pl.Tensor[[qkv_w, 1, k_conv], pl.BF16],
        g2_a_log: pl.Tensor[[h_v], pl.BF16],
        g2_dt_bias: pl.Tensor[[h_v], pl.BF16],
        g2_norm_w: pl.Tensor[[dv], pl.BF16],
        g2_w_out_proj: pl.Tensor[[hs, val_w], pl.BF16],
        g2_post_ln_w: pl.Tensor[[hs], pl.BF16],
        g2_w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        g2_w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        g2_w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        g2_conv_state: pl.InOut[pl.Tensor[[hist_rows, qkv_w], pl.FP32]],
        g2_recurrent_state: pl.InOut[pl.Tensor[[h_v, dk, dv], pl.FP32]],
        # FullAttn Layer 3 (11 weights + inv_freq + seq_pos scalar + 2 InOut caches)
        a_in_ln_w: pl.Tensor[[hs], pl.BF16],
        a_q_proj_w: pl.Tensor[[qg_w, hs], pl.BF16],
        a_k_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        a_v_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        a_o_proj_w: pl.Tensor[[hs, q_w], pl.BF16],
        a_q_norm_w: pl.Tensor[[d], pl.BF16],
        a_k_norm_w: pl.Tensor[[d], pl.BF16],
        inv_freq: pl.Tensor[[1, half_rot], pl.FP32],
        a_post_ln_w: pl.Tensor[[hs], pl.BF16],
        a_w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        a_w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        a_w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        seq_pos: pl.Scalar[pl.INT32],
        a_k_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        a_v_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        out: pl.Out[pl.Tensor[[1, hs], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[h_v, dk, dv], pl.FP32],
        pl.Tensor[[hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[h_v, dk, dv], pl.FP32],
        pl.Tensor[[hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[h_v, dk, dv], pl.FP32],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[1, hs], pl.BF16],
    ]:
        h1 = pl.create_tensor([1, hs], dtype=pl.BF16)
        h2 = pl.create_tensor([1, hs], dtype=pl.BF16)
        h3 = pl.create_tensor([1, hs], dtype=pl.BF16)

        g0_conv_state, g0_recurrent_state, h1 = gdn0_fn(
            x,
            g0_in_ln_w,
            g0_w_qkv,
            g0_w_z,
            g0_w_a,
            g0_w_b,
            g0_conv1d_weight,
            g0_a_log,
            g0_dt_bias,
            g0_norm_w,
            g0_w_out_proj,
            g0_post_ln_w,
            g0_w_gate,
            g0_w_up,
            g0_w_down,
            g0_conv_state,
            g0_recurrent_state,
            h1,
        )
        g1_conv_state, g1_recurrent_state, h2 = gdn1_fn(
            h1,
            g1_in_ln_w,
            g1_w_qkv,
            g1_w_z,
            g1_w_a,
            g1_w_b,
            g1_conv1d_weight,
            g1_a_log,
            g1_dt_bias,
            g1_norm_w,
            g1_w_out_proj,
            g1_post_ln_w,
            g1_w_gate,
            g1_w_up,
            g1_w_down,
            g1_conv_state,
            g1_recurrent_state,
            h2,
        )
        g2_conv_state, g2_recurrent_state, h3 = gdn2_fn(
            h2,
            g2_in_ln_w,
            g2_w_qkv,
            g2_w_z,
            g2_w_a,
            g2_w_b,
            g2_conv1d_weight,
            g2_a_log,
            g2_dt_bias,
            g2_norm_w,
            g2_w_out_proj,
            g2_post_ln_w,
            g2_w_gate,
            g2_w_up,
            g2_w_down,
            g2_conv_state,
            g2_recurrent_state,
            h3,
        )
        a_k_cache, a_v_cache, out = attn3_fn(
            h3,
            a_in_ln_w,
            a_q_proj_w,
            a_k_proj_w,
            a_v_proj_w,
            a_o_proj_w,
            a_q_norm_w,
            a_k_norm_w,
            inv_freq,
            a_post_ln_w,
            a_w_gate,
            a_w_up,
            a_w_down,
            seq_pos,
            a_k_cache,
            a_v_cache,
            out,
        )
        return (
            g0_conv_state,
            g0_recurrent_state,
            g1_conv_state,
            g1_recurrent_state,
            g2_conv_state,
            g2_recurrent_state,
            a_k_cache,
            a_v_cache,
            out,
        )

    return llla_block_decode


def llla_block_program_id(cfg: Qwen38FullConfig, *, max_seq: int, runtime: str) -> str:
    """Return canonical compiled ProgramSpec.program_id for 4-layer LLLA decode."""
    ltag = _layer_config_tag(cfg)
    return f"p5_llla_block_dec_{ltag}_ms{max_seq}_rt_{runtime}"


def fused_final_norm_lm_head_program_id(
    cfg: Qwen38FullConfig,
    *,
    out_dtype: str,
    runtime: str,
) -> str:
    """Return canonical ProgramSpec.program_id for T=1 fused final RMSNorm + LM Head."""
    zc_flag = 1 if cfg.zero_centered_rmsnorm else 0
    dt = normalize_dtype_name(out_dtype)
    return (
        f"p5_fused_final_norm_lm_head_t1_h{cfg.hidden_size}_v{cfg.vocab_size}"
        f"_zc{zc_flag}_{dt}_rt_{runtime}"
    )


@dataclass(frozen=True)
class _LLLAIOBuffers:
    hidden_a: BufferHandle
    hidden_b: BufferHandle
    logits_t1: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (self.hidden_a, self.hidden_b, self.logits_t1)


class PyPTOLLLABlockExecutor:
    """Executor for P5.1 4-layer LLLA decode and fused final RMSNorm + LM Head on `percounter`."""

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig,
        *,
        max_seq: int = 256,
        runtime: str | None = None,
        lm_head_out_dtype: str = "bf16",
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        if not isinstance(config, Qwen38FullConfig):
            raise TypeError(f"Expected Qwen38FullConfig, got {type(config).__name__}")
        _validate_positive_int("max_seq", max_seq)
        if max_seq > config.max_position_embeddings:
            raise UnsupportedShapeError(
                f"max_seq ({max_seq}) exceeds max_position_embeddings ({config.max_position_embeddings})"
            )

        partition_llla_blocks(config.layer_types)

        if runtime is None:
            try:
                req_rt = _backend_runtime_name(backend)
            except CompilationError:
                req_rt = "percounter"
        else:
            req_rt = _resolve_runtime_name(runtime)
        if req_rt != "percounter":
            raise CompilationError(
                f"PyPTOLLLABlockExecutor requires runtime='percounter', got {req_rt!r}"
            )
        backend_rt = _backend_runtime_name(backend)
        if backend_rt != req_rt:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match requested runtime {req_rt!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOLLLABlockExecutor on poisoned backend")

        out_dt = normalize_dtype_name(lm_head_out_dtype)
        if out_dt not in ("bf16", "fp32"):
            raise UnsupportedShapeError(f"lm_head_out_dtype must be 'bf16' or 'fp32', got {out_dt!r}")

        self._backend = backend
        self._config = config
        self._max_seq = max_seq
        self._runtime = req_rt
        self._lm_head_out_dtype = out_dt
        self._owns_backend = bool(owns_backend)
        self._closed = False

        self._inv_freq: BufferHandle | None = None
        self._io_buffers: _LLLAIOBuffers | None = None
        self._llla_decode_progs: dict[int, CompiledProgramHandle] = {}
        self._fused_head_prog: CompiledProgramHandle | None = None

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def config(self) -> Qwen38FullConfig:
        return self._config

    @property
    def max_seq(self) -> int:
        return self._max_seq

    @property
    def runtime(self) -> str:
        return self._runtime

    @property
    def lm_head_out_dtype(self) -> str:
        return self._lm_head_out_dtype

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOLLLABlockExecutor is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Backend is poisoned: {reason}")

    def _get_or_compile(
        self,
        spec: ProgramSpec,
        build_fn: Callable[[], Callable[..., object]],
        build_samples: Callable[[], tuple[object, ...]],
    ) -> CompiledProgramHandle:
        cache = _LLLA_PROGRAM_CACHE.get(self._backend)
        if cache is None:
            cache = WeakValueDictionary()
            _LLLA_PROGRAM_CACHE[self._backend] = cache
        cached = cache.get(spec.program_id)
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
        cache[spec.program_id] = handle
        return handle

    def _ensure_inv_freq(self) -> BufferHandle:
        if self._inv_freq is not None and self._inv_freq.is_valid:
            return self._inv_freq
        inv_f = make_rope_inv_freq_tensor(self._config)
        self._inv_freq = self._backend.alloc_buffer(
            BufferSpec(tuple(inv_f.shape), "fp32", "weight"), slot_id=0, init_data=inv_f
        )
        return self._inv_freq

    def _ensure_io_buffers(self) -> _LLLAIOBuffers:
        if self._io_buffers is not None and all(h.is_valid for h in self._io_buffers.all_handles()):
            return self._io_buffers
        hs = self._config.hidden_size
        vocab = self._config.vocab_size
        allocated: list[BufferHandle] = []
        try:
            ha = self._backend.alloc_buffer(BufferSpec((1, hs), "bf16", "io", zero_init=False))
            allocated.append(ha)
            hb = self._backend.alloc_buffer(BufferSpec((1, hs), "bf16", "io", zero_init=False))
            allocated.append(hb)
            hl = self._backend.alloc_buffer(
                BufferSpec((1, vocab), self._lm_head_out_dtype, "io", zero_init=True)
            )
            allocated.append(hl)
            self._io_buffers = _LLLAIOBuffers(ha, hb, hl)
            return self._io_buffers
        except Exception:
            for h in allocated:
                if h.is_valid:
                    try:
                        self._backend.free_buffer(h)
                    except Exception:
                        pass
            raise

    def _build_llla_sample_args(self, max_seq: int) -> tuple[object, ...]:
        c = self._config
        g = c.gdn_config
        hs = c.hidden_size
        inter = c.intermediate_size
        h_v = g.linear_num_value_heads
        dk = g.linear_key_head_dim
        dv = g.linear_value_head_dim
        qkv_w = g.qkv_width
        val_w = g.value_width
        hist_rows = g.conv_state_rows
        k_conv = g.linear_conv_kernel_dim
        hkv = c.num_key_value_heads
        d = c.head_dim
        half_rot = c.rotary_dim // 2

        args: list[object] = [torch.empty((1, hs), dtype=torch.bfloat16)]
        for _ in range(3):
            args.extend(
                [
                    torch.empty((hs,), dtype=torch.bfloat16),
                    torch.empty((qkv_w, hs), dtype=torch.bfloat16),
                    torch.empty((val_w, hs), dtype=torch.bfloat16),
                    torch.empty((h_v, hs), dtype=torch.bfloat16),
                    torch.empty((h_v, hs), dtype=torch.bfloat16),
                    torch.empty((qkv_w, 1, k_conv), dtype=torch.bfloat16),
                    torch.empty((h_v,), dtype=torch.bfloat16),
                    torch.empty((h_v,), dtype=torch.bfloat16),
                    torch.empty((dv,), dtype=torch.bfloat16),
                    torch.empty((hs, val_w), dtype=torch.bfloat16),
                    torch.empty((hs,), dtype=torch.bfloat16),
                    torch.empty((inter, hs), dtype=torch.bfloat16),
                    torch.empty((inter, hs), dtype=torch.bfloat16),
                    torch.empty((hs, inter), dtype=torch.bfloat16),
                    torch.empty((hist_rows, qkv_w), dtype=torch.float32),
                    torch.empty((h_v, dk, dv), dtype=torch.float32),
                ]
            )
        args.extend(
            [
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((c.q_gate_width, hs), dtype=torch.bfloat16),
                torch.empty((c.kv_width, hs), dtype=torch.bfloat16),
                torch.empty((c.kv_width, hs), dtype=torch.bfloat16),
                torch.empty((hs, c.q_width), dtype=torch.bfloat16),
                torch.empty((d,), dtype=torch.bfloat16),
                torch.empty((d,), dtype=torch.bfloat16),
                torch.empty((1, half_rot), dtype=torch.float32),
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((hs, inter), dtype=torch.bfloat16),
                0,
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
                torch.empty((1, hs), dtype=torch.bfloat16),
            ]
        )
        return tuple(args)

    def _ensure_llla_decode_prog(self, max_seq: int | None = None) -> CompiledProgramHandle:
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        cached = self._llla_decode_progs.get(ms)
        if cached is not None and cached.is_registered:
            return cached
        c = self._config
        spec = ProgramSpec(
            program_id=llla_block_program_id(c, max_seq=ms, runtime=self._runtime),
            kernel_name="llla_block_decode",
            dtype="bf16",
            shape_bucket=(1, c.hidden_size, c.intermediate_size),
            extra_key=(f"rt={self._runtime}", f"ms={ms}", "p5_llla_block_dec"),
        )
        handle = self._get_or_compile(
            spec,
            lambda: make_llla_block_decode_kernel(c, max_seq=ms),
            lambda: self._build_llla_sample_args(ms),
        )
        self._llla_decode_progs[ms] = handle
        return handle

    def _ensure_fused_head_prog(self) -> CompiledProgramHandle:
        if self._fused_head_prog is not None and self._fused_head_prog.is_registered:
            return self._fused_head_prog
        c = self._config
        zc_flag = 1 if c.zero_centered_rmsnorm else 0
        spec = ProgramSpec(
            program_id=fused_final_norm_lm_head_program_id(
                c, out_dtype=self._lm_head_out_dtype, runtime=self._runtime
            ),
            kernel_name="fused_final_norm_lm_head_t1",
            dtype="bf16",
            shape_bucket=(1, c.hidden_size, c.vocab_size),
            extra_key=(
                f"rt={self._runtime}",
                f"zc={zc_flag}",
                f"out={self._lm_head_out_dtype}",
                "p5_fused_final_norm_lm_head",
            ),
        )
        out_torch = torch.float32 if self._lm_head_out_dtype == "fp32" else torch.bfloat16
        handle = self._get_or_compile(
            spec,
            lambda: make_fused_final_norm_lm_head_kernel(
                c.hidden_size,
                c.vocab_size,
                rms_norm_eps=c.rms_norm_eps,
                zero_centered_rms_norm=c.zero_centered_rmsnorm,
                batch_size=1,
                out_dtype=self._lm_head_out_dtype,
            ),
            lambda: (
                torch.empty((1, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((c.hidden_size,), dtype=torch.bfloat16),
                torch.empty((c.vocab_size, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((1, c.vocab_size), dtype=out_torch),
            ),
        )
        self._fused_head_prog = handle
        return handle

    def has_decode_programs(self, *, max_seq: int | None = None) -> bool:
        ms = self._max_seq if max_seq is None else max_seq
        llla_prog = self._llla_decode_progs.get(ms)
        return (
            llla_prog is not None
            and llla_prog.is_registered
            and self._fused_head_prog is not None
            and self._fused_head_prog.is_registered
        )

    def prepare(self, *, max_seq: int | None = None) -> None:
        """Compile and register LLLA decode and fused final-norm+LM-head programs upfront."""
        self._require_open()
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        if ms > self._config.max_position_embeddings:
            raise UnsupportedShapeError(
                f"max_seq ({ms}) exceeds max_position_embeddings ({self._config.max_position_embeddings})"
            )
        self._ensure_inv_freq()
        self._ensure_io_buffers()
        self._ensure_llla_decode_prog(ms)
        self._ensure_fused_head_prog()

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        """Return currently registered P5-1 programs managed by this executor."""
        out: dict[str, CompiledProgramHandle] = {}
        for ms, prog in sorted(self._llla_decode_progs.items()):
            if prog.is_registered:
                key = "p5_llla_block_decode" if ms == self._max_seq else f"p5_llla_block_decode_ms{ms}"
                out[key] = prog
        if self._fused_head_prog is not None and self._fused_head_prog.is_registered:
            out["p5_fused_final_norm_lm_head_t1"] = self._fused_head_prog
        return out

    def _validate_gdn_resident(self, w: ResidentGdnLayerWeights) -> ResidentGdnLayerWeights:
        _validate_resident_norm_weights(w.norms, self._config.hidden_size)
        _validate_resident_gdn_weights(w.linear_attn, self._config.gdn_config)
        _validate_resident_mlp_weights(w.mlp, self._config)
        return w

    def _validate_attn_resident(self, w: ResidentAttnLayerWeights) -> ResidentAttnLayerWeights:
        _validate_resident_norm_weights(w.norms, self._config.hidden_size)
        validate_attn_weight_handles(w.self_attn, self._config)
        _validate_resident_mlp_weights(w.mlp, self._config)
        return w

    def run_llla_block_decode_step(
        self,
        x_buf: BufferHandle,
        gdn_weights: tuple[ResidentGdnLayerWeights, ResidentGdnLayerWeights, ResidentGdnLayerWeights],
        attn_weights: ResidentAttnLayerWeights,
        *,
        gdn_conv_states: tuple[BufferHandle, BufferHandle, BufferHandle],
        gdn_recurrent_states: tuple[BufferHandle, BufferHandle, BufferHandle],
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        seq_pos: int,
        out_buf: BufferHandle | None = None,
    ) -> tuple[BufferHandle, ExecutionResult]:
        """Run one 4-layer (GDN, GDN, GDN, FullAttn) T=1 decode block in 1 host launch."""
        self._require_open()
        c = self._config
        g = c.gdn_config
        _validate_handle(x_buf, "x_buf", (1, c.hidden_size), "bf16")
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        if not isinstance(k_cache, BufferHandle) or len(k_cache.shape) != 3 or int(k_cache.shape[0]) <= 0:
            raise UnsupportedShapeError(
                f"k_cache must have shape [max_seq>0, {c.num_key_value_heads}, {c.head_dim}]"
            )
        ms = int(k_cache.shape[0])
        if seq_pos >= ms:
            raise UnsupportedShapeError(f"KV cache capacity exceeded: seq_pos={seq_pos} >= max_seq={ms}")
        kv_shape = (ms, c.num_key_value_heads, c.head_dim)
        _validate_handle(k_cache, "k_cache", kv_shape, "bf16")
        _validate_handle(v_cache, "v_cache", kv_shape, "bf16")

        conv_shape = (g.linear_conv_kernel_dim - 1, g.qkv_width)
        rec_shape = (g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim)
        for i in range(3):
            self._validate_gdn_resident(gdn_weights[i])
            _validate_handle(gdn_conv_states[i], f"g{i}_conv_state", conv_shape, "fp32")
            _validate_handle(gdn_recurrent_states[i], f"g{i}_recurrent_state", rec_shape, "fp32")
        self._validate_attn_resident(attn_weights)

        io = self._ensure_io_buffers()
        if out_buf is None:
            target_out = io.hidden_b if x_buf is io.hidden_a else io.hidden_a
        else:
            _validate_handle(out_buf, "out_buf", (1, c.hidden_size), "bf16")
            target_out = out_buf
        if x_buf is target_out:
            raise UnsupportedShapeError("out_buf must be distinct from x_buf for 1-launch LLLA block")

        inv_freq_h = self._ensure_inv_freq()
        prog = self._ensure_llla_decode_prog(ms)

        run_inputs: list[BufferHandle | int] = [x_buf]
        for i in range(3):
            gw = gdn_weights[i]
            run_inputs.extend(
                [
                    gw.norms.input_layernorm,
                    gw.linear_attn.in_proj_qkv,
                    gw.linear_attn.in_proj_z,
                    gw.linear_attn.in_proj_a,
                    gw.linear_attn.in_proj_b,
                    gw.linear_attn.conv1d_weight,
                    gw.linear_attn.a_log,
                    gw.linear_attn.dt_bias,
                    gw.linear_attn.norm_weight,
                    gw.linear_attn.out_proj,
                    gw.norms.post_attention_layernorm,
                    gw.mlp.gate_proj,
                    gw.mlp.up_proj,
                    gw.mlp.down_proj,
                    gdn_conv_states[i],
                    gdn_recurrent_states[i],
                ]
            )
        run_inputs.extend(
            [
                attn_weights.norms.input_layernorm,
                attn_weights.self_attn.q_proj,
                attn_weights.self_attn.k_proj,
                attn_weights.self_attn.v_proj,
                attn_weights.self_attn.o_proj,
                attn_weights.self_attn.q_norm,
                attn_weights.self_attn.k_norm,
                inv_freq_h,
                attn_weights.norms.post_attention_layernorm,
                attn_weights.mlp.gate_proj,
                attn_weights.mlp.up_proj,
                attn_weights.mlp.down_proj,
                seq_pos,
                k_cache,
                v_cache,
            ]
        )

        t0 = time.perf_counter()
        res = self._backend.run(prog, run_inputs, [target_out])
        return target_out, ExecutionResult(
            outputs={"out": target_out},
            host_time_ms=(time.perf_counter() - t0) * 1000.0,
            device_time_ms=res.device_time_ms,
            copy_bytes_h2d=int(res.copy_bytes_h2d),
            copy_bytes_d2h=int(res.copy_bytes_d2h),
            metadata={
                "mode": "p5_llla_block_decode_t1",
                "seq_pos": seq_pos,
                "launch_count": 1,
                "programs": (prog.program_id,),
            },
            profile=res.profile,
        )

    def forward_llla_blocks_resident(
        self,
        x_buf: BufferHandle,
        layer_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
        state: HybridDeviceState,
        *,
        out_buf: BufferHandle | None = None,
        advance_seq_pos: bool = True,
    ) -> tuple[BufferHandle, ExecutionResult]:
        """Execute all LLLA blocks (T=1 decode) cleanly on device with zero inter-layer copies."""
        self._require_open()
        if not state.is_valid:
            raise BackendError(f"HybridDeviceState is invalid: {state.invalid_reason}")
        if state.layer_types != self._config.layer_types:
            raise UnsupportedShapeError("HybridDeviceState layer_types mismatch")
        if len(layer_weights) != len(state.layer_types):
            raise UnsupportedShapeError(
                f"Expected {len(state.layer_types)} layers, got {len(layer_weights)}"
            )
        blocks = partition_llla_blocks(state.layer_types)
        if state.seq_pos + 1 > state.max_seq:
            state.is_valid = False
            state.invalid_reason = (
                f"KV cache capacity exceeded: seq_pos={state.seq_pos} + 1 > max_seq={state.max_seq}"
            )
            raise UnsupportedShapeError(state.invalid_reason)

        hs = self._config.hidden_size
        _validate_handle(x_buf, "x_buf", (1, hs), "bf16")
        self.prepare(max_seq=state.max_seq)
        io = self._ensure_io_buffers()
        if out_buf is not None:
            _validate_handle(out_buf, "out_buf", (1, hs), "bf16")

        cur_in = x_buf
        t0 = time.perf_counter()
        h2d_total = 0
        d2h_total = 0
        launches = 0
        try:
            n_blocks = len(blocks)
            for b_idx, (l0, l1, l2, l3) in enumerate(blocks):
                w0 = layer_weights[l0]
                w1 = layer_weights[l1]
                w2 = layer_weights[l2]
                w3 = layer_weights[l3]
                if not isinstance(w0, ResidentGdnLayerWeights):
                    raise TypeError(f"Layer {l0} must be ResidentGdnLayerWeights")
                if not isinstance(w1, ResidentGdnLayerWeights):
                    raise TypeError(f"Layer {l1} must be ResidentGdnLayerWeights")
                if not isinstance(w2, ResidentGdnLayerWeights):
                    raise TypeError(f"Layer {l2} must be ResidentGdnLayerWeights")
                if not isinstance(w3, ResidentAttnLayerWeights):
                    raise TypeError(f"Layer {l3} must be ResidentAttnLayerWeights")

                is_last = b_idx == n_blocks - 1
                if is_last and out_buf is not None and out_buf is not cur_in:
                    next_out = out_buf
                else:
                    next_out = io.hidden_b if cur_in is io.hidden_a else io.hidden_a

                cur_in, r_blk = self.run_llla_block_decode_step(
                    cur_in,
                    (w0, w1, w2),
                    w3,
                    gdn_conv_states=(
                        state.gdn_conv_states[l0],
                        state.gdn_conv_states[l1],
                        state.gdn_conv_states[l2],
                    ),
                    gdn_recurrent_states=(
                        state.gdn_recurrent_states[l0],
                        state.gdn_recurrent_states[l1],
                        state.gdn_recurrent_states[l2],
                    ),
                    k_cache=state.attn_k_caches[l3],
                    v_cache=state.attn_v_caches[l3],
                    seq_pos=state.seq_pos,
                    out_buf=next_out,
                )
                h2d_total += int(r_blk.copy_bytes_h2d)
                d2h_total += int(r_blk.copy_bytes_d2h)
                launches += int(r_blk.metadata.get("launch_count", 1))

            if advance_seq_pos:
                state.seq_pos += 1

            return cur_in, ExecutionResult(
                outputs={"out": cur_in},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "p5_llla_blocks_resident",
                    "block_count": n_blocks,
                    "layer_count": len(state.layer_types),
                    "launch_count": launches,
                    "inter_layer_h2d_bytes": h2d_total,
                    "inter_layer_d2h_bytes": d2h_total,
                    "seq_pos_after": state.seq_pos,
                },
            )
        except Exception as exc:
            state.is_valid = False
            state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def fused_final_norm_lm_head(
        self,
        x_buf: BufferHandle,
        final_norm_weight: BufferHandle,
        lm_head_weight: BufferHandle,
        *,
        out: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run T=1 fused zero-centered RMSNorm + LM Head projection in 1 host launch."""
        self._require_open()
        c = self._config
        _validate_handle(x_buf, "x_buf", (1, c.hidden_size), "bf16")
        _validate_handle(final_norm_weight, "final_norm_weight", (c.hidden_size,), "bf16")
        _validate_handle(
            lm_head_weight, "lm_head_weight", (c.vocab_size, c.hidden_size), "bf16"
        )
        io = self._ensure_io_buffers()
        if out is not None:
            _validate_handle(out, "out", (1, c.vocab_size), self._lm_head_out_dtype)
            out_buf = out
        else:
            out_buf = io.logits_t1

        prog = self._ensure_fused_head_prog()
        t0 = time.perf_counter()
        res = self._backend.run(prog, [x_buf, final_norm_weight, lm_head_weight], [out_buf])
        h2d_b = int(res.copy_bytes_h2d)
        d2h_b = int(res.copy_bytes_d2h)

        if return_device_buffer:
            result: torch.Tensor | BufferHandle = out_buf
        else:
            logits_host = to_host_torch_tensor(
                self._backend.copy_d2h(out_buf),
                expected_shape=(1, c.vocab_size),
                expected_dtype=self._lm_head_out_dtype,
            )
            d2h_b += int(logits_host.numel() * logits_host.element_size())
            result = logits_host

        return result, ExecutionResult(
            outputs={"logits": result},
            host_time_ms=(time.perf_counter() - t0) * 1000.0,
            device_time_ms=res.device_time_ms,
            copy_bytes_h2d=h2d_b,
            copy_bytes_d2h=d2h_b,
            metadata={
                "mode": "p5_fused_final_norm_lm_head_t1",
                "launch_count": 1,
                "programs": (prog.program_id,),
            },
            profile=res.profile,
        )

    def close(self) -> None:
        """Release buffers and unregister executor programs."""
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                if self._io_buffers is not None:
                    for h in self._io_buffers.all_handles():
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
                if self._inv_freq is not None and self._inv_freq.is_valid:
                    try:
                        self._backend.free_buffer(self._inv_freq)
                    except Exception:
                        pass
                for prog in self.registered_programs().values():
                    if prog.is_registered:
                        try:
                            self._backend.unregister(prog)
                        except Exception:
                            pass
        finally:
            self._io_buffers = None
            self._inv_freq = None
            self._llla_decode_progs.clear()
            self._fused_head_prog = None
            self._closed = True
            if self._owns_backend:
                self._backend.close()


__all__ = [
    "LLLA_PATTERN",
    "PyPTOLLLABlockExecutor",
    "fused_final_norm_lm_head_program_id",
    "llla_block_program_id",
    "make_fused_final_norm_lm_head_kernel",
    "make_llla_block_decode_kernel",
    "partition_llla_blocks",
]
