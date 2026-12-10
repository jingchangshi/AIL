"""Composite full decoder layer execution for Ascend950 (P2-PERF).

Collapses each complete GDN Decoder Layer (``in_norm + GDN + res1 + post_norm + FFN + res2``)
and Full Attention Decoder Layer (``in_norm + Attn + res1 + post_norm + FFN + res2``) into a
single multi-stage ``@pl.jit`` program per execution mode (``T=1`` Decode and ``T_chunk=64``
Prefill with dynamic ``valid_t`` and ``seq_pos`` scalars), swapping per-layer ``BufferHandle``
weights and state buffers across all 64 layers with zero recompilation.

On ``tensormap_and_ringbuffer``, GDN Decoder Layer Prefill uses a verified 2-program split
(``conv_norm_gate`` -> ``delta_rule_ffn`` across resident HBM scratch tensors) because a
single-program GDN prefill graph exposes a non-deterministic TMR runtime race across
conv/norm/delta/FFN stages; ``percounter`` and ``host_build_graph`` execute GDN prefill
deterministically in 1 launch, and Decode + FullAttn Prefill use 1 launch on all 3 runtimes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time
from weakref import WeakKeyDictionary, WeakValueDictionary

import pypto.language as pl
import torch

from ail.backends.pypto.attn_block import (
    ATTN_DECODE_KV_TILE,
    ATTN_DECODE_Q_TILE,
    ATTN_KV_TILE,
    ATTN_PREFILL_CHUNK_TOKENS,
    ATTN_Q_TILE,
    make_rope_inv_freq_tensor,
    validate_attn_a5_config,
)
from ail.backends.pypto.attn_runner import AttnWeightHandles, validate_attn_weight_handles
from ail.backends.pypto.backend import PyPTOBackend, _resolve_runtime_name
from ail.backends.pypto.decoder_layer import (
    HybridDeviceState,
    ResidentAttnLayerWeights,
    ResidentDecoderNormWeights,
    ResidentGdnLayerWeights,
    alloc_decoder_layer_weights,
    free_resident_layer_weights,
)
from ail.backends.pypto.dtypes import (
    A5_CUBE_FRACTAL_ALIGN,
    normalize_dtype_name,
    to_host_torch_tensor,
)
from ail.backends.pypto.gdn_decode import _select_dv_tile
from ail.backends.pypto.gdn_prefill import BLOCK_TILE, CHUNK_TILE
from ail.backends.pypto.gdn_runner import ResidentGdnWeights
from ail.backends.pypto.mlp_norm import ResidentMlpWeights, _validate_resident_mlp_weights
from ail.backends.pypto.p2_contracts import DEFAULT_P2_MAX_SEQ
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
    InvalidBufferHandleError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_weights import AttnDecoderLayerWeights, GdnDecoderLayerWeights

_AIV_LANES = 2
_LANE_ROWS_GDN = CHUNK_TILE // _AIV_LANES
_ND_IN = BLOCK_TILE.bit_length() - 2
_SUPPORTED_RUNTIMES: tuple[str, ...] = (
    "tensormap_and_ringbuffer",
    "percounter",
    "host_build_graph",
)

_COMPILED_LAYER_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()


def _ceil_align(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


def _backend_runtime_name(backend: PyPTOBackend) -> str:
    raw_rt = getattr(backend, "_runtime_name", None)
    if isinstance(raw_rt, str) and raw_rt.strip():
        return _resolve_runtime_name(raw_rt)
    target = getattr(backend, "target", None) or getattr(backend, "_target", None)
    if target is not None and hasattr(target, "runtime_kind"):
        return _resolve_runtime_name(str(target.runtime_kind))
    raise CompilationError("Unable to determine PyPTOBackend runtime")


def _validate_gdn_layer_a5_config(cfg: Qwen38FullConfig) -> Qwen38GdnConfig:
    gdn_cfg = cfg.gdn_config
    if cfg.hidden_size % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"A5 GDN decoder layer requires hidden_size % 16 == 0, got {cfg.hidden_size}"
        )
    if cfg.intermediate_size % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"A5 GDN decoder layer requires intermediate_size % 16 == 0, got {cfg.intermediate_size}"
        )
    if gdn_cfg.linear_value_head_dim % (2 * A5_CUBE_FRACTAL_ALIGN) != 0:
        raise UnsupportedShapeError(
            f"A5 GDN prefill requires linear_value_head_dim % 32 == 0, got {gdn_cfg.linear_value_head_dim}"
        )
    if gdn_cfg.linear_key_head_dim % (2 * A5_CUBE_FRACTAL_ALIGN) != 0:
        raise UnsupportedShapeError(
            f"A5 GDN prefill requires linear_key_head_dim % 32 == 0, got {gdn_cfg.linear_key_head_dim}"
        )
    if gdn_cfg.linear_num_value_heads % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"A5 GDN prefill requires linear_num_value_heads % 16 == 0, got {gdn_cfg.linear_num_value_heads}"
        )
    if gdn_cfg.linear_conv_kernel_dim < 2:
        raise UnsupportedShapeError(
            f"linear_conv_kernel_dim must be >= 2, got {gdn_cfg.linear_conv_kernel_dim}"
        )
    return gdn_cfg


def _float_id(value: float) -> str:
    return f"{float(value):.17g}".replace("-", "m").replace("+", "p").replace(".", "d")


def _config_tag(cfg: Qwen38FullConfig) -> str:
    g = cfg.gdn_config
    return (
        f"h{cfg.hidden_size}_i{cfg.intermediate_size}"
        f"_hq{cfg.num_attention_heads}_hkv{cfg.num_key_value_heads}_da{cfg.head_dim}_rot{cfg.rotary_dim}"
        f"_hv{g.linear_num_value_heads}_hk{g.linear_num_key_heads}_dk{g.linear_key_head_dim}"
        f"_dv{g.linear_value_head_dim}_k{g.linear_conv_kernel_dim}"
        f"_zc{int(cfg.zero_centered_rmsnorm)}_gate{int(cfg.attn_output_gate)}"
        f"_eps{_float_id(cfg.rms_norm_eps)}_geps{_float_id(g.rms_norm_eps)}"
        f"_th{_float_id(cfg.rope_theta)}_prf{_float_id(cfg.partial_rotary_factor)}"
    )


def _validate_handle(
    handle: BufferHandle,
    name: str,
    expected_shape: tuple[int, ...],
    expected_dtype: str,
) -> BufferHandle:
    if not isinstance(handle, BufferHandle):
        raise TypeError(f"{name} must be a BufferHandle, got {type(handle).__name__}")
    if not handle.is_valid:
        raise InvalidBufferHandleError(f"{name} BufferHandle {handle.handle_id!r} is freed/invalid")
    if tuple(handle.shape) != expected_shape:
        raise UnsupportedShapeError(
            f"{name} must have shape {expected_shape}, got {tuple(handle.shape)}"
        )
    if normalize_dtype_name(handle.dtype) != normalize_dtype_name(expected_dtype):
        raise UnsupportedShapeError(
            f"{name} must have dtype {expected_dtype!r}, got {handle.dtype!r}"
        )
    return handle


def _validate_resident_norm_weights(
    norms: ResidentDecoderNormWeights,
    hidden_size: int,
) -> ResidentDecoderNormWeights:
    _validate_handle(norms.input_layernorm, "norms.input_layernorm", (hidden_size,), "bf16")
    _validate_handle(
        norms.post_attention_layernorm, "norms.post_attention_layernorm", (hidden_size,), "bf16"
    )
    return norms


def _validate_resident_gdn_weights(
    weights: ResidentGdnWeights,
    cfg: Qwen38GdnConfig,
) -> ResidentGdnWeights:
    h = cfg.linear_num_value_heads
    d = cfg.linear_value_head_dim
    hidden = cfg.hidden_size
    qkv = cfg.qkv_width
    val = cfg.value_width
    k_dim = cfg.linear_conv_kernel_dim
    _validate_handle(weights.in_proj_qkv, "in_proj_qkv", (qkv, hidden), "bf16")
    _validate_handle(weights.in_proj_z, "in_proj_z", (val, hidden), "bf16")
    _validate_handle(weights.in_proj_a, "in_proj_a", (h, hidden), "bf16")
    _validate_handle(weights.in_proj_b, "in_proj_b", (h, hidden), "bf16")
    _validate_handle(weights.conv1d_weight, "conv1d_weight", (qkv, 1, k_dim), "bf16")
    _validate_handle(weights.a_log, "a_log", (h,), "bf16")
    _validate_handle(weights.dt_bias, "dt_bias", (h,), "bf16")
    _validate_handle(weights.norm_weight, "norm_weight", (d,), "bf16")
    _validate_handle(weights.out_proj, "out_proj", (hidden, val), "bf16")
    return weights


def make_attn_decoder_layer_decode_kernel(
    cfg: Qwen38FullConfig,
    *,
    max_seq: int,
    inline: bool = False,
    name_prefix: str = "",
) -> Callable[..., object]:
    """Build 1-launch @pl.jit DAG (or @pl.jit.inline subgraph) for T=1 FullAttn Decoder Layer."""
    validate_attn_a5_config(cfg)
    _validate_positive_int("max_seq", max_seq)
    if cfg.intermediate_size % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"intermediate_size must be multiple of {A5_CUBE_FRACTAL_ALIGN}, got {cfg.intermediate_size}"
        )

    hs = cfg.hidden_size
    inter_dim = cfg.intermediate_size
    eps_f = float(cfg.rms_norm_eps)
    inv_hs = 1.0 / float(hs)
    zero_centered = bool(cfg.zero_centered_rmsnorm)

    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    grp = cfg.gqa_groups
    d = cfg.head_dim
    rot_dim = cfg.rotary_dim
    half_rot = rot_dim // 2
    pass_dim = d - rot_dim
    q_w = cfg.q_width
    qg_w = cfg.q_gate_width
    kv_w = cfg.kv_width
    q_stride = 2 * d if cfg.attn_output_gate else d
    has_gate = bool(cfg.attn_output_gate)
    inv_d = 1.0 / float(d)
    scaling = float(d ** -0.5)

    m_t = A5_CUBE_FRACTAL_ALIGN
    k_hs = math.gcd(256, hs)
    k_hs_steps = hs // k_hs
    k_qw = math.gcd(256, q_w)
    k_qw_steps = q_w // k_qw
    k_inter = math.gcd(256, inter_dim)
    k_inter_steps = inter_dim // k_inter
    n_q = math.gcd(128, qg_w)
    n_kv = math.gcd(128, kv_w)
    n_hs = math.gcd(128, hs)
    n_inter = math.gcd(128, inter_dim)
    h_norm_tile = math.gcd(512, hs)
    n_h_norm = hs // h_norm_tile
    sub_rows = 8
    sub_cols = h_norm_tile // sub_rows
    hq_pad = _ceil_align(hq, 8)
    hkv_pad = _ceil_align(hkv, 8)
    q_tile = ATTN_DECODE_Q_TILE
    kv_tile = ATTN_DECODE_KV_TILE
    lane_rows = q_tile // _AIV_LANES
    hint_in_norm = f"{name_prefix}attn_dec_in_norm"
    hint_q_proj = f"{name_prefix}attn_dec_q_proj"
    hint_k_proj = f"{name_prefix}attn_dec_k_proj"
    hint_v_proj = f"{name_prefix}attn_dec_v_proj"
    hint_qkn_rope = f"{name_prefix}attn_dec_qkn_rope_kv"
    hint_gqa = f"{name_prefix}attn_dec_gqa"
    hint_o_proj = f"{name_prefix}attn_dec_o_proj_res1"
    hint_post_norm = f"{name_prefix}attn_dec_post_norm"
    hint_ffn_gu = f"{name_prefix}attn_dec_ffn_gu"
    hint_ffn_down = f"{name_prefix}attn_dec_ffn_down_res2"

    @pl.jit.inline
    def _attn_decoder_layer_decode_inline(
        x: pl.Tensor[[1, hs], pl.BF16],
        in_ln_w: pl.Tensor[[hs], pl.BF16],
        q_proj_w: pl.Tensor[[qg_w, hs], pl.BF16],
        k_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        v_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        o_proj_w: pl.Tensor[[hs, q_w], pl.BF16],
        q_norm_w: pl.Tensor[[d], pl.BF16],
        k_norm_w: pl.Tensor[[d], pl.BF16],
        inv_freq: pl.Tensor[[1, half_rot], pl.FP32],
        post_ln_w: pl.Tensor[[hs], pl.BF16],
        w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        seq_pos: pl.Scalar[pl.INT32],
        k_cache: pl.Tensor[[max_seq, hkv, d], pl.BF16],
        v_cache: pl.Tensor[[max_seq, hkv, d], pl.BF16],
        out: pl.Tensor[[1, hs], pl.BF16],
    ) -> tuple[
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[1, hs], pl.BF16],
    ]:
        normed = pl.create_tensor([1, hs], dtype=pl.BF16)
        q_gate = pl.create_tensor([1, qg_w], dtype=pl.BF16)
        k_raw = pl.create_tensor([1, kv_w], dtype=pl.BF16)
        v_raw = pl.create_tensor([1, kv_w], dtype=pl.BF16)
        q_rot = pl.create_tensor([1, q_w], dtype=pl.BF16)
        attn_o = pl.create_tensor([1, q_w], dtype=pl.BF16)
        res1 = pl.create_tensor([1, hs], dtype=pl.BF16)
        normed2 = pl.create_tensor([1, hs], dtype=pl.BF16)
        ffn_act = pl.create_tensor([1, inter_dim], dtype=pl.BF16)

        in_w_2d = pl.reshape(in_ln_w, [1, hs])
        for blk in pl.spmd(1, name_hint=hint_in_norm):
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
                inv_rms1 = pl.reshape(
                    pl.rsqrt(
                        pl.add(pl.mul(pl.reshape(pl.row_sum(sq_8x8), [1, sub_rows]), inv_hs), eps_f),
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
                        pl.cast(in_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                        [sub_rows, sub_cols],
                    )
                    if zero_centered:
                        sc1 = pl.add(w_r, 1.0)
                    else:
                        sc1 = w_r
                    normed[0:1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(pl.mul(pl.row_expand_mul(xf_r, inv_rms1), sc1), target_type=pl.BF16, mode="rint"),
                        [1, h_norm_tile],
                    )

        for blk in pl.spmd(
            qg_w // n_q,
            name_hint=hint_q_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_q
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            acc_q = pl.matmul(
                xv0,
                pl.slice(q_proj_w, [n_q, k_hs], [n0, 0], valid_shape=[n_q, k_hs], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_q = pl.matmul_acc(
                    acc_q,
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                    pl.slice(q_proj_w, [n_q, k_hs], [n0, k0], valid_shape=[n_q, k_hs], clamp=True),
                    b_trans=True,
                )
            q_gate = pl.assemble(
                q_gate, pl.set_validshape(pl.cast(acc_q, pl.BF16, mode="rint"), 1, n_q), [0, n0]
            )

        for blk in pl.spmd(
            kv_w // n_kv,
            name_hint=hint_k_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_kv
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            acc_k = pl.matmul(
                xv0,
                pl.slice(k_proj_w, [n_kv, k_hs], [n0, 0], valid_shape=[n_kv, k_hs], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_k = pl.matmul_acc(
                    acc_k,
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                    pl.slice(k_proj_w, [n_kv, k_hs], [n0, k0], valid_shape=[n_kv, k_hs], clamp=True),
                    b_trans=True,
                )
            k_raw = pl.assemble(
                k_raw, pl.set_validshape(pl.cast(acc_k, pl.BF16, mode="rint"), 1, n_kv), [0, n0]
            )

        for blk in pl.spmd(
            kv_w // n_kv,
            name_hint=hint_v_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_kv
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            acc_v = pl.matmul(
                xv0,
                pl.slice(v_proj_w, [n_kv, k_hs], [n0, 0], valid_shape=[n_kv, k_hs], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_v = pl.matmul_acc(
                    acc_v,
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                    pl.slice(v_proj_w, [n_kv, k_hs], [n0, k0], valid_shape=[n_kv, k_hs], clamp=True),
                    b_trans=True,
                )
            v_raw = pl.assemble(
                v_raw, pl.set_validshape(pl.cast(acc_v, pl.BF16, mode="rint"), 1, n_kv), [0, n0]
            )

        qg_2d = pl.reshape(q_gate, [hq, q_stride])
        k_2d = pl.reshape(k_raw, [hkv, d])
        v_2d = pl.reshape(v_raw, [hkv, d])
        q_rot_2d = pl.reshape(q_rot, [hq, d])
        kc_2d = pl.reshape(k_cache, [max_seq * hkv, d])
        vc_2d = pl.reshape(v_cache, [max_seq * hkv, d])
        qw_2d = pl.reshape(q_norm_w, [1, d])
        kw_2d = pl.reshape(k_norm_w, [1, d])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint=hint_qkn_rope):
            qw_f = pl.cast(pl.load(qw_2d, [0, 0], [1, d]), target_type=pl.FP32)
            kw_f = pl.cast(pl.load(kw_2d, [0, 0], [1, d]), target_type=pl.FP32)
            if zero_centered:
                qw = pl.add(qw_f, 1.0)
                kw = pl.add(kw_f, 1.0)
            else:
                qw = qw_f
                kw = kw_f
            freqs = pl.mul(pl.load(inv_freq, [0, 0], [1, half_rot]), pl.cast(seq_pos, target_type=pl.FP32))
            cos_r = pl.cast(
                pl.cast(pl.cos(freqs), target_type=pl.BF16, mode="rint"), target_type=pl.FP32
            )
            sin_r = pl.cast(
                pl.cast(pl.sin(freqs), target_type=pl.BF16, mode="rint"), target_type=pl.FP32
            )

            qf = pl.cast(pl.load(qg_2d, [0, 0], [hq_pad, d], valid_shape=[hq, d], clamp=True), target_type=pl.FP32)
            q_inv = pl.tile.rsqrt(
                pl.add(pl.mul(pl.tile.row_sum(pl.mul(qf, qf), pl.tile.create([hq_pad, d], dtype=pl.FP32)), inv_d), eps_f),
                pl.tile.create([hq_pad, 1], dtype=pl.FP32),
                high_precision=True,
            )
            q_normed = pl.col_expand_mul(pl.row_expand_mul(qf, q_inv), qw)
            for qh in pl.range(hq):
                q_lo = pl.tile.slice(q_normed, [1, half_rot], [qh, 0])
                q_hi = pl.tile.slice(q_normed, [1, half_rot], [qh, half_rot])
                q_row = pl.tile.create([1, d], dtype=pl.BF16)
                q_row = pl.assemble(
                    q_row,
                    pl.cast(pl.sub(pl.mul(q_lo, cos_r), pl.mul(q_hi, sin_r)), target_type=pl.BF16, mode="rint"),
                    [0, 0],
                )
                q_row = pl.assemble(
                    q_row,
                    pl.cast(pl.add(pl.mul(q_hi, cos_r), pl.mul(q_lo, sin_r)), target_type=pl.BF16, mode="rint"),
                    [0, half_rot],
                )
                if pass_dim > 0:
                    q_row = pl.assemble(
                        q_row,
                        pl.cast(pl.tile.slice(q_normed, [1, pass_dim], [qh, rot_dim]), target_type=pl.BF16, mode="rint"),
                        [0, rot_dim],
                    )
                q_rot_2d = pl.store(q_row, [qh, 0], q_rot_2d)

            kf = pl.cast(pl.load(k_2d, [0, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True), target_type=pl.FP32)
            k_inv = pl.tile.rsqrt(
                pl.add(pl.mul(pl.tile.row_sum(pl.mul(kf, kf), pl.tile.create([hkv_pad, d], dtype=pl.FP32)), inv_d), eps_f),
                pl.tile.create([hkv_pad, 1], dtype=pl.FP32),
                high_precision=True,
            )
            k_normed = pl.col_expand_mul(pl.row_expand_mul(kf, k_inv), kw)
            kv_dst_row = seq_pos * hkv
            for kh in pl.range(hkv):
                k_lo = pl.tile.slice(k_normed, [1, half_rot], [kh, 0])
                k_hi = pl.tile.slice(k_normed, [1, half_rot], [kh, half_rot])
                k_row = pl.tile.create([1, d], dtype=pl.BF16)
                k_row = pl.assemble(
                    k_row,
                    pl.cast(pl.sub(pl.mul(k_lo, cos_r), pl.mul(k_hi, sin_r)), target_type=pl.BF16, mode="rint"),
                    [0, 0],
                )
                k_row = pl.assemble(
                    k_row,
                    pl.cast(pl.add(pl.mul(k_hi, cos_r), pl.mul(k_lo, sin_r)), target_type=pl.BF16, mode="rint"),
                    [0, half_rot],
                )
                if pass_dim > 0:
                    k_row = pl.assemble(
                        k_row,
                        pl.cast(pl.tile.slice(k_normed, [1, pass_dim], [kh, rot_dim]), target_type=pl.BF16, mode="rint"),
                        [0, rot_dim],
                    )
                kc_2d = pl.store(k_row, [kv_dst_row + kh, 0], kc_2d)

            v_t = pl.load(v_2d, [0, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True)
            vc_2d = pl.store(pl.set_validshape(v_t, hkv, d), [kv_dst_row, 0], vc_2d)

        attn_o_2d = pl.reshape(attn_o, [hq, d])
        kv_len = seq_pos + 1
        n_kv_blocks = (kv_len + kv_tile - 1) // kv_tile
        for kh in pl.spmd(
            hkv,
            name_hint=hint_gqa,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            q_head0 = kh * grp
            q_blk = pl.create_tile([q_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
            for qr in pl.range(grp):
                q_blk = pl.gather_row(q_blk, q_rot_2d, [qr, 0], [q_head0 + qr, 0], [1, d])

            for _l0 in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.NONE):
                seed_tmp = pl.tile.create([lane_rows, 8], dtype=pl.FP32)
                m0 = pl.tile.row_max(pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=-1e30), seed_tmp)
                l0 = pl.tile.row_sum(pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=0.0), seed_tmp)
                o0 = pl.tile.full([lane_rows, d], dtype=pl.FP32, value=0.0)
            _ = _l0

            for kb, (m_cur, l_cur, o_cur) in pl.range(0, n_kv_blocks, init_values=(m0, l0, o0)):
                kv0 = kb * kv_tile
                k_blk = pl.create_tile([kv_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
                v_blk = pl.create_tile([kv_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
                for kr in pl.range(kv_tile):
                    k_pos_r = pl.min(kv0 + kr, kv_len - 1)
                    src_row = k_pos_r * hkv + kh
                    k_blk = pl.gather_row(k_blk, kc_2d, [kr, 0], [src_row, 0], [1, d])
                    v_blk = pl.gather_row(v_blk, vc_2d, [kr, 0], [src_row, 0], [1, d])

                qk = pl.matmul(q_blk, pl.tile.transpose_view(k_blk), out_dtype=pl.FP32)
                for _l1 in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    valid_cols = pl.max(0, pl.min(kv_tile, kv_len - kv0))
                    mask_row_f32 = pl.cast(
                        pl.tile.tri(
                            pl.cast(valid_cols - 1, target_type=pl.INT32),
                            [1, kv_tile],
                            dtype=pl.INT32,
                            upper=False,
                        ),
                        target_type=pl.FP32,
                    )
                    mask_f32 = pl.col_expand_mul(
                        pl.tile.full([lane_rows, kv_tile], dtype=pl.FP32, value=1.0), mask_row_f32
                    )
                    scores = pl.add(
                        pl.mul(pl.aiv_shard(qk), scaling), pl.mul(pl.add(mask_f32, -1.0), 1e30)
                    )
                    s_tmp = pl.tile.create([lane_rows, kv_tile], dtype=pl.FP32)
                    m_new = pl.maximum(m_cur, pl.tile.row_max(scores, s_tmp))
                    p_masked = pl.mul(pl.exp(pl.row_expand_sub(scores, m_new)), mask_f32)
                    l_new = pl.add(
                        pl.mul(l_cur, pl.exp(pl.sub(m_cur, m_new))), pl.tile.row_sum(p_masked, s_tmp)
                    )
                    p_full = pl.aic_gather(pl.cast(p_masked, target_type=pl.BF16, mode="rint"))
                _ = _l1

                pv = pl.matmul(p_full, v_blk, out_dtype=pl.FP32)
                for _l2 in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    o_new = pl.add(pl.row_expand_mul(o_cur, pl.exp(pl.sub(m_cur, m_new))), pl.aiv_shard(pv))
                _ = _l2
                m_cur, l_cur, o_cur = pl.yield_(m_new, l_new, o_new)

            for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                r0 = lane * lane_rows
                if r0 < grp:
                    o_norm = pl.row_expand_div(o_cur, pl.add(l_cur, 1e-12))
                    if has_gate:
                        g_tile = pl.create_tile([lane_rows, d], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                        for rr in pl.range(lane_rows):
                            if r0 + rr < grp:
                                g_tile = pl.gather_row(
                                    g_tile, qg_2d, [rr, 0], [q_head0 + r0 + rr, d], [1, d]
                                )
                        sig_g = pl.recip(
                            pl.add(pl.exp(pl.neg(pl.cast(g_tile, target_type=pl.FP32))), 1.0),
                            high_precision=True,
                        )
                        o_final = pl.cast(pl.mul(o_norm, sig_g), target_type=pl.BF16, mode="rint")
                    else:
                        o_final = pl.cast(o_norm, target_type=pl.BF16, mode="rint")
                    for rr in pl.range(lane_rows):
                        if r0 + rr < grp:
                            attn_o_2d = pl.store(
                                pl.tile.slice(o_final, [1, d], [rr, 0]), [q_head0 + r0 + rr, 0], attn_o_2d
                            )

        for blk in pl.spmd(
            hs // n_hs,
            name_hint=hint_o_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs
            acc_o = pl.matmul(
                pl.slice(attn_o, [m_t, k_qw], [0, 0], valid_shape=[1, k_qw], clamp=True),
                pl.slice(o_proj_w, [n_hs, k_qw], [n0, 0], valid_shape=[n_hs, k_qw], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_qw_steps, stage=2):
                k0 = kb * k_qw
                acc_o = pl.matmul_acc(
                    acc_o,
                    pl.slice(attn_o, [m_t, k_qw], [0, k0], valid_shape=[1, k_qw], clamp=True),
                    pl.slice(o_proj_w, [n_hs, k_qw], [n0, k0], valid_shape=[n_hs, k_qw], clamp=True),
                    b_trans=True,
                )
            rv1 = pl.cast(
                pl.slice(x, [m_t, n_hs], [0, n0], valid_shape=[1, n_hs], clamp=True),
                target_type=pl.FP32,
            )
            # Truncate mixer output to BF16 before residual add to match x + mixer_out.to(x.dtype).
            acc_o_bf = pl.cast(pl.cast(acc_o, pl.BF16, mode="rint"), pl.FP32)
            res1 = pl.assemble(
                res1,
                pl.set_validshape(pl.cast(pl.add(acc_o_bf, rv1), pl.BF16, mode="rint"), 1, n_hs),
                [0, n0],
            )

        post_w_2d = pl.reshape(post_ln_w, [1, hs])
        for blk in pl.spmd(1, name_hint=hint_post_norm):
            if blk == 0:
                sq_8b = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r2 = pl.reshape(
                        pl.cast(res1[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                        [sub_rows, sub_cols],
                    )
                    sq_8b = pl.add(sq_8b, pl.reshape(pl.row_sum(pl.mul(xf_r2, xf_r2)), [1, sub_rows]))
                sq_8x8b = pl.col_expand_add(
                    pl.full([sub_rows, sub_rows], dtype=pl.FP32, value=0.0), sq_8b
                )
                inv_rms2 = pl.reshape(
                    pl.rsqrt(
                        pl.add(pl.mul(pl.reshape(pl.row_sum(sq_8x8b), [1, sub_rows]), inv_hs), eps_f),
                        high_precision=True,
                    ),
                    [sub_rows, 1],
                )
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r2 = pl.reshape(
                        pl.cast(res1[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                        [sub_rows, sub_cols],
                    )
                    w_r2 = pl.reshape(
                        pl.cast(post_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                        [sub_rows, sub_cols],
                    )
                    if zero_centered:
                        sc2 = pl.add(w_r2, 1.0)
                    else:
                        sc2 = w_r2
                    normed2[0:1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(pl.mul(pl.row_expand_mul(xf_r2, inv_rms2), sc2), target_type=pl.BF16, mode="rint"),
                        [1, h_norm_tile],
                    )

        for blk in pl.spmd(
            inter_dim // n_inter,
            name_hint=hint_ffn_gu,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_inter
            xv0 = pl.slice(normed2, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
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
                xv = pl.slice(normed2, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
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
            sig_ffn = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
            ffn_act = pl.assemble(
                ffn_act,
                pl.set_validshape(pl.cast(pl.mul(pl.mul(acc_g, sig_ffn), acc_u), pl.BF16, mode="rint"), 1, n_inter),
                [0, n0],
            )

        for blk in pl.spmd(
            hs // n_hs,
            name_hint=hint_ffn_down,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs
            acc_d = pl.matmul(
                pl.slice(ffn_act, [m_t, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_inter_steps, stage=2):
                k0 = kb * k_inter
                acc_d = pl.matmul_acc(
                    acc_d,
                    pl.slice(ffn_act, [m_t, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                    pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                    b_trans=True,
                )
            rv2 = pl.cast(
                pl.slice(res1, [m_t, n_hs], [0, n0], valid_shape=[1, n_hs], clamp=True),
                target_type=pl.FP32,
            )
            out = pl.assemble(
                out,
                pl.set_validshape(pl.cast(pl.add(acc_d, rv2), pl.BF16, mode="rint"), 1, n_hs),
                [0, n0],
            )

        return k_cache, v_cache, out

    if inline:
        return _attn_decoder_layer_decode_inline

    @pl.jit
    def attn_decoder_layer_decode(
        x: pl.Tensor[[1, hs], pl.BF16],
        in_ln_w: pl.Tensor[[hs], pl.BF16],
        q_proj_w: pl.Tensor[[qg_w, hs], pl.BF16],
        k_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        v_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        o_proj_w: pl.Tensor[[hs, q_w], pl.BF16],
        q_norm_w: pl.Tensor[[d], pl.BF16],
        k_norm_w: pl.Tensor[[d], pl.BF16],
        inv_freq: pl.Tensor[[1, half_rot], pl.FP32],
        post_ln_w: pl.Tensor[[hs], pl.BF16],
        w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        seq_pos: pl.Scalar[pl.INT32],
        k_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        v_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        out: pl.Out[pl.Tensor[[1, hs], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[1, hs], pl.BF16],
    ]:
        k_cache, v_cache, out = _attn_decoder_layer_decode_inline(
            x,
            in_ln_w,
            q_proj_w,
            k_proj_w,
            v_proj_w,
            o_proj_w,
            q_norm_w,
            k_norm_w,
            inv_freq,
            post_ln_w,
            w_gate,
            w_up,
            w_down,
            seq_pos,
            k_cache,
            v_cache,
            out,
        )
        return k_cache, v_cache, out

    return attn_decoder_layer_decode


def make_attn_decoder_layer_decode_inline(
    cfg: Qwen38FullConfig,
    *,
    max_seq: int,
    name_prefix: str = "",
) -> Callable[..., object]:
    """Build reusable @pl.jit.inline subgraph for T=1 FullAttn Decoder Layer."""
    return make_attn_decoder_layer_decode_kernel(
        cfg, max_seq=max_seq, inline=True, name_prefix=name_prefix
    )


def make_attn_decoder_layer_prefill_kernel(
    cfg: Qwen38FullConfig,
    *,
    chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
    max_seq: int,
) -> Callable[..., object]:
    """Build 1-launch @pl.jit DAG for FullAttn Decoder Layer Prefill chunks with `seq_pos` and `valid_t`."""
    validate_attn_a5_config(cfg)
    _validate_positive_int("chunk_tokens", chunk_tokens)
    _validate_positive_int("max_seq", max_seq)
    if chunk_tokens % ATTN_Q_TILE != 0:
        raise UnsupportedShapeError(
            f"chunk_tokens must be multiple of {ATTN_Q_TILE}, got {chunk_tokens}"
        )
    if cfg.intermediate_size % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"intermediate_size must be multiple of {A5_CUBE_FRACTAL_ALIGN}, got {cfg.intermediate_size}"
        )

    hs = cfg.hidden_size
    inter_dim = cfg.intermediate_size
    eps_f = float(cfg.rms_norm_eps)
    inv_hs = 1.0 / float(hs)
    zero_centered = bool(cfg.zero_centered_rmsnorm)

    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    grp = cfg.gqa_groups
    d = cfg.head_dim
    rot_dim = cfg.rotary_dim
    half_rot = rot_dim // 2
    pass_dim = d - rot_dim
    q_w = cfg.q_width
    qg_w = cfg.q_gate_width
    kv_w = cfg.kv_width
    q_stride = 2 * d if cfg.attn_output_gate else d
    has_gate = bool(cfg.attn_output_gate)
    inv_d = 1.0 / float(d)
    scaling = float(d ** -0.5)

    m_tile = min(64, chunk_tokens)
    m_blocks = chunk_tokens // m_tile
    k_hs = math.gcd(256, hs)
    k_hs_steps = hs // k_hs
    k_qw = math.gcd(256, q_w)
    k_qw_steps = q_w // k_qw
    k_inter = math.gcd(256, inter_dim)
    k_inter_steps = inter_dim // k_inter
    n_q = math.gcd(128, qg_w)
    n_q_blocks = qg_w // n_q
    n_kv = math.gcd(128, kv_w)
    n_kv_blocks = kv_w // n_kv
    n_hs = math.gcd(128, hs)
    n_hs_blocks = hs // n_hs
    n_inter = math.gcd(128, inter_dim)
    n_inter_blocks = inter_dim // n_inter
    h_norm_tile = math.gcd(512, hs)
    n_h_norm = hs // h_norm_tile
    norm_row_tile = 16
    n_norm_blk = chunk_tokens // norm_row_tile
    hq_pad = _ceil_align(hq, 8)
    hkv_pad = _ceil_align(hkv, 8)
    tok_tile = math.gcd(8, chunk_tokens)
    n_qkn_blk = chunk_tokens // tok_tile
    q_tile = ATTN_Q_TILE
    kv_tile = ATTN_KV_TILE
    lane_rows = q_tile // _AIV_LANES
    n_q_attn_blocks = chunk_tokens // q_tile

    @pl.jit
    def attn_decoder_layer_prefill(
        x: pl.Tensor[[chunk_tokens, hs], pl.BF16],
        in_ln_w: pl.Tensor[[hs], pl.BF16],
        q_proj_w: pl.Tensor[[qg_w, hs], pl.BF16],
        k_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        v_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        o_proj_w: pl.Tensor[[hs, q_w], pl.BF16],
        q_norm_w: pl.Tensor[[d], pl.BF16],
        k_norm_w: pl.Tensor[[d], pl.BF16],
        inv_freq: pl.Tensor[[1, half_rot], pl.FP32],
        post_ln_w: pl.Tensor[[hs], pl.BF16],
        w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        seq_pos: pl.Scalar[pl.INT32],
        valid_t: pl.Scalar[pl.INT32],
        k_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        v_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        out: pl.Out[pl.Tensor[[chunk_tokens, hs], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[chunk_tokens, hs], pl.BF16],
    ]:
        normed = pl.create_tensor([chunk_tokens, hs], dtype=pl.BF16)
        q_gate = pl.create_tensor([chunk_tokens, qg_w], dtype=pl.BF16)
        k_raw = pl.create_tensor([chunk_tokens, kv_w], dtype=pl.BF16)
        v_raw = pl.create_tensor([chunk_tokens, kv_w], dtype=pl.BF16)
        q_rot = pl.create_tensor([hq, chunk_tokens, d], dtype=pl.BF16)
        attn_o = pl.create_tensor([chunk_tokens, q_w], dtype=pl.BF16)
        res1 = pl.create_tensor([chunk_tokens, hs], dtype=pl.BF16)
        normed2 = pl.create_tensor([chunk_tokens, hs], dtype=pl.BF16)
        ffn_act = pl.create_tensor([chunk_tokens, inter_dim], dtype=pl.BF16)

        in_w_2d = pl.reshape(in_ln_w, [1, hs])
        for blk in pl.spmd(n_norm_blk, name_hint="attn_p_in_norm"):
            t0 = blk * norm_row_tile
            sq_sum1 = pl.full([1, norm_row_tile], dtype=pl.FP32, value=0.0)
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf1 = pl.cast(x[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                sq_sum1 = pl.add(sq_sum1, pl.reshape(pl.row_sum(pl.mul(xf1, xf1)), [1, norm_row_tile]))
            inv_rms1 = pl.reshape(
                pl.rsqrt(pl.add(pl.mul(sq_sum1, inv_hs), eps_f), high_precision=True),
                [norm_row_tile, 1],
            )
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf1 = pl.cast(x[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                w1 = pl.cast(in_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                if zero_centered:
                    sc1 = pl.add(w1, 1.0)
                else:
                    sc1 = w1
                normed[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile] = pl.cast(
                    pl.col_expand_mul(pl.row_expand_mul(xf1, inv_rms1), sc1),
                    target_type=pl.BF16,
                    mode="rint",
                )

        for blk in pl.spmd(
            m_blocks * n_q_blocks,
            name_hint="attn_p_q_proj",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_q_blocks
            nb = blk % n_q_blocks
            m0 = mb * m_tile
            n0 = nb * n_q
            acc_q = pl.matmul(
                normed[m0 : m0 + m_tile, 0:k_hs],
                q_proj_w[n0 : n0 + n_q, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_q = pl.matmul_acc(
                    acc_q,
                    normed[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    q_proj_w[n0 : n0 + n_q, k0 : k0 + k_hs],
                    b_trans=True,
                )
            q_gate[m0 : m0 + m_tile, n0 : n0 + n_q] = pl.cast(acc_q, pl.BF16, mode="rint")

        for blk in pl.spmd(
            m_blocks * n_kv_blocks,
            name_hint="attn_p_k_proj",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_kv_blocks
            nb = blk % n_kv_blocks
            m0 = mb * m_tile
            n0 = nb * n_kv
            acc_k = pl.matmul(
                normed[m0 : m0 + m_tile, 0:k_hs],
                k_proj_w[n0 : n0 + n_kv, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_k = pl.matmul_acc(
                    acc_k,
                    normed[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    k_proj_w[n0 : n0 + n_kv, k0 : k0 + k_hs],
                    b_trans=True,
                )
            k_raw[m0 : m0 + m_tile, n0 : n0 + n_kv] = pl.cast(acc_k, pl.BF16, mode="rint")

        for blk in pl.spmd(
            m_blocks * n_kv_blocks,
            name_hint="attn_p_v_proj",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_kv_blocks
            nb = blk % n_kv_blocks
            m0 = mb * m_tile
            n0 = nb * n_kv
            acc_v = pl.matmul(
                normed[m0 : m0 + m_tile, 0:k_hs],
                v_proj_w[n0 : n0 + n_kv, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_v = pl.matmul_acc(
                    acc_v,
                    normed[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    v_proj_w[n0 : n0 + n_kv, k0 : k0 + k_hs],
                    b_trans=True,
                )
            v_raw[m0 : m0 + m_tile, n0 : n0 + n_kv] = pl.cast(acc_v, pl.BF16, mode="rint")

        qg_2d = pl.reshape(q_gate, [chunk_tokens * hq, q_stride])
        k_2d = pl.reshape(k_raw, [chunk_tokens * hkv, d])
        v_2d = pl.reshape(v_raw, [chunk_tokens * hkv, d])
        q_out_2d = pl.reshape(q_rot, [hq * chunk_tokens, d])
        kc_2d = pl.reshape(k_cache, [max_seq * hkv, d])
        vc_2d = pl.reshape(v_cache, [max_seq * hkv, d])
        qw_2d = pl.reshape(q_norm_w, [1, d])
        kw_2d = pl.reshape(k_norm_w, [1, d])

        for blk in pl.spmd(n_qkn_blk, name_hint="attn_p_qkn_rope_kv"):
            t0 = blk * tok_tile
            if t0 < valid_t:
                qw_f = pl.cast(pl.load(qw_2d, [0, 0], [1, d]), target_type=pl.FP32)
                kw_f = pl.cast(pl.load(kw_2d, [0, 0], [1, d]), target_type=pl.FP32)
                if zero_centered:
                    qw = pl.add(qw_f, 1.0)
                    kw = pl.add(kw_f, 1.0)
                else:
                    qw = qw_f
                    kw = kw_f
                inv_f = pl.load(inv_freq, [0, 0], [1, half_rot])
                for i in pl.range(tok_tile):
                    t = t0 + i
                    if t < valid_t:
                        freqs = pl.mul(
                            inv_f, pl.cast(pl.cast(seq_pos + t, target_type=pl.INT32), target_type=pl.FP32)
                        )
                        cos_r = pl.cast(
                            pl.cast(pl.cos(freqs), target_type=pl.BF16, mode="rint"), target_type=pl.FP32
                        )
                        sin_r = pl.cast(
                            pl.cast(pl.sin(freqs), target_type=pl.BF16, mode="rint"), target_type=pl.FP32
                        )
                        qf = pl.cast(
                            pl.load(qg_2d, [t * hq, 0], [hq_pad, d], valid_shape=[hq, d], clamp=True),
                            target_type=pl.FP32,
                        )
                        q_inv = pl.tile.rsqrt(
                            pl.add(
                                pl.mul(
                                    pl.tile.row_sum(pl.mul(qf, qf), pl.tile.create([hq_pad, d], dtype=pl.FP32)),
                                    inv_d,
                                ),
                                eps_f,
                            ),
                            pl.tile.create([hq_pad, 1], dtype=pl.FP32),
                            high_precision=True,
                        )
                        q_normed = pl.col_expand_mul(pl.row_expand_mul(qf, q_inv), qw)
                        for qh in pl.range(hq):
                            q_lo = pl.tile.slice(q_normed, [1, half_rot], [qh, 0])
                            q_hi = pl.tile.slice(q_normed, [1, half_rot], [qh, half_rot])
                            q_row = pl.tile.create([1, d], dtype=pl.BF16)
                            q_row = pl.assemble(
                                q_row,
                                pl.cast(pl.sub(pl.mul(q_lo, cos_r), pl.mul(q_hi, sin_r)), target_type=pl.BF16, mode="rint"),
                                [0, 0],
                            )
                            q_row = pl.assemble(
                                q_row,
                                pl.cast(pl.add(pl.mul(q_hi, cos_r), pl.mul(q_lo, sin_r)), target_type=pl.BF16, mode="rint"),
                                [0, half_rot],
                            )
                            if pass_dim > 0:
                                q_row = pl.assemble(
                                    q_row,
                                    pl.cast(pl.tile.slice(q_normed, [1, pass_dim], [qh, rot_dim]), target_type=pl.BF16, mode="rint"),
                                    [0, rot_dim],
                                )
                            q_out_2d = pl.store(q_row, [qh * chunk_tokens + t, 0], q_out_2d)

                        kf = pl.cast(
                            pl.load(k_2d, [t * hkv, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True),
                            target_type=pl.FP32,
                        )
                        k_inv = pl.tile.rsqrt(
                            pl.add(
                                pl.mul(
                                    pl.tile.row_sum(pl.mul(kf, kf), pl.tile.create([hkv_pad, d], dtype=pl.FP32)),
                                    inv_d,
                                ),
                                eps_f,
                            ),
                            pl.tile.create([hkv_pad, 1], dtype=pl.FP32),
                            high_precision=True,
                        )
                        k_normed = pl.col_expand_mul(pl.row_expand_mul(kf, k_inv), kw)
                        kv_dst_row = (seq_pos + t) * hkv
                        for kh in pl.range(hkv):
                            k_lo = pl.tile.slice(k_normed, [1, half_rot], [kh, 0])
                            k_hi = pl.tile.slice(k_normed, [1, half_rot], [kh, half_rot])
                            k_row = pl.tile.create([1, d], dtype=pl.BF16)
                            k_row = pl.assemble(
                                k_row,
                                pl.cast(pl.sub(pl.mul(k_lo, cos_r), pl.mul(k_hi, sin_r)), target_type=pl.BF16, mode="rint"),
                                [0, 0],
                            )
                            k_row = pl.assemble(
                                k_row,
                                pl.cast(pl.add(pl.mul(k_hi, cos_r), pl.mul(k_lo, sin_r)), target_type=pl.BF16, mode="rint"),
                                [0, half_rot],
                            )
                            if pass_dim > 0:
                                k_row = pl.assemble(
                                    k_row,
                                    pl.cast(pl.tile.slice(k_normed, [1, pass_dim], [kh, rot_dim]), target_type=pl.BF16, mode="rint"),
                                    [0, rot_dim],
                                )
                            kc_2d = pl.store(k_row, [kv_dst_row + kh, 0], kc_2d)

                        v_t = pl.load(
                            v_2d, [t * hkv, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True
                        )
                        vc_2d = pl.store(pl.set_validshape(v_t, hkv, d), [kv_dst_row, 0], vc_2d)

        q_rot_2d = pl.reshape(q_rot, [hq * chunk_tokens, d])
        attn_o_2d = pl.reshape(attn_o, [chunk_tokens * hq, d])
        for blk in pl.spmd(
            hq * n_q_attn_blocks,
            name_hint="attn_p_gqa",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            qh = blk // n_q_attn_blocks
            qb = blk % n_q_attn_blocks
            qt0 = qb * q_tile
            kh = qh // grp
            if qt0 < valid_t:
                q_end = pl.min(valid_t, qt0 + q_tile)
                kv_end = seq_pos + q_end
                n_kv_blk = (kv_end + kv_tile - 1) // kv_tile
                q_blk = pl.load(
                    q_rot_2d, [qh * chunk_tokens + qt0, 0], [q_tile, d], target_memory=pl.Mem.Mat
                )
                for _l0 in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.NONE):
                    seed_tmp = pl.tile.create([lane_rows, 8], dtype=pl.FP32)
                    m_init = pl.tile.row_max(pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=-1e30), seed_tmp)
                    l_init = pl.tile.row_sum(pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=0.0), seed_tmp)
                    o_init = pl.tile.full([lane_rows, d], dtype=pl.FP32, value=0.0)
                _ = _l0

                for kb, (m_cur, l_cur, o_cur) in pl.range(0, n_kv_blk, init_values=(m_init, l_init, o_init)):
                    kv0 = kb * kv_tile
                    k_blk = pl.create_tile([kv_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
                    v_blk = pl.create_tile([kv_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
                    for kr in pl.range(kv_tile):
                        k_pos_r = pl.min(kv0 + kr, kv_end - 1)
                        src_row = k_pos_r * hkv + kh
                        k_blk = pl.gather_row(k_blk, kc_2d, [kr, 0], [src_row, 0], [1, d])
                        v_blk = pl.gather_row(v_blk, vc_2d, [kr, 0], [src_row, 0], [1, d])

                    qk = pl.matmul(q_blk, pl.tile.transpose_view(k_blk), out_dtype=pl.FP32)
                    for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                        r0 = lane * lane_rows
                        diag = (seq_pos + qt0 + r0) - kv0
                        mask_f32 = pl.cast(
                            pl.tile.tri(
                                pl.cast(diag, target_type=pl.INT32),
                                [lane_rows, kv_tile],
                                dtype=pl.INT32,
                                upper=False,
                            ),
                            target_type=pl.FP32,
                        )
                        scores = pl.add(
                            pl.mul(pl.aiv_shard(qk), scaling), pl.mul(pl.add(mask_f32, -1.0), 1e30)
                        )
                        s_tmp = pl.tile.create([lane_rows, kv_tile], dtype=pl.FP32)
                        m_new = pl.maximum(m_cur, pl.tile.row_max(scores, s_tmp))
                        p_masked = pl.mul(pl.exp(pl.row_expand_sub(scores, m_new)), mask_f32)
                        l_new = pl.add(
                            pl.mul(l_cur, pl.exp(pl.sub(m_cur, m_new))), pl.tile.row_sum(p_masked, s_tmp)
                        )
                        p_full = pl.aic_gather(pl.cast(p_masked, target_type=pl.BF16, mode="rint"))
                    pv = pl.matmul(p_full, v_blk, out_dtype=pl.FP32)
                    for _l1 in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                        o_new = pl.add(
                            pl.row_expand_mul(o_cur, pl.exp(pl.sub(m_cur, m_new))), pl.aiv_shard(pv)
                        )
                    _ = _l1
                    m_cur, l_cur, o_cur = pl.yield_(m_new, l_new, o_new)

                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * lane_rows
                    o_norm = pl.row_expand_div(o_cur, pl.add(l_cur, 1e-12))
                    if has_gate:
                        g_tile = pl.create_tile([lane_rows, d], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                        for rr in pl.range(lane_rows):
                            qt_r = pl.min(qt0 + r0 + rr, valid_t - 1)
                            g_tile = pl.gather_row(
                                g_tile, qg_2d, [rr, 0], [qt_r * hq + qh, d], [1, d]
                            )
                        sig_g = pl.recip(
                            pl.add(pl.exp(pl.neg(pl.cast(g_tile, target_type=pl.FP32))), 1.0),
                            high_precision=True,
                        )
                        o_final = pl.cast(pl.mul(o_norm, sig_g), target_type=pl.BF16, mode="rint")
                    else:
                        o_final = pl.cast(o_norm, target_type=pl.BF16, mode="rint")
                    z_row = pl.tile.full([1, d], dtype=pl.BF16, value=0.0)
                    for rr in pl.range(lane_rows):
                        qt = qt0 + r0 + rr
                        if qt < valid_t:
                            attn_o_2d = pl.store(
                                pl.tile.slice(o_final, [1, d], [rr, 0]), [qt * hq + qh, 0], attn_o_2d
                            )
                        else:
                            attn_o_2d = pl.store(z_row, [qt * hq + qh, 0], attn_o_2d)
            else:
                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * lane_rows
                    z_row2 = pl.tile.full([1, d], dtype=pl.BF16, value=0.0)
                    for rr in pl.range(lane_rows):
                        qt = qt0 + r0 + rr
                        attn_o_2d = pl.store(z_row2, [qt * hq + qh, 0], attn_o_2d)

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="attn_p_o_proj_res1",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            m0 = mb * m_tile
            n0 = nb * n_hs
            acc_o = pl.matmul(
                attn_o[m0 : m0 + m_tile, 0:k_qw],
                o_proj_w[n0 : n0 + n_hs, 0:k_qw],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_qw_steps, stage=2):
                k0 = kb * k_qw
                acc_o = pl.matmul_acc(
                    acc_o,
                    attn_o[m0 : m0 + m_tile, k0 : k0 + k_qw],
                    o_proj_w[n0 : n0 + n_hs, k0 : k0 + k_qw],
                    b_trans=True,
                )
            rv1 = pl.cast(x[m0 : m0 + m_tile, n0 : n0 + n_hs], target_type=pl.FP32)
            # Truncate mixer output to BF16 before residual add to match x + mixer_out.to(x.dtype).
            acc_o_bf = pl.cast(pl.cast(acc_o, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
            res1[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(
                pl.add(acc_o_bf, rv1), target_type=pl.BF16, mode="rint"
            )

        post_w_2d = pl.reshape(post_ln_w, [1, hs])
        for blk in pl.spmd(n_norm_blk, name_hint="attn_p_post_norm"):
            t0 = blk * norm_row_tile
            sq_sum2 = pl.full([1, norm_row_tile], dtype=pl.FP32, value=0.0)
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf2 = pl.cast(res1[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                sq_sum2 = pl.add(sq_sum2, pl.reshape(pl.row_sum(pl.mul(xf2, xf2)), [1, norm_row_tile]))
            inv_rms2 = pl.reshape(
                pl.rsqrt(pl.add(pl.mul(sq_sum2, inv_hs), eps_f), high_precision=True),
                [norm_row_tile, 1],
            )
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf2 = pl.cast(res1[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                w2 = pl.cast(post_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                if zero_centered:
                    sc2 = pl.add(w2, 1.0)
                else:
                    sc2 = w2
                normed2[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile] = pl.cast(
                    pl.col_expand_mul(pl.row_expand_mul(xf2, inv_rms2), sc2),
                    target_type=pl.BF16,
                    mode="rint",
                )

        for blk in pl.spmd(
            m_blocks * n_inter_blocks,
            name_hint="attn_p_ffn_gu",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_inter_blocks
            nb = blk % n_inter_blocks
            m0 = mb * m_tile
            n0 = nb * n_inter
            xv0 = normed2[m0 : m0 + m_tile, 0:k_hs]
            acc_g = pl.matmul(
                xv0, w_gate[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
            )
            acc_u = pl.matmul(
                xv0, w_up[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                xv = normed2[m0 : m0 + m_tile, k0 : k0 + k_hs]
                acc_g = pl.matmul_acc(acc_g, xv, w_gate[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True)
                acc_u = pl.matmul_acc(acc_u, xv, w_up[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True)
            sig_ffn = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
            ffn_act[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(
                pl.mul(pl.mul(acc_g, sig_ffn), acc_u), target_type=pl.BF16, mode="rint"
            )

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="attn_p_ffn_down_res2",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            m0 = mb * m_tile
            n0 = nb * n_hs
            acc_d = pl.matmul(
                ffn_act[m0 : m0 + m_tile, 0:k_inter],
                w_down[n0 : n0 + n_hs, 0:k_inter],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_inter_steps, stage=2):
                k0 = kb * k_inter
                acc_d = pl.matmul_acc(
                    acc_d,
                    ffn_act[m0 : m0 + m_tile, k0 : k0 + k_inter],
                    w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                    b_trans=True,
                )
            rv2 = pl.cast(res1[m0 : m0 + m_tile, n0 : n0 + n_hs], target_type=pl.FP32)
            out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(
                pl.add(acc_d, rv2), target_type=pl.BF16, mode="rint"
            )

        return k_cache, v_cache, out

    return attn_decoder_layer_prefill


def make_gdn_decoder_layer_decode_kernel(
    cfg: Qwen38FullConfig,
    *,
    inline: bool = False,
    name_prefix: str = "",
) -> Callable[..., object]:
    """Build 1-launch @pl.jit DAG (or @pl.jit.inline subgraph) for T=1 GDN Decoder Layer."""
    gdn_cfg = _validate_gdn_layer_a5_config(cfg)

    hs = cfg.hidden_size
    inter_dim = cfg.intermediate_size
    eps_f = float(cfg.rms_norm_eps)
    inv_hs = 1.0 / float(hs)
    zero_centered = bool(cfg.zero_centered_rmsnorm)

    h_v = gdn_cfg.linear_num_value_heads
    hg = gdn_cfg.linear_num_key_heads
    grp = gdn_cfg.head_groups
    dk = gdn_cfg.linear_key_head_dim
    dv = gdn_cfg.linear_value_head_dim
    qkv_w = gdn_cfg.qkv_width
    val_w = gdn_cfg.value_width
    k_conv = gdn_cfg.linear_conv_kernel_dim
    hist_rows = k_conv - 1
    inv_dv = 1.0 / float(dv)
    scale_gdn = float(dk ** -0.5)

    m_t = A5_CUBE_FRACTAL_ALIGN
    k_hs = math.gcd(256, hs)
    k_hs_steps = hs // k_hs
    k_val = math.gcd(256, val_w)
    k_val_steps = val_w // k_val
    k_inter = math.gcd(256, inter_dim)
    k_inter_steps = inter_dim // k_inter
    n_qkv = math.gcd(128, qkv_w)
    n_val = math.gcd(128, val_w)
    n_hs = math.gcd(128, hs)
    n_inter = math.gcd(128, inter_dim)
    h_ab_tile = 16
    n_hv_16 = h_v // h_ab_tile
    h_norm_tile = math.gcd(512, hs)
    n_h_norm = hs // h_norm_tile
    sub_rows = 8
    sub_cols = h_norm_tile // sub_rows

    dv_tile_dec = _select_dv_tile(dv, out_dtype="bf16")
    n_v_tiles_dec = dv // dv_tile_dec
    h_pad_gdn = _ceil_align(h_v, 8)
    hg_pad_gdn = _ceil_align(hg, 8)
    dk_pad_gdn = _ceil_align(dk, 8)
    k_conv_pad = _ceil_align(k_conv, 16)
    hint_in_norm = f"{name_prefix}gdn_dec_in_norm"
    hint_in_qkv = f"{name_prefix}gdn_dec_in_qkv"
    hint_in_z = f"{name_prefix}gdn_dec_in_z"
    hint_in_ab = f"{name_prefix}gdn_dec_in_ab"
    hint_short_conv = f"{name_prefix}gdn_dec_short_conv"
    hint_qk_norm = f"{name_prefix}gdn_dec_qk_norm"
    hint_gates = f"{name_prefix}gdn_dec_gates"
    hint_delta = f"{name_prefix}gdn_dec_delta"
    hint_gated_rmsnorm = f"{name_prefix}gdn_dec_gated_rmsnorm"
    hint_out_proj = f"{name_prefix}gdn_dec_out_proj_res1"
    hint_post_norm = f"{name_prefix}gdn_dec_post_norm"
    hint_ffn_gu = f"{name_prefix}gdn_dec_ffn_gu"
    hint_ffn_down = f"{name_prefix}gdn_dec_ffn_down_res2"

    @pl.jit.inline
    def _gdn_decoder_layer_decode_inline(
        x: pl.Tensor[[1, hs], pl.BF16],
        in_ln_w: pl.Tensor[[hs], pl.BF16],
        w_qkv: pl.Tensor[[qkv_w, hs], pl.BF16],
        w_z: pl.Tensor[[val_w, hs], pl.BF16],
        w_a: pl.Tensor[[h_v, hs], pl.BF16],
        w_b: pl.Tensor[[h_v, hs], pl.BF16],
        conv1d_weight: pl.Tensor[[qkv_w, 1, k_conv], pl.BF16],
        a_log: pl.Tensor[[h_v], pl.BF16],
        dt_bias: pl.Tensor[[h_v], pl.BF16],
        norm_w: pl.Tensor[[dv], pl.BF16],
        w_out_proj: pl.Tensor[[hs, val_w], pl.BF16],
        post_ln_w: pl.Tensor[[hs], pl.BF16],
        w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        conv_state: pl.Tensor[[hist_rows, qkv_w], pl.FP32],
        recurrent_state: pl.Tensor[[h_v, dk, dv], pl.FP32],
        out: pl.Tensor[[1, hs], pl.BF16],
    ) -> tuple[
        pl.Tensor[[hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[h_v, dk, dv], pl.FP32],
        pl.Tensor[[1, hs], pl.BF16],
    ]:
        normed = pl.create_tensor([1, hs], dtype=pl.BF16)
        qkv_raw = pl.create_tensor([1, qkv_w], dtype=pl.FP32)
        z_raw = pl.create_tensor([1, val_w], dtype=pl.FP32)
        a_raw = pl.create_tensor([1, h_v], dtype=pl.FP32)
        b_raw = pl.create_tensor([1, h_v], dtype=pl.FP32)
        qkv_conv = pl.create_tensor([qkv_w // dk, dk], dtype=pl.FP32)
        q_norm = pl.create_tensor([hg, dk], dtype=pl.FP32)
        k_norm = pl.create_tensor([hg, dk], dtype=pl.FP32)
        beta_t = pl.create_tensor([1, h_v], dtype=pl.FP32)
        g_t = pl.create_tensor([1, h_v], dtype=pl.FP32)
        gdn_o = pl.create_tensor([1, val_w], dtype=pl.FP32)
        gdn_y = pl.create_tensor([1, val_w], dtype=pl.BF16)
        res1 = pl.create_tensor([1, hs], dtype=pl.BF16)
        normed2 = pl.create_tensor([1, hs], dtype=pl.BF16)
        ffn_act = pl.create_tensor([1, inter_dim], dtype=pl.BF16)

        in_w_2d = pl.reshape(in_ln_w, [1, hs])
        for blk in pl.spmd(1, name_hint=hint_in_norm):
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
                inv_rms1 = pl.reshape(
                    pl.rsqrt(
                        pl.add(pl.mul(pl.reshape(pl.row_sum(sq_8x8), [1, sub_rows]), inv_hs), eps_f),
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
                        pl.cast(in_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                        [sub_rows, sub_cols],
                    )
                    if zero_centered:
                        sc1 = pl.add(w_r, 1.0)
                    else:
                        sc1 = w_r
                    normed[0:1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(pl.mul(pl.row_expand_mul(xf_r, inv_rms1), sc1), target_type=pl.BF16, mode="rint"),
                        [1, h_norm_tile],
                    )

        for blk in pl.spmd(
            qkv_w // n_qkv,
            name_hint=hint_in_qkv,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_qkv
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            acc_qkv = pl.matmul(
                xv0,
                pl.slice(w_qkv, [n_qkv, k_hs], [n0, 0], valid_shape=[n_qkv, k_hs], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_qkv = pl.matmul_acc(
                    acc_qkv,
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                    pl.slice(w_qkv, [n_qkv, k_hs], [n0, k0], valid_shape=[n_qkv, k_hs], clamp=True),
                    b_trans=True,
                )
            qkv_raw = pl.assemble(qkv_raw, pl.set_validshape(acc_qkv, 1, n_qkv), [0, n0])

        for blk in pl.spmd(
            val_w // n_val,
            name_hint=hint_in_z,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_val
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            acc_z = pl.matmul(
                xv0,
                pl.slice(w_z, [n_val, k_hs], [n0, 0], valid_shape=[n_val, k_hs], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_z = pl.matmul_acc(
                    acc_z,
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True),
                    pl.slice(w_z, [n_val, k_hs], [n0, k0], valid_shape=[n_val, k_hs], clamp=True),
                    b_trans=True,
                )
            z_raw = pl.assemble(z_raw, pl.set_validshape(acc_z, 1, n_val), [0, n0])

        for blk in pl.spmd(
            n_hv_16,
            name_hint=hint_in_ab,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * h_ab_tile
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            acc_a = pl.matmul(
                xv0,
                pl.slice(w_a, [h_ab_tile, k_hs], [n0, 0], valid_shape=[h_ab_tile, k_hs], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            acc_b = pl.matmul(
                xv0,
                pl.slice(w_b, [h_ab_tile, k_hs], [n0, 0], valid_shape=[h_ab_tile, k_hs], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                xv = pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                acc_a = pl.matmul_acc(
                    acc_a,
                    xv,
                    pl.slice(w_a, [h_ab_tile, k_hs], [n0, k0], valid_shape=[h_ab_tile, k_hs], clamp=True),
                    b_trans=True,
                )
                acc_b = pl.matmul_acc(
                    acc_b,
                    xv,
                    pl.slice(w_b, [h_ab_tile, k_hs], [n0, k0], valid_shape=[h_ab_tile, k_hs], clamp=True),
                    b_trans=True,
                )
            a_raw = pl.assemble(a_raw, pl.set_validshape(acc_a, 1, h_ab_tile), [0, n0])
            b_raw = pl.assemble(b_raw, pl.set_validshape(acc_b, 1, h_ab_tile), [0, n0])

        w_2d = pl.reshape(conv1d_weight, [qkv_w, k_conv])
        for blk in pl.spmd(qkv_w // dk, name_hint=hint_short_conv):
            c0 = blk * dk
            w_tile = pl.load(w_2d, [c0, 0], [dk, k_conv_pad], valid_shape=[dk, k_conv], clamp=True)
            w_t = pl.tile.transpose(pl.tile.cast(w_tile, pl.FP32), 0, 1)
            hist_buf = pl.load(conv_state, [0, c0], [hist_rows, dk])
            x_cur = pl.load(qkv_raw, [0, c0], [1, dk])
            acc_c = pl.tile.full([1, dk], dtype=pl.FP32, value=0.0)
            for j in pl.unroll(hist_rows):
                acc_c = pl.tile.add(
                    acc_c,
                    pl.tile.mul(pl.tile.slice(hist_buf, [1, dk], [j, 0]), pl.tile.slice(w_t, [1, dk], [j, 0])),
                )
            acc_c = pl.tile.add(acc_c, pl.tile.mul(x_cur, pl.tile.slice(w_t, [1, dk], [hist_rows, 0])))
            if hist_rows > 1:
                conv_state = pl.store(
                    pl.tile.slice(hist_buf, [hist_rows - 1, dk], [1, 0]), [0, c0], conv_state
                )
            conv_state = pl.store(x_cur, [hist_rows - 1, c0], conv_state)
            den = pl.tile.add(pl.tile.exp(pl.tile.neg(acc_c)), 1.0)
            silu = pl.tile.mul(acc_c, pl.tile.recip(den, high_precision=True))
            qkv_conv = pl.store(silu, [blk, 0], qkv_conv)

        q_2d = qkv_conv[0:hg, 0:dk]
        k_2d = qkv_conv[hg : 2 * hg, 0:dk]
        a_log_2d = pl.reshape(a_log, [1, h_v])
        dt_bias_2d = pl.reshape(dt_bias, [1, h_v])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint=hint_qk_norm):
            qf = pl.load(q_2d, [0, 0], [hg_pad_gdn, dk_pad_gdn], valid_shape=[hg, dk], clamp=True)
            q_inv = pl.tile.rsqrt(
                pl.tile.adds(
                    pl.tile.row_sum(pl.tile.mul(qf, qf), pl.tile.create([hg_pad_gdn, dk_pad_gdn], pl.FP32)),
                    eps_f,
                ),
                pl.tile.create([hg_pad_gdn, 1], pl.FP32),
                high_precision=True,
            )
            q_norm = pl.store(pl.tile.mul(pl.tile.row_expand_mul(qf, q_inv), scale_gdn), [0, 0], q_norm)

            kf = pl.load(k_2d, [0, 0], [hg_pad_gdn, dk_pad_gdn], valid_shape=[hg, dk], clamp=True)
            k_inv = pl.tile.rsqrt(
                pl.tile.adds(
                    pl.tile.row_sum(pl.tile.mul(kf, kf), pl.tile.create([hg_pad_gdn, dk_pad_gdn], pl.FP32)),
                    eps_f,
                ),
                pl.tile.create([hg_pad_gdn, 1], pl.FP32),
                high_precision=True,
            )
            k_norm = pl.store(pl.tile.row_expand_mul(kf, k_inv), [0, 0], k_norm)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint=hint_gates):
            log_row = pl.tile.cast(
                pl.load(a_log_2d, [0, 0], [1, h_pad_gdn], valid_shape=[1, h_v], clamp=True), pl.FP32
            )
            bias_row = pl.tile.cast(
                pl.load(dt_bias_2d, [0, 0], [1, h_pad_gdn], valid_shape=[1, h_v], clamp=True), pl.FP32
            )
            decay_row = pl.tile.neg(pl.tile.exp(log_row))
            bf = pl.load(b_raw, [0, 0], [1, h_pad_gdn], valid_shape=[1, h_v], clamp=True)
            beta_t = pl.store(
                pl.tile.recip(pl.tile.add(pl.tile.exp(pl.tile.neg(bf)), 1.0), high_precision=True),
                [0, 0],
                beta_t,
            )
            af = pl.load(a_raw, [0, 0], [1, h_pad_gdn], valid_shape=[1, h_v], clamp=True)
            shifted = pl.tile.add(af, bias_row)
            zero_h = pl.tile.full([1, h_pad_gdn], dtype=pl.FP32, value=0.0)
            soft = pl.tile.add(
                pl.tile.maximum(shifted, zero_h),
                pl.tile.log(
                    pl.tile.add(pl.tile.exp(pl.tile.neg(pl.tile.abs(shifted))), 1.0),
                    high_precision=True,
                ),
            )
            g_t = pl.store(pl.tile.mul(soft, decay_row), [0, 0], g_t)

        state_2d = pl.reshape(recurrent_state, [h_v * dk, dv])
        if dv == dk:
            v_2d = qkv_conv[2 * hg : qkv_w // dk, 0:dk]
        else:
            v_slice = pl.reshape(qkv_conv[2 * hg : qkv_w // dk, 0:dk], [1, val_w])
        for work in pl.spmd(h_v * n_v_tiles_dec, name_hint=hint_delta):
            hh = work // n_v_tiles_dec
            vt = work % n_v_tiles_dec
            v0 = vt * dv_tile_dec
            kh = hh // grp
            s_row = hh * dk
            s_tile = state_2d[s_row : s_row + dk, v0 : v0 + dv_tile_dec]
            g_val = pl.read(g_t, [0, hh])
            b_val = pl.read(beta_t, [0, hh])
            decay_s = pl.read(pl.exp(pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), g_val)), [0, 0])
            s_dec = pl.mul(s_tile, decay_s)
            k_mat = pl.transpose(
                pl.col_expand(pl.full([dv_tile_dec, dk], dtype=pl.FP32, value=0.0), k_norm[kh : kh + 1, 0:dk]),
                0,
                1,
            )
            v_pred = pl.col_sum(pl.mul(s_dec, k_mat))
            v_col_off = hh * dv + v0
            if dv == dk:
                v_tile = v_2d[hh : hh + 1, v0 : v0 + dv_tile_dec]
            else:
                v_tile = v_slice[0:1, v_col_off : v_col_off + dv_tile_dec]
            delta = pl.mul(pl.sub(v_tile, v_pred), b_val)
            s_new = pl.add(s_dec, pl.col_expand_mul(k_mat, delta))
            state_2d[s_row : s_row + dk, v0 : v0 + dv_tile_dec] = s_new
            q_mat = pl.transpose(
                pl.col_expand(pl.full([dv_tile_dec, dk], dtype=pl.FP32, value=0.0), q_norm[kh : kh + 1, 0:dk]),
                0,
                1,
            )
            gdn_o[0:1, v_col_off : v_col_off + dv_tile_dec] = pl.col_sum(pl.mul(s_new, q_mat))

        for blk in pl.spmd(1, name_hint=hint_gated_rmsnorm):
            if blk == 0:
                w_gr = pl.cast(pl.reshape(norm_w[:], [1, dv]), target_type=pl.FP32)
                of = pl.reshape(gdn_o[0:1, :], [h_v, dv])
                inv_rms_gr = pl.rsqrt(
                    pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_dv), eps_f), high_precision=True
                )
                weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms_gr), w_gr)
                zf = pl.reshape(z_raw[0:1, :], [h_v, dv])
                gate_gr = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                gdn_y[0:1, :] = pl.reshape(
                    pl.cast(pl.mul(weighted, gate_gr), target_type=pl.BF16, mode="rint"), [1, val_w]
                )

        for blk in pl.spmd(
            hs // n_hs,
            name_hint=hint_out_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs
            acc_o = pl.matmul(
                pl.slice(gdn_y, [m_t, k_val], [0, 0], valid_shape=[1, k_val], clamp=True),
                pl.slice(w_out_proj, [n_hs, k_val], [n0, 0], valid_shape=[n_hs, k_val], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_val_steps, stage=2):
                k0 = kb * k_val
                acc_o = pl.matmul_acc(
                    acc_o,
                    pl.slice(gdn_y, [m_t, k_val], [0, k0], valid_shape=[1, k_val], clamp=True),
                    pl.slice(w_out_proj, [n_hs, k_val], [n0, k0], valid_shape=[n_hs, k_val], clamp=True),
                    b_trans=True,
                )
            rv1 = pl.cast(
                pl.slice(x, [m_t, n_hs], [0, n0], valid_shape=[1, n_hs], clamp=True),
                target_type=pl.FP32,
            )
            # Truncate mixer output to BF16 before residual add to match x + mixer_out.to(x.dtype).
            acc_o_bf = pl.cast(pl.cast(acc_o, pl.BF16, mode="rint"), pl.FP32)
            res1 = pl.assemble(
                res1,
                pl.set_validshape(pl.cast(pl.add(acc_o_bf, rv1), pl.BF16, mode="rint"), 1, n_hs),
                [0, n0],
            )

        post_w_2d = pl.reshape(post_ln_w, [1, hs])
        for blk in pl.spmd(1, name_hint=hint_post_norm):
            if blk == 0:
                sq_8b = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r2 = pl.reshape(
                        pl.cast(res1[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                        [sub_rows, sub_cols],
                    )
                    sq_8b = pl.add(sq_8b, pl.reshape(pl.row_sum(pl.mul(xf_r2, xf_r2)), [1, sub_rows]))
                sq_8x8b = pl.col_expand_add(
                    pl.full([sub_rows, sub_rows], dtype=pl.FP32, value=0.0), sq_8b
                )
                inv_rms2 = pl.reshape(
                    pl.rsqrt(
                        pl.add(pl.mul(pl.reshape(pl.row_sum(sq_8x8b), [1, sub_rows]), inv_hs), eps_f),
                        high_precision=True,
                    ),
                    [sub_rows, 1],
                )
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r2 = pl.reshape(
                        pl.cast(res1[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                        [sub_rows, sub_cols],
                    )
                    w_r2 = pl.reshape(
                        pl.cast(post_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
                        [sub_rows, sub_cols],
                    )
                    if zero_centered:
                        sc2 = pl.add(w_r2, 1.0)
                    else:
                        sc2 = w_r2
                    normed2[0:1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(pl.mul(pl.row_expand_mul(xf_r2, inv_rms2), sc2), target_type=pl.BF16, mode="rint"),
                        [1, h_norm_tile],
                    )

        for blk in pl.spmd(
            inter_dim // n_inter,
            name_hint=hint_ffn_gu,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_inter
            xv0 = pl.slice(normed2, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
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
                xv = pl.slice(normed2, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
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
            sig_ffn = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
            ffn_act = pl.assemble(
                ffn_act,
                pl.set_validshape(pl.cast(pl.mul(pl.mul(acc_g, sig_ffn), acc_u), pl.BF16, mode="rint"), 1, n_inter),
                [0, n0],
            )

        for blk in pl.spmd(
            hs // n_hs,
            name_hint=hint_ffn_down,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs
            acc_d = pl.matmul(
                pl.slice(ffn_act, [m_t, k_inter], [0, 0], valid_shape=[1, k_inter], clamp=True),
                pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_inter_steps, stage=2):
                k0 = kb * k_inter
                acc_d = pl.matmul_acc(
                    acc_d,
                    pl.slice(ffn_act, [m_t, k_inter], [0, k0], valid_shape=[1, k_inter], clamp=True),
                    pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                    b_trans=True,
                )
            rv2 = pl.cast(
                pl.slice(res1, [m_t, n_hs], [0, n0], valid_shape=[1, n_hs], clamp=True),
                target_type=pl.FP32,
            )
            out = pl.assemble(
                out,
                pl.set_validshape(pl.cast(pl.add(acc_d, rv2), pl.BF16, mode="rint"), 1, n_hs),
                [0, n0],
            )

        return conv_state, recurrent_state, out

    if inline:
        return _gdn_decoder_layer_decode_inline

    @pl.jit
    def gdn_decoder_layer_decode(
        x: pl.Tensor[[1, hs], pl.BF16],
        in_ln_w: pl.Tensor[[hs], pl.BF16],
        w_qkv: pl.Tensor[[qkv_w, hs], pl.BF16],
        w_z: pl.Tensor[[val_w, hs], pl.BF16],
        w_a: pl.Tensor[[h_v, hs], pl.BF16],
        w_b: pl.Tensor[[h_v, hs], pl.BF16],
        conv1d_weight: pl.Tensor[[qkv_w, 1, k_conv], pl.BF16],
        a_log: pl.Tensor[[h_v], pl.BF16],
        dt_bias: pl.Tensor[[h_v], pl.BF16],
        norm_w: pl.Tensor[[dv], pl.BF16],
        w_out_proj: pl.Tensor[[hs, val_w], pl.BF16],
        post_ln_w: pl.Tensor[[hs], pl.BF16],
        w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[hist_rows, qkv_w], pl.FP32]],
        recurrent_state: pl.InOut[pl.Tensor[[h_v, dk, dv], pl.FP32]],
        out: pl.Out[pl.Tensor[[1, hs], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[h_v, dk, dv], pl.FP32],
        pl.Tensor[[1, hs], pl.BF16],
    ]:
        conv_state, recurrent_state, out = _gdn_decoder_layer_decode_inline(
            x,
            in_ln_w,
            w_qkv,
            w_z,
            w_a,
            w_b,
            conv1d_weight,
            a_log,
            dt_bias,
            norm_w,
            w_out_proj,
            post_ln_w,
            w_gate,
            w_up,
            w_down,
            conv_state,
            recurrent_state,
            out,
        )
        return conv_state, recurrent_state, out

    return gdn_decoder_layer_decode


def make_gdn_decoder_layer_decode_inline(
    cfg: Qwen38FullConfig,
    *,
    name_prefix: str = "",
) -> Callable[..., object]:
    """Build reusable @pl.jit.inline subgraph for T=1 GDN Decoder Layer."""
    return make_gdn_decoder_layer_decode_kernel(cfg, inline=True, name_prefix=name_prefix)


def _make_gdn_prefill_delta_ops(
    cfg: Qwen38FullConfig,
    *,
    chunk_tokens: int,
) -> tuple[Callable[..., object], ...]:
    """Build shared @pl.jit.inline GDN chunked delta-rule stages for layer prefill."""
    gdn_cfg = _validate_gdn_layer_a5_config(cfg)
    h_v = gdn_cfg.linear_num_value_heads
    hg = gdn_cfg.linear_num_key_heads
    grp = gdn_cfg.head_groups
    dk = gdn_cfg.linear_key_head_dim
    dv = gdn_cfg.linear_value_head_dim
    key_w = gdn_cfg.key_width
    val_w = gdn_cfg.value_width
    t_pad_gdn = CHUNK_TILE
    nchunk_delta = 1
    cumsum_group = 1
    dispatch_tokens = CHUNK_TILE
    state_tile_delta = dk // _AIV_LANES
    a_width_delta = h_v * CHUNK_TILE

    @pl.jit.inline
    def _chunk_cumsum(
        g: pl.Tensor[[t_pad_gdn, h_v], pl.FP32],
        tril: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        g_sum: pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
    ) -> pl.Tensor[[h_v, t_pad_gdn], pl.FP32]:
        for c0 in pl.spmd(t_pad_gdn // dispatch_tokens, name_hint="gdn_p_chunk_cumsum"):
            t0 = c0 * dispatch_tokens
            tl = tril[:, :]
            for c in pl.unroll(cumsum_group):
                s0 = t0 + c * CHUNK_TILE
                g_sum[:, s0 : s0 + CHUNK_TILE] = pl.matmul(
                    g[s0 : s0 + CHUNK_TILE, :], tl, a_trans=True, b_trans=True
                )
        return g_sum

    @pl.jit.inline
    def _scaled_dot_kkt(
        k: pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        beta: pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
        g_sum: pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
        mask_strict: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        a_out: pl.Tensor[[t_pad_gdn, h_v, CHUNK_TILE], pl.FP16],
    ) -> pl.Tensor[[t_pad_gdn, h_v, CHUNK_TILE], pl.FP16]:
        k_flat = pl.reshape(k, [t_pad_gdn, key_w])
        a_flat = pl.reshape(a_out, [t_pad_gdn, a_width_delta])
        for c0 in pl.spmd(
            nchunk_delta,
            name_hint="gdn_p_scaled_dot_kkt",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            t0 = c0 * CHUNK_TILE
            msk = mask_strict[:, :]
            for hh in pl.range(h_v):
                d0 = (hh // grp) * dk
                kc = k_flat[t0 : t0 + CHUNK_TILE, d0 : d0 + dk]
                scores = pl.matmul(kc, kc, b_trans=True)
                g_row = g_sum[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                for score_aiv in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = score_aiv * _LANE_ROWS_GDN
                    g_col = pl.reshape(
                        g_sum[hh : hh + 1, t0 + r0 : t0 + r0 + _LANE_ROWS_GDN], [_LANE_ROWS_GDN, 1]
                    )
                    beta_col = pl.reshape(
                        beta[hh : hh + 1, t0 + r0 : t0 + r0 + _LANE_ROWS_GDN], [_LANE_ROWS_GDN, 1]
                    )
                    diff = pl.col_expand_sub(
                        pl.row_expand_add(pl.full([_LANE_ROWS_GDN, CHUNK_TILE], dtype=pl.FP32, value=0.0), g_col),
                        g_row,
                    )
                    gated = pl.row_expand_mul(
                        pl.mul(pl.aiv_shard(scores), pl.exp(pl.minimum(diff, 0.0))), beta_col
                    )
                    masked16 = pl.cast(
                        pl.mul(gated, msk[r0 : r0 + _LANE_ROWS_GDN, 0:CHUNK_TILE]),
                        target_type=pl.FP16,
                        mode="rint",
                    )
                    col = hh * CHUNK_TILE
                    a_flat[t0 + r0 : t0 + r0 + _LANE_ROWS_GDN, col : col + CHUNK_TILE] = masked16
        return a_out

    @pl.jit.inline
    def _solve_tril(
        a_in: pl.Tensor[[t_pad_gdn, h_v, CHUNK_TILE], pl.FP16],
        eye: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        m_diag: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        t_out: pl.Tensor[[t_pad_gdn, h_v, CHUNK_TILE], pl.FP16],
    ) -> pl.Tensor[[t_pad_gdn, h_v, CHUNK_TILE], pl.FP16]:
        a_flat = pl.reshape(a_in, [t_pad_gdn, a_width_delta])
        t_flat = pl.reshape(t_out, [t_pad_gdn, a_width_delta])
        inverse = pl.create_tensor([t_pad_gdn, a_width_delta], dtype=pl.FP32)
        for c0 in pl.spmd(nchunk_delta, name_hint="gdn_p_solve_zero"):
            t0 = c0 * CHUNK_TILE
            for hh in pl.range(h_v):
                col = hh * CHUNK_TILE
                inverse[t0 : t0 + CHUNK_TILE, col : col + CHUNK_TILE] = pl.full(
                    [CHUNK_TILE, CHUNK_TILE], dtype=pl.FP32, value=0.0
                )
        for c0 in pl.spmd(
            nchunk_delta,
            name_hint="gdn_p_solve_diag",
            optimizations=[pl.cross_core_slot(slot_num=32)],
        ):
            t0 = c0 * CHUNK_TILE
            for hh in pl.range(h_v):
                col = hh * CHUNK_TILE
                for b0 in pl.range(0, CHUNK_TILE, BLOCK_TILE):
                    ident32 = pl.cast(eye[:BLOCK_TILE, :BLOCK_TILE], target_type=pl.FP32)
                    row0 = t0 + b0
                    col0 = col + b0
                    dm = pl.cast(
                        pl.mul(a_flat[row0 : row0 + BLOCK_TILE, col0 : col0 + BLOCK_TILE], m_diag[:BLOCK_TILE, :BLOCK_TILE]),
                        target_type=pl.FP32,
                    )
                    xa = pl.matmul_acc(pl.matmul(dm, ident32, out_dtype=pl.FP32), ident32, ident32)
                    xc = pl.add(xa, 0.0)
                    yb = pl.matmul(dm, dm, out_dtype=pl.FP32)
                    yc = pl.add(yb, 0.0)
                    for _ in pl.unroll(_ND_IN - 1):
                        xa = pl.matmul_acc(xa, xc, yc)
                        xc = pl.add(xa, 0.0)
                        yb = pl.matmul(yc, yc, out_dtype=pl.FP32)
                        yc = pl.add(yb, 0.0)
                    inverse[row0 : row0 + BLOCK_TILE, col0 : col0 + BLOCK_TILE] = pl.matmul_acc(
                        xa, xc, yc
                    )
        for distance in pl.unroll(1, CHUNK_TILE // BLOCK_TILE):
            for c0 in pl.spmd(
                nchunk_delta,
                name_hint="gdn_p_solve_lower",
                optimizations=[pl.cross_core_slot(slot_num=4)],
            ):
                t0 = c0 * CHUNK_TILE
                for hh in pl.range(h_v):
                    col = hh * CHUNK_TILE
                    for jj in pl.range(CHUNK_TILE // BLOCK_TILE - distance):
                        ii = jj + distance
                        i0 = ii * BLOCK_TILE
                        j0 = jj * BLOCK_TILE
                        row0 = t0 + i0
                        diag_col = col + i0
                        target_col = col + j0
                        a_row = pl.cast(a_flat[row0 : row0 + BLOCK_TILE, col : col + CHUNK_TILE], target_type=pl.FP32)
                        inv_col = inverse[t0 : t0 + CHUNK_TILE, target_col : target_col + BLOCK_TILE]
                        neg_sum = pl.mul(pl.matmul(a_row, inv_col, out_dtype=pl.FP32), -1.0)
                        inv_ii = inverse[row0 : row0 + BLOCK_TILE, diag_col : diag_col + BLOCK_TILE]
                        inverse[row0 : row0 + BLOCK_TILE, target_col : target_col + BLOCK_TILE] = pl.matmul(
                            inv_ii, neg_sum, out_dtype=pl.FP32
                        )
        for c0 in pl.spmd(nchunk_delta, name_hint="gdn_p_solve_store"):
            t0 = c0 * CHUNK_TILE
            for hh in pl.range(h_v):
                col = hh * CHUNK_TILE
                t_flat[t0 : t0 + CHUNK_TILE, col : col + CHUNK_TILE] = pl.cast(
                    inverse[t0 : t0 + CHUNK_TILE, col : col + CHUNK_TILE],
                    target_type=pl.FP16,
                    mode="rint",
                )
        return t_out

    @pl.jit.inline
    def _wy_fast(
        k: pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        v: pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16],
        a_in: pl.Tensor[[t_pad_gdn, h_v, CHUNK_TILE], pl.FP16],
        beta: pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
        g_sum: pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
        w_out: pl.Tensor[[t_pad_gdn, h_v, dk], pl.FP16],
        u_out: pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16],
    ) -> tuple[pl.Tensor[[t_pad_gdn, h_v, dk], pl.FP16], pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16]]:
        k_flat = pl.reshape(k, [t_pad_gdn, key_w])
        v_flat = pl.reshape(v, [t_pad_gdn, val_w])
        a_flat = pl.reshape(a_in, [t_pad_gdn, a_width_delta])
        w_flat = pl.reshape(w_out, [t_pad_gdn, h_v * dk])
        u_flat = pl.reshape(u_out, [t_pad_gdn, val_w])
        for c0 in pl.spmd(nchunk_delta, name_hint="gdn_p_wy_fast"):
            t0 = c0 * CHUNK_TILE
            for hh in pl.range(h_v):
                col = hh * CHUNK_TILE
                a_chunk = a_flat[t0 : t0 + CHUNK_TILE, col : col + CHUNK_TILE]
                beta_row = beta[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                g_row = g_sum[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                beta16 = pl.cast(beta_row, target_type=pl.FP16, mode="rint")
                gate16 = pl.cast(pl.mul(pl.exp(g_row), beta_row), target_type=pl.FP16, mode="rint")
                dv0 = hh * dv
                dk0 = hh * dk
                dg0 = (hh // grp) * dk
                u_flat[t0 : t0 + CHUNK_TILE, dv0 : dv0 + dv] = pl.matmul(
                    pl.col_expand_mul(a_chunk, beta16), v_flat[t0 : t0 + CHUNK_TILE, dv0 : dv0 + dv]
                )
                w_flat[t0 : t0 + CHUNK_TILE, dk0 : dk0 + dk] = pl.matmul(
                    pl.col_expand_mul(a_chunk, gate16), k_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + dk]
                )
        return w_out, u_out

    @pl.jit.inline
    def _chunk_h(
        k: pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        w: pl.Tensor[[t_pad_gdn, h_v, dk], pl.FP16],
        u: pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16],
        g_sum: pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
        state: pl.Tensor[[nchunk_delta * h_v * dk, dv], pl.FP16],
        v_new: pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16],
        recurrent_state: pl.Tensor[[h_v, dk, dv], pl.FP32],
    ) -> tuple[
        pl.Tensor[[nchunk_delta * h_v * dk, dv], pl.FP16],
        pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16],
        pl.Tensor[[h_v, dk, dv], pl.FP32],
    ]:
        k_flat = pl.reshape(k, [t_pad_gdn, key_w])
        w_flat = pl.reshape(w, [t_pad_gdn, h_v * dk])
        u_flat = pl.reshape(u, [t_pad_gdn, val_w])
        v_flat = pl.reshape(v_new, [t_pad_gdn, val_w])
        rs_2d = pl.reshape(recurrent_state, [h_v * dk, dv])
        for hh in pl.spmd(
            h_v,
            name_hint="gdn_p_chunk_h",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.NONE):
                row_start = hh * dk + lane * state_tile_delta
                s0 = rs_2d[row_start : row_start + state_tile_delta, 0:dv]
            _ = lane
            for c, (s_cur,) in pl.range(nchunk_delta, init_values=(s0,)):
                t0 = c * CHUNK_TILE
                row = (c * h_v + hh) * dk
                dk0 = hh * dk
                dv0 = hh * dv
                dg0 = (hh // grp) * dk
                g_last = pl.read(g_sum, [hh, t0 + CHUNK_TILE - 1])
                for state_aiv in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    sr0 = state_aiv * state_tile_delta
                    s16 = pl.cast(s_cur, target_type=pl.FP16, mode="rint")
                    state[row + sr0 : row + sr0 + state_tile_delta, 0:dv] = s16
                    s16_full = pl.aic_gather(s16)
                ws = pl.matmul(w_flat[t0 : t0 + CHUNK_TILE, dk0 : dk0 + dk], s16_full, out_dtype=pl.FP32)
                for v_aiv in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = v_aiv * _LANE_ROWS_GDN
                    g_lane = g_sum[hh : hh + 1, t0 + r0 : t0 + r0 + _LANE_ROWS_GDN]
                    coeff = pl.reshape(
                        pl.exp(pl.add(pl.sub(pl.full([1, _LANE_ROWS_GDN], dtype=pl.FP32, value=0.0), g_lane), g_last)),
                        [_LANE_ROWS_GDN, 1],
                    )
                    uc = u_flat[t0 + r0 : t0 + r0 + _LANE_ROWS_GDN, dv0 : dv0 + dv]
                    vc = pl.sub(pl.cast(uc, target_type=pl.FP32), pl.aiv_shard(ws))
                    v_flat[t0 + r0 : t0 + r0 + _LANE_ROWS_GDN, dv0 : dv0 + dv] = pl.cast(
                        vc, target_type=pl.FP16, mode="rint"
                    )
                    vs16_full = pl.aic_gather(
                        pl.cast(pl.row_expand_mul(vc, coeff), target_type=pl.FP16, mode="rint")
                    )
                kv = pl.matmul(
                    k_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + dk], vs16_full, a_trans=True, out_dtype=pl.FP32
                )
                for _l2 in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    decay = pl.reshape(
                        pl.exp(pl.add(pl.full([1, state_tile_delta], dtype=pl.FP32, value=0.0), g_last)),
                        [state_tile_delta, 1],
                    )
                    s_next = pl.add(pl.row_expand_mul(s_cur, decay), pl.aiv_shard(kv))
                _ = _l2
                s_end, = pl.yield_(s_next)
            for lane2 in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.NONE):
                row_start2 = hh * dk + lane2 * state_tile_delta
                rs_2d[row_start2 : row_start2 + state_tile_delta, 0:dv] = s_end
            _ = lane2
        return state, v_new, recurrent_state

    @pl.jit.inline
    def _chunk_o(
        q: pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        k: pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        v: pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16],
        state: pl.Tensor[[nchunk_delta * h_v * dk, dv], pl.FP16],
        g_sum: pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
        mask_causal: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        o_out: pl.Tensor[[chunk_tokens, val_w], pl.FP32],
    ) -> pl.Tensor[[chunk_tokens, val_w], pl.FP32]:
        q_flat = pl.reshape(q, [t_pad_gdn, key_w])
        k_flat = pl.reshape(k, [t_pad_gdn, key_w])
        v_flat = pl.reshape(v, [t_pad_gdn, val_w])
        inter_buf = pl.create_tensor([t_pad_gdn, val_w], dtype=pl.FP32)
        for c0 in pl.spmd(
            nchunk_delta,
            name_hint="gdn_p_chunk_o",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            t0 = c0 * CHUNK_TILE
            msk = mask_causal[:, :]
            for hh in pl.range(h_v):
                dg0 = (hh // grp) * dk
                dv0 = hh * dv
                s_row = (c0 * h_v + hh) * dk
                qc = q_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + dk]
                kc = k_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + dk]
                vc = v_flat[t0 : t0 + CHUNK_TILE, dv0 : dv0 + dv]
                s_blk = state[s_row : s_row + dk, 0:dv]
                qs = pl.matmul(qc, s_blk, out_dtype=pl.FP32)
                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * _LANE_ROWS_GDN
                    lane_t0 = t0 + r0
                    eg = pl.reshape(pl.exp(g_sum[hh : hh + 1, lane_t0 : lane_t0 + _LANE_ROWS_GDN]), [_LANE_ROWS_GDN, 1])
                    inter_buf[t0 + r0 : t0 + r0 + _LANE_ROWS_GDN, dv0 : dv0 + dv] = pl.row_expand_mul(
                        pl.aiv_shard(qs), eg
                    )
                qk = pl.matmul(qc, kc, b_trans=True, out_dtype=pl.FP32)
                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * _LANE_ROWS_GDN
                    lane_t0 = t0 + r0
                    g_full = g_sum[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                    g_col = pl.reshape(g_sum[hh : hh + 1, lane_t0 : lane_t0 + _LANE_ROWS_GDN], [_LANE_ROWS_GDN, 1])
                    diff = pl.col_expand_sub(
                        pl.row_expand_add(pl.full([_LANE_ROWS_GDN, CHUNK_TILE], dtype=pl.FP32, value=0.0), g_col),
                        g_full,
                    )
                    gate = pl.mul(pl.exp(pl.minimum(diff, 0.0)), msk[r0 : r0 + _LANE_ROWS_GDN, 0:CHUNK_TILE])
                    gated_full = pl.aic_gather(
                        pl.cast(pl.mul(pl.aiv_shard(qk), gate), target_type=pl.FP16, mode="rint")
                    )
                intra = pl.matmul(gated_full, vc, out_dtype=pl.FP32)
                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * _LANE_ROWS_GDN
                    lane_t0 = t0 + r0
                    o_val = pl.add(
                        inter_buf[t0 + r0 : t0 + r0 + _LANE_ROWS_GDN, dv0 : dv0 + dv],
                        pl.aiv_shard(intra),
                    )
                    if lane_t0 + _LANE_ROWS_GDN <= chunk_tokens:
                        o_out[lane_t0 : lane_t0 + _LANE_ROWS_GDN, dv0 : dv0 + dv] = o_val
                    elif lane_t0 < chunk_tokens:
                        valid_rows = chunk_tokens - lane_t0
                        o_out = pl.assemble(o_out, pl.set_validshape(o_val, valid_rows, dv), [lane_t0, dv0])
        return o_out

    return (_chunk_cumsum, _scaled_dot_kkt, _solve_tril, _wy_fast, _chunk_h, _chunk_o)


def _make_gdn_prefill_tail_op(
    cfg: Qwen38FullConfig,
    *,
    chunk_tokens: int,
) -> Callable[..., object]:
    """Build shared @pl.jit.inline GDN gated-norm + out_proj + res1 + post_norm + FFN + res2."""
    gdn_cfg = _validate_gdn_layer_a5_config(cfg)
    hs = cfg.hidden_size
    inter_dim = cfg.intermediate_size
    eps_f = float(cfg.rms_norm_eps)
    inv_hs = 1.0 / float(hs)
    zero_centered = bool(cfg.zero_centered_rmsnorm)
    h_v = gdn_cfg.linear_num_value_heads
    dv = gdn_cfg.linear_value_head_dim
    val_w = gdn_cfg.value_width
    inv_dv = 1.0 / float(dv)

    m_tile = min(64, chunk_tokens)
    m_blocks = chunk_tokens // m_tile
    k_hs = math.gcd(256, hs)
    k_hs_steps = hs // k_hs
    k_val = math.gcd(256, val_w)
    k_val_steps = val_w // k_val
    k_inter = math.gcd(256, inter_dim)
    k_inter_steps = inter_dim // k_inter
    n_hs = math.gcd(128, hs)
    n_hs_blocks = hs // n_hs
    n_inter = math.gcd(128, inter_dim)
    n_inter_blocks = inter_dim // n_inter
    h_norm_tile = math.gcd(512, hs)
    n_h_norm = hs // h_norm_tile
    norm_row_tile = 16
    n_norm_blk = chunk_tokens // norm_row_tile
    norm_tok_tile_gr = math.gcd(8, chunk_tokens)
    n_gr_blk = chunk_tokens // norm_tok_tile_gr

    @pl.jit.inline
    def _gdn_prefill_out_ffn(
        x: pl.Tensor[[chunk_tokens, hs], pl.BF16],
        gdn_o: pl.Tensor[[chunk_tokens, val_w], pl.FP32],
        z_raw: pl.Tensor[[chunk_tokens, val_w], pl.FP32],
        norm_w: pl.Tensor[[dv], pl.BF16],
        w_out_proj: pl.Tensor[[hs, val_w], pl.BF16],
        post_ln_w: pl.Tensor[[hs], pl.BF16],
        w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        out: pl.Tensor[[chunk_tokens, hs], pl.BF16],
    ) -> pl.Tensor[[chunk_tokens, hs], pl.BF16]:
        gdn_y = pl.create_tensor([chunk_tokens, val_w], dtype=pl.BF16)
        res1 = pl.create_tensor([chunk_tokens, hs], dtype=pl.BF16)
        normed2 = pl.create_tensor([chunk_tokens, hs], dtype=pl.BF16)
        ffn_act = pl.create_tensor([chunk_tokens, inter_dim], dtype=pl.BF16)

        for blk in pl.spmd(n_gr_blk, name_hint="gdn_p_gated_rmsnorm"):
            t0 = blk * norm_tok_tile_gr
            w_gr = pl.cast(pl.reshape(norm_w[:], [1, dv]), target_type=pl.FP32)
            for i in pl.pipeline(norm_tok_tile_gr, stage=2):
                r0 = t0 + i
                of = pl.reshape(gdn_o[r0 : r0 + 1, :], [h_v, dv])
                inv_rms_gr = pl.rsqrt(
                    pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_dv), eps_f), high_precision=True
                )
                weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms_gr), w_gr)
                zf = pl.reshape(z_raw[r0 : r0 + 1, :], [h_v, dv])
                gate_gr = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                gdn_y[r0 : r0 + 1, :] = pl.reshape(
                    pl.cast(pl.mul(weighted, gate_gr), target_type=pl.BF16, mode="rint"), [1, val_w]
                )

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="gdn_p_out_proj_res1",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            m0 = mb * m_tile
            n0 = nb * n_hs
            acc_o = pl.matmul(
                gdn_y[m0 : m0 + m_tile, 0:k_val],
                w_out_proj[n0 : n0 + n_hs, 0:k_val],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_val_steps, stage=2):
                k0 = kb * k_val
                acc_o = pl.matmul_acc(
                    acc_o,
                    gdn_y[m0 : m0 + m_tile, k0 : k0 + k_val],
                    w_out_proj[n0 : n0 + n_hs, k0 : k0 + k_val],
                    b_trans=True,
                )
            rv1 = pl.cast(x[m0 : m0 + m_tile, n0 : n0 + n_hs], target_type=pl.FP32)
            # Truncate mixer output to BF16 before residual add to match x + mixer_out.to(x.dtype).
            acc_o_bf = pl.cast(pl.cast(acc_o, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
            res1[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(
                pl.add(acc_o_bf, rv1), target_type=pl.BF16, mode="rint"
            )

        post_w_2d = pl.reshape(post_ln_w, [1, hs])
        for blk in pl.spmd(n_norm_blk, name_hint="gdn_p_post_norm"):
            t0 = blk * norm_row_tile
            sq_sum2 = pl.full([1, norm_row_tile], dtype=pl.FP32, value=0.0)
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf2 = pl.cast(res1[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                sq_sum2 = pl.add(sq_sum2, pl.reshape(pl.row_sum(pl.mul(xf2, xf2)), [1, norm_row_tile]))
            inv_rms2 = pl.reshape(
                pl.rsqrt(pl.add(pl.mul(sq_sum2, inv_hs), eps_f), high_precision=True),
                [norm_row_tile, 1],
            )
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf2 = pl.cast(res1[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                w2 = pl.cast(post_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                if zero_centered:
                    sc2 = pl.add(w2, 1.0)
                else:
                    sc2 = w2
                normed2[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile] = pl.cast(
                    pl.col_expand_mul(pl.row_expand_mul(xf2, inv_rms2), sc2),
                    target_type=pl.BF16,
                    mode="rint",
                )

        for blk in pl.spmd(
            m_blocks * n_inter_blocks,
            name_hint="gdn_p_ffn_gu",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_inter_blocks
            nb = blk % n_inter_blocks
            m0 = mb * m_tile
            n0 = nb * n_inter
            xv0 = normed2[m0 : m0 + m_tile, 0:k_hs]
            acc_g = pl.matmul(
                xv0, w_gate[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
            )
            acc_u = pl.matmul(
                xv0, w_up[n0 : n0 + n_inter, 0:k_hs], b_trans=True, out_dtype=pl.FP32
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                xv = normed2[m0 : m0 + m_tile, k0 : k0 + k_hs]
                acc_g = pl.matmul_acc(acc_g, xv, w_gate[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True)
                acc_u = pl.matmul_acc(acc_u, xv, w_up[n0 : n0 + n_inter, k0 : k0 + k_hs], b_trans=True)
            sig_ffn = pl.recip(pl.add(pl.exp(pl.neg(acc_g)), 1.0), high_precision=True)
            ffn_act[m0 : m0 + m_tile, n0 : n0 + n_inter] = pl.cast(
                pl.mul(pl.mul(acc_g, sig_ffn), acc_u), target_type=pl.BF16, mode="rint"
            )

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="gdn_p_ffn_down_res2",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            m0 = mb * m_tile
            n0 = nb * n_hs
            acc_d = pl.matmul(
                ffn_act[m0 : m0 + m_tile, 0:k_inter],
                w_down[n0 : n0 + n_hs, 0:k_inter],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_inter_steps, stage=2):
                k0 = kb * k_inter
                acc_d = pl.matmul_acc(
                    acc_d,
                    ffn_act[m0 : m0 + m_tile, k0 : k0 + k_inter],
                    w_down[n0 : n0 + n_hs, k0 : k0 + k_inter],
                    b_trans=True,
                )
            rv2 = pl.cast(res1[m0 : m0 + m_tile, n0 : n0 + n_hs], target_type=pl.FP32)
            out[m0 : m0 + m_tile, n0 : n0 + n_hs] = pl.cast(
                pl.add(acc_d, rv2), target_type=pl.BF16, mode="rint"
            )

        return out

    return _gdn_prefill_out_ffn


def make_gdn_decoder_layer_prefill_kernel(
    cfg: Qwen38FullConfig,
    *,
    chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
) -> Callable[..., object]:
    """Build 1-launch @pl.jit DAG for GDN Decoder Layer Prefill chunks with runtime `valid_t`."""
    gdn_cfg = _validate_gdn_layer_a5_config(cfg)
    _validate_positive_int("chunk_tokens", chunk_tokens)
    if chunk_tokens > CHUNK_TILE or chunk_tokens % 16 != 0:
        raise UnsupportedShapeError(
            f"A5 composite GDN prefill requires chunk_tokens % 16 == 0 and <= {CHUNK_TILE}, got {chunk_tokens}"
        )

    hs = cfg.hidden_size
    inter_dim = cfg.intermediate_size
    eps_f = float(cfg.rms_norm_eps)
    inv_hs = 1.0 / float(hs)
    zero_centered = bool(cfg.zero_centered_rmsnorm)

    h_v = gdn_cfg.linear_num_value_heads
    hg = gdn_cfg.linear_num_key_heads
    dk = gdn_cfg.linear_key_head_dim
    dv = gdn_cfg.linear_value_head_dim
    qkv_w = gdn_cfg.qkv_width
    key_w = gdn_cfg.key_width
    val_w = gdn_cfg.value_width
    k_conv = gdn_cfg.linear_conv_kernel_dim
    hist_rows = k_conv - 1
    scale_gdn = float(dk ** -0.5)

    m_tile = min(64, chunk_tokens)
    m_blocks = chunk_tokens // m_tile
    k_hs = math.gcd(256, hs)
    k_hs_steps = hs // k_hs
    n_qkv = math.gcd(128, qkv_w)
    n_qkv_blocks = qkv_w // n_qkv
    n_val = math.gcd(128, val_w)
    n_val_blocks = val_w // n_val
    h_ab_tile = 16
    n_hv_16 = h_v // h_ab_tile
    h_norm_tile = math.gcd(512, hs)
    n_h_norm = hs // h_norm_tile
    norm_row_tile = 16
    n_norm_blk = chunk_tokens // norm_row_tile

    t_pad_gdn = CHUNK_TILE
    nchunk_delta = 1
    state_tile_conv = math.gcd(128, dk)
    n_state_conv = qkv_w // state_tile_conv
    ch_tile_conv = math.gcd(128, math.gcd(key_w, val_w))
    tok_tile_conv = 16
    n_tok_tiles_conv = chunk_tokens // tok_tile_conv
    n_pad_tiles_conv = t_pad_gdn // tok_tile_conv
    n_ch_blocks_conv = qkv_w // ch_tile_conv
    k_align_conv = _ceil_align(k_conv, 16)
    qk_rows_gdn = t_pad_gdn * hg
    norm_row_tile_gdn = math.gcd(16, qk_rows_gdn)
    norm_group_gdn = math.gcd(4, qk_rows_gdn // norm_row_tile_gdn)
    norm_rows_tile_gdn = norm_row_tile_gdn * norm_group_gdn
    a_width_delta = h_v * CHUNK_TILE

    _chunk_cumsum, _scaled_dot_kkt, _solve_tril, _wy_fast, _chunk_h, _chunk_o = (
        _make_gdn_prefill_delta_ops(cfg, chunk_tokens=chunk_tokens)
    )
    _gdn_prefill_out_ffn = _make_gdn_prefill_tail_op(cfg, chunk_tokens=chunk_tokens)

    @pl.jit
    def gdn_decoder_layer_prefill(
        x: pl.Tensor[[chunk_tokens, hs], pl.BF16],
        in_ln_w: pl.Tensor[[hs], pl.BF16],
        w_qkv: pl.Tensor[[qkv_w, hs], pl.BF16],
        w_z: pl.Tensor[[val_w, hs], pl.BF16],
        w_a: pl.Tensor[[h_v, hs], pl.BF16],
        w_b: pl.Tensor[[h_v, hs], pl.BF16],
        conv1d_weight: pl.Tensor[[qkv_w, 1, k_conv], pl.BF16],
        a_log: pl.Tensor[[h_v], pl.BF16],
        dt_bias: pl.Tensor[[h_v], pl.BF16],
        norm_w: pl.Tensor[[dv], pl.BF16],
        w_out_proj: pl.Tensor[[hs, val_w], pl.BF16],
        post_ln_w: pl.Tensor[[hs], pl.BF16],
        w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        tril: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        mask_strict: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        eye: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        m_diag: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        valid_t: pl.Scalar[pl.INT32],
        conv_state: pl.InOut[pl.Tensor[[hist_rows, qkv_w], pl.FP32]],
        recurrent_state: pl.InOut[pl.Tensor[[h_v, dk, dv], pl.FP32]],
        out: pl.Out[pl.Tensor[[chunk_tokens, hs], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[h_v, dk, dv], pl.FP32],
        pl.Tensor[[chunk_tokens, hs], pl.BF16],
    ]:
        normed = pl.create_tensor([chunk_tokens, hs], dtype=pl.BF16)
        qkv_raw = pl.create_tensor([chunk_tokens, qkv_w], dtype=pl.FP32)
        z_raw = pl.create_tensor([chunk_tokens, val_w], dtype=pl.FP32)
        a_raw = pl.create_tensor([chunk_tokens, h_v], dtype=pl.FP32)
        b_raw = pl.create_tensor([chunk_tokens, h_v], dtype=pl.FP32)
        qkv_pad = pl.create_tensor([t_pad_gdn + hist_rows, qkv_w], dtype=pl.FP32)
        q_conv = pl.create_tensor([t_pad_gdn, key_w], dtype=pl.FP32)
        k_conv_t = pl.create_tensor([t_pad_gdn, key_w], dtype=pl.FP32)
        q_p = pl.create_tensor([t_pad_gdn, hg, dk], dtype=pl.FP16)
        k_p = pl.create_tensor([t_pad_gdn, hg, dk], dtype=pl.FP16)
        v_p = pl.create_tensor([t_pad_gdn, h_v, dv], dtype=pl.FP16)
        beta_row_p = pl.create_tensor([t_pad_gdn, h_v], dtype=pl.FP32)
        beta_p = pl.create_tensor([h_v, t_pad_gdn], dtype=pl.FP32)
        g_p = pl.create_tensor([t_pad_gdn, h_v], dtype=pl.FP32)
        g_sum = pl.create_tensor([h_v, t_pad_gdn], dtype=pl.FP32)
        a_mat = pl.create_tensor([t_pad_gdn, h_v, CHUNK_TILE], dtype=pl.FP16)
        a_inv = pl.create_tensor([t_pad_gdn, h_v, CHUNK_TILE], dtype=pl.FP16)
        w_wy = pl.create_tensor([t_pad_gdn, h_v, dk], dtype=pl.FP16)
        u_wy = pl.create_tensor([t_pad_gdn, h_v, dv], dtype=pl.FP16)
        state_snap = pl.create_tensor([nchunk_delta * h_v * dk, dv], dtype=pl.FP16)
        v_new = pl.create_tensor([t_pad_gdn, h_v, dv], dtype=pl.FP16)
        gdn_o = pl.create_tensor([chunk_tokens, val_w], dtype=pl.FP32)

        in_w_2d = pl.reshape(in_ln_w, [1, hs])
        for blk in pl.spmd(n_norm_blk, name_hint="gdn_p_in_norm"):
            t0 = blk * norm_row_tile
            sq_sum1 = pl.full([1, norm_row_tile], dtype=pl.FP32, value=0.0)
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf1 = pl.cast(x[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                sq_sum1 = pl.add(sq_sum1, pl.reshape(pl.row_sum(pl.mul(xf1, xf1)), [1, norm_row_tile]))
            inv_rms1 = pl.reshape(
                pl.rsqrt(pl.add(pl.mul(sq_sum1, inv_hs), eps_f), high_precision=True),
                [norm_row_tile, 1],
            )
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf1 = pl.cast(x[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                w1 = pl.cast(in_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                if zero_centered:
                    sc1 = pl.add(w1, 1.0)
                else:
                    sc1 = w1
                normed[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile] = pl.cast(
                    pl.col_expand_mul(pl.row_expand_mul(xf1, inv_rms1), sc1),
                    target_type=pl.BF16,
                    mode="rint",
                )

        for blk in pl.spmd(
            m_blocks * n_qkv_blocks,
            name_hint="gdn_p_in_qkv",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_qkv_blocks
            nb = blk % n_qkv_blocks
            m0 = mb * m_tile
            n0 = nb * n_qkv
            acc_qkv = pl.matmul(
                normed[m0 : m0 + m_tile, 0:k_hs],
                w_qkv[n0 : n0 + n_qkv, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_qkv = pl.matmul_acc(
                    acc_qkv,
                    normed[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    w_qkv[n0 : n0 + n_qkv, k0 : k0 + k_hs],
                    b_trans=True,
                )
            qkv_raw[m0 : m0 + m_tile, n0 : n0 + n_qkv] = acc_qkv

        for blk in pl.spmd(
            m_blocks * n_val_blocks,
            name_hint="gdn_p_in_z",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_val_blocks
            nb = blk % n_val_blocks
            m0 = mb * m_tile
            n0 = nb * n_val
            acc_z = pl.matmul(
                normed[m0 : m0 + m_tile, 0:k_hs],
                w_z[n0 : n0 + n_val, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_z = pl.matmul_acc(
                    acc_z,
                    normed[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    w_z[n0 : n0 + n_val, k0 : k0 + k_hs],
                    b_trans=True,
                )
            z_raw[m0 : m0 + m_tile, n0 : n0 + n_val] = acc_z

        for blk in pl.spmd(
            m_blocks * n_hv_16,
            name_hint="gdn_p_in_ab",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hv_16
            nb = blk % n_hv_16
            m0 = mb * m_tile
            n0 = nb * h_ab_tile
            xv0 = normed[m0 : m0 + m_tile, 0:k_hs]
            acc_a = pl.matmul(
                xv0, w_a[n0 : n0 + h_ab_tile, 0:k_hs], b_trans=True, out_dtype=pl.FP32
            )
            acc_b = pl.matmul(
                xv0, w_b[n0 : n0 + h_ab_tile, 0:k_hs], b_trans=True, out_dtype=pl.FP32
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                xv = normed[m0 : m0 + m_tile, k0 : k0 + k_hs]
                acc_a = pl.matmul_acc(acc_a, xv, w_a[n0 : n0 + h_ab_tile, k0 : k0 + k_hs], b_trans=True)
                acc_b = pl.matmul_acc(acc_b, xv, w_b[n0 : n0 + h_ab_tile, k0 : k0 + k_hs], b_trans=True)
            a_raw[m0 : m0 + m_tile, n0 : n0 + h_ab_tile] = acc_a
            b_raw[m0 : m0 + m_tile, n0 : n0 + h_ab_tile] = acc_b

        v_flat = pl.reshape(v_p, [t_pad_gdn, val_w])
        w_2d = pl.reshape(conv1d_weight, [qkv_w, k_conv])
        for band in pl.spmd(n_state_conv, name_hint="gdn_p_build_qkv_pad"):
            c0 = band * state_tile_conv
            qkv_pad[0:hist_rows, c0 : c0 + state_tile_conv] = conv_state[0:hist_rows, c0 : c0 + state_tile_conv]
            for ti in pl.range(n_tok_tiles_conv):
                r0 = ti * tok_tile_conv
                if r0 + tok_tile_conv <= valid_t:
                    qkv_pad[hist_rows + r0 : hist_rows + r0 + tok_tile_conv, c0 : c0 + state_tile_conv] = qkv_raw[
                        r0 : r0 + tok_tile_conv, c0 : c0 + state_tile_conv
                    ]
                else:
                    z1 = pl.full([1, state_tile_conv], dtype=pl.FP32, value=0.0)
                    for ii in pl.range(tok_tile_conv):
                        rr = r0 + ii
                        if rr < valid_t:
                            qkv_pad[hist_rows + rr : hist_rows + rr + 1, c0 : c0 + state_tile_conv] = qkv_raw[
                                rr : rr + 1, c0 : c0 + state_tile_conv
                            ]
                        else:
                            qkv_pad[hist_rows + rr : hist_rows + rr + 1, c0 : c0 + state_tile_conv] = z1
            for jj in pl.range(hist_rows):
                conv_state[jj : jj + 1, c0 : c0 + state_tile_conv] = qkv_pad[
                    valid_t + jj : valid_t + jj + 1, c0 : c0 + state_tile_conv
                ]

        for cb in pl.spmd(n_ch_blocks_conv, name_hint="gdn_p_short_conv"):
            c0 = cb * ch_tile_conv
            w_pad = pl.cast(
                pl.slice(
                    w_2d,
                    [ch_tile_conv, k_align_conv],
                    [c0, 0],
                    valid_shape=[ch_tile_conv, k_conv],
                    pad_value=0,
                    clamp=True,
                ),
                target_type=pl.FP32,
            )
            w_t = pl.transpose(w_pad, 0, 1)
            z_tile_f32 = pl.full([tok_tile_conv, ch_tile_conv], dtype=pl.FP32, value=0.0)
            z_tile_f16 = pl.full([tok_tile_conv, ch_tile_conv], dtype=pl.FP16, value=0.0)
            z_ch_f32 = pl.full([1, ch_tile_conv], dtype=pl.FP32, value=0.0)
            z_ch_f16 = pl.full([1, ch_tile_conv], dtype=pl.FP16, value=0.0)
            for ti in pl.range(n_pad_tiles_conv):
                t0 = ti * tok_tile_conv
                if t0 < valid_t:
                    acc_c = pl.full([tok_tile_conv, ch_tile_conv], dtype=pl.FP32, value=0.0)
                    for j in pl.unroll(k_conv):
                        acc_c = pl.add(
                            acc_c,
                            pl.col_expand_mul(
                                qkv_pad[t0 + j : t0 + j + tok_tile_conv, c0 : c0 + ch_tile_conv],
                                w_t[j : j + 1, :],
                            ),
                        )
                    y_tile = pl.mul(
                        acc_c, pl.recip(pl.add(pl.exp(pl.neg(acc_c)), 1.0), high_precision=True)
                    )
                    if t0 + tok_tile_conv <= valid_t:
                        if c0 < key_w:
                            q_conv[t0 : t0 + tok_tile_conv, c0 : c0 + ch_tile_conv] = y_tile
                        elif c0 < 2 * key_w:
                            k_conv_t[t0 : t0 + tok_tile_conv, c0 - key_w : c0 - key_w + ch_tile_conv] = y_tile
                        else:
                            v_flat[t0 : t0 + tok_tile_conv, c0 - 2 * key_w : c0 - 2 * key_w + ch_tile_conv] = pl.cast(
                                y_tile, target_type=pl.FP16, mode="rint"
                            )
                    else:
                        if c0 < key_w:
                            for ii in pl.range(tok_tile_conv):
                                if t0 + ii < valid_t:
                                    q_conv[t0 + ii : t0 + ii + 1, c0 : c0 + ch_tile_conv] = y_tile[ii : ii + 1, :]
                                else:
                                    q_conv[t0 + ii : t0 + ii + 1, c0 : c0 + ch_tile_conv] = z_ch_f32
                        elif c0 < 2 * key_w:
                            for ii in pl.range(tok_tile_conv):
                                if t0 + ii < valid_t:
                                    k_conv_t[t0 + ii : t0 + ii + 1, c0 - key_w : c0 - key_w + ch_tile_conv] = y_tile[
                                        ii : ii + 1, :
                                    ]
                                else:
                                    k_conv_t[t0 + ii : t0 + ii + 1, c0 - key_w : c0 - key_w + ch_tile_conv] = z_ch_f32
                        else:
                            y_f16 = pl.cast(y_tile, target_type=pl.FP16, mode="rint")
                            for ii in pl.range(tok_tile_conv):
                                if t0 + ii < valid_t:
                                    v_flat[t0 + ii : t0 + ii + 1, c0 - 2 * key_w : c0 - 2 * key_w + ch_tile_conv] = (
                                        y_f16[ii : ii + 1, :]
                                    )
                                else:
                                    v_flat[t0 + ii : t0 + ii + 1, c0 - 2 * key_w : c0 - 2 * key_w + ch_tile_conv] = (
                                        z_ch_f16
                                    )
                else:
                    if c0 < key_w:
                        q_conv[t0 : t0 + tok_tile_conv, c0 : c0 + ch_tile_conv] = z_tile_f32
                    elif c0 < 2 * key_w:
                        k_conv_t[t0 : t0 + tok_tile_conv, c0 - key_w : c0 - key_w + ch_tile_conv] = z_tile_f32
                    else:
                        v_flat[t0 : t0 + tok_tile_conv, c0 - 2 * key_w : c0 - 2 * key_w + ch_tile_conv] = z_tile_f16

        qo_rows = pl.reshape(q_p, [qk_rows_gdn, dk])
        ko_rows = pl.reshape(k_p, [qk_rows_gdn, dk])
        q_rows = pl.reshape(q_conv, [qk_rows_gdn, dk])
        k_rows = pl.reshape(k_conv_t, [qk_rows_gdn, dk])
        for blk in pl.spmd(qk_rows_gdn // norm_rows_tile_gdn, name_hint="gdn_p_qk_norm"):
            r00 = blk * norm_rows_tile_gdn
            for i in pl.pipeline(norm_group_gdn, stage=2):
                r0 = r00 + i * norm_row_tile_gdn
                qf = q_rows[r0 : r0 + norm_row_tile_gdn, :]
                q_inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(qf, qf)), eps_f), high_precision=True)
                qo_rows[r0 : r0 + norm_row_tile_gdn, :] = pl.cast(
                    pl.mul(pl.row_expand_mul(qf, q_inv), scale_gdn), target_type=pl.FP16, mode="rint"
                )
                kf = k_rows[r0 : r0 + norm_row_tile_gdn, :]
                k_inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(kf, kf)), eps_f), high_precision=True)
                ko_rows[r0 : r0 + norm_row_tile_gdn, :] = pl.cast(
                    pl.row_expand_mul(kf, k_inv), target_type=pl.FP16, mode="rint"
                )

        for blk in pl.spmd(1, name_hint="gdn_p_gate"):
            if blk == 0:
                log_row = pl.cast(pl.reshape(a_log[:], [1, h_v]), target_type=pl.FP32)
                bias_row = pl.cast(pl.reshape(dt_bias[:], [1, h_v]), target_type=pl.FP32)
                decay_row = pl.neg(pl.exp(log_row))
                bf = pl.slice(
                    b_raw, [CHUNK_TILE, h_v], [0, 0], valid_shape=[chunk_tokens, h_v], pad_value=0, clamp=True
                )
                af = pl.slice(
                    a_raw, [CHUNK_TILE, h_v], [0, 0], valid_shape=[chunk_tokens, h_v], pad_value=0, clamp=True
                )
                beta_tile = pl.recip(pl.add(pl.exp(pl.neg(bf)), 1.0), high_precision=True)
                shifted = pl.col_expand_add(af, bias_row)
                zero_gate = pl.full([CHUNK_TILE, h_v], dtype=pl.FP32, value=0.0)
                soft = pl.add(
                    pl.maximum(shifted, zero_gate),
                    pl.log(pl.add(pl.exp(pl.neg(pl.abs(shifted))), 1.0), high_precision=True),
                )
                g_tile = pl.col_expand_mul(soft, decay_row)
                beta_row_p[0:CHUNK_TILE, :] = beta_tile
                g_p[0:CHUNK_TILE, :] = g_tile
                z_g = pl.full([1, h_v], dtype=pl.FP32, value=0.0)
                for rr in pl.range(CHUNK_TILE):
                    if rr >= valid_t:
                        g_p[rr : rr + 1, :] = z_g
                        beta_row_p[rr : rr + 1, :] = z_g
                beta_p[:, 0:CHUNK_TILE] = pl.transpose(beta_row_p[0:CHUNK_TILE, :], 0, 1)

        g_sum = _chunk_cumsum(g_p, tril, g_sum)
        a_mat = _scaled_dot_kkt(k_p, beta_p, g_sum, mask_strict, a_mat)
        a_inv = _solve_tril(a_mat, eye, m_diag, a_inv)
        w_wy, u_wy = _wy_fast(k_p, v_p, a_inv, beta_p, g_sum, w_wy, u_wy)
        state_snap, v_new, recurrent_state = _chunk_h(
            k_p, w_wy, u_wy, g_sum, state_snap, v_new, recurrent_state
        )
        gdn_o = _chunk_o(q_p, k_p, v_new, state_snap, g_sum, tril, gdn_o)
        out = _gdn_prefill_out_ffn(
            x, gdn_o, z_raw, norm_w, w_out_proj, post_ln_w, w_gate, w_up, w_down, out
        )

        return conv_state, recurrent_state, out

    return gdn_decoder_layer_prefill


def make_gdn_decoder_layer_prefill_split_kernels(
    cfg: Qwen38FullConfig,
    *,
    chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
) -> tuple[Callable[..., object], Callable[..., object]]:
    """Build verified 2-program GDN Decoder Layer Prefill kernels for TMR runtime."""
    gdn_cfg = _validate_gdn_layer_a5_config(cfg)
    _validate_positive_int("chunk_tokens", chunk_tokens)
    if chunk_tokens > CHUNK_TILE or chunk_tokens % 16 != 0:
        raise UnsupportedShapeError(
            f"A5 composite GDN prefill requires chunk_tokens % 16 == 0 and <= {CHUNK_TILE}, got {chunk_tokens}"
        )

    hs = cfg.hidden_size
    inter_dim = cfg.intermediate_size
    eps_f = float(cfg.rms_norm_eps)
    inv_hs = 1.0 / float(hs)
    zero_centered = bool(cfg.zero_centered_rmsnorm)

    h_v = gdn_cfg.linear_num_value_heads
    hg = gdn_cfg.linear_num_key_heads
    dk = gdn_cfg.linear_key_head_dim
    dv = gdn_cfg.linear_value_head_dim
    qkv_w = gdn_cfg.qkv_width
    key_w = gdn_cfg.key_width
    val_w = gdn_cfg.value_width
    k_conv = gdn_cfg.linear_conv_kernel_dim
    hist_rows = k_conv - 1
    scale_gdn = float(dk ** -0.5)

    m_tile = min(64, chunk_tokens)
    m_blocks = chunk_tokens // m_tile
    k_hs = math.gcd(256, hs)
    k_hs_steps = hs // k_hs
    n_qkv = math.gcd(128, qkv_w)
    n_qkv_blocks = qkv_w // n_qkv
    n_val = math.gcd(128, val_w)
    n_val_blocks = val_w // n_val
    h_ab_tile = 16
    n_hv_16 = h_v // h_ab_tile
    h_norm_tile = math.gcd(512, hs)
    n_h_norm = hs // h_norm_tile
    norm_row_tile = 16
    n_norm_blk = chunk_tokens // norm_row_tile

    t_pad_gdn = CHUNK_TILE
    nchunk_delta = 1
    state_tile_conv = math.gcd(128, dk)
    n_state_conv = qkv_w // state_tile_conv
    ch_tile_conv = math.gcd(128, math.gcd(key_w, val_w))
    tok_tile_conv = 16
    n_tok_tiles_conv = chunk_tokens // tok_tile_conv
    n_pad_tiles_conv = t_pad_gdn // tok_tile_conv
    n_ch_blocks_conv = qkv_w // ch_tile_conv
    k_align_conv = _ceil_align(k_conv, 16)
    qk_rows_gdn = t_pad_gdn * hg
    norm_row_tile_gdn = math.gcd(16, qk_rows_gdn)
    norm_group_gdn = math.gcd(4, qk_rows_gdn // norm_row_tile_gdn)
    norm_rows_tile_gdn = norm_row_tile_gdn * norm_group_gdn
    a_width_delta = h_v * CHUNK_TILE

    _chunk_cumsum, _scaled_dot_kkt, _solve_tril, _wy_fast, _chunk_h, _chunk_o = (
        _make_gdn_prefill_delta_ops(cfg, chunk_tokens=chunk_tokens)
    )
    _gdn_prefill_out_ffn = _make_gdn_prefill_tail_op(cfg, chunk_tokens=chunk_tokens)

    @pl.jit
    def gdn_layer_prefill_conv_norm_gate(
        x: pl.Tensor[[chunk_tokens, hs], pl.BF16],
        in_ln_w: pl.Tensor[[hs], pl.BF16],
        w_qkv: pl.Tensor[[qkv_w, hs], pl.BF16],
        w_z: pl.Tensor[[val_w, hs], pl.BF16],
        w_a: pl.Tensor[[h_v, hs], pl.BF16],
        w_b: pl.Tensor[[h_v, hs], pl.BF16],
        conv1d_weight: pl.Tensor[[qkv_w, 1, k_conv], pl.BF16],
        a_log: pl.Tensor[[h_v], pl.BF16],
        dt_bias: pl.Tensor[[h_v], pl.BF16],
        valid_t: pl.Scalar[pl.INT32],
        conv_state: pl.InOut[pl.Tensor[[hist_rows, qkv_w], pl.FP32]],
        z_raw: pl.Out[pl.Tensor[[chunk_tokens, val_w], pl.FP32]],
        q_p: pl.Out[pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16]],
        k_p: pl.Out[pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16]],
        v_p: pl.Out[pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16]],
        beta_p: pl.Out[pl.Tensor[[h_v, t_pad_gdn], pl.FP32]],
        g_p: pl.Out[pl.Tensor[[t_pad_gdn, h_v], pl.FP32]],
    ) -> tuple[
        pl.Tensor[[hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[chunk_tokens, val_w], pl.FP32],
        pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16],
        pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
        pl.Tensor[[t_pad_gdn, h_v], pl.FP32],
    ]:
        normed = pl.create_tensor([chunk_tokens, hs], dtype=pl.BF16)
        qkv_raw = pl.create_tensor([chunk_tokens, qkv_w], dtype=pl.FP32)
        a_raw = pl.create_tensor([chunk_tokens, h_v], dtype=pl.FP32)
        b_raw = pl.create_tensor([chunk_tokens, h_v], dtype=pl.FP32)
        qkv_pad = pl.create_tensor([t_pad_gdn + hist_rows, qkv_w], dtype=pl.FP32)
        q_conv = pl.create_tensor([t_pad_gdn, key_w], dtype=pl.FP32)
        k_conv_t = pl.create_tensor([t_pad_gdn, key_w], dtype=pl.FP32)
        beta_row_p = pl.create_tensor([t_pad_gdn, h_v], dtype=pl.FP32)

        in_w_2d = pl.reshape(in_ln_w, [1, hs])
        for blk in pl.spmd(n_norm_blk, name_hint="gdn_p1_in_norm"):
            t0 = blk * norm_row_tile
            sq_sum1 = pl.full([1, norm_row_tile], dtype=pl.FP32, value=0.0)
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf1 = pl.cast(x[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                sq_sum1 = pl.add(sq_sum1, pl.reshape(pl.row_sum(pl.mul(xf1, xf1)), [1, norm_row_tile]))
            inv_rms1 = pl.reshape(
                pl.rsqrt(pl.add(pl.mul(sq_sum1, inv_hs), eps_f), high_precision=True),
                [norm_row_tile, 1],
            )
            for hb in pl.range(n_h_norm):
                h0 = hb * h_norm_tile
                xf1 = pl.cast(x[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                w1 = pl.cast(in_w_2d[0:1, h0 : h0 + h_norm_tile], target_type=pl.FP32)
                if zero_centered:
                    sc1 = pl.add(w1, 1.0)
                else:
                    sc1 = w1
                normed[t0 : t0 + norm_row_tile, h0 : h0 + h_norm_tile] = pl.cast(
                    pl.col_expand_mul(pl.row_expand_mul(xf1, inv_rms1), sc1),
                    target_type=pl.BF16,
                    mode="rint",
                )

        for blk in pl.spmd(
            m_blocks * n_qkv_blocks,
            name_hint="gdn_p1_in_qkv",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_qkv_blocks
            nb = blk % n_qkv_blocks
            m0 = mb * m_tile
            n0 = nb * n_qkv
            acc_qkv = pl.matmul(
                normed[m0 : m0 + m_tile, 0:k_hs],
                w_qkv[n0 : n0 + n_qkv, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_qkv = pl.matmul_acc(
                    acc_qkv,
                    normed[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    w_qkv[n0 : n0 + n_qkv, k0 : k0 + k_hs],
                    b_trans=True,
                )
            qkv_raw[m0 : m0 + m_tile, n0 : n0 + n_qkv] = acc_qkv

        for blk in pl.spmd(
            m_blocks * n_val_blocks,
            name_hint="gdn_p1_in_z",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_val_blocks
            nb = blk % n_val_blocks
            m0 = mb * m_tile
            n0 = nb * n_val
            acc_z = pl.matmul(
                normed[m0 : m0 + m_tile, 0:k_hs],
                w_z[n0 : n0 + n_val, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_z = pl.matmul_acc(
                    acc_z,
                    normed[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    w_z[n0 : n0 + n_val, k0 : k0 + k_hs],
                    b_trans=True,
                )
            z_raw[m0 : m0 + m_tile, n0 : n0 + n_val] = acc_z

        for blk in pl.spmd(
            m_blocks * n_hv_16,
            name_hint="gdn_p1_in_ab",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hv_16
            nb = blk % n_hv_16
            m0 = mb * m_tile
            n0 = nb * h_ab_tile
            xv0 = normed[m0 : m0 + m_tile, 0:k_hs]
            acc_a = pl.matmul(
                xv0, w_a[n0 : n0 + h_ab_tile, 0:k_hs], b_trans=True, out_dtype=pl.FP32
            )
            acc_b = pl.matmul(
                xv0, w_b[n0 : n0 + h_ab_tile, 0:k_hs], b_trans=True, out_dtype=pl.FP32
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                xv = normed[m0 : m0 + m_tile, k0 : k0 + k_hs]
                acc_a = pl.matmul_acc(acc_a, xv, w_a[n0 : n0 + h_ab_tile, k0 : k0 + k_hs], b_trans=True)
                acc_b = pl.matmul_acc(acc_b, xv, w_b[n0 : n0 + h_ab_tile, k0 : k0 + k_hs], b_trans=True)
            a_raw[m0 : m0 + m_tile, n0 : n0 + h_ab_tile] = acc_a
            b_raw[m0 : m0 + m_tile, n0 : n0 + h_ab_tile] = acc_b

        v_flat = pl.reshape(v_p, [t_pad_gdn, val_w])
        w_2d = pl.reshape(conv1d_weight, [qkv_w, k_conv])
        for band in pl.spmd(n_state_conv, name_hint="gdn_p1_build_qkv_pad"):
            c0 = band * state_tile_conv
            qkv_pad[0:hist_rows, c0 : c0 + state_tile_conv] = conv_state[0:hist_rows, c0 : c0 + state_tile_conv]
            for ti in pl.range(n_tok_tiles_conv):
                r0 = ti * tok_tile_conv
                if r0 + tok_tile_conv <= valid_t:
                    qkv_pad[hist_rows + r0 : hist_rows + r0 + tok_tile_conv, c0 : c0 + state_tile_conv] = qkv_raw[
                        r0 : r0 + tok_tile_conv, c0 : c0 + state_tile_conv
                    ]
                else:
                    z1 = pl.full([1, state_tile_conv], dtype=pl.FP32, value=0.0)
                    for ii in pl.range(tok_tile_conv):
                        rr = r0 + ii
                        if rr < valid_t:
                            qkv_pad[hist_rows + rr : hist_rows + rr + 1, c0 : c0 + state_tile_conv] = qkv_raw[
                                rr : rr + 1, c0 : c0 + state_tile_conv
                            ]
                        else:
                            qkv_pad[hist_rows + rr : hist_rows + rr + 1, c0 : c0 + state_tile_conv] = z1
            for jj in pl.range(hist_rows):
                conv_state[jj : jj + 1, c0 : c0 + state_tile_conv] = qkv_pad[
                    valid_t + jj : valid_t + jj + 1, c0 : c0 + state_tile_conv
                ]

        for cb in pl.spmd(n_ch_blocks_conv, name_hint="gdn_p1_short_conv"):
            c0 = cb * ch_tile_conv
            w_pad = pl.cast(
                pl.slice(
                    w_2d,
                    [ch_tile_conv, k_align_conv],
                    [c0, 0],
                    valid_shape=[ch_tile_conv, k_conv],
                    pad_value=0,
                    clamp=True,
                ),
                target_type=pl.FP32,
            )
            w_t = pl.transpose(w_pad, 0, 1)
            z_tile_f32 = pl.full([tok_tile_conv, ch_tile_conv], dtype=pl.FP32, value=0.0)
            z_tile_f16 = pl.full([tok_tile_conv, ch_tile_conv], dtype=pl.FP16, value=0.0)
            z_ch_f32 = pl.full([1, ch_tile_conv], dtype=pl.FP32, value=0.0)
            z_ch_f16 = pl.full([1, ch_tile_conv], dtype=pl.FP16, value=0.0)
            for ti in pl.range(n_pad_tiles_conv):
                t0 = ti * tok_tile_conv
                if t0 < valid_t:
                    acc_c = pl.full([tok_tile_conv, ch_tile_conv], dtype=pl.FP32, value=0.0)
                    for j in pl.unroll(k_conv):
                        acc_c = pl.add(
                            acc_c,
                            pl.col_expand_mul(
                                qkv_pad[t0 + j : t0 + j + tok_tile_conv, c0 : c0 + ch_tile_conv],
                                w_t[j : j + 1, :],
                            ),
                        )
                    y_tile = pl.mul(
                        acc_c, pl.recip(pl.add(pl.exp(pl.neg(acc_c)), 1.0), high_precision=True)
                    )
                    if t0 + tok_tile_conv <= valid_t:
                        if c0 < key_w:
                            q_conv[t0 : t0 + tok_tile_conv, c0 : c0 + ch_tile_conv] = y_tile
                        elif c0 < 2 * key_w:
                            k_conv_t[t0 : t0 + tok_tile_conv, c0 - key_w : c0 - key_w + ch_tile_conv] = y_tile
                        else:
                            v_flat[t0 : t0 + tok_tile_conv, c0 - 2 * key_w : c0 - 2 * key_w + ch_tile_conv] = pl.cast(
                                y_tile, target_type=pl.FP16, mode="rint"
                            )
                    else:
                        if c0 < key_w:
                            for ii in pl.range(tok_tile_conv):
                                if t0 + ii < valid_t:
                                    q_conv[t0 + ii : t0 + ii + 1, c0 : c0 + ch_tile_conv] = y_tile[ii : ii + 1, :]
                                else:
                                    q_conv[t0 + ii : t0 + ii + 1, c0 : c0 + ch_tile_conv] = z_ch_f32
                        elif c0 < 2 * key_w:
                            for ii in pl.range(tok_tile_conv):
                                if t0 + ii < valid_t:
                                    k_conv_t[t0 + ii : t0 + ii + 1, c0 - key_w : c0 - key_w + ch_tile_conv] = y_tile[
                                        ii : ii + 1, :
                                    ]
                                else:
                                    k_conv_t[t0 + ii : t0 + ii + 1, c0 - key_w : c0 - key_w + ch_tile_conv] = z_ch_f32
                        else:
                            y_f16 = pl.cast(y_tile, target_type=pl.FP16, mode="rint")
                            for ii in pl.range(tok_tile_conv):
                                if t0 + ii < valid_t:
                                    v_flat[t0 + ii : t0 + ii + 1, c0 - 2 * key_w : c0 - 2 * key_w + ch_tile_conv] = (
                                        y_f16[ii : ii + 1, :]
                                    )
                                else:
                                    v_flat[t0 + ii : t0 + ii + 1, c0 - 2 * key_w : c0 - 2 * key_w + ch_tile_conv] = (
                                        z_ch_f16
                                    )
                else:
                    if c0 < key_w:
                        q_conv[t0 : t0 + tok_tile_conv, c0 : c0 + ch_tile_conv] = z_tile_f32
                    elif c0 < 2 * key_w:
                        k_conv_t[t0 : t0 + tok_tile_conv, c0 - key_w : c0 - key_w + ch_tile_conv] = z_tile_f32
                    else:
                        v_flat[t0 : t0 + tok_tile_conv, c0 - 2 * key_w : c0 - 2 * key_w + ch_tile_conv] = z_tile_f16

        qo_rows = pl.reshape(q_p, [qk_rows_gdn, dk])
        ko_rows = pl.reshape(k_p, [qk_rows_gdn, dk])
        q_rows = pl.reshape(q_conv, [qk_rows_gdn, dk])
        k_rows = pl.reshape(k_conv_t, [qk_rows_gdn, dk])
        for blk in pl.spmd(qk_rows_gdn // norm_rows_tile_gdn, name_hint="gdn_p1_qk_norm"):
            r00 = blk * norm_rows_tile_gdn
            for i in pl.pipeline(norm_group_gdn, stage=2):
                r0 = r00 + i * norm_row_tile_gdn
                qf = q_rows[r0 : r0 + norm_row_tile_gdn, :]
                q_inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(qf, qf)), eps_f), high_precision=True)
                qo_rows[r0 : r0 + norm_row_tile_gdn, :] = pl.cast(
                    pl.mul(pl.row_expand_mul(qf, q_inv), scale_gdn), target_type=pl.FP16, mode="rint"
                )
                kf = k_rows[r0 : r0 + norm_row_tile_gdn, :]
                k_inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(kf, kf)), eps_f), high_precision=True)
                ko_rows[r0 : r0 + norm_row_tile_gdn, :] = pl.cast(
                    pl.row_expand_mul(kf, k_inv), target_type=pl.FP16, mode="rint"
                )

        for blk in pl.spmd(1, name_hint="gdn_p1_gate"):
            if blk == 0:
                log_row = pl.cast(pl.reshape(a_log[:], [1, h_v]), target_type=pl.FP32)
                bias_row = pl.cast(pl.reshape(dt_bias[:], [1, h_v]), target_type=pl.FP32)
                decay_row = pl.neg(pl.exp(log_row))
                bf = pl.slice(
                    b_raw, [CHUNK_TILE, h_v], [0, 0], valid_shape=[chunk_tokens, h_v], pad_value=0, clamp=True
                )
                af = pl.slice(
                    a_raw, [CHUNK_TILE, h_v], [0, 0], valid_shape=[chunk_tokens, h_v], pad_value=0, clamp=True
                )
                beta_tile = pl.recip(pl.add(pl.exp(pl.neg(bf)), 1.0), high_precision=True)
                shifted = pl.col_expand_add(af, bias_row)
                zero_gate = pl.full([CHUNK_TILE, h_v], dtype=pl.FP32, value=0.0)
                soft = pl.add(
                    pl.maximum(shifted, zero_gate),
                    pl.log(pl.add(pl.exp(pl.neg(pl.abs(shifted))), 1.0), high_precision=True),
                )
                g_tile = pl.col_expand_mul(soft, decay_row)
                beta_row_p[0:CHUNK_TILE, :] = beta_tile
                g_p[0:CHUNK_TILE, :] = g_tile
                z_g = pl.full([1, h_v], dtype=pl.FP32, value=0.0)
                for rr in pl.range(CHUNK_TILE):
                    if rr >= valid_t:
                        g_p[rr : rr + 1, :] = z_g
                        beta_row_p[rr : rr + 1, :] = z_g
                beta_p[:, 0:CHUNK_TILE] = pl.transpose(beta_row_p[0:CHUNK_TILE, :], 0, 1)

        return conv_state, z_raw, q_p, k_p, v_p, beta_p, g_p

    @pl.jit
    def gdn_layer_prefill_delta_ffn(
        x: pl.Tensor[[chunk_tokens, hs], pl.BF16],
        z_raw: pl.Tensor[[chunk_tokens, val_w], pl.FP32],
        q_p: pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        k_p: pl.Tensor[[t_pad_gdn, hg, dk], pl.FP16],
        v_p: pl.Tensor[[t_pad_gdn, h_v, dv], pl.FP16],
        beta_p: pl.Tensor[[h_v, t_pad_gdn], pl.FP32],
        g_p: pl.Tensor[[t_pad_gdn, h_v], pl.FP32],
        norm_w: pl.Tensor[[dv], pl.BF16],
        w_out_proj: pl.Tensor[[hs, val_w], pl.BF16],
        post_ln_w: pl.Tensor[[hs], pl.BF16],
        w_gate: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_up: pl.Tensor[[inter_dim, hs], pl.BF16],
        w_down: pl.Tensor[[hs, inter_dim], pl.BF16],
        tril: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        mask_strict: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        eye: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        m_diag: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP16],
        recurrent_state: pl.InOut[pl.Tensor[[h_v, dk, dv], pl.FP32]],
        out: pl.Out[pl.Tensor[[chunk_tokens, hs], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[h_v, dk, dv], pl.FP32],
        pl.Tensor[[chunk_tokens, hs], pl.BF16],
    ]:
        g_sum = pl.create_tensor([h_v, t_pad_gdn], dtype=pl.FP32)
        a_mat = pl.create_tensor([t_pad_gdn, h_v, CHUNK_TILE], dtype=pl.FP16)
        a_inv = pl.create_tensor([t_pad_gdn, h_v, CHUNK_TILE], dtype=pl.FP16)
        w_wy = pl.create_tensor([t_pad_gdn, h_v, dk], dtype=pl.FP16)
        u_wy = pl.create_tensor([t_pad_gdn, h_v, dv], dtype=pl.FP16)
        state_snap = pl.create_tensor([nchunk_delta * h_v * dk, dv], dtype=pl.FP16)
        v_new = pl.create_tensor([t_pad_gdn, h_v, dv], dtype=pl.FP16)
        gdn_o = pl.create_tensor([chunk_tokens, val_w], dtype=pl.FP32)

        g_sum = _chunk_cumsum(g_p, tril, g_sum)
        a_mat = _scaled_dot_kkt(k_p, beta_p, g_sum, mask_strict, a_mat)
        a_inv = _solve_tril(a_mat, eye, m_diag, a_inv)
        w_wy, u_wy = _wy_fast(k_p, v_p, a_inv, beta_p, g_sum, w_wy, u_wy)
        state_snap, v_new, recurrent_state = _chunk_h(
            k_p, w_wy, u_wy, g_sum, state_snap, v_new, recurrent_state
        )
        gdn_o = _chunk_o(q_p, k_p, v_new, state_snap, g_sum, tril, gdn_o)
        out = _gdn_prefill_out_ffn(
            x, gdn_o, z_raw, norm_w, w_out_proj, post_ln_w, w_gate, w_up, w_down, out
        )
        return recurrent_state, out

    return (gdn_layer_prefill_conv_norm_gate, gdn_layer_prefill_delta_ffn)


@dataclass(frozen=True)
class _CompositeIOBuffers:
    tokens: int
    hidden_a: BufferHandle
    hidden_b: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, BufferHandle]:
        return (self.hidden_a, self.hidden_b)


@dataclass(frozen=True)
class _GdnPrefillSplitBuffers:
    tokens: int
    z_raw: BufferHandle
    q_p: BufferHandle
    k_p: BufferHandle
    v_p: BufferHandle
    beta_p: BufferHandle
    g_p: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (self.z_raw, self.q_p, self.k_p, self.v_p, self.beta_p, self.g_p)


class PyPTOCompositeLayerExecutor:
    """Composite full Decoder Layer executor for Ascend950.

    Compiles and registers at most 5 reusable programs across all 64 layers:
      - ``gdn_layer_decode`` (T=1 GDN layer, 1 launch on all runtimes)
      - ``gdn_layer_prefill`` (T_chunk=64 GDN layer, 1 launch on ``percounter`` / ``host_build_graph``)
      - ``gdn_layer_prefill_cng`` + ``gdn_layer_prefill_delta_ffn`` (verified 2-launch split
        on ``tensormap_and_ringbuffer`` avoiding TMR's single-scope multi-stage race)
      - ``attn_layer_decode`` (T=1 FullAttn layer with runtime ``seq_pos``, 1 launch on all runtimes)
      - ``attn_layer_prefill`` (T_chunk=64 FullAttn layer with runtime ``seq_pos``, ``valid_t``, 1 launch)
    """

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        *,
        max_seq: int = DEFAULT_P2_MAX_SEQ,
        chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
        runtime: str | None = None,
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        if not isinstance(config, Qwen38FullConfig):
            raise TypeError(f"Expected Qwen38FullConfig, got {type(config).__name__}")
        validate_attn_a5_config(config)
        _validate_gdn_layer_a5_config(config)
        _validate_positive_int("max_seq", max_seq)
        _validate_positive_int("chunk_tokens", chunk_tokens)
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOCompositeLayerExecutor on a poisoned backend")

        backend_rt = _backend_runtime_name(backend)
        if runtime is None:
            req_rt = backend_rt
        else:
            if not isinstance(runtime, str):
                raise TypeError(f"runtime must be str | None, got {type(runtime).__name__}")
            req_rt = _resolve_runtime_name(runtime)
        if req_rt not in _SUPPORTED_RUNTIMES:
            raise CompilationError(
                f"PyPTOCompositeLayerExecutor supports runtime in {_SUPPORTED_RUNTIMES!r}, got {req_rt!r}"
            )
        if backend_rt != req_rt:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match requested runtime {req_rt!r}"
            )

        self._backend = backend
        self._config = config
        self._max_seq = max_seq
        self._chunk_tokens = chunk_tokens
        self._runtime = req_rt
        self._owns_backend = bool(owns_backend)
        self._closed = False

        self._inv_freq: BufferHandle | None = None
        self._gdn_constants: tuple[BufferHandle, BufferHandle, BufferHandle, BufferHandle] | None = None
        self._io_buffers: dict[int, _CompositeIOBuffers] = {}
        self._gdn_split_buffers: _GdnPrefillSplitBuffers | None = None
        self._gdn_decode_prog: CompiledProgramHandle | None = None
        self._gdn_prefill_prog: CompiledProgramHandle | None = None
        self._gdn_prefill_cng_prog: CompiledProgramHandle | None = None
        self._gdn_prefill_df_prog: CompiledProgramHandle | None = None
        self._attn_decode_progs: dict[int, CompiledProgramHandle] = {}
        self._attn_prefill_progs: dict[int, CompiledProgramHandle] = {}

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
    def chunk_tokens(self) -> int:
        return self._chunk_tokens

    @property
    def runtime(self) -> str:
        return self._runtime

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOCompositeLayerExecutor is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Backend is poisoned: {reason}")

    def _get_or_compile(
        self,
        spec: ProgramSpec,
        build_fn: Callable[[], Callable[..., object]],
        build_samples: Callable[[], tuple[object, ...]],
    ) -> CompiledProgramHandle:
        cache = _COMPILED_LAYER_CACHE.get(self._backend)
        if cache is None:
            cache = WeakValueDictionary()
            _COMPILED_LAYER_CACHE[self._backend] = cache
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

    def _ensure_gdn_constants(
        self,
    ) -> tuple[BufferHandle, BufferHandle, BufferHandle, BufferHandle]:
        if self._gdn_constants is not None and all(h.is_valid for h in self._gdn_constants):
            return self._gdn_constants
        tril_t = torch.tril(torch.ones((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32)).contiguous()
        rows = torch.arange(CHUNK_TILE)[:, None]
        cols = torch.arange(CHUNK_TILE)[None, :]
        mask_strict_t = (rows > cols).to(torch.float32).contiguous()
        eye_t = torch.eye(CHUNK_TILE, dtype=torch.float16).contiguous()
        blk_i = rows // BLOCK_TILE
        blk_j = cols // BLOCK_TILE
        m_diag_t = (-(blk_i == blk_j).to(torch.float16)).contiguous()
        allocated: list[BufferHandle] = []
        try:
            b_tril = self._backend.alloc_buffer(
                BufferSpec((CHUNK_TILE, CHUNK_TILE), "fp32", "weight"), slot_id=0, init_data=tril_t
            )
            allocated.append(b_tril)
            b_mask = self._backend.alloc_buffer(
                BufferSpec((CHUNK_TILE, CHUNK_TILE), "fp32", "weight"), slot_id=0, init_data=mask_strict_t
            )
            allocated.append(b_mask)
            b_eye = self._backend.alloc_buffer(
                BufferSpec((CHUNK_TILE, CHUNK_TILE), "fp16", "weight"), slot_id=0, init_data=eye_t
            )
            allocated.append(b_eye)
            b_mdiag = self._backend.alloc_buffer(
                BufferSpec((CHUNK_TILE, CHUNK_TILE), "fp16", "weight"), slot_id=0, init_data=m_diag_t
            )
            allocated.append(b_mdiag)
            self._gdn_constants = (b_tril, b_mask, b_eye, b_mdiag)
            return self._gdn_constants
        except Exception:
            for h in allocated:
                if h.is_valid:
                    try:
                        self._backend.free_buffer(h)
                    except Exception:
                        pass
            raise

    def _ensure_io_buffers(self, tokens: int) -> _CompositeIOBuffers:
        cached = self._io_buffers.get(tokens)
        if cached is not None and all(h.is_valid for h in cached.all_handles()):
            return cached
        hs = self._config.hidden_size
        ha = self._backend.alloc_buffer(BufferSpec((tokens, hs), "bf16", "io"))
        try:
            hb = self._backend.alloc_buffer(BufferSpec((tokens, hs), "bf16", "io"))
        except Exception:
            if ha.is_valid:
                try:
                    self._backend.free_buffer(ha)
                except Exception:
                    pass
            raise
        bufs = _CompositeIOBuffers(tokens=tokens, hidden_a=ha, hidden_b=hb)
        self._io_buffers[tokens] = bufs
        return bufs

    def _ensure_gdn_decode_prog(self) -> CompiledProgramHandle:
        if self._gdn_decode_prog is not None and self._gdn_decode_prog.is_registered:
            return self._gdn_decode_prog
        c = self._config
        g = c.gdn_config
        tag = _config_tag(c)
        spec = ProgramSpec(
            program_id=f"comp_gdn_layer_dec_{tag}_rt_{self._runtime}",
            kernel_name="gdn_decoder_layer_decode",
            dtype="bf16",
            shape_bucket=(1, c.hidden_size, c.intermediate_size),
            extra_key=(f"rt={self._runtime}", "comp_gdn_layer_dec"),
        )
        hs, inter = c.hidden_size, c.intermediate_size
        hv, dk, dv = g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim
        qkv_w, val_w = g.qkv_width, g.value_width
        kc = g.linear_conv_kernel_dim
        handle = self._get_or_compile(
            spec,
            lambda: make_gdn_decoder_layer_decode_kernel(c),
            lambda: (
                torch.empty((1, hs), dtype=torch.bfloat16),
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((qkv_w, hs), dtype=torch.bfloat16),
                torch.empty((val_w, hs), dtype=torch.bfloat16),
                torch.empty((hv, hs), dtype=torch.bfloat16),
                torch.empty((hv, hs), dtype=torch.bfloat16),
                torch.empty((qkv_w, 1, kc), dtype=torch.bfloat16),
                torch.empty((hv,), dtype=torch.bfloat16),
                torch.empty((hv,), dtype=torch.bfloat16),
                torch.empty((dv,), dtype=torch.bfloat16),
                torch.empty((hs, val_w), dtype=torch.bfloat16),
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((hs, inter), dtype=torch.bfloat16),
                torch.empty((kc - 1, qkv_w), dtype=torch.float32),
                torch.empty((hv, dk, dv), dtype=torch.float32),
                torch.empty((1, hs), dtype=torch.bfloat16),
            ),
        )
        self._gdn_decode_prog = handle
        return handle

    def _ensure_gdn_prefill_prog(self) -> CompiledProgramHandle:
        if self._gdn_prefill_prog is not None and self._gdn_prefill_prog.is_registered:
            return self._gdn_prefill_prog
        c = self._config
        g = c.gdn_config
        ct = self._chunk_tokens
        tag = _config_tag(c)
        spec = ProgramSpec(
            program_id=f"comp_gdn_layer_prefill_{tag}_ct{ct}_rt_{self._runtime}",
            kernel_name="gdn_decoder_layer_prefill",
            dtype="bf16",
            shape_bucket=(ct, c.hidden_size, c.intermediate_size),
            extra_key=(f"rt={self._runtime}", f"ct={ct}", "comp_gdn_layer_prefill"),
        )
        hs, inter = c.hidden_size, c.intermediate_size
        hv, dk, dv = g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim
        qkv_w, val_w = g.qkv_width, g.value_width
        kc = g.linear_conv_kernel_dim
        handle = self._get_or_compile(
            spec,
            lambda: make_gdn_decoder_layer_prefill_kernel(c, chunk_tokens=ct),
            lambda: (
                torch.empty((ct, hs), dtype=torch.bfloat16),
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((qkv_w, hs), dtype=torch.bfloat16),
                torch.empty((val_w, hs), dtype=torch.bfloat16),
                torch.empty((hv, hs), dtype=torch.bfloat16),
                torch.empty((hv, hs), dtype=torch.bfloat16),
                torch.empty((qkv_w, 1, kc), dtype=torch.bfloat16),
                torch.empty((hv,), dtype=torch.bfloat16),
                torch.empty((hv,), dtype=torch.bfloat16),
                torch.empty((dv,), dtype=torch.bfloat16),
                torch.empty((hs, val_w), dtype=torch.bfloat16),
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((hs, inter), dtype=torch.bfloat16),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
                ct,
                torch.empty((kc - 1, qkv_w), dtype=torch.float32),
                torch.empty((hv, dk, dv), dtype=torch.float32),
                torch.empty((ct, hs), dtype=torch.bfloat16),
            ),
        )
        self._gdn_prefill_prog = handle
        return handle

    def _ensure_gdn_prefill_split_buffers(self) -> _GdnPrefillSplitBuffers:
        cached = self._gdn_split_buffers
        if cached is not None and cached.tokens == self._chunk_tokens and all(
            h.is_valid for h in cached.all_handles()
        ):
            return cached
        c = self._config
        g = c.gdn_config
        ct = self._chunk_tokens
        specs = (
            BufferSpec((ct, g.value_width), "fp32", "io"),
            BufferSpec((CHUNK_TILE, g.linear_num_key_heads, g.linear_key_head_dim), "fp16", "io"),
            BufferSpec((CHUNK_TILE, g.linear_num_key_heads, g.linear_key_head_dim), "fp16", "io"),
            BufferSpec((CHUNK_TILE, g.linear_num_value_heads, g.linear_value_head_dim), "fp16", "io"),
            BufferSpec((g.linear_num_value_heads, CHUNK_TILE), "fp32", "io"),
            BufferSpec((CHUNK_TILE, g.linear_num_value_heads), "fp32", "io"),
        )
        allocated: list[BufferHandle] = []
        try:
            for sp in specs:
                allocated.append(self._backend.alloc_buffer(sp, slot_id=0))
            bufs = _GdnPrefillSplitBuffers(
                tokens=ct,
                z_raw=allocated[0],
                q_p=allocated[1],
                k_p=allocated[2],
                v_p=allocated[3],
                beta_p=allocated[4],
                g_p=allocated[5],
            )
            self._gdn_split_buffers = bufs
            return bufs
        except Exception:
            for h in allocated:
                if h.is_valid:
                    try:
                        self._backend.free_buffer(h)
                    except Exception:
                        pass
            raise

    def _ensure_gdn_prefill_split_progs(
        self,
    ) -> tuple[CompiledProgramHandle, CompiledProgramHandle]:
        p1 = self._gdn_prefill_cng_prog
        p2 = self._gdn_prefill_df_prog
        if p1 is not None and p1.is_registered and p2 is not None and p2.is_registered:
            return (p1, p2)
        c = self._config
        g = c.gdn_config
        ct = self._chunk_tokens
        tag = _config_tag(c)
        hs, inter = c.hidden_size, c.intermediate_size
        hv, hg = g.linear_num_value_heads, g.linear_num_key_heads
        dk, dv = g.linear_key_head_dim, g.linear_value_head_dim
        qkv_w, val_w = g.qkv_width, g.value_width
        kc = g.linear_conv_kernel_dim
        cng_fn, df_fn = make_gdn_decoder_layer_prefill_split_kernels(c, chunk_tokens=ct)
        spec1 = ProgramSpec(
            program_id=f"comp_gdn_layer_prefill_cng_{tag}_ct{ct}_rt_{self._runtime}",
            kernel_name="gdn_layer_prefill_conv_norm_gate",
            dtype="bf16",
            shape_bucket=(ct, hs, inter),
            extra_key=(f"rt={self._runtime}", f"ct={ct}", "comp_gdn_layer_prefill_cng"),
        )
        spec2 = ProgramSpec(
            program_id=f"comp_gdn_layer_prefill_df_{tag}_ct{ct}_rt_{self._runtime}",
            kernel_name="gdn_layer_prefill_delta_ffn",
            dtype="bf16",
            shape_bucket=(ct, hs, inter),
            extra_key=(f"rt={self._runtime}", f"ct={ct}", "comp_gdn_layer_prefill_df"),
        )
        h1 = self._get_or_compile(
            spec1,
            lambda: cng_fn,
            lambda: (
                torch.empty((ct, hs), dtype=torch.bfloat16),
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((qkv_w, hs), dtype=torch.bfloat16),
                torch.empty((val_w, hs), dtype=torch.bfloat16),
                torch.empty((hv, hs), dtype=torch.bfloat16),
                torch.empty((hv, hs), dtype=torch.bfloat16),
                torch.empty((qkv_w, 1, kc), dtype=torch.bfloat16),
                torch.empty((hv,), dtype=torch.bfloat16),
                torch.empty((hv,), dtype=torch.bfloat16),
                ct,
                torch.empty((kc - 1, qkv_w), dtype=torch.float32),
                torch.empty((ct, val_w), dtype=torch.float32),
                torch.empty((CHUNK_TILE, hg, dk), dtype=torch.float16),
                torch.empty((CHUNK_TILE, hg, dk), dtype=torch.float16),
                torch.empty((CHUNK_TILE, hv, dv), dtype=torch.float16),
                torch.empty((hv, CHUNK_TILE), dtype=torch.float32),
                torch.empty((CHUNK_TILE, hv), dtype=torch.float32),
            ),
        )
        h2 = self._get_or_compile(
            spec2,
            lambda: df_fn,
            lambda: (
                torch.empty((ct, hs), dtype=torch.bfloat16),
                torch.empty((ct, val_w), dtype=torch.float32),
                torch.empty((CHUNK_TILE, hg, dk), dtype=torch.float16),
                torch.empty((CHUNK_TILE, hg, dk), dtype=torch.float16),
                torch.empty((CHUNK_TILE, hv, dv), dtype=torch.float16),
                torch.empty((hv, CHUNK_TILE), dtype=torch.float32),
                torch.empty((CHUNK_TILE, hv), dtype=torch.float32),
                torch.empty((dv,), dtype=torch.bfloat16),
                torch.empty((hs, val_w), dtype=torch.bfloat16),
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((hs, inter), dtype=torch.bfloat16),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
                torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
                torch.empty((hv, dk, dv), dtype=torch.float32),
                torch.empty((ct, hs), dtype=torch.bfloat16),
            ),
        )
        self._gdn_prefill_cng_prog = h1
        self._gdn_prefill_df_prog = h2
        return (h1, h2)

    def _ensure_attn_decode_prog(self, max_seq: int | None = None) -> CompiledProgramHandle:
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        cached = self._attn_decode_progs.get(ms)
        if cached is not None and cached.is_registered:
            return cached
        c = self._config
        tag = _config_tag(c)
        spec = ProgramSpec(
            program_id=f"comp_attn_layer_dec_{tag}_ms{ms}_rt_{self._runtime}",
            kernel_name="attn_decoder_layer_decode",
            dtype="bf16",
            shape_bucket=(1, c.hidden_size, c.intermediate_size),
            extra_key=(f"rt={self._runtime}", f"ms={ms}", "comp_attn_layer_dec"),
        )
        hs, inter = c.hidden_size, c.intermediate_size
        hkv, d = c.num_key_value_heads, c.head_dim
        half_rot = c.rotary_dim // 2
        handle = self._get_or_compile(
            spec,
            lambda: make_attn_decoder_layer_decode_kernel(c, max_seq=ms),
            lambda: (
                torch.empty((1, hs), dtype=torch.bfloat16),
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
                torch.empty((ms, hkv, d), dtype=torch.bfloat16),
                torch.empty((ms, hkv, d), dtype=torch.bfloat16),
                torch.empty((1, hs), dtype=torch.bfloat16),
            ),
        )
        self._attn_decode_progs[ms] = handle
        return handle

    def _ensure_attn_prefill_prog(self, max_seq: int | None = None) -> CompiledProgramHandle:
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        cached = self._attn_prefill_progs.get(ms)
        if cached is not None and cached.is_registered:
            return cached
        c = self._config
        ct = self._chunk_tokens
        tag = _config_tag(c)
        spec = ProgramSpec(
            program_id=f"comp_attn_layer_prefill_{tag}_ct{ct}_ms{ms}_rt_{self._runtime}",
            kernel_name="attn_decoder_layer_prefill",
            dtype="bf16",
            shape_bucket=(ct, c.hidden_size, c.intermediate_size),
            extra_key=(f"rt={self._runtime}", f"ct={ct}", f"ms={ms}", "comp_attn_layer_prefill"),
        )
        hs, inter = c.hidden_size, c.intermediate_size
        hkv, d = c.num_key_value_heads, c.head_dim
        half_rot = c.rotary_dim // 2
        handle = self._get_or_compile(
            spec,
            lambda: make_attn_decoder_layer_prefill_kernel(c, chunk_tokens=ct, max_seq=ms),
            lambda: (
                torch.empty((ct, hs), dtype=torch.bfloat16),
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
                ct,
                torch.empty((ms, hkv, d), dtype=torch.bfloat16),
                torch.empty((ms, hkv, d), dtype=torch.bfloat16),
                torch.empty((ct, hs), dtype=torch.bfloat16),
            ),
        )
        self._attn_prefill_progs[ms] = handle
        return handle

    def prepare_decode(self, *, max_seq: int | None = None) -> None:
        self._require_open()
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        self._ensure_inv_freq()
        self._ensure_io_buffers(1)
        self._ensure_gdn_decode_prog()
        self._ensure_attn_decode_prog(ms)

    def prepare_prefill(self, *, max_seq: int | None = None) -> None:
        self._require_open()
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        self._ensure_inv_freq()
        self._ensure_gdn_constants()
        self._ensure_io_buffers(self._chunk_tokens)
        if self._runtime == "tensormap_and_ringbuffer":
            self._ensure_gdn_prefill_split_buffers()
            self._ensure_gdn_prefill_split_progs()
        else:
            self._ensure_gdn_prefill_prog()
        self._ensure_attn_prefill_prog(ms)

    def prepare(
        self,
        *,
        prefill: bool = True,
        decode: bool = True,
        max_seq: int | None = None,
    ) -> None:
        self._require_open()
        if decode:
            self.prepare_decode(max_seq=max_seq)
        if prefill:
            self.prepare_prefill(max_seq=max_seq)

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        """Return currently registered composite layer programs."""
        out: dict[str, CompiledProgramHandle] = {}
        for name, prog in (
            ("gdn_layer_decode", self._gdn_decode_prog),
            ("gdn_layer_prefill", self._gdn_prefill_prog),
            ("gdn_layer_prefill_cng", self._gdn_prefill_cng_prog),
            ("gdn_layer_prefill_delta_ffn", self._gdn_prefill_df_prog),
        ):
            if prog is not None and prog.is_registered:
                out[name] = prog
        for ms, prog in sorted(self._attn_decode_progs.items()):
            if prog.is_registered:
                key = "attn_layer_decode" if ms == self._max_seq else f"attn_layer_decode_ms{ms}"
                out[key] = prog
        for ms, prog in sorted(self._attn_prefill_progs.items()):
            if prog.is_registered:
                key = "attn_layer_prefill" if ms == self._max_seq else f"attn_layer_prefill_ms{ms}"
                out[key] = prog
        return out

    def _resolve_gdn_layer_weights(
        self,
        weights: ResidentGdnLayerWeights | GdnDecoderLayerWeights,
    ) -> tuple[ResidentGdnLayerWeights, bool]:
        if isinstance(weights, ResidentGdnLayerWeights):
            _validate_resident_norm_weights(weights.norms, self._config.hidden_size)
            _validate_resident_gdn_weights(weights.linear_attn, self._config.gdn_config)
            _validate_resident_mlp_weights(weights.mlp, self._config)
            return weights, False
        if isinstance(weights, GdnDecoderLayerWeights):
            res = alloc_decoder_layer_weights(self._backend, weights, self._config)
            assert isinstance(res, ResidentGdnLayerWeights)
            return res, True
        raise TypeError(
            f"Expected ResidentGdnLayerWeights or GdnDecoderLayerWeights, got {type(weights).__name__}"
        )

    def _resolve_attn_layer_weights(
        self,
        weights: ResidentAttnLayerWeights | AttnDecoderLayerWeights,
    ) -> tuple[ResidentAttnLayerWeights, bool]:
        if isinstance(weights, ResidentAttnLayerWeights):
            _validate_resident_norm_weights(weights.norms, self._config.hidden_size)
            validate_attn_weight_handles(weights.self_attn, self._config)
            _validate_resident_mlp_weights(weights.mlp, self._config)
            return weights, False
        if isinstance(weights, AttnDecoderLayerWeights):
            res = alloc_decoder_layer_weights(self._backend, weights, self._config)
            assert isinstance(res, ResidentAttnLayerWeights)
            return res, True
        raise TypeError(
            f"Expected ResidentAttnLayerWeights or AttnDecoderLayerWeights, got {type(weights).__name__}"
        )

    def alloc_model_state(
        self,
        layer_types: Sequence[str] | None = None,
        *,
        max_seq: int | None = None,
    ) -> HybridDeviceState:
        """Allocate zero-initialized device state across a hybrid sequence of GDN + FullAttn layers."""
        self._require_open()
        ltypes = tuple(self._config.layer_types if layer_types is None else layer_types)
        if not ltypes:
            raise UnsupportedShapeError("layer_types must be non-empty")
        for lt in ltypes:
            if lt not in ("linear_attention", "full_attention"):
                raise UnsupportedShapeError(f"Unsupported layer_type {lt!r}")
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        g = self._config.gdn_config
        conv_shape = (g.linear_conv_kernel_dim - 1, g.qkv_width)
        rec_shape = (g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim)
        kv_shape = (ms, self._config.num_key_value_heads, self._config.head_dim)

        gdn_conv: dict[int, BufferHandle] = {}
        gdn_rec: dict[int, BufferHandle] = {}
        attn_k: dict[int, BufferHandle] = {}
        attn_v: dict[int, BufferHandle] = {}
        allocated: list[BufferHandle] = []
        try:
            for layer_idx, lt in enumerate(ltypes):
                if lt == "linear_attention":
                    cb = self._backend.alloc_buffer(
                        BufferSpec(conv_shape, "fp32", "state", zero_init=True), slot_id=layer_idx
                    )
                    allocated.append(cb)
                    rb = self._backend.alloc_buffer(
                        BufferSpec(rec_shape, "fp32", "state", zero_init=True), slot_id=layer_idx
                    )
                    allocated.append(rb)
                    gdn_conv[layer_idx] = cb
                    gdn_rec[layer_idx] = rb
                else:
                    kb = self._backend.alloc_buffer(
                        BufferSpec(kv_shape, "bf16", "state", zero_init=True), slot_id=layer_idx
                    )
                    allocated.append(kb)
                    vb = self._backend.alloc_buffer(
                        BufferSpec(kv_shape, "bf16", "state", zero_init=True), slot_id=layer_idx
                    )
                    allocated.append(vb)
                    attn_k[layer_idx] = kb
                    attn_v[layer_idx] = vb
            return HybridDeviceState(
                config=self._config,
                layer_types=ltypes,
                max_seq=ms,
                gdn_conv_states=gdn_conv,
                gdn_recurrent_states=gdn_rec,
                attn_k_caches=attn_k,
                attn_v_caches=attn_v,
                seq_pos=0,
                is_valid=True,
                invalid_reason=None,
            )
        except Exception:
            for h in allocated:
                if h.is_valid:
                    try:
                        self._backend.free_buffer(h)
                    except Exception:
                        pass
            raise

    def free_model_state(self, state: HybridDeviceState) -> None:
        """Free all device state handles belonging to a HybridDeviceState."""
        for h in state.all_handles():
            if h.is_valid:
                try:
                    self._backend.free_buffer(h)
                except Exception:
                    pass
        state.is_valid = False
        state.invalid_reason = "freed"

    def run_gdn_layer_decode_step(
        self,
        x_t: BufferHandle | HostArray,
        layer_weights: ResidentGdnLayerWeights | GdnDecoderLayerWeights,
        *,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one T=1 GDN Decoder Layer decode step in 1 launch."""
        self._require_open()
        c = self._config
        g = c.gdn_config
        _validate_handle(conv_state, "conv_state", (g.linear_conv_kernel_dim - 1, g.qkv_width), "fp32")
        _validate_handle(
            recurrent_state,
            "recurrent_state",
            (g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim),
            "fp32",
        )
        hx: torch.Tensor | None = None
        if isinstance(x_t, BufferHandle):
            _validate_handle(x_t, "x_t", (1, c.hidden_size), "bf16")
        else:
            hx = to_host_torch_tensor(x_t, expected_shape=(1, c.hidden_size), expected_dtype="bf16")
        if out_buf is not None:
            _validate_handle(out_buf, "out_buf", (1, c.hidden_size), "bf16")
            if isinstance(x_t, BufferHandle) and x_t is out_buf:
                raise UnsupportedShapeError("out_buf must be distinct from input BufferHandle for 1-launch layer")
        self.prepare_decode()
        res_w, owns_w = self._resolve_gdn_layer_weights(layer_weights)
        io = self._ensure_io_buffers(1)
        try:
            h2d_bytes = 0
            if isinstance(x_t, BufferHandle):
                x_buf = x_t
            else:
                assert hx is not None
                self._backend.copy_h2d(io.hidden_a, hx)
                h2d_bytes += int(hx.numel() * hx.element_size())
                x_buf = io.hidden_a
            target_out = io.hidden_b if out_buf is None else out_buf
            if x_buf is target_out:
                raise UnsupportedShapeError("out_buf must be distinct from input BufferHandle for 1-launch layer")
            prog = self._ensure_gdn_decode_prog()
            t0 = time.perf_counter()
            res = self._backend.run(
                prog,
                [
                    x_buf,
                    res_w.norms.input_layernorm,
                    res_w.linear_attn.in_proj_qkv,
                    res_w.linear_attn.in_proj_z,
                    res_w.linear_attn.in_proj_a,
                    res_w.linear_attn.in_proj_b,
                    res_w.linear_attn.conv1d_weight,
                    res_w.linear_attn.a_log,
                    res_w.linear_attn.dt_bias,
                    res_w.linear_attn.norm_weight,
                    res_w.linear_attn.out_proj,
                    res_w.norms.post_attention_layernorm,
                    res_w.mlp.gate_proj,
                    res_w.mlp.up_proj,
                    res_w.mlp.down_proj,
                    conv_state,
                    recurrent_state,
                ],
                [target_out],
            )
            h2d_bytes += int(res.copy_bytes_h2d)
            d2h_bytes = int(res.copy_bytes_d2h)
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = target_out
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(1, c.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(result_out.numel() * result_out.element_size())
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=res.device_time_ms,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "composite_gdn_layer_decode_t1",
                    "seq_len": 1,
                    "launch_count": 1,
                    "programs": (prog.program_id,),
                },
                profile=res.profile,
            )
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def run_gdn_layer_prefill_chunk(
        self,
        x: BufferHandle | HostArray,
        layer_weights: ResidentGdnLayerWeights | GdnDecoderLayerWeights,
        *,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        valid_t: int | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one GDN Decoder Layer prefill chunk (`valid_t <= chunk_tokens`) in 1 launch."""
        self._require_open()
        c = self._config
        g = c.gdn_config
        ct = self._chunk_tokens
        _validate_handle(conv_state, "conv_state", (g.linear_conv_kernel_dim - 1, g.qkv_width), "fp32")
        _validate_handle(
            recurrent_state,
            "recurrent_state",
            (g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim),
            "fp32",
        )
        hx: torch.Tensor | None = None
        if isinstance(x, BufferHandle):
            _validate_handle(x, "x", (ct, c.hidden_size), "bf16")
            eff_t = ct if valid_t is None else _validate_positive_int("valid_t", valid_t)
        else:
            hx = to_host_torch_tensor(x, expected_dtype="bf16")
            if hx.ndim != 2 or hx.shape[1] != c.hidden_size or not (1 <= int(hx.shape[0]) <= ct):
                raise UnsupportedShapeError(
                    f"x chunk must have shape [1..{ct}, {c.hidden_size}], got {tuple(hx.shape)}"
                )
            eff_t = int(hx.shape[0]) if valid_t is None else _validate_positive_int("valid_t", valid_t)
            if eff_t > int(hx.shape[0]):
                raise UnsupportedShapeError(f"valid_t={eff_t} > x rows={int(hx.shape[0])}")
        if eff_t > ct:
            raise UnsupportedShapeError(f"valid_t={eff_t} exceeds chunk_tokens={ct}")
        if out_buf is not None:
            _validate_handle(out_buf, "out_buf", (ct, c.hidden_size), "bf16")
            if isinstance(x, BufferHandle) and x is out_buf:
                raise UnsupportedShapeError("out_buf must be distinct from input BufferHandle for 1-launch layer")
        self.prepare_prefill()
        res_w, owns_w = self._resolve_gdn_layer_weights(layer_weights)
        io = self._ensure_io_buffers(ct)
        try:
            h2d_bytes = 0
            if isinstance(x, BufferHandle):
                x_buf = x
            else:
                assert hx is not None
                if int(hx.shape[0]) == ct:
                    stage = hx.contiguous()
                else:
                    stage = torch.zeros((ct, c.hidden_size), dtype=torch.bfloat16)
                    stage[:eff_t].copy_(hx[:eff_t])
                self._backend.copy_h2d(io.hidden_a, stage)
                h2d_bytes += int(stage.numel() * stage.element_size())
                x_buf = io.hidden_a
            target_out = io.hidden_b if out_buf is None else out_buf
            if x_buf is target_out:
                raise UnsupportedShapeError("out_buf must be distinct from input BufferHandle for 1-launch layer")
            b_tril, b_mask, b_eye, b_mdiag = self._ensure_gdn_constants()
            t0 = time.perf_counter()
            if self._runtime == "tensormap_and_ringbuffer":
                prog1, prog2 = self._ensure_gdn_prefill_split_progs()
                sb = self._ensure_gdn_prefill_split_buffers()
                res1 = self._backend.run(
                    prog1,
                    [
                        x_buf,
                        res_w.norms.input_layernorm,
                        res_w.linear_attn.in_proj_qkv,
                        res_w.linear_attn.in_proj_z,
                        res_w.linear_attn.in_proj_a,
                        res_w.linear_attn.in_proj_b,
                        res_w.linear_attn.conv1d_weight,
                        res_w.linear_attn.a_log,
                        res_w.linear_attn.dt_bias,
                        eff_t,
                        conv_state,
                    ],
                    [sb.z_raw, sb.q_p, sb.k_p, sb.v_p, sb.beta_p, sb.g_p],
                )
                res = self._backend.run(
                    prog2,
                    [
                        x_buf,
                        sb.z_raw,
                        sb.q_p,
                        sb.k_p,
                        sb.v_p,
                        sb.beta_p,
                        sb.g_p,
                        res_w.linear_attn.norm_weight,
                        res_w.linear_attn.out_proj,
                        res_w.norms.post_attention_layernorm,
                        res_w.mlp.gate_proj,
                        res_w.mlp.up_proj,
                        res_w.mlp.down_proj,
                        b_tril,
                        b_mask,
                        b_eye,
                        b_mdiag,
                        recurrent_state,
                    ],
                    [target_out],
                )
                h2d_bytes += int(res1.copy_bytes_h2d) + int(res.copy_bytes_h2d)
                d2h_bytes = int(res1.copy_bytes_d2h) + int(res.copy_bytes_d2h)
                dev_ms = (
                    (res1.device_time_ms + res.device_time_ms)
                    if (res1.device_time_ms is not None and res.device_time_ms is not None)
                    else None
                )
                launch_count = 2
                progs_used: tuple[str, ...] = (prog1.program_id, prog2.program_id)
            else:
                prog = self._ensure_gdn_prefill_prog()
                res = self._backend.run(
                    prog,
                    [
                        x_buf,
                        res_w.norms.input_layernorm,
                        res_w.linear_attn.in_proj_qkv,
                        res_w.linear_attn.in_proj_z,
                        res_w.linear_attn.in_proj_a,
                        res_w.linear_attn.in_proj_b,
                        res_w.linear_attn.conv1d_weight,
                        res_w.linear_attn.a_log,
                        res_w.linear_attn.dt_bias,
                        res_w.linear_attn.norm_weight,
                        res_w.linear_attn.out_proj,
                        res_w.norms.post_attention_layernorm,
                        res_w.mlp.gate_proj,
                        res_w.mlp.up_proj,
                        res_w.mlp.down_proj,
                        b_tril,
                        b_mask,
                        b_eye,
                        b_mdiag,
                        eff_t,
                        conv_state,
                        recurrent_state,
                    ],
                    [target_out],
                )
                h2d_bytes += int(res.copy_bytes_h2d)
                d2h_bytes = int(res.copy_bytes_d2h)
                dev_ms = res.device_time_ms
                launch_count = 1
                progs_used = (prog.program_id,)
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = target_out
            else:
                full_host = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(ct, c.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(full_host.numel() * full_host.element_size())
                result_out = full_host[:eff_t].clone()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=dev_ms,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "composite_gdn_layer_prefill",
                    "chunk_tokens": ct,
                    "valid_t": eff_t,
                    "launch_count": launch_count,
                    "programs": progs_used,
                },
                profile=res.profile,
            )
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def run_attn_layer_decode_step(
        self,
        x_t: BufferHandle | HostArray,
        layer_weights: ResidentAttnLayerWeights | AttnDecoderLayerWeights,
        *,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        seq_pos: int,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one T=1 FullAttn Decoder Layer decode step in 1 launch."""
        self._require_open()
        c = self._config
        if not isinstance(k_cache, BufferHandle) or len(k_cache.shape) != 3 or int(k_cache.shape[0]) <= 0:
            raise UnsupportedShapeError(
                f"k_cache must have shape [max_seq>0, {c.num_key_value_heads}, {c.head_dim}]"
            )
        ms = int(k_cache.shape[0])
        kv_shape = (ms, c.num_key_value_heads, c.head_dim)
        _validate_handle(k_cache, "k_cache", kv_shape, "bf16")
        _validate_handle(v_cache, "v_cache", kv_shape, "bf16")
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0 or seq_pos + 1 > ms:
            raise UnsupportedShapeError(f"seq_pos must be in [0, {ms - 1}], got {seq_pos!r}")
        hx: torch.Tensor | None = None
        if isinstance(x_t, BufferHandle):
            _validate_handle(x_t, "x_t", (1, c.hidden_size), "bf16")
        else:
            hx = to_host_torch_tensor(x_t, expected_shape=(1, c.hidden_size), expected_dtype="bf16")
        if out_buf is not None:
            _validate_handle(out_buf, "out_buf", (1, c.hidden_size), "bf16")
            if isinstance(x_t, BufferHandle) and x_t is out_buf:
                raise UnsupportedShapeError("out_buf must be distinct from input BufferHandle for 1-launch layer")
        self.prepare_decode(max_seq=ms)
        res_w, owns_w = self._resolve_attn_layer_weights(layer_weights)
        io = self._ensure_io_buffers(1)
        try:
            h2d_bytes = 0
            if isinstance(x_t, BufferHandle):
                x_buf = x_t
            else:
                assert hx is not None
                self._backend.copy_h2d(io.hidden_a, hx)
                h2d_bytes += int(hx.numel() * hx.element_size())
                x_buf = io.hidden_a
            target_out = io.hidden_b if out_buf is None else out_buf
            if x_buf is target_out:
                raise UnsupportedShapeError("out_buf must be distinct from input BufferHandle for 1-launch layer")
            inv_freq_h = self._ensure_inv_freq()
            prog = self._ensure_attn_decode_prog(ms)
            t0 = time.perf_counter()
            res = self._backend.run(
                prog,
                [
                    x_buf,
                    res_w.norms.input_layernorm,
                    res_w.self_attn.q_proj,
                    res_w.self_attn.k_proj,
                    res_w.self_attn.v_proj,
                    res_w.self_attn.o_proj,
                    res_w.self_attn.q_norm,
                    res_w.self_attn.k_norm,
                    inv_freq_h,
                    res_w.norms.post_attention_layernorm,
                    res_w.mlp.gate_proj,
                    res_w.mlp.up_proj,
                    res_w.mlp.down_proj,
                    seq_pos,
                    k_cache,
                    v_cache,
                ],
                [target_out],
            )
            h2d_bytes += int(res.copy_bytes_h2d)
            d2h_bytes = int(res.copy_bytes_d2h)
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = target_out
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(1, c.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(result_out.numel() * result_out.element_size())
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=res.device_time_ms,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "composite_attn_layer_decode_t1",
                    "seq_pos": seq_pos,
                    "seq_len": 1,
                    "launch_count": 1,
                    "programs": (prog.program_id,),
                },
                profile=res.profile,
            )
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def run_attn_layer_prefill_chunk(
        self,
        x: BufferHandle | HostArray,
        layer_weights: ResidentAttnLayerWeights | AttnDecoderLayerWeights,
        *,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        seq_pos: int,
        valid_t: int | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one FullAttn Decoder Layer prefill chunk (`valid_t <= chunk_tokens`) in 1 launch."""
        self._require_open()
        c = self._config
        ct = self._chunk_tokens
        if not isinstance(k_cache, BufferHandle) or len(k_cache.shape) != 3 or int(k_cache.shape[0]) <= 0:
            raise UnsupportedShapeError(
                f"k_cache must have shape [max_seq>0, {c.num_key_value_heads}, {c.head_dim}]"
            )
        ms = int(k_cache.shape[0])
        kv_shape = (ms, c.num_key_value_heads, c.head_dim)
        _validate_handle(k_cache, "k_cache", kv_shape, "bf16")
        _validate_handle(v_cache, "v_cache", kv_shape, "bf16")
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        hx: torch.Tensor | None = None
        if isinstance(x, BufferHandle):
            _validate_handle(x, "x", (ct, c.hidden_size), "bf16")
            eff_t = ct if valid_t is None else _validate_positive_int("valid_t", valid_t)
        else:
            hx = to_host_torch_tensor(x, expected_dtype="bf16")
            if hx.ndim != 2 or hx.shape[1] != c.hidden_size or not (1 <= int(hx.shape[0]) <= ct):
                raise UnsupportedShapeError(
                    f"x chunk must have shape [1..{ct}, {c.hidden_size}], got {tuple(hx.shape)}"
                )
            eff_t = int(hx.shape[0]) if valid_t is None else _validate_positive_int("valid_t", valid_t)
            if eff_t > int(hx.shape[0]):
                raise UnsupportedShapeError(f"valid_t={eff_t} > x rows={int(hx.shape[0])}")
        if eff_t > ct or seq_pos + eff_t > ms:
            raise UnsupportedShapeError(
                f"Invalid valid_t={eff_t} for chunk_tokens={ct}, seq_pos={seq_pos}, max_seq={ms}"
            )
        if out_buf is not None:
            _validate_handle(out_buf, "out_buf", (ct, c.hidden_size), "bf16")
            if isinstance(x, BufferHandle) and x is out_buf:
                raise UnsupportedShapeError("out_buf must be distinct from input BufferHandle for 1-launch layer")
        self.prepare_prefill(max_seq=ms)
        res_w, owns_w = self._resolve_attn_layer_weights(layer_weights)
        io = self._ensure_io_buffers(ct)
        try:
            h2d_bytes = 0
            if isinstance(x, BufferHandle):
                x_buf = x
            else:
                assert hx is not None
                if int(hx.shape[0]) == ct:
                    stage = hx.contiguous()
                else:
                    stage = torch.zeros((ct, c.hidden_size), dtype=torch.bfloat16)
                    stage[:eff_t].copy_(hx[:eff_t])
                self._backend.copy_h2d(io.hidden_a, stage)
                h2d_bytes += int(stage.numel() * stage.element_size())
                x_buf = io.hidden_a
            target_out = io.hidden_b if out_buf is None else out_buf
            if x_buf is target_out:
                raise UnsupportedShapeError("out_buf must be distinct from input BufferHandle for 1-launch layer")
            inv_freq_h = self._ensure_inv_freq()
            prog = self._ensure_attn_prefill_prog(ms)
            t0 = time.perf_counter()
            res = self._backend.run(
                prog,
                [
                    x_buf,
                    res_w.norms.input_layernorm,
                    res_w.self_attn.q_proj,
                    res_w.self_attn.k_proj,
                    res_w.self_attn.v_proj,
                    res_w.self_attn.o_proj,
                    res_w.self_attn.q_norm,
                    res_w.self_attn.k_norm,
                    inv_freq_h,
                    res_w.norms.post_attention_layernorm,
                    res_w.mlp.gate_proj,
                    res_w.mlp.up_proj,
                    res_w.mlp.down_proj,
                    seq_pos,
                    eff_t,
                    k_cache,
                    v_cache,
                ],
                [target_out],
            )
            h2d_bytes += int(res.copy_bytes_h2d)
            d2h_bytes = int(res.copy_bytes_d2h)
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = target_out
            else:
                full_host = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(ct, c.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(full_host.numel() * full_host.element_size())
                result_out = full_host[:eff_t].clone()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=res.device_time_ms,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "composite_attn_layer_prefill",
                    "seq_pos": seq_pos,
                    "chunk_tokens": ct,
                    "valid_t": eff_t,
                    "launch_count": 1,
                    "programs": (prog.program_id,),
                },
                profile=res.profile,
            )
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def run_gdn_layer_prefill(
        self,
        x: BufferHandle | HostArray,
        layer_weights: ResidentGdnLayerWeights | GdnDecoderLayerWeights,
        *,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run arbitrary-length GDN Decoder Layer prefill using 1 launch per chunk."""
        self._require_open()
        c = self._config
        g = c.gdn_config
        ct = self._chunk_tokens
        _validate_handle(conv_state, "conv_state", (g.linear_conv_kernel_dim - 1, g.qkv_width), "fp32")
        _validate_handle(
            recurrent_state,
            "recurrent_state",
            (g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim),
            "fp32",
        )
        if isinstance(x, BufferHandle):
            _validate_handle(x, "x", (ct, c.hidden_size), "bf16")
            self.prepare_prefill()
            return self.run_gdn_layer_prefill_chunk(
                x,
                layer_weights,
                conv_state=conv_state,
                recurrent_state=recurrent_state,
                valid_t=ct,
                return_device_buffer=return_device_buffer,
            )
        if return_device_buffer:
            raise UnsupportedShapeError("return_device_buffer=True requires BufferHandle x")
        hx = to_host_torch_tensor(x, expected_dtype="bf16")
        if hx.ndim != 2 or hx.shape[0] <= 0 or hx.shape[1] != c.hidden_size:
            raise UnsupportedShapeError(f"x must have shape [T>0, {c.hidden_size}], got {tuple(hx.shape)}")
        seq_len = int(hx.shape[0])
        self.prepare_prefill()
        res_w, owns_w = self._resolve_gdn_layer_weights(layer_weights)
        try:
            t0 = time.perf_counter()
            chunks: list[torch.Tensor] = []
            h2d_total = 0
            d2h_total = 0
            launches = 0
            for off in range(0, seq_len, ct):
                eff_t = min(ct, seq_len - off)
                chunk_out, r_c = self.run_gdn_layer_prefill_chunk(
                    hx[off : off + eff_t],
                    res_w,
                    conv_state=conv_state,
                    recurrent_state=recurrent_state,
                    valid_t=eff_t,
                    return_device_buffer=False,
                )
                assert isinstance(chunk_out, torch.Tensor)
                chunks.append(chunk_out)
                h2d_total += int(r_c.copy_bytes_h2d)
                d2h_total += int(r_c.copy_bytes_d2h)
                launches += int(r_c.metadata.get("launch_count", 1))
            full_out = torch.cat(chunks, dim=0)
            return full_out, ExecutionResult(
                outputs={"out": full_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "composite_gdn_layer_prefill",
                    "seq_len": seq_len,
                    "launch_count": launches,
                },
            )
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def run_attn_layer_prefill(
        self,
        x: BufferHandle | HostArray,
        layer_weights: ResidentAttnLayerWeights | AttnDecoderLayerWeights,
        *,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        seq_pos: int = 0,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run arbitrary-length FullAttn Decoder Layer prefill using 1 launch per chunk."""
        self._require_open()
        c = self._config
        ct = self._chunk_tokens
        if not isinstance(k_cache, BufferHandle) or len(k_cache.shape) != 3 or int(k_cache.shape[0]) <= 0:
            raise UnsupportedShapeError(
                f"k_cache must have shape [max_seq>0, {c.num_key_value_heads}, {c.head_dim}]"
            )
        ms = int(k_cache.shape[0])
        kv_shape = (ms, c.num_key_value_heads, c.head_dim)
        _validate_handle(k_cache, "k_cache", kv_shape, "bf16")
        _validate_handle(v_cache, "v_cache", kv_shape, "bf16")
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        if isinstance(x, BufferHandle):
            _validate_handle(x, "x", (ct, c.hidden_size), "bf16")
            if seq_pos + ct > ms:
                raise UnsupportedShapeError(
                    f"KV cache capacity exceeded: seq_pos={seq_pos} + T={ct} > max_seq={ms}"
                )
            self.prepare_prefill(max_seq=ms)
            return self.run_attn_layer_prefill_chunk(
                x,
                layer_weights,
                k_cache=k_cache,
                v_cache=v_cache,
                seq_pos=seq_pos,
                valid_t=ct,
                return_device_buffer=return_device_buffer,
            )
        if return_device_buffer:
            raise UnsupportedShapeError("return_device_buffer=True requires BufferHandle x")
        hx = to_host_torch_tensor(x, expected_dtype="bf16")
        if hx.ndim != 2 or hx.shape[0] <= 0 or hx.shape[1] != c.hidden_size:
            raise UnsupportedShapeError(f"x must have shape [T>0, {c.hidden_size}], got {tuple(hx.shape)}")
        seq_len = int(hx.shape[0])
        if seq_pos + seq_len > ms:
            raise UnsupportedShapeError(
                f"KV cache capacity exceeded: seq_pos={seq_pos} + T={seq_len} > max_seq={ms}"
            )
        self.prepare_prefill(max_seq=ms)
        res_w, owns_w = self._resolve_attn_layer_weights(layer_weights)
        try:
            t0 = time.perf_counter()
            chunks: list[torch.Tensor] = []
            h2d_total = 0
            d2h_total = 0
            launches = 0
            for off in range(0, seq_len, ct):
                eff_t = min(ct, seq_len - off)
                chunk_out, r_c = self.run_attn_layer_prefill_chunk(
                    hx[off : off + eff_t],
                    res_w,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    seq_pos=seq_pos + off,
                    valid_t=eff_t,
                    return_device_buffer=False,
                )
                assert isinstance(chunk_out, torch.Tensor)
                chunks.append(chunk_out)
                h2d_total += int(r_c.copy_bytes_h2d)
                d2h_total += int(r_c.copy_bytes_d2h)
                launches += int(r_c.metadata.get("launch_count", 1))
            full_out = torch.cat(chunks, dim=0)
            return full_out, ExecutionResult(
                outputs={"out": full_out},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "composite_attn_layer_prefill",
                    "seq_len": seq_len,
                    "seq_pos": seq_pos,
                    "launch_count": launches,
                },
            )
        finally:
            if owns_w:
                free_resident_layer_weights(self._backend, res_w)

    def forward_layers_resident(
        self,
        hidden: BufferHandle,
        layers_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
        state: HybridDeviceState,
        *,
        valid_tokens: int,
        physical_capacity: int | None = None,
        advance_seq_pos: bool = True,
        out_buf: BufferHandle | None = None,
    ) -> tuple[BufferHandle, ExecutionResult]:
        """Run a multi-layer GDN+FullAttn sequence purely device-resident at 1 launch/layer."""
        self._require_open()
        c = self._config
        if not state.is_valid:
            raise BackendError(f"HybridDeviceState is invalid: {state.invalid_reason}")
        if len(layers_weights) != len(state.layer_types):
            raise UnsupportedShapeError(
                f"layers_weights length ({len(layers_weights)}) != state.layer_types ({len(state.layer_types)})"
            )
        cap = int(hidden.shape[0]) if physical_capacity is None else physical_capacity
        if cap not in (1, self._chunk_tokens):
            raise UnsupportedShapeError(
                f"physical_capacity must be 1 or {self._chunk_tokens}, got {cap}"
            )
        _validate_handle(hidden, "hidden", (cap, c.hidden_size), "bf16")
        _validate_positive_int("valid_tokens", valid_tokens)
        if valid_tokens > cap:
            raise UnsupportedShapeError(f"valid_tokens ({valid_tokens}) > physical_capacity ({cap})")
        if state.seq_pos + valid_tokens > state.max_seq:
            raise UnsupportedShapeError(
                f"KV cache overflow: seq_pos={state.seq_pos} + valid_tokens={valid_tokens} > max_seq={state.max_seq}"
            )

        if cap == 1:
            self.prepare_decode(max_seq=state.max_seq)
        else:
            self.prepare_prefill(max_seq=state.max_seq)
        io = self._ensure_io_buffers(cap)
        target_final = None if out_buf is None else _validate_handle(out_buf, "out_buf", (cap, c.hidden_size), "bf16")

        n_layers = len(layers_weights)
        if n_layers == 0:
            return hidden, ExecutionResult(
                outputs={"out": hidden},
                host_time_ms=0.0,
                device_time_ms=None,
                copy_bytes_h2d=0,
                copy_bytes_d2h=0,
                metadata={"mode": "composite_layers_resident", "layer_count": 0, "launch_count": 0},
            )

        t0 = time.perf_counter()
        cur_in = hidden
        h2d_total = 0
        d2h_total = 0
        launches = 0
        try:
            for layer_idx, (l_type, l_w) in enumerate(zip(state.layer_types, layers_weights)):
                steps_left = (n_layers - 1) - layer_idx
                if target_final is None:
                    cur_out = io.hidden_a if cur_in is not io.hidden_a else io.hidden_b
                elif steps_left == 0:
                    cur_out = (
                        target_final
                        if target_final is not cur_in
                        else (io.hidden_a if cur_in is not io.hidden_a else io.hidden_b)
                    )
                else:
                    odd_buf = io.hidden_a if target_final is not io.hidden_a else io.hidden_b
                    even_buf = io.hidden_b if odd_buf is io.hidden_a else io.hidden_a
                    preferred = odd_buf if (steps_left % 2 == 1) else even_buf
                    cur_out = preferred if preferred is not cur_in else (even_buf if preferred is odd_buf else odd_buf)
                if cur_out is cur_in:
                    raise UnsupportedShapeError("Ping-pong output handle collided with input handle")

                if l_type == "linear_attention":
                    if not isinstance(l_w, ResidentGdnLayerWeights):
                        raise TypeError(f"Layer {layer_idx} expects ResidentGdnLayerWeights")
                    c_buf = state.gdn_conv_states[layer_idx]
                    r_buf = state.gdn_recurrent_states[layer_idx]
                    if cap == 1:
                        _, r_step = self.run_gdn_layer_decode_step(
                            cur_in,
                            l_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            out_buf=cur_out,
                            return_device_buffer=True,
                        )
                    else:
                        _, r_step = self.run_gdn_layer_prefill_chunk(
                            cur_in,
                            l_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            valid_t=valid_tokens,
                            out_buf=cur_out,
                            return_device_buffer=True,
                        )
                elif l_type == "full_attention":
                    if not isinstance(l_w, ResidentAttnLayerWeights):
                        raise TypeError(f"Layer {layer_idx} expects ResidentAttnLayerWeights")
                    kc_buf = state.attn_k_caches[layer_idx]
                    vc_buf = state.attn_v_caches[layer_idx]
                    if cap == 1:
                        _, r_step = self.run_attn_layer_decode_step(
                            cur_in,
                            l_w,
                            k_cache=kc_buf,
                            v_cache=vc_buf,
                            seq_pos=state.seq_pos,
                            out_buf=cur_out,
                            return_device_buffer=True,
                        )
                    else:
                        _, r_step = self.run_attn_layer_prefill_chunk(
                            cur_in,
                            l_w,
                            k_cache=kc_buf,
                            v_cache=vc_buf,
                            seq_pos=state.seq_pos,
                            valid_t=valid_tokens,
                            out_buf=cur_out,
                            return_device_buffer=True,
                        )
                else:
                    raise UnsupportedShapeError(f"Unsupported layer_type {l_type!r} at layer {layer_idx}")

                h2d_total += int(r_step.copy_bytes_h2d)
                d2h_total += int(r_step.copy_bytes_d2h)
                launches += int(r_step.metadata.get("launch_count", 1))
                cur_in = cur_out

            if advance_seq_pos:
                state.seq_pos += valid_tokens

            meta: dict[str, MetadataValue] = {
                "mode": "composite_layers_resident",
                "layer_count": n_layers,
                "valid_tokens": valid_tokens,
                "physical_capacity": cap,
                "launch_count": launches,
                "seq_pos_after": state.seq_pos,
            }
            return cur_in, ExecutionResult(
                outputs={"out": cur_in},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata=meta,
            )
        except Exception as exc:
            state.is_valid = False
            state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def close(self) -> None:
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                for io in self._io_buffers.values():
                    for h in io.all_handles():
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
                if self._gdn_split_buffers is not None:
                    for h in self._gdn_split_buffers.all_handles():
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
                if self._gdn_constants is not None:
                    for h in self._gdn_constants:
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
                for prog in self.registered_programs().values():
                    if prog.is_registered:
                        try:
                            self._backend.unregister(prog)
                        except Exception:
                            pass
        finally:
            self._io_buffers.clear()
            self._gdn_split_buffers = None
            self._inv_freq = None
            self._gdn_constants = None
            self._gdn_decode_prog = None
            self._gdn_prefill_prog = None
            self._gdn_prefill_cng_prog = None
            self._gdn_prefill_df_prog = None
            self._attn_decode_progs.clear()
            self._attn_prefill_progs.clear()
            self._closed = True
            if self._owns_backend:
                self._backend.close()


__all__ = [
    "PyPTOCompositeLayerExecutor",
    "make_attn_decoder_layer_decode_inline",
    "make_attn_decoder_layer_decode_kernel",
    "make_attn_decoder_layer_prefill_kernel",
    "make_gdn_decoder_layer_decode_inline",
    "make_gdn_decoder_layer_decode_kernel",
    "make_gdn_decoder_layer_prefill_kernel",
    "make_gdn_decoder_layer_prefill_split_kernels",
]
