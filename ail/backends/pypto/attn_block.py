"""Ascend950 (A5) PyPTO BF16 Gated Full Attention kernels and shared-callable executor (M1)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any, Literal
from weakref import WeakKeyDictionary, WeakValueDictionary

import pypto.language as pl
import torch

from ail.backends.pypto.backend import PyPTOBackend, _resolve_runtime_name
from ail.backends.pypto.dtypes import (
    A5_CUBE_FRACTAL_ALIGN,
    normalize_dtype_name,
)
from ail.backends.pypto.gdn_block import make_bf16_linear_kernel
from ail.contracts.backend import (
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    ExecutionResult,
    ProgramSpec,
)
from ail.contracts.errors import CompilationError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import Qwen38FullConfig

# Use 64-token chunks so `make_bf16_linear_kernel` selects m_tile=64 (verified A5 safe
# on [64, 5120] @ [12288, 5120]^T vs m_tile=128 C2V pipe oversubscription on A5).
ATTN_PREFILL_CHUNK_TOKENS = 64
ATTN_Q_TILE = 32
ATTN_KV_TILE = 64
ATTN_DECODE_Q_TILE = 32
ATTN_DECODE_KV_TILE = 64
_AIV_LANES = 2
_SUPPORTED_ATTN_RUNTIMES: tuple[str, ...] = (
    "tensormap_and_ringbuffer",
    "percounter",
    "host_build_graph",
)

_COMPILED_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()


def _ceil_align(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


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


def validate_attn_a5_config(cfg: Qwen38FullConfig) -> None:
    """Validate Qwen38FullConfig geometry and Ascend950 A5 alignment requirements."""
    if not isinstance(cfg, Qwen38FullConfig):
        raise TypeError(f"Expected Qwen38FullConfig, got {type(cfg).__name__}")
    if cfg.hidden_size % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"A5 Full Attention requires hidden_size % 16 == 0, got {cfg.hidden_size}"
        )
    if cfg.head_dim < 16 or cfg.head_dim % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"A5 Full Attention requires head_dim >= 16 and % 16 == 0, got {cfg.head_dim}"
        )
    if cfg.rotary_dim < 32 or cfg.rotary_dim % (2 * A5_CUBE_FRACTAL_ALIGN) != 0:
        raise UnsupportedShapeError(
            f"A5 Full Attention requires rotary_dim >= 32 and % 32 == 0, got {cfg.rotary_dim}"
        )
    pass_dim = cfg.head_dim - cfg.rotary_dim
    if pass_dim != 0 and pass_dim % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"A5 Full Attention requires head_dim - rotary_dim % 16 == 0, got {pass_dim}"
        )
    if cfg.gqa_groups > ATTN_DECODE_Q_TILE:
        raise UnsupportedShapeError(
            f"A5 Full Attention decode requires gqa_groups <= {ATTN_DECODE_Q_TILE}, got {cfg.gqa_groups}"
        )
    if (
        isinstance(cfg.rms_norm_eps, bool)
        or not isinstance(cfg.rms_norm_eps, (int, float))
        or not math.isfinite(float(cfg.rms_norm_eps))
        or float(cfg.rms_norm_eps) <= 0.0
    ):
        raise UnsupportedShapeError(f"rms_norm_eps must be finite and > 0, got {cfg.rms_norm_eps!r}")


def make_rope_inv_freq_tensor(cfg: Qwen38FullConfig) -> torch.Tensor:
    """Build FP32 `[1, rotary_dim // 2]` inverse frequency constant tensor matching full_golden."""
    validate_attn_a5_config(cfg)
    inv_freq = 1.0 / (
        cfg.rope_theta
        ** (torch.arange(0, cfg.rotary_dim, 2, dtype=torch.float32) / float(cfg.rotary_dim))
    )
    return inv_freq.reshape(1, cfg.rotary_dim // 2).contiguous()


def _eps_keys(eps: float) -> tuple[str, str]:
    eps_key = f"{float(eps):.17g}"
    eps_id = eps_key.replace("-", "m").replace("+", "p").replace(".", "d")
    return eps_key, eps_id


def _config_tag(cfg: Qwen38FullConfig) -> str:
    _, eps_id = _eps_keys(cfg.rms_norm_eps)
    _, theta_id = _eps_keys(cfg.rope_theta)
    _, prf_id = _eps_keys(cfg.partial_rotary_factor)
    return (
        f"hs{cfg.hidden_size}_hq{cfg.num_attention_heads}_hkv{cfg.num_key_value_heads}"
        f"_d{cfg.head_dim}_rot{cfg.rotary_dim}_gate{int(cfg.attn_output_gate)}"
        f"_zc{int(cfg.zero_centered_rmsnorm)}_eps{eps_id}_th{theta_id}_prf{prf_id}"
    )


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


def make_attn_q_proj_kernel(
    t: int,
    cfg: Qwen38FullConfig,
    *,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build A5 BF16 `q_proj` kernel: `[t, hidden_size] @ [q_gate_width, hidden_size]^T`."""
    validate_attn_a5_config(cfg)
    _validate_positive_int("t", t)
    return make_bf16_linear_kernel(
        t,
        cfg.hidden_size,
        cfg.q_gate_width,
        out_dtype=out_dtype,
        name="attn_q_proj",
    )


def make_attn_kv_proj_kernel(
    t: int,
    cfg: Qwen38FullConfig,
    *,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build shared A5 BF16 `kv_proj` kernel: `[t, hidden_size] @ [kv_width, hidden_size]^T`."""
    validate_attn_a5_config(cfg)
    _validate_positive_int("t", t)
    return make_bf16_linear_kernel(
        t,
        cfg.hidden_size,
        cfg.kv_width,
        out_dtype=out_dtype,
        name="attn_kv_proj",
    )


def make_attn_o_proj_kernel(
    t: int,
    cfg: Qwen38FullConfig,
    *,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build A5 BF16 `o_proj` kernel: `[t, q_width] @ [hidden_size, q_width]^T` (sharable with GDN out_proj)."""
    validate_attn_a5_config(cfg)
    _validate_positive_int("t", t)
    return make_bf16_linear_kernel(
        t,
        cfg.q_width,
        cfg.hidden_size,
        out_dtype=out_dtype,
        name="proj_6144_to_5120",
    )


def make_qk_norm_rope_kv_prefill_kernel(
    cfg: Qwen38FullConfig,
    chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
    max_seq: int = 512,
) -> Callable[..., object]:
    """Build A5 Prefill kernel: per-head zero-centered Q/K RMSNorm + partial half-split RoPE + KV cache write.

    Processes `valid_t <= chunk_tokens` starting at absolute `seq_pos`, writing `Q_rot`
    in `[H_q, chunk_tokens, head_dim]` BF16 layout for contiguous QK^T loading and updating
    contiguous `k_cache` / `v_cache` `[max_seq, H_kv, head_dim]` at `[seq_pos : seq_pos + valid_t]`.
    """
    validate_attn_a5_config(cfg)
    _validate_positive_int("chunk_tokens", chunk_tokens)
    _validate_positive_int("max_seq", max_seq)
    if chunk_tokens % ATTN_Q_TILE != 0:
        raise UnsupportedShapeError(
            f"chunk_tokens must be divisible by {ATTN_Q_TILE}, got {chunk_tokens}"
        )

    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    d = cfg.head_dim
    rot_dim = cfg.rotary_dim
    half_rot = rot_dim // 2
    pass_dim = d - rot_dim
    q_gate_w = cfg.q_gate_width
    kv_w = cfg.kv_width
    q_stride = 2 * d if cfg.attn_output_gate else d
    eps_f = float(cfg.rms_norm_eps)
    inv_d = 1.0 / float(d)
    norm_bias = 1.0 if cfg.zero_centered_rmsnorm else 0.0

    hq_pad = _ceil_align(hq, 8)
    hkv_pad = _ceil_align(hkv, 8)
    tok_tile = min(8, chunk_tokens)
    n_blk = (chunk_tokens + tok_tile - 1) // tok_tile

    @pl.jit
    def attn_qk_norm_rope_kv_prefill(
        q_gate: pl.Tensor[[chunk_tokens, q_gate_w], pl.BF16],
        k_raw: pl.Tensor[[chunk_tokens, kv_w], pl.BF16],
        v_raw: pl.Tensor[[chunk_tokens, kv_w], pl.BF16],
        q_norm_w: pl.Tensor[[d], pl.BF16],
        k_norm_w: pl.Tensor[[d], pl.BF16],
        inv_freq: pl.Tensor[[1, half_rot], pl.FP32],
        seq_pos: pl.Scalar[pl.INT32],
        valid_t: pl.Scalar[pl.INT32],
        q_rot_out: pl.Out[pl.Tensor[[hq, chunk_tokens, d], pl.BF16]],
        k_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        v_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[hq, chunk_tokens, d], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
    ]:
        qg_2d = pl.reshape(q_gate, [chunk_tokens * hq, q_stride])
        k_2d = pl.reshape(k_raw, [chunk_tokens * hkv, d])
        v_2d = pl.reshape(v_raw, [chunk_tokens * hkv, d])
        q_out_2d = pl.reshape(q_rot_out, [hq * chunk_tokens, d])
        kc_2d = pl.reshape(k_cache, [max_seq * hkv, d])
        vc_2d = pl.reshape(v_cache, [max_seq * hkv, d])
        qw_2d = pl.reshape(q_norm_w, [1, d])
        kw_2d = pl.reshape(k_norm_w, [1, d])

        for blk in pl.spmd(n_blk, name_hint="attn_qk_norm_rope_kv_prefill"):
            t0 = blk * tok_tile
            if t0 < valid_t:
                qw = pl.add(pl.cast(pl.load(qw_2d, [0, 0], [1, d]), target_type=pl.FP32), norm_bias)
                kw = pl.add(pl.cast(pl.load(kw_2d, [0, 0], [1, d]), target_type=pl.FP32), norm_bias)
                inv_f = pl.load(inv_freq, [0, 0], [1, half_rot])
                for i in pl.range(tok_tile):
                    t = t0 + i
                    if t < valid_t:
                        pos_i32 = pl.cast(seq_pos + t, target_type=pl.INT32)
                        pos_s = pl.cast(pos_i32, target_type=pl.FP32)
                        freqs = pl.mul(inv_f, pos_s)
                        cos_r = pl.cast(
                            pl.cast(pl.cos(freqs), target_type=pl.BF16, mode="rint"),
                            target_type=pl.FP32,
                        )
                        sin_r = pl.cast(
                            pl.cast(pl.sin(freqs), target_type=pl.BF16, mode="rint"),
                            target_type=pl.FP32,
                        )

                        # Q per-head zero-centered RMSNorm + partial RoPE -> [H_q, chunk_tokens, D]
                        q_t = pl.load(qg_2d, [t * hq, 0], [hq_pad, d], valid_shape=[hq, d], clamp=True)
                        qf = pl.cast(q_t, target_type=pl.FP32)
                        q_tmp = pl.tile.create([hq_pad, d], dtype=pl.FP32)
                        q_sum = pl.tile.row_sum(pl.mul(qf, qf), q_tmp)
                        q_rsq_tmp = pl.tile.create([hq_pad, 1], dtype=pl.FP32)
                        q_inv = pl.tile.rsqrt(
                            pl.add(pl.mul(q_sum, inv_d), eps_f), q_rsq_tmp, high_precision=True
                        )
                        q_normed = pl.col_expand_mul(pl.row_expand_mul(qf, q_inv), qw)
                        for qh in pl.range(hq):
                            q_lo = pl.tile.slice(q_normed, [1, half_rot], [qh, 0])
                            q_hi = pl.tile.slice(q_normed, [1, half_rot], [qh, half_rot])
                            q_rot_lo = pl.sub(pl.mul(q_lo, cos_r), pl.mul(q_hi, sin_r))
                            q_rot_hi = pl.add(pl.mul(q_hi, cos_r), pl.mul(q_lo, sin_r))
                            q_row = pl.tile.create([1, d], dtype=pl.BF16)
                            q_row = pl.assemble(
                                q_row, pl.cast(q_rot_lo, target_type=pl.BF16, mode="rint"), [0, 0]
                            )
                            q_row = pl.assemble(
                                q_row,
                                pl.cast(q_rot_hi, target_type=pl.BF16, mode="rint"),
                                [0, half_rot],
                            )
                            if pass_dim > 0:
                                q_pass = pl.tile.slice(q_normed, [1, pass_dim], [qh, rot_dim])
                                q_row = pl.assemble(
                                    q_row,
                                    pl.cast(q_pass, target_type=pl.BF16, mode="rint"),
                                    [0, rot_dim],
                                )
                            q_out_2d = pl.store(q_row, [qh * chunk_tokens + t, 0], q_out_2d)

                        # K per-head zero-centered RMSNorm + partial RoPE -> k_cache[seq_pos + t]
                        k_t = pl.load(
                            k_2d, [t * hkv, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True
                        )
                        kf = pl.cast(k_t, target_type=pl.FP32)
                        k_tmp = pl.tile.create([hkv_pad, d], dtype=pl.FP32)
                        k_sum = pl.tile.row_sum(pl.mul(kf, kf), k_tmp)
                        k_rsq_tmp = pl.tile.create([hkv_pad, 1], dtype=pl.FP32)
                        k_inv = pl.tile.rsqrt(
                            pl.add(pl.mul(k_sum, inv_d), eps_f), k_rsq_tmp, high_precision=True
                        )
                        k_normed = pl.col_expand_mul(pl.row_expand_mul(kf, k_inv), kw)
                        kv_dst_row = (seq_pos + t) * hkv
                        for kh in pl.range(hkv):
                            k_lo = pl.tile.slice(k_normed, [1, half_rot], [kh, 0])
                            k_hi = pl.tile.slice(k_normed, [1, half_rot], [kh, half_rot])
                            k_rot_lo = pl.sub(pl.mul(k_lo, cos_r), pl.mul(k_hi, sin_r))
                            k_rot_hi = pl.add(pl.mul(k_hi, cos_r), pl.mul(k_lo, sin_r))
                            k_row = pl.tile.create([1, d], dtype=pl.BF16)
                            k_row = pl.assemble(
                                k_row, pl.cast(k_rot_lo, target_type=pl.BF16, mode="rint"), [0, 0]
                            )
                            k_row = pl.assemble(
                                k_row,
                                pl.cast(k_rot_hi, target_type=pl.BF16, mode="rint"),
                                [0, half_rot],
                            )
                            if pass_dim > 0:
                                k_pass = pl.tile.slice(k_normed, [1, pass_dim], [kh, rot_dim])
                                k_row = pl.assemble(
                                    k_row,
                                    pl.cast(k_pass, target_type=pl.BF16, mode="rint"),
                                    [0, rot_dim],
                                )
                            kc_2d = pl.store(k_row, [kv_dst_row + kh, 0], kc_2d)

                        # V -> v_cache[seq_pos + t]
                        v_t = pl.load(
                            v_2d, [t * hkv, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True
                        )
                        vc_2d = pl.store(pl.set_validshape(v_t, hkv, d), [kv_dst_row, 0], vc_2d)

        return q_rot_out, k_cache, v_cache

    return attn_qk_norm_rope_kv_prefill


def make_attn_causal_gqa_gate_prefill_kernel(
    cfg: Qwen38FullConfig,
    chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
    max_seq: int = 512,
) -> Callable[..., object]:
    """Build A5 Prefill causal GQA online-softmax + sigmoid output gate kernel."""
    validate_attn_a5_config(cfg)
    _validate_positive_int("chunk_tokens", chunk_tokens)
    _validate_positive_int("max_seq", max_seq)
    if chunk_tokens % ATTN_Q_TILE != 0:
        raise UnsupportedShapeError(
            f"chunk_tokens must be divisible by {ATTN_Q_TILE}, got {chunk_tokens}"
        )

    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    grp = cfg.gqa_groups
    d = cfg.head_dim
    q_width = cfg.q_width
    q_gate_w = cfg.q_gate_width
    q_stride = 2 * d if cfg.attn_output_gate else d
    has_gate = cfg.attn_output_gate
    scaling = float(d ** -0.5)

    q_tile = ATTN_Q_TILE
    kv_tile = ATTN_KV_TILE
    lane_rows = q_tile // _AIV_LANES
    n_q_blocks = chunk_tokens // q_tile

    @pl.jit
    def attn_causal_gqa_gate_prefill(
        q_rot: pl.Tensor[[hq, chunk_tokens, d], pl.BF16],
        q_gate: pl.Tensor[[chunk_tokens, q_gate_w], pl.BF16],
        k_cache: pl.Tensor[[max_seq, hkv, d], pl.BF16],
        v_cache: pl.Tensor[[max_seq, hkv, d], pl.BF16],
        seq_pos: pl.Scalar[pl.INT32],
        valid_t: pl.Scalar[pl.INT32],
        out_o: pl.Out[pl.Tensor[[chunk_tokens, q_width], pl.BF16]],
    ) -> pl.Tensor[[chunk_tokens, q_width], pl.BF16]:
        q_rot_2d = pl.reshape(q_rot, [hq * chunk_tokens, d])
        qg_2d = pl.reshape(q_gate, [chunk_tokens * hq, q_stride])
        kc_2d = pl.reshape(k_cache, [max_seq * hkv, d])
        vc_2d = pl.reshape(v_cache, [max_seq * hkv, d])
        out_2d = pl.reshape(out_o, [chunk_tokens * hq, d])

        for blk in pl.spmd(
            hq * n_q_blocks,
            name_hint="attn_causal_gqa_gate_prefill",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            qh = blk // n_q_blocks
            qb = blk % n_q_blocks
            qt0 = qb * q_tile
            kh = qh // grp

            if qt0 < valid_t:
                q_end = pl.min(valid_t, qt0 + q_tile)
                kv_end = seq_pos + q_end
                n_kv_blocks = (kv_end + kv_tile - 1) // kv_tile
                q_blk = pl.load(
                    q_rot_2d,
                    [qh * chunk_tokens + qt0, 0],
                    [q_tile, d],
                    target_memory=pl.Mem.Mat,
                )

                for _lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.NONE):
                    seed_tmp = pl.tile.create([lane_rows, 8], dtype=pl.FP32)
                    m0 = pl.tile.row_max(pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=-1e30), seed_tmp)
                    l0 = pl.tile.row_sum(pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=0.0), seed_tmp)
                    o0 = pl.tile.full([lane_rows, d], dtype=pl.FP32, value=0.0)

                for kb, (m_cur, l_cur, o_cur) in pl.range(
                    0, n_kv_blocks, init_values=(m0, l0, o0)
                ):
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
                        mask_i32 = pl.tile.tri(
                            pl.cast(diag, target_type=pl.INT32),
                            [lane_rows, kv_tile],
                            dtype=pl.INT32,
                            upper=False,
                        )
                        mask_f32 = pl.cast(mask_i32, target_type=pl.FP32)
                        penalty = pl.mul(pl.add(mask_f32, -1.0), 1e30)
                        scores = pl.add(pl.mul(pl.aiv_shard(qk), scaling), penalty)
                        s_tmp = pl.tile.create([lane_rows, kv_tile], dtype=pl.FP32)
                        row_m = pl.tile.row_max(scores, s_tmp)
                        m_new = pl.maximum(m_cur, row_m)
                        p_raw = pl.exp(pl.row_expand_sub(scores, m_new))
                        p_masked = pl.mul(p_raw, mask_f32)
                        row_l = pl.tile.row_sum(p_masked, s_tmp)
                        alpha = pl.exp(pl.sub(m_cur, m_new))
                        l_new = pl.add(pl.mul(l_cur, alpha), row_l)
                        p_bf16 = pl.cast(p_masked, target_type=pl.BF16, mode="rint")
                        p_full = pl.aic_gather(p_bf16)

                    pv = pl.matmul(p_full, v_blk, out_dtype=pl.FP32)
                    for _lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                        alpha2 = pl.exp(pl.sub(m_cur, m_new))
                        o_new = pl.add(pl.row_expand_mul(o_cur, alpha2), pl.aiv_shard(pv))
                    m_cur, l_cur, o_cur = pl.yield_(m_new, l_new, o_new)

                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * lane_rows
                    l_safe = pl.add(l_cur, 1e-12)
                    o_norm = pl.row_expand_div(o_cur, l_safe)
                    if has_gate:
                        g_tile = pl.create_tile([lane_rows, d], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                        for rr in pl.range(lane_rows):
                            qt_r = pl.min(qt0 + r0 + rr, valid_t - 1)
                            g_tile = pl.gather_row(g_tile, qg_2d, [rr, 0], [qt_r * hq + qh, d], [1, d])
                        gf = pl.cast(g_tile, target_type=pl.FP32)
                        sig = pl.recip(pl.add(pl.exp(pl.neg(gf)), 1.0), high_precision=True)
                        o_final = pl.cast(pl.mul(o_norm, sig), target_type=pl.BF16, mode="rint")
                    else:
                        o_final = pl.cast(o_norm, target_type=pl.BF16, mode="rint")
                    for rr in pl.range(lane_rows):
                        qt = qt0 + r0 + rr
                        if qt < valid_t:
                            row_bf = pl.tile.slice(o_final, [1, d], [rr, 0])
                            out_2d = pl.store(row_bf, [qt * hq + qh, 0], out_2d)

        return out_o

    return attn_causal_gqa_gate_prefill


def make_qk_norm_rope_kv_decode_kernel(
    cfg: Qwen38FullConfig,
    max_seq: int = 512,
) -> Callable[..., object]:
    """Build A5 T=1 Decode kernel: Q/K zero-centered RMSNorm + partial RoPE (abs seq_pos) + KV append."""
    validate_attn_a5_config(cfg)
    _validate_positive_int("max_seq", max_seq)

    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    d = cfg.head_dim
    rot_dim = cfg.rotary_dim
    half_rot = rot_dim // 2
    pass_dim = d - rot_dim
    q_width = cfg.q_width
    q_gate_w = cfg.q_gate_width
    kv_w = cfg.kv_width
    q_stride = 2 * d if cfg.attn_output_gate else d
    eps_f = float(cfg.rms_norm_eps)
    inv_d = 1.0 / float(d)
    norm_bias = 1.0 if cfg.zero_centered_rmsnorm else 0.0

    hq_pad = _ceil_align(hq, 8)
    hkv_pad = _ceil_align(hkv, 8)

    @pl.jit
    def attn_qk_norm_rope_kv_decode(
        q_gate: pl.Tensor[[1, q_gate_w], pl.BF16],
        k_raw: pl.Tensor[[1, kv_w], pl.BF16],
        v_raw: pl.Tensor[[1, kv_w], pl.BF16],
        q_norm_w: pl.Tensor[[d], pl.BF16],
        k_norm_w: pl.Tensor[[d], pl.BF16],
        inv_freq: pl.Tensor[[1, half_rot], pl.FP32],
        seq_pos: pl.Scalar[pl.INT32],
        q_rot_out: pl.Out[pl.Tensor[[1, q_width], pl.BF16]],
        k_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        v_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[1, q_width], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
    ]:
        qg_2d = pl.reshape(q_gate, [hq, q_stride])
        k_2d = pl.reshape(k_raw, [hkv, d])
        v_2d = pl.reshape(v_raw, [hkv, d])
        q_out_2d = pl.reshape(q_rot_out, [hq, d])
        kc_2d = pl.reshape(k_cache, [max_seq * hkv, d])
        vc_2d = pl.reshape(v_cache, [max_seq * hkv, d])
        qw_2d = pl.reshape(q_norm_w, [1, d])
        kw_2d = pl.reshape(k_norm_w, [1, d])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="attn_qk_norm_rope_kv_decode"):
            qw = pl.add(pl.cast(pl.load(qw_2d, [0, 0], [1, d]), target_type=pl.FP32), norm_bias)
            kw = pl.add(pl.cast(pl.load(kw_2d, [0, 0], [1, d]), target_type=pl.FP32), norm_bias)
            inv_f = pl.load(inv_freq, [0, 0], [1, half_rot])
            pos_i32 = pl.cast(seq_pos, target_type=pl.INT32)
            pos_s = pl.cast(pos_i32, target_type=pl.FP32)
            freqs = pl.mul(inv_f, pos_s)
            cos_r = pl.cast(
                pl.cast(pl.cos(freqs), target_type=pl.BF16, mode="rint"),
                target_type=pl.FP32,
            )
            sin_r = pl.cast(
                pl.cast(pl.sin(freqs), target_type=pl.BF16, mode="rint"),
                target_type=pl.FP32,
            )

            # Q norm + partial RoPE
            q_t = pl.load(qg_2d, [0, 0], [hq_pad, d], valid_shape=[hq, d], clamp=True)
            qf = pl.cast(q_t, target_type=pl.FP32)
            q_tmp = pl.tile.create([hq_pad, d], dtype=pl.FP32)
            q_sum = pl.tile.row_sum(pl.mul(qf, qf), q_tmp)
            q_rsq_tmp = pl.tile.create([hq_pad, 1], dtype=pl.FP32)
            q_inv = pl.tile.rsqrt(
                pl.add(pl.mul(q_sum, inv_d), eps_f), q_rsq_tmp, high_precision=True
            )
            q_normed = pl.col_expand_mul(pl.row_expand_mul(qf, q_inv), qw)
            for qh in pl.range(hq):
                q_lo = pl.tile.slice(q_normed, [1, half_rot], [qh, 0])
                q_hi = pl.tile.slice(q_normed, [1, half_rot], [qh, half_rot])
                q_rot_lo = pl.sub(pl.mul(q_lo, cos_r), pl.mul(q_hi, sin_r))
                q_rot_hi = pl.add(pl.mul(q_hi, cos_r), pl.mul(q_lo, sin_r))
                q_row = pl.tile.create([1, d], dtype=pl.BF16)
                q_row = pl.assemble(q_row, pl.cast(q_rot_lo, target_type=pl.BF16, mode="rint"), [0, 0])
                q_row = pl.assemble(
                    q_row, pl.cast(q_rot_hi, target_type=pl.BF16, mode="rint"), [0, half_rot]
                )
                if pass_dim > 0:
                    q_pass = pl.tile.slice(q_normed, [1, pass_dim], [qh, rot_dim])
                    q_row = pl.assemble(
                        q_row, pl.cast(q_pass, target_type=pl.BF16, mode="rint"), [0, rot_dim]
                    )
                q_out_2d = pl.store(q_row, [qh, 0], q_out_2d)

            # K norm + partial RoPE -> k_cache[seq_pos]
            k_t = pl.load(k_2d, [0, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True)
            kf = pl.cast(k_t, target_type=pl.FP32)
            k_tmp = pl.tile.create([hkv_pad, d], dtype=pl.FP32)
            k_sum = pl.tile.row_sum(pl.mul(kf, kf), k_tmp)
            k_rsq_tmp = pl.tile.create([hkv_pad, 1], dtype=pl.FP32)
            k_inv = pl.tile.rsqrt(
                pl.add(pl.mul(k_sum, inv_d), eps_f), k_rsq_tmp, high_precision=True
            )
            k_normed = pl.col_expand_mul(pl.row_expand_mul(kf, k_inv), kw)
            kv_dst_row = seq_pos * hkv
            for kh in pl.range(hkv):
                k_lo = pl.tile.slice(k_normed, [1, half_rot], [kh, 0])
                k_hi = pl.tile.slice(k_normed, [1, half_rot], [kh, half_rot])
                k_rot_lo = pl.sub(pl.mul(k_lo, cos_r), pl.mul(k_hi, sin_r))
                k_rot_hi = pl.add(pl.mul(k_hi, cos_r), pl.mul(k_lo, sin_r))
                k_row = pl.tile.create([1, d], dtype=pl.BF16)
                k_row = pl.assemble(k_row, pl.cast(k_rot_lo, target_type=pl.BF16, mode="rint"), [0, 0])
                k_row = pl.assemble(
                    k_row, pl.cast(k_rot_hi, target_type=pl.BF16, mode="rint"), [0, half_rot]
                )
                if pass_dim > 0:
                    k_pass = pl.tile.slice(k_normed, [1, pass_dim], [kh, rot_dim])
                    k_row = pl.assemble(
                        k_row, pl.cast(k_pass, target_type=pl.BF16, mode="rint"), [0, rot_dim]
                    )
                kc_2d = pl.store(k_row, [kv_dst_row + kh, 0], kc_2d)

            # V -> v_cache[seq_pos]
            v_t = pl.load(v_2d, [0, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True)
            vc_2d = pl.store(pl.set_validshape(v_t, hkv, d), [kv_dst_row, 0], vc_2d)

        return q_rot_out, k_cache, v_cache

    return attn_qk_norm_rope_kv_decode


def make_attn_causal_gqa_gate_decode_kernel(
    cfg: Qwen38FullConfig,
    max_seq: int = 512,
) -> Callable[..., object]:
    """Build A5 T=1 Decode GQA online-softmax (reading [0 : seq_pos + 1]) + sigmoid output gate kernel."""
    validate_attn_a5_config(cfg)
    _validate_positive_int("max_seq", max_seq)

    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    grp = cfg.gqa_groups
    d = cfg.head_dim
    q_width = cfg.q_width
    q_gate_w = cfg.q_gate_width
    q_stride = 2 * d if cfg.attn_output_gate else d
    has_gate = cfg.attn_output_gate
    scaling = float(d ** -0.5)

    q_tile = ATTN_DECODE_Q_TILE  # 32 (splits into 2x16 UP_DOWN so p_bf16 is 16-row NZ fractal aligned)
    kv_tile = ATTN_DECODE_KV_TILE  # 64
    lane_rows = q_tile // _AIV_LANES  # 16

    @pl.jit
    def attn_causal_gqa_gate_decode(
        q_rot: pl.Tensor[[1, q_width], pl.BF16],
        q_gate: pl.Tensor[[1, q_gate_w], pl.BF16],
        k_cache: pl.Tensor[[max_seq, hkv, d], pl.BF16],
        v_cache: pl.Tensor[[max_seq, hkv, d], pl.BF16],
        seq_pos: pl.Scalar[pl.INT32],
        out_o: pl.Out[pl.Tensor[[1, q_width], pl.BF16]],
    ) -> pl.Tensor[[1, q_width], pl.BF16]:
        q_rot_2d = pl.reshape(q_rot, [hq, d])
        qg_2d = pl.reshape(q_gate, [hq, q_stride])
        kc_2d = pl.reshape(k_cache, [max_seq * hkv, d])
        vc_2d = pl.reshape(v_cache, [max_seq * hkv, d])
        out_2d = pl.reshape(out_o, [hq, d])

        kv_len = seq_pos + 1
        n_kv_blocks = (kv_len + kv_tile - 1) // kv_tile

        for kh in pl.spmd(
            hkv,
            name_hint="attn_causal_gqa_gate_decode",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            q_head0 = kh * grp
            q_blk = pl.create_tile([q_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
            for qr in pl.range(grp):
                q_blk = pl.gather_row(q_blk, q_rot_2d, [qr, 0], [q_head0 + qr, 0], [1, d])

            for _lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.NONE):
                seed_tmp = pl.tile.create([lane_rows, 8], dtype=pl.FP32)
                m0 = pl.tile.row_max(pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=-1e30), seed_tmp)
                l0 = pl.tile.row_sum(pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=0.0), seed_tmp)
                o0 = pl.tile.full([lane_rows, d], dtype=pl.FP32, value=0.0)

            for kb, (m_cur, l_cur, o_cur) in pl.range(
                0, n_kv_blocks, init_values=(m0, l0, o0)
            ):
                kv0 = kb * kv_tile
                k_blk = pl.create_tile([kv_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
                v_blk = pl.create_tile([kv_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
                for kr in pl.range(kv_tile):
                    k_pos_r = pl.min(kv0 + kr, kv_len - 1)
                    src_row = k_pos_r * hkv + kh
                    k_blk = pl.gather_row(k_blk, kc_2d, [kr, 0], [src_row, 0], [1, d])
                    v_blk = pl.gather_row(v_blk, vc_2d, [kr, 0], [src_row, 0], [1, d])

                qk = pl.matmul(q_blk, pl.tile.transpose_view(k_blk), out_dtype=pl.FP32)
                for _lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    valid_cols = pl.max(0, pl.min(kv_tile, kv_len - kv0))
                    # Mask valid columns [0..valid_cols-1] == 1 across all rows.
                    mask_row_i32 = pl.tile.tri(
                        pl.cast(valid_cols - 1, target_type=pl.INT32),
                        [1, kv_tile],
                        dtype=pl.INT32,
                        upper=False,
                    )
                    mask_row_f32 = pl.cast(mask_row_i32, target_type=pl.FP32)
                    mask_f32 = pl.col_expand_mul(
                        pl.tile.full([lane_rows, kv_tile], dtype=pl.FP32, value=1.0), mask_row_f32
                    )
                    penalty = pl.mul(pl.add(mask_f32, -1.0), 1e30)
                    scores = pl.add(pl.mul(pl.aiv_shard(qk), scaling), penalty)
                    s_tmp = pl.tile.create([lane_rows, kv_tile], dtype=pl.FP32)
                    row_m = pl.tile.row_max(scores, s_tmp)
                    m_new = pl.maximum(m_cur, row_m)
                    p_raw = pl.exp(pl.row_expand_sub(scores, m_new))
                    p_masked = pl.mul(p_raw, mask_f32)
                    row_l = pl.tile.row_sum(p_masked, s_tmp)
                    alpha = pl.exp(pl.sub(m_cur, m_new))
                    l_new = pl.add(pl.mul(l_cur, alpha), row_l)
                    p_bf16 = pl.cast(p_masked, target_type=pl.BF16, mode="rint")
                    p_full = pl.aic_gather(p_bf16)

                pv = pl.matmul(p_full, v_blk, out_dtype=pl.FP32)
                for _lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    alpha2 = pl.exp(pl.sub(m_cur, m_new))
                    o_new = pl.add(pl.row_expand_mul(o_cur, alpha2), pl.aiv_shard(pv))
                m_cur, l_cur, o_cur = pl.yield_(m_new, l_new, o_new)

            for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                r0 = lane * lane_rows
                if r0 < grp:
                    l_safe = pl.add(l_cur, 1e-12)
                    o_norm = pl.row_expand_div(o_cur, l_safe)
                    if has_gate:
                        g_tile = pl.create_tile([lane_rows, d], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                        for rr in pl.range(lane_rows):
                            if r0 + rr < grp:
                                g_tile = pl.gather_row(
                                    g_tile, qg_2d, [rr, 0], [q_head0 + r0 + rr, d], [1, d]
                                )
                        gf = pl.cast(g_tile, target_type=pl.FP32)
                        sig = pl.recip(pl.add(pl.exp(pl.neg(gf)), 1.0), high_precision=True)
                        o_final = pl.cast(pl.mul(o_norm, sig), target_type=pl.BF16, mode="rint")
                    else:
                        o_final = pl.cast(o_norm, target_type=pl.BF16, mode="rint")
                    for rr in pl.range(lane_rows):
                        if r0 + rr < grp:
                            row_bf = pl.tile.slice(o_final, [1, d], [rr, 0])
                            out_2d = pl.store(row_bf, [q_head0 + r0 + rr, 0], out_2d)

        return out_o

    return attn_causal_gqa_gate_decode


def make_attn_composite_decode_kernel(
    cfg: Qwen38FullConfig,
    *,
    max_seq: int,
) -> Callable[..., object]:
    """Build single-program multi-task A5 @pl.jit DAG for T=1 Full Attention Decode.

    Fuses q_proj, k_proj, v_proj, qk_norm + partial RoPE + KV cache write,
    online-softmax causal GQA + sigmoid output gate, and o_proj into 1 launch.
    """
    validate_attn_a5_config(cfg)
    _validate_positive_int("max_seq", max_seq)
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    grp = cfg.gqa_groups
    d = cfg.head_dim
    rot_dim = cfg.rotary_dim
    half_rot = rot_dim // 2
    pass_dim = d - rot_dim
    hs = cfg.hidden_size
    q_width = cfg.q_width
    q_gate_w = cfg.q_gate_width
    kv_w = cfg.kv_width
    q_stride = 2 * d if cfg.attn_output_gate else d
    has_gate = bool(cfg.attn_output_gate)
    zero_centered = bool(cfg.zero_centered_rmsnorm)
    eps_f = float(cfg.rms_norm_eps)
    inv_d = 1.0 / float(d)
    scaling = float(d ** -0.5)

    m_t = A5_CUBE_FRACTAL_ALIGN
    k_hs = math.gcd(256, hs)
    k_hs_steps = hs // k_hs
    k_qw = math.gcd(256, q_width)
    k_qw_steps = q_width // k_qw
    n_q_tile = math.gcd(128, q_gate_w)
    n_kv_tile = math.gcd(128, kv_w)
    n_hs_tile = math.gcd(128, hs)
    hq_pad = _ceil_align(hq, 8)
    hkv_pad = _ceil_align(hkv, 8)
    q_tile = ATTN_DECODE_Q_TILE
    kv_tile = ATTN_DECODE_KV_TILE
    lane_rows = q_tile // _AIV_LANES

    @pl.jit
    def attn_composite_decode(
        x: pl.Tensor[[1, hs], pl.BF16],
        q_proj_w: pl.Tensor[[q_gate_w, hs], pl.BF16],
        k_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        v_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        o_proj_w: pl.Tensor[[hs, q_width], pl.BF16],
        q_norm_w: pl.Tensor[[d], pl.BF16],
        k_norm_w: pl.Tensor[[d], pl.BF16],
        inv_freq: pl.Tensor[[1, half_rot], pl.FP32],
        seq_pos: pl.Scalar[pl.INT32],
        k_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        v_cache: pl.InOut[pl.Tensor[[max_seq, hkv, d], pl.BF16]],
        out: pl.Out[pl.Tensor[[1, hs], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[max_seq, hkv, d], pl.BF16],
        pl.Tensor[[1, hs], pl.BF16],
    ]:
        q_gate = pl.create_tensor([1, q_gate_w], dtype=pl.BF16)
        k_raw = pl.create_tensor([1, kv_w], dtype=pl.BF16)
        v_raw = pl.create_tensor([1, kv_w], dtype=pl.BF16)
        q_rot = pl.create_tensor([1, q_width], dtype=pl.BF16)
        attn_o = pl.create_tensor([1, q_width], dtype=pl.BF16)

        for blk in pl.spmd(
            q_gate_w // n_q_tile,
            name_hint="attn_comp_q_proj_dec",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_q_tile
            xv0 = pl.slice(x, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            wv0 = pl.slice(
                q_proj_w, [n_q_tile, k_hs], [n0, 0], valid_shape=[n_q_tile, k_hs], clamp=True
            )
            acc_q = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                xv = pl.slice(x, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                wv = pl.slice(
                    q_proj_w, [n_q_tile, k_hs], [n0, k0], valid_shape=[n_q_tile, k_hs], clamp=True
                )
                acc_q = pl.matmul_acc(acc_q, xv, wv, b_trans=True)
            q_gate = pl.assemble(
                q_gate, pl.set_validshape(pl.cast(acc_q, pl.BF16, mode="rint"), 1, n_q_tile), [0, n0]
            )

        for blk in pl.spmd(
            kv_w // n_kv_tile,
            name_hint="attn_comp_k_proj_dec",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_kv_tile
            xv0 = pl.slice(x, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            wv0 = pl.slice(
                k_proj_w, [n_kv_tile, k_hs], [n0, 0], valid_shape=[n_kv_tile, k_hs], clamp=True
            )
            acc_k = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                xv = pl.slice(x, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                wv = pl.slice(
                    k_proj_w, [n_kv_tile, k_hs], [n0, k0], valid_shape=[n_kv_tile, k_hs], clamp=True
                )
                acc_k = pl.matmul_acc(acc_k, xv, wv, b_trans=True)
            k_raw = pl.assemble(
                k_raw, pl.set_validshape(pl.cast(acc_k, pl.BF16, mode="rint"), 1, n_kv_tile), [0, n0]
            )

        for blk in pl.spmd(
            kv_w // n_kv_tile,
            name_hint="attn_comp_v_proj_dec",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_kv_tile
            xv0 = pl.slice(x, [m_t, k_hs], [0, 0], valid_shape=[1, k_hs], clamp=True)
            wv0 = pl.slice(
                v_proj_w, [n_kv_tile, k_hs], [n0, 0], valid_shape=[n_kv_tile, k_hs], clamp=True
            )
            acc_v = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                xv = pl.slice(x, [m_t, k_hs], [0, k0], valid_shape=[1, k_hs], clamp=True)
                wv = pl.slice(
                    v_proj_w, [n_kv_tile, k_hs], [n0, k0], valid_shape=[n_kv_tile, k_hs], clamp=True
                )
                acc_v = pl.matmul_acc(acc_v, xv, wv, b_trans=True)
            v_raw = pl.assemble(
                v_raw, pl.set_validshape(pl.cast(acc_v, pl.BF16, mode="rint"), 1, n_kv_tile), [0, n0]
            )

        qg_2d = pl.reshape(q_gate, [hq, q_stride])
        k_2d = pl.reshape(k_raw, [hkv, d])
        v_2d = pl.reshape(v_raw, [hkv, d])
        q_rot_2d = pl.reshape(q_rot, [hq, d])
        kc_2d = pl.reshape(k_cache, [max_seq * hkv, d])
        vc_2d = pl.reshape(v_cache, [max_seq * hkv, d])
        qw_2d = pl.reshape(q_norm_w, [1, d])
        kw_2d = pl.reshape(k_norm_w, [1, d])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="attn_comp_qkn_rope_kv_dec"):
            qw_f = pl.cast(pl.load(qw_2d, [0, 0], [1, d]), target_type=pl.FP32)
            kw_f = pl.cast(pl.load(kw_2d, [0, 0], [1, d]), target_type=pl.FP32)
            if zero_centered:
                qw = pl.add(qw_f, 1.0)
                kw = pl.add(kw_f, 1.0)
            else:
                qw = qw_f
                kw = kw_f
            inv_f = pl.load(inv_freq, [0, 0], [1, half_rot])
            freqs = pl.mul(inv_f, pl.cast(seq_pos, target_type=pl.FP32))
            cos_r = pl.cast(
                pl.cast(pl.cos(freqs), target_type=pl.BF16, mode="rint"), target_type=pl.FP32
            )
            sin_r = pl.cast(
                pl.cast(pl.sin(freqs), target_type=pl.BF16, mode="rint"), target_type=pl.FP32
            )

            q_t = pl.load(qg_2d, [0, 0], [hq_pad, d], valid_shape=[hq, d], clamp=True)
            qf = pl.cast(q_t, target_type=pl.FP32)
            q_sum = pl.tile.row_sum(pl.mul(qf, qf), pl.tile.create([hq_pad, d], dtype=pl.FP32))
            q_inv = pl.tile.rsqrt(
                pl.add(pl.mul(q_sum, inv_d), eps_f),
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
                        pl.cast(
                            pl.tile.slice(q_normed, [1, pass_dim], [qh, rot_dim]),
                            target_type=pl.BF16,
                            mode="rint",
                        ),
                        [0, rot_dim],
                    )
                q_rot_2d = pl.store(q_row, [qh, 0], q_rot_2d)

            k_t = pl.load(k_2d, [0, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True)
            kf = pl.cast(k_t, target_type=pl.FP32)
            k_sum = pl.tile.row_sum(pl.mul(kf, kf), pl.tile.create([hkv_pad, d], dtype=pl.FP32))
            k_inv = pl.tile.rsqrt(
                pl.add(pl.mul(k_sum, inv_d), eps_f),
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
                        pl.cast(
                            pl.tile.slice(k_normed, [1, pass_dim], [kh, rot_dim]),
                            target_type=pl.BF16,
                            mode="rint",
                        ),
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
            name_hint="attn_comp_gqa_dec",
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
                    mask_row_i32 = pl.tile.tri(
                        pl.cast(valid_cols - 1, target_type=pl.INT32),
                        [1, kv_tile],
                        dtype=pl.INT32,
                        upper=False,
                    )
                    mask_row_f32 = pl.cast(mask_row_i32, target_type=pl.FP32)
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
                        sig = pl.recip(
                            pl.add(pl.exp(pl.neg(pl.cast(g_tile, target_type=pl.FP32))), 1.0),
                            high_precision=True,
                        )
                        o_final = pl.cast(pl.mul(o_norm, sig), target_type=pl.BF16, mode="rint")
                    else:
                        o_final = pl.cast(o_norm, target_type=pl.BF16, mode="rint")
                    for rr in pl.range(lane_rows):
                        if r0 + rr < grp:
                            attn_o_2d = pl.store(
                                pl.tile.slice(o_final, [1, d], [rr, 0]), [q_head0 + r0 + rr, 0], attn_o_2d
                            )

        for blk in pl.spmd(
            hs // n_hs_tile,
            name_hint="attn_comp_o_proj_dec",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs_tile
            xo0 = pl.slice(attn_o, [m_t, k_qw], [0, 0], valid_shape=[1, k_qw], clamp=True)
            wo0 = pl.slice(
                o_proj_w, [n_hs_tile, k_qw], [n0, 0], valid_shape=[n_hs_tile, k_qw], clamp=True
            )
            acc_o = pl.matmul(xo0, wo0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_qw_steps, stage=2):
                k0 = kb * k_qw
                xo = pl.slice(attn_o, [m_t, k_qw], [0, k0], valid_shape=[1, k_qw], clamp=True)
                wo = pl.slice(
                    o_proj_w, [n_hs_tile, k_qw], [n0, k0], valid_shape=[n_hs_tile, k_qw], clamp=True
                )
                acc_o = pl.matmul_acc(acc_o, xo, wo, b_trans=True)
            out = pl.assemble(
                out, pl.set_validshape(pl.cast(acc_o, pl.BF16, mode="rint"), 1, n_hs_tile), [0, n0]
            )

        return k_cache, v_cache, out

    return attn_composite_decode


def make_attn_composite_prefill_kernel(
    cfg: Qwen38FullConfig,
    *,
    chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
    max_seq: int,
) -> Callable[..., object]:
    """Build single-program multi-task A5 @pl.jit DAG for Full Attention Prefill chunks.

    Accepts runtime `seq_pos` and `valid_t` (`1 <= valid_t <= chunk_tokens`) so variable
    prompt lengths execute in 1 launch per chunk with zero recompilation.
    """
    validate_attn_a5_config(cfg)
    _validate_positive_int("chunk_tokens", chunk_tokens)
    _validate_positive_int("max_seq", max_seq)
    if chunk_tokens % ATTN_Q_TILE != 0:
        raise UnsupportedShapeError(
            f"A5 composite prefill requires chunk_tokens % {ATTN_Q_TILE} == 0, got {chunk_tokens}"
        )
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    grp = cfg.gqa_groups
    d = cfg.head_dim
    rot_dim = cfg.rotary_dim
    half_rot = rot_dim // 2
    pass_dim = d - rot_dim
    hs = cfg.hidden_size
    q_width = cfg.q_width
    q_gate_w = cfg.q_gate_width
    kv_w = cfg.kv_width
    q_stride = 2 * d if cfg.attn_output_gate else d
    has_gate = bool(cfg.attn_output_gate)
    zero_centered = bool(cfg.zero_centered_rmsnorm)
    eps_f = float(cfg.rms_norm_eps)
    inv_d = 1.0 / float(d)
    scaling = float(d ** -0.5)

    m_tile = min(64, chunk_tokens)
    m_blocks = chunk_tokens // m_tile
    k_hs = math.gcd(256, hs)
    k_hs_steps = hs // k_hs
    k_qw = math.gcd(256, q_width)
    k_qw_steps = q_width // k_qw
    n_q_tile = math.gcd(128, q_gate_w)
    n_q_blocks = q_gate_w // n_q_tile
    n_kv_tile = math.gcd(128, kv_w)
    n_kv_blocks = kv_w // n_kv_tile
    n_hs_tile = math.gcd(128, hs)
    n_hs_blocks = hs // n_hs_tile
    hq_pad = _ceil_align(hq, 8)
    hkv_pad = _ceil_align(hkv, 8)
    tok_tile = math.gcd(8, chunk_tokens)
    n_qkn_blk = chunk_tokens // tok_tile
    q_tile = ATTN_Q_TILE
    kv_tile = ATTN_KV_TILE
    lane_rows = q_tile // _AIV_LANES
    n_q_attn_blocks = chunk_tokens // q_tile

    @pl.jit
    def attn_composite_prefill(
        x: pl.Tensor[[chunk_tokens, hs], pl.BF16],
        q_proj_w: pl.Tensor[[q_gate_w, hs], pl.BF16],
        k_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        v_proj_w: pl.Tensor[[kv_w, hs], pl.BF16],
        o_proj_w: pl.Tensor[[hs, q_width], pl.BF16],
        q_norm_w: pl.Tensor[[d], pl.BF16],
        k_norm_w: pl.Tensor[[d], pl.BF16],
        inv_freq: pl.Tensor[[1, half_rot], pl.FP32],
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
        q_gate = pl.create_tensor([chunk_tokens, q_gate_w], dtype=pl.BF16)
        k_raw = pl.create_tensor([chunk_tokens, kv_w], dtype=pl.BF16)
        v_raw = pl.create_tensor([chunk_tokens, kv_w], dtype=pl.BF16)
        q_rot = pl.create_tensor([hq, chunk_tokens, d], dtype=pl.BF16)
        attn_o = pl.create_tensor([chunk_tokens, q_width], dtype=pl.BF16)

        for blk in pl.spmd(
            m_blocks * n_q_blocks,
            name_hint="attn_comp_q_proj_p",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_q_blocks
            nb = blk % n_q_blocks
            m0 = mb * m_tile
            n0 = nb * n_q_tile
            acc_q = pl.matmul(
                x[m0 : m0 + m_tile, 0:k_hs],
                q_proj_w[n0 : n0 + n_q_tile, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_q = pl.matmul_acc(
                    acc_q,
                    x[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    q_proj_w[n0 : n0 + n_q_tile, k0 : k0 + k_hs],
                    b_trans=True,
                )
            q_gate[m0 : m0 + m_tile, n0 : n0 + n_q_tile] = pl.cast(acc_q, pl.BF16, mode="rint")

        for blk in pl.spmd(
            m_blocks * n_kv_blocks,
            name_hint="attn_comp_k_proj_p",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_kv_blocks
            nb = blk % n_kv_blocks
            m0 = mb * m_tile
            n0 = nb * n_kv_tile
            acc_k = pl.matmul(
                x[m0 : m0 + m_tile, 0:k_hs],
                k_proj_w[n0 : n0 + n_kv_tile, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_k = pl.matmul_acc(
                    acc_k,
                    x[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    k_proj_w[n0 : n0 + n_kv_tile, k0 : k0 + k_hs],
                    b_trans=True,
                )
            k_raw[m0 : m0 + m_tile, n0 : n0 + n_kv_tile] = pl.cast(acc_k, pl.BF16, mode="rint")

        for blk in pl.spmd(
            m_blocks * n_kv_blocks,
            name_hint="attn_comp_v_proj_p",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_kv_blocks
            nb = blk % n_kv_blocks
            m0 = mb * m_tile
            n0 = nb * n_kv_tile
            acc_v = pl.matmul(
                x[m0 : m0 + m_tile, 0:k_hs],
                v_proj_w[n0 : n0 + n_kv_tile, 0:k_hs],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_hs_steps, stage=2):
                k0 = kb * k_hs
                acc_v = pl.matmul_acc(
                    acc_v,
                    x[m0 : m0 + m_tile, k0 : k0 + k_hs],
                    v_proj_w[n0 : n0 + n_kv_tile, k0 : k0 + k_hs],
                    b_trans=True,
                )
            v_raw[m0 : m0 + m_tile, n0 : n0 + n_kv_tile] = pl.cast(acc_v, pl.BF16, mode="rint")

        qg_2d = pl.reshape(q_gate, [chunk_tokens * hq, q_stride])
        k_2d = pl.reshape(k_raw, [chunk_tokens * hkv, d])
        v_2d = pl.reshape(v_raw, [chunk_tokens * hkv, d])
        q_out_2d = pl.reshape(q_rot, [hq * chunk_tokens, d])
        kc_2d = pl.reshape(k_cache, [max_seq * hkv, d])
        vc_2d = pl.reshape(v_cache, [max_seq * hkv, d])
        qw_2d = pl.reshape(q_norm_w, [1, d])
        kw_2d = pl.reshape(k_norm_w, [1, d])

        for blk in pl.spmd(n_qkn_blk, name_hint="attn_comp_qkn_rope_kv_p"):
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
                        pos_s = pl.cast(
                            pl.cast(seq_pos + t, target_type=pl.INT32), target_type=pl.FP32
                        )
                        freqs = pl.mul(inv_f, pos_s)
                        cos_r = pl.cast(
                            pl.cast(pl.cos(freqs), target_type=pl.BF16, mode="rint"),
                            target_type=pl.FP32,
                        )
                        sin_r = pl.cast(
                            pl.cast(pl.sin(freqs), target_type=pl.BF16, mode="rint"),
                            target_type=pl.FP32,
                        )

                        q_t = pl.load(
                            qg_2d, [t * hq, 0], [hq_pad, d], valid_shape=[hq, d], clamp=True
                        )
                        qf = pl.cast(q_t, target_type=pl.FP32)
                        q_sum = pl.tile.row_sum(
                            pl.mul(qf, qf), pl.tile.create([hq_pad, d], dtype=pl.FP32)
                        )
                        q_inv = pl.tile.rsqrt(
                            pl.add(pl.mul(q_sum, inv_d), eps_f),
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
                                pl.cast(
                                    pl.sub(pl.mul(q_lo, cos_r), pl.mul(q_hi, sin_r)),
                                    target_type=pl.BF16,
                                    mode="rint",
                                ),
                                [0, 0],
                            )
                            q_row = pl.assemble(
                                q_row,
                                pl.cast(
                                    pl.add(pl.mul(q_hi, cos_r), pl.mul(q_lo, sin_r)),
                                    target_type=pl.BF16,
                                    mode="rint",
                                ),
                                [0, half_rot],
                            )
                            if pass_dim > 0:
                                q_row = pl.assemble(
                                    q_row,
                                    pl.cast(
                                        pl.tile.slice(q_normed, [1, pass_dim], [qh, rot_dim]),
                                        target_type=pl.BF16,
                                        mode="rint",
                                    ),
                                    [0, rot_dim],
                                )
                            q_out_2d = pl.store(q_row, [qh * chunk_tokens + t, 0], q_out_2d)

                        k_t = pl.load(
                            k_2d, [t * hkv, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True
                        )
                        kf = pl.cast(k_t, target_type=pl.FP32)
                        k_sum = pl.tile.row_sum(
                            pl.mul(kf, kf), pl.tile.create([hkv_pad, d], dtype=pl.FP32)
                        )
                        k_inv = pl.tile.rsqrt(
                            pl.add(pl.mul(k_sum, inv_d), eps_f),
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
                                pl.cast(
                                    pl.sub(pl.mul(k_lo, cos_r), pl.mul(k_hi, sin_r)),
                                    target_type=pl.BF16,
                                    mode="rint",
                                ),
                                [0, 0],
                            )
                            k_row = pl.assemble(
                                k_row,
                                pl.cast(
                                    pl.add(pl.mul(k_hi, cos_r), pl.mul(k_lo, sin_r)),
                                    target_type=pl.BF16,
                                    mode="rint",
                                ),
                                [0, half_rot],
                            )
                            if pass_dim > 0:
                                k_row = pl.assemble(
                                    k_row,
                                    pl.cast(
                                        pl.tile.slice(k_normed, [1, pass_dim], [kh, rot_dim]),
                                        target_type=pl.BF16,
                                        mode="rint",
                                    ),
                                    [0, rot_dim],
                                )
                            kc_2d = pl.store(k_row, [kv_dst_row + kh, 0], kc_2d)

                        v_t = pl.load(
                            v_2d, [t * hkv, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True
                        )
                        vc_2d = pl.store(pl.set_validshape(v_t, hkv, d), [kv_dst_row, 0], vc_2d)

        q_rot_2d = pl.reshape(q_rot, [hq * chunk_tokens, d])
        out_2d = pl.reshape(attn_o, [chunk_tokens * hq, d])
        for blk in pl.spmd(
            hq * n_q_attn_blocks,
            name_hint="attn_comp_gqa_p",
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
                    m_init = pl.tile.row_max(
                        pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=-1e30), seed_tmp
                    )
                    l_init = pl.tile.row_sum(
                        pl.tile.full([lane_rows, 8], dtype=pl.FP32, value=0.0), seed_tmp
                    )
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
                            pl.mul(l_cur, pl.exp(pl.sub(m_cur, m_new))),
                            pl.tile.row_sum(p_masked, s_tmp),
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
                        sig = pl.recip(
                            pl.add(pl.exp(pl.neg(pl.cast(g_tile, target_type=pl.FP32))), 1.0),
                            high_precision=True,
                        )
                        o_final = pl.cast(pl.mul(o_norm, sig), target_type=pl.BF16, mode="rint")
                    else:
                        o_final = pl.cast(o_norm, target_type=pl.BF16, mode="rint")
                    z_row = pl.tile.full([1, d], dtype=pl.BF16, value=0.0)
                    for rr in pl.range(lane_rows):
                        qt = qt0 + r0 + rr
                        if qt < valid_t:
                            out_2d = pl.store(
                                pl.tile.slice(o_final, [1, d], [rr, 0]), [qt * hq + qh, 0], out_2d
                            )
                        else:
                            out_2d = pl.store(z_row, [qt * hq + qh, 0], out_2d)
            else:
                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * lane_rows
                    z_row2 = pl.tile.full([1, d], dtype=pl.BF16, value=0.0)
                    for rr in pl.range(lane_rows):
                        qt = qt0 + r0 + rr
                        out_2d = pl.store(z_row2, [qt * hq + qh, 0], out_2d)

        for blk in pl.spmd(
            m_blocks * n_hs_blocks,
            name_hint="attn_comp_o_proj_p",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            mb = blk // n_hs_blocks
            nb = blk % n_hs_blocks
            m0 = mb * m_tile
            n0 = nb * n_hs_tile
            acc_o = pl.matmul(
                attn_o[m0 : m0 + m_tile, 0:k_qw],
                o_proj_w[n0 : n0 + n_hs_tile, 0:k_qw],
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_qw_steps, stage=2):
                k0 = kb * k_qw
                acc_o = pl.matmul_acc(
                    acc_o,
                    attn_o[m0 : m0 + m_tile, k0 : k0 + k_qw],
                    o_proj_w[n0 : n0 + n_hs_tile, k0 : k0 + k_qw],
                    b_trans=True,
                )
            out[m0 : m0 + m_tile, n0 : n0 + n_hs_tile] = pl.cast(acc_o, pl.BF16, mode="rint")

        return k_cache, v_cache, out

    return attn_composite_prefill


@dataclass(frozen=True)
class AttnStagePrograms:
    """Compiled+registered program handles for one execution mode (Prefill chunk or T=1 Decode)."""

    mode: Literal["prefill", "decode"]
    tokens: int
    max_seq: int | None
    q_proj: CompiledProgramHandle
    kv_proj: CompiledProgramHandle  # Shared across both k_proj and v_proj via BufferHandle swapping
    qk_norm_rope_kv: CompiledProgramHandle
    causal_gqa_gate: CompiledProgramHandle
    o_proj: CompiledProgramHandle

    def all_programs(self) -> tuple[CompiledProgramHandle, ...]:
        return (
            self.q_proj,
            self.kv_proj,
            self.qk_norm_rope_kv,
            self.causal_gqa_gate,
            self.o_proj,
        )


class PyPTOAttnBlock:
    """Shared-program Ascend950 (A5) Gated Full Attention executor over PyPTOBackend."""

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig,
        *,
        runtime: str = "tensormap_and_ringbuffer",
        o_proj_prefill: CompiledProgramHandle | None = None,
        o_proj_decode: CompiledProgramHandle | None = None,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        validate_attn_a5_config(config)

        if not isinstance(runtime, str):
            raise TypeError(f"runtime must be a str, got {type(runtime).__name__}")
        try:
            req_rt = _resolve_runtime_name(runtime)
        except CompilationError:
            req_rt = runtime
        if req_rt not in _SUPPORTED_ATTN_RUNTIMES:
            raise CompilationError(
                f"PyPTOAttnBlock supports runtime in {_SUPPORTED_ATTN_RUNTIMES!r} "
                f"(default 'tensormap_and_ringbuffer'), got {runtime!r}"
            )
        backend_rt = _backend_runtime_name(backend)
        if backend_rt != req_rt:
            raise CompilationError(
                f"PyPTOAttnBlock requires backend runtime {req_rt!r}, got {backend_rt!r}"
            )

        self._backend = backend
        self._config = config
        self._runtime = req_rt
        self._external_o_proj_prefill = o_proj_prefill
        self._external_o_proj_decode = o_proj_decode
        self._inv_freq_handle: BufferHandle | None = None
        self._prefill_programs: dict[tuple[int, int], AttnStagePrograms] = {}
        self._decode_programs: dict[int, AttnStagePrograms] = {}
        self._composite_prefill_programs: dict[tuple[int, int], CompiledProgramHandle] = {}
        self._composite_decode_programs: dict[int, CompiledProgramHandle] = {}

    @property
    def config(self) -> Qwen38FullConfig:
        return self._config

    @property
    def runtime(self) -> str:
        return self._runtime

    def ensure_inv_freq(self) -> BufferHandle:
        if self._inv_freq_handle is not None and self._inv_freq_handle.is_valid:
            return self._inv_freq_handle
        inv_freq_t = make_rope_inv_freq_tensor(self._config)
        self._inv_freq_handle = self._backend.alloc_buffer(
            BufferSpec(shape=tuple(inv_freq_t.shape), dtype="fp32", role="weight"),
            slot_id=0,
            init_data=inv_freq_t,
        )
        return self._inv_freq_handle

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

    def _compile_linear(
        self,
        *,
        program_id: str,
        kernel_name: str,
        m: int,
        k: int,
        n: int,
        builder: Callable[[], Callable[..., object]],
    ) -> CompiledProgramHandle:
        spec = ProgramSpec(
            program_id=program_id,
            kernel_name=kernel_name,
            dtype="bf16",
            shape_bucket=(m, k, n),
            extra_key=(f"rt={self._runtime}", "bf16_linear"),
        )
        return self._get_or_compile_program(
            spec,
            builder,
            lambda: (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((n, k), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            ),
        )

    def prepare_prefill(
        self,
        *,
        chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
        max_seq: int = 512,
    ) -> AttnStagePrograms:
        """Compile and register shared Prefill programs for `(chunk_tokens, max_seq)`."""
        _validate_positive_int("chunk_tokens", chunk_tokens)
        _validate_positive_int("max_seq", max_seq)
        key = (chunk_tokens, max_seq)
        cached = self._prefill_programs.get(key)
        if cached is not None and all(p.is_registered for p in cached.all_programs()):
            return cached

        cfg = self._config
        tag = _config_tag(cfg)
        eps_key, eps_id = _eps_keys(cfg.rms_norm_eps)
        self.ensure_inv_freq()

        p_q = self._compile_linear(
            program_id=f"p2_linear_t{chunk_tokens}_k{cfg.hidden_size}_n{cfg.q_gate_width}_{self._runtime}",
            kernel_name="attn_q_proj",
            m=chunk_tokens,
            k=cfg.hidden_size,
            n=cfg.q_gate_width,
            builder=lambda: make_attn_q_proj_kernel(chunk_tokens, cfg, out_dtype="bf16"),
        )
        p_kv = self._compile_linear(
            program_id=f"p2_linear_t{chunk_tokens}_k{cfg.hidden_size}_n{cfg.kv_width}_{self._runtime}",
            kernel_name="attn_kv_proj",
            m=chunk_tokens,
            k=cfg.hidden_size,
            n=cfg.kv_width,
            builder=lambda: make_attn_kv_proj_kernel(chunk_tokens, cfg, out_dtype="bf16"),
        )
        if self._external_o_proj_prefill is not None:
            p_o = self._external_o_proj_prefill
            if not p_o.is_registered:
                p_o = self._backend.register(p_o)
        else:
            p_o = self._compile_linear(
                program_id=f"p2_linear_t{chunk_tokens}_k{cfg.q_width}_n{cfg.hidden_size}_{self._runtime}",
                kernel_name="proj_6144_to_5120",
                m=chunk_tokens,
                k=cfg.q_width,
                n=cfg.hidden_size,
                builder=lambda: make_attn_o_proj_kernel(chunk_tokens, cfg, out_dtype="bf16"),
            )

        hq, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        half_rot = cfg.rotary_dim // 2

        spec_qkn = ProgramSpec(
            program_id=(
                f"p2_attn_qk_norm_rope_kv_prefill_t{chunk_tokens}_ms{max_seq}"
                f"_{tag}_eps{eps_id}_{self._runtime}"
            ),
            kernel_name="attn_qk_norm_rope_kv_prefill",
            dtype="bf16",
            shape_bucket=(chunk_tokens, max_seq, hq, hkv, d, cfg.rotary_dim),
            extra_key=(f"eps={eps_key}", f"theta={cfg.rope_theta}", f"rt={self._runtime}"),
        )
        p_qkn = self._get_or_compile_program(
            spec_qkn,
            lambda: make_qk_norm_rope_kv_prefill_kernel(cfg, chunk_tokens=chunk_tokens, max_seq=max_seq),
            lambda: (
                torch.empty((chunk_tokens, cfg.q_gate_width), dtype=torch.bfloat16),
                torch.empty((chunk_tokens, cfg.kv_width), dtype=torch.bfloat16),
                torch.empty((chunk_tokens, cfg.kv_width), dtype=torch.bfloat16),
                torch.empty((d,), dtype=torch.bfloat16),
                torch.empty((d,), dtype=torch.bfloat16),
                torch.empty((1, half_rot), dtype=torch.float32),
                0,
                chunk_tokens,
                torch.empty((hq, chunk_tokens, d), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
            ),
        )

        spec_attn = ProgramSpec(
            program_id=(
                f"p2_attn_causal_gqa_gate_prefill_t{chunk_tokens}_ms{max_seq}"
                f"_{tag}_{self._runtime}"
            ),
            kernel_name="attn_causal_gqa_gate_prefill",
            dtype="bf16",
            shape_bucket=(chunk_tokens, max_seq, hq, hkv, d),
            extra_key=(f"rt={self._runtime}",),
        )
        p_attn = self._get_or_compile_program(
            spec_attn,
            lambda: make_attn_causal_gqa_gate_prefill_kernel(cfg, chunk_tokens=chunk_tokens, max_seq=max_seq),
            lambda: (
                torch.empty((hq, chunk_tokens, d), dtype=torch.bfloat16),
                torch.empty((chunk_tokens, cfg.q_gate_width), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
                0,
                chunk_tokens,
                torch.empty((chunk_tokens, cfg.q_width), dtype=torch.bfloat16),
            ),
        )

        progs = AttnStagePrograms(
            mode="prefill",
            tokens=chunk_tokens,
            max_seq=max_seq,
            q_proj=p_q,
            kv_proj=p_kv,
            qk_norm_rope_kv=p_qkn,
            causal_gqa_gate=p_attn,
            o_proj=p_o,
        )
        self._prefill_programs[key] = progs
        return progs

    def prepare_decode(self, *, max_seq: int = 512) -> AttnStagePrograms:
        """Compile and register shared T=1 Decode programs for `max_seq`."""
        _validate_positive_int("max_seq", max_seq)
        cached = self._decode_programs.get(max_seq)
        if cached is not None and all(p.is_registered for p in cached.all_programs()):
            return cached

        cfg = self._config
        tag = _config_tag(cfg)
        eps_key, eps_id = _eps_keys(cfg.rms_norm_eps)
        self.ensure_inv_freq()

        p_q = self._compile_linear(
            program_id=f"p2_linear_t1_k{cfg.hidden_size}_n{cfg.q_gate_width}_{self._runtime}",
            kernel_name="attn_q_proj",
            m=1,
            k=cfg.hidden_size,
            n=cfg.q_gate_width,
            builder=lambda: make_attn_q_proj_kernel(1, cfg, out_dtype="bf16"),
        )
        p_kv = self._compile_linear(
            program_id=f"p2_linear_t1_k{cfg.hidden_size}_n{cfg.kv_width}_{self._runtime}",
            kernel_name="attn_kv_proj",
            m=1,
            k=cfg.hidden_size,
            n=cfg.kv_width,
            builder=lambda: make_attn_kv_proj_kernel(1, cfg, out_dtype="bf16"),
        )
        if self._external_o_proj_decode is not None:
            p_o = self._external_o_proj_decode
            if not p_o.is_registered:
                p_o = self._backend.register(p_o)
        else:
            p_o = self._compile_linear(
                program_id=f"p2_linear_t1_k{cfg.q_width}_n{cfg.hidden_size}_{self._runtime}",
                kernel_name="proj_6144_to_5120",
                m=1,
                k=cfg.q_width,
                n=cfg.hidden_size,
                builder=lambda: make_attn_o_proj_kernel(1, cfg, out_dtype="bf16"),
            )

        hq, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        half_rot = cfg.rotary_dim // 2

        spec_qkn = ProgramSpec(
            program_id=(
                f"p2_attn_qk_norm_rope_kv_decode_ms{max_seq}_{tag}_eps{eps_id}_{self._runtime}"
            ),
            kernel_name="attn_qk_norm_rope_kv_decode",
            dtype="bf16",
            shape_bucket=(1, max_seq, hq, hkv, d, cfg.rotary_dim),
            extra_key=(f"eps={eps_key}", f"theta={cfg.rope_theta}", f"rt={self._runtime}"),
        )
        p_qkn = self._get_or_compile_program(
            spec_qkn,
            lambda: make_qk_norm_rope_kv_decode_kernel(cfg, max_seq=max_seq),
            lambda: (
                torch.empty((1, cfg.q_gate_width), dtype=torch.bfloat16),
                torch.empty((1, cfg.kv_width), dtype=torch.bfloat16),
                torch.empty((1, cfg.kv_width), dtype=torch.bfloat16),
                torch.empty((d,), dtype=torch.bfloat16),
                torch.empty((d,), dtype=torch.bfloat16),
                torch.empty((1, half_rot), dtype=torch.float32),
                0,
                torch.empty((1, cfg.q_width), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
            ),
        )

        spec_attn = ProgramSpec(
            program_id=f"p2_attn_causal_gqa_gate_decode_ms{max_seq}_{tag}_{self._runtime}",
            kernel_name="attn_causal_gqa_gate_decode",
            dtype="bf16",
            shape_bucket=(1, max_seq, hq, hkv, d),
            extra_key=(f"rt={self._runtime}",),
        )
        p_attn = self._get_or_compile_program(
            spec_attn,
            lambda: make_attn_causal_gqa_gate_decode_kernel(cfg, max_seq=max_seq),
            lambda: (
                torch.empty((1, cfg.q_width), dtype=torch.bfloat16),
                torch.empty((1, cfg.q_gate_width), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
                torch.empty((max_seq, hkv, d), dtype=torch.bfloat16),
                0,
                torch.empty((1, cfg.q_width), dtype=torch.bfloat16),
            ),
        )

        progs = AttnStagePrograms(
            mode="decode",
            tokens=1,
            max_seq=max_seq,
            q_proj=p_q,
            kv_proj=p_kv,
            qk_norm_rope_kv=p_qkn,
            causal_gqa_gate=p_attn,
            o_proj=p_o,
        )
        self._decode_programs[max_seq] = progs
        return progs

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        """Return unique registered CompiledProgramHandle instances keyed by program_id."""
        unique: dict[str, CompiledProgramHandle] = {}
        for st in (*self._prefill_programs.values(), *self._decode_programs.values()):
            for prog in st.all_programs():
                unique[prog.program_id] = prog
        for prog in (
            *self._composite_prefill_programs.values(),
            *self._composite_decode_programs.values(),
        ):
            unique[prog.program_id] = prog
        return unique

    def prepare_composite_prefill(
        self,
        *,
        chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
        max_seq: int = 512,
    ) -> CompiledProgramHandle:
        """Compile and register the 1-launch composite Attention Prefill DAG."""
        _validate_positive_int("chunk_tokens", chunk_tokens)
        _validate_positive_int("max_seq", max_seq)
        key = (chunk_tokens, max_seq)
        cached = self._composite_prefill_programs.get(key)
        if cached is not None and cached.is_registered:
            return cached
        cfg = self._config
        tag = _config_tag(cfg)
        half_rot = cfg.rotary_dim // 2
        spec = ProgramSpec(
            program_id=f"attn_composite_prefill_{tag}_ct{chunk_tokens}_ms{max_seq}_rt_{self._runtime}",
            kernel_name="attn_composite_prefill",
            dtype="bf16",
            shape_bucket=(chunk_tokens, cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim),
            extra_key=(f"max_seq={max_seq}", f"rt={self._runtime}", "attn_composite_prefill"),
        )
        handle = self._get_or_compile_program(
            spec,
            lambda: make_attn_composite_prefill_kernel(cfg, chunk_tokens=chunk_tokens, max_seq=max_seq),
            lambda: (
                torch.empty((chunk_tokens, cfg.hidden_size), dtype=torch.bfloat16),
                torch.empty((cfg.q_gate_width, cfg.hidden_size), dtype=torch.bfloat16),
                torch.empty((cfg.kv_width, cfg.hidden_size), dtype=torch.bfloat16),
                torch.empty((cfg.kv_width, cfg.hidden_size), dtype=torch.bfloat16),
                torch.empty((cfg.hidden_size, cfg.q_width), dtype=torch.bfloat16),
                torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
                torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
                torch.empty((1, half_rot), dtype=torch.float32),
                0,
                chunk_tokens,
                torch.empty((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
                torch.empty((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
                torch.empty((chunk_tokens, cfg.hidden_size), dtype=torch.bfloat16),
            ),
        )
        self._composite_prefill_programs[key] = handle
        return handle

    def prepare_composite_decode(self, *, max_seq: int = 512) -> CompiledProgramHandle:
        """Compile and register the 1-launch composite Attention Decode DAG."""
        _validate_positive_int("max_seq", max_seq)
        cached = self._composite_decode_programs.get(max_seq)
        if cached is not None and cached.is_registered:
            return cached
        cfg = self._config
        tag = _config_tag(cfg)
        half_rot = cfg.rotary_dim // 2
        spec = ProgramSpec(
            program_id=f"attn_composite_decode_{tag}_ms{max_seq}_rt_{self._runtime}",
            kernel_name="attn_composite_decode",
            dtype="bf16",
            shape_bucket=(1, cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim),
            extra_key=(f"max_seq={max_seq}", f"rt={self._runtime}", "attn_composite_decode"),
        )
        handle = self._get_or_compile_program(
            spec,
            lambda: make_attn_composite_decode_kernel(cfg, max_seq=max_seq),
            lambda: (
                torch.empty((1, cfg.hidden_size), dtype=torch.bfloat16),
                torch.empty((cfg.q_gate_width, cfg.hidden_size), dtype=torch.bfloat16),
                torch.empty((cfg.kv_width, cfg.hidden_size), dtype=torch.bfloat16),
                torch.empty((cfg.kv_width, cfg.hidden_size), dtype=torch.bfloat16),
                torch.empty((cfg.hidden_size, cfg.q_width), dtype=torch.bfloat16),
                torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
                torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
                torch.empty((1, half_rot), dtype=torch.float32),
                0,
                torch.empty((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
                torch.empty((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
                torch.empty((1, cfg.hidden_size), dtype=torch.bfloat16),
            ),
        )
        self._composite_decode_programs[max_seq] = handle
        return handle

    def has_composite_prefill_program(
        self,
        *,
        chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
        max_seq: int = 512,
    ) -> bool:
        cached = self._composite_prefill_programs.get((chunk_tokens, max_seq))
        return cached is not None and cached.is_registered

    def has_composite_decode_program(self, *, max_seq: int = 512) -> bool:
        cached = self._composite_decode_programs.get(max_seq)
        return cached is not None and cached.is_registered

    def has_prefill_programs(
        self,
        *,
        chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
        max_seq: int = 512,
    ) -> bool:
        cached = self._prefill_programs.get((chunk_tokens, max_seq))
        return cached is not None and all(p.is_registered for p in cached.all_programs())

    def has_decode_programs(self, *, max_seq: int = 512) -> bool:
        cached = self._decode_programs.get(max_seq)
        return cached is not None and all(p.is_registered for p in cached.all_programs())

    def has_any_prefill_programs(self, *, chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS) -> bool:
        return any(
            ct == chunk_tokens and all(p.is_registered for p in st.all_programs())
            for (ct, _), st in self._prefill_programs.items()
        )

    def has_any_decode_programs(self) -> bool:
        return any(
            all(p.is_registered for p in st.all_programs())
            for st in self._decode_programs.values()
        )

    def is_external_o_proj(self, program: CompiledProgramHandle) -> bool:
        return (
            program is self._external_o_proj_prefill
            or program is self._external_o_proj_decode
        )

    def set_external_o_proj(
        self,
        *,
        prefill: CompiledProgramHandle | None = None,
        decode: CompiledProgramHandle | None = None,
    ) -> None:
        if prefill is not None:
            self._external_o_proj_prefill = prefill
        if decode is not None:
            self._external_o_proj_decode = decode

    def o_proj_program(
        self,
        mode: Literal["prefill", "decode"],
        *,
        chunk_tokens: int = ATTN_PREFILL_CHUNK_TOKENS,
        max_seq: int = 512,
    ) -> CompiledProgramHandle:
        """Return compiled o_proj (`[T, q_width] @ [hidden_size, q_width]^T`) program for M3 reuse."""
        if mode == "prefill":
            return self.prepare_prefill(chunk_tokens=chunk_tokens, max_seq=max_seq).o_proj
        if mode == "decode":
            return self.prepare_decode(max_seq=max_seq).o_proj
        raise ValueError(f"mode must be 'prefill' or 'decode', got {mode!r}")

    def run_prefill_chunk(
        self,
        *,
        x: BufferHandle,
        q_proj_w: BufferHandle,
        k_proj_w: BufferHandle,
        v_proj_w: BufferHandle,
        o_proj_w: BufferHandle,
        q_norm_w: BufferHandle,
        k_norm_w: BufferHandle,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        q_gate_buf: BufferHandle,
        k_buf: BufferHandle,
        v_buf: BufferHandle,
        q_rot_buf: BufferHandle,
        attn_o_buf: BufferHandle,
        out_buf: BufferHandle,
        seq_pos: int,
        valid_t: int,
    ) -> ExecutionResult:
        """Execute one Prefill chunk (`valid_t <= chunk_tokens`) on resident BufferHandles."""
        cfg = self._config
        if not isinstance(x, BufferHandle) or len(x.shape) != 2 or x.shape[1] != cfg.hidden_size:
            raise UnsupportedShapeError(f"x must be BufferHandle [T_chunk, {cfg.hidden_size}]")
        chunk_tokens = int(x.shape[0])
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        if isinstance(valid_t, bool) or not isinstance(valid_t, int) or not (1 <= valid_t <= chunk_tokens):
            raise UnsupportedShapeError(
                f"valid_t must be in [1, {chunk_tokens}], got {valid_t!r}"
            )
        if not isinstance(k_cache, BufferHandle) or len(k_cache.shape) != 3:
            raise UnsupportedShapeError("k_cache must be 3D BufferHandle [max_seq, H_kv, head_dim]")
        max_seq = int(k_cache.shape[0])
        if seq_pos + valid_t > max_seq:
            raise UnsupportedShapeError(
                f"KV cache overflow: seq_pos={seq_pos} + valid_t={valid_t} > max_seq={max_seq}"
            )

        hq, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        _validate_handle_shape_dtype(x, "x", (chunk_tokens, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(q_proj_w, "q_proj_w", (cfg.q_gate_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(k_proj_w, "k_proj_w", (cfg.kv_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(v_proj_w, "v_proj_w", (cfg.kv_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(o_proj_w, "o_proj_w", (cfg.hidden_size, cfg.q_width), ("bf16",))
        _validate_handle_shape_dtype(q_norm_w, "q_norm_w", (d,), ("bf16",))
        _validate_handle_shape_dtype(k_norm_w, "k_norm_w", (d,), ("bf16",))
        _validate_handle_shape_dtype(k_cache, "k_cache", (max_seq, hkv, d), ("bf16",))
        _validate_handle_shape_dtype(v_cache, "v_cache", (max_seq, hkv, d), ("bf16",))
        _validate_handle_shape_dtype(q_gate_buf, "q_gate_buf", (chunk_tokens, cfg.q_gate_width), ("bf16",))
        _validate_handle_shape_dtype(k_buf, "k_buf", (chunk_tokens, cfg.kv_width), ("bf16",))
        _validate_handle_shape_dtype(v_buf, "v_buf", (chunk_tokens, cfg.kv_width), ("bf16",))
        _validate_handle_shape_dtype(q_rot_buf, "q_rot_buf", (hq, chunk_tokens, d), ("bf16",))
        _validate_handle_shape_dtype(attn_o_buf, "attn_o_buf", (chunk_tokens, cfg.q_width), ("bf16",))
        _validate_handle_shape_dtype(out_buf, "out_buf", (chunk_tokens, cfg.hidden_size), ("bf16",))

        progs = self.prepare_prefill(chunk_tokens=chunk_tokens, max_seq=max_seq)
        inv_freq_h = self.ensure_inv_freq()

        r_q = self._backend.run(progs.q_proj, [x, q_proj_w], [q_gate_buf])
        r_k = self._backend.run(progs.kv_proj, [x, k_proj_w], [k_buf])
        r_v = self._backend.run(progs.kv_proj, [x, v_proj_w], [v_buf])
        r_qkn = self._backend.run(
            progs.qk_norm_rope_kv,
            [q_gate_buf, k_buf, v_buf, q_norm_w, k_norm_w, inv_freq_h, seq_pos, valid_t, k_cache, v_cache],
            [q_rot_buf],
        )
        r_att = self._backend.run(
            progs.causal_gqa_gate,
            [q_rot_buf, q_gate_buf, k_cache, v_cache, seq_pos, valid_t],
            [attn_o_buf],
        )
        r_o = self._backend.run(progs.o_proj, [attn_o_buf, o_proj_w], [out_buf])

        steps = (r_q, r_k, r_v, r_qkn, r_att, r_o)
        return ExecutionResult(
            outputs={},
            host_time_ms=sum(s.host_time_ms for s in steps),
            device_time_ms=None,
            copy_bytes_h2d=sum(s.copy_bytes_h2d for s in steps),
            copy_bytes_d2h=sum(s.copy_bytes_d2h for s in steps),
            metadata={
                "execution_path": r_att.metadata.get("execution_path", ""),
                "mode": "prefill",
                "chunk_tokens": chunk_tokens,
                "valid_t": valid_t,
                "seq_pos": seq_pos,
                "kv_proj_shared_program_id": progs.kv_proj.program_id,
                "o_proj_program_id": progs.o_proj.program_id,
                "programs": tuple(p.program_id for p in progs.all_programs()),
            },
            profile=None,
        )

    def run_decode_step(
        self,
        *,
        x: BufferHandle,
        q_proj_w: BufferHandle,
        k_proj_w: BufferHandle,
        v_proj_w: BufferHandle,
        o_proj_w: BufferHandle,
        q_norm_w: BufferHandle,
        k_norm_w: BufferHandle,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        q_gate_buf: BufferHandle,
        k_buf: BufferHandle,
        v_buf: BufferHandle,
        q_rot_buf: BufferHandle,
        attn_o_buf: BufferHandle,
        out_buf: BufferHandle,
        seq_pos: int,
    ) -> ExecutionResult:
        """Execute one T=1 Decode step on resident BufferHandles at absolute `seq_pos`."""
        cfg = self._config
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        if not isinstance(k_cache, BufferHandle) or len(k_cache.shape) != 3:
            raise UnsupportedShapeError("k_cache must be 3D BufferHandle [max_seq, H_kv, head_dim]")
        max_seq = int(k_cache.shape[0])
        if seq_pos + 1 > max_seq:
            raise UnsupportedShapeError(
                f"KV cache overflow: seq_pos={seq_pos} + 1 > max_seq={max_seq}"
            )

        hkv, d = cfg.num_key_value_heads, cfg.head_dim
        _validate_handle_shape_dtype(x, "x", (1, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(q_proj_w, "q_proj_w", (cfg.q_gate_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(k_proj_w, "k_proj_w", (cfg.kv_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(v_proj_w, "v_proj_w", (cfg.kv_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(o_proj_w, "o_proj_w", (cfg.hidden_size, cfg.q_width), ("bf16",))
        _validate_handle_shape_dtype(q_norm_w, "q_norm_w", (d,), ("bf16",))
        _validate_handle_shape_dtype(k_norm_w, "k_norm_w", (d,), ("bf16",))
        _validate_handle_shape_dtype(k_cache, "k_cache", (max_seq, hkv, d), ("bf16",))
        _validate_handle_shape_dtype(v_cache, "v_cache", (max_seq, hkv, d), ("bf16",))
        _validate_handle_shape_dtype(q_gate_buf, "q_gate_buf", (1, cfg.q_gate_width), ("bf16",))
        _validate_handle_shape_dtype(k_buf, "k_buf", (1, cfg.kv_width), ("bf16",))
        _validate_handle_shape_dtype(v_buf, "v_buf", (1, cfg.kv_width), ("bf16",))
        _validate_handle_shape_dtype(q_rot_buf, "q_rot_buf", (1, cfg.q_width), ("bf16",))
        _validate_handle_shape_dtype(attn_o_buf, "attn_o_buf", (1, cfg.q_width), ("bf16",))
        _validate_handle_shape_dtype(out_buf, "out_buf", (1, cfg.hidden_size), ("bf16",))

        progs = self.prepare_decode(max_seq=max_seq)
        inv_freq_h = self.ensure_inv_freq()

        r_q = self._backend.run(progs.q_proj, [x, q_proj_w], [q_gate_buf])
        r_k = self._backend.run(progs.kv_proj, [x, k_proj_w], [k_buf])
        r_v = self._backend.run(progs.kv_proj, [x, v_proj_w], [v_buf])
        r_qkn = self._backend.run(
            progs.qk_norm_rope_kv,
            [q_gate_buf, k_buf, v_buf, q_norm_w, k_norm_w, inv_freq_h, seq_pos, k_cache, v_cache],
            [q_rot_buf],
        )
        r_att = self._backend.run(
            progs.causal_gqa_gate,
            [q_rot_buf, q_gate_buf, k_cache, v_cache, seq_pos],
            [attn_o_buf],
        )
        r_o = self._backend.run(progs.o_proj, [attn_o_buf, o_proj_w], [out_buf])

        steps = (r_q, r_k, r_v, r_qkn, r_att, r_o)
        return ExecutionResult(
            outputs={},
            host_time_ms=sum(s.host_time_ms for s in steps),
            device_time_ms=None,
            copy_bytes_h2d=sum(s.copy_bytes_h2d for s in steps),
            copy_bytes_d2h=sum(s.copy_bytes_d2h for s in steps),
            metadata={
                "execution_path": r_att.metadata.get("execution_path", ""),
                "mode": "decode",
                "seq_pos": seq_pos,
                "kv_proj_shared_program_id": progs.kv_proj.program_id,
                "o_proj_program_id": progs.o_proj.program_id,
                "programs": tuple(p.program_id for p in progs.all_programs()),
            },
            profile=None,
        )

    def run_composite_prefill_chunk(
        self,
        *,
        x: BufferHandle,
        q_proj_w: BufferHandle,
        k_proj_w: BufferHandle,
        v_proj_w: BufferHandle,
        o_proj_w: BufferHandle,
        q_norm_w: BufferHandle,
        k_norm_w: BufferHandle,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        out_buf: BufferHandle,
        seq_pos: int,
        valid_t: int,
    ) -> ExecutionResult:
        """Execute one Prefill chunk (`valid_t <= chunk_tokens`) in 1 single-program launch."""
        cfg = self._config
        if not isinstance(x, BufferHandle) or len(x.shape) != 2 or x.shape[1] != cfg.hidden_size:
            raise UnsupportedShapeError(f"x must be BufferHandle [T_chunk, {cfg.hidden_size}]")
        chunk_tokens = int(x.shape[0])
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        if isinstance(valid_t, bool) or not isinstance(valid_t, int) or not (1 <= valid_t <= chunk_tokens):
            raise UnsupportedShapeError(
                f"valid_t must be in [1, {chunk_tokens}], got {valid_t!r}"
            )
        if not isinstance(k_cache, BufferHandle) or len(k_cache.shape) != 3:
            raise UnsupportedShapeError("k_cache must be 3D BufferHandle [max_seq, H_kv, head_dim]")
        max_seq = int(k_cache.shape[0])
        if seq_pos + valid_t > max_seq:
            raise UnsupportedShapeError(
                f"KV cache overflow: seq_pos={seq_pos} + valid_t={valid_t} > max_seq={max_seq}"
            )

        hkv, d = cfg.num_key_value_heads, cfg.head_dim
        _validate_handle_shape_dtype(x, "x", (chunk_tokens, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(q_proj_w, "q_proj_w", (cfg.q_gate_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(k_proj_w, "k_proj_w", (cfg.kv_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(v_proj_w, "v_proj_w", (cfg.kv_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(o_proj_w, "o_proj_w", (cfg.hidden_size, cfg.q_width), ("bf16",))
        _validate_handle_shape_dtype(q_norm_w, "q_norm_w", (d,), ("bf16",))
        _validate_handle_shape_dtype(k_norm_w, "k_norm_w", (d,), ("bf16",))
        _validate_handle_shape_dtype(k_cache, "k_cache", (max_seq, hkv, d), ("bf16",))
        _validate_handle_shape_dtype(v_cache, "v_cache", (max_seq, hkv, d), ("bf16",))
        _validate_handle_shape_dtype(out_buf, "out_buf", (chunk_tokens, cfg.hidden_size), ("bf16",))

        prog = self.prepare_composite_prefill(chunk_tokens=chunk_tokens, max_seq=max_seq)
        inv_freq_h = self.ensure_inv_freq()
        res = self._backend.run(
            prog,
            [
                x,
                q_proj_w,
                k_proj_w,
                v_proj_w,
                o_proj_w,
                q_norm_w,
                k_norm_w,
                inv_freq_h,
                seq_pos,
                valid_t,
                k_cache,
                v_cache,
            ],
            [out_buf],
        )
        return ExecutionResult(
            outputs={},
            host_time_ms=res.host_time_ms,
            device_time_ms=res.device_time_ms,
            copy_bytes_h2d=res.copy_bytes_h2d,
            copy_bytes_d2h=res.copy_bytes_d2h,
            metadata={
                "execution_path": res.metadata.get("execution_path", ""),
                "mode": "prefill_composite",
                "seq_pos": seq_pos,
                "valid_t": valid_t,
                "chunk_tokens": chunk_tokens,
                "launch_count": 1,
                "programs": (prog.program_id,),
            },
            profile=res.profile,
        )

    def run_composite_decode_step(
        self,
        *,
        x: BufferHandle,
        q_proj_w: BufferHandle,
        k_proj_w: BufferHandle,
        v_proj_w: BufferHandle,
        o_proj_w: BufferHandle,
        q_norm_w: BufferHandle,
        k_norm_w: BufferHandle,
        k_cache: BufferHandle,
        v_cache: BufferHandle,
        out_buf: BufferHandle,
        seq_pos: int,
    ) -> ExecutionResult:
        """Execute one T=1 Decode step in 1 single-program launch."""
        cfg = self._config
        if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
            raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
        if not isinstance(k_cache, BufferHandle) or len(k_cache.shape) != 3:
            raise UnsupportedShapeError("k_cache must be 3D BufferHandle [max_seq, H_kv, head_dim]")
        max_seq = int(k_cache.shape[0])
        if seq_pos + 1 > max_seq:
            raise UnsupportedShapeError(
                f"KV cache overflow: seq_pos={seq_pos} + 1 > max_seq={max_seq}"
            )

        hkv, d = cfg.num_key_value_heads, cfg.head_dim
        _validate_handle_shape_dtype(x, "x", (1, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(q_proj_w, "q_proj_w", (cfg.q_gate_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(k_proj_w, "k_proj_w", (cfg.kv_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(v_proj_w, "v_proj_w", (cfg.kv_width, cfg.hidden_size), ("bf16",))
        _validate_handle_shape_dtype(o_proj_w, "o_proj_w", (cfg.hidden_size, cfg.q_width), ("bf16",))
        _validate_handle_shape_dtype(q_norm_w, "q_norm_w", (d,), ("bf16",))
        _validate_handle_shape_dtype(k_norm_w, "k_norm_w", (d,), ("bf16",))
        _validate_handle_shape_dtype(k_cache, "k_cache", (max_seq, hkv, d), ("bf16",))
        _validate_handle_shape_dtype(v_cache, "v_cache", (max_seq, hkv, d), ("bf16",))
        _validate_handle_shape_dtype(out_buf, "out_buf", (1, cfg.hidden_size), ("bf16",))

        prog = self.prepare_composite_decode(max_seq=max_seq)
        inv_freq_h = self.ensure_inv_freq()
        res = self._backend.run(
            prog,
            [
                x,
                q_proj_w,
                k_proj_w,
                v_proj_w,
                o_proj_w,
                q_norm_w,
                k_norm_w,
                inv_freq_h,
                seq_pos,
                k_cache,
                v_cache,
            ],
            [out_buf],
        )
        return ExecutionResult(
            outputs={},
            host_time_ms=res.host_time_ms,
            device_time_ms=res.device_time_ms,
            copy_bytes_h2d=res.copy_bytes_h2d,
            copy_bytes_d2h=res.copy_bytes_d2h,
            metadata={
                "execution_path": res.metadata.get("execution_path", ""),
                "mode": "decode_composite",
                "seq_pos": seq_pos,
                "launch_count": 1,
                "programs": (prog.program_id,),
            },
            profile=res.profile,
        )


__all__ = [
    "ATTN_DECODE_KV_TILE",
    "ATTN_DECODE_Q_TILE",
    "ATTN_KV_TILE",
    "ATTN_PREFILL_CHUNK_TOKENS",
    "ATTN_Q_TILE",
    "AttnStagePrograms",
    "PyPTOAttnBlock",
    "make_attn_causal_gqa_gate_decode_kernel",
    "make_attn_causal_gqa_gate_prefill_kernel",
    "make_attn_composite_decode_kernel",
    "make_attn_composite_prefill_kernel",
    "make_attn_kv_proj_kernel",
    "make_attn_o_proj_kernel",
    "make_attn_q_proj_kernel",
    "make_qk_norm_rope_kv_decode_kernel",
    "make_qk_norm_rope_kv_prefill_kernel",
    "make_rope_inv_freq_tensor",
    "validate_attn_a5_config",
]
