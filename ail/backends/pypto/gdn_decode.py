"""Genuine T=1 Qwen3.8 Gated DeltaNet (GDN) Decode & Short Conv programs on Ascend950.

Implements single-token (`T=1`) causal short convolution, QK L2-norm & gate
computation, and Gated Delta Rule recurrence using Ascend950 Vector-unit tile
primitives in pure FP32 accumulation over resident `conv_state` (`[K-1, qkv_width]`)
and `recurrent_state` (`[H, D_k, D_v]`) `BufferHandle`s.

Anti-cheating & physical-tile contract:
  - Genuine `T=1` recurrence: never replays Prefill history and never pads
    dummy sequence tokens (`T` remains strictly `1`).
  - No Cube `pl.matmul` `M=1`/`N=1` workarounds: the recurrence executes in
    FP32 on the Vector unit, tiled along `(H, D_v)` (`dv_tile`), avoiding FP16
    Cube narrowing and avoiding 1-column UB tiles (`[D_k, 1]`).
  - Minimal physical UB tile padding for 32-byte Ascend950 alignment:
    1. `conv1d_weight [qkv_width, 1, K]` BF16 -> reshaped `[qkv_width, K]`,
       loaded into UB tile `[ch_tile, k_pad]` (`k_pad = ceil(K / 16) * 16 = 16`,
       `valid_shape = [ch_tile, K]`, `clamp=True`). No GM padding; UB scratch
       overhead is `(16 - K) / 16` (`75%` on the small 4-tap weight tile only).
    2. `q, k [HG, D_k]` FP32 -> loaded into `[hg_pad, dk_pad]`
       (`hg_pad = ceil(HG / 8) * 8`, `dk_pad = ceil(D_k / 8) * 8`,
       `valid_shape = [HG, D_k]`) so `row_sum` col-major `[hg_pad, 1]` meets
       32-byte alignment. For 27B (`HG=16, D_k=128`), `hg_pad=16, dk_pad=128`
       (0% padding overhead). For test config (`HG=2, D_k=16`), `hg_pad=8,
       dk_pad=16`.
    3. `a_proj, b_proj, a_log, dt_bias [1, H]` BF16 -> loaded into `[1, h_pad]`
       (`h_pad = ceil(H / 16) * 16`, `valid_shape = [1, H]`). For 27B (`H=48`),
       `h_pad=48` (0% padding overhead). For test config (`H=6`), `h_pad=16`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
from weakref import WeakKeyDictionary, WeakValueDictionary

import pypto.language as pl
import torch

from ail.backends.pypto.backend import PyPTOBackend, _resolve_runtime_name
from ail.backends.pypto.dtypes import ail_dtype_to_pypto, ail_dtype_to_torch, normalize_dtype_name
from ail.contracts.backend import BufferHandle, CompiledProgramHandle, ExecutionResult, ProgramSpec
from ail.contracts.errors import CompilationError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig

_SUPPORTED_OUT_DTYPES = ("bf16", "fp32")
_SOFTPLUS_LINEAR_THRESHOLD = 20.0
_COMPILED_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()


def _ceil_align(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _select_ch_tile(qkv_width: int) -> int:
    for cand in (256, 128, 64, 32, 16):
        if qkv_width % cand == 0:
            return cand
    raise UnsupportedShapeError(
        f"qkv_width must be divisible by 16 for Ascend950 BF16 vector load alignment, got {qkv_width}"
    )


def _select_dv_tile(dv: int, *, out_dtype: str = "bf16") -> int:
    if out_dtype == "bf16":
        if dv < 16 or dv % 16 != 0:
            raise UnsupportedShapeError(
                "linear_value_head_dim must be >= 16 and divisible by 16 for Ascend950 BF16 "
                f"vector store 32-byte alignment, got {dv}"
            )
        for cand in (32, 16):
            if dv % cand == 0:
                return cand
        return dv
    if dv < 8 or dv % 8 != 0:
        raise UnsupportedShapeError(
            f"linear_value_head_dim must be >= 8 and divisible by 8 for FP32 vector alignment, got {dv}"
        )
    for cand in (32, 16, 8):
        if dv % cand == 0:
            return cand
    return dv


def _validate_decode_config(
    config: Qwen38GdnConfig,
    *,
    out_dtype: str = "bf16",
) -> tuple[int, int, str]:
    if not isinstance(config, Qwen38GdnConfig):
        raise UnsupportedShapeError(f"Expected Qwen38GdnConfig, got {type(config).__name__}")
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in _SUPPORTED_OUT_DTYPES:
        raise UnsupportedShapeError(
            f"out_dtype must be in {_SUPPORTED_OUT_DTYPES}, got {out_dtype!r}"
        )
    ch_tile = _select_ch_tile(config.qkv_width)
    dk = config.linear_key_head_dim
    dv = config.linear_value_head_dim
    val_w = config.value_width
    if dk < 16 or dk % 16 != 0:
        raise UnsupportedShapeError(
            "linear_key_head_dim must be >= 16 and divisible by 16 for Ascend950 vector tile "
            f"alignment, got {dk}"
        )
    if val_w % dk != 0:
        raise UnsupportedShapeError(
            "value_width must be divisible by linear_key_head_dim for T=1 decode view layout, "
            f"got value_width={val_w}, linear_key_head_dim={dk}"
        )
    if (
        isinstance(config.rms_norm_eps, bool)
        or not isinstance(config.rms_norm_eps, (int, float))
        or not math.isfinite(float(config.rms_norm_eps))
        or float(config.rms_norm_eps) <= 0.0
    ):
        raise UnsupportedShapeError(f"rms_norm_eps must be finite and > 0, got {config.rms_norm_eps!r}")
    dv_tile = _select_dv_tile(dv, out_dtype=norm_out)
    return ch_tile, dv_tile, norm_out


def _backend_runtime_name(backend: PyPTOBackend) -> str:
    target = getattr(backend, "target", None) or getattr(backend, "_target", None)
    if target is not None and hasattr(target, "runtime_kind"):
        return _resolve_runtime_name(str(target.runtime_kind))
    runtime_name = getattr(backend, "_runtime_name", None)
    if isinstance(runtime_name, str) and runtime_name:
        return _resolve_runtime_name(runtime_name)
    raise CompilationError("Unable to determine PyPTOBackend runtime_kind")


def _config_tag(config: Qwen38GdnConfig) -> str:
    return (
        f"h{config.linear_num_value_heads}_hg{config.linear_num_key_heads}"
        f"_dk{config.linear_key_head_dim}_dv{config.linear_value_head_dim}"
        f"_k{config.linear_conv_kernel_dim}"
    )


def _eps_keys(rms_norm_eps: float) -> tuple[str, str]:
    eps_key = f"{float(rms_norm_eps):.17g}"
    eps_id = eps_key.replace("-", "m").replace("+", "p").replace(".", "d")
    return eps_key, eps_id


def _validate_buffer_arg(
    name: str,
    buf: object,
    expected_shape: tuple[int, ...],
    expected_dtype: str,
) -> BufferHandle:
    if not isinstance(buf, BufferHandle):
        raise UnsupportedShapeError(
            f"{name} must be a BufferHandle for resident T=1 execution, got {type(buf).__name__}"
        )
    if tuple(buf.shape) != expected_shape:
        raise UnsupportedShapeError(
            f"{name} shape {tuple(buf.shape)} != expected {expected_shape}"
        )
    if normalize_dtype_name(buf.dtype) != expected_dtype:
        raise UnsupportedShapeError(
            f"{name} dtype {buf.dtype!r} != expected {expected_dtype!r}"
        )
    return buf


@dataclass(frozen=True)
class DecodeTileContract:
    """Explicit logical vs physical tile layout contract for Ascend950 T=1 decode."""

    logical_t: int
    physical_t: int
    ch_tile: int
    dv_tile: int
    k_logical: int
    k_physical_pad: int
    hg_logical: int
    hg_physical_pad: int
    h_logical: int
    h_physical_pad: int
    uses_cube_matmul: bool

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "logical_t": self.logical_t,
            "physical_t": self.physical_t,
            "ch_tile": self.ch_tile,
            "dv_tile": self.dv_tile,
            "k_logical": self.k_logical,
            "k_physical_pad": self.k_physical_pad,
            "hg_logical": self.hg_logical,
            "hg_physical_pad": self.hg_physical_pad,
            "h_logical": self.h_logical,
            "h_physical_pad": self.h_physical_pad,
            "uses_cube_matmul": self.uses_cube_matmul,
        }


def make_short_conv_decode_kernel(
    config: Qwen38GdnConfig,
    *,
    out_dtype: str = "fp32",
) -> Any:
    """Build standalone T=1 causal short_conv + SiLU + in-place conv_state shift kernel."""
    ch_tile, _, norm_out = _validate_decode_config(config, out_dtype=out_dtype)

    c = config.qkv_width
    k_dim = config.linear_conv_kernel_dim
    hist_rows = config.conv_state_rows
    k_pad = _ceil_align(k_dim, 16)
    out_pl_dtype = ail_dtype_to_pypto(norm_out)

    @pl.jit
    def short_conv_decode_kernel(
        qkv_raw: pl.Tensor[[1, c], pl.BF16],
        conv1d_weight: pl.Tensor[[c, 1, k_dim], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[hist_rows, c], pl.FP32]],
        qkv_conv: pl.Out[pl.Tensor[[1, c], out_pl_dtype]],
    ) -> pl.Tensor[[1, c], out_pl_dtype]:
        w_2d = pl.reshape(conv1d_weight, [c, k_dim])
        for blk in pl.spmd(c // ch_tile, name_hint="short_conv_dec"):
            c0 = blk * ch_tile
            w_tile = pl.load(w_2d, [c0, 0], [ch_tile, k_pad], valid_shape=[ch_tile, k_dim], clamp=True)
            w_f32 = pl.tile.cast(w_tile, pl.FP32)
            w_t = pl.tile.transpose(w_f32, 0, 1)

            hist_buf = pl.load(conv_state, [0, c0], [hist_rows, ch_tile])
            x_cur = pl.tile.cast(pl.load(qkv_raw, [0, c0], [1, ch_tile]), pl.FP32)
            acc = pl.tile.full([1, ch_tile], dtype=pl.FP32, value=0.0)
            for j in pl.unroll(hist_rows):
                h_j = pl.tile.slice(hist_buf, [1, ch_tile], [j, 0])
                wt_j = pl.tile.slice(w_t, [1, ch_tile], [j, 0])
                acc = pl.tile.add(acc, pl.tile.mul(h_j, wt_j))
            wt_cur = pl.tile.slice(w_t, [1, ch_tile], [hist_rows, 0])
            acc = pl.tile.add(acc, pl.tile.mul(x_cur, wt_cur))

            if hist_rows > 1:
                shifted_hist = pl.tile.slice(hist_buf, [hist_rows - 1, ch_tile], [1, 0])
                conv_state = pl.store(shifted_hist, [0, c0], conv_state)
            conv_state = pl.store(x_cur, [hist_rows - 1, c0], conv_state)

            den = pl.tile.add(pl.tile.exp(pl.tile.neg(acc)), 1.0)
            silu = pl.tile.div(acc, den)
            if norm_out == "bf16":
                qkv_conv = pl.store(pl.tile.cast(silu, pl.BF16, mode="rint"), [0, c0], qkv_conv)
            else:
                qkv_conv = pl.store(silu, [0, c0], qkv_conv)
        return qkv_conv

    return short_conv_decode_kernel


def make_delta_rule_decode_kernel(
    config: Qwen38GdnConfig,
    *,
    out_dtype: str = "bf16",
) -> Any:
    """Build standalone T=1 Gated Delta Rule decode recurrence kernel."""
    _, dv_tile, norm_out = _validate_decode_config(config, out_dtype=out_dtype)

    h = config.linear_num_value_heads
    hg = config.linear_num_key_heads
    grp = config.head_groups
    dk = config.linear_key_head_dim
    dv = config.linear_value_head_dim
    n_v_tiles = dv // dv_tile
    out_pl_dtype = ail_dtype_to_pypto(norm_out)

    @pl.jit
    def delta_rule_decode_kernel(
        q: pl.Tensor[[1, hg, dk], pl.FP32],
        k: pl.Tensor[[1, hg, dk], pl.FP32],
        v: pl.Tensor[[1, h, dv], pl.FP32],
        beta: pl.Tensor[[1, h], pl.FP32],
        g: pl.Tensor[[1, h], pl.FP32],
        recurrent_state: pl.InOut[pl.Tensor[[h, dk, dv], pl.FP32]],
        out_o: pl.Out[pl.Tensor[[1, h, dv], out_pl_dtype]],
    ) -> pl.Tensor[[1, h, dv], out_pl_dtype]:
        q_2d = pl.reshape(q, [hg, dk])
        k_2d = pl.reshape(k, [hg, dk])
        v_2d = pl.reshape(v, [1, h * dv])
        o_2d = pl.reshape(out_o, [1, h * dv])
        state_2d = pl.reshape(recurrent_state, [h * dk, dv])

        for work in pl.spmd(h * n_v_tiles, name_hint="delta_dec"):
            hh = work // n_v_tiles
            vt = work % n_v_tiles
            v0 = vt * dv_tile
            kh = hh // grp
            s_row = hh * dk

            s_tile = state_2d[s_row : s_row + dk, v0 : v0 + dv_tile]
            g_val = pl.read(g, [0, hh])
            b_val = pl.read(beta, [0, hh])
            decay_vec = pl.exp(pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), g_val))
            decay_s = pl.read(decay_vec, [0, 0])
            s_dec = pl.mul(s_tile, decay_s)

            # Broadcast [1, dk] -> [dv_tile, dk] -> transpose [dk, dv_tile] to keep all UB tiles 32B-aligned.
            k_row = k_2d[kh : kh + 1, 0:dk]
            k_mat = pl.transpose(
                pl.col_expand(pl.full([dv_tile, dk], dtype=pl.FP32, value=0.0), k_row),
                0,
                1,
            )
            v_pred = pl.col_sum(pl.mul(s_dec, k_mat))

            v_col_off = hh * dv + v0
            v_tile = v_2d[0:1, v_col_off : v_col_off + dv_tile]
            delta = pl.mul(pl.sub(v_tile, v_pred), b_val)

            upd = pl.col_expand_mul(k_mat, delta)
            s_new = pl.add(s_dec, upd)
            state_2d[s_row : s_row + dk, v0 : v0 + dv_tile] = s_new

            q_row = q_2d[kh : kh + 1, 0:dk]
            q_mat = pl.transpose(
                pl.col_expand(pl.full([dv_tile, dk], dtype=pl.FP32, value=0.0), q_row),
                0,
                1,
            )
            o_tile = pl.col_sum(pl.mul(s_new, q_mat))
            if norm_out == "bf16":
                o_2d[0:1, v_col_off : v_col_off + dv_tile] = pl.cast(o_tile, pl.BF16, mode="rint")
            else:
                o_2d[0:1, v_col_off : v_col_off + dv_tile] = o_tile
        return out_o

    return delta_rule_decode_kernel


def make_gdn_decode_step_kernel(
    config: Qwen38GdnConfig,
    *,
    out_dtype: str = "bf16",
) -> Any:
    """Build fused T=1 GDN Decode program (short_conv + qk_norm_gates + delta_rule)."""
    ch_tile, dv_tile, norm_out = _validate_decode_config(config, out_dtype=out_dtype)

    h = config.linear_num_value_heads
    hg = config.linear_num_key_heads
    grp = config.head_groups
    dk = config.linear_key_head_dim
    dv = config.linear_value_head_dim
    k_dim = config.linear_conv_kernel_dim
    hist_rows = config.conv_state_rows
    key_w = config.key_width
    val_w = config.value_width
    qkv_w = config.qkv_width
    eps = float(config.rms_norm_eps)
    scale = dk ** -0.5

    h_pad = _ceil_align(h, 16)
    hg_pad = _ceil_align(hg, 8)
    dk_pad = _ceil_align(dk, 8)
    k_pad = _ceil_align(k_dim, 16)
    n_v_tiles = dv // dv_tile
    out_pl_dtype = ail_dtype_to_pypto(norm_out)

    @pl.jit
    def gdn_decode_step_kernel(
        qkv_raw: pl.Tensor[[1, qkv_w], pl.BF16],
        a_proj: pl.Tensor[[1, h], pl.BF16],
        b_proj: pl.Tensor[[1, h], pl.BF16],
        conv1d_weight: pl.Tensor[[qkv_w, 1, k_dim], pl.BF16],
        a_log: pl.Tensor[[h], pl.BF16],
        dt_bias: pl.Tensor[[h], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[hist_rows, qkv_w], pl.FP32]],
        recurrent_state: pl.InOut[pl.Tensor[[h, dk, dv], pl.FP32]],
        out_o: pl.Out[pl.Tensor[[1, val_w], out_pl_dtype]],
    ) -> pl.Tensor[[1, val_w], out_pl_dtype]:
        # Store short_conv output as [qkv_w // dk, dk] so Q and K are contiguous 2D slices
        # without calling Tensor::reshape() on a non-contiguous [1, key_w] view of [1, qkv_w].
        qkv_conv = pl.create_tensor([qkv_w // dk, dk], dtype=pl.FP32)
        q_norm = pl.create_tensor([hg, dk], dtype=pl.FP32)
        k_norm = pl.create_tensor([hg, dk], dtype=pl.FP32)
        beta = pl.create_tensor([1, h], dtype=pl.FP32)
        g = pl.create_tensor([1, h], dtype=pl.FP32)

        # Stage 1: T=1 depthwise causal short_conv + SiLU + in-place conv_state shift
        w_2d = pl.reshape(conv1d_weight, [qkv_w, k_dim])
        for blk in pl.spmd(qkv_w // dk, name_hint="short_conv_dec"):
            c0 = blk * dk
            w_tile = pl.load(w_2d, [c0, 0], [dk, k_pad], valid_shape=[dk, k_dim], clamp=True)
            w_f32 = pl.tile.cast(w_tile, pl.FP32)
            w_t = pl.tile.transpose(w_f32, 0, 1)

            hist_buf = pl.load(conv_state, [0, c0], [hist_rows, dk])
            x_cur = pl.tile.cast(pl.load(qkv_raw, [0, c0], [1, dk]), pl.FP32)
            acc = pl.tile.full([1, dk], dtype=pl.FP32, value=0.0)
            for j in pl.unroll(hist_rows):
                h_j = pl.tile.slice(hist_buf, [1, dk], [j, 0])
                wt_j = pl.tile.slice(w_t, [1, dk], [j, 0])
                acc = pl.tile.add(acc, pl.tile.mul(h_j, wt_j))
            wt_cur = pl.tile.slice(w_t, [1, dk], [hist_rows, 0])
            acc = pl.tile.add(acc, pl.tile.mul(x_cur, wt_cur))

            if hist_rows > 1:
                shifted_hist = pl.tile.slice(hist_buf, [hist_rows - 1, dk], [1, 0])
                conv_state = pl.store(shifted_hist, [0, c0], conv_state)
            conv_state = pl.store(x_cur, [hist_rows - 1, c0], conv_state)

            den = pl.tile.add(pl.tile.exp(pl.tile.neg(acc)), 1.0)
            silu = pl.tile.div(acc, den)
            qkv_conv = pl.store(silu, [blk, 0], qkv_conv)

        # Stage 2: Q/K L2 normalization (with D^-0.5 Q scaling) and beta/g gates
        q_2d = qkv_conv[0:hg, 0:dk]
        k_2d = qkv_conv[hg : 2 * hg, 0:dk]
        a_log_2d = pl.reshape(a_log, [1, h])
        dt_bias_2d = pl.reshape(dt_bias, [1, h])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="qk_norm_dec"):
            qf = pl.load(q_2d, [0, 0], [hg_pad, dk_pad], valid_shape=[hg, dk], clamp=True)
            q_sq = pl.tile.mul(qf, qf)
            q_tmp = pl.tile.create([hg_pad, dk_pad], pl.FP32)
            q_sum = pl.tile.row_sum(q_sq, q_tmp)
            q_rsq_tmp = pl.tile.create([hg_pad, 1], pl.FP32)
            q_inv = pl.tile.rsqrt(pl.tile.adds(q_sum, eps), q_rsq_tmp, high_precision=True)
            q_norm_tile = pl.tile.mul(pl.tile.row_expand_mul(qf, q_inv), scale)
            q_norm = pl.store(q_norm_tile, [0, 0], q_norm)

            kf = pl.load(k_2d, [0, 0], [hg_pad, dk_pad], valid_shape=[hg, dk], clamp=True)
            k_sq = pl.tile.mul(kf, kf)
            k_tmp = pl.tile.create([hg_pad, dk_pad], pl.FP32)
            k_sum = pl.tile.row_sum(k_sq, k_tmp)
            k_rsq_tmp = pl.tile.create([hg_pad, 1], pl.FP32)
            k_inv = pl.tile.rsqrt(pl.tile.adds(k_sum, eps), k_rsq_tmp, high_precision=True)
            k_norm_tile = pl.tile.row_expand_mul(kf, k_inv)
            k_norm = pl.store(k_norm_tile, [0, 0], k_norm)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gates_dec"):
            log_row = pl.tile.cast(
                pl.load(a_log_2d, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32
            )
            bias_row = pl.tile.cast(
                pl.load(dt_bias_2d, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32
            )
            decay_row = pl.tile.neg(pl.tile.exp(log_row))

            bf = pl.tile.cast(
                pl.load(b_proj, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32
            )
            beta_tile = pl.tile.recip(pl.tile.add(pl.tile.exp(pl.tile.neg(bf)), 1.0))
            beta = pl.store(beta_tile, [0, 0], beta)

            af = pl.tile.cast(
                pl.load(a_proj, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32
            )
            shifted = pl.tile.add(af, bias_row)
            cap = pl.tile.set_validshape(
                pl.tile.full([1, h_pad], dtype=pl.FP32, value=_SOFTPLUS_LINEAR_THRESHOLD),
                1,
                h,
            )
            soft = pl.tile.maximum(
                pl.tile.log(pl.tile.add(pl.tile.exp(pl.tile.minimum(shifted, cap)), 1.0)),
                shifted,
            )
            g_tile = pl.tile.mul(soft, decay_row)
            g = pl.store(g_tile, [0, 0], g)

        # Stage 3: T=1 Gated Delta Rule recurrence on resident recurrent_state [H, D_k, D_v]
        state_2d = pl.reshape(recurrent_state, [h * dk, dv])
        if dv == dk:
            v_2d = qkv_conv[2 * hg : qkv_w // dk, 0:dk]
        else:
            v_slice = pl.reshape(qkv_conv[2 * hg : qkv_w // dk, 0:dk], [1, val_w])
        for work in pl.spmd(h * n_v_tiles, name_hint="delta_dec"):
            hh = work // n_v_tiles
            vt = work % n_v_tiles
            v0 = vt * dv_tile
            kh = hh // grp
            s_row = hh * dk

            s_tile = state_2d[s_row : s_row + dk, v0 : v0 + dv_tile]
            g_val = pl.read(g, [0, hh])
            b_val = pl.read(beta, [0, hh])
            decay_vec = pl.exp(pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), g_val))
            decay_s = pl.read(decay_vec, [0, 0])
            s_dec = pl.mul(s_tile, decay_s)

            k_row = k_norm[kh : kh + 1, 0:dk]
            k_mat = pl.transpose(
                pl.col_expand(pl.full([dv_tile, dk], dtype=pl.FP32, value=0.0), k_row),
                0,
                1,
            )
            v_pred = pl.col_sum(pl.mul(s_dec, k_mat))

            v_col_off = hh * dv + v0
            if dv == dk:
                v_tile = v_2d[hh : hh + 1, v0 : v0 + dv_tile]
            else:
                v_tile = v_slice[0:1, v_col_off : v_col_off + dv_tile]
            delta = pl.mul(pl.sub(v_tile, v_pred), b_val)

            upd = pl.col_expand_mul(k_mat, delta)
            s_new = pl.add(s_dec, upd)
            state_2d[s_row : s_row + dk, v0 : v0 + dv_tile] = s_new

            q_row = q_norm[kh : kh + 1, 0:dk]
            q_mat = pl.transpose(
                pl.col_expand(pl.full([dv_tile, dk], dtype=pl.FP32, value=0.0), q_row),
                0,
                1,
            )
            o_tile = pl.col_sum(pl.mul(s_new, q_mat))
            if norm_out == "bf16":
                out_o[0:1, v_col_off : v_col_off + dv_tile] = pl.cast(o_tile, pl.BF16, mode="rint")
            else:
                out_o[0:1, v_col_off : v_col_off + dv_tile] = o_tile
        return out_o

    return gdn_decode_step_kernel


class PyPTOGdnDecode:
    """Resident T=1 Qwen3.8 GDN Decode executor backed by PyPTOBackend."""

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38GdnConfig,
        *,
        runtime: str | None = None,
        out_dtype: str = "bf16",
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        self._ch_tile, self._dv_tile, norm_out = _validate_decode_config(config, out_dtype=out_dtype)
        backend_runtime = _backend_runtime_name(backend)
        if runtime is None:
            norm_runtime = backend_runtime
        else:
            if not isinstance(runtime, str):
                raise TypeError(f"runtime must be a str or None, got {type(runtime).__name__}")
            norm_runtime = _resolve_runtime_name(runtime)
            if norm_runtime != backend_runtime:
                raise CompilationError(
                    f"PyPTOGdnDecode runtime {norm_runtime!r} does not match "
                    f"PyPTOBackend runtime {backend_runtime!r}"
                )
        self._backend = backend
        self._config = config
        self._runtime = norm_runtime
        self._out_dtype = norm_out
        self._decode_program: CompiledProgramHandle | None = None
        self._short_conv_program: CompiledProgramHandle | None = None
        self._delta_rule_program: CompiledProgramHandle | None = None

    @property
    def config(self) -> Qwen38GdnConfig:
        return self._config

    @property
    def runtime(self) -> str:
        return self._runtime

    @property
    def out_dtype(self) -> str:
        return self._out_dtype

    @property
    def decode_program(self) -> CompiledProgramHandle | None:
        return self._decode_program

    @property
    def short_conv_program(self) -> CompiledProgramHandle | None:
        return self._short_conv_program

    @property
    def delta_rule_program(self) -> CompiledProgramHandle | None:
        return self._delta_rule_program

    def tile_contract(self) -> DecodeTileContract:
        """Return explicit logical vs physical tile layout metadata."""
        return DecodeTileContract(
            logical_t=1,
            physical_t=1,
            ch_tile=self._ch_tile,
            dv_tile=self._dv_tile,
            k_logical=self._config.linear_conv_kernel_dim,
            k_physical_pad=_ceil_align(self._config.linear_conv_kernel_dim, 16),
            hg_logical=self._config.linear_num_key_heads,
            hg_physical_pad=_ceil_align(self._config.linear_num_key_heads, 8),
            h_logical=self._config.linear_num_value_heads,
            h_physical_pad=_ceil_align(self._config.linear_num_value_heads, 16),
            uses_cube_matmul=False,
        )

    def _get_or_compile_program(
        self,
        spec: ProgramSpec,
        kernel_fn: Any,
        samples: tuple[Any, ...],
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
        prog = self._backend.compile(spec, kernel_fn, samples)
        handle = self._backend.register(prog)
        backend_cache[spec.program_id] = handle
        return handle

    def _compile_and_register_decode(self) -> CompiledProgramHandle:
        cfg = self._config
        tag = _config_tag(cfg)
        eps_key, eps_id = _eps_keys(cfg.rms_norm_eps)
        spec = ProgramSpec(
            program_id=f"p1_gdn_decode_step_{tag}_eps{eps_id}_{self._out_dtype}_{self._runtime}",
            kernel_name="gdn_decode_step_kernel",
            dtype=self._out_dtype,
            shape_bucket=(
                1,
                cfg.hidden_size,
                cfg.linear_num_value_heads,
                cfg.linear_num_key_heads,
                cfg.linear_key_head_dim,
                cfg.linear_value_head_dim,
                cfg.linear_conv_kernel_dim,
            ),
            extra_key=(
                "t1_decode",
                f"rms_norm_eps={eps_key}",
                self._runtime,
                f"out={self._out_dtype}",
            ),
        )
        out_torch_dtype = ail_dtype_to_torch(self._out_dtype)
        samples = (
            torch.empty((1, cfg.qkv_width), dtype=torch.bfloat16),
            torch.empty((1, cfg.linear_num_value_heads), dtype=torch.bfloat16),
            torch.empty((1, cfg.linear_num_value_heads), dtype=torch.bfloat16),
            torch.empty((cfg.qkv_width, 1, cfg.linear_conv_kernel_dim), dtype=torch.bfloat16),
            torch.empty((cfg.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((cfg.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((cfg.conv_state_rows, cfg.qkv_width), dtype=torch.float32),
            torch.empty(
                (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                dtype=torch.float32,
            ),
            torch.empty((1, cfg.value_width), dtype=out_torch_dtype),
        )
        return self._get_or_compile_program(
            spec,
            make_gdn_decode_step_kernel(cfg, out_dtype=self._out_dtype),
            samples,
        )

    def _compile_and_register_short_conv(self) -> CompiledProgramHandle:
        cfg = self._config
        tag = _config_tag(cfg)
        spec = ProgramSpec(
            program_id=f"p1_short_conv_decode_{tag}_{self._out_dtype}_{self._runtime}",
            kernel_name="short_conv_decode_kernel",
            dtype=self._out_dtype,
            shape_bucket=(1, cfg.qkv_width, cfg.linear_conv_kernel_dim),
            extra_key=("t1_short_conv", self._runtime, f"out={self._out_dtype}"),
        )
        out_torch_dtype = ail_dtype_to_torch(self._out_dtype)
        samples = (
            torch.empty((1, cfg.qkv_width), dtype=torch.bfloat16),
            torch.empty((cfg.qkv_width, 1, cfg.linear_conv_kernel_dim), dtype=torch.bfloat16),
            torch.empty((cfg.conv_state_rows, cfg.qkv_width), dtype=torch.float32),
            torch.empty((1, cfg.qkv_width), dtype=out_torch_dtype),
        )
        return self._get_or_compile_program(
            spec,
            make_short_conv_decode_kernel(cfg, out_dtype=self._out_dtype),
            samples,
        )

    def _compile_and_register_delta_rule(self) -> CompiledProgramHandle:
        cfg = self._config
        tag = _config_tag(cfg)
        h = cfg.linear_num_value_heads
        hg = cfg.linear_num_key_heads
        dk = cfg.linear_key_head_dim
        dv = cfg.linear_value_head_dim
        spec = ProgramSpec(
            program_id=f"p1_delta_rule_decode_{tag}_{self._out_dtype}_{self._runtime}",
            kernel_name="delta_rule_decode_kernel",
            dtype=self._out_dtype,
            shape_bucket=(1, h, hg, dk, dv),
            extra_key=("t1_delta_rule", self._runtime, f"out={self._out_dtype}"),
        )
        out_torch_dtype = ail_dtype_to_torch(self._out_dtype)
        samples = (
            torch.empty((1, hg, dk), dtype=torch.float32),
            torch.empty((1, hg, dk), dtype=torch.float32),
            torch.empty((1, h, dv), dtype=torch.float32),
            torch.empty((1, h), dtype=torch.float32),
            torch.empty((1, h), dtype=torch.float32),
            torch.empty((h, dk, dv), dtype=torch.float32),
            torch.empty((1, h, dv), dtype=out_torch_dtype),
        )
        return self._get_or_compile_program(
            spec,
            make_delta_rule_decode_kernel(cfg, out_dtype=self._out_dtype),
            samples,
        )

    def prepare(self, *, compile_standalone_units: bool = True) -> None:
        """Compile and register T=1 decode programs once for resident reuse."""
        if self._decode_program is None or not self._decode_program.is_registered:
            self._decode_program = self._compile_and_register_decode()
        if compile_standalone_units:
            if self._short_conv_program is None or not self._short_conv_program.is_registered:
                self._short_conv_program = self._compile_and_register_short_conv()
            if self._delta_rule_program is None or not self._delta_rule_program.is_registered:
                self._delta_rule_program = self._compile_and_register_delta_rule()

    def run_decode_step(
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
    ) -> ExecutionResult:
        """Execute one genuine T=1 decode step purely on resident device BufferHandles."""
        if self._decode_program is None:
            raise CompilationError("PyPTOGdnDecode.prepare() must be called before run_decode_step()")
        cfg = self._config
        h = cfg.linear_num_value_heads
        dk = cfg.linear_key_head_dim
        dv = cfg.linear_value_head_dim
        k_dim = cfg.linear_conv_kernel_dim

        qkv_h = _validate_buffer_arg("qkv_raw", qkv_raw, (1, cfg.qkv_width), "bf16")
        a_h = _validate_buffer_arg("a_proj", a_proj, (1, h), "bf16")
        b_h = _validate_buffer_arg("b_proj", b_proj, (1, h), "bf16")
        w_h = _validate_buffer_arg("conv1d_weight", conv1d_weight, (cfg.qkv_width, 1, k_dim), "bf16")
        alog_h = _validate_buffer_arg("a_log", a_log, (h,), "bf16")
        bias_h = _validate_buffer_arg("dt_bias", dt_bias, (h,), "bf16")
        cstate_h = _validate_buffer_arg(
            "conv_state", conv_state, (cfg.conv_state_rows, cfg.qkv_width), "fp32"
        )
        rstate_h = _validate_buffer_arg("recurrent_state", recurrent_state, (h, dk, dv), "fp32")
        out_h = _validate_buffer_arg("out_o", out_o, (1, cfg.value_width), self._out_dtype)

        return self._backend.run(
            self._decode_program,
            [qkv_h, a_h, b_h, w_h, alog_h, bias_h, cstate_h, rstate_h],
            [out_h],
        )

    def run_short_conv_decode(
        self,
        *,
        qkv_raw: BufferHandle,
        conv1d_weight: BufferHandle,
        conv_state: BufferHandle,
        qkv_conv: BufferHandle,
    ) -> ExecutionResult:
        """Execute standalone T=1 short_conv_decode on resident BufferHandles."""
        if self._short_conv_program is None:
            raise CompilationError(
                "PyPTOGdnDecode.prepare() must be called before run_short_conv_decode()"
            )
        cfg = self._config
        k_dim = cfg.linear_conv_kernel_dim
        qkv_h = _validate_buffer_arg("qkv_raw", qkv_raw, (1, cfg.qkv_width), "bf16")
        w_h = _validate_buffer_arg("conv1d_weight", conv1d_weight, (cfg.qkv_width, 1, k_dim), "bf16")
        cstate_h = _validate_buffer_arg(
            "conv_state", conv_state, (cfg.conv_state_rows, cfg.qkv_width), "fp32"
        )
        out_h = _validate_buffer_arg("qkv_conv", qkv_conv, (1, cfg.qkv_width), self._out_dtype)

        return self._backend.run(
            self._short_conv_program,
            [qkv_h, w_h, cstate_h],
            [out_h],
        )

    def run_delta_rule_decode(
        self,
        *,
        q: BufferHandle,
        k: BufferHandle,
        v: BufferHandle,
        beta: BufferHandle,
        g: BufferHandle,
        recurrent_state: BufferHandle,
        out_o: BufferHandle,
    ) -> ExecutionResult:
        """Execute standalone T=1 delta_rule_decode on resident BufferHandles."""
        if self._delta_rule_program is None:
            raise CompilationError(
                "PyPTOGdnDecode.prepare() must be called before run_delta_rule_decode()"
            )
        cfg = self._config
        h = cfg.linear_num_value_heads
        hg = cfg.linear_num_key_heads
        dk = cfg.linear_key_head_dim
        dv = cfg.linear_value_head_dim

        q_h = _validate_buffer_arg("q", q, (1, hg, dk), "fp32")
        k_h = _validate_buffer_arg("k", k, (1, hg, dk), "fp32")
        v_h = _validate_buffer_arg("v", v, (1, h, dv), "fp32")
        beta_h = _validate_buffer_arg("beta", beta, (1, h), "fp32")
        g_h = _validate_buffer_arg("g", g, (1, h), "fp32")
        rstate_h = _validate_buffer_arg("recurrent_state", recurrent_state, (h, dk, dv), "fp32")
        out_h = _validate_buffer_arg("out_o", out_o, (1, h, dv), self._out_dtype)

        return self._backend.run(
            self._delta_rule_program,
            [q_h, k_h, v_h, beta_h, g_h, rstate_h],
            [out_h],
        )


def run_short_conv_decode(
    backend: PyPTOBackend,
    config: Qwen38GdnConfig,
    *,
    qkv_raw: BufferHandle,
    conv1d_weight: BufferHandle,
    conv_state: BufferHandle,
    qkv_conv: BufferHandle,
    runtime: str | None = None,
    out_dtype: str = "fp32",
) -> ExecutionResult:
    """Convenience standalone wrapper for one-off T=1 short_conv_decode testing."""
    dec = PyPTOGdnDecode(backend, config, runtime=runtime, out_dtype=out_dtype)
    dec.prepare()
    return dec.run_short_conv_decode(
        qkv_raw=qkv_raw,
        conv1d_weight=conv1d_weight,
        conv_state=conv_state,
        qkv_conv=qkv_conv,
    )


def run_delta_rule_decode(
    backend: PyPTOBackend,
    config: Qwen38GdnConfig,
    *,
    q: BufferHandle,
    k: BufferHandle,
    v: BufferHandle,
    beta: BufferHandle,
    g: BufferHandle,
    recurrent_state: BufferHandle,
    out_o: BufferHandle,
    runtime: str | None = None,
    out_dtype: str = "bf16",
) -> ExecutionResult:
    """Convenience standalone wrapper for one-off T=1 delta_rule_decode testing."""
    dec = PyPTOGdnDecode(backend, config, runtime=runtime, out_dtype=out_dtype)
    dec.prepare()
    return dec.run_delta_rule_decode(
        q=q,
        k=k,
        v=v,
        beta=beta,
        g=g,
        recurrent_state=recurrent_state,
        out_o=out_o,
    )


short_conv_decode = make_short_conv_decode_kernel
delta_rule_decode = make_delta_rule_decode_kernel

__all__ = [
    "DecodeTileContract",
    "PyPTOGdnDecode",
    "delta_rule_decode",
    "make_delta_rule_decode_kernel",
    "make_gdn_decode_step_kernel",
    "make_short_conv_decode_kernel",
    "run_delta_rule_decode",
    "run_short_conv_decode",
    "short_conv_decode",
]
