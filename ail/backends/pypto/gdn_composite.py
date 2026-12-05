"""GDN Program Composition (T=1 Decode Variants A-D & T_chunk=64 Prefill) for P2-PERF.

Math / Layout / Precision Audit (Production vs MK2):
====================================================
This module aligns the 6 verified divergences between P1/P2 Production
(`gdn_block.py`, `gdn_decode.py`, `gdn_prefill.py`, `PyPTOGdnSharedExecutor`)
and MK2 (`experiments/megakernel/mk2_gdn_programs.py`):

1. Linear weight layout:
   - Production: `[N, K]` checkpoint layout (`b_trans=True`).
   - MK2: pre-transposed `[K, N]` (`b_trans=False`).
   - Alignment: `gdn_composite.py` accepts standard `[N, K]` checkpoint
     `BufferHandle`s directly (`b_trans=True`) with zero extra HBM weight
     duplication.
2. Conv1d weight layout:
   - Production: `[qkv_width, 1, K]` (`[10240, 1, 4]`, BF16).
   - MK2: pre-transposed `[K, qkv_width]` (`[4, 10240]`, BF16).
   - Alignment: `gdn_composite.py` accepts standard `[qkv_width, 1, K]`
     checkpoint `BufferHandle`s directly with zero extra HBM duplication.
3. `in_proj_*` intermediate dtype:
   - Production: `BF16` (`qkv`, `z`, `a_proj`, `b_proj`).
   - MK2: `FP32` directly from Cube accumulator.
   - Alignment: Single-program composite variants keep internal `qkv`, `z`,
     `a_proj`, `b_proj` in `FP32`, avoiding premature BF16 truncation while
     satisfying `FROZEN_P2_THRESHOLDS` and `P21_FULL_64L_DUAL_REF_CONTRACT`.
4. `qk_norm` (and `gated_rmsnorm`) `rsqrt` precision:
   - Production: `high_precision=True`.
   - MK2: default `pl.rsqrt` (`high_precision=False`).
   - Alignment: Composite mainline preserves `high_precision=True`.
5. Gates (`beta`, `g`) softplus & sigmoid precision:
   - Production: default-precision `beta` `recip`, clamped softplus
     `max(u, log(1 + exp(min(u, 20.0))))`.
   - MK2: `high_precision=True` `beta` `recip`, stable softplus
     `max(u, 0) + log(1 + exp(-|u|))` (`high_precision=True`).
   - Alignment: Composite mainline uses `high_precision=True` + overflow-safe
     stable softplus `max(u, 0) + log(1 + exp(-|u|))`.
6. `delta_rule` tiling, `gated_rmsnorm` input dtype, and 1D param shapes:
   - Production: `dv_tile=16/32` (`192`/`384` SPMD blocks), `BF16` `o` default,
     1D `(H,)` `a_log`/`dt_bias` & `(D_v,)` `norm_weight`.
   - MK2: `DK_SUB=32` (`48` head tasks), `FP32` `o`, 2D `[1, H]` / `[1, D_v]`.
   - Alignment: Composite accepts standard 1D `(H,)` / `(D_v,)` checkpoint
     `BufferHandle`s and keeps internal `o` in `FP32` into `gated_rmsnorm`.
"""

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
    ail_dtype_to_pypto,
    normalize_dtype_name,
    to_host_torch_tensor,
)
from ail.backends.pypto.gdn_block import (
    make_bf16_linear_kernel,
    make_gated_rmsnorm_kernel,
)
from ail.backends.pypto.gdn_decode import PyPTOGdnDecode
from ail.backends.pypto.gdn_runner import ResidentGdnWeights
from ail.contracts.backend import (
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    ExecutionResult,
    HostArray,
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
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec
from ail.models.qwen3_8_gdn.weights import GdnLayerWeights, validate_gdn_layer_weights

GDN_DECODE_VARIANT_NAMES: tuple[str, ...] = (
    "baseline_7launch",
    "auto_jit",
    "coarse_dag",
    "fine_manual_dag",
)

DEFAULT_GDN_PREFILL_CHUNK_TOKENS = 64
_PREFILL_CHUNK_TILE = 128
_AIV_LANES = 2
_LANE_ROWS = _PREFILL_CHUNK_TILE // _AIV_LANES
_BLOCK_TILE = 16
_ND_IN = _BLOCK_TILE.bit_length() - 2
_M_PAD = 16
_CUBE_TILE_N = 128
_CUBE_TILE_K = 128

_GDN_COMPOSITE_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()


@dataclass(frozen=True)
class GdnLayoutPrecisionDivergence:
    """Single documented divergence between Production GDN and MK2 GDN."""

    id: str
    aspect: str
    production_behavior: str
    mk2_behavior: str
    composite_alignment: str
    extra_hbm_bytes: int


GDN_MK2_AUDIT_DIVERGENCES: tuple[GdnLayoutPrecisionDivergence, ...] = (
    GdnLayoutPrecisionDivergence(
        id="div1_linear_weight_layout",
        aspect="Linear weight layout (in_proj_*, out_proj)",
        production_behavior="[N, K] checkpoint layout with b_trans=True",
        mk2_behavior="Pre-transposed [K, N] layout with b_trans=False",
        composite_alignment="Accepts [N, K] checkpoint BufferHandles directly (b_trans=True)",
        extra_hbm_bytes=0,
    ),
    GdnLayoutPrecisionDivergence(
        id="div2_conv1d_weight_layout",
        aspect="Short-conv1d weight layout",
        production_behavior="[qkv_width, 1, K] ([10240, 1, 4]) BF16 reshaped & transposed on-chip",
        mk2_behavior="Pre-transposed [K, qkv_width] ([4, 10240]) BF16",
        composite_alignment="Accepts [qkv_width, 1, K] checkpoint BufferHandle directly",
        extra_hbm_bytes=0,
    ),
    GdnLayoutPrecisionDivergence(
        id="div3_in_proj_intermediate_dtype",
        aspect="in_proj_{qkv,z,a,b} intermediate dtype",
        production_behavior="Cast to BF16 between linear launches",
        mk2_behavior="Retained in FP32 directly from Cube Acc",
        composite_alignment="Retains FP32 inside single-program DAGs; passes FROZEN_P2_THRESHOLDS",
        extra_hbm_bytes=0,
    ),
    GdnLayoutPrecisionDivergence(
        id="div4_qk_norm_rsqrt_precision",
        aspect="Q/K L2 norm and Gated RMSNorm rsqrt precision",
        production_behavior="pl.rsqrt(..., high_precision=True)",
        mk2_behavior="Default pl.rsqrt(...) without high_precision=True",
        composite_alignment="Preserves high_precision=True on rsqrt",
        extra_hbm_bytes=0,
    ),
    GdnLayoutPrecisionDivergence(
        id="div5_gates_beta_softplus",
        aspect="beta sigmoid & g softplus formulation",
        production_behavior="beta default recip; clamped softplus max(u, log(1+exp(min(u,20))))",
        mk2_behavior="beta high_precision=True; stable softplus max(u,0)+log(1+exp(-|u|))",
        composite_alignment="Uses high_precision=True + stable max(u,0)+log(1+exp(-|u|))",
        extra_hbm_bytes=0,
    ),
    GdnLayoutPrecisionDivergence(
        id="div6_delta_rule_tiling_and_norm_dtype",
        aspect="delta_rule tiling, o dtype, and 1D param shapes",
        production_behavior="dv_tile=16/32 SPMD, BF16 o default, 1D (H,)/(D_v,) weights",
        mk2_behavior="DK_SUB=32 (48 head tasks), FP32 o, 2D [1,H]/[1,D_v] weights",
        composite_alignment="Accepts 1D (H,)/(D_v,) weights; keeps o in FP32 into gated_rmsnorm",
        extra_hbm_bytes=0,
    ),
)


def _ceil_align(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _coerce_gdn_config(config: Qwen38GdnConfig | Qwen38FullConfig) -> Qwen38GdnConfig:
    if isinstance(config, Qwen38FullConfig):
        return config.gdn_config
    if isinstance(config, Qwen38GdnConfig):
        return config
    raise TypeError(f"Expected Qwen38FullConfig or Qwen38GdnConfig, got {type(config).__name__}")


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_composite_gdn_config(cfg: Qwen38GdnConfig) -> None:
    if not isinstance(cfg, Qwen38GdnConfig):
        raise TypeError(f"Expected Qwen38GdnConfig, got {type(cfg).__name__}")
    for name, val in (
        ("hidden_size", cfg.hidden_size),
        ("qkv_width", cfg.qkv_width),
        ("value_width", cfg.value_width),
        ("key_width", cfg.key_width),
    ):
        if val < 128 or val % 128 != 0:
            raise UnsupportedShapeError(
                f"Composite GDN requires {name} >= 128 and divisible by 128, got {val}"
            )
    if cfg.linear_key_head_dim < 32 or cfg.linear_key_head_dim % 32 != 0:
        raise UnsupportedShapeError(
            f"Composite GDN requires linear_key_head_dim % 32 == 0, got {cfg.linear_key_head_dim}"
        )
    if cfg.linear_value_head_dim < 32 or cfg.linear_value_head_dim % 32 != 0:
        raise UnsupportedShapeError(
            f"Composite GDN requires linear_value_head_dim % 32 == 0, got {cfg.linear_value_head_dim}"
        )
    if cfg.linear_num_value_heads < 16 or cfg.linear_num_value_heads % 16 != 0:
        raise UnsupportedShapeError(
            f"Composite GDN requires linear_num_value_heads % 16 == 0, got {cfg.linear_num_value_heads}"
        )
    if cfg.linear_num_key_heads <= 0:
        raise UnsupportedShapeError(
            f"Composite GDN requires linear_num_key_heads > 0, got {cfg.linear_num_key_heads}"
        )
    if cfg.linear_conv_kernel_dim < 2:
        raise UnsupportedShapeError(
            f"Composite GDN requires linear_conv_kernel_dim >= 2, got {cfg.linear_conv_kernel_dim}"
        )
    if (
        isinstance(cfg.rms_norm_eps, bool)
        or not isinstance(cfg.rms_norm_eps, (int, float))
        or not math.isfinite(float(cfg.rms_norm_eps))
        or float(cfg.rms_norm_eps) <= 0.0
    ):
        raise UnsupportedShapeError(f"rms_norm_eps must be finite and > 0, got {cfg.rms_norm_eps!r}")


def _validate_handle(
    handle: BufferHandle,
    name: str,
    expected_shape: tuple[int, ...],
    expected_dtype: str,
) -> BufferHandle:
    if not isinstance(handle, BufferHandle):
        raise UnsupportedShapeError(f"{name} must be a BufferHandle, got {type(handle).__name__}")
    if not handle.is_valid:
        raise InvalidBufferHandleError(f"{name} BufferHandle {handle.handle_id!r} is invalidated/freed")
    if tuple(handle.shape) != expected_shape:
        raise UnsupportedShapeError(
            f"{name} shape {tuple(handle.shape)} != expected {expected_shape}"
        )
    if normalize_dtype_name(handle.dtype) != normalize_dtype_name(expected_dtype):
        raise UnsupportedShapeError(
            f"{name} dtype {handle.dtype!r} != expected {expected_dtype!r}"
        )
    return handle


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


def alloc_resident_gdn_weights(
    backend: PyPTOBackend,
    weights: GdnLayerWeights | Mapping[str, torch.Tensor],
    cfg: Qwen38GdnConfig,
    *,
    slot_id: int = 0,
) -> ResidentGdnWeights:
    w = (
        validate_gdn_layer_weights(weights.as_dict(), cfg, strict_bf16=True)
        if isinstance(weights, GdnLayerWeights)
        else validate_gdn_layer_weights(dict(weights), cfg, strict_bf16=True)
    )

    def _alloc(t: torch.Tensor) -> BufferHandle:
        return backend.alloc_buffer(
            BufferSpec(tuple(int(d) for d in t.shape), "bf16", "weight"),
            slot_id=slot_id,
            init_data=t.contiguous(),
        )

    allocated: list[BufferHandle] = []
    try:
        qkv = _alloc(w.in_proj_qkv)
        allocated.append(qkv)
        z = _alloc(w.in_proj_z)
        allocated.append(z)
        a = _alloc(w.in_proj_a)
        allocated.append(a)
        b = _alloc(w.in_proj_b)
        allocated.append(b)
        conv = _alloc(w.conv1d_weight)
        allocated.append(conv)
        alog = _alloc(w.a_log)
        allocated.append(alog)
        dt = _alloc(w.dt_bias)
        allocated.append(dt)
        norm = _alloc(w.norm_weight)
        allocated.append(norm)
        out = _alloc(w.out_proj)
        allocated.append(out)
        return ResidentGdnWeights(
            in_proj_qkv=qkv,
            in_proj_z=z,
            in_proj_a=a,
            in_proj_b=b,
            conv1d_weight=conv,
            a_log=alog,
            dt_bias=dt,
            norm_weight=norm,
            out_proj=out,
        )
    except Exception:
        for h in allocated:
            if h.is_valid:
                try:
                    backend.free_buffer(h)
                except Exception:
                    pass
        raise


_alloc_gdn_weights = alloc_resident_gdn_weights


def free_resident_gdn_weights(backend: PyPTOBackend, weights: ResidentGdnWeights) -> None:
    for h in weights.all_handles():
        if h.is_valid:
            backend.free_buffer(h)


_free_gdn_weights = free_resident_gdn_weights


def _select_k_tile(k_dim: int) -> int:
    for cand in (256, 128, 64, 32, 16):
        if k_dim % cand == 0:
            return cand
    return A5_CUBE_FRACTAL_ALIGN


def _select_fine_tile_n(cfg: Qwen38GdnConfig) -> int:
    g = math.gcd(512, math.gcd(cfg.hidden_size, math.gcd(cfg.qkv_width, cfg.value_width)))
    for cand in (512, 256, 128):
        if g % cand == 0:
            return cand
    return 128


def _select_qk_head_tile(hg: int) -> int:
    for cand in (8, 4, 2, 1):
        if hg % cand == 0 and cand * 128 >= 128:
            return cand
    return hg


def _select_rms_head_tile(h: int) -> int:
    if h % 16 == 0:
        return 16
    return h


# ---------------------------------------------------------------------------
# Variant B: Single-program @pl.jit Auto Task DAG (1 host launch)
# ---------------------------------------------------------------------------


def build_gdn_decode_auto_jit_program(
    cfg: Qwen38GdnConfig,
    *,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build Variant B: single-launch `@pl.jit` auto Task DAG accepting standard `[N, K]` weights."""
    _validate_composite_gdn_config(cfg)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(f"out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}")
    out_pl = ail_dtype_to_pypto(norm_out)

    hs = cfg.hidden_size
    qw = cfg.qkv_width
    vw = cfg.value_width
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    grp = cfg.head_groups
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim
    hist_rows = cfg.conv_state_rows
    eps = float(cfg.rms_norm_eps)
    q_scale = float(dk**-0.5)
    inv_dv = 1.0 / float(dv)

    k_tile = _select_k_tile(hs)
    k_steps_in = hs // k_tile
    k_tile_out = _select_k_tile(vw)
    k_steps_out = vw // k_tile_out

    n_tile = 128
    nb_qkv = qw // n_tile
    nb_z = vw // n_tile
    nb_out = hs // n_tile
    h_pad = _ceil_align(h, 16)
    hg_pad = _ceil_align(hg, 8)
    dk_pad = _ceil_align(dk, 8)
    k_pad = _ceil_align(k_conv, 16)
    dv_tile = 32 if dv % 32 == 0 else 16
    n_v_tiles = dv // dv_tile
    rms_h_tile = _select_rms_head_tile(h)
    rms_blocks = h // rms_h_tile
    rms_span = rms_h_tile * dv

    @pl.jit
    def gdn_decode_auto_jit(
        x: pl.Tensor[[1, hs], pl.BF16],
        w_qkv: pl.Tensor[[qw, hs], pl.BF16],
        w_z: pl.Tensor[[vw, hs], pl.BF16],
        w_a: pl.Tensor[[h, hs], pl.BF16],
        w_b: pl.Tensor[[h, hs], pl.BF16],
        conv1d_weight: pl.Tensor[[qw, 1, k_conv], pl.BF16],
        a_log: pl.Tensor[[h], pl.BF16],
        dt_bias: pl.Tensor[[h], pl.BF16],
        norm_weight: pl.Tensor[[dv], pl.BF16],
        w_out: pl.Tensor[[hs, vw], pl.BF16],
        conv_state: pl.InOut[pl.Tensor[[hist_rows, qw], pl.FP32]],
        recurrent_state: pl.InOut[pl.Tensor[[h, dk, dv], pl.FP32]],
        out: pl.Out[pl.Tensor[[1, hs], out_pl]],
    ) -> tuple[
        pl.Tensor[[hist_rows, qw], pl.FP32],
        pl.Tensor[[h, dk, dv], pl.FP32],
        pl.Tensor[[1, hs], out_pl],
    ]:
        qkv = pl.create_tensor([1, qw], dtype=pl.FP32)
        z_buf = pl.create_tensor([1, vw], dtype=pl.FP32)
        a_proj = pl.create_tensor([1, h], dtype=pl.FP32)
        b_proj = pl.create_tensor([1, h], dtype=pl.FP32)
        qkv_conv = pl.create_tensor([qw // dk, dk], dtype=pl.FP32)
        q_norm = pl.create_tensor([hg, dk], dtype=pl.FP32)
        k_norm = pl.create_tensor([hg, dk], dtype=pl.FP32)
        beta = pl.create_tensor([1, h], dtype=pl.FP32)
        g = pl.create_tensor([1, h], dtype=pl.FP32)
        o_buf = pl.create_tensor([1, vw], dtype=pl.FP32)
        y_buf = pl.create_tensor([1, vw], dtype=pl.BF16)

        # Stage 1: BF16 input projections -> FP32 intermediates
        for blk in pl.spmd(
            nb_qkv,
            name_hint="gdn_comp_in_proj_qkv",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_tile
            xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
            wv0 = pl.slice(w_qkv, [n_tile, k_tile], [n0, 0], valid_shape=[n_tile, k_tile], clamp=True)
            acc_qkv = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_in, stage=2):
                k0 = kb * k_tile
                xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                wv = pl.slice(w_qkv, [n_tile, k_tile], [n0, k0], valid_shape=[n_tile, k_tile], clamp=True)
                acc_qkv = pl.matmul_acc(acc_qkv, xv, wv, b_trans=True)
            qkv = pl.assemble(qkv, pl.set_validshape(acc_qkv, 1, n_tile), [0, n0])

        for blk in pl.spmd(
            nb_z,
            name_hint="gdn_comp_in_proj_z",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_tile
            xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
            wv0 = pl.slice(w_z, [n_tile, k_tile], [n0, 0], valid_shape=[n_tile, k_tile], clamp=True)
            acc_z = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_in, stage=2):
                k0 = kb * k_tile
                xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                wv = pl.slice(w_z, [n_tile, k_tile], [n0, k0], valid_shape=[n_tile, k_tile], clamp=True)
                acc_z = pl.matmul_acc(acc_z, xv, wv, b_trans=True)
            z_buf = pl.assemble(z_buf, pl.set_validshape(acc_z, 1, n_tile), [0, n0])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_comp_in_proj_a"):
            xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
            wa0 = pl.slice(w_a, [h_pad, k_tile], [0, 0], valid_shape=[h, k_tile], clamp=True)
            acc_a = pl.matmul(xv0, wa0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_in, stage=2):
                k0 = kb * k_tile
                xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                wa = pl.slice(w_a, [h_pad, k_tile], [0, k0], valid_shape=[h, k_tile], clamp=True)
                acc_a = pl.matmul_acc(acc_a, xv, wa, b_trans=True)
            a_proj = pl.assemble(a_proj, pl.set_validshape(acc_a, 1, h), [0, 0])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_comp_in_proj_b"):
            xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
            wb0 = pl.slice(w_b, [h_pad, k_tile], [0, 0], valid_shape=[h, k_tile], clamp=True)
            acc_b = pl.matmul(xv0, wb0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_in, stage=2):
                k0 = kb * k_tile
                xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                wb = pl.slice(w_b, [h_pad, k_tile], [0, k0], valid_shape=[h, k_tile], clamp=True)
                acc_b = pl.matmul_acc(acc_b, xv, wb, b_trans=True)
            b_proj = pl.assemble(b_proj, pl.set_validshape(acc_b, 1, h), [0, 0])

        # Stage 2: Short Conv + SiLU + in-place conv_state update
        w_2d = pl.reshape(conv1d_weight, [qw, k_conv])
        for blk in pl.spmd(qw // dk, name_hint="gdn_comp_short_conv"):
            c0 = blk * dk
            w_tile = pl.load(w_2d, [c0, 0], [dk, k_pad], valid_shape=[dk, k_conv], clamp=True)
            w_f32 = pl.tile.cast(w_tile, pl.FP32)
            w_t = pl.tile.transpose(w_f32, 0, 1)

            hist_buf = pl.load(conv_state, [0, c0], [hist_rows, dk])
            x_cur = pl.load(qkv, [0, c0], [1, dk])
            conv_acc = pl.tile.full([1, dk], dtype=pl.FP32, value=0.0)
            for j in pl.unroll(hist_rows):
                h_j = pl.tile.slice(hist_buf, [1, dk], [j, 0])
                wt_j = pl.tile.slice(w_t, [1, dk], [j, 0])
                conv_acc = pl.tile.add(conv_acc, pl.tile.mul(h_j, wt_j))
            wt_cur = pl.tile.slice(w_t, [1, dk], [hist_rows, 0])
            conv_acc = pl.tile.add(conv_acc, pl.tile.mul(x_cur, wt_cur))

            if hist_rows > 1:
                shifted_hist = pl.tile.slice(hist_buf, [hist_rows - 1, dk], [1, 0])
                conv_state = pl.store(shifted_hist, [0, c0], conv_state)
            conv_state = pl.store(x_cur, [hist_rows - 1, c0], conv_state)

            den = pl.tile.add(pl.tile.exp(pl.tile.neg(conv_acc)), 1.0)
            silu = pl.tile.mul(conv_acc, pl.tile.recip(den, high_precision=True))
            qkv_conv = pl.store(silu, [blk, 0], qkv_conv)

        # Stage 3: Q/K L2 Norm & Gates
        q_2d = qkv_conv[0:hg, 0:dk]
        k_2d = qkv_conv[hg : 2 * hg, 0:dk]
        a_log_2d = pl.reshape(a_log, [1, h])
        dt_bias_2d = pl.reshape(dt_bias, [1, h])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_comp_qk_norm"):
            qf = pl.load(q_2d, [0, 0], [hg_pad, dk_pad], valid_shape=[hg, dk], clamp=True)
            q_sq = pl.tile.mul(qf, qf)
            q_tmp = pl.tile.create([hg_pad, dk_pad], pl.FP32)
            q_sum = pl.tile.row_sum(q_sq, q_tmp)
            q_rsq_tmp = pl.tile.create([hg_pad, 1], pl.FP32)
            q_inv = pl.tile.rsqrt(pl.tile.adds(q_sum, eps), q_rsq_tmp, high_precision=True)
            q_norm_tile = pl.tile.mul(pl.tile.row_expand_mul(qf, q_inv), q_scale)
            q_norm = pl.store(q_norm_tile, [0, 0], q_norm)

            kf = pl.load(k_2d, [0, 0], [hg_pad, dk_pad], valid_shape=[hg, dk], clamp=True)
            k_sq = pl.tile.mul(kf, kf)
            k_tmp = pl.tile.create([hg_pad, dk_pad], pl.FP32)
            k_sum = pl.tile.row_sum(k_sq, k_tmp)
            k_rsq_tmp = pl.tile.create([hg_pad, 1], pl.FP32)
            k_inv = pl.tile.rsqrt(pl.tile.adds(k_sum, eps), k_rsq_tmp, high_precision=True)
            k_norm_tile = pl.tile.row_expand_mul(kf, k_inv)
            k_norm = pl.store(k_norm_tile, [0, 0], k_norm)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_comp_gates"):
            log_row = pl.tile.cast(
                pl.load(a_log_2d, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32
            )
            bias_row = pl.tile.cast(
                pl.load(dt_bias_2d, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32
            )
            decay_row = pl.tile.neg(pl.tile.exp(log_row))

            bf = pl.load(b_proj, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True)
            beta_tile = pl.tile.recip(pl.tile.add(pl.tile.exp(pl.tile.neg(bf)), 1.0), high_precision=True)
            beta = pl.store(beta_tile, [0, 0], beta)

            af = pl.load(a_proj, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True)
            shifted = pl.tile.add(af, bias_row)
            zero_h = pl.tile.full([1, h_pad], dtype=pl.FP32, value=0.0)
            soft = pl.tile.add(
                pl.tile.maximum(shifted, zero_h),
                pl.tile.log(
                    pl.tile.add(pl.tile.exp(pl.tile.neg(pl.tile.abs(shifted))), 1.0),
                    high_precision=True,
                ),
            )
            g_tile = pl.tile.mul(soft, decay_row)
            g = pl.store(g_tile, [0, 0], g)

        # Stage 4: Gated Delta Rule Recurrence -> o_buf (FP32)
        state_2d = pl.reshape(recurrent_state, [h * dk, dv])
        if dv == dk:
            v_2d = qkv_conv[2 * hg : qw // dk, 0:dk]
        else:
            v_slice = pl.reshape(qkv_conv[2 * hg : qw // dk, 0:dk], [1, vw])
        for work in pl.spmd(h * n_v_tiles, name_hint="gdn_comp_delta_rule"):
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
            o_buf[0:1, v_col_off : v_col_off + dv_tile] = o_tile

        # Stage 5: Gated RMSNorm (FP32 o, z -> BF16 y)
        for blk in pl.spmd(rms_blocks, name_hint="gdn_comp_gated_rmsnorm"):
            col0 = blk * rms_span
            w_row = pl.cast(pl.reshape(norm_weight[:], [1, dv]), target_type=pl.FP32)
            of = pl.reshape(o_buf[0:1, col0 : col0 + rms_span], [rms_h_tile, dv])
            rms_row = pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_dv), eps)
            inv_rms = pl.rsqrt(rms_row, high_precision=True)
            weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
            zf = pl.reshape(z_buf[0:1, col0 : col0 + rms_span], [rms_h_tile, dv])
            gate = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
            res = pl.cast(pl.mul(weighted, gate), target_type=pl.BF16, mode="rint")
            y_buf[0:1, col0 : col0 + rms_span] = pl.reshape(res, [1, rms_span])

        # Stage 6: Out Projection -> BF16 out
        for blk in pl.spmd(
            nb_out,
            name_hint="gdn_comp_out_proj",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_tile
            yv0 = pl.slice(y_buf, [_M_PAD, k_tile_out], [0, 0], valid_shape=[1, k_tile_out], clamp=True)
            wv0 = pl.slice(w_out, [n_tile, k_tile_out], [n0, 0], valid_shape=[n_tile, k_tile_out], clamp=True)
            acc_out = pl.matmul(yv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_out, stage=2):
                k0 = kb * k_tile_out
                yv = pl.slice(y_buf, [_M_PAD, k_tile_out], [0, k0], valid_shape=[1, k_tile_out], clamp=True)
                wv = pl.slice(
                    w_out, [n_tile, k_tile_out], [n0, k0], valid_shape=[n_tile, k_tile_out], clamp=True
                )
                acc_out = pl.matmul_acc(acc_out, yv, wv, b_trans=True)
            if norm_out == "bf16":
                res_out = pl.cast(acc_out, target_type=pl.BF16, mode="rint")
                out = pl.assemble(out, pl.set_validshape(res_out, 1, n_tile), [0, n0])
            else:
                out = pl.assemble(out, pl.set_validshape(acc_out, 1, n_tile), [0, n0])

        return conv_state, recurrent_state, out

    return gdn_decode_auto_jit


# ---------------------------------------------------------------------------
# Variant C: Single-program @pl.program Coarse Task DAG (9 coarse tasks)
# ---------------------------------------------------------------------------


def build_gdn_decode_coarse_dag_program(
    cfg: Qwen38GdnConfig,
    *,
    out_dtype: str = "bf16",
) -> object:
    """Build Variant C: single-launch `@pl.program` with 9 coarse InCore tasks (AUTO scope)."""
    _validate_composite_gdn_config(cfg)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(f"out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}")
    out_pl = ail_dtype_to_pypto(norm_out)

    hs = cfg.hidden_size
    qw = cfg.qkv_width
    vw = cfg.value_width
    kw = cfg.key_width
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    grp = cfg.head_groups
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim
    hist_rows = cfg.conv_state_rows
    eps = float(cfg.rms_norm_eps)
    q_scale = float(dk**-0.5)
    inv_dv = 1.0 / float(dv)

    k_tile = _select_k_tile(hs)
    k_tile_out = _select_k_tile(vw)
    h_pad = _ceil_align(h, 16)
    hg_pad = _ceil_align(hg, 8)
    dk_pad = _ceil_align(dk, 8)
    k_pad = _ceil_align(k_conv, 16)
    conv_tile = 512 if qw % 512 == 0 else 128
    conv_sub_tile = 128
    rms_h_tile = _select_rms_head_tile(h)
    rms_span = rms_h_tile * dv
    dk_sub = 32
    is_bf16_out = norm_out == "bf16"

    @pl.program
    class GdnCoarseDagProgram:
        """Single-launch T=1 GDN Decode, AUTO scope, 9 coarse tasks, standard [N, K] layout."""

        @pl.function(type=pl.FunctionType.InCore)
        def in_proj_qkv_coarse(
            self,
            x: pl.Tensor[[1, hs], pl.BF16],
            w_qkv: pl.Tensor[[qw, hs], pl.BF16],
            qkv: pl.Out[pl.Tensor[[1, qw], pl.FP32]],
        ) -> pl.Tensor[[1, qw], pl.FP32]:
            for c0 in pl.range(0, qw, _CUBE_TILE_N):
                xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
                wv0 = pl.slice(w_qkv, [_CUBE_TILE_N, k_tile], [c0, 0], valid_shape=[_CUBE_TILE_N, k_tile], clamp=True)
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for k0 in pl.pipeline(k_tile, hs, k_tile, stage=2):
                    xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                    wv = pl.slice(w_qkv, [_CUBE_TILE_N, k_tile], [c0, k0], valid_shape=[_CUBE_TILE_N, k_tile], clamp=True)
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                qkv = pl.assemble(qkv, pl.set_validshape(acc, 1, _CUBE_TILE_N), [0, c0])
            return qkv

        @pl.function(type=pl.FunctionType.InCore)
        def in_proj_z_coarse(
            self,
            x: pl.Tensor[[1, hs], pl.BF16],
            w_z: pl.Tensor[[vw, hs], pl.BF16],
            z_out: pl.Out[pl.Tensor[[1, vw], pl.FP32]],
        ) -> pl.Tensor[[1, vw], pl.FP32]:
            for c0 in pl.range(0, vw, _CUBE_TILE_N):
                xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
                wv0 = pl.slice(w_z, [_CUBE_TILE_N, k_tile], [c0, 0], valid_shape=[_CUBE_TILE_N, k_tile], clamp=True)
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for k0 in pl.pipeline(k_tile, hs, k_tile, stage=2):
                    xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                    wv = pl.slice(w_z, [_CUBE_TILE_N, k_tile], [c0, k0], valid_shape=[_CUBE_TILE_N, k_tile], clamp=True)
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                z_out = pl.assemble(z_out, pl.set_validshape(acc, 1, _CUBE_TILE_N), [0, c0])
            return z_out

        @pl.function(type=pl.FunctionType.InCore)
        def in_proj_h_coarse(
            self,
            x: pl.Tensor[[1, hs], pl.BF16],
            w_h: pl.Tensor[[h, hs], pl.BF16],
            out_h: pl.Out[pl.Tensor[[1, h], pl.FP32]],
        ) -> pl.Tensor[[1, h], pl.FP32]:
            xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
            wv0 = pl.slice(w_h, [h_pad, k_tile], [0, 0], valid_shape=[h, k_tile], clamp=True)
            acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for k0 in pl.pipeline(k_tile, hs, k_tile, stage=2):
                xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                wv = pl.slice(w_h, [h_pad, k_tile], [0, k0], valid_shape=[h, k_tile], clamp=True)
                acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
            out_h = pl.assemble(out_h, pl.set_validshape(acc, 1, h), [0, 0])
            return out_h

        @pl.function(type=pl.FunctionType.InCore)
        def short_conv_coarse(
            self,
            qkv: pl.Tensor[[1, qw], pl.FP32],
            w_2d: pl.Tensor[[qw, k_conv], pl.BF16],
            conv_state: pl.InOut[pl.Tensor[[hist_rows, qw], pl.FP32]],
            qkv_conv: pl.Out[pl.Tensor[[1, qw], pl.FP32]],
        ) -> tuple[pl.Tensor[[hist_rows, qw], pl.FP32], pl.Tensor[[1, qw], pl.FP32]]:
            for c0 in pl.range(0, qw, conv_sub_tile):
                w_f32 = pl.tile.cast(
                    pl.load(
                        w_2d,
                        [c0, 0],
                        [conv_sub_tile, k_pad],
                        valid_shape=[conv_sub_tile, k_conv],
                        clamp=True,
                    ),
                    pl.FP32,
                )
                w_t = pl.tile.transpose(w_f32, 0, 1)
                hist_buf = pl.load(conv_state, [0, c0], [hist_rows, conv_sub_tile])
                x0 = pl.load(qkv, [0, c0], [1, conv_sub_tile])
                acc = pl.tile.full([1, conv_sub_tile], dtype=pl.FP32, value=0.0)
                for j in pl.unroll(hist_rows):
                    h_j = pl.tile.slice(hist_buf, [1, conv_sub_tile], [j, 0])
                    wt_j = pl.tile.slice(w_t, [1, conv_sub_tile], [j, 0])
                    acc = pl.tile.add(acc, pl.tile.mul(h_j, wt_j))
                wt_cur = pl.tile.slice(w_t, [1, conv_sub_tile], [hist_rows, 0])
                acc = pl.tile.add(acc, pl.tile.mul(x0, wt_cur))
                if hist_rows > 1:
                    shifted_hist = pl.tile.slice(hist_buf, [hist_rows - 1, conv_sub_tile], [1, 0])
                    conv_state = pl.store(shifted_hist, [0, c0], conv_state)
                conv_state = pl.store(x0, [hist_rows - 1, c0], conv_state)
                silu = pl.tile.mul(
                    acc,
                    pl.tile.recip(pl.tile.add(pl.tile.exp(pl.tile.neg(acc)), 1.0), high_precision=True),
                )
                qkv_conv = pl.store(silu, [0, c0], qkv_conv)
            return conv_state, qkv_conv

        @pl.function(type=pl.FunctionType.InCore)
        def qk_norm_and_gates_coarse(
            self,
            qkv_conv: pl.Tensor[[1, qw], pl.FP32],
            a_proj: pl.Tensor[[1, h], pl.FP32],
            b_proj: pl.Tensor[[1, h], pl.FP32],
            a_log_2d: pl.Tensor[[1, h], pl.BF16],
            dt_bias_2d: pl.Tensor[[1, h], pl.BF16],
            q_out: pl.Out[pl.Tensor[[hg, dk], pl.FP32]],
            k_out: pl.Out[pl.Tensor[[hg, dk], pl.FP32]],
            beta_out: pl.Out[pl.Tensor[[1, h], pl.FP32]],
            decay_out: pl.Out[pl.Tensor[[1, h], pl.FP32]],
        ) -> tuple[
            pl.Tensor[[hg, dk], pl.FP32],
            pl.Tensor[[hg, dk], pl.FP32],
            pl.Tensor[[1, h], pl.FP32],
            pl.Tensor[[1, h], pl.FP32],
        ]:
            qt = pl.tile.reshape(pl.load(qkv_conv, [0, 0], [1, kw]), [hg, dk])
            kt = pl.tile.reshape(pl.load(qkv_conv, [0, kw], [1, kw]), [hg, dk])
            if hg == hg_pad and dk == dk_pad:
                tmp_qk: pl.Tile[[hg_pad, dk_pad], pl.FP32] = pl.tile.create([hg_pad, dk_pad], pl.FP32)
                tmp_qk_rsq: pl.Tile[[hg_pad, 1], pl.FP32] = pl.tile.create([hg_pad, 1], pl.FP32)
                q_ss = pl.add(pl.row_sum(pl.mul(qt, qt), tmp_qk), eps)
                k_ss = pl.add(pl.row_sum(pl.mul(kt, kt), tmp_qk), eps)
                q_inv = pl.tile.rsqrt(q_ss, tmp_qk_rsq, high_precision=True)
                k_inv = pl.tile.rsqrt(k_ss, tmp_qk_rsq, high_precision=True)
                q_norm = pl.mul(pl.row_expand_mul(qt, q_inv), q_scale)
                k_norm = pl.row_expand_mul(kt, k_inv)
                q_out = pl.store(q_norm, [0, 0], q_out)
                k_out = pl.store(k_norm, [0, 0], k_out)
            else:
                qf = qt
                tmp_qk_else: pl.Tile[[hg, dk], pl.FP32] = pl.tile.create([hg, dk], pl.FP32)
                tmp_qk_rsq: pl.Tile[[hg, 1], pl.FP32] = pl.tile.create([hg, 1], pl.FP32)
                q_inv = pl.tile.rsqrt(
                    pl.add(pl.row_sum(pl.mul(qf, qf), tmp_qk_else), eps),
                    tmp_qk_rsq,
                    high_precision=True,
                )
                q_out = pl.store(pl.mul(pl.row_expand_mul(qf, q_inv), q_scale), [0, 0], q_out)
                k_inv = pl.tile.rsqrt(
                    pl.add(pl.row_sum(pl.mul(kt, kt), tmp_qk_else), eps),
                    tmp_qk_rsq,
                    high_precision=True,
                )
                k_out = pl.store(pl.row_expand_mul(kt, k_inv), [0, 0], k_out)

            ap = pl.load(a_proj, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True)
            bp = pl.load(b_proj, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True)
            al = pl.cast(pl.load(a_log_2d, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32)
            db = pl.cast(pl.load(dt_bias_2d, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32)
            zero_h: pl.Tile[[1, h_pad], pl.FP32] = pl.tile.full([1, h_pad], pl.FP32, 0.0)
            beta = pl.recip(pl.add(pl.exp(pl.neg(bp)), 1.0), high_precision=True)
            u = pl.add(ap, db)
            sp = pl.add(
                pl.maximum(u, zero_h),
                pl.log(pl.add(pl.exp(pl.neg(pl.abs(u))), 1.0), high_precision=True),
            )
            g_val = pl.mul(pl.neg(pl.exp(al)), sp)
            decay = pl.exp(g_val)
            beta_out = pl.store(pl.set_validshape(beta, 1, h), [0, 0], beta_out)
            decay_out = pl.store(pl.set_validshape(decay, 1, h), [0, 0], decay_out)
            return q_out, k_out, beta_out, decay_out

        @pl.function(type=pl.FunctionType.InCore)
        def delta_rule_coarse(
            self,
            q_all: pl.Tensor[[hg, dk], pl.FP32],
            k_all: pl.Tensor[[hg, dk], pl.FP32],
            qkv_conv: pl.Tensor[[1, qw], pl.FP32],
            beta_all: pl.Tensor[[1, h], pl.FP32],
            decay_all: pl.Tensor[[1, h], pl.FP32],
            rec_state: pl.InOut[pl.Tensor[[h, dk, dv], pl.FP32]],
            o_all: pl.Out[pl.Tensor[[h, dv], pl.FP32]],
        ) -> tuple[pl.Tensor[[h, dk, dv], pl.FP32], pl.Tensor[[h, dv], pl.FP32]]:
            tmp_red: pl.Tile[[dv, dk_sub], pl.FP32] = pl.tile.create([dv, dk_sub], pl.FP32)
            ones_sub: pl.Tile[[dv, dk_sub], pl.FP32] = pl.tile.full([dv, dk_sub], pl.FP32, 1.0)
            ones_8_dv: pl.Tile[[8, dv], pl.FP32] = pl.tile.full([8, dv], pl.FP32, 0.125)
            tmp_dv_8: pl.Tile[[dv, 8], pl.FP32] = pl.tile.create([dv, 8], pl.FP32)

            for hh in pl.range(h):
                kh: pl.Scalar[pl.INDEX] = hh // grp
                vcol0: pl.Scalar[pl.INDEX] = 2 * kw + hh * dv
                v_vec = pl.load(qkv_conv, [0, vcol0], [1, dv])
                decay_val: pl.Scalar[pl.FP32] = pl.read(decay_all, [0, hh])
                beta_val: pl.Scalar[pl.FP32] = pl.read(beta_all, [0, hh])

                v_pred_acc: pl.Tile[[1, dv], pl.FP32] = pl.tile.full([1, dv], pl.FP32, 0.0)
                for dk0 in pl.range(0, dk, dk_sub):
                    k_sub = pl.load(k_all, [kh, dk0], [1, dk_sub])
                    s_sub = pl.tile.reshape(
                        pl.load(rec_state, [hh, dk0, 0], [1, dk_sub, dv]),
                        [dk_sub, dv],
                    )
                    s_sub_t = pl.transpose(pl.mul(s_sub, decay_val), 0, 1)
                    vp_col = pl.row_sum(pl.col_expand_mul(s_sub_t, k_sub), tmp_red)
                    v_pred_acc = pl.add(v_pred_acc, pl.tile.reshape(vp_col, [1, dv]))

                delta_row = pl.mul(pl.sub(v_vec, v_pred_acc), beta_val)
                delta_dv_8 = pl.transpose(pl.col_expand_mul(ones_8_dv, delta_row), 0, 1)
                delta_col = pl.row_sum(delta_dv_8, tmp_dv_8)

                o_acc: pl.Tile[[1, dv], pl.FP32] = pl.tile.full([1, dv], pl.FP32, 0.0)
                for dk0 in pl.range(0, dk, dk_sub):
                    k_sub = pl.load(k_all, [kh, dk0], [1, dk_sub])
                    q_sub = pl.load(q_all, [kh, dk0], [1, dk_sub])
                    s_sub = pl.mul(
                        pl.tile.reshape(
                            pl.load(rec_state, [hh, dk0, 0], [1, dk_sub, dv]),
                            [dk_sub, dv],
                        ),
                        decay_val,
                    )
                    upd_t = pl.row_expand_mul(pl.col_expand_mul(ones_sub, k_sub), delta_col)
                    s_new = pl.add(s_sub, pl.transpose(upd_t, 0, 1))
                    rec_state = pl.store(pl.tile.reshape(s_new, [1, dk_sub, dv]), [hh, dk0, 0], rec_state)
                    o_col = pl.row_sum(pl.col_expand_mul(pl.transpose(s_new, 0, 1), q_sub), tmp_red)
                    o_acc = pl.add(o_acc, pl.tile.reshape(o_col, [1, dv]))

                o_all = pl.store(o_acc, [hh, 0], o_all)
            return rec_state, o_all

        @pl.function(type=pl.FunctionType.InCore)
        def gated_rmsnorm_coarse(
            self,
            o_all: pl.Tensor[[h, dv], pl.FP32],
            z_all: pl.Tensor[[1, vw], pl.FP32],
            norm_w_2d: pl.Tensor[[1, dv], pl.BF16],
            y_out: pl.Out[pl.Tensor[[1, vw], pl.BF16]],
        ) -> pl.Tensor[[1, vw], pl.BF16]:
            wt = pl.cast(pl.load(norm_w_2d, [0, 0], [1, dv]), pl.FP32)
            tmp_o: pl.Tile[[rms_h_tile, dv], pl.FP32] = pl.tile.create([rms_h_tile, dv], pl.FP32)
            tmp_rsq: pl.Tile[[rms_h_tile, 1], pl.FP32] = pl.tile.create([rms_h_tile, 1], pl.FP32)
            for h0 in pl.range(0, h, rms_h_tile):
                col0: pl.Scalar[pl.INDEX] = h0 * dv
                ot = pl.load(o_all, [h0, 0], [rms_h_tile, dv])
                zt = pl.tile.reshape(pl.load(z_all, [0, col0], [1, rms_span]), [rms_h_tile, dv])
                var = pl.mul(pl.row_sum(pl.mul(ot, ot), tmp_o), inv_dv)
                inv_rms = pl.tile.rsqrt(pl.add(var, eps), tmp_rsq, high_precision=True)
                normed = pl.col_expand_mul(pl.row_expand_mul(ot, inv_rms), wt)
                silu_z = pl.mul(zt, pl.recip(pl.add(pl.exp(pl.neg(zt)), 1.0), high_precision=True))
                y_fp32 = pl.mul(normed, silu_z)
                y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
                y_out = pl.store(pl.tile.reshape(y_bf16, [1, rms_span]), [0, col0], y_out)
            return y_out

        @pl.function(type=pl.FunctionType.InCore)
        def out_proj_coarse(
            self,
            y_in: pl.Tensor[[1, vw], pl.BF16],
            w_out: pl.Tensor[[hs, vw], pl.BF16],
            out_t: pl.Out[pl.Tensor[[1, hs], out_pl]],
        ) -> pl.Tensor[[1, hs], out_pl]:
            for c0 in pl.range(0, hs, _CUBE_TILE_N):
                yv0 = pl.slice(y_in, [_M_PAD, k_tile_out], [0, 0], valid_shape=[1, k_tile_out], clamp=True)
                wv0 = pl.slice(
                    w_out, [_CUBE_TILE_N, k_tile_out], [c0, 0], valid_shape=[_CUBE_TILE_N, k_tile_out], clamp=True
                )
                acc = pl.matmul(yv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for k0 in pl.pipeline(k_tile_out, vw, k_tile_out, stage=2):
                    yv = pl.slice(y_in, [_M_PAD, k_tile_out], [0, k0], valid_shape=[1, k_tile_out], clamp=True)
                    wv = pl.slice(
                        w_out, [_CUBE_TILE_N, k_tile_out], [c0, k0], valid_shape=[_CUBE_TILE_N, k_tile_out], clamp=True
                    )
                    acc = pl.matmul_acc(acc, yv, wv, b_trans=True)
                if is_bf16_out:
                    out_tile = pl.cast(acc, pl.BF16, mode="rint")
                    out_t = pl.assemble(out_t, pl.set_validshape(out_tile, 1, _CUBE_TILE_N), [0, c0])
                else:
                    out_t = pl.assemble(out_t, pl.set_validshape(acc, 1, _CUBE_TILE_N), [0, c0])
            return out_t

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[1, hs], pl.BF16],
            w_qkv: pl.Tensor[[qw, hs], pl.BF16],
            w_z: pl.Tensor[[vw, hs], pl.BF16],
            w_a: pl.Tensor[[h, hs], pl.BF16],
            w_b: pl.Tensor[[h, hs], pl.BF16],
            conv1d_weight: pl.Tensor[[qw, 1, k_conv], pl.BF16],
            a_log: pl.Tensor[[h], pl.BF16],
            dt_bias: pl.Tensor[[h], pl.BF16],
            norm_weight: pl.Tensor[[dv], pl.BF16],
            w_out: pl.Tensor[[hs, vw], pl.BF16],
            conv_state: pl.InOut[pl.Tensor[[hist_rows, qw], pl.FP32]],
            rec_state: pl.InOut[pl.Tensor[[h, dk, dv], pl.FP32]],
            out_t: pl.Out[pl.Tensor[[1, hs], out_pl]],
        ) -> tuple[
            pl.Tensor[[hist_rows, qw], pl.FP32],
            pl.Tensor[[h, dk, dv], pl.FP32],
            pl.Tensor[[1, hs], out_pl],
        ]:
            qkv = pl.tensor.create([1, qw], pl.FP32)
            z_buf = pl.tensor.create([1, vw], pl.FP32)
            a_buf = pl.tensor.create([1, h], pl.FP32)
            b_buf = pl.tensor.create([1, h], pl.FP32)
            qkv_conv = pl.tensor.create([1, qw], pl.FP32)
            q_buf = pl.tensor.create([hg, dk], pl.FP32)
            k_buf = pl.tensor.create([hg, dk], pl.FP32)
            beta_buf = pl.tensor.create([1, h], pl.FP32)
            decay_buf = pl.tensor.create([1, h], pl.FP32)
            o_buf = pl.tensor.create([h, dv], pl.FP32)
            y_buf = pl.tensor.create([1, vw], pl.BF16)

            conv_w_2d = pl.reshape(conv1d_weight, [qw, k_conv])
            a_log_2d = pl.reshape(a_log, [1, h])
            dt_bias_2d = pl.reshape(dt_bias, [1, h])
            norm_w_2d = pl.reshape(norm_weight, [1, dv])

            qkv = self.in_proj_qkv_coarse(x, w_qkv, qkv)
            z_buf = self.in_proj_z_coarse(x, w_z, z_buf)
            a_buf = self.in_proj_h_coarse(x, w_a, a_buf)
            b_buf = self.in_proj_h_coarse(x, w_b, b_buf)
            conv_state, qkv_conv = self.short_conv_coarse(qkv, conv_w_2d, conv_state, qkv_conv)
            q_buf, k_buf, beta_buf, decay_buf = self.qk_norm_and_gates_coarse(
                qkv_conv, a_buf, b_buf, a_log_2d, dt_bias_2d, q_buf, k_buf, beta_buf, decay_buf
            )
            rec_state, o_buf = self.delta_rule_coarse(
                q_buf, k_buf, qkv_conv, beta_buf, decay_buf, rec_state, o_buf
            )
            y_buf = self.gated_rmsnorm_coarse(o_buf, z_buf, norm_w_2d, y_buf)
            out_t = self.out_proj_coarse(y_buf, w_out, out_t)
            return conv_state, rec_state, out_t

    return GdnCoarseDagProgram


# ---------------------------------------------------------------------------
# Variant D: Single-program @pl.program Fine Manual Task DAG
# (`pl.manual_scope()` + `pl.submit(..., deps=...)`, TILE_N=512, 48 head tasks)
# ---------------------------------------------------------------------------


def build_gdn_decode_fine_manual_dag_program(
    cfg: Qwen38GdnConfig,
    *,
    out_dtype: str = "bf16",
) -> object:
    """Build Variant D: single-launch `@pl.program` fine manual Task DAG (`pl.manual_scope`)."""
    _validate_composite_gdn_config(cfg)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(f"out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}")
    out_pl = ail_dtype_to_pypto(norm_out)

    hs = cfg.hidden_size
    qw = cfg.qkv_width
    vw = cfg.value_width
    kw = cfg.key_width
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    grp = cfg.head_groups
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim
    hist_rows = cfg.conv_state_rows
    if hist_rows != 3:
        raise UnsupportedShapeError(
            f"Fine manual DAG requires linear_conv_kernel_dim == 4 (hist_rows == 3), got {k_conv}"
        )
    eps = float(cfg.rms_norm_eps)
    q_scale = float(dk**-0.5)
    inv_dv = 1.0 / float(dv)

    tile_n = _select_fine_tile_n(cfg)
    tile_c_conv = tile_n
    conv_sub_tile = 128
    tile_n_out = tile_n
    k_tile = _select_k_tile(hs)
    k_tile_out = _select_k_tile(vw)
    h_pad = _ceil_align(h, 16)
    k_pad = _ceil_align(k_conv, 16)

    qk_head_tile = _select_qk_head_tile(hg)
    qk_span = qk_head_tile * dk
    qk_blocks = hg // qk_head_tile
    qk_conv_fanin = qk_span // tile_c_conv  # 2 for 27B (1024 // 512)

    rms_head_tile = _select_rms_head_tile(h)
    rms_span = rms_head_tile * dv
    rms_blocks = h // rms_head_tile  # 3 for 27B (48 // 16)
    rms_z_fanin = rms_span // tile_n  # 4 for 27B (2048 // 512)
    dk_sub = 32
    is_bf16_out = norm_out == "bf16"

    @pl.program
    class GdnFineManualDagProgram:
        """Single-launch T=1 GDN Decode, `pl.manual_scope()`, tiled `TILE_N=512`, 48 head tasks."""

        @pl.function(type=pl.FunctionType.InCore)
        def in_proj_qkv_tile(
            self,
            x: pl.Tensor[[1, hs], pl.BF16],
            w_qkv_slice: pl.Tensor[[tile_n, hs], pl.BF16],
            qkv_tile: pl.Out[pl.Tensor[[1, tile_n], pl.FP32]],
        ) -> pl.Tensor[[1, tile_n], pl.FP32]:
            for c_sub in pl.range(0, tile_n, _CUBE_TILE_N):
                xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
                wv0 = pl.slice(
                    w_qkv_slice, [_CUBE_TILE_N, k_tile], [c_sub, 0], valid_shape=[_CUBE_TILE_N, k_tile], clamp=True
                )
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for k0 in pl.pipeline(k_tile, hs, k_tile, stage=2):
                    xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                    wv = pl.slice(
                        w_qkv_slice, [_CUBE_TILE_N, k_tile], [c_sub, k0], valid_shape=[_CUBE_TILE_N, k_tile], clamp=True
                    )
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                qkv_tile = pl.assemble(qkv_tile, pl.set_validshape(acc, 1, _CUBE_TILE_N), [0, c_sub])
            return qkv_tile

        @pl.function(type=pl.FunctionType.InCore)
        def in_proj_z_tile(
            self,
            x: pl.Tensor[[1, hs], pl.BF16],
            w_z_slice: pl.Tensor[[tile_n, hs], pl.BF16],
            z_tile: pl.Out[pl.Tensor[[1, tile_n], pl.FP32]],
        ) -> pl.Tensor[[1, tile_n], pl.FP32]:
            for c_sub in pl.range(0, tile_n, _CUBE_TILE_N):
                xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
                wv0 = pl.slice(
                    w_z_slice, [_CUBE_TILE_N, k_tile], [c_sub, 0], valid_shape=[_CUBE_TILE_N, k_tile], clamp=True
                )
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for k0 in pl.pipeline(k_tile, hs, k_tile, stage=2):
                    xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                    wv = pl.slice(
                        w_z_slice, [_CUBE_TILE_N, k_tile], [c_sub, k0], valid_shape=[_CUBE_TILE_N, k_tile], clamp=True
                    )
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                z_tile = pl.assemble(z_tile, pl.set_validshape(acc, 1, _CUBE_TILE_N), [0, c_sub])
            return z_tile

        @pl.function(type=pl.FunctionType.InCore)
        def in_proj_h_coarse(
            self,
            x: pl.Tensor[[1, hs], pl.BF16],
            w_h: pl.Tensor[[h, hs], pl.BF16],
            out_h: pl.Out[pl.Tensor[[1, h], pl.FP32]],
        ) -> pl.Tensor[[1, h], pl.FP32]:
            xv0 = pl.slice(x, [_M_PAD, k_tile], [0, 0], valid_shape=[1, k_tile], clamp=True)
            wv0 = pl.slice(w_h, [h_pad, k_tile], [0, 0], valid_shape=[h, k_tile], clamp=True)
            acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for k0 in pl.pipeline(k_tile, hs, k_tile, stage=2):
                xv = pl.slice(x, [_M_PAD, k_tile], [0, k0], valid_shape=[1, k_tile], clamp=True)
                wv = pl.slice(w_h, [h_pad, k_tile], [0, k0], valid_shape=[h, k_tile], clamp=True)
                acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
            out_h = pl.assemble(out_h, pl.set_validshape(acc, 1, h), [0, 0])
            return out_h

        @pl.function(type=pl.FunctionType.InCore)
        def short_conv_tile(
            self,
            qkv_tile: pl.Tensor[[1, tile_c_conv], pl.FP32],
            w_2d: pl.Tensor[[qw, k_conv], pl.BF16],
            cs_r0: pl.InOut[pl.Tensor[[1, tile_c_conv], pl.FP32]],
            cs_r1: pl.InOut[pl.Tensor[[1, tile_c_conv], pl.FP32]],
            cs_r2: pl.InOut[pl.Tensor[[1, tile_c_conv], pl.FP32]],
            qkv_conv_tile: pl.Out[pl.Tensor[[1, tile_c_conv], pl.FP32]],
            c0_base: pl.Scalar[pl.INDEX],
        ) -> tuple[
            pl.Tensor[[1, tile_c_conv], pl.FP32],
            pl.Tensor[[1, tile_c_conv], pl.FP32],
            pl.Tensor[[1, tile_c_conv], pl.FP32],
            pl.Tensor[[1, tile_c_conv], pl.FP32],
        ]:
            for sub in pl.range(0, tile_c_conv, conv_sub_tile):
                c0: pl.Scalar[pl.INDEX] = c0_base + sub
                w_f32 = pl.tile.cast(
                    pl.load(
                        w_2d,
                        [c0, 0],
                        [conv_sub_tile, k_pad],
                        valid_shape=[conv_sub_tile, k_conv],
                        clamp=True,
                    ),
                    pl.FP32,
                )
                w_t = pl.tile.transpose(w_f32, 0, 1)
                s0 = pl.load(cs_r0, [0, sub], [1, conv_sub_tile])
                s1 = pl.load(cs_r1, [0, sub], [1, conv_sub_tile])
                s2 = pl.load(cs_r2, [0, sub], [1, conv_sub_tile])
                x0 = pl.load(qkv_tile, [0, sub], [1, conv_sub_tile])
                w0 = pl.tile.slice(w_t, [1, conv_sub_tile], [0, 0])
                w1 = pl.tile.slice(w_t, [1, conv_sub_tile], [1, 0])
                w2 = pl.tile.slice(w_t, [1, conv_sub_tile], [2, 0])
                w3 = pl.tile.slice(w_t, [1, conv_sub_tile], [3, 0])
                acc = pl.add(
                    pl.add(pl.mul(s0, w0), pl.mul(s1, w1)),
                    pl.add(pl.mul(s2, w2), pl.mul(x0, w3)),
                )
                silu = pl.mul(
                    acc,
                    pl.recip(pl.add(pl.exp(pl.neg(acc)), 1.0), high_precision=True),
                )
                qkv_conv_tile = pl.store(silu, [0, sub], qkv_conv_tile)
                cs_r0 = pl.store(s1, [0, sub], cs_r0)
                cs_r1 = pl.store(s2, [0, sub], cs_r1)
                cs_r2 = pl.store(x0, [0, sub], cs_r2)
            return cs_r0, cs_r1, cs_r2, qkv_conv_tile

        @pl.function(type=pl.FunctionType.InCore)
        def qk_norm_tile(
            self,
            q_src: pl.Tensor[[1, qk_span], pl.FP32],
            k_src: pl.Tensor[[1, qk_span], pl.FP32],
            q_tile: pl.Out[pl.Tensor[[qk_head_tile, dk], pl.FP32]],
            k_tile: pl.Out[pl.Tensor[[qk_head_tile, dk], pl.FP32]],
        ) -> tuple[pl.Tensor[[qk_head_tile, dk], pl.FP32], pl.Tensor[[qk_head_tile, dk], pl.FP32]]:
            qt = pl.tile.reshape(pl.load(q_src, [0, 0], [1, qk_span]), [qk_head_tile, dk])
            kt = pl.tile.reshape(pl.load(k_src, [0, 0], [1, qk_span]), [qk_head_tile, dk])
            tmp_qk: pl.Tile[[qk_head_tile, dk], pl.FP32] = pl.tile.create([qk_head_tile, dk], pl.FP32)
            tmp_qk_rsq: pl.Tile[[qk_head_tile, 1], pl.FP32] = pl.tile.create([qk_head_tile, 1], pl.FP32)
            q_ss = pl.add(pl.row_sum(pl.mul(qt, qt), tmp_qk), eps)
            k_ss = pl.add(pl.row_sum(pl.mul(kt, kt), tmp_qk), eps)
            q_norm = pl.mul(pl.row_expand_mul(qt, pl.tile.rsqrt(q_ss, tmp_qk_rsq, high_precision=True)), q_scale)
            k_norm = pl.row_expand_mul(kt, pl.tile.rsqrt(k_ss, tmp_qk_rsq, high_precision=True))
            q_tile = pl.store(q_norm, [0, 0], q_tile)
            k_tile = pl.store(k_norm, [0, 0], k_tile)
            return q_tile, k_tile

        @pl.function(type=pl.FunctionType.InCore)
        def gates_task(
            self,
            a_proj: pl.Tensor[[1, h], pl.FP32],
            b_proj: pl.Tensor[[1, h], pl.FP32],
            a_log_2d: pl.Tensor[[1, h], pl.BF16],
            dt_bias_2d: pl.Tensor[[1, h], pl.BF16],
            beta_out: pl.Out[pl.Tensor[[1, h], pl.FP32]],
            decay_out: pl.Out[pl.Tensor[[1, h], pl.FP32]],
        ) -> tuple[pl.Tensor[[1, h], pl.FP32], pl.Tensor[[1, h], pl.FP32]]:
            ap = pl.load(a_proj, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True)
            bp = pl.load(b_proj, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True)
            al = pl.cast(pl.load(a_log_2d, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32)
            db = pl.cast(pl.load(dt_bias_2d, [0, 0], [1, h_pad], valid_shape=[1, h], clamp=True), pl.FP32)
            zero_h: pl.Tile[[1, h_pad], pl.FP32] = pl.tile.full([1, h_pad], pl.FP32, 0.0)
            beta = pl.recip(pl.add(pl.exp(pl.neg(bp)), 1.0), high_precision=True)
            u = pl.add(ap, db)
            sp = pl.add(
                pl.maximum(u, zero_h),
                pl.log(pl.add(pl.exp(pl.neg(pl.abs(u))), 1.0), high_precision=True),
            )
            g_val = pl.mul(pl.neg(pl.exp(al)), sp)
            decay = pl.exp(g_val)
            beta_out = pl.store(pl.set_validshape(beta, 1, h), [0, 0], beta_out)
            decay_out = pl.store(pl.set_validshape(decay, 1, h), [0, 0], decay_out)
            return beta_out, decay_out

        @pl.function(type=pl.FunctionType.InCore)
        def delta_rule_head_tile(
            self,
            q_row_t: pl.Tensor[[1, dk], pl.FP32],
            k_row_t: pl.Tensor[[1, dk], pl.FP32],
            v_row_t: pl.Tensor[[1, dv], pl.FP32],
            beta_all: pl.Tensor[[1, h], pl.FP32],
            decay_all: pl.Tensor[[1, h], pl.FP32],
            rec_head_state: pl.InOut[pl.Tensor[[1, dk, dv], pl.FP32]],
            o_head_tile: pl.Out[pl.Tensor[[1, dv], pl.FP32]],
            hh: pl.Scalar[pl.INDEX],
        ) -> tuple[pl.Tensor[[1, dk, dv], pl.FP32], pl.Tensor[[1, dv], pl.FP32]]:
            v_vec = pl.load(v_row_t, [0, 0], [1, dv])
            decay_val: pl.Scalar[pl.FP32] = pl.read(decay_all, [0, hh])
            beta_val: pl.Scalar[pl.FP32] = pl.read(beta_all, [0, hh])

            tmp_red: pl.Tile[[dv, dk_sub], pl.FP32] = pl.tile.create([dv, dk_sub], pl.FP32)
            v_pred_acc: pl.Tile[[1, dv], pl.FP32] = pl.tile.full([1, dv], pl.FP32, 0.0)
            for dk0 in pl.range(0, dk, dk_sub):
                k_sub = pl.load(k_row_t, [0, dk0], [1, dk_sub])
                s_sub = pl.tile.reshape(
                    pl.load(rec_head_state, [0, dk0, 0], [1, dk_sub, dv]),
                    [dk_sub, dv],
                )
                s_sub_t = pl.transpose(pl.mul(s_sub, decay_val), 0, 1)
                vp_col = pl.row_sum(pl.col_expand_mul(s_sub_t, k_sub), tmp_red)
                v_pred_acc = pl.add(v_pred_acc, pl.tile.reshape(vp_col, [1, dv]))

            delta_row = pl.mul(pl.sub(v_vec, v_pred_acc), beta_val)
            ones_8_dv: pl.Tile[[8, dv], pl.FP32] = pl.tile.full([8, dv], pl.FP32, 0.125)
            tmp_dv_8: pl.Tile[[dv, 8], pl.FP32] = pl.tile.create([dv, 8], pl.FP32)
            delta_col = pl.row_sum(pl.transpose(pl.col_expand_mul(ones_8_dv, delta_row), 0, 1), tmp_dv_8)

            ones_sub: pl.Tile[[dv, dk_sub], pl.FP32] = pl.tile.full([dv, dk_sub], pl.FP32, 1.0)
            o_acc: pl.Tile[[1, dv], pl.FP32] = pl.tile.full([1, dv], pl.FP32, 0.0)
            for dk0 in pl.range(0, dk, dk_sub):
                k_sub = pl.load(k_row_t, [0, dk0], [1, dk_sub])
                q_sub = pl.load(q_row_t, [0, dk0], [1, dk_sub])
                s_sub = pl.mul(
                    pl.tile.reshape(
                        pl.load(rec_head_state, [0, dk0, 0], [1, dk_sub, dv]),
                        [dk_sub, dv],
                    ),
                    decay_val,
                )
                upd_t = pl.row_expand_mul(pl.col_expand_mul(ones_sub, k_sub), delta_col)
                s_new = pl.add(s_sub, pl.transpose(upd_t, 0, 1))
                rec_head_state = pl.store(
                    pl.tile.reshape(s_new, [1, dk_sub, dv]),
                    [0, dk0, 0],
                    rec_head_state,
                )
                o_col = pl.row_sum(pl.col_expand_mul(pl.transpose(s_new, 0, 1), q_sub), tmp_red)
                o_acc = pl.add(o_acc, pl.tile.reshape(o_col, [1, dv]))

            o_head_tile = pl.store(o_acc, [0, 0], o_head_tile)
            return rec_head_state, o_head_tile

        @pl.function(type=pl.FunctionType.InCore)
        def gated_rmsnorm_tile(
            self,
            o_tile: pl.Tensor[[rms_head_tile, dv], pl.FP32],
            z_tile: pl.Tensor[[1, rms_span], pl.FP32],
            norm_w_2d: pl.Tensor[[1, dv], pl.BF16],
            y_tile: pl.Out[pl.Tensor[[1, rms_span], pl.BF16]],
        ) -> pl.Tensor[[1, rms_span], pl.BF16]:
            wt = pl.cast(pl.load(norm_w_2d, [0, 0], [1, dv]), pl.FP32)
            tmp_o: pl.Tile[[rms_head_tile, dv], pl.FP32] = pl.tile.create([rms_head_tile, dv], pl.FP32)
            tmp_rms_rsq: pl.Tile[[rms_head_tile, 1], pl.FP32] = pl.tile.create([rms_head_tile, 1], pl.FP32)
            ot = pl.load(o_tile, [0, 0], [rms_head_tile, dv])
            zt = pl.tile.reshape(pl.load(z_tile, [0, 0], [1, rms_span]), [rms_head_tile, dv])
            var = pl.mul(pl.row_sum(pl.mul(ot, ot), tmp_o), inv_dv)
            inv_rms = pl.tile.rsqrt(pl.add(var, eps), tmp_rms_rsq, high_precision=True)
            normed = pl.col_expand_mul(pl.row_expand_mul(ot, inv_rms), wt)
            silu_z = pl.mul(zt, pl.recip(pl.add(pl.exp(pl.neg(zt)), 1.0), high_precision=True))
            y_fp32 = pl.mul(normed, silu_z)
            y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
            y_tile = pl.store(pl.tile.reshape(y_bf16, [1, rms_span]), [0, 0], y_tile)
            return y_tile

        @pl.function(type=pl.FunctionType.InCore)
        def out_proj_tile(
            self,
            y_in: pl.Tensor[[1, vw], pl.BF16],
            w_out_slice: pl.Tensor[[tile_n_out, vw], pl.BF16],
            out_tile: pl.Out[pl.Tensor[[1, tile_n_out], out_pl]],
        ) -> pl.Tensor[[1, tile_n_out], out_pl]:
            for c_sub in pl.range(0, tile_n_out, _CUBE_TILE_N):
                yv0 = pl.slice(y_in, [_M_PAD, k_tile_out], [0, 0], valid_shape=[1, k_tile_out], clamp=True)
                wv0 = pl.slice(
                    w_out_slice,
                    [_CUBE_TILE_N, k_tile_out],
                    [c_sub, 0],
                    valid_shape=[_CUBE_TILE_N, k_tile_out],
                    clamp=True,
                )
                acc = pl.matmul(yv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for k0 in pl.pipeline(k_tile_out, vw, k_tile_out, stage=2):
                    yv = pl.slice(y_in, [_M_PAD, k_tile_out], [0, k0], valid_shape=[1, k_tile_out], clamp=True)
                    wv = pl.slice(
                        w_out_slice,
                        [_CUBE_TILE_N, k_tile_out],
                        [c_sub, k0],
                        valid_shape=[_CUBE_TILE_N, k_tile_out],
                        clamp=True,
                    )
                    acc = pl.matmul_acc(acc, yv, wv, b_trans=True)
                if is_bf16_out:
                    res = pl.cast(acc, pl.BF16, mode="rint")
                    out_tile = pl.assemble(out_tile, pl.set_validshape(res, 1, _CUBE_TILE_N), [0, c_sub])
                else:
                    out_tile = pl.assemble(out_tile, pl.set_validshape(acc, 1, _CUBE_TILE_N), [0, c_sub])
            return out_tile

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[1, hs], pl.BF16],
            w_qkv: pl.Tensor[[qw, hs], pl.BF16],
            w_z: pl.Tensor[[vw, hs], pl.BF16],
            w_a: pl.Tensor[[h, hs], pl.BF16],
            w_b: pl.Tensor[[h, hs], pl.BF16],
            conv1d_weight: pl.Tensor[[qw, 1, k_conv], pl.BF16],
            a_log: pl.Tensor[[h], pl.BF16],
            dt_bias: pl.Tensor[[h], pl.BF16],
            norm_weight: pl.Tensor[[dv], pl.BF16],
            w_out: pl.Tensor[[hs, vw], pl.BF16],
            conv_state: pl.InOut[pl.Tensor[[hist_rows, qw], pl.FP32]],
            rec_state: pl.InOut[pl.Tensor[[h, dk, dv], pl.FP32]],
            out_t: pl.Out[pl.Tensor[[1, hs], out_pl]],
        ) -> tuple[
            pl.Tensor[[hist_rows, qw], pl.FP32],
            pl.Tensor[[h, dk, dv], pl.FP32],
            pl.Tensor[[1, hs], out_pl],
        ]:
            qkv = pl.tensor.create([1, qw], pl.FP32)
            z_buf = pl.tensor.create([1, vw], pl.FP32)
            a_buf = pl.tensor.create([1, h], pl.FP32)
            b_buf = pl.tensor.create([1, h], pl.FP32)
            qkv_conv = pl.tensor.create([1, qw], pl.FP32)
            q_buf = pl.tensor.create([hg, dk], pl.FP32)
            k_buf = pl.tensor.create([hg, dk], pl.FP32)
            beta_buf = pl.tensor.create([1, h], pl.FP32)
            decay_buf = pl.tensor.create([1, h], pl.FP32)
            o_buf = pl.tensor.create([h, dv], pl.FP32)
            y_buf = pl.tensor.create([1, vw], pl.BF16)

            conv_w_2d = pl.reshape(conv1d_weight, [qw, k_conv])
            a_log_2d = pl.reshape(a_log, [1, h])
            dt_bias_2d = pl.reshape(dt_bias, [1, h])
            norm_w_2d = pl.reshape(norm_weight, [1, dv])

            with pl.manual_scope():
                qkv_tids = pl.array.create(qw // tile_n, pl.TASK_ID)
                for ti in pl.parallel(qw // tile_n):
                    c0: pl.Scalar[pl.INDEX] = ti * tile_n
                    wq_sl = pl.tensor.slice(w_qkv, [tile_n, hs], [c0, 0])
                    qkv_view = pl.tensor.slice(qkv, [1, tile_n], [0, c0])
                    qkv_res, tid = pl.submit(self.in_proj_qkv_tile, x, wq_sl, qkv_view)
                    qkv = pl.tensor.assemble(qkv, qkv_res, [0, c0])
                    qkv_tids = pl.array.update_element(qkv_tids, ti, tid)

                z_tids = pl.array.create(vw // tile_n, pl.TASK_ID)
                for zi in pl.parallel(vw // tile_n):
                    c0: pl.Scalar[pl.INDEX] = zi * tile_n
                    wz_sl = pl.tensor.slice(w_z, [tile_n, hs], [c0, 0])
                    z_view = pl.tensor.slice(z_buf, [1, tile_n], [0, c0])
                    z_res, tid = pl.submit(self.in_proj_z_tile, x, wz_sl, z_view)
                    z_buf = pl.tensor.assemble(z_buf, z_res, [0, c0])
                    z_tids = pl.array.update_element(z_tids, zi, tid)

                a_buf, a_tid = pl.submit(self.in_proj_h_coarse, x, w_a, a_buf)
                b_buf, b_tid = pl.submit(self.in_proj_h_coarse, x, w_b, b_buf)

                conv_tids = pl.array.create(qw // tile_c_conv, pl.TASK_ID)
                for ci in pl.parallel(qw // tile_c_conv):
                    c0: pl.Scalar[pl.INDEX] = ci * tile_c_conv
                    qkv_view = pl.tensor.slice(qkv, [1, tile_c_conv], [0, c0])
                    cs_r0 = pl.tensor.slice(conv_state, [1, tile_c_conv], [0, c0])
                    cs_r1 = pl.tensor.slice(conv_state, [1, tile_c_conv], [1, c0])
                    cs_r2 = pl.tensor.slice(conv_state, [1, tile_c_conv], [2, c0])
                    conv_view = pl.tensor.slice(qkv_conv, [1, tile_c_conv], [0, c0])
                    (cs0_upd, cs1_upd, cs2_upd, conv_res), tid = pl.submit(
                        self.short_conv_tile,
                        qkv_view,
                        conv_w_2d,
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

                qk_tids = pl.array.create(qk_blocks, pl.TASK_ID)
                for qki in pl.parallel(qk_blocks):
                    h0: pl.Scalar[pl.INDEX] = qki * qk_head_tile
                    q_c0: pl.Scalar[pl.INDEX] = h0 * dk
                    k_c0: pl.Scalar[pl.INDEX] = kw + h0 * dk
                    q_src = pl.tensor.slice(qkv_conv, [1, qk_span], [0, q_c0])
                    k_src = pl.tensor.slice(qkv_conv, [1, qk_span], [0, k_c0])
                    q_dst = pl.tensor.slice(q_buf, [qk_head_tile, dk], [h0, 0])
                    k_dst = pl.tensor.slice(k_buf, [qk_head_tile, dk], [h0, 0])
                    qc0: pl.Scalar[pl.INDEX] = q_c0 // tile_c_conv
                    kc0: pl.Scalar[pl.INDEX] = k_c0 // tile_c_conv
                    if qk_conv_fanin == 2:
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
                    else:
                        (qt_res, kt_res), tid = pl.submit(
                            self.qk_norm_tile,
                            q_src,
                            k_src,
                            q_dst,
                            k_dst,
                            deps=[
                                pl.array.get_element(conv_tids, qc0),
                                pl.array.get_element(conv_tids, kc0),
                            ],
                        )
                    q_buf = pl.tensor.assemble(q_buf, qt_res, [h0, 0])
                    k_buf = pl.tensor.assemble(k_buf, kt_res, [h0, 0])
                    qk_tids = pl.array.update_element(qk_tids, qki, tid)

                (beta_buf, decay_buf), gates_tid = pl.submit(
                    self.gates_task,
                    a_buf,
                    b_buf,
                    a_log_2d,
                    dt_bias_2d,
                    beta_buf,
                    decay_buf,
                    deps=[a_tid, b_tid],
                )

                delta_tids = pl.array.create(h, pl.TASK_ID)
                for hh in pl.parallel(h):
                    kh: pl.Scalar[pl.INDEX] = hh // grp
                    qk_idx: pl.Scalar[pl.INDEX] = kh // qk_head_tile
                    vc0: pl.Scalar[pl.INDEX] = 2 * kw + hh * dv
                    vc_idx: pl.Scalar[pl.INDEX] = vc0 // tile_c_conv
                    q_row = pl.tensor.slice(q_buf, [1, dk], [kh, 0])
                    k_row = pl.tensor.slice(k_buf, [1, dk], [kh, 0])
                    v_row = pl.tensor.slice(qkv_conv, [1, dv], [0, vc0])
                    rec_view = pl.tensor.slice(rec_state, [1, dk, dv], [hh, 0, 0])
                    o_view = pl.tensor.slice(o_buf, [1, dv], [hh, 0])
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
                    rec_state = pl.tensor.assemble(rec_state, rec_upd, [hh, 0, 0])
                    o_buf = pl.tensor.assemble(o_buf, o_res, [hh, 0])
                    delta_tids = pl.array.update_element(delta_tids, hh, tid)

                rms_tids = pl.array.create(rms_blocks, pl.TASK_ID)
                for ri in pl.parallel(rms_blocks):
                    h0: pl.Scalar[pl.INDEX] = ri * rms_head_tile
                    o_rms_view = pl.tensor.slice(o_buf, [rms_head_tile, dv], [h0, 0])
                    z_rms_view = pl.tensor.slice(z_buf, [1, rms_span], [0, h0 * dv])
                    y_rms_view = pl.tensor.slice(y_buf, [1, rms_span], [0, h0 * dv])
                    z_idx: pl.Scalar[pl.INDEX] = (h0 * dv) // tile_n
                    if rms_z_fanin == 4 and rms_head_tile == 16:
                        y_res, tid = pl.submit(
                            self.gated_rmsnorm_tile,
                            o_rms_view,
                            z_rms_view,
                            norm_w_2d,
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
                    else:
                        y_res, tid = pl.submit(
                            self.gated_rmsnorm_tile,
                            o_rms_view,
                            z_rms_view,
                            norm_w_2d,
                            y_rms_view,
                            deps=[
                                pl.array.get_element(z_tids, z_idx),
                                pl.array.get_element(delta_tids, h0),
                            ],
                        )
                    y_buf = pl.tensor.assemble(y_buf, y_res, [0, h0 * dv])
                    rms_tids = pl.array.update_element(rms_tids, ri, tid)

                for oi in pl.parallel(hs // tile_n_out):
                    c0: pl.Scalar[pl.INDEX] = oi * tile_n_out
                    wo_sl = pl.tensor.slice(w_out, [tile_n_out, vw], [c0, 0])
                    out_view = pl.tensor.slice(out_t, [1, tile_n_out], [0, c0])
                    if rms_blocks == 3:
                        out_res, _out_tid = pl.submit(
                            self.out_proj_tile,
                            y_buf,
                            wo_sl,
                            out_view,
                            deps=[
                                pl.array.get_element(rms_tids, 0),
                                pl.array.get_element(rms_tids, 1),
                                pl.array.get_element(rms_tids, 2),
                            ],
                        )
                    else:
                        out_res, _out_tid = pl.submit(
                            self.out_proj_tile,
                            y_buf,
                            wo_sl,
                            out_view,
                            deps=[pl.array.get_element(rms_tids, 0)],
                        )
                    out_t = pl.tensor.assemble(out_t, out_res, [0, c0])

            return conv_state, rec_state, out_t

    return GdnFineManualDagProgram


# ---------------------------------------------------------------------------
# GDN Chunk Prefill (T_chunk = 64) Composite Program (1 host launch + valid_t)
# ---------------------------------------------------------------------------


def build_gdn_prefill_chunk_composite_program(
    cfg: Qwen38GdnConfig,
    chunk_tokens: int = DEFAULT_GDN_PREFILL_CHUNK_TOKENS,
    *,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build single-launch composite GDN Chunk Prefill (`T_chunk=64`) with runtime `valid_t`.

    Accepts fixed physical `[64, ...]` buffers and scalar `valid_t` (`1 <= valid_t <= 64`):
      - `conv_state` updated from `qkv_pad[valid_t : valid_t + K - 1, :]` (zero tail leakage);
      - `q, k, v, beta, g` explicitly zeroed for `[valid_t : 128)` so `delta_rule` is
        an exact identity transform on `recurrent_state` across padded tokens.
    """
    _validate_composite_gdn_config(cfg)
    _validate_positive_int("chunk_tokens", chunk_tokens)
    if chunk_tokens != DEFAULT_GDN_PREFILL_CHUNK_TOKENS:
        raise UnsupportedShapeError(
            f"Composite GDN prefill requires chunk_tokens=64, got {chunk_tokens}"
        )
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(f"out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}")
    out_pl = ail_dtype_to_pypto(norm_out)
    is_bf16_out = norm_out == "bf16"

    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    grp = cfg.head_groups
    hs = cfg.hidden_size
    key_width = cfg.key_width
    val_width = cfg.value_width
    qkv_width = cfg.qkv_width
    k_conv = cfg.linear_conv_kernel_dim
    hist_rows = cfg.conv_state_rows
    a_width = h * _PREFILL_CHUNK_TILE
    eps = float(cfg.rms_norm_eps)
    q_scale = float(dk**-0.5)
    inv_dv = 1.0 / float(dv)

    t_pad = _PREFILL_CHUNK_TILE  # 128
    nchunk = 1
    state_tile = dk // _AIV_LANES
    tok_tile = 16
    ch_tile = math.gcd(256, math.gcd(key_width, val_width))
    conv_state_tile = math.gcd(2048, qkv_width)
    k_align = _ceil_align(k_conv, 16)
    n_pad_tiles = t_pad // tok_tile  # 8
    qk_rows = t_pad * hg
    norm_row_tile = math.gcd(64, qk_rows)
    norm_group = math.gcd(8, qk_rows // norm_row_tile)
    norm_rows_tile = norm_row_tile * norm_group

    m_tile = 64
    n_tile = 128
    k_tile_in = _select_k_tile(hs)
    k_steps_in = hs // k_tile_in
    k_tile_out = _select_k_tile(val_width)
    k_steps_out = val_width // k_tile_out
    h_pad = _ceil_align(h, 16)

    nb_qkv = qkv_width // n_tile
    nb_z = val_width // n_tile
    nb_out = hs // n_tile
    rms_tok_tile = 8
    rms_n_blk = chunk_tokens // rms_tok_tile

    @pl.jit.inline
    def _chunk_cumsum(
        g: pl.Tensor[[t_pad, h], pl.FP32],
        tril: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP32],
        g_sum: pl.Tensor[[h, t_pad], pl.FP32],
    ) -> pl.Tensor[[h, t_pad], pl.FP32]:
        for c0 in pl.spmd(nchunk, name_hint="comp_chunk_cumsum"):
            t0 = c0 * _PREFILL_CHUNK_TILE
            tl = tril[:, :]
            g_chunk = pl.matmul(g[t0 : t0 + _PREFILL_CHUNK_TILE, :], tl, a_trans=True, b_trans=True)
            g_sum[:, t0 : t0 + _PREFILL_CHUNK_TILE] = g_chunk
        return g_sum

    @pl.jit.inline
    def _scaled_dot_kkt(
        k: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        beta: pl.Tensor[[h, t_pad], pl.FP32],
        g_sum: pl.Tensor[[h, t_pad], pl.FP32],
        mask_strict: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP32],
        a_out: pl.Tensor[[t_pad, h, _PREFILL_CHUNK_TILE], pl.FP16],
    ) -> pl.Tensor[[t_pad, h, _PREFILL_CHUNK_TILE], pl.FP16]:
        k_flat = pl.reshape(k, [t_pad, key_width])
        a_flat = pl.reshape(a_out, [t_pad, a_width])
        for c0 in pl.spmd(
            nchunk,
            name_hint="comp_scaled_dot_kkt",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            t0 = c0 * _PREFILL_CHUNK_TILE
            msk = mask_strict[:, :]
            for hh in pl.range(h):
                d0 = (hh // grp) * dk
                kc = k_flat[t0 : t0 + _PREFILL_CHUNK_TILE, d0 : d0 + dk]
                scores = pl.matmul(kc, kc, b_trans=True)
                g_row = g_sum[hh : hh + 1, t0 : t0 + _PREFILL_CHUNK_TILE]
                for score_aiv in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = score_aiv * _LANE_ROWS
                    g_col = pl.reshape(
                        g_sum[hh : hh + 1, t0 + r0 : t0 + r0 + _LANE_ROWS],
                        [_LANE_ROWS, 1],
                    )
                    beta_col = pl.reshape(
                        beta[hh : hh + 1, t0 + r0 : t0 + r0 + _LANE_ROWS],
                        [_LANE_ROWS, 1],
                    )
                    diff = pl.full([_LANE_ROWS, _PREFILL_CHUNK_TILE], dtype=pl.FP32, value=0.0)
                    diff = pl.row_expand_add(diff, g_col)
                    diff = pl.col_expand_sub(diff, g_row)
                    decay = pl.exp(pl.minimum(diff, 0.0))
                    gated = pl.mul(pl.aiv_shard(scores), decay)
                    gated = pl.row_expand_mul(gated, beta_col)
                    masked = pl.mul(gated, msk[r0 : r0 + _LANE_ROWS, 0:_PREFILL_CHUNK_TILE])
                    masked16 = pl.cast(masked, target_type=pl.FP16, mode="rint")
                    col = hh * _PREFILL_CHUNK_TILE
                    a_flat[t0 + r0 : t0 + r0 + _LANE_ROWS, col : col + _PREFILL_CHUNK_TILE] = masked16
        return a_out

    @pl.jit.inline
    def _solve_tril(
        a_in: pl.Tensor[[t_pad, h, _PREFILL_CHUNK_TILE], pl.FP16],
        eye: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP16],
        m_diag: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP16],
        t_out: pl.Tensor[[t_pad, h, _PREFILL_CHUNK_TILE], pl.FP16],
    ) -> pl.Tensor[[t_pad, h, _PREFILL_CHUNK_TILE], pl.FP16]:
        a_flat = pl.reshape(a_in, [t_pad, a_width])
        t_flat = pl.reshape(t_out, [t_pad, a_width])
        inverse = pl.create_tensor([t_pad, a_width], dtype=pl.FP32)
        for c0 in pl.spmd(nchunk, name_hint="comp_solve_zero"):
            t0 = c0 * _PREFILL_CHUNK_TILE
            for hh in pl.range(h):
                col = hh * _PREFILL_CHUNK_TILE
                inverse[t0 : t0 + _PREFILL_CHUNK_TILE, col : col + _PREFILL_CHUNK_TILE] = pl.full(
                    [_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], dtype=pl.FP32, value=0.0
                )
        for c0 in pl.spmd(
            nchunk,
            name_hint="comp_solve_diag",
            optimizations=[pl.cross_core_slot(slot_num=32)],
        ):
            t0 = c0 * _PREFILL_CHUNK_TILE
            for hh in pl.range(h):
                col = hh * _PREFILL_CHUNK_TILE
                for b0 in pl.range(0, _PREFILL_CHUNK_TILE, _BLOCK_TILE):
                    ident32 = pl.cast(eye[:_BLOCK_TILE, :_BLOCK_TILE], target_type=pl.FP32)
                    row0 = t0 + b0
                    col0 = col + b0
                    block16 = a_flat[row0 : row0 + _BLOCK_TILE, col0 : col0 + _BLOCK_TILE]
                    dm16 = pl.mul(block16, m_diag[:_BLOCK_TILE, :_BLOCK_TILE])
                    dm = pl.cast(dm16, target_type=pl.FP32)
                    nd = pl.matmul(dm, ident32, out_dtype=pl.FP32)
                    xa = pl.matmul_acc(nd, ident32, ident32)
                    xc = pl.add(xa, 0.0)
                    yb = pl.matmul(dm, dm, out_dtype=pl.FP32)
                    yc = pl.add(yb, 0.0)
                    for _ in pl.unroll(_ND_IN - 1):
                        xa = pl.matmul_acc(xa, xc, yc)
                        xc = pl.add(xa, 0.0)
                        yb = pl.matmul(yc, yc, out_dtype=pl.FP32)
                        yc = pl.add(yb, 0.0)
                    xd = pl.matmul_acc(xa, xc, yc)
                    inverse[row0 : row0 + _BLOCK_TILE, col0 : col0 + _BLOCK_TILE] = xd
        for distance in pl.unroll(1, _PREFILL_CHUNK_TILE // _BLOCK_TILE):
            for c0 in pl.spmd(
                nchunk,
                name_hint="comp_solve_lower",
                optimizations=[pl.cross_core_slot(slot_num=4)],
            ):
                t0 = c0 * _PREFILL_CHUNK_TILE
                for hh in pl.range(h):
                    col = hh * _PREFILL_CHUNK_TILE
                    for jj in pl.range(_PREFILL_CHUNK_TILE // _BLOCK_TILE - distance):
                        ii = jj + distance
                        i0 = ii * _BLOCK_TILE
                        j0 = jj * _BLOCK_TILE
                        row0 = t0 + i0
                        diag_col = col + i0
                        target_col = col + j0
                        a_row_half = a_flat[row0 : row0 + _BLOCK_TILE, col : col + _PREFILL_CHUNK_TILE]
                        a_row = pl.cast(a_row_half, target_type=pl.FP32)
                        inv_col = inverse[
                            t0 : t0 + _PREFILL_CHUNK_TILE, target_col : target_col + _BLOCK_TILE
                        ]
                        accum = pl.matmul(a_row, inv_col, out_dtype=pl.FP32)
                        neg_sum = pl.mul(accum, -1.0)
                        inv_ii = inverse[row0 : row0 + _BLOCK_TILE, diag_col : diag_col + _BLOCK_TILE]
                        inv_ij = pl.matmul(inv_ii, neg_sum, out_dtype=pl.FP32)
                        inverse[row0 : row0 + _BLOCK_TILE, target_col : target_col + _BLOCK_TILE] = inv_ij
        for c0 in pl.spmd(nchunk, name_hint="comp_solve_store"):
            t0 = c0 * _PREFILL_CHUNK_TILE
            for hh in pl.range(h):
                col = hh * _PREFILL_CHUNK_TILE
                inv32 = inverse[t0 : t0 + _PREFILL_CHUNK_TILE, col : col + _PREFILL_CHUNK_TILE]
                t_flat[t0 : t0 + _PREFILL_CHUNK_TILE, col : col + _PREFILL_CHUNK_TILE] = pl.cast(
                    inv32, target_type=pl.FP16, mode="rint"
                )
        return t_out

    @pl.jit.inline
    def _wy_fast(
        k: pl.Tensor[[t_pad, hg, dk], pl.FP16],
        v: pl.Tensor[[t_pad, h, dv], pl.FP16],
        a_in: pl.Tensor[[t_pad, h, _PREFILL_CHUNK_TILE], pl.FP16],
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
        for c0 in pl.spmd(nchunk, name_hint="comp_wy_fast"):
            t0 = c0 * _PREFILL_CHUNK_TILE
            for hh in pl.range(h):
                col = hh * _PREFILL_CHUNK_TILE
                a_chunk = a_flat[t0 : t0 + _PREFILL_CHUNK_TILE, col : col + _PREFILL_CHUNK_TILE]
                beta_row = beta[hh : hh + 1, t0 : t0 + _PREFILL_CHUNK_TILE]
                g_row = g_sum[hh : hh + 1, t0 : t0 + _PREFILL_CHUNK_TILE]
                beta16 = pl.cast(beta_row, target_type=pl.FP16, mode="rint")
                gate = pl.mul(pl.exp(g_row), beta_row)
                gate16 = pl.cast(gate, target_type=pl.FP16, mode="rint")
                a2 = pl.col_expand_mul(a_chunk, beta16)
                a1 = pl.col_expand_mul(a_chunk, gate16)
                dv0 = hh * dv
                dk0 = hh * dk
                dg0 = (hh // grp) * dk
                v_blk = v_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dv0 : dv0 + dv]
                k_blk = k_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dg0 : dg0 + dk]
                u_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dv0 : dv0 + dv] = pl.matmul(a2, v_blk)
                w_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dk0 : dk0 + dk] = pl.matmul(a1, k_blk)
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
            name_hint="comp_chunk_h",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.NONE):
                row_start = hh * dk + lane * state_tile
                s0 = rs_2d[row_start : row_start + state_tile, 0:dv]
            for c, (s_cur,) in pl.range(nchunk, init_values=(s0,)):
                t0 = c * _PREFILL_CHUNK_TILE
                row = (c * h + hh) * dk
                dk0 = hh * dk
                dv0 = hh * dv
                dg0 = (hh // grp) * dk
                g_last = pl.read(g_sum, [hh, t0 + _PREFILL_CHUNK_TILE - 1])

                for state_aiv in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    sr0 = state_aiv * state_tile
                    s16 = pl.cast(s_cur, target_type=pl.FP16, mode="rint")
                    state[row + sr0 : row + sr0 + state_tile, 0:dv] = s16
                    s16_full = pl.aic_gather(s16)
                wc = w_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dk0 : dk0 + dk]
                ws = pl.matmul(wc, s16_full, out_dtype=pl.FP32)

                for v_aiv in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = v_aiv * _LANE_ROWS
                    g_lane = g_sum[hh : hh + 1, t0 + r0 : t0 + r0 + _LANE_ROWS]
                    zero_row = pl.full([1, _LANE_ROWS], dtype=pl.FP32, value=0.0)
                    neg_g = pl.sub(zero_row, g_lane)
                    coeff = pl.reshape(pl.exp(pl.add(neg_g, g_last)), [_LANE_ROWS, 1])
                    uc = u_flat[t0 + r0 : t0 + r0 + _LANE_ROWS, dv0 : dv0 + dv]
                    vc = pl.sub(pl.cast(uc, target_type=pl.FP32), pl.aiv_shard(ws))
                    vc16 = pl.cast(vc, target_type=pl.FP16, mode="rint")
                    v_flat[t0 + r0 : t0 + r0 + _LANE_ROWS, dv0 : dv0 + dv] = vc16
                    vs = pl.row_expand_mul(vc, coeff)
                    vs16 = pl.cast(vs, target_type=pl.FP16, mode="rint")
                    vs16_full = pl.aic_gather(vs16)
                kc = k_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dg0 : dg0 + dk]
                kv = pl.matmul(kc, vs16_full, a_trans=True, out_dtype=pl.FP32)

                for _ in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    zero_d = pl.full([1, state_tile], dtype=pl.FP32, value=0.0)
                    decay = pl.reshape(pl.exp(pl.add(zero_d, g_last)), [state_tile, 1])
                    s_next = pl.add(pl.row_expand_mul(s_cur, decay), pl.aiv_shard(kv))
                s_end, = pl.yield_(s_next)
            for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.NONE):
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
        mask_causal: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP32],
        o_out: pl.Tensor[[chunk_tokens, val_width], pl.FP32],
    ) -> pl.Tensor[[chunk_tokens, val_width], pl.FP32]:
        q_flat = pl.reshape(q, [t_pad, key_width])
        k_flat = pl.reshape(k, [t_pad, key_width])
        v_flat = pl.reshape(v, [t_pad, val_width])
        inter_buf = pl.create_tensor([t_pad, val_width], dtype=pl.FP32)

        for c0 in pl.spmd(
            nchunk,
            name_hint="comp_chunk_o",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            t0 = c0 * _PREFILL_CHUNK_TILE
            msk = mask_causal[:, :]
            for hh in pl.range(h):
                dg0 = (hh // grp) * dk
                dv0 = hh * dv
                s_row = (c0 * h + hh) * dk
                qc = q_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dg0 : dg0 + dk]
                kc = k_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dg0 : dg0 + dk]
                vc = v_flat[t0 : t0 + _PREFILL_CHUNK_TILE, dv0 : dv0 + dv]
                s_blk = state[s_row : s_row + dk, 0:dv]

                qs = pl.matmul(qc, s_blk, out_dtype=pl.FP32)
                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * _LANE_ROWS
                    lane_t0 = t0 + r0
                    g_step = g_sum[hh : hh + 1, lane_t0 : lane_t0 + _LANE_ROWS]
                    eg = pl.reshape(pl.exp(g_step), [_LANE_ROWS, 1])
                    inter = pl.row_expand_mul(pl.aiv_shard(qs), eg)
                    inter_buf[t0 + r0 : t0 + r0 + _LANE_ROWS, dv0 : dv0 + dv] = inter

                qk = pl.matmul(qc, kc, b_trans=True, out_dtype=pl.FP32)
                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * _LANE_ROWS
                    lane_t0 = t0 + r0
                    g_full = g_sum[hh : hh + 1, t0 : t0 + _PREFILL_CHUNK_TILE]
                    g_lane = g_sum[hh : hh + 1, lane_t0 : lane_t0 + _LANE_ROWS]
                    g_col = pl.reshape(g_lane, [_LANE_ROWS, 1])
                    zero = pl.full([_LANE_ROWS, _PREFILL_CHUNK_TILE], dtype=pl.FP32, value=0.0)
                    diff = pl.col_expand_sub(pl.row_expand_add(zero, g_col), g_full)
                    decay = pl.exp(pl.minimum(diff, 0.0))
                    gate = pl.mul(decay, msk[r0 : r0 + _LANE_ROWS, 0:_PREFILL_CHUNK_TILE])
                    gate_scores = pl.cast(
                        pl.mul(pl.aiv_shard(qk), gate), target_type=pl.FP16, mode="rint"
                    )
                    gated_full = pl.aic_gather(gate_scores)

                intra = pl.matmul(gated_full, vc, out_dtype=pl.FP32)
                for lane in pl.split_aiv(_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * _LANE_ROWS
                    lane_t0 = t0 + r0
                    inter_tile = inter_buf[t0 + r0 : t0 + r0 + _LANE_ROWS, dv0 : dv0 + dv]
                    o_fp32 = pl.add(inter_tile, pl.aiv_shard(intra))
                    if lane_t0 < chunk_tokens:
                        o_out[lane_t0 : lane_t0 + _LANE_ROWS, dv0 : dv0 + dv] = o_fp32
        return o_out

    @pl.jit
    def gdn_prefill_chunk_composite(
        x: pl.Tensor[[chunk_tokens, hs], pl.BF16],
        w_qkv: pl.Tensor[[qkv_width, hs], pl.BF16],
        w_z: pl.Tensor[[val_width, hs], pl.BF16],
        w_a: pl.Tensor[[h, hs], pl.BF16],
        w_b: pl.Tensor[[h, hs], pl.BF16],
        conv1d_weight: pl.Tensor[[qkv_width, 1, k_conv], pl.BF16],
        a_log: pl.Tensor[[h], pl.BF16],
        dt_bias: pl.Tensor[[h], pl.BF16],
        norm_weight: pl.Tensor[[dv], pl.BF16],
        w_out: pl.Tensor[[hs, val_width], pl.BF16],
        tril: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP32],
        mask_strict: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP32],
        eye: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP16],
        m_diag: pl.Tensor[[_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE], pl.FP16],
        conv_state: pl.InOut[pl.Tensor[[hist_rows, qkv_width], pl.FP32]],
        recurrent_state: pl.InOut[pl.Tensor[[h, dk, dv], pl.FP32]],
        valid_t: pl.Scalar[pl.INT32],
        out: pl.Out[pl.Tensor[[chunk_tokens, hs], out_pl]],
    ) -> tuple[
        pl.Tensor[[hist_rows, qkv_width], pl.FP32],
        pl.Tensor[[h, dk, dv], pl.FP32],
        pl.Tensor[[chunk_tokens, hs], out_pl],
    ]:
        qkv_raw = pl.create_tensor([chunk_tokens, qkv_width], dtype=pl.FP32)
        z_buf = pl.create_tensor([chunk_tokens, val_width], dtype=pl.FP32)
        a_proj = pl.create_tensor([chunk_tokens, h], dtype=pl.FP32)
        b_proj = pl.create_tensor([chunk_tokens, h], dtype=pl.FP32)
        vt_idx = pl.cast(valid_t, target_type=pl.INDEX)

        # Stage 1: Input projections on physical [64, HS] -> FP32 intermediates
        for blk in pl.spmd(
            nb_qkv,
            name_hint="comp_pref_in_proj_qkv",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_tile
            xv0 = pl.slice(x, [m_tile, k_tile_in], [0, 0], valid_shape=[m_tile, k_tile_in], clamp=True)
            wv0 = pl.slice(
                w_qkv, [n_tile, k_tile_in], [n0, 0], valid_shape=[n_tile, k_tile_in], clamp=True
            )
            acc_qkv = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_in, stage=2):
                k0 = kb * k_tile_in
                xv = pl.slice(x, [m_tile, k_tile_in], [0, k0], valid_shape=[m_tile, k_tile_in], clamp=True)
                wv = pl.slice(
                    w_qkv, [n_tile, k_tile_in], [n0, k0], valid_shape=[n_tile, k_tile_in], clamp=True
                )
                acc_qkv = pl.matmul_acc(acc_qkv, xv, wv, b_trans=True)
            qkv_raw[0:m_tile, n0 : n0 + n_tile] = acc_qkv

        for blk in pl.spmd(
            nb_z,
            name_hint="comp_pref_in_proj_z",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_tile
            xv0 = pl.slice(x, [m_tile, k_tile_in], [0, 0], valid_shape=[m_tile, k_tile_in], clamp=True)
            wv0 = pl.slice(
                w_z, [n_tile, k_tile_in], [n0, 0], valid_shape=[n_tile, k_tile_in], clamp=True
            )
            acc_z = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_in, stage=2):
                k0 = kb * k_tile_in
                xv = pl.slice(x, [m_tile, k_tile_in], [0, k0], valid_shape=[m_tile, k_tile_in], clamp=True)
                wv = pl.slice(
                    w_z, [n_tile, k_tile_in], [n0, k0], valid_shape=[n_tile, k_tile_in], clamp=True
                )
                acc_z = pl.matmul_acc(acc_z, xv, wv, b_trans=True)
            z_buf[0:m_tile, n0 : n0 + n_tile] = acc_z

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="comp_pref_in_proj_a"):
            xv0 = pl.slice(x, [m_tile, k_tile_in], [0, 0], valid_shape=[m_tile, k_tile_in], clamp=True)
            wa0 = pl.slice(w_a, [h_pad, k_tile_in], [0, 0], valid_shape=[h, k_tile_in], clamp=True)
            acc_a = pl.matmul(xv0, wa0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_in, stage=2):
                k0 = kb * k_tile_in
                xv = pl.slice(x, [m_tile, k_tile_in], [0, k0], valid_shape=[m_tile, k_tile_in], clamp=True)
                wa = pl.slice(w_a, [h_pad, k_tile_in], [0, k0], valid_shape=[h, k_tile_in], clamp=True)
                acc_a = pl.matmul_acc(acc_a, xv, wa, b_trans=True)
            a_proj = pl.assemble(a_proj, pl.set_validshape(acc_a, m_tile, h), [0, 0])

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="comp_pref_in_proj_b"):
            xv0 = pl.slice(x, [m_tile, k_tile_in], [0, 0], valid_shape=[m_tile, k_tile_in], clamp=True)
            wb0 = pl.slice(w_b, [h_pad, k_tile_in], [0, 0], valid_shape=[h, k_tile_in], clamp=True)
            acc_b = pl.matmul(xv0, wb0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_in, stage=2):
                k0 = kb * k_tile_in
                xv = pl.slice(x, [m_tile, k_tile_in], [0, k0], valid_shape=[m_tile, k_tile_in], clamp=True)
                wb = pl.slice(w_b, [h_pad, k_tile_in], [0, k0], valid_shape=[h, k_tile_in], clamp=True)
                acc_b = pl.matmul_acc(acc_b, xv, wb, b_trans=True)
            b_proj = pl.assemble(b_proj, pl.set_validshape(acc_b, m_tile, h), [0, 0])

        # Stage 2: Conv1d + conv_state update (valid_t) + QK norm + Gates with [valid_t:128) zeroing
        qkv_pad = pl.create_tensor([t_pad + hist_rows, qkv_width], dtype=pl.FP32)
        q_conv = pl.create_tensor([t_pad, key_width], dtype=pl.FP32)
        k_conv_t = pl.create_tensor([t_pad, key_width], dtype=pl.FP32)
        q_pad = pl.create_tensor([t_pad, hg, dk], dtype=pl.FP16)
        k_pad = pl.create_tensor([t_pad, hg, dk], dtype=pl.FP16)
        v_pad = pl.create_tensor([t_pad, h, dv], dtype=pl.FP16)
        beta_pad = pl.create_tensor([h, t_pad], dtype=pl.FP32)
        g_pad = pl.create_tensor([t_pad, h], dtype=pl.FP32)

        v_flat = pl.reshape(v_pad, [t_pad, val_width])
        w_2d = pl.reshape(conv1d_weight, [qkv_width, k_conv])

        for band in pl.spmd(qkv_width // conv_state_tile, name_hint="comp_build_qkv_pad"):
            c0 = band * conv_state_tile
            qkv_pad[0:hist_rows, c0 : c0 + conv_state_tile] = conv_state[
                0:hist_rows, c0 : c0 + conv_state_tile
            ]
            for r in pl.range(0, chunk_tokens, tok_tile):
                if r < vt_idx:
                    r_eff = pl.min(tok_tile, vt_idx - r)
                    sl = pl.slice(
                        qkv_raw,
                        [tok_tile, conv_state_tile],
                        [r, c0],
                        valid_shape=[r_eff, conv_state_tile],
                        pad_value=0,
                        clamp=True,
                    )
                    qkv_pad[hist_rows + r : hist_rows + r + tok_tile, c0 : c0 + conv_state_tile] = (
                        pl.fillpad(sl, pad_value=0)
                    )
            for j in pl.unroll(hist_rows):
                conv_state[j : j + 1, c0 : c0 + conv_state_tile] = qkv_pad[
                    vt_idx + j : vt_idx + j + 1, c0 : c0 + conv_state_tile
                ]

        n_ch_blocks = qkv_width // ch_tile
        for blk in pl.spmd(n_pad_tiles * n_ch_blocks, name_hint="comp_short_conv_prefill"):
            ti = blk // n_ch_blocks
            cb = blk % n_ch_blocks
            t0 = ti * tok_tile
            c0 = cb * ch_tile
            if t0 < vt_idx:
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
                conv_acc = pl.full([tok_tile, ch_tile], dtype=pl.FP32, value=0.0)
                for j in pl.unroll(k_conv):
                    src = qkv_pad[t0 + j : t0 + j + tok_tile, c0 : c0 + ch_tile]
                    conv_acc = pl.add(conv_acc, pl.col_expand_mul(src, w_t[j : j + 1, :]))
                den = pl.add(pl.exp(pl.neg(conv_acc)), 1.0)
                y_raw = pl.mul(conv_acc, pl.recip(den, high_precision=True))
                t_eff = pl.min(tok_tile, vt_idx - t0)
                y_tile = pl.fillpad(pl.set_validshape(y_raw, t_eff, ch_tile), pad_value=0)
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

        qo_rows = pl.reshape(q_pad, [qk_rows, dk])
        ko_rows = pl.reshape(k_pad, [qk_rows, dk])
        q_rows = pl.reshape(q_conv, [qk_rows, dk])
        k_rows = pl.reshape(k_conv_t, [qk_rows, dk])
        for blk in pl.spmd(qk_rows // norm_rows_tile, name_hint="comp_qk_norm"):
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

        for blk in pl.spmd(nchunk, name_hint="comp_gate"):
            if blk == 0:
                log_row = pl.cast(pl.reshape(a_log[:], [1, h]), target_type=pl.FP32)
                bias_row = pl.cast(pl.reshape(dt_bias[:], [1, h]), target_type=pl.FP32)
                decay_row = pl.neg(pl.exp(log_row))

                bf = pl.slice(
                    b_proj,
                    [t_pad, h],
                    [0, 0],
                    valid_shape=[vt_idx, h],
                    pad_value=0,
                    clamp=True,
                )
                af = pl.slice(
                    a_proj,
                    [t_pad, h],
                    [0, 0],
                    valid_shape=[vt_idx, h],
                    pad_value=0,
                    clamp=True,
                )
                beta_raw = pl.recip(pl.add(pl.exp(pl.neg(bf)), 1.0), high_precision=True)
                beta_tile = pl.fillpad(pl.set_validshape(beta_raw, vt_idx, h), pad_value=0)
                shifted = pl.col_expand_add(af, bias_row)
                zero_tile = pl.full([t_pad, h], dtype=pl.FP32, value=0.0)
                soft = pl.add(
                    pl.maximum(shifted, zero_tile),
                    pl.log(pl.add(pl.exp(pl.neg(pl.abs(shifted))), 1.0), high_precision=True),
                )
                g_raw = pl.col_expand_mul(soft, decay_row)
                g_tile = pl.fillpad(pl.set_validshape(g_raw, vt_idx, h), pad_value=0)

                beta_pad[:, 0:t_pad] = pl.transpose(beta_tile, 0, 1)
                g_pad[0:t_pad, :] = g_tile

        # Stage 3: 6-stage WY Chunked Delta Rule (CHUNK_TILE=128, nchunk=1) -> o_buf [64, VW] FP32
        o_buf = pl.create_tensor([chunk_tokens, val_width], dtype=pl.FP32)
        g_sum = pl.create_tensor([h, t_pad], dtype=pl.FP32)
        _chunk_cumsum(g_pad, tril, g_sum)
        a_mat = pl.create_tensor([t_pad, h, _PREFILL_CHUNK_TILE], dtype=pl.FP16)
        _scaled_dot_kkt(k_pad, beta_pad, g_sum, mask_strict, a_mat)
        a_inv = pl.create_tensor([t_pad, h, _PREFILL_CHUNK_TILE], dtype=pl.FP16)
        _solve_tril(a_mat, eye, m_diag, a_inv)
        w_wy = pl.create_tensor([t_pad, h, dk], dtype=pl.FP16)
        u_wy = pl.create_tensor([t_pad, h, dv], dtype=pl.FP16)
        _wy_fast(k_pad, v_pad, a_inv, beta_pad, g_sum, w_wy, u_wy)
        state_snap = pl.create_tensor([nchunk * h * dk, dv], dtype=pl.FP16)
        v_new = pl.create_tensor([t_pad, h, dv], dtype=pl.FP16)
        _chunk_h(k_pad, w_wy, u_wy, g_sum, state_snap, v_new, recurrent_state)
        _chunk_o(q_pad, k_pad, v_new, state_snap, g_sum, tril, o_buf)

        # Stage 4: Gated RMSNorm (FP32 o, z -> BF16 y) with valid_t zero-pad guard
        y_buf = pl.create_tensor([chunk_tokens, val_width], dtype=pl.BF16)
        for blk in pl.spmd(rms_n_blk, name_hint="comp_pref_gated_rmsnorm"):
            t0 = blk * rms_tok_tile
            w_row = pl.cast(pl.reshape(norm_weight[:], [1, dv]), target_type=pl.FP32)
            if t0 < vt_idx:
                t_eff = pl.min(rms_tok_tile, vt_idx - t0)
                for i in pl.pipeline(rms_tok_tile, stage=2):
                    r0 = t0 + i
                    if i < t_eff:
                        of = pl.reshape(o_buf[r0 : r0 + 1, :], [h, dv])
                        inv_rms = pl.rsqrt(
                            pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_dv), eps),
                            high_precision=True,
                        )
                        weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms), w_row)
                        zf = pl.reshape(z_buf[r0 : r0 + 1, :], [h, dv])
                        gate = pl.mul(
                            zf,
                            pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True),
                        )
                        res = pl.cast(pl.mul(weighted, gate), target_type=pl.BF16, mode="rint")
                        y_buf[r0 : r0 + 1, :] = pl.reshape(res, [1, val_width])
                    else:
                        y_buf[r0 : r0 + 1, :] = pl.full([1, val_width], dtype=pl.BF16, value=0.0)
            else:
                y_buf[t0 : t0 + rms_tok_tile, :] = pl.full(
                    [rms_tok_tile, val_width], dtype=pl.BF16, value=0.0
                )

        # Stage 5: Out projection on physical [64, val_width] -> out [64, hs]
        for blk in pl.spmd(
            nb_out,
            name_hint="comp_pref_out_proj",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_tile
            yv0 = pl.slice(
                y_buf, [m_tile, k_tile_out], [0, 0], valid_shape=[m_tile, k_tile_out], clamp=True
            )
            wv0 = pl.slice(
                w_out, [n_tile, k_tile_out], [n0, 0], valid_shape=[n_tile, k_tile_out], clamp=True
            )
            acc_out = pl.matmul(yv0, wv0, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, k_steps_out, stage=2):
                k0 = kb * k_tile_out
                yv = pl.slice(
                    y_buf, [m_tile, k_tile_out], [0, k0], valid_shape=[m_tile, k_tile_out], clamp=True
                )
                wv = pl.slice(
                    w_out, [n_tile, k_tile_out], [n0, k0], valid_shape=[n_tile, k_tile_out], clamp=True
                )
                acc_out = pl.matmul_acc(acc_out, yv, wv, b_trans=True)
            if is_bf16_out:
                res_out = pl.cast(acc_out, target_type=pl.BF16, mode="rint")
                out[0:m_tile, n0 : n0 + n_tile] = res_out
            else:
                out[0:m_tile, n0 : n0 + n_tile] = acc_out

        return conv_state, recurrent_state, out

    return gdn_prefill_chunk_composite


# ---------------------------------------------------------------------------
# Drop-in Composite GDN Executor (Compatible with PyPTOGdnSharedExecutor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BaselineStagePrograms:
    in_proj_qkv: CompiledProgramHandle
    in_proj_z: CompiledProgramHandle
    in_proj_ab: CompiledProgramHandle
    gated_rmsnorm: CompiledProgramHandle
    out_proj: CompiledProgramHandle


@dataclass(frozen=True)
class _DecodeWorkspace:
    x: BufferHandle
    qkv: BufferHandle
    z: BufferHandle
    a_proj: BufferHandle
    b_proj: BufferHandle
    o: BufferHandle
    y: BufferHandle
    out: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (self.x, self.qkv, self.z, self.a_proj, self.b_proj, self.o, self.y, self.out)


@dataclass(frozen=True)
class _PrefillWorkspace:
    x: BufferHandle
    out: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (self.x, self.out)


@dataclass
class _CompositeLayerStateSlot:
    layer_idx: int
    conv_state: BufferHandle
    recurrent_state: BufferHandle
    seq_pos: int = 0
    is_valid: bool = True
    invalid_reason: str | None = None


class PyPTOGdnCompositeExecutor:
    """Drop-in composite GDN executor compatible with `PyPTOGdnSharedExecutor`.

    Collapses 7-launch T=1 GDN decode into 1 host launch (Variants B/C/D) and
    8-launch T_chunk=64 GDN chunk prefill into 1 host launch honoring runtime
    `valid_t` (`1 <= valid_t <= 64`) on fixed physical `[64, ...]` buffers.
    """

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38GdnConfig | Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        *,
        prefill_chunk_tokens: int = DEFAULT_GDN_PREFILL_CHUNK_TOKENS,
        runtime: str = "tensormap_and_ringbuffer",
        core_out_dtype: str = "bf16",
        decode_variant: str = "auto_jit",
        out_proj_prefill_program: CompiledProgramHandle | None = None,
        out_proj_decode_program: CompiledProgramHandle | None = None,
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        gdn_cfg = _coerce_gdn_config(config)
        _validate_composite_gdn_config(gdn_cfg)
        _validate_positive_int("prefill_chunk_tokens", prefill_chunk_tokens)
        if prefill_chunk_tokens != DEFAULT_GDN_PREFILL_CHUNK_TOKENS:
            raise UnsupportedShapeError(
                f"PyPTOGdnCompositeExecutor requires prefill_chunk_tokens=64, got {prefill_chunk_tokens}"
            )
        req_rt = _resolve_runtime_name(runtime)
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError(
                "Cannot initialize PyPTOGdnCompositeExecutor on a poisoned backend"
            )
        backend_rt = getattr(backend, "_runtime_name", req_rt)
        if backend_rt != req_rt:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match {req_rt!r}"
            )
        norm_out = normalize_dtype_name(core_out_dtype)
        if norm_out not in ("bf16", "fp32"):
            raise UnsupportedShapeError(
                f"core_out_dtype must be 'bf16' or 'fp32', got {core_out_dtype!r}"
            )
        if decode_variant not in GDN_DECODE_VARIANT_NAMES:
            raise UnsupportedShapeError(
                f"decode_variant must be in {GDN_DECODE_VARIANT_NAMES}, got {decode_variant!r}"
            )

        self._backend = backend
        self._config = gdn_cfg
        self._chunk_tokens = prefill_chunk_tokens
        self._runtime = req_rt
        self._core_out_dtype = norm_out
        self._decode_variant = decode_variant
        self._owns_backend = bool(owns_backend)
        self._closed = False
        self._state_spec = GdnStateSpec.from_config(
            gdn_cfg, conv_dtype=torch.float32, recurrent_dtype=torch.float32
        )
        self._external_out_proj_prefill = out_proj_prefill_program
        self._external_out_proj_decode = out_proj_decode_program

        self._prefill_program: CompiledProgramHandle | None = None
        self._decode_program: CompiledProgramHandle | None = None
        self._baseline_decode_core: PyPTOGdnDecode | None = None
        self._baseline_stage_progs: _BaselineStagePrograms | None = None
        self._decode_ws: _DecodeWorkspace | None = None
        self._prefill_ws: _PrefillWorkspace | None = None
        self._prefill_constants: tuple[BufferHandle, BufferHandle, BufferHandle, BufferHandle] | None = None
        self._layer_states: dict[int, _CompositeLayerStateSlot] = {}
        self._registered_handles: dict[str, CompiledProgramHandle] = {}

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def config(self) -> Qwen38GdnConfig:
        return self._config

    @property
    def chunk_tokens(self) -> int:
        return self._chunk_tokens

    @property
    def core_out_dtype(self) -> str:
        return self._core_out_dtype

    @property
    def decode_variant(self) -> str:
        return self._decode_variant

    @property
    def prefill_launch_count(self) -> int:
        return 1

    @property
    def decode_launch_count(self) -> int:
        return 7 if self._decode_variant == "baseline_7launch" else 1

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOGdnCompositeExecutor is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Underlying PyPTOBackend is poisoned: {reason}")

    def _get_or_compile_program(
        self,
        spec: ProgramSpec,
        build_fn: Callable[[], object],
        build_samples: Callable[[], tuple[object, ...]],
    ) -> CompiledProgramHandle:
        backend_cache = _GDN_COMPOSITE_PROGRAM_CACHE.get(self._backend)
        if backend_cache is None:
            backend_cache = WeakValueDictionary()
            _GDN_COMPOSITE_PROGRAM_CACHE[self._backend] = backend_cache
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
        existing = self._backend.get_program_handle(spec.program_id)
        if existing is not None:
            rec = getattr(self._backend, "_programs", {}).get(spec.program_id)
            if rec is not None and getattr(rec, "spec", None) == spec:
                reg = existing if existing.is_registered else self._backend.register(existing)
                backend_cache[spec.program_id] = reg
                self._registered_handles[spec.program_id] = reg
                return reg
        prog = self._backend.compile(spec, build_fn(), build_samples())
        handle = self._backend.register(prog)
        backend_cache[spec.program_id] = handle
        self._registered_handles[spec.program_id] = handle
        return handle

    def _cfg_tag(self) -> str:
        c = self._config
        eps_id = f"{float(c.rms_norm_eps):.17g}".replace("-", "m").replace("+", "p").replace(".", "d")
        return (
            f"k{c.hidden_size}_h{c.linear_num_value_heads}_hg{c.linear_num_key_heads}"
            f"_d{c.linear_key_head_dim}x{c.linear_value_head_dim}_kc{c.linear_conv_kernel_dim}"
            f"_eps{eps_id}"
        )

    def _ensure_prefill_constants(
        self,
    ) -> tuple[BufferHandle, BufferHandle, BufferHandle, BufferHandle]:
        if self._prefill_constants is not None and all(h.is_valid for h in self._prefill_constants):
            return self._prefill_constants
        tril_t = torch.tril(
            torch.ones((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), dtype=torch.float32)
        ).contiguous()
        rows = torch.arange(_PREFILL_CHUNK_TILE)[:, None]
        cols = torch.arange(_PREFILL_CHUNK_TILE)[None, :]
        mask_strict_t = (rows > cols).to(torch.float32).contiguous()
        eye_t = torch.eye(_PREFILL_CHUNK_TILE, dtype=torch.float16).contiguous()
        blk_i = rows // _BLOCK_TILE
        blk_j = cols // _BLOCK_TILE
        m_diag_t = (-(blk_i == blk_j).to(torch.float16)).contiguous()

        b_tril = self._backend.alloc_buffer(
            BufferSpec((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), "fp32", "weight"),
            slot_id=0,
            init_data=tril_t,
        )
        b_mask = self._backend.alloc_buffer(
            BufferSpec((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), "fp32", "weight"),
            slot_id=0,
            init_data=mask_strict_t,
        )
        b_eye = self._backend.alloc_buffer(
            BufferSpec((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), "fp16", "weight"),
            slot_id=0,
            init_data=eye_t,
        )
        b_mdiag = self._backend.alloc_buffer(
            BufferSpec((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), "fp16", "weight"),
            slot_id=0,
            init_data=m_diag_t,
        )
        self._prefill_constants = (b_tril, b_mask, b_eye, b_mdiag)
        return self._prefill_constants

    def _ensure_prefill_workspace(self) -> _PrefillWorkspace:
        if self._prefill_ws is not None and all(h.is_valid for h in self._prefill_ws.all_handles()):
            return self._prefill_ws
        c = self._config
        ct = self._chunk_tokens
        ws = _PrefillWorkspace(
            x=self._backend.alloc_buffer(
                BufferSpec((ct, c.hidden_size), "bf16", "io", zero_init=True)
            ),
            out=self._backend.alloc_buffer(
                BufferSpec((ct, c.hidden_size), "bf16", "io", zero_init=True)
            ),
        )
        self._prefill_ws = ws
        return ws

    def _ensure_decode_workspace(self) -> _DecodeWorkspace:
        if self._decode_ws is not None and all(h.is_valid for h in self._decode_ws.all_handles()):
            return self._decode_ws
        c = self._config
        ws = _DecodeWorkspace(
            x=self._backend.alloc_buffer(BufferSpec((1, c.hidden_size), "bf16", "io", zero_init=True)),
            qkv=self._backend.alloc_buffer(BufferSpec((1, c.qkv_width), "bf16", "io", zero_init=True)),
            z=self._backend.alloc_buffer(BufferSpec((1, c.value_width), "bf16", "io", zero_init=True)),
            a_proj=self._backend.alloc_buffer(
                BufferSpec((1, c.linear_num_value_heads), "bf16", "io", zero_init=True)
            ),
            b_proj=self._backend.alloc_buffer(
                BufferSpec((1, c.linear_num_value_heads), "bf16", "io", zero_init=True)
            ),
            o=self._backend.alloc_buffer(
                BufferSpec((1, c.value_width), self._core_out_dtype, "io", zero_init=True)
            ),
            y=self._backend.alloc_buffer(BufferSpec((1, c.value_width), "bf16", "io", zero_init=True)),
            out=self._backend.alloc_buffer(BufferSpec((1, c.hidden_size), "bf16", "io", zero_init=True)),
        )
        self._decode_ws = ws
        return ws

    def _ensure_prefill_program(self) -> CompiledProgramHandle:
        if self._prefill_program is not None and self._prefill_program.is_registered:
            return self._prefill_program
        c = self._config
        ct = self._chunk_tokens
        h = c.linear_num_value_heads
        dk = c.linear_key_head_dim
        dv = c.linear_value_head_dim
        spec = ProgramSpec(
            program_id=f"p2_perf_gdn_prefill_comp_t{ct}_{self._cfg_tag()}_{self._runtime}",
            kernel_name="gdn_prefill_chunk_composite",
            dtype="bf16",
            shape_bucket=(ct, c.hidden_size, h, dk, dv),
            extra_key=(f"rt={self._runtime}", "valid_t_dynamic", "out=bf16"),
        )
        handle = self._get_or_compile_program(
            spec,
            lambda: build_gdn_prefill_chunk_composite_program(c, ct, out_dtype="bf16"),
            lambda: (
                torch.empty((ct, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((c.qkv_width, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((c.value_width, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((h, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((h, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((c.qkv_width, 1, c.linear_conv_kernel_dim), dtype=torch.bfloat16),
                torch.empty((h,), dtype=torch.bfloat16),
                torch.empty((h,), dtype=torch.bfloat16),
                torch.empty((dv,), dtype=torch.bfloat16),
                torch.empty((c.hidden_size, c.value_width), dtype=torch.bfloat16),
                torch.empty((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), dtype=torch.float32),
                torch.empty((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), dtype=torch.float32),
                torch.empty((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), dtype=torch.float16),
                torch.empty((_PREFILL_CHUNK_TILE, _PREFILL_CHUNK_TILE), dtype=torch.float16),
                torch.empty((c.conv_state_rows, c.qkv_width), dtype=torch.float32),
                torch.empty((h, dk, dv), dtype=torch.float32),
                ct,
                torch.empty((ct, c.hidden_size), dtype=torch.bfloat16),
            ),
        )
        self._prefill_program = handle
        return handle

    def _ensure_decode_programs(self) -> CompiledProgramHandle | _BaselineStagePrograms:
        c = self._config
        h = c.linear_num_value_heads
        dk = c.linear_key_head_dim
        dv = c.linear_value_head_dim
        if self._decode_variant == "baseline_7launch":
            if self._baseline_decode_core is None:
                self._baseline_decode_core = PyPTOGdnDecode(
                    self._backend, c, runtime=self._runtime, out_dtype=self._core_out_dtype
                )
            self._baseline_decode_core.prepare(compile_standalone_units=False)
            if self._baseline_decode_core.decode_program is not None:
                dp = self._baseline_decode_core.decode_program
                self._registered_handles[dp.program_id] = dp
            if self._baseline_stage_progs is not None and all(
                p.is_registered
                for p in (
                    self._baseline_stage_progs.in_proj_qkv,
                    self._baseline_stage_progs.in_proj_z,
                    self._baseline_stage_progs.in_proj_ab,
                    self._baseline_stage_progs.gated_rmsnorm,
                    self._baseline_stage_progs.out_proj,
                )
            ):
                return self._baseline_stage_progs
            tag = f"{self._cfg_tag()}_t1_{self._core_out_dtype}_{self._runtime}"

            def _lin(pid: str, kname: str, n: int, k: int) -> CompiledProgramHandle:
                spec = ProgramSpec(
                    program_id=pid,
                    kernel_name=kname,
                    dtype="bf16",
                    shape_bucket=(1, k, n),
                    extra_key=(f"rt={self._runtime}", "bf16_linear"),
                )
                return self._get_or_compile_program(
                    spec,
                    lambda: make_bf16_linear_kernel(1, k, n, out_dtype="bf16", name=kname),
                    lambda: (
                        torch.empty((1, k), dtype=torch.bfloat16),
                        torch.empty((n, k), dtype=torch.bfloat16),
                        torch.empty((1, n), dtype=torch.bfloat16),
                    ),
                )

            p_qkv = _lin(f"p2_linear_t1_k{c.hidden_size}_n{c.qkv_width}_{self._runtime}", "in_proj_qkv", c.qkv_width, c.hidden_size)
            p_z = _lin(f"p2_linear_t1_k{c.hidden_size}_n{c.value_width}_{self._runtime}", "in_proj_z", c.value_width, c.hidden_size)
            p_ab = _lin(f"p2_linear_t1_k{c.hidden_size}_n{h}_{self._runtime}", "in_proj_ab", h, c.hidden_size)
            o_dt = torch.float32 if self._core_out_dtype == "fp32" else torch.bfloat16
            p_norm = self._get_or_compile_program(
                ProgramSpec(
                    program_id=f"p2_gdn_gated_rmsnorm_{tag}",
                    kernel_name="gated_rmsnorm",
                    dtype="bf16",
                    shape_bucket=(1, h, dv),
                    extra_key=(f"o_dtype={self._core_out_dtype}", f"rt={self._runtime}"),
                ),
                lambda: make_gated_rmsnorm_kernel(
                    1, h, dv, eps=c.rms_norm_eps, o_dtype=self._core_out_dtype, out_dtype="bf16"
                ),
                lambda: (
                    torch.empty((1, c.value_width), dtype=o_dt),
                    torch.empty((1, c.value_width), dtype=torch.bfloat16),
                    torch.empty((dv,), dtype=torch.bfloat16),
                    torch.empty((1, c.value_width), dtype=torch.bfloat16),
                ),
            )
            if self._external_out_proj_decode is not None:
                p_out = self._external_out_proj_decode
                if not p_out.is_registered:
                    p_out = self._backend.register(p_out)
                self._registered_handles[p_out.program_id] = p_out
            else:
                p_out = _lin(
                    f"p2_linear_t1_k{c.value_width}_n{c.hidden_size}_{self._runtime}",
                    "proj_6144_to_5120",
                    c.hidden_size,
                    c.value_width,
                )
            bundle = _BaselineStagePrograms(p_qkv, p_z, p_ab, p_norm, p_out)
            self._baseline_stage_progs = bundle
            return bundle

        if self._decode_program is not None and self._decode_program.is_registered:
            return self._decode_program

        builders: dict[str, Callable[[], object]] = {
            "auto_jit": lambda: build_gdn_decode_auto_jit_program(c, out_dtype="bf16"),
            "coarse_dag": lambda: build_gdn_decode_coarse_dag_program(c, out_dtype="bf16"),
            "fine_manual_dag": lambda: build_gdn_decode_fine_manual_dag_program(c, out_dtype="bf16"),
        }
        spec = ProgramSpec(
            program_id=f"p2_perf_gdn_dec_{self._decode_variant}_{self._cfg_tag()}_{self._runtime}",
            kernel_name=f"gdn_decode_{self._decode_variant}",
            dtype="bf16",
            shape_bucket=(1, c.hidden_size, h, dk, dv),
            extra_key=(f"variant={self._decode_variant}", f"rt={self._runtime}", "out=bf16"),
        )
        handle = self._get_or_compile_program(
            spec,
            builders[self._decode_variant],
            lambda: (
                torch.empty((1, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((c.qkv_width, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((c.value_width, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((h, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((h, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((c.qkv_width, 1, c.linear_conv_kernel_dim), dtype=torch.bfloat16),
                torch.empty((h,), dtype=torch.bfloat16),
                torch.empty((h,), dtype=torch.bfloat16),
                torch.empty((dv,), dtype=torch.bfloat16),
                torch.empty((c.hidden_size, c.value_width), dtype=torch.bfloat16),
                torch.empty((c.conv_state_rows, c.qkv_width), dtype=torch.float32),
                torch.empty((h, dk, dv), dtype=torch.float32),
                torch.empty((1, c.hidden_size), dtype=torch.bfloat16),
            ),
        )
        self._decode_program = handle
        return handle

    def prepare_prefill(self, *, dynamic_valid_t: bool = True) -> None:
        """Compile and register composite 64-token GDN prefill program, constants & workspace."""
        del dynamic_valid_t
        self._require_open()
        self._ensure_prefill_constants()
        self._ensure_prefill_workspace()
        self._ensure_prefill_program()

    def prepare_decode(self) -> None:
        """Compile and register composite T=1 GDN decode program(s) and workspace."""
        self._require_open()
        self._ensure_decode_workspace()
        self._ensure_decode_programs()

    def prepare(self, *, prefill: bool = True, decode: bool = True) -> None:
        """Compile and register requested composite GDN modes upfront."""
        if prefill:
            self.prepare_prefill()
        if decode:
            self.prepare_decode()

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        """Return registered shared program handles used by this executor."""
        return {k: v for k, v in self._registered_handles.items() if v.is_registered}

    def alloc_layer_state(
        self,
        layer_idx: int,
        *,
        initial_state: GdnRequestState | None = None,
    ) -> tuple[BufferHandle, BufferHandle]:
        """Allocate or overwrite resident `(conv_state, recurrent_state)` for `layer_idx`."""
        self._require_open()
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
            raise ValueError(f"layer_idx must be non-negative int, got {layer_idx!r}")
        existing = self._layer_states.pop(layer_idx, None)
        if existing is not None:
            for h in (existing.conv_state, existing.recurrent_state):
                if h.is_valid:
                    self._backend.free_buffer(h)
        if initial_state is not None:
            initial_state.validate(require_valid=True)
            conv_init = initial_state.conv_state.detach().cpu().to(torch.float32).contiguous()
            rec_init = initial_state.recurrent_state.detach().cpu().to(torch.float32).contiguous()
            conv_b = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.conv_shape, "fp32", "state"),
                slot_id=layer_idx,
                init_data=conv_init,
            )
            rec_b = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.recurrent_shape, "fp32", "state"),
                slot_id=layer_idx,
                init_data=rec_init,
            )
            seq_pos = initial_state.seq_pos
        else:
            conv_b = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.conv_shape, "fp32", "state", zero_init=True),
                slot_id=layer_idx,
            )
            rec_b = self._backend.alloc_buffer(
                BufferSpec(self._state_spec.recurrent_shape, "fp32", "state", zero_init=True),
                slot_id=layer_idx,
            )
            seq_pos = 0
        self._layer_states[layer_idx] = _CompositeLayerStateSlot(
            layer_idx=layer_idx,
            conv_state=conv_b,
            recurrent_state=rec_b,
            seq_pos=seq_pos,
            is_valid=True,
            invalid_reason=None,
        )
        return conv_b, rec_b

    def reset_layer_state(self, layer_idx: int) -> None:
        self._require_open()
        slot = self._layer_states.get(layer_idx)
        if slot is None:
            return
        self._backend.reset_buffer(slot.conv_state, 0.0)
        self._backend.reset_buffer(slot.recurrent_state, 0.0)
        slot.seq_pos = 0
        slot.is_valid = True
        slot.invalid_reason = None

    def reset_all_states(self) -> None:
        for idx in list(self._layer_states):
            self.reset_layer_state(idx)

    def get_layer_state(self, layer_idx: int) -> GdnRequestState:
        self._require_open()
        slot = self._layer_states[layer_idx]
        conv_h = to_host_torch_tensor(
            self._backend.copy_d2h(slot.conv_state),
            expected_shape=self._state_spec.conv_shape,
            expected_dtype="fp32",
        )
        rec_h = to_host_torch_tensor(
            self._backend.copy_d2h(slot.recurrent_state),
            expected_shape=self._state_spec.recurrent_shape,
            expected_dtype="fp32",
        )
        return GdnRequestState(
            spec=self._state_spec,
            conv_state=conv_h,
            recurrent_state=rec_h,
            slot_id=layer_idx,
            seq_pos=slot.seq_pos,
            is_valid=slot.is_valid,
            invalid_reason=slot.invalid_reason,
        )

    def _resolve_weights(
        self,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
    ) -> tuple[ResidentGdnWeights, bool]:
        if isinstance(weights, ResidentGdnWeights):
            return _validate_resident_gdn_weights(weights, self._config), False
        return _alloc_gdn_weights(self._backend, weights, self._config), True

    def _resolve_state_handles(
        self,
        layer_idx: int,
        conv_state: BufferHandle | None,
        recurrent_state: BufferHandle | None,
        initial_state: GdnRequestState | None,
    ) -> tuple[BufferHandle, BufferHandle, _CompositeLayerStateSlot | None]:
        if conv_state is not None or recurrent_state is not None:
            if conv_state is None or recurrent_state is None:
                raise ValueError("Must pass both conv_state and recurrent_state, or neither")
            _validate_handle(conv_state, "conv_state", self._state_spec.conv_shape, "fp32")
            _validate_handle(
                recurrent_state, "recurrent_state", self._state_spec.recurrent_shape, "fp32"
            )
            return conv_state, recurrent_state, None
        if initial_state is not None:
            c_b, r_b = self.alloc_layer_state(layer_idx, initial_state=initial_state)
            return c_b, r_b, self._layer_states[layer_idx]
        slot = self._layer_states.get(layer_idx)
        if slot is None:
            self.alloc_layer_state(layer_idx)
            slot = self._layer_states[layer_idx]
        if not slot.is_valid:
            raise BackendError(
                f"GDN layer {layer_idx} state is invalidated: {slot.invalid_reason or 'error'}"
            )
        _validate_handle(slot.conv_state, "conv_state", self._state_spec.conv_shape, "fp32")
        _validate_handle(
            slot.recurrent_state, "recurrent_state", self._state_spec.recurrent_shape, "fp32"
        )
        return slot.conv_state, slot.recurrent_state, slot

    def forward_prefill_chunk(
        self,
        x: BufferHandle | HostArray,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
        *,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        valid_t: int | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one composite GDN prefill chunk (`physical_capacity=64`, `1 <= valid_t <= 64`)."""
        self._require_open()
        ct = self._chunk_tokens
        cfg = self._config
        _validate_handle(conv_state, "conv_state", self._state_spec.conv_shape, "fp32")
        _validate_handle(recurrent_state, "recurrent_state", self._state_spec.recurrent_shape, "fp32")
        self.prepare_prefill()
        prog = self._ensure_prefill_program()
        ws = self._ensure_prefill_workspace()
        b_tril, b_mask, b_eye, b_mdiag = self._ensure_prefill_constants()

        if valid_t is not None:
            if isinstance(valid_t, bool) or not isinstance(valid_t, int) or valid_t < 1 or valid_t > ct:
                raise UnsupportedShapeError(f"valid_t must be in [1, {ct}], got {valid_t!r}")

        res_w, owns_w = self._resolve_weights(weights)
        try:
            h2d_bytes = 0
            if isinstance(x, BufferHandle):
                _validate_handle(x, "x", (ct, cfg.hidden_size), "bf16")
                x_buf = x
                eff_valid_t = ct if valid_t is None else valid_t
            else:
                hx = to_host_torch_tensor(x, expected_dtype="bf16")
                if hx.ndim != 2 or hx.shape[0] <= 0 or hx.shape[0] > ct or hx.shape[1] != cfg.hidden_size:
                    raise UnsupportedShapeError(
                        f"x must have shape [1..{ct}, {cfg.hidden_size}], got {tuple(hx.shape)}"
                    )
                t_actual = int(hx.shape[0])
                eff_valid_t = t_actual if valid_t is None else valid_t
                if eff_valid_t > t_actual:
                    raise UnsupportedShapeError(
                        f"valid_t ({eff_valid_t}) cannot exceed host x rows ({t_actual})"
                    )
                if t_actual < ct:
                    padded = torch.zeros((ct, cfg.hidden_size), dtype=torch.bfloat16)
                    padded[:t_actual] = hx
                    hx_upload = padded
                else:
                    hx_upload = hx
                self._backend.copy_h2d(ws.x, hx_upload)
                h2d_bytes += int(hx_upload.numel() * hx_upload.element_size())
                x_buf = ws.x

            target_out = ws.out if out_buf is None else _validate_handle(
                out_buf, "out_buf", (ct, cfg.hidden_size), "bf16"
            )
            t0 = time.perf_counter()
            res = self._backend.run(
                prog,
                [
                    x_buf,
                    res_w.in_proj_qkv,
                    res_w.in_proj_z,
                    res_w.in_proj_a,
                    res_w.in_proj_b,
                    res_w.conv1d_weight,
                    res_w.a_log,
                    res_w.dt_bias,
                    res_w.norm_weight,
                    res_w.out_proj,
                    b_tril,
                    b_mask,
                    b_eye,
                    b_mdiag,
                    conv_state,
                    recurrent_state,
                    eff_valid_t,
                ],
                [target_out],
            )
            host_ms = (time.perf_counter() - t0) * 1000.0
            d2h_bytes = int(res.copy_bytes_d2h)
            h2d_bytes += int(res.copy_bytes_h2d)
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = target_out
            else:
                full_host = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(ct, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(full_host.numel() * full_host.element_size())
                result_out = full_host[:eff_valid_t].clone()
            stats = self._backend.stats()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=host_ms,
                device_time_ms=res.device_time_ms,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "prefill_chunk",
                    "seq_len": ct,
                    "valid_t": eff_valid_t,
                    "host_launch_count": 1,
                    "inter_layer_h2d_bytes": 0,
                    "inter_layer_d2h_bytes": 0,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
                profile=res.profile,
            )
        finally:
            if owns_w:
                _free_gdn_weights(self._backend, res_w)

    def forward_decode_step(
        self,
        x_t: BufferHandle | HostArray,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
        *,
        conv_state: BufferHandle,
        recurrent_state: BufferHandle,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run one genuine T=1 GDN decode step using the selected variant."""
        self._require_open()
        cfg = self._config
        _validate_handle(conv_state, "conv_state", self._state_spec.conv_shape, "fp32")
        _validate_handle(recurrent_state, "recurrent_state", self._state_spec.recurrent_shape, "fp32")
        self.prepare_decode()
        ws = self._ensure_decode_workspace()
        prog_or_bundle = self._ensure_decode_programs()

        res_w, owns_w = self._resolve_weights(weights)
        try:
            h2d_bytes = 0
            if isinstance(x_t, BufferHandle):
                _validate_handle(x_t, "x_t", (1, cfg.hidden_size), "bf16")
                x_buf = x_t
            else:
                hx = to_host_torch_tensor(x_t, expected_shape=(1, cfg.hidden_size), expected_dtype="bf16")
                self._backend.copy_h2d(ws.x, hx)
                h2d_bytes += int(hx.numel() * hx.element_size())
                x_buf = ws.x

            target_out = ws.out if out_buf is None else _validate_handle(
                out_buf, "out_buf", (1, cfg.hidden_size), "bf16"
            )
            t0 = time.perf_counter()
            if isinstance(prog_or_bundle, _BaselineStagePrograms):
                assert self._baseline_decode_core is not None
                r_qkv = self._backend.run(prog_or_bundle.in_proj_qkv, [x_buf, res_w.in_proj_qkv], [ws.qkv])
                r_z = self._backend.run(prog_or_bundle.in_proj_z, [x_buf, res_w.in_proj_z], [ws.z])
                r_a = self._backend.run(prog_or_bundle.in_proj_ab, [x_buf, res_w.in_proj_a], [ws.a_proj])
                r_b = self._backend.run(prog_or_bundle.in_proj_ab, [x_buf, res_w.in_proj_b], [ws.b_proj])
                r_core = self._baseline_decode_core.run_decode_step(
                    qkv_raw=ws.qkv,
                    a_proj=ws.a_proj,
                    b_proj=ws.b_proj,
                    conv1d_weight=res_w.conv1d_weight,
                    a_log=res_w.a_log,
                    dt_bias=res_w.dt_bias,
                    conv_state=conv_state,
                    recurrent_state=recurrent_state,
                    out_o=ws.o,
                )
                r_norm = self._backend.run(
                    prog_or_bundle.gated_rmsnorm, [ws.o, ws.z, res_w.norm_weight], [ws.y]
                )
                r_out = self._backend.run(prog_or_bundle.out_proj, [ws.y, res_w.out_proj], [target_out])
                run_res_list = (r_qkv, r_z, r_a, r_b, r_core, r_norm, r_out)
                d2h_bytes = sum(int(r.copy_bytes_d2h) for r in run_res_list)
                h2d_bytes += sum(int(r.copy_bytes_h2d) for r in run_res_list)
                dev_ms: float | None = (
                    sum(float(r.device_time_ms) for r in run_res_list if r.device_time_ms is not None)
                    if all(r.device_time_ms is not None for r in run_res_list)
                    else None
                )
                prof = None
                launches = 7
            else:
                res = self._backend.run(
                    prog_or_bundle,
                    [
                        x_buf,
                        res_w.in_proj_qkv,
                        res_w.in_proj_z,
                        res_w.in_proj_a,
                        res_w.in_proj_b,
                        res_w.conv1d_weight,
                        res_w.a_log,
                        res_w.dt_bias,
                        res_w.norm_weight,
                        res_w.out_proj,
                        conv_state,
                        recurrent_state,
                    ],
                    [target_out],
                )
                d2h_bytes = int(res.copy_bytes_d2h)
                h2d_bytes += int(res.copy_bytes_h2d)
                dev_ms = res.device_time_ms
                prof = res.profile
                launches = 1

            host_ms = (time.perf_counter() - t0) * 1000.0
            if return_device_buffer:
                result_out: torch.Tensor | BufferHandle = target_out
            else:
                result_out = to_host_torch_tensor(
                    self._backend.copy_d2h(target_out),
                    expected_shape=(1, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                d2h_bytes += int(result_out.numel() * result_out.element_size())
            stats = self._backend.stats()
            return result_out, ExecutionResult(
                outputs={"out": result_out},
                host_time_ms=host_ms,
                device_time_ms=dev_ms,
                copy_bytes_h2d=h2d_bytes,
                copy_bytes_d2h=d2h_bytes,
                metadata={
                    "mode": "decode_t1",
                    "decode_variant": self._decode_variant,
                    "seq_len": 1,
                    "host_launch_count": launches,
                    "inter_layer_h2d_bytes": 0,
                    "inter_layer_d2h_bytes": 0,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
                profile=prof,
            )
        finally:
            if owns_w:
                _free_gdn_weights(self._backend, res_w)

    def prefill_layer(
        self,
        layer_idx: int,
        x: BufferHandle | HostArray,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
        *,
        conv_state: BufferHandle | None = None,
        recurrent_state: BufferHandle | None = None,
        initial_state: GdnRequestState | None = None,
        valid_t: int | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Execute arbitrary-T GDN prefill using 1-launch composite 64-token chunks (+ valid_t)."""
        self._require_open()
        cfg = self._config
        ct = self._chunk_tokens
        c_buf, r_buf, slot = self._resolve_state_handles(
            layer_idx, conv_state, recurrent_state, initial_state
        )
        res_w, owns_w = self._resolve_weights(weights)
        try:
            if isinstance(x, BufferHandle):
                if not x.is_valid:
                    raise InvalidBufferHandleError("x BufferHandle is invalidated/freed")
                if len(x.shape) != 2 or x.shape[0] <= 0 or x.shape[1] != cfg.hidden_size:
                    raise UnsupportedShapeError(
                        f"x BufferHandle must have shape [T>0, {cfg.hidden_size}], got {tuple(x.shape)}"
                    )
                seq_len = int(x.shape[0])
                if return_device_buffer:
                    if seq_len == 1 and valid_t is None:
                        out, res = self.forward_decode_step(
                            x,
                            res_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            out_buf=out_buf,
                            return_device_buffer=True,
                        )
                        if slot is not None:
                            slot.seq_pos += 1
                        return out, res
                    if seq_len == ct:
                        eff_vt = ct if valid_t is None else valid_t
                        out, res = self.forward_prefill_chunk(
                            x,
                            res_w,
                            conv_state=c_buf,
                            recurrent_state=r_buf,
                            valid_t=eff_vt,
                            out_buf=out_buf,
                            return_device_buffer=True,
                        )
                        if slot is not None:
                            slot.seq_pos += eff_vt
                        return out, res
                    raise UnsupportedShapeError(
                        f"return_device_buffer=True requires T in (1, {ct}), got T={seq_len}"
                    )
                host_x = to_host_torch_tensor(
                    self._backend.copy_d2h(x),
                    expected_shape=(seq_len, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                eff_len = seq_len if valid_t is None else valid_t
                if eff_len < 1 or eff_len > seq_len:
                    raise UnsupportedShapeError(f"valid_t={eff_len} out of [1, {seq_len}]")
                host_x = host_x[:eff_len]
            else:
                if return_device_buffer or out_buf is not None:
                    raise UnsupportedShapeError(
                        "return_device_buffer=True / out_buf requires device BufferHandle x"
                    )
                host_x = to_host_torch_tensor(x, expected_dtype="bf16")
                if host_x.ndim != 2 or host_x.shape[0] <= 0 or host_x.shape[1] != cfg.hidden_size:
                    raise UnsupportedShapeError(
                        f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(host_x.shape)}"
                    )
                eff_len = int(host_x.shape[0]) if valid_t is None else valid_t
                if eff_len < 1 or eff_len > int(host_x.shape[0]):
                    raise UnsupportedShapeError(
                        f"valid_t={eff_len} out of [1, {int(host_x.shape[0])}]"
                    )
                host_x = host_x[:eff_len]

            t0 = time.perf_counter()
            chunks_out: list[torch.Tensor] = []
            h2d_total = 0
            d2h_total = 0
            launch_total = 0
            for off in range(0, eff_len, ct):
                cur_vt = min(ct, eff_len - off)
                chunk_t, res = self.forward_prefill_chunk(
                    host_x[off : off + cur_vt].contiguous(),
                    res_w,
                    conv_state=c_buf,
                    recurrent_state=r_buf,
                    valid_t=cur_vt,
                    return_device_buffer=False,
                )
                assert isinstance(chunk_t, torch.Tensor)
                chunks_out.append(chunk_t)
                h2d_total += int(res.copy_bytes_h2d)
                d2h_total += int(res.copy_bytes_d2h)
                launch_total += int(res.metadata.get("host_launch_count", 1))

            if slot is not None:
                slot.seq_pos += eff_len
            out_full = torch.cat(chunks_out, dim=0)
            stats = self._backend.stats()
            return out_full, ExecutionResult(
                outputs={"out": out_full},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=h2d_total,
                copy_bytes_d2h=d2h_total,
                metadata={
                    "mode": "prefill",
                    "layer_idx": layer_idx,
                    "seq_len": eff_len,
                    "chunk_count": len(chunks_out),
                    "tail_decode_steps": 0,
                    "host_launch_count": launch_total,
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
            )
        except Exception as exc:
            if slot is not None:
                slot.is_valid = False
                slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if owns_w:
                _free_gdn_weights(self._backend, res_w)

    def decode_step_layer(
        self,
        layer_idx: int,
        x_t: BufferHandle | HostArray,
        weights: ResidentGdnWeights | GdnLayerWeights | Mapping[str, torch.Tensor],
        *,
        conv_state: BufferHandle | None = None,
        recurrent_state: BufferHandle | None = None,
        out_buf: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Execute one T=1 GDN decode step for `layer_idx`."""
        self._require_open()
        c_buf, r_buf, slot = self._resolve_state_handles(
            layer_idx, conv_state, recurrent_state, None
        )
        try:
            out, res = self.forward_decode_step(
                x_t,
                weights,
                conv_state=c_buf,
                recurrent_state=r_buf,
                out_buf=out_buf,
                return_device_buffer=return_device_buffer,
            )
            if slot is not None:
                slot.seq_pos += 1
            return out, res
        except Exception as exc:
            if slot is not None:
                slot.is_valid = False
                slot.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def close(self) -> None:
        """Release executor-owned state & scratch buffers without unregistering shared programs."""
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                for slot in self._layer_states.values():
                    for h in (slot.conv_state, slot.recurrent_state):
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
                if self._decode_ws is not None:
                    for h in self._decode_ws.all_handles():
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
                if self._prefill_ws is not None:
                    for h in self._prefill_ws.all_handles():
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
                if self._prefill_constants is not None:
                    for h in self._prefill_constants:
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
        finally:
            self._layer_states.clear()
            self._decode_ws = None
            self._prefill_ws = None
            self._prefill_constants = None
            self._prefill_program = None
            self._decode_program = None
            self._baseline_stage_progs = None
            self._baseline_decode_core = None
            self._registered_handles.clear()
            self._closed = True
            if self._owns_backend:
                self._backend.close()


__all__ = [
    "DEFAULT_GDN_PREFILL_CHUNK_TOKENS",
    "GDN_DECODE_VARIANT_NAMES",
    "GDN_MK2_AUDIT_DIVERGENCES",
    "GdnLayoutPrecisionDivergence",
    "PyPTOGdnCompositeExecutor",
    "alloc_resident_gdn_weights",
    "build_gdn_decode_auto_jit_program",
    "build_gdn_decode_coarse_dag_program",
    "build_gdn_decode_fine_manual_dag_program",
    "build_gdn_prefill_chunk_composite_program",
    "free_resident_gdn_weights",
]
