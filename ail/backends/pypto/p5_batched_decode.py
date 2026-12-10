"""Ascend950 (A5) P5.2 True Batched Decode & Zero-Copy Contiguous Slot State Pool."""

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
    make_rope_inv_freq_tensor,
)
from ail.backends.pypto.attn_runner import validate_attn_a5_config, validate_attn_weight_handles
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
    _AIV_LANES,
    _ceil_align,
    _config_tag as _layer_config_tag,
    _select_dv_tile,
    _validate_gdn_layer_a5_config,
    _validate_handle,
    _validate_resident_norm_weights,
)
from ail.backends.pypto.mlp_norm import _backend_runtime_name, _validate_resident_mlp_weights
from ail.backends.pypto.p5_program_granularity import partition_llla_blocks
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
from ail.models.qwen3_8_gdn.full_state import MIN_P2_MAX_SEQ

MAX_BATCHED_DECODE_SLOTS = A5_CUBE_FRACTAL_ALIGN  # 16 (single A5 Cube M-fractal)

_BATCHED_LLLA_PROGRAM_CACHE: WeakKeyDictionary[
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


def validate_batched_max_slots(max_slots: int) -> int:
    """Validate `1 <= max_slots <= MAX_BATCHED_DECODE_SLOTS` (16)."""
    _validate_positive_int("max_slots", max_slots)
    if max_slots > MAX_BATCHED_DECODE_SLOTS:
        raise UnsupportedShapeError(
            f"Batched decode max_slots must be <= {MAX_BATCHED_DECODE_SLOTS}, got {max_slots}"
        )
    return max_slots


class ContiguousSlotStatePool:
    """Owning contiguous `[max_slots, ...]` device state pools with zero-copy slot subviews."""

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig,
        *,
        max_slots: int,
        max_seq: int,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        if not isinstance(config, Qwen38FullConfig):
            raise TypeError(f"Expected Qwen38FullConfig, got {type(config).__name__}")
        validate_batched_max_slots(max_slots)
        if isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq < MIN_P2_MAX_SEQ:
            raise ValueError(f"max_seq must be an int >= {MIN_P2_MAX_SEQ}, got {max_seq!r}")
        if max_seq > config.max_position_embeddings:
            raise ValueError(
                f"max_seq ({max_seq}) exceeds max_position_embeddings ({config.max_position_embeddings})"
            )

        self._backend = backend
        self._config = config
        self._max_slots = int(max_slots)
        self._max_seq = int(max_seq)
        self._closed = False

        g = config.gdn_config
        hist_rows = g.conv_state_rows
        qkv_w = g.qkv_width
        h_v = g.linear_num_value_heads
        dk = g.linear_key_head_dim
        dv = g.linear_value_head_dim
        hkv = config.num_key_value_heads
        d = config.head_dim

        self._gdn_conv_pools: dict[int, BufferHandle] = {}
        self._gdn_rec_pools: dict[int, BufferHandle] = {}
        self._attn_k_pools: dict[int, BufferHandle] = {}
        self._attn_v_pools: dict[int, BufferHandle] = {}
        self._borrowed_views: dict[int, HybridDeviceState] = {}
        self._dirty_slots: set[int] = set()

        allocated: list[BufferHandle] = []
        try:
            for layer_idx, lt in enumerate(config.layer_types):
                if lt == "linear_attention":
                    conv_pool = backend.alloc_buffer(
                        BufferSpec((self._max_slots, hist_rows, qkv_w), "fp32", "state", zero_init=True),
                        slot_id=layer_idx,
                    )
                    allocated.append(conv_pool)
                    rec_pool = backend.alloc_buffer(
                        BufferSpec((self._max_slots, h_v, dk, dv), "fp32", "state", zero_init=True),
                        slot_id=layer_idx,
                    )
                    allocated.append(rec_pool)
                    self._gdn_conv_pools[layer_idx] = conv_pool
                    self._gdn_rec_pools[layer_idx] = rec_pool
                elif lt == "full_attention":
                    k_pool = backend.alloc_buffer(
                        BufferSpec((self._max_slots, self._max_seq, hkv, d), "bf16", "state", zero_init=True),
                        slot_id=layer_idx,
                    )
                    allocated.append(k_pool)
                    v_pool = backend.alloc_buffer(
                        BufferSpec((self._max_slots, self._max_seq, hkv, d), "bf16", "state", zero_init=True),
                        slot_id=layer_idx,
                    )
                    allocated.append(v_pool)
                    self._attn_k_pools[layer_idx] = k_pool
                    self._attn_v_pools[layer_idx] = v_pool
                else:
                    raise UnsupportedShapeError(f"Unsupported layer_type {lt!r} at layer {layer_idx}")
        except Exception:
            for h in allocated:
                if h.is_valid:
                    try:
                        backend.free_buffer(h)
                    except Exception:
                        pass
            raise

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def config(self) -> Qwen38FullConfig:
        return self._config

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def max_seq(self) -> int:
        return self._max_seq

    @property
    def gdn_conv_pools(self) -> dict[int, BufferHandle]:
        return self._gdn_conv_pools

    @property
    def gdn_rec_pools(self) -> dict[int, BufferHandle]:
        return self._gdn_rec_pools

    @property
    def attn_k_pools(self) -> dict[int, BufferHandle]:
        return self._attn_k_pools

    @property
    def attn_v_pools(self) -> dict[int, BufferHandle]:
        return self._attn_v_pools

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("ContiguousSlotStatePool is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Backend is poisoned: {reason}")

    def _validate_slot_id(self, slot_id: int) -> int:
        if isinstance(slot_id, bool) or not isinstance(slot_id, int):
            raise ValueError(f"slot_id must be int, got {slot_id!r}")
        if slot_id < 0 or slot_id >= self._max_slots:
            raise ValueError(f"slot_id {slot_id} out of range [0, {self._max_slots})")
        return slot_id

    def borrow_slot_state(self, slot_id: int) -> HybridDeviceState:
        """Return a zero-copy `HybridDeviceState` aliasing `slot_id` inside the pool."""
        self._require_open()
        sid = self._validate_slot_id(slot_id)
        existing = self._borrowed_views.get(sid)
        if existing is not None and existing.is_valid:
            return existing
        if existing is not None:
            self.release_slot_state(sid)

        c = self._config
        g = c.gdn_config
        hist_rows = g.conv_state_rows
        qkv_w = g.qkv_width
        h_v = g.linear_num_value_heads
        dk = g.linear_key_head_dim
        dv = g.linear_value_head_dim
        hkv = c.num_key_value_heads
        d = c.head_dim

        conv_slot_shape = (hist_rows, qkv_w)
        rec_slot_shape = (h_v, dk, dv)
        kv_slot_shape = (self._max_seq, hkv, d)
        conv_slot_bytes = hist_rows * qkv_w * 4
        rec_slot_bytes = h_v * dk * dv * 4
        kv_slot_bytes = self._max_seq * hkv * d * 2

        gdn_conv: dict[int, BufferHandle] = {}
        gdn_rec: dict[int, BufferHandle] = {}
        attn_k: dict[int, BufferHandle] = {}
        attn_v: dict[int, BufferHandle] = {}
        created_views: list[BufferHandle] = []
        need_zero = sid in self._dirty_slots
        try:
            for layer_idx, lt in enumerate(c.layer_types):
                if lt == "linear_attention":
                    cb = self._backend.alloc_buffer_view(
                        self._gdn_conv_pools[layer_idx],
                        conv_slot_shape,
                        byte_offset=sid * conv_slot_bytes,
                        role="state",
                        slot_id=sid,
                    )
                    created_views.append(cb)
                    rb = self._backend.alloc_buffer_view(
                        self._gdn_rec_pools[layer_idx],
                        rec_slot_shape,
                        byte_offset=sid * rec_slot_bytes,
                        role="state",
                        slot_id=sid,
                    )
                    created_views.append(rb)
                    if need_zero:
                        self._backend.reset_buffer(cb, 0.0)
                        self._backend.reset_buffer(rb, 0.0)
                    gdn_conv[layer_idx] = cb
                    gdn_rec[layer_idx] = rb
                else:
                    kb = self._backend.alloc_buffer_view(
                        self._attn_k_pools[layer_idx],
                        kv_slot_shape,
                        byte_offset=sid * kv_slot_bytes,
                        role="state",
                        slot_id=sid,
                    )
                    created_views.append(kb)
                    vb = self._backend.alloc_buffer_view(
                        self._attn_v_pools[layer_idx],
                        kv_slot_shape,
                        byte_offset=sid * kv_slot_bytes,
                        role="state",
                        slot_id=sid,
                    )
                    created_views.append(vb)
                    if need_zero:
                        self._backend.reset_buffer(kb, 0.0)
                        self._backend.reset_buffer(vb, 0.0)
                    attn_k[layer_idx] = kb
                    attn_v[layer_idx] = vb
            self._dirty_slots.add(sid)
            st = HybridDeviceState(
                config=c,
                layer_types=c.layer_types,
                max_seq=self._max_seq,
                gdn_conv_states=gdn_conv,
                gdn_recurrent_states=gdn_rec,
                attn_k_caches=attn_k,
                attn_v_caches=attn_v,
                seq_pos=0,
                is_valid=True,
                invalid_reason=None,
            )
            self._borrowed_views[sid] = st
            return st
        except Exception:
            for vh in created_views:
                if vh.is_valid:
                    try:
                        self._backend.free_buffer(vh)
                    except Exception:
                        pass
            raise

    def mark_slot_dirty(self, slot_id: int) -> None:
        self._dirty_slots.add(self._validate_slot_id(slot_id))

    def release_slot_state(self, slot_id: int) -> None:
        """Release borrowed view handles for `slot_id` without freeing backing pool memory."""
        sid = self._validate_slot_id(slot_id)
        st = self._borrowed_views.pop(sid, None)
        if st is None:
            return
        for h in st.all_handles():
            if h.is_valid:
                try:
                    self._backend.free_buffer(h)
                except Exception:
                    pass
        st.is_valid = False
        st.invalid_reason = "released"

    def validate_all_pools_live(self) -> None:
        self._require_open()
        for layer_idx, lt in enumerate(self._config.layer_types):
            if lt == "linear_attention":
                if not self._gdn_conv_pools[layer_idx].is_valid:
                    raise BackendError(f"GDN conv pool invalid at layer {layer_idx}")
                if not self._gdn_rec_pools[layer_idx].is_valid:
                    raise BackendError(f"GDN recurrent pool invalid at layer {layer_idx}")
            else:
                if not self._attn_k_pools[layer_idx].is_valid:
                    raise BackendError(f"Attn K pool invalid at layer {layer_idx}")
                if not self._attn_v_pools[layer_idx].is_valid:
                    raise BackendError(f"Attn V pool invalid at layer {layer_idx}")

    def close(self) -> None:
        """Release all borrowed views and free owning contiguous pool allocations."""
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                for sid in list(self._borrowed_views.keys()):
                    self.release_slot_state(sid)
                for pool_map in (
                    self._gdn_conv_pools,
                    self._gdn_rec_pools,
                    self._attn_k_pools,
                    self._attn_v_pools,
                ):
                    for h in pool_map.values():
                        if h.is_valid:
                            try:
                                self._backend.free_buffer(h)
                            except Exception:
                                pass
        finally:
            self._borrowed_views.clear()
            self._gdn_conv_pools.clear()
            self._gdn_rec_pools.clear()
            self._attn_k_pools.clear()
            self._attn_v_pools.clear()
            self._closed = True


def make_batched_fused_final_norm_lm_head_kernel(
    hidden_size: int,
    vocab_size: int,
    *,
    max_batch: int,
    rms_norm_eps: float = 1e-6,
    zero_centered_rms_norm: bool = True,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build batched 1-launch @pl.jit DAG fusing final RMSNorm and LM Head for `B <= 16`."""
    hs = _validate_aligned_dim("hidden_size", hidden_size)
    _validate_positive_int("vocab_size", vocab_size)
    if vocab_size < 2:
        raise UnsupportedShapeError(f"vocab_size must be >= 2 for A5 BF16 GEMM, got {vocab_size}")
    mb = validate_batched_max_slots(max_batch)
    if isinstance(rms_norm_eps, bool) or not isinstance(rms_norm_eps, (int, float)):
        raise UnsupportedShapeError(f"rms_norm_eps must be float > 0, got {rms_norm_eps!r}")
    eps_f = float(rms_norm_eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise UnsupportedShapeError(f"rms_norm_eps must be finite > 0, got {rms_norm_eps!r}")
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(
            f"batched fused_final_norm_lm_head out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}"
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
        def batched_fused_final_norm_lm_head_aligned(
            x: pl.Tensor[[mb, hs], pl.BF16],
            norm_w: pl.Tensor[[hs], pl.BF16],
            lm_head_w: pl.Tensor[[vocab_size, hs], pl.BF16],
            active_b: pl.Scalar[pl.INT32],
            y: pl.Out[pl.Tensor[[mb, vocab_size], out_pl]],
        ) -> pl.Tensor[[mb, vocab_size], out_pl]:
            ab_idx = pl.cast(active_b, target_type=pl.INDEX)
            normed = pl.create_tensor([mb, hs], dtype=pl.BF16)
            w_2d = pl.reshape(norm_w, [1, hs])
            for b in pl.spmd(mb, name_hint="p5b_fused_final_norm"):
                if b < ab_idx:
                    sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                    for hb in pl.range(n_h_norm):
                        h0 = hb * h_norm_tile
                        xf_r = pl.reshape(
                            pl.cast(x[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                            pl.cast(x[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                        normed[b : b + 1, h0 : h0 + h_norm_tile] = pl.reshape(
                            pl.cast(
                                pl.mul(pl.row_expand_mul(xf_r, inv_rms), scale),
                                target_type=pl.BF16,
                                mode="rint",
                            ),
                            [1, h_norm_tile],
                        )
                else:
                    for hb in pl.range(n_h_norm):
                        h0 = hb * h_norm_tile
                        normed[b : b + 1, h0 : h0 + h_norm_tile] = pl.full(
                            [1, h_norm_tile], dtype=pl.BF16, value=0.0
                        )

            for blk in pl.spmd(
                n_cores,
                name_hint="p5b_fused_lm_head",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                for ni in pl.range(blk, nb, n_cores):
                    n0 = ni * n_tile
                    xv0 = pl.slice(
                        normed, [m_t, k_tile], [0, 0], valid_shape=[mb, k_tile], clamp=True
                    )
                    wv0 = lm_head_w[n0 : n0 + n_tile, 0:k_tile]
                    acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                    for kb in pl.pipeline(1, k_steps, stage=2):
                        k0 = kb * k_tile
                        xv = pl.slice(
                            normed, [m_t, k_tile], [0, k0], valid_shape=[mb, k_tile], clamp=True
                        )
                        wv = lm_head_w[n0 : n0 + n_tile, k0 : k0 + k_tile]
                        acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                    if norm_out == "bf16":
                        res = pl.cast(acc, pl.BF16, mode="rint")
                    else:
                        res = acc
                    y = pl.assemble(y, pl.set_validshape(res, mb, n_tile), [0, n0])
            return y

        return batched_fused_final_norm_lm_head_aligned

    @pl.jit
    def batched_fused_final_norm_lm_head_boundary(
        x: pl.Tensor[[mb, hs], pl.BF16],
        norm_w: pl.Tensor[[hs], pl.BF16],
        lm_head_w: pl.Tensor[[vocab_size, hs], pl.BF16],
        active_b: pl.Scalar[pl.INT32],
        y: pl.Out[pl.Tensor[[mb, vocab_size], out_pl]],
    ) -> pl.Tensor[[mb, vocab_size], out_pl]:
        ab_idx = pl.cast(active_b, target_type=pl.INDEX)
        normed = pl.create_tensor([mb, hs], dtype=pl.BF16)
        w_2d = pl.reshape(norm_w, [1, hs])
        for b in pl.spmd(mb, name_hint="p5b_fused_final_norm"):
            if b < ab_idx:
                sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r = pl.reshape(
                        pl.cast(x[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                        pl.cast(x[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                    normed[b : b + 1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(
                            pl.mul(pl.row_expand_mul(xf_r, inv_rms), scale),
                            target_type=pl.BF16,
                            mode="rint",
                        ),
                        [1, h_norm_tile],
                    )
            else:
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    normed[b : b + 1, h0 : h0 + h_norm_tile] = pl.full(
                        [1, h_norm_tile], dtype=pl.BF16, value=0.0
                    )

        for blk in pl.spmd(
            n_cores,
            name_hint="p5b_fused_lm_head",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            for ni in pl.range(blk, nb, n_cores):
                n0 = ni * n_tile
                n_eff = pl.min(n_tile, vocab_size - n0)
                xv0 = pl.slice(normed, [m_t, k_tile], [0, 0], valid_shape=[mb, k_tile], clamp=True)
                wv0 = pl.slice(
                    lm_head_w, [n_tile, k_tile], [n0, 0], valid_shape=[n_eff, k_tile], clamp=True
                )
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, k_steps, stage=2):
                    k0 = kb * k_tile
                    xv = pl.slice(
                        normed, [m_t, k_tile], [0, k0], valid_shape=[mb, k_tile], clamp=True
                    )
                    wv = pl.slice(
                        lm_head_w, [n_tile, k_tile], [n0, k0], valid_shape=[n_eff, k_tile], clamp=True
                    )
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                if norm_out == "bf16":
                    res = pl.cast(acc, pl.BF16, mode="rint")
                else:
                    res = acc
                y = pl.assemble(y, pl.set_validshape(res, mb, n_eff), [0, n0])
        return y

    return batched_fused_final_norm_lm_head_boundary


def make_batched_attn_layer_decode_inline(
    cfg: Qwen38FullConfig,
    *,
    max_slots: int,
    max_seq: int,
    name_prefix: str = "",
) -> Callable[..., object]:
    """Build reusable @pl.jit.inline subgraph for batched (`B <= max_slots <= 16`) FullAttn decode."""
    validate_attn_a5_config(cfg)
    mb = validate_batched_max_slots(max_slots)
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

    hint_in_norm = f"{name_prefix}batt_in_norm"
    hint_q_proj = f"{name_prefix}batt_q_proj"
    hint_k_proj = f"{name_prefix}batt_k_proj"
    hint_v_proj = f"{name_prefix}batt_v_proj"
    hint_qkn_rope = f"{name_prefix}batt_qkn_rope_kv"
    hint_gqa = f"{name_prefix}batt_gqa"
    hint_o_proj = f"{name_prefix}batt_o_proj_res1"
    hint_post_norm = f"{name_prefix}batt_post_norm"
    hint_ffn_gu = f"{name_prefix}batt_ffn_gu"
    hint_ffn_down = f"{name_prefix}batt_ffn_down_res2"

    @pl.jit.inline
    def _batched_attn_layer_decode_inline(
        x: pl.Tensor[[mb, hs], pl.BF16],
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
        slot_ids: pl.Tensor[[mb], pl.INT32],
        seq_positions: pl.Tensor[[mb], pl.INT32],
        active_b: pl.Scalar[pl.INT32],
        k_pool: pl.Tensor[[mb, max_seq, hkv, d], pl.BF16],
        v_pool: pl.Tensor[[mb, max_seq, hkv, d], pl.BF16],
        out: pl.Tensor[[mb, hs], pl.BF16],
    ) -> tuple[
        pl.Tensor[[mb, max_seq, hkv, d], pl.BF16],
        pl.Tensor[[mb, max_seq, hkv, d], pl.BF16],
        pl.Tensor[[mb, hs], pl.BF16],
    ]:
        ab_idx = pl.cast(active_b, target_type=pl.INDEX)
        normed = pl.create_tensor([mb, hs], dtype=pl.BF16)
        q_gate = pl.create_tensor([mb, qg_w], dtype=pl.BF16)
        k_raw = pl.create_tensor([mb, kv_w], dtype=pl.BF16)
        v_raw = pl.create_tensor([mb, kv_w], dtype=pl.BF16)
        q_rot = pl.create_tensor([mb, hq, d], dtype=pl.BF16)
        attn_o = pl.create_tensor([mb, q_w], dtype=pl.BF16)
        res1 = pl.create_tensor([mb, hs], dtype=pl.BF16)
        normed2 = pl.create_tensor([mb, hs], dtype=pl.BF16)
        ffn_act = pl.create_tensor([mb, inter_dim], dtype=pl.BF16)

        in_w_2d = pl.reshape(in_ln_w, [1, hs])
        for b in pl.spmd(mb, name_hint=hint_in_norm):
            if b < ab_idx:
                sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r = pl.reshape(
                        pl.cast(x[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                        pl.cast(x[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                    normed[b : b + 1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(
                            pl.mul(pl.row_expand_mul(xf_r, inv_rms1), sc1),
                            target_type=pl.BF16,
                            mode="rint",
                        ),
                        [1, h_norm_tile],
                    )
            else:
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    normed[b : b + 1, h0 : h0 + h_norm_tile] = pl.full(
                        [1, h_norm_tile], dtype=pl.BF16, value=0.0
                    )

        for blk in pl.spmd(
            qg_w // n_q,
            name_hint=hint_q_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_q
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[mb, k_hs], clamp=True)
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
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[mb, k_hs], clamp=True),
                    pl.slice(q_proj_w, [n_q, k_hs], [n0, k0], valid_shape=[n_q, k_hs], clamp=True),
                    b_trans=True,
                )
            q_gate = pl.assemble(
                q_gate, pl.set_validshape(pl.cast(acc_q, pl.BF16, mode="rint"), mb, n_q), [0, n0]
            )

        for blk in pl.spmd(
            kv_w // n_kv,
            name_hint=hint_k_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_kv
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[mb, k_hs], clamp=True)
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
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[mb, k_hs], clamp=True),
                    pl.slice(k_proj_w, [n_kv, k_hs], [n0, k0], valid_shape=[n_kv, k_hs], clamp=True),
                    b_trans=True,
                )
            k_raw = pl.assemble(
                k_raw, pl.set_validshape(pl.cast(acc_k, pl.BF16, mode="rint"), mb, n_kv), [0, n0]
            )

        for blk in pl.spmd(
            kv_w // n_kv,
            name_hint=hint_v_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_kv
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[mb, k_hs], clamp=True)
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
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[mb, k_hs], clamp=True),
                    pl.slice(v_proj_w, [n_kv, k_hs], [n0, k0], valid_shape=[n_kv, k_hs], clamp=True),
                    b_trans=True,
                )
            v_raw = pl.assemble(
                v_raw, pl.set_validshape(pl.cast(acc_v, pl.BF16, mode="rint"), mb, n_kv), [0, n0]
            )

        qg_2d = pl.reshape(q_gate, [mb * hq, q_stride])
        k_2d = pl.reshape(k_raw, [mb * hkv, d])
        v_2d = pl.reshape(v_raw, [mb * hkv, d])
        q_rot_2d = pl.reshape(q_rot, [mb * hq, d])
        kc_2d = pl.reshape(k_pool, [mb * max_seq * hkv, d])
        vc_2d = pl.reshape(v_pool, [mb * max_seq * hkv, d])
        qw_2d = pl.reshape(q_norm_w, [1, d])
        kw_2d = pl.reshape(k_norm_w, [1, d])

        for b in pl.spmd(mb, name_hint=hint_qkn_rope):
            if b < ab_idx:
                sid = pl.cast(pl.tensor.read(slot_ids, [b]), target_type=pl.INDEX)
                sp = pl.tensor.read(seq_positions, [b])
                sp_idx = pl.cast(sp, target_type=pl.INDEX)

                qw_f = pl.cast(pl.load(qw_2d, [0, 0], [1, d]), target_type=pl.FP32)
                kw_f = pl.cast(pl.load(kw_2d, [0, 0], [1, d]), target_type=pl.FP32)
                if zero_centered:
                    qw = pl.add(qw_f, 1.0)
                    kw = pl.add(kw_f, 1.0)
                else:
                    qw = qw_f
                    kw = kw_f
                freqs = pl.mul(pl.load(inv_freq, [0, 0], [1, half_rot]), pl.cast(sp, target_type=pl.FP32))
                cos_r = pl.cast(
                    pl.cast(pl.cos(freqs), target_type=pl.BF16, mode="rint"), target_type=pl.FP32
                )
                sin_r = pl.cast(
                    pl.cast(pl.sin(freqs), target_type=pl.BF16, mode="rint"), target_type=pl.FP32
                )

                q_row_base = b * hq
                qf = pl.cast(
                    pl.load(qg_2d, [q_row_base, 0], [hq_pad, d], valid_shape=[hq, d], clamp=True),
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
                    q_rot_2d = pl.store(q_row, [q_row_base + qh, 0], q_rot_2d)

                k_row_base = b * hkv
                kf = pl.cast(
                    pl.load(k_2d, [k_row_base, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True),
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
                kv_dst_row = (sid * max_seq + sp_idx) * hkv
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

                v_t = pl.load(v_2d, [k_row_base, 0], [hkv_pad, d], valid_shape=[hkv, d], clamp=True)
                vc_2d = pl.store(pl.set_validshape(v_t, hkv, d), [kv_dst_row, 0], vc_2d)

        attn_o_2d = pl.reshape(attn_o, [mb * hq, d])
        for work in pl.spmd(
            mb * hkv,
            name_hint=hint_gqa,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            b = work // hkv
            kh = work % hkv
            b_safe = pl.min(b, pl.max(ab_idx - 1, 0))
            sid = pl.cast(pl.tensor.read(slot_ids, [b_safe]), target_type=pl.INDEX)
            sp = pl.tensor.read(seq_positions, [b_safe])
            kv_len = sp + 1
            n_kv_blocks = (kv_len + kv_tile - 1) // kv_tile
            slot_kv_base = sid * max_seq * hkv
            q_head0 = b * hq + kh * grp
            q_head_safe0 = b_safe * hq + kh * grp

            q_blk = pl.create_tile([q_tile, d], dtype=pl.BF16, target_memory=pl.Mem.Mat)
            for qr in pl.range(grp):
                q_blk = pl.gather_row(q_blk, q_rot_2d, [qr, 0], [q_head_safe0 + qr, 0], [1, d])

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
                    src_row = slot_kv_base + k_pos_r * hkv + kh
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
                if b < ab_idx and r0 < grp:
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
                elif r0 < grp:
                    z_tile = pl.tile.full([1, d], dtype=pl.BF16, value=0.0)
                    for rr in pl.range(lane_rows):
                        if r0 + rr < grp:
                            attn_o_2d = pl.store(z_tile, [q_head0 + r0 + rr, 0], attn_o_2d)

        for blk in pl.spmd(
            hs // n_hs,
            name_hint=hint_o_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs
            acc_o = pl.matmul(
                pl.slice(attn_o, [m_t, k_qw], [0, 0], valid_shape=[mb, k_qw], clamp=True),
                pl.slice(o_proj_w, [n_hs, k_qw], [n0, 0], valid_shape=[n_hs, k_qw], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_qw_steps, stage=2):
                k0 = kb * k_qw
                acc_o = pl.matmul_acc(
                    acc_o,
                    pl.slice(attn_o, [m_t, k_qw], [0, k0], valid_shape=[mb, k_qw], clamp=True),
                    pl.slice(o_proj_w, [n_hs, k_qw], [n0, k0], valid_shape=[n_hs, k_qw], clamp=True),
                    b_trans=True,
                )
            rv1 = pl.cast(
                pl.slice(x, [m_t, n_hs], [0, n0], valid_shape=[mb, n_hs], clamp=True),
                target_type=pl.FP32,
            )
            acc_o_bf = pl.cast(pl.cast(acc_o, pl.BF16, mode="rint"), pl.FP32)
            res1 = pl.assemble(
                res1,
                pl.set_validshape(pl.cast(pl.add(acc_o_bf, rv1), pl.BF16, mode="rint"), mb, n_hs),
                [0, n0],
            )

        post_w_2d = pl.reshape(post_ln_w, [1, hs])
        for b in pl.spmd(mb, name_hint=hint_post_norm):
            if b < ab_idx:
                sq_8b = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r2 = pl.reshape(
                        pl.cast(res1[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                        pl.cast(res1[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                    normed2[b : b + 1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(
                            pl.mul(pl.row_expand_mul(xf_r2, inv_rms2), sc2),
                            target_type=pl.BF16,
                            mode="rint",
                        ),
                        [1, h_norm_tile],
                    )
            else:
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    normed2[b : b + 1, h0 : h0 + h_norm_tile] = pl.full(
                        [1, h_norm_tile], dtype=pl.BF16, value=0.0
                    )

        for blk in pl.spmd(
            inter_dim // n_inter,
            name_hint=hint_ffn_gu,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_inter
            xv0 = pl.slice(normed2, [m_t, k_hs], [0, 0], valid_shape=[mb, k_hs], clamp=True)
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
                xv = pl.slice(normed2, [m_t, k_hs], [0, k0], valid_shape=[mb, k_hs], clamp=True)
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
                pl.set_validshape(
                    pl.cast(pl.mul(pl.mul(acc_g, sig_ffn), acc_u), pl.BF16, mode="rint"), mb, n_inter
                ),
                [0, n0],
            )

        for blk in pl.spmd(
            hs // n_hs,
            name_hint=hint_ffn_down,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs
            acc_d = pl.matmul(
                pl.slice(ffn_act, [m_t, k_inter], [0, 0], valid_shape=[mb, k_inter], clamp=True),
                pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_inter_steps, stage=2):
                k0 = kb * k_inter
                acc_d = pl.matmul_acc(
                    acc_d,
                    pl.slice(ffn_act, [m_t, k_inter], [0, k0], valid_shape=[mb, k_inter], clamp=True),
                    pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                    b_trans=True,
                )
            rv2 = pl.cast(
                pl.slice(res1, [m_t, n_hs], [0, n0], valid_shape=[mb, n_hs], clamp=True),
                target_type=pl.FP32,
            )
            out = pl.assemble(
                out,
                pl.set_validshape(pl.cast(pl.add(acc_d, rv2), pl.BF16, mode="rint"), mb, n_hs),
                [0, n0],
            )

        return k_pool, v_pool, out

    return _batched_attn_layer_decode_inline


def make_batched_gdn_layer_decode_inline(
    cfg: Qwen38FullConfig,
    *,
    max_slots: int,
    name_prefix: str = "",
) -> Callable[..., object]:
    """Build reusable @pl.jit.inline subgraph for batched (`B <= max_slots <= 16`) GDN decode."""
    gdn_cfg = _validate_gdn_layer_a5_config(cfg)
    mb = validate_batched_max_slots(max_slots)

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
    n_qkv_dk_blocks = qkv_w // dk

    hint_in_norm = f"{name_prefix}bgdn_in_norm"
    hint_in_qkv = f"{name_prefix}bgdn_in_qkv"
    hint_in_z = f"{name_prefix}bgdn_in_z"
    hint_in_ab = f"{name_prefix}bgdn_in_ab"
    hint_short_conv = f"{name_prefix}bgdn_short_conv"
    hint_qk_norm = f"{name_prefix}bgdn_qk_norm"
    hint_gates = f"{name_prefix}bgdn_gates"
    hint_delta = f"{name_prefix}bgdn_delta"
    hint_gated_rmsnorm = f"{name_prefix}bgdn_gated_rmsnorm"
    hint_out_proj = f"{name_prefix}bgdn_out_proj_res1"
    hint_post_norm = f"{name_prefix}bgdn_post_norm"
    hint_ffn_gu = f"{name_prefix}bgdn_ffn_gu"
    hint_ffn_down = f"{name_prefix}bgdn_ffn_down_res2"

    @pl.jit.inline
    def _batched_gdn_layer_decode_inline(
        x: pl.Tensor[[mb, hs], pl.BF16],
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
        slot_ids: pl.Tensor[[mb], pl.INT32],
        active_b: pl.Scalar[pl.INT32],
        conv_pool: pl.Tensor[[mb, hist_rows, qkv_w], pl.FP32],
        recurrent_pool: pl.Tensor[[mb, h_v, dk, dv], pl.FP32],
        out: pl.Tensor[[mb, hs], pl.BF16],
    ) -> tuple[
        pl.Tensor[[mb, hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[mb, h_v, dk, dv], pl.FP32],
        pl.Tensor[[mb, hs], pl.BF16],
    ]:
        ab_idx = pl.cast(active_b, target_type=pl.INDEX)
        normed = pl.create_tensor([mb, hs], dtype=pl.BF16)
        qkv_raw = pl.create_tensor([mb, qkv_w], dtype=pl.FP32)
        z_raw = pl.create_tensor([mb, val_w], dtype=pl.FP32)
        a_raw = pl.create_tensor([mb, h_v], dtype=pl.FP32)
        b_raw = pl.create_tensor([mb, h_v], dtype=pl.FP32)
        qkv_conv = pl.create_tensor([mb, n_qkv_dk_blocks, dk], dtype=pl.FP32)
        q_norm = pl.create_tensor([mb, hg, dk], dtype=pl.FP32)
        k_norm = pl.create_tensor([mb, hg, dk], dtype=pl.FP32)
        beta_t = pl.create_tensor([mb, h_v], dtype=pl.FP32)
        g_t = pl.create_tensor([mb, h_v], dtype=pl.FP32)
        gdn_o = pl.create_tensor([mb, val_w], dtype=pl.FP32)
        gdn_y = pl.create_tensor([mb, val_w], dtype=pl.BF16)
        res1 = pl.create_tensor([mb, hs], dtype=pl.BF16)
        normed2 = pl.create_tensor([mb, hs], dtype=pl.BF16)
        ffn_act = pl.create_tensor([mb, inter_dim], dtype=pl.BF16)

        in_w_2d = pl.reshape(in_ln_w, [1, hs])
        for b in pl.spmd(mb, name_hint=hint_in_norm):
            if b < ab_idx:
                sq_8 = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r = pl.reshape(
                        pl.cast(x[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                        pl.cast(x[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                    normed[b : b + 1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(
                            pl.mul(pl.row_expand_mul(xf_r, inv_rms1), sc1),
                            target_type=pl.BF16,
                            mode="rint",
                        ),
                        [1, h_norm_tile],
                    )
            else:
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    normed[b : b + 1, h0 : h0 + h_norm_tile] = pl.full(
                        [1, h_norm_tile], dtype=pl.BF16, value=0.0
                    )

        for blk in pl.spmd(
            qkv_w // n_qkv,
            name_hint=hint_in_qkv,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_qkv
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[mb, k_hs], clamp=True)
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
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[mb, k_hs], clamp=True),
                    pl.slice(w_qkv, [n_qkv, k_hs], [n0, k0], valid_shape=[n_qkv, k_hs], clamp=True),
                    b_trans=True,
                )
            qkv_raw = pl.assemble(qkv_raw, pl.set_validshape(acc_qkv, mb, n_qkv), [0, n0])

        for blk in pl.spmd(
            val_w // n_val,
            name_hint=hint_in_z,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_val
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[mb, k_hs], clamp=True)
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
                    pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[mb, k_hs], clamp=True),
                    pl.slice(w_z, [n_val, k_hs], [n0, k0], valid_shape=[n_val, k_hs], clamp=True),
                    b_trans=True,
                )
            z_raw = pl.assemble(z_raw, pl.set_validshape(acc_z, mb, n_val), [0, n0])

        for blk in pl.spmd(
            n_hv_16,
            name_hint=hint_in_ab,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * h_ab_tile
            xv0 = pl.slice(normed, [m_t, k_hs], [0, 0], valid_shape=[mb, k_hs], clamp=True)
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
                xv = pl.slice(normed, [m_t, k_hs], [0, k0], valid_shape=[mb, k_hs], clamp=True)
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
            a_raw = pl.assemble(a_raw, pl.set_validshape(acc_a, mb, h_ab_tile), [0, n0])
            b_raw = pl.assemble(b_raw, pl.set_validshape(acc_b, mb, h_ab_tile), [0, n0])

        w_2d = pl.reshape(conv1d_weight, [qkv_w, k_conv])
        conv_pool_2d = pl.reshape(conv_pool, [mb * hist_rows, qkv_w])
        qkv_conv_2d = pl.reshape(qkv_conv, [mb * n_qkv_dk_blocks, dk])
        for blk in pl.spmd(n_qkv_dk_blocks, name_hint=hint_short_conv):
            c0 = blk * dk
            w_tile = pl.load(w_2d, [c0, 0], [dk, k_conv_pad], valid_shape=[dk, k_conv], clamp=True)
            w_t = pl.tile.transpose(pl.tile.cast(w_tile, pl.FP32), 0, 1)
            for b in pl.range(mb):
                if b < ab_idx:
                    sid = pl.cast(pl.tensor.read(slot_ids, [b]), target_type=pl.INDEX)
                    cs_row = sid * hist_rows
                    hist_buf = pl.load(conv_pool_2d, [cs_row, c0], [hist_rows, dk])
                    x_cur = pl.load(qkv_raw, [b, c0], [1, dk])
                    acc_c = pl.tile.full([1, dk], dtype=pl.FP32, value=0.0)
                    for j in pl.unroll(hist_rows):
                        acc_c = pl.tile.add(
                            acc_c,
                            pl.tile.mul(
                                pl.tile.slice(hist_buf, [1, dk], [j, 0]),
                                pl.tile.slice(w_t, [1, dk], [j, 0]),
                            ),
                        )
                    acc_c = pl.tile.add(
                        acc_c, pl.tile.mul(x_cur, pl.tile.slice(w_t, [1, dk], [hist_rows, 0]))
                    )
                    if hist_rows > 1:
                        conv_pool_2d = pl.store(
                            pl.tile.slice(hist_buf, [hist_rows - 1, dk], [1, 0]),
                            [cs_row, c0],
                            conv_pool_2d,
                        )
                    conv_pool_2d = pl.store(x_cur, [cs_row + hist_rows - 1, c0], conv_pool_2d)
                    den = pl.tile.add(pl.tile.exp(pl.tile.neg(acc_c)), 1.0)
                    silu = pl.tile.mul(acc_c, pl.tile.recip(den, high_precision=True))
                    qkv_conv_2d = pl.store(silu, [b * n_qkv_dk_blocks + blk, 0], qkv_conv_2d)

        q_norm_2d = pl.reshape(q_norm, [mb * hg, dk])
        k_norm_2d = pl.reshape(k_norm, [mb * hg, dk])
        for b in pl.spmd(mb, name_hint=hint_qk_norm):
            if b < ab_idx:
                base = b * n_qkv_dk_blocks
                qf = pl.load(
                    qkv_conv_2d, [base, 0], [hg_pad_gdn, dk_pad_gdn], valid_shape=[hg, dk], clamp=True
                )
                q_inv = pl.tile.rsqrt(
                    pl.tile.adds(
                        pl.tile.row_sum(
                            pl.tile.mul(qf, qf), pl.tile.create([hg_pad_gdn, dk_pad_gdn], pl.FP32)
                        ),
                        eps_f,
                    ),
                    pl.tile.create([hg_pad_gdn, 1], pl.FP32),
                    high_precision=True,
                )
                q_norm_2d = pl.store(
                    pl.tile.mul(pl.tile.row_expand_mul(qf, q_inv), scale_gdn), [b * hg, 0], q_norm_2d
                )

                kf = pl.load(
                    qkv_conv_2d,
                    [base + hg, 0],
                    [hg_pad_gdn, dk_pad_gdn],
                    valid_shape=[hg, dk],
                    clamp=True,
                )
                k_inv = pl.tile.rsqrt(
                    pl.tile.adds(
                        pl.tile.row_sum(
                            pl.tile.mul(kf, kf), pl.tile.create([hg_pad_gdn, dk_pad_gdn], pl.FP32)
                        ),
                        eps_f,
                    ),
                    pl.tile.create([hg_pad_gdn, 1], pl.FP32),
                    high_precision=True,
                )
                k_norm_2d = pl.store(pl.tile.row_expand_mul(kf, k_inv), [b * hg, 0], k_norm_2d)

        a_log_2d = pl.reshape(a_log, [1, h_v])
        dt_bias_2d = pl.reshape(dt_bias, [1, h_v])
        for b in pl.spmd(mb, name_hint=hint_gates):
            if b < ab_idx:
                log_row = pl.tile.cast(
                    pl.load(a_log_2d, [0, 0], [1, h_pad_gdn], valid_shape=[1, h_v], clamp=True), pl.FP32
                )
                bias_row = pl.tile.cast(
                    pl.load(dt_bias_2d, [0, 0], [1, h_pad_gdn], valid_shape=[1, h_v], clamp=True), pl.FP32
                )
                decay_row = pl.tile.neg(pl.tile.exp(log_row))
                bf = pl.load(b_raw, [b, 0], [1, h_pad_gdn], valid_shape=[1, h_v], clamp=True)
                beta_t = pl.store(
                    pl.tile.recip(pl.tile.add(pl.tile.exp(pl.tile.neg(bf)), 1.0), high_precision=True),
                    [b, 0],
                    beta_t,
                )
                af = pl.load(a_raw, [b, 0], [1, h_pad_gdn], valid_shape=[1, h_v], clamp=True)
                shifted = pl.tile.add(af, bias_row)
                zero_h = pl.tile.full([1, h_pad_gdn], dtype=pl.FP32, value=0.0)
                soft = pl.tile.add(
                    pl.tile.maximum(shifted, zero_h),
                    pl.tile.log(
                        pl.tile.add(pl.tile.exp(pl.tile.neg(pl.tile.abs(shifted))), 1.0),
                        high_precision=True,
                    ),
                )
                g_t = pl.store(pl.tile.mul(soft, decay_row), [b, 0], g_t)

        state_2d = pl.reshape(recurrent_pool, [mb * h_v * dk, dv])
        for work in pl.spmd(mb * h_v * n_v_tiles_dec, name_hint=hint_delta):
            b = work // (h_v * n_v_tiles_dec)
            rem = work % (h_v * n_v_tiles_dec)
            hh = rem // n_v_tiles_dec
            vt = rem % n_v_tiles_dec
            if b < ab_idx:
                v0 = vt * dv_tile_dec
                kh = hh // grp
                sid = pl.cast(pl.tensor.read(slot_ids, [b]), target_type=pl.INDEX)
                s_row = (sid * h_v + hh) * dk
                s_tile = state_2d[s_row : s_row + dk, v0 : v0 + dv_tile_dec]
                g_val = pl.read(g_t, [b, hh])
                b_val = pl.read(beta_t, [b, hh])
                decay_s = pl.read(pl.exp(pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), g_val)), [0, 0])
                s_dec = pl.mul(s_tile, decay_s)
                k_row_idx = b * hg + kh
                k_mat = pl.transpose(
                    pl.col_expand(
                        pl.full([dv_tile_dec, dk], dtype=pl.FP32, value=0.0),
                        k_norm_2d[k_row_idx : k_row_idx + 1, 0:dk],
                    ),
                    0,
                    1,
                )
                v_pred = pl.col_sum(pl.mul(s_dec, k_mat))
                v_col_off = hh * dv + v0
                if dv == dk:
                    v_row_idx = b * n_qkv_dk_blocks + 2 * hg + hh
                    v_tile = qkv_conv_2d[v_row_idx : v_row_idx + 1, v0 : v0 + dv_tile_dec]
                else:
                    v_slice = pl.reshape(
                        qkv_conv_2d[b * n_qkv_dk_blocks + 2 * hg : (b + 1) * n_qkv_dk_blocks, 0:dk],
                        [1, val_w],
                    )
                    v_tile = v_slice[0:1, v_col_off : v_col_off + dv_tile_dec]
                delta = pl.mul(pl.sub(v_tile, v_pred), b_val)
                s_new = pl.add(s_dec, pl.col_expand_mul(k_mat, delta))
                state_2d[s_row : s_row + dk, v0 : v0 + dv_tile_dec] = s_new
                q_row_idx = b * hg + kh
                q_mat = pl.transpose(
                    pl.col_expand(
                        pl.full([dv_tile_dec, dk], dtype=pl.FP32, value=0.0),
                        q_norm_2d[q_row_idx : q_row_idx + 1, 0:dk],
                    ),
                    0,
                    1,
                )
                gdn_o[b : b + 1, v_col_off : v_col_off + dv_tile_dec] = pl.col_sum(pl.mul(s_new, q_mat))

        for b in pl.spmd(mb, name_hint=hint_gated_rmsnorm):
            if b < ab_idx:
                w_gr = pl.cast(pl.reshape(norm_w[:], [1, dv]), target_type=pl.FP32)
                of = pl.reshape(gdn_o[b : b + 1, :], [h_v, dv])
                inv_rms_gr = pl.rsqrt(
                    pl.add(pl.mul(pl.row_sum(pl.mul(of, of)), inv_dv), eps_f), high_precision=True
                )
                weighted = pl.col_expand_mul(pl.row_expand_mul(of, inv_rms_gr), w_gr)
                zf = pl.reshape(z_raw[b : b + 1, :], [h_v, dv])
                gate_gr = pl.mul(zf, pl.recip(pl.add(pl.exp(pl.neg(zf)), 1.0), high_precision=True))
                gdn_y[b : b + 1, :] = pl.reshape(
                    pl.cast(pl.mul(weighted, gate_gr), target_type=pl.BF16, mode="rint"), [1, val_w]
                )
            else:
                gdn_y[b : b + 1, :] = pl.full([1, val_w], dtype=pl.BF16, value=0.0)

        for blk in pl.spmd(
            hs // n_hs,
            name_hint=hint_out_proj,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs
            acc_o = pl.matmul(
                pl.slice(gdn_y, [m_t, k_val], [0, 0], valid_shape=[mb, k_val], clamp=True),
                pl.slice(w_out_proj, [n_hs, k_val], [n0, 0], valid_shape=[n_hs, k_val], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_val_steps, stage=2):
                k0 = kb * k_val
                acc_o = pl.matmul_acc(
                    acc_o,
                    pl.slice(gdn_y, [m_t, k_val], [0, k0], valid_shape=[mb, k_val], clamp=True),
                    pl.slice(w_out_proj, [n_hs, k_val], [n0, k0], valid_shape=[n_hs, k_val], clamp=True),
                    b_trans=True,
                )
            rv1 = pl.cast(
                pl.slice(x, [m_t, n_hs], [0, n0], valid_shape=[mb, n_hs], clamp=True),
                target_type=pl.FP32,
            )
            acc_o_bf = pl.cast(pl.cast(acc_o, pl.BF16, mode="rint"), pl.FP32)
            res1 = pl.assemble(
                res1,
                pl.set_validshape(pl.cast(pl.add(acc_o_bf, rv1), pl.BF16, mode="rint"), mb, n_hs),
                [0, n0],
            )

        post_w_2d = pl.reshape(post_ln_w, [1, hs])
        for b in pl.spmd(mb, name_hint=hint_post_norm):
            if b < ab_idx:
                sq_8b = pl.full([1, sub_rows], dtype=pl.FP32, value=0.0)
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    xf_r2 = pl.reshape(
                        pl.cast(res1[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                        pl.cast(res1[b : b + 1, h0 : h0 + h_norm_tile], target_type=pl.FP32),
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
                    normed2[b : b + 1, h0 : h0 + h_norm_tile] = pl.reshape(
                        pl.cast(
                            pl.mul(pl.row_expand_mul(xf_r2, inv_rms2), sc2),
                            target_type=pl.BF16,
                            mode="rint",
                        ),
                        [1, h_norm_tile],
                    )
            else:
                for hb in pl.range(n_h_norm):
                    h0 = hb * h_norm_tile
                    normed2[b : b + 1, h0 : h0 + h_norm_tile] = pl.full(
                        [1, h_norm_tile], dtype=pl.BF16, value=0.0
                    )

        for blk in pl.spmd(
            inter_dim // n_inter,
            name_hint=hint_ffn_gu,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_inter
            xv0 = pl.slice(normed2, [m_t, k_hs], [0, 0], valid_shape=[mb, k_hs], clamp=True)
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
                xv = pl.slice(normed2, [m_t, k_hs], [0, k0], valid_shape=[mb, k_hs], clamp=True)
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
                pl.set_validshape(
                    pl.cast(pl.mul(pl.mul(acc_g, sig_ffn), acc_u), pl.BF16, mode="rint"), mb, n_inter
                ),
                [0, n0],
            )

        for blk in pl.spmd(
            hs // n_hs,
            name_hint=hint_ffn_down,
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            n0 = blk * n_hs
            acc_d = pl.matmul(
                pl.slice(ffn_act, [m_t, k_inter], [0, 0], valid_shape=[mb, k_inter], clamp=True),
                pl.slice(w_down, [n_hs, k_inter], [n0, 0], valid_shape=[n_hs, k_inter], clamp=True),
                b_trans=True,
                out_dtype=pl.FP32,
            )
            for kb in pl.pipeline(1, k_inter_steps, stage=2):
                k0 = kb * k_inter
                acc_d = pl.matmul_acc(
                    acc_d,
                    pl.slice(ffn_act, [m_t, k_inter], [0, k0], valid_shape=[mb, k_inter], clamp=True),
                    pl.slice(w_down, [n_hs, k_inter], [n0, k0], valid_shape=[n_hs, k_inter], clamp=True),
                    b_trans=True,
                )
            rv2 = pl.cast(
                pl.slice(res1, [m_t, n_hs], [0, n0], valid_shape=[mb, n_hs], clamp=True),
                target_type=pl.FP32,
            )
            out = pl.assemble(
                out,
                pl.set_validshape(pl.cast(pl.add(acc_d, rv2), pl.BF16, mode="rint"), mb, n_hs),
                [0, n0],
            )

        return conv_pool, recurrent_pool, out

    return _batched_gdn_layer_decode_inline


def make_batched_llla_block_decode_kernel(
    cfg: Qwen38FullConfig,
    *,
    max_slots: int,
    max_seq: int,
) -> Callable[..., object]:
    """Build 1-launch @pl.jit DAG for batched (`1 <= active_b <= max_slots <= 16`) 4-layer LLLA."""
    mb = validate_batched_max_slots(max_slots)
    _validate_positive_int("max_seq", max_seq)
    gdn0_fn = make_batched_gdn_layer_decode_inline(cfg, max_slots=mb, name_prefix="bllla0_")
    gdn1_fn = make_batched_gdn_layer_decode_inline(cfg, max_slots=mb, name_prefix="bllla1_")
    gdn2_fn = make_batched_gdn_layer_decode_inline(cfg, max_slots=mb, name_prefix="bllla2_")
    attn3_fn = make_batched_attn_layer_decode_inline(
        cfg, max_slots=mb, max_seq=max_seq, name_prefix="bllla3_"
    )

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
    def batched_llla_block_decode(
        x: pl.Tensor[[mb, hs], pl.BF16],
        slot_ids: pl.Tensor[[mb], pl.INT32],
        seq_positions: pl.Tensor[[mb], pl.INT32],
        active_b: pl.Scalar[pl.INT32],
        # GDN Layer 0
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
        g0_conv_pool: pl.InOut[pl.Tensor[[mb, hist_rows, qkv_w], pl.FP32]],
        g0_rec_pool: pl.InOut[pl.Tensor[[mb, h_v, dk, dv], pl.FP32]],
        # GDN Layer 1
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
        g1_conv_pool: pl.InOut[pl.Tensor[[mb, hist_rows, qkv_w], pl.FP32]],
        g1_rec_pool: pl.InOut[pl.Tensor[[mb, h_v, dk, dv], pl.FP32]],
        # GDN Layer 2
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
        g2_conv_pool: pl.InOut[pl.Tensor[[mb, hist_rows, qkv_w], pl.FP32]],
        g2_rec_pool: pl.InOut[pl.Tensor[[mb, h_v, dk, dv], pl.FP32]],
        # FullAttn Layer 3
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
        a_k_pool: pl.InOut[pl.Tensor[[mb, max_seq, hkv, d], pl.BF16]],
        a_v_pool: pl.InOut[pl.Tensor[[mb, max_seq, hkv, d], pl.BF16]],
        out: pl.Out[pl.Tensor[[mb, hs], pl.BF16]],
    ) -> tuple[
        pl.Tensor[[mb, hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[mb, h_v, dk, dv], pl.FP32],
        pl.Tensor[[mb, hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[mb, h_v, dk, dv], pl.FP32],
        pl.Tensor[[mb, hist_rows, qkv_w], pl.FP32],
        pl.Tensor[[mb, h_v, dk, dv], pl.FP32],
        pl.Tensor[[mb, max_seq, hkv, d], pl.BF16],
        pl.Tensor[[mb, max_seq, hkv, d], pl.BF16],
        pl.Tensor[[mb, hs], pl.BF16],
    ]:
        h1 = pl.create_tensor([mb, hs], dtype=pl.BF16)
        h2 = pl.create_tensor([mb, hs], dtype=pl.BF16)
        h3 = pl.create_tensor([mb, hs], dtype=pl.BF16)

        g0_conv_pool, g0_rec_pool, h1 = gdn0_fn(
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
            slot_ids,
            active_b,
            g0_conv_pool,
            g0_rec_pool,
            h1,
        )
        g1_conv_pool, g1_rec_pool, h2 = gdn1_fn(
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
            slot_ids,
            active_b,
            g1_conv_pool,
            g1_rec_pool,
            h2,
        )
        g2_conv_pool, g2_rec_pool, h3 = gdn2_fn(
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
            slot_ids,
            active_b,
            g2_conv_pool,
            g2_rec_pool,
            h3,
        )
        a_k_pool, a_v_pool, out = attn3_fn(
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
            slot_ids,
            seq_positions,
            active_b,
            a_k_pool,
            a_v_pool,
            out,
        )
        return (
            g0_conv_pool,
            g0_rec_pool,
            g1_conv_pool,
            g1_rec_pool,
            g2_conv_pool,
            g2_rec_pool,
            a_k_pool,
            a_v_pool,
            out,
        )

    return batched_llla_block_decode


def batched_llla_block_program_id(
    cfg: Qwen38FullConfig,
    *,
    max_slots: int,
    max_seq: int,
    runtime: str,
) -> str:
    """Return canonical ProgramSpec.program_id for batched LLLA block decode."""
    ltag = _layer_config_tag(cfg)
    return f"p5_batched_llla_dec_{ltag}_b{max_slots}_ms{max_seq}_rt_{runtime}"


def batched_fused_head_program_id(
    cfg: Qwen38FullConfig,
    *,
    max_slots: int,
    out_dtype: str,
    runtime: str,
) -> str:
    """Return canonical ProgramSpec.program_id for batched fused final RMSNorm + LM Head."""
    zc_flag = 1 if cfg.zero_centered_rmsnorm else 0
    dt = normalize_dtype_name(out_dtype)
    return (
        f"p5_batched_fused_head_b{max_slots}_h{cfg.hidden_size}_v{cfg.vocab_size}"
        f"_zc{zc_flag}_{dt}_rt_{runtime}"
    )


@dataclass(frozen=True)
class _BatchedLLLAIOBuffers:
    token_ids: BufferHandle
    slot_ids: BufferHandle
    seq_positions: BufferHandle
    hidden_a: BufferHandle
    hidden_b: BufferHandle
    logits_batch: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (
            self.token_ids,
            self.slot_ids,
            self.seq_positions,
            self.hidden_a,
            self.hidden_b,
            self.logits_batch,
        )


class PyPTOBatchedLLLAExecutor:
    """Executor for P5.2 True Batched Decode (`1 <= B <= max_slots <= 16`) on `percounter`."""

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig,
        *,
        max_slots: int,
        max_seq: int = 256,
        runtime: str | None = None,
        lm_head_out_dtype: str = "bf16",
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        if not isinstance(config, Qwen38FullConfig):
            raise TypeError(f"Expected Qwen38FullConfig, got {type(config).__name__}")
        validate_batched_max_slots(max_slots)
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
                f"PyPTOBatchedLLLAExecutor requires runtime='percounter', got {req_rt!r}"
            )
        backend_rt = _backend_runtime_name(backend)
        if backend_rt != req_rt:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match requested runtime {req_rt!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOBatchedLLLAExecutor on poisoned backend")

        out_dt = normalize_dtype_name(lm_head_out_dtype)
        if out_dt not in ("bf16", "fp32"):
            raise UnsupportedShapeError(f"lm_head_out_dtype must be 'bf16' or 'fp32', got {out_dt!r}")

        self._backend = backend
        self._config = config
        self._max_slots = int(max_slots)
        self._max_seq = int(max_seq)
        self._runtime = req_rt
        self._lm_head_out_dtype = out_dt
        self._owns_backend = bool(owns_backend)
        self._closed = False

        self._inv_freq: BufferHandle | None = None
        self._io_buffers: _BatchedLLLAIOBuffers | None = None
        self._batched_llla_progs: dict[int, CompiledProgramHandle] = {}
        self._batched_head_prog: CompiledProgramHandle | None = None

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def max_seq(self) -> int:
        return self._max_seq

    @property
    def lm_head_out_dtype(self) -> str:
        return self._lm_head_out_dtype

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOBatchedLLLAExecutor is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Backend is poisoned: {reason}")

    def _get_or_compile(
        self,
        spec: ProgramSpec,
        build_fn: Callable[[], Callable[..., object]],
        build_samples: Callable[[], tuple[object, ...]],
    ) -> CompiledProgramHandle:
        cache = _BATCHED_LLLA_PROGRAM_CACHE.get(self._backend)
        if cache is None:
            cache = WeakValueDictionary()
            _BATCHED_LLLA_PROGRAM_CACHE[self._backend] = cache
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

    def ensure_io_buffers(self) -> _BatchedLLLAIOBuffers:
        """Allocate reusable `[max_slots, ...]` batch input/activation/logits buffers."""
        if self._io_buffers is not None and all(h.is_valid for h in self._io_buffers.all_handles()):
            return self._io_buffers
        mb = self._max_slots
        hs = self._config.hidden_size
        vocab = self._config.vocab_size
        allocated: list[BufferHandle] = []
        try:
            tids = self._backend.alloc_buffer(BufferSpec((mb,), "int32", "io", zero_init=True))
            allocated.append(tids)
            sids = self._backend.alloc_buffer(BufferSpec((mb,), "int32", "io", zero_init=True))
            allocated.append(sids)
            spos = self._backend.alloc_buffer(BufferSpec((mb,), "int32", "io", zero_init=True))
            allocated.append(spos)
            ha = self._backend.alloc_buffer(BufferSpec((mb, hs), "bf16", "io", zero_init=False))
            allocated.append(ha)
            hb = self._backend.alloc_buffer(BufferSpec((mb, hs), "bf16", "io", zero_init=False))
            allocated.append(hb)
            hl = self._backend.alloc_buffer(
                BufferSpec((mb, vocab), self._lm_head_out_dtype, "io", zero_init=True)
            )
            allocated.append(hl)
            self._io_buffers = _BatchedLLLAIOBuffers(tids, sids, spos, ha, hb, hl)
            return self._io_buffers
        except Exception:
            for h in allocated:
                if h.is_valid:
                    try:
                        self._backend.free_buffer(h)
                    except Exception:
                        pass
            raise

    def _build_batched_llla_sample_args(self, max_seq: int) -> tuple[object, ...]:
        mb = self._max_slots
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

        args: list[object] = [
            torch.empty((mb, hs), dtype=torch.bfloat16),
            torch.empty((mb,), dtype=torch.int32),
            torch.empty((mb,), dtype=torch.int32),
            1,
        ]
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
                    torch.empty((mb, hist_rows, qkv_w), dtype=torch.float32),
                    torch.empty((mb, h_v, dk, dv), dtype=torch.float32),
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
                torch.empty((mb, max_seq, hkv, d), dtype=torch.bfloat16),
                torch.empty((mb, max_seq, hkv, d), dtype=torch.bfloat16),
                torch.empty((mb, hs), dtype=torch.bfloat16),
            ]
        )
        return tuple(args)

    def _ensure_batched_llla_prog(self, max_seq: int | None = None) -> CompiledProgramHandle:
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        cached = self._batched_llla_progs.get(ms)
        if cached is not None and cached.is_registered:
            return cached
        c = self._config
        mb = self._max_slots
        spec = ProgramSpec(
            program_id=batched_llla_block_program_id(c, max_slots=mb, max_seq=ms, runtime=self._runtime),
            kernel_name="batched_llla_block_decode",
            dtype="bf16",
            shape_bucket=(mb, c.hidden_size, c.intermediate_size),
            extra_key=(f"rt={self._runtime}", f"b={mb}", f"ms={ms}", "p5_batched_llla_dec"),
        )
        handle = self._get_or_compile(
            spec,
            lambda: make_batched_llla_block_decode_kernel(c, max_slots=mb, max_seq=ms),
            lambda: self._build_batched_llla_sample_args(ms),
        )
        self._batched_llla_progs[ms] = handle
        return handle

    def _ensure_batched_head_prog(self) -> CompiledProgramHandle:
        if self._batched_head_prog is not None and self._batched_head_prog.is_registered:
            return self._batched_head_prog
        c = self._config
        mb = self._max_slots
        zc_flag = 1 if c.zero_centered_rmsnorm else 0
        spec = ProgramSpec(
            program_id=batched_fused_head_program_id(
                c, max_slots=mb, out_dtype=self._lm_head_out_dtype, runtime=self._runtime
            ),
            kernel_name="batched_fused_final_norm_lm_head",
            dtype="bf16",
            shape_bucket=(mb, c.hidden_size, c.vocab_size),
            extra_key=(
                f"rt={self._runtime}",
                f"b={mb}",
                f"zc={zc_flag}",
                f"out={self._lm_head_out_dtype}",
                "p5_batched_fused_head",
            ),
        )
        out_torch = torch.float32 if self._lm_head_out_dtype == "fp32" else torch.bfloat16
        handle = self._get_or_compile(
            spec,
            lambda: make_batched_fused_final_norm_lm_head_kernel(
                c.hidden_size,
                c.vocab_size,
                max_batch=mb,
                rms_norm_eps=c.rms_norm_eps,
                zero_centered_rms_norm=c.zero_centered_rmsnorm,
                out_dtype=self._lm_head_out_dtype,
            ),
            lambda: (
                torch.empty((mb, c.hidden_size), dtype=torch.bfloat16),
                torch.empty((c.hidden_size,), dtype=torch.bfloat16),
                torch.empty((c.vocab_size, c.hidden_size), dtype=torch.bfloat16),
                1,
                torch.empty((mb, c.vocab_size), dtype=out_torch),
            ),
        )
        self._batched_head_prog = handle
        return handle

    def prepare(self, *, max_seq: int | None = None) -> None:
        """Compile and register batched LLLA decode & batched fused head programs."""
        self._require_open()
        ms = self._max_seq if max_seq is None else _validate_positive_int("max_seq", max_seq)
        if ms > self._config.max_position_embeddings:
            raise UnsupportedShapeError(
                f"max_seq ({ms}) exceeds max_position_embeddings ({self._config.max_position_embeddings})"
            )
        self._ensure_inv_freq()
        self.ensure_io_buffers()
        self._ensure_batched_llla_prog(ms)
        self._ensure_batched_head_prog()

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        """Return currently registered batched decode programs."""
        out: dict[str, CompiledProgramHandle] = {}
        for ms, prog in sorted(self._batched_llla_progs.items()):
            if prog.is_registered:
                key = (
                    f"p5_batched_llla_b{self._max_slots}"
                    if ms == self._max_seq
                    else f"p5_batched_llla_b{self._max_slots}_ms{ms}"
                )
                out[key] = prog
        if self._batched_head_prog is not None and self._batched_head_prog.is_registered:
            out[f"p5_batched_fused_head_b{self._max_slots}"] = self._batched_head_prog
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

    def forward_batched_llla_blocks(
        self,
        x_buf: BufferHandle,
        layer_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
        pool: ContiguousSlotStatePool,
        *,
        slot_ids_buf: BufferHandle,
        seq_positions_buf: BufferHandle,
        active_b: int,
        out_buf: BufferHandle | None = None,
    ) -> tuple[BufferHandle, ExecutionResult]:
        """Run all batched 4-layer LLLA decode blocks in `N // 4` launches (`0` inter-layer copy)."""
        self._require_open()
        pool.validate_all_pools_live()
        if pool.max_slots != self._max_slots:
            raise UnsupportedShapeError(
                f"Pool max_slots={pool.max_slots} != executor max_slots={self._max_slots}"
            )
        if pool.config != self._config:
            raise UnsupportedShapeError("Pool config mismatch")
        if isinstance(active_b, bool) or not isinstance(active_b, int) or not (1 <= active_b <= self._max_slots):
            raise UnsupportedShapeError(
                f"active_b must be in [1, {self._max_slots}], got {active_b!r}"
            )
        blocks = partition_llla_blocks(self._config.layer_types)
        if len(layer_weights) != len(self._config.layer_types):
            raise UnsupportedShapeError(
                f"Expected {len(self._config.layer_types)} layers, got {len(layer_weights)}"
            )

        hs = self._config.hidden_size
        mb = self._max_slots
        ms = pool.max_seq
        _validate_handle(x_buf, "x_buf", (mb, hs), "bf16")
        _validate_handle(slot_ids_buf, "slot_ids_buf", (mb,), "int32")
        _validate_handle(seq_positions_buf, "seq_positions_buf", (mb,), "int32")
        if out_buf is not None:
            _validate_handle(out_buf, "out_buf", (mb, hs), "bf16")

        self.prepare(max_seq=ms)
        io = self.ensure_io_buffers()
        inv_freq_h = self._ensure_inv_freq()
        prog = self._ensure_batched_llla_prog(ms)

        cur_in = x_buf
        t0 = time.perf_counter()
        h2d_total = 0
        d2h_total = 0
        launches = 0
        n_blocks = len(blocks)
        for b_idx, (l0, l1, l2, l3) in enumerate(blocks):
            w0, w1, w2, w3 = (
                layer_weights[l0],
                layer_weights[l1],
                layer_weights[l2],
                layer_weights[l3],
            )
            if not isinstance(w0, ResidentGdnLayerWeights):
                raise TypeError(f"Layer {l0} must be ResidentGdnLayerWeights")
            if not isinstance(w1, ResidentGdnLayerWeights):
                raise TypeError(f"Layer {l1} must be ResidentGdnLayerWeights")
            if not isinstance(w2, ResidentGdnLayerWeights):
                raise TypeError(f"Layer {l2} must be ResidentGdnLayerWeights")
            if not isinstance(w3, ResidentAttnLayerWeights):
                raise TypeError(f"Layer {l3} must be ResidentAttnLayerWeights")
            self._validate_gdn_resident(w0)
            self._validate_gdn_resident(w1)
            self._validate_gdn_resident(w2)
            self._validate_attn_resident(w3)

            is_last = b_idx == n_blocks - 1
            if is_last and out_buf is not None and out_buf is not cur_in:
                next_out = out_buf
            else:
                next_out = io.hidden_b if cur_in is io.hidden_a else io.hidden_a

            run_inputs: list[BufferHandle | int] = [
                cur_in,
                slot_ids_buf,
                seq_positions_buf,
                active_b,
            ]
            for lidx, gw in ((l0, w0), (l1, w1), (l2, w2)):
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
                        pool.gdn_conv_pools[lidx],
                        pool.gdn_rec_pools[lidx],
                    ]
                )
            run_inputs.extend(
                [
                    w3.norms.input_layernorm,
                    w3.self_attn.q_proj,
                    w3.self_attn.k_proj,
                    w3.self_attn.v_proj,
                    w3.self_attn.o_proj,
                    w3.self_attn.q_norm,
                    w3.self_attn.k_norm,
                    inv_freq_h,
                    w3.norms.post_attention_layernorm,
                    w3.mlp.gate_proj,
                    w3.mlp.up_proj,
                    w3.mlp.down_proj,
                    pool.attn_k_pools[l3],
                    pool.attn_v_pools[l3],
                ]
            )
            r_blk = self._backend.run(prog, run_inputs, [next_out])
            h2d_total += int(r_blk.copy_bytes_h2d)
            d2h_total += int(r_blk.copy_bytes_d2h)
            launches += 1
            cur_in = next_out

        return cur_in, ExecutionResult(
            outputs={"out": cur_in},
            host_time_ms=(time.perf_counter() - t0) * 1000.0,
            device_time_ms=None,
            copy_bytes_h2d=h2d_total,
            copy_bytes_d2h=d2h_total,
            metadata={
                "mode": "p5_batched_llla_blocks",
                "active_b": active_b,
                "max_slots": mb,
                "block_count": n_blocks,
                "launch_count": launches,
                "inter_layer_h2d_bytes": h2d_total,
                "inter_layer_d2h_bytes": d2h_total,
            },
        )

    def fused_final_norm_lm_head_batched(
        self,
        x_buf: BufferHandle,
        final_norm_weight: BufferHandle,
        lm_head_weight: BufferHandle,
        *,
        active_b: int,
        out: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Run batched fused zero-centered RMSNorm + LM Head in 1 host launch."""
        self._require_open()
        c = self._config
        mb = self._max_slots
        if isinstance(active_b, bool) or not isinstance(active_b, int) or not (1 <= active_b <= mb):
            raise UnsupportedShapeError(f"active_b must be in [1, {mb}], got {active_b!r}")
        _validate_handle(x_buf, "x_buf", (mb, c.hidden_size), "bf16")
        _validate_handle(final_norm_weight, "final_norm_weight", (c.hidden_size,), "bf16")
        _validate_handle(
            lm_head_weight, "lm_head_weight", (c.vocab_size, c.hidden_size), "bf16"
        )
        io = self.ensure_io_buffers()
        if out is not None:
            _validate_handle(out, "out", (mb, c.vocab_size), self._lm_head_out_dtype)
            out_buf = out
        else:
            out_buf = io.logits_batch

        prog = self._ensure_batched_head_prog()
        t0 = time.perf_counter()
        res = self._backend.run(
            prog,
            [x_buf, final_norm_weight, lm_head_weight, active_b],
            [out_buf],
        )
        h2d_b = int(res.copy_bytes_h2d)
        d2h_b = int(res.copy_bytes_d2h)

        if return_device_buffer:
            result: torch.Tensor | BufferHandle = out_buf
        else:
            full_host = to_host_torch_tensor(
                self._backend.copy_d2h(out_buf),
                expected_shape=(mb, c.vocab_size),
                expected_dtype=self._lm_head_out_dtype,
            )
            d2h_b += int(full_host.numel() * full_host.element_size())
            result = full_host[:active_b].clone()

        return result, ExecutionResult(
            outputs={"logits": result},
            host_time_ms=(time.perf_counter() - t0) * 1000.0,
            device_time_ms=res.device_time_ms,
            copy_bytes_h2d=h2d_b,
            copy_bytes_d2h=d2h_b,
            metadata={
                "mode": "p5_batched_fused_final_norm_lm_head",
                "active_b": active_b,
                "max_slots": mb,
                "launch_count": 1,
                "programs": (prog.program_id,),
            },
            profile=res.profile,
        )

    def close(self) -> None:
        """Release buffers and unregister batched decode programs."""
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
            self._batched_llla_progs.clear()
            self._batched_head_prog = None
            self._closed = True
            if self._owns_backend:
                self._backend.close()


__all__ = [
    "ContiguousSlotStatePool",
    "MAX_BATCHED_DECODE_SLOTS",
    "PyPTOBatchedLLLAExecutor",
    "batched_fused_head_program_id",
    "batched_llla_block_program_id",
    "make_batched_attn_layer_decode_inline",
    "make_batched_fused_final_norm_lm_head_kernel",
    "make_batched_gdn_layer_decode_inline",
    "make_batched_llla_block_decode_kernel",
    "validate_batched_max_slots",
]
