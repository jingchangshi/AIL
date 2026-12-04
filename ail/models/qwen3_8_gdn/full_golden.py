"""Standalone PyTorch CPU mathematical reference for full Qwen3.8-27B (P2.0-R0)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    P2NumericalThresholds,
    Qwen38FullConfig,
)
from ail.models.qwen3_8_gdn.full_state import Qwen38RequestState
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    FullAttnLayerWeights,
    GdnDecoderLayerWeights,
    MlpLayerWeights,
    Qwen38ModelWeights,
)
from ail.models.qwen3_8_gdn.golden import gdn_block_decode_step, gdn_block_prefill
from ail.models.qwen3_8_gdn.state import GdnRequestState


def qwen3_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    zero_centered: bool = True,
) -> torch.Tensor:
    """Qwen3.5/3.8 RMSNorm: FP32 variance/rsqrt, `(1 + w)` when `zero_centered=True`, cast to `x.dtype`."""
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(
            f"Incompatible shapes for RMSNorm: x={tuple(x.shape)}, weight={tuple(weight.shape)}"
        )
    xf = x.to(torch.float32)
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    scale = (1.0 + weight.to(torch.float32)) if zero_centered else weight.to(torch.float32)
    return (normed * scale).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int = 64,
    theta: float = 10_000_000.0,
) -> torch.Tensor:
    """Apply half-split partial RoPE on dims `[0:rotary_dim]`, leaving `[rotary_dim:]` unchanged.

    Supports `x` shaped `[T, H, D]` (with `positions` `[T]`) or `[B, T, H, D]`
    (with `positions` `[T]` or `[B, T]`). Computes `inv_freq` and `cos/sin` in FP32
    and casts `cos/sin` to `x.dtype`, matching `Qwen3_5TextRotaryEmbedding`.
    """
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be positive even int, got {rotary_dim}")
    if x.ndim not in (3, 4):
        raise ValueError(f"x must be 3D [T, H, D] or 4D [B, T, H, D], got {tuple(x.shape)}")
    if x.shape[-1] < rotary_dim:
        raise ValueError(f"head_dim ({x.shape[-1]}) < rotary_dim ({rotary_dim})")

    squeezed = x.ndim == 3
    xb = x.unsqueeze(0) if squeezed else x
    bsz, seq_len, _, _ = xb.shape

    pos = positions.to(dtype=torch.float32, device=x.device)
    if pos.ndim == 1:
        if pos.shape[0] != seq_len:
            raise ValueError(f"positions length {pos.shape[0]} != seq_len {seq_len}")
        pos = pos.unsqueeze(0).expand(bsz, seq_len)
    elif pos.ndim == 2:
        if tuple(pos.shape) != (bsz, seq_len):
            raise ValueError(f"positions shape {tuple(pos.shape)} != ({bsz}, {seq_len})")
    else:
        raise ValueError(f"positions must be 1D or 2D, got {tuple(positions.shape)}")

    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=x.device) / rotary_dim)
    )
    freqs = pos.unsqueeze(-1) * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().to(x.dtype).unsqueeze(2)  # [B, T, 1, rotary_dim]
    sin = emb.sin().to(x.dtype).unsqueeze(2)

    x_rot = xb[..., :rotary_dim]
    x_pass = xb[..., rotary_dim:]
    rotated = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    out = torch.cat([rotated, x_pass], dim=-1)
    return out.squeeze(0) if squeezed else out


def _linear_op(x: torch.Tensor, weight: torch.Tensor, compute_dtype: torch.dtype | None) -> torch.Tensor:
    if compute_dtype is None:
        return F.linear(x, weight)
    return F.linear(x.to(compute_dtype), weight.to(compute_dtype)).to(x.dtype)


def full_attn_prefill(
    x: torch.Tensor,
    weights: FullAttnLayerWeights,
    cfg: Qwen38FullConfig,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    seq_pos: int = 0,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Qwen3.8 Gated Full Attention prefill over `[T, hidden_size]`."""
    if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] != cfg.hidden_size:
        raise ValueError(f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(x.shape)}")
    if isinstance(seq_pos, bool) or seq_pos < 0:
        raise ValueError(f"seq_pos must be >= 0, got {seq_pos!r}")
    t = x.shape[0]
    if k_cache.ndim != 3 or v_cache.ndim != 3 or tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"k_cache/v_cache shape mismatch: {tuple(k_cache.shape)} vs {tuple(v_cache.shape)}"
        )
    max_seq, n_kv, head_dim = k_cache.shape
    if n_kv != cfg.num_key_value_heads or head_dim != cfg.head_dim:
        raise ValueError(
            f"KV cache shape ({max_seq}, {n_kv}, {head_dim}) incompatible with "
            f"(max_seq, {cfg.num_key_value_heads}, {cfg.head_dim})"
        )
    if seq_pos + t > max_seq:
        raise ValueError(f"KV cache overflow: seq_pos={seq_pos} + T={t} > max_seq={max_seq}")

    # Interleaved per-head q_proj -> [T, H_q, 2 * head_dim] -> Q and Gate.
    q_proj_out = _linear_op(x, weights.q_proj, compute_dtype)
    if cfg.attn_output_gate:
        q_raw, gate = torch.chunk(
            q_proj_out.reshape(t, cfg.num_attention_heads, 2 * cfg.head_dim),
            2,
            dim=-1,
        )
        gate_flat = gate.reshape(t, cfg.q_width)
    else:
        q_raw = q_proj_out.reshape(t, cfg.num_attention_heads, cfg.head_dim)
        gate_flat = None

    k_raw = _linear_op(x, weights.k_proj, compute_dtype).reshape(
        t, cfg.num_key_value_heads, cfg.head_dim
    )
    v_new = _linear_op(x, weights.v_proj, compute_dtype).reshape(
        t, cfg.num_key_value_heads, cfg.head_dim
    )

    q_normed = qwen3_rms_norm(
        q_raw, weights.q_norm, cfg.rms_norm_eps, zero_centered=cfg.zero_centered_rmsnorm
    )
    k_normed = qwen3_rms_norm(
        k_raw, weights.k_norm, cfg.rms_norm_eps, zero_centered=cfg.zero_centered_rmsnorm
    )

    positions = torch.arange(seq_pos, seq_pos + t, dtype=torch.long, device=x.device)
    q_rot = apply_partial_rope(
        q_normed, positions, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta
    )
    k_rot = apply_partial_rope(
        k_normed, positions, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta
    )

    next_k_cache = k_cache.clone()
    next_v_cache = v_cache.clone()
    next_k_cache[seq_pos : seq_pos + t] = k_rot.to(k_cache.dtype)
    next_v_cache[seq_pos : seq_pos + t] = v_new.to(v_cache.dtype)

    kv_len = seq_pos + t
    k_all = next_k_cache[:kv_len].to(q_rot.dtype)
    v_all = next_v_cache[:kv_len].to(q_rot.dtype)

    k_exp = k_all.repeat_interleave(cfg.gqa_groups, dim=1)
    v_exp = v_all.repeat_interleave(cfg.gqa_groups, dim=1)

    q_h = q_rot.transpose(0, 1)  # [H_q, T, D]
    k_h = k_exp.transpose(0, 1)  # [H_q, kv_len, D]
    v_h = v_exp.transpose(0, 1)  # [H_q, kv_len, D]

    scaling = cfg.head_dim ** -0.5
    if compute_dtype is not None:
        attn_scores = torch.matmul(q_h.to(compute_dtype), k_h.to(compute_dtype).transpose(-2, -1)) * scaling
    else:
        attn_scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * scaling

    q_pos = positions[:, None]
    k_pos = torch.arange(kv_len, dtype=torch.long, device=x.device)[None, :]
    causal_allow = k_pos <= q_pos
    mask_val = torch.finfo(attn_scores.dtype).min
    attn_scores = attn_scores.masked_fill(~causal_allow.unsqueeze(0), mask_val)

    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(q_h.dtype)
    if compute_dtype is not None:
        attn_out = torch.matmul(attn_weights.to(compute_dtype), v_h.to(compute_dtype)).to(q_h.dtype)
    else:
        attn_out = torch.matmul(attn_weights, v_h)
    attn_out = attn_out.transpose(0, 1).contiguous().reshape(t, cfg.q_width)

    if gate_flat is not None:
        attn_out = attn_out * torch.sigmoid(gate_flat)
    out = _linear_op(attn_out, weights.o_proj, compute_dtype)
    return out, next_k_cache, next_v_cache


def full_attn_decode_step(
    x_t: torch.Tensor,
    weights: FullAttnLayerWeights,
    cfg: Qwen38FullConfig,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    seq_pos: int,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one `T=1` Qwen3.8 Gated Full Attention decode step at absolute `seq_pos`."""
    if x_t.ndim != 2 or tuple(x_t.shape) != (1, cfg.hidden_size):
        raise ValueError(f"x_t must have shape (1, {cfg.hidden_size}), got {tuple(x_t.shape)}")
    return full_attn_prefill(
        x_t,
        weights,
        cfg,
        k_cache,
        v_cache,
        seq_pos=seq_pos,
        compute_dtype=compute_dtype,
    )


def swiglu_mlp(
    x: torch.Tensor,
    weights: MlpLayerWeights,
    *,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """SwiGLU MLP: `down_proj(silu(gate_proj(x)) * up_proj(x))`."""
    gate = _linear_op(x, weights.gate_proj, compute_dtype)
    up = _linear_op(x, weights.up_proj, compute_dtype)
    act = F.silu(gate) * up
    return _linear_op(act, weights.down_proj, compute_dtype)


def gdn_decoder_layer_prefill(
    x: torch.Tensor,
    weights: GdnDecoderLayerWeights,
    cfg: Qwen38FullConfig,
    state: GdnRequestState | None = None,
    *,
    gdn_compute_dtype: torch.dtype = torch.float64,
    mlp_compute_dtype: torch.dtype | None = None,
    gdn_linear_compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, GdnRequestState]:
    """Execute one GDN Decoder Layer prefill (`RMSNorm -> GDN -> Res -> RMSNorm -> MLP -> Res`)."""
    normed = qwen3_rms_norm(
        x,
        weights.norms.input_layernorm,
        cfg.rms_norm_eps,
        zero_centered=cfg.zero_centered_rmsnorm,
    )
    mixer_out, next_state = gdn_block_prefill(
        normed,
        weights.linear_attn,
        cfg.gdn_config,
        state,
        compute_dtype=gdn_compute_dtype,
        linear_compute_dtype=gdn_linear_compute_dtype,
    )
    hidden = x + mixer_out.to(x.dtype)
    post_norm = qwen3_rms_norm(
        hidden,
        weights.norms.post_attention_layernorm,
        cfg.rms_norm_eps,
        zero_centered=cfg.zero_centered_rmsnorm,
    )
    mlp_out = swiglu_mlp(post_norm, weights.mlp, compute_dtype=mlp_compute_dtype)
    return hidden + mlp_out, next_state


def gdn_decoder_layer_decode_step(
    x_t: torch.Tensor,
    weights: GdnDecoderLayerWeights,
    cfg: Qwen38FullConfig,
    state: GdnRequestState,
    *,
    gdn_compute_dtype: torch.dtype = torch.float64,
    mlp_compute_dtype: torch.dtype | None = None,
    gdn_linear_compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, GdnRequestState]:
    """Execute one GDN Decoder Layer `T=1` decode step."""
    normed = qwen3_rms_norm(
        x_t,
        weights.norms.input_layernorm,
        cfg.rms_norm_eps,
        zero_centered=cfg.zero_centered_rmsnorm,
    )
    mixer_out, next_state = gdn_block_decode_step(
        normed,
        weights.linear_attn,
        cfg.gdn_config,
        state,
        compute_dtype=gdn_compute_dtype,
        linear_compute_dtype=gdn_linear_compute_dtype,
    )
    hidden = x_t + mixer_out.to(x_t.dtype)
    post_norm = qwen3_rms_norm(
        hidden,
        weights.norms.post_attention_layernorm,
        cfg.rms_norm_eps,
        zero_centered=cfg.zero_centered_rmsnorm,
    )
    mlp_out = swiglu_mlp(post_norm, weights.mlp, compute_dtype=mlp_compute_dtype)
    return hidden + mlp_out, next_state


def attn_decoder_layer_prefill(
    x: torch.Tensor,
    weights: AttnDecoderLayerWeights,
    cfg: Qwen38FullConfig,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    seq_pos: int = 0,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one Full Attention Decoder Layer prefill."""
    normed = qwen3_rms_norm(
        x,
        weights.norms.input_layernorm,
        cfg.rms_norm_eps,
        zero_centered=cfg.zero_centered_rmsnorm,
    )
    attn_out, next_k, next_v = full_attn_prefill(
        normed,
        weights.self_attn,
        cfg,
        k_cache,
        v_cache,
        seq_pos=seq_pos,
        compute_dtype=compute_dtype,
    )
    hidden = x + attn_out
    post_norm = qwen3_rms_norm(
        hidden,
        weights.norms.post_attention_layernorm,
        cfg.rms_norm_eps,
        zero_centered=cfg.zero_centered_rmsnorm,
    )
    mlp_out = swiglu_mlp(post_norm, weights.mlp, compute_dtype=compute_dtype)
    return hidden + mlp_out, next_k, next_v


def attn_decoder_layer_decode_step(
    x_t: torch.Tensor,
    weights: AttnDecoderLayerWeights,
    cfg: Qwen38FullConfig,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    seq_pos: int,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one Full Attention Decoder Layer `T=1` decode step."""
    if x_t.ndim != 2 or tuple(x_t.shape) != (1, cfg.hidden_size):
        raise ValueError(f"x_t must have shape (1, {cfg.hidden_size}), got {tuple(x_t.shape)}")
    return attn_decoder_layer_prefill(
        x_t,
        weights,
        cfg,
        k_cache,
        v_cache,
        seq_pos=seq_pos,
        compute_dtype=compute_dtype,
    )


def _coerce_token_ids(token_ids: torch.Tensor | Sequence[int], vocab_size: int) -> torch.Tensor:
    if isinstance(token_ids, torch.Tensor):
        ids = token_ids.to(dtype=torch.long)
    else:
        ids = torch.tensor(list(token_ids), dtype=torch.long)
    if ids.ndim != 1 or ids.numel() <= 0:
        raise ValueError(f"token_ids must be 1D non-empty, got shape {tuple(ids.shape)}")
    if int(ids.min().item()) < 0 or int(ids.max().item()) >= vocab_size:
        raise ValueError(f"token_ids out of vocabulary range [0, {vocab_size})")
    return ids


def qwen3_8_forward_prefill(
    token_ids: torch.Tensor | Sequence[int],
    weights: Qwen38ModelWeights,
    cfg: Qwen38FullConfig,
    state: Qwen38RequestState | None = None,
    *,
    return_all_logits: bool = False,
    gdn_compute_dtype: torch.dtype = torch.float64,
    attn_mlp_compute_dtype: torch.dtype | None = None,
    gdn_linear_compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, Qwen38RequestState]:
    """Run full-model (4-layer LLLA or 64-layer) prefill on CPU and return `(logits, next_state)`."""
    if len(weights.layers) != cfg.num_hidden_layers:
        raise ValueError(
            f"weights.layers length ({len(weights.layers)}) != cfg.num_hidden_layers ({cfg.num_hidden_layers})"
        )
    cur = Qwen38RequestState.zeros(cfg) if state is None else state
    try:
        ids = _coerce_token_ids(token_ids, cfg.vocab_size)
        t = int(ids.shape[0])
        cur.check_capacity(t)

        hidden = F.embedding(ids, weights.embed_tokens)
        next_conv = {idx: tensor.clone() for idx, tensor in cur.conv_states.items()}
        next_rec = {idx: tensor.clone() for idx, tensor in cur.recurrent_states.items()}
        next_k = {idx: tensor.clone() for idx, tensor in cur.k_caches.items()}
        next_v = {idx: tensor.clone() for idx, tensor in cur.v_caches.items()}

        for idx, ltype in enumerate(cfg.layer_types):
            layer_w = weights.layers[idx]
            if ltype == "linear_attention":
                if not isinstance(layer_w, GdnDecoderLayerWeights):
                    raise TypeError(f"Layer {idx} expects GdnDecoderLayerWeights")
                g_state = cur.gdn_state(idx)
                hidden, updated_gdn = gdn_decoder_layer_prefill(
                    hidden,
                    layer_w,
                    cfg,
                    g_state,
                    gdn_compute_dtype=gdn_compute_dtype,
                    mlp_compute_dtype=attn_mlp_compute_dtype,
                    gdn_linear_compute_dtype=gdn_linear_compute_dtype,
                )
                next_conv[idx] = updated_gdn.conv_state
                next_rec[idx] = updated_gdn.recurrent_state
            else:
                if not isinstance(layer_w, AttnDecoderLayerWeights):
                    raise TypeError(f"Layer {idx} expects AttnDecoderLayerWeights")
                hidden, kc, vc = attn_decoder_layer_prefill(
                    hidden,
                    layer_w,
                    cfg,
                    next_k[idx],
                    next_v[idx],
                    seq_pos=cur.seq_pos,
                    compute_dtype=attn_mlp_compute_dtype,
                )
                next_k[idx] = kc
                next_v[idx] = vc

        normed = qwen3_rms_norm(
            hidden, weights.norm, cfg.rms_norm_eps, zero_centered=cfg.zero_centered_rmsnorm
        )
        logits_in = normed if return_all_logits else normed[-1:]
        logits = _linear_op(logits_in, weights.lm_head, attn_mlp_compute_dtype)

        next_state = Qwen38RequestState(
            spec=cur.spec,
            conv_states=next_conv,
            recurrent_states=next_rec,
            k_caches=next_k,
            v_caches=next_v,
            slot_id=cur.slot_id,
            seq_pos=cur.seq_pos + t,
            is_valid=True,
        )
        return logits, next_state
    except Exception as exc:
        cur.invalidate(f"{type(exc).__name__}: {exc}")
        raise


def qwen3_8_forward_decode_step(
    token_id: int | torch.Tensor,
    weights: Qwen38ModelWeights,
    cfg: Qwen38FullConfig,
    state: Qwen38RequestState,
    *,
    gdn_compute_dtype: torch.dtype = torch.float64,
    attn_mlp_compute_dtype: torch.dtype | None = None,
    gdn_linear_compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, Qwen38RequestState]:
    """Run one `T=1` autoregressive decode step on CPU and return `(logits [1, vocab], next_state)`."""
    if len(weights.layers) != cfg.num_hidden_layers:
        raise ValueError(
            f"weights.layers length ({len(weights.layers)}) != cfg.num_hidden_layers ({cfg.num_hidden_layers})"
        )
    try:
        if isinstance(token_id, torch.Tensor):
            if token_id.ndim == 0:
                ids = token_id.reshape(1).to(dtype=torch.long)
            elif token_id.ndim == 1 and token_id.numel() == 1:
                ids = token_id.to(dtype=torch.long)
            else:
                raise ValueError(f"decode_step token_id must be scalar or [1], got {tuple(token_id.shape)}")
        elif isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"decode_step token_id must be int or Tensor, got {type(token_id).__name__}")
        else:
            ids = torch.tensor([token_id], dtype=torch.long)

        ids = _coerce_token_ids(ids, cfg.vocab_size)
        state.check_capacity(1)

        hidden = F.embedding(ids, weights.embed_tokens)
        next_conv = {idx: tensor.clone() for idx, tensor in state.conv_states.items()}
        next_rec = {idx: tensor.clone() for idx, tensor in state.recurrent_states.items()}
        next_k = {idx: tensor.clone() for idx, tensor in state.k_caches.items()}
        next_v = {idx: tensor.clone() for idx, tensor in state.v_caches.items()}

        for idx, ltype in enumerate(cfg.layer_types):
            layer_w = weights.layers[idx]
            if ltype == "linear_attention":
                if not isinstance(layer_w, GdnDecoderLayerWeights):
                    raise TypeError(f"Layer {idx} expects GdnDecoderLayerWeights")
                g_state = state.gdn_state(idx)
                hidden, updated_gdn = gdn_decoder_layer_decode_step(
                    hidden,
                    layer_w,
                    cfg,
                    g_state,
                    gdn_compute_dtype=gdn_compute_dtype,
                    mlp_compute_dtype=attn_mlp_compute_dtype,
                    gdn_linear_compute_dtype=gdn_linear_compute_dtype,
                )
                next_conv[idx] = updated_gdn.conv_state
                next_rec[idx] = updated_gdn.recurrent_state
            else:
                if not isinstance(layer_w, AttnDecoderLayerWeights):
                    raise TypeError(f"Layer {idx} expects AttnDecoderLayerWeights")
                hidden, kc, vc = attn_decoder_layer_decode_step(
                    hidden,
                    layer_w,
                    cfg,
                    next_k[idx],
                    next_v[idx],
                    seq_pos=state.seq_pos,
                    compute_dtype=attn_mlp_compute_dtype,
                )
                next_k[idx] = kc
                next_v[idx] = vc

        normed = qwen3_rms_norm(
            hidden, weights.norm, cfg.rms_norm_eps, zero_centered=cfg.zero_centered_rmsnorm
        )
        logits = _linear_op(normed, weights.lm_head, attn_mlp_compute_dtype)

        next_state = Qwen38RequestState(
            spec=state.spec,
            conv_states=next_conv,
            recurrent_states=next_rec,
            k_caches=next_k,
            v_caches=next_v,
            slot_id=state.slot_id,
            seq_pos=state.seq_pos + 1,
            is_valid=True,
        )
        return logits, next_state
    except Exception as exc:
        state.invalidate(f"{type(exc).__name__}: {exc}")
        raise


def eval_tensor_metrics(
    actual: torch.Tensor,
    golden: torch.Tensor,
    *,
    rtol: float = FROZEN_P2_THRESHOLDS.rtol,
    atol: float = FROZEN_P2_THRESHOLDS.atol,
    max_rel_l2: float = FROZEN_P2_THRESHOLDS.prefill_max_rel_l2,
    min_cos_sim: float = FROZEN_P2_THRESHOLDS.prefill_min_cos,
    max_mismatch_ratio: float = FROZEN_P2_THRESHOLDS.max_mismatch_ratio,
) -> dict[str, Any]:
    """Compute frozen P2 tensor comparison metrics against CPU golden."""
    if (
        isinstance(max_mismatch_ratio, bool)
        or not isinstance(max_mismatch_ratio, (int, float))
        or not (0.0 <= float(max_mismatch_ratio) <= 1.0)
    ):
        raise ValueError(f"max_mismatch_ratio must be in [0, 1], got {max_mismatch_ratio!r}")
    max_mismatch_ratio_f = float(max_mismatch_ratio)
    a_cpu = actual.detach().cpu()
    g_cpu = golden.detach().cpu()
    if tuple(a_cpu.shape) != tuple(g_cpu.shape):
        raise ValueError(f"Shape mismatch: actual={tuple(a_cpu.shape)}, golden={tuple(g_cpu.shape)}")

    a_f = a_cpu.to(torch.float64)
    g_f = g_cpu.to(torch.float64)
    nan_mask = torch.isnan(a_f) | torch.isnan(g_f)
    inf_mask = torch.isinf(a_f) | torch.isinf(g_f)
    nan_count = int(nan_mask.sum().item())
    inf_count = int(inf_mask.sum().item())
    nan_inf_count = nan_count + inf_count

    diff = (a_f - g_f).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    g_norm = float(g_f.norm().item())
    d_norm = float(diff.norm().item())
    rel_l2 = d_norm / max(g_norm, 1e-12)

    a_flat = a_f.reshape(-1)
    g_flat = g_f.reshape(-1)
    a_norm = float(a_flat.norm().item())
    if a_norm == 0.0 and g_norm == 0.0:
        cos_sim = 1.0
    elif a_norm == 0.0 or g_norm == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = float((torch.dot(a_flat, g_flat) / (a_norm * g_norm)).item())

    tol = atol + rtol * g_f.abs()
    mismatch_mask = (diff > tol) | nan_mask | inf_mask
    mismatch_count = int(mismatch_mask.sum().item())
    numel = int(a_f.numel())
    mismatch_ratio = mismatch_count / max(numel, 1)

    passed = (
        nan_inf_count == 0
        and mismatch_ratio <= max_mismatch_ratio_f
        and rel_l2 <= max_rel_l2
        and cos_sim >= min_cos_sim
    )
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_l2": rel_l2,
        "cos_sim": cos_sim,
        "mismatch_count": mismatch_count,
        "mismatch_ratio": mismatch_ratio,
        "max_mismatch_ratio": max_mismatch_ratio_f,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "nan_inf_count": nan_inf_count,
        "numel": numel,
        "shape": list(a_cpu.shape),
        "dtype": str(a_cpu.dtype),
        "passed": passed,
    }


def eval_logits_metrics(
    actual_logits: torch.Tensor,
    golden_logits: torch.Tensor,
    *,
    thresholds: P2NumericalThresholds = FROZEN_P2_THRESHOLDS,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Evaluate full-model logits error, Top-K overlap, Argmax match, and low-margin handling."""
    a_cpu = actual_logits.detach().cpu()
    g_cpu = golden_logits.detach().cpu()
    if tuple(a_cpu.shape) != tuple(g_cpu.shape):
        raise ValueError(
            f"Logits shape mismatch: actual={tuple(a_cpu.shape)}, golden={tuple(g_cpu.shape)}"
        )
    if a_cpu.ndim == 0 or a_cpu.shape[-1] < 2:
        raise ValueError(f"Logits last dimension must be >= 2, got {tuple(a_cpu.shape)}")

    k = thresholds.logits_top_k if top_k is None else top_k
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"top_k must be a positive int, got {k!r}")
    k = min(k, a_cpu.shape[-1])
    tensor_metrics = eval_tensor_metrics(
        a_cpu,
        g_cpu,
        rtol=thresholds.logits_rtol,
        atol=thresholds.logits_atol,
        max_rel_l2=thresholds.logits_max_rel_l2,
        min_cos_sim=thresholds.logits_min_cos,
    )

    a_rows = a_cpu.to(torch.float64).reshape(-1, a_cpu.shape[-1])
    g_rows = g_cpu.to(torch.float64).reshape(-1, g_cpu.shape[-1])
    n_rows = a_rows.shape[0]

    a_topk = torch.topk(a_rows, k=k, dim=-1).indices
    g_topk = torch.topk(g_rows, k=k, dim=-1).indices
    g_top2 = torch.topk(g_rows, k=2, dim=-1).values
    margins = (g_top2[:, 0] - g_top2[:, 1]).tolist()

    overlaps: list[float] = []
    argmax_matches: list[bool] = []
    argmax_ok_with_margin: list[bool] = []
    low_margin_flags: list[bool] = []

    for r in range(n_rows):
        a_set = set(a_topk[r].tolist())
        g_set = set(g_topk[r].tolist())
        overlaps.append(len(a_set & g_set) / float(k))

        a_arg = int(a_topk[r, 0].item())
        g_arg = int(g_topk[r, 0].item())
        exact = a_arg == g_arg
        argmax_matches.append(exact)

        margin = float(margins[r])
        is_low = margin < thresholds.logits_low_margin_threshold
        low_margin_flags.append(is_low)
        if exact:
            argmax_ok_with_margin.append(True)
        elif is_low and (a_arg in g_set):
            argmax_ok_with_margin.append(True)
        else:
            argmax_ok_with_margin.append(False)

    mean_overlap = sum(overlaps) / float(n_rows)
    min_overlap = min(overlaps)
    argmax_match = all(argmax_matches)
    argmax_match_rate = sum(1 for m in argmax_matches if m) / float(n_rows)
    min_margin = min(margins)
    any_low_margin = any(low_margin_flags)

    argmax_ok = all(argmax_ok_with_margin) if thresholds.logits_require_argmax_match else True
    passed = (
        tensor_metrics["nan_inf_count"] == 0
        and tensor_metrics["rel_l2"] <= thresholds.logits_max_rel_l2
        and tensor_metrics["cos_sim"] >= thresholds.logits_min_cos
        and min_overlap >= thresholds.logits_min_top_k_overlap
        and argmax_ok
    )

    return {
        "max_abs": tensor_metrics["max_abs"],
        "mean_abs": tensor_metrics["mean_abs"],
        "rel_l2": tensor_metrics["rel_l2"],
        "cos_sim": tensor_metrics["cos_sim"],
        "nan_inf_count": tensor_metrics["nan_inf_count"],
        "top_k": k,
        "top_k_overlap": mean_overlap,
        "min_top_k_overlap": min_overlap,
        "argmax_match": argmax_match,
        "argmax_match_rate": argmax_match_rate,
        "top1_top2_margin": min_margin,
        "low_margin": any_low_margin,
        "low_margin_threshold": thresholds.logits_low_margin_threshold,
        "passed": passed,
    }


__all__ = [
    "apply_partial_rope",
    "attn_decoder_layer_decode_step",
    "attn_decoder_layer_prefill",
    "eval_logits_metrics",
    "eval_tensor_metrics",
    "full_attn_decode_step",
    "full_attn_prefill",
    "gdn_decoder_layer_decode_step",
    "gdn_decoder_layer_prefill",
    "qwen3_8_forward_decode_step",
    "qwen3_8_forward_prefill",
    "qwen3_rms_norm",
    "swiglu_mlp",
]
