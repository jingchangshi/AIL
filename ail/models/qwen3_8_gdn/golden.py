"""Independent PyTorch mathematical Golden for Qwen3.8 Gated DeltaNet (Prefill & T=1 Decode)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec
from ail.models.qwen3_8_gdn.weights import GdnLayerWeights


def _linear(x: torch.Tensor, weight: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    return x.to(compute_dtype) @ weight.to(compute_dtype).t()


def short_conv_prefill(
    qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    initial_conv_state: torch.Tensor | None = None,
    *,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal short-conv + SiLU over `[T, C]`, returning `(qkv_conv, next_conv_state)`.

    `next_conv_state` holds the last `K - 1` pre-convolution, pre-SiLU rows of `[history, qkv]`.
    """
    if qkv.ndim != 2:
        raise ValueError(f"qkv must be 2D [T, C], got shape {tuple(qkv.shape)}")
    t, c = qkv.shape
    if t <= 0 or c <= 0:
        raise ValueError(f"qkv dimensions must be > 0, got shape {tuple(qkv.shape)}")
    if conv_weight.ndim == 3:
        if conv_weight.shape[0] != c or conv_weight.shape[1] != 1:
            raise ValueError(f"conv_weight shape {tuple(conv_weight.shape)} incompatible with C={c}")
        k_dim = conv_weight.shape[2]
        wf = conv_weight.reshape(c, k_dim).to(compute_dtype)
    elif conv_weight.ndim == 2:
        if conv_weight.shape[0] != c:
            raise ValueError(f"conv_weight shape {tuple(conv_weight.shape)} incompatible with C={c}")
        k_dim = conv_weight.shape[1]
        wf = conv_weight.to(compute_dtype)
    else:
        raise ValueError(f"conv_weight must be 2D or 3D, got shape {tuple(conv_weight.shape)}")
    if k_dim < 2:
        raise ValueError(f"conv kernel width K must be >= 2, got {k_dim}")

    hist_rows = k_dim - 1
    if initial_conv_state is None:
        history = torch.zeros((hist_rows, c), dtype=compute_dtype)
    else:
        if tuple(initial_conv_state.shape) != (hist_rows, c):
            raise ValueError(
                f"initial_conv_state shape {tuple(initial_conv_state.shape)} != {(hist_rows, c)}"
            )
        history = initial_conv_state.to(compute_dtype)

    xf = qkv.to(compute_dtype)
    padded = torch.cat([history, xf], dim=0)
    acc = torch.zeros((t, c), dtype=compute_dtype)
    for tap in range(k_dim):
        acc = acc + padded[tap : tap + t] * wf[:, tap]
    return F.silu(acc), padded[-hist_rows:].clone()


def short_conv_decode_step(
    qkv_t: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    *,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token (`T=1`) causal short-conv update returning `(qkv_conv_t [1, C], next_conv_state)`."""
    if qkv_t.ndim != 2 or qkv_t.shape[0] != 1:
        raise ValueError(f"qkv_t must have shape [1, C], got {tuple(qkv_t.shape)}")
    c = qkv_t.shape[1]
    if conv_weight.ndim == 3:
        if conv_weight.shape[0] != c or conv_weight.shape[1] != 1:
            raise ValueError(f"conv_weight shape {tuple(conv_weight.shape)} incompatible with C={c}")
        k_dim = conv_weight.shape[2]
        wf = conv_weight.reshape(c, k_dim).to(compute_dtype)
    elif conv_weight.ndim == 2 and conv_weight.shape[0] == c:
        k_dim = conv_weight.shape[1]
        wf = conv_weight.to(compute_dtype)
    else:
        raise ValueError(f"conv_weight shape {tuple(conv_weight.shape)} incompatible with C={c}")
    hist_rows = k_dim - 1
    if tuple(conv_state.shape) != (hist_rows, c):
        raise ValueError(f"conv_state shape {tuple(conv_state.shape)} != {(hist_rows, c)}")

    window = torch.cat([conv_state.to(compute_dtype), qkv_t.to(compute_dtype)], dim=0)
    conv_out = (window * wf.t()).sum(dim=0, keepdim=True)
    return F.silu(conv_out), window[1:].clone()


def _l2norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def qk_norm_and_gates(
    q: torch.Tensor,
    k: torch.Tensor,
    a_proj: torch.Tensor,
    b_proj: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    eps: float = 1e-6,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply L2 norm (with D^-0.5 Q scaling) and compute GDN gates `(beta, g)`."""
    qf = q.to(compute_dtype)
    kf = k.to(compute_dtype)
    d = qf.shape[-1]
    q_norm = _l2norm(qf, eps) * (d ** -0.5)
    k_norm = _l2norm(kf, eps)
    beta = torch.sigmoid(b_proj.to(compute_dtype))
    g = -torch.exp(a_log.to(compute_dtype)) * F.softplus(
        a_proj.to(compute_dtype) + dt_bias.to(compute_dtype)
    )
    return q_norm, k_norm, beta, g


def delta_rule_prefill_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked WY Gated DeltaNet prefill supporting arbitrary `T >= 1` and nonzero `initial_state`.

    Args:
        q, k: `[T, HG, D_k]`
        v: `[T, H, D_v]`
        beta, g: `[T, H]`
        initial_state: optional `[H, D_k, D_v]`
    Returns:
        `(o [T, H, D_v], final_state [H, D_k, D_v])` in `compute_dtype`.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k, and v must be 3D tensors")
    t, hg, dk = k.shape
    h, dv = v.shape[1], v.shape[2]
    if tuple(q.shape) != (t, hg, dk) or v.shape[0] != t:
        raise ValueError(f"Shape mismatch among q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if h % hg != 0:
        raise ValueError(f"H={h} must be divisible by HG={hg}")
    if tuple(beta.shape) != (t, h) or tuple(g.shape) != (t, h):
        raise ValueError(f"beta/g shapes {tuple(beta.shape)}/{tuple(g.shape)} != ({t}, {h})")

    grp = h // hg
    qf = q.to(compute_dtype)
    kf = k.to(compute_dtype)
    vf = v.to(compute_dtype)
    bf = beta.to(compute_dtype)
    gf = g.to(compute_dtype)

    if initial_state is None:
        state = torch.zeros((h, dk, dv), dtype=compute_dtype)
    else:
        if tuple(initial_state.shape) != (h, dk, dv):
            raise ValueError(f"initial_state shape {tuple(initial_state.shape)} != {(h, dk, dv)}")
        state = initial_state.to(compute_dtype).clone()

    out = torch.zeros((t, h, dv), dtype=compute_dtype)
    for t0 in range(0, t, chunk_size):
        clen = min(chunk_size, t - t0)
        causal = torch.tril(torch.ones((clen, clen), dtype=compute_dtype))
        strict_lower = torch.tril(torch.ones((clen, clen), dtype=compute_dtype), diagonal=-1)
        eye = torch.eye(clen, dtype=compute_dtype)
        zero = torch.zeros((), dtype=compute_dtype)

        for hh in range(h):
            kh = hh // grp
            qc = qf[t0 : t0 + clen, kh, :]
            kc = kf[t0 : t0 + clen, kh, :]
            vc = vf[t0 : t0 + clen, hh, :]
            bc = bf[t0 : t0 + clen, hh]
            gc = torch.cumsum(gf[t0 : t0 + clen, hh], dim=0)

            diff_g = gc[:, None] - gc[None, :]
            # `strict_lower` zeroes the upper triangle before exp to avoid overflow from positive diffs.
            decay_strict = torch.exp(torch.minimum(diff_g, zero) * strict_lower) * strict_lower
            kkt = (kc @ kc.t()) * (bc[:, None] * decay_strict)
            solve_dtype = torch.float64 if compute_dtype == torch.float64 else torch.float32
            a_inv = torch.linalg.solve_triangular(
                (eye + kkt).to(solve_dtype),
                eye.to(solve_dtype),
                upper=False,
            ).to(compute_dtype)

            k_scaled = kc * bc[:, None] * torch.exp(gc[:, None])
            w_blk = a_inv @ k_scaled
            u_blk = a_inv @ (vc * bc[:, None])

            v_new = u_blk - w_blk @ state[hh]
            inter = (qc * torch.exp(gc[:, None])) @ state[hh]
            gate_causal = torch.exp(torch.minimum(diff_g, zero) * causal) * causal
            intra = ((qc @ kc.t()) * gate_causal) @ v_new
            out[t0 : t0 + clen, hh, :] = inter + intra

            g_end = gc[-1]
            decay_to_end = torch.exp(g_end - gc)[:, None]
            state[hh] = state[hh] * torch.exp(g_end) + kc.t() @ (v_new * decay_to_end)

    return out, state


def delta_rule_decode_step(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    beta_t: torch.Tensor,
    g_t: torch.Tensor,
    state: torch.Tensor,
    *,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token (`T=1`) Gated DeltaNet recurrence returning `(o_t [1, H, D_v], next_state [H, D_k, D_v])`."""
    if q_t.ndim != 3 or k_t.ndim != 3 or v_t.ndim != 3 or q_t.shape[0] != 1 or k_t.shape[0] != 1 or v_t.shape[0] != 1:
        raise ValueError("q_t, k_t, v_t must be 3D tensors with T=1")
    _, hg, dk = k_t.shape
    h, dv = v_t.shape[1], v_t.shape[2]
    if tuple(q_t.shape) != (1, hg, dk):
        raise ValueError(f"q_t shape {tuple(q_t.shape)} != (1, {hg}, {dk})")
    if h % hg != 0:
        raise ValueError(f"H={h} must be divisible by HG={hg}")
    if tuple(beta_t.shape) != (1, h) or tuple(g_t.shape) != (1, h):
        raise ValueError(f"beta_t/g_t shapes must be (1, {h})")
    if tuple(state.shape) != (h, dk, dv):
        raise ValueError(f"state shape {tuple(state.shape)} != {(h, dk, dv)}")

    grp = h // hg
    qf = q_t[0].to(compute_dtype)
    kf = k_t[0].to(compute_dtype)
    vf = v_t[0].to(compute_dtype)
    bf = beta_t[0].to(compute_dtype)
    gf = g_t[0].to(compute_dtype)
    sf = state.to(compute_dtype).clone()

    out = torch.zeros((1, h, dv), dtype=compute_dtype)
    for hh in range(h):
        kh = hh // grp
        k_vec = kf[kh]
        q_vec = qf[kh]
        s_h = sf[hh] * torch.exp(gf[hh])
        v_pred = s_h.t() @ k_vec
        delta = (vf[hh] - v_pred) * bf[hh]
        s_h = s_h + k_vec[:, None] * delta[None, :]
        out[0, hh] = s_h.t() @ q_vec
        sf[hh] = s_h
    return out, sf


def gated_rmsnorm(
    o: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """RMSNorm over last dim of `o`, multiplied by `norm_weight` and `silu(z)`."""
    of = o.to(compute_dtype)
    zf = z.to(compute_dtype)
    wf = norm_weight.to(compute_dtype)
    var = (of * of).mean(dim=-1, keepdim=True)
    return of * torch.rsqrt(var + eps) * wf * F.silu(zf)


def _prepare_state(cfg: Qwen38GdnConfig, state: GdnRequestState | None) -> GdnRequestState:
    if state is None:
        return GdnRequestState.zeros(cfg)
    expected = GdnStateSpec.from_config(
        cfg,
        conv_dtype=state.spec.conv_dtype,
        recurrent_dtype=state.spec.recurrent_dtype,
    )
    if state.spec.conv_shape != expected.conv_shape or state.spec.recurrent_shape != expected.recurrent_shape:
        state.invalidate("state spec does not match GDN config")
        raise ValueError(f"State spec {state.spec} incompatible with {cfg.name}")
    state.validate(require_valid=True)
    return state


def gdn_block_prefill(
    x: torch.Tensor,
    weights: GdnLayerWeights,
    cfg: Qwen38GdnConfig,
    state: GdnRequestState | None = None,
    *,
    chunk_size: int | None = None,
    compute_dtype: torch.dtype = torch.float64,
    linear_compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, GdnRequestState]:
    """Run full Qwen3.8 GDN prefill over `[T, hidden_size]` and return `(out, updated_state)`."""
    cur = _prepare_state(cfg, state)
    try:
        if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] != cfg.hidden_size:
            raise ValueError(f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(x.shape)}")
        t = x.shape[0]
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        key_w = cfg.key_width
        proj_dtype = compute_dtype if linear_compute_dtype is None else linear_compute_dtype

        qkv = _linear(x, weights.in_proj_qkv, proj_dtype)
        z = _linear(x, weights.in_proj_z, proj_dtype).reshape(t, h, dv)
        a_proj = _linear(x, weights.in_proj_a, proj_dtype)
        b_proj = _linear(x, weights.in_proj_b, proj_dtype)

        qkv_conv, next_conv = short_conv_prefill(
            qkv,
            weights.conv1d_weight,
            initial_conv_state=cur.conv_state,
            compute_dtype=compute_dtype,
        )
        q_raw, k_raw, v_raw = torch.split(qkv_conv, [key_w, key_w, cfg.value_width], dim=-1)
        q, k, beta, g = qk_norm_and_gates(
            q_raw.reshape(t, hg, dk),
            k_raw.reshape(t, hg, dk),
            a_proj,
            b_proj,
            weights.a_log,
            weights.dt_bias,
            eps=cfg.rms_norm_eps,
            compute_dtype=compute_dtype,
        )
        o, next_rec = delta_rule_prefill_chunked(
            q,
            k,
            v_raw.reshape(t, h, dv),
            beta,
            g,
            chunk_size=cfg.chunk_size if chunk_size is None else chunk_size,
            initial_state=cur.recurrent_state,
            compute_dtype=compute_dtype,
        )
        o_in = o if linear_compute_dtype is None else o.to(proj_dtype)
        y = gated_rmsnorm(o_in, z, weights.norm_weight, eps=cfg.rms_norm_eps, compute_dtype=compute_dtype)
        if linear_compute_dtype is not None:
            y = y.to(proj_dtype)
        out = _linear(y.reshape(t, cfg.value_width), weights.out_proj, proj_dtype)

        next_state = GdnRequestState(
            spec=cur.spec,
            conv_state=next_conv.to(cur.spec.conv_dtype),
            recurrent_state=next_rec.to(cur.spec.recurrent_dtype),
            slot_id=cur.slot_id,
            seq_pos=cur.seq_pos + t,
            is_valid=True,
        )
        return out, next_state
    except Exception as exc:
        cur.invalidate(f"{type(exc).__name__}: {exc}")
        raise


def gdn_block_decode_step(
    x_t: torch.Tensor,
    weights: GdnLayerWeights,
    cfg: Qwen38GdnConfig,
    state: GdnRequestState,
    *,
    compute_dtype: torch.dtype = torch.float64,
    linear_compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, GdnRequestState]:
    """Run one `T=1` Qwen3.8 GDN decode step and return `(out_t [1, hidden_size], next_state)`."""
    cur = _prepare_state(cfg, state)
    try:
        if x_t.ndim != 2 or tuple(x_t.shape) != (1, cfg.hidden_size):
            raise ValueError(f"x_t must have shape (1, {cfg.hidden_size}), got {tuple(x_t.shape)}")
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        key_w = cfg.key_width
        proj_dtype = compute_dtype if linear_compute_dtype is None else linear_compute_dtype

        qkv = _linear(x_t, weights.in_proj_qkv, proj_dtype)
        z = _linear(x_t, weights.in_proj_z, proj_dtype).reshape(1, h, dv)
        a_proj = _linear(x_t, weights.in_proj_a, proj_dtype)
        b_proj = _linear(x_t, weights.in_proj_b, proj_dtype)

        qkv_conv, next_conv = short_conv_decode_step(
            qkv,
            weights.conv1d_weight,
            cur.conv_state,
            compute_dtype=compute_dtype,
        )
        q_raw, k_raw, v_raw = torch.split(qkv_conv, [key_w, key_w, cfg.value_width], dim=-1)
        q, k, beta, g = qk_norm_and_gates(
            q_raw.reshape(1, hg, dk),
            k_raw.reshape(1, hg, dk),
            a_proj,
            b_proj,
            weights.a_log,
            weights.dt_bias,
            eps=cfg.rms_norm_eps,
            compute_dtype=compute_dtype,
        )
        o, next_rec = delta_rule_decode_step(
            q,
            k,
            v_raw.reshape(1, h, dv),
            beta,
            g,
            cur.recurrent_state,
            compute_dtype=compute_dtype,
        )
        o_in = o if linear_compute_dtype is None else o.to(proj_dtype)
        y = gated_rmsnorm(o_in, z, weights.norm_weight, eps=cfg.rms_norm_eps, compute_dtype=compute_dtype)
        if linear_compute_dtype is not None:
            y = y.to(proj_dtype)
        out = _linear(y.reshape(1, cfg.value_width), weights.out_proj, proj_dtype)

        next_state = GdnRequestState(
            spec=cur.spec,
            conv_state=next_conv.to(cur.spec.conv_dtype),
            recurrent_state=next_rec.to(cur.spec.recurrent_dtype),
            slot_id=cur.slot_id,
            seq_pos=cur.seq_pos + 1,
            is_valid=True,
        )
        return out, next_state
    except Exception as exc:
        cur.invalidate(f"{type(exc).__name__}: {exc}")
        raise


def gdn_block_decode_rollout(
    x: torch.Tensor,
    weights: GdnLayerWeights,
    cfg: Qwen38GdnConfig,
    state: GdnRequestState | None = None,
    *,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, GdnRequestState]:
    """Sequentially roll out `T` single-token `gdn_block_decode_step` calls."""
    cur = _prepare_state(cfg, state)
    if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] != cfg.hidden_size:
        cur.invalidate("invalid rollout input shape")
        raise ValueError(f"x must have shape [T>0, {cfg.hidden_size}], got {tuple(x.shape)}")
    outputs = []
    for idx in range(x.shape[0]):
        out_t, cur = gdn_block_decode_step(
            x[idx : idx + 1],
            weights,
            cfg,
            cur,
            compute_dtype=compute_dtype,
        )
        outputs.append(out_t)
    return torch.cat(outputs, dim=0), cur
