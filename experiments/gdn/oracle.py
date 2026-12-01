"""Independent Float64 mathematical oracle for Qwen3.8-27B GDN state updates.

This module implements the Gated DeltaNet chunked recurrence, token-by-token
decode recurrence, and causal short convolution purely from mathematical first
principles in Float64 using PyTorch/NumPy. It must NEVER import ``pypto`` or
``pypto-lib`` reference modules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ail.contracts.errors import UnsupportedShapeError

# Qwen3.8-27B GDN structural constants (pinned from model configuration).
QWEN3_8_GDN_H = 48
QWEN3_8_GDN_HG = 16
QWEN3_8_GDN_D = 128
QWEN3_8_GDN_CHUNK_TILE = 128
QWEN3_8_GDN_QKV_WIDTH = 10240
QWEN3_8_GDN_CONV_K = 4

FINAL_STATE_UNOWNED_SENTINEL = -1.0
CONV_STATE_UNOWNED_SENTINEL = -99.0

DEFAULT_FTOL = 1e-3
DEFAULT_DIFF_THD = 1e-3
DEFAULT_PCT_THD = 1e-6
DEFAULT_MAX_DIFF_HD = 1.0

DEFAULT_BF16_ATOL = 3e-3
DEFAULT_BF16_RTOL = 3e-3
DEFAULT_BF16_MAX_ERROR_RATIO = 0.02

ORACLE_DTYPE = torch.float64
DEFAULT_CPU_THREADS = 4


def configure_cpu_threads(max_threads: int = DEFAULT_CPU_THREADS) -> None:
    """Cap CPU threads to stay safely within host cgroup memory/CPU limits."""
    if max_threads < 1:
        raise ValueError(f"max_threads must be >= 1, got {max_threads}")
    torch.set_num_threads(min(torch.get_num_threads(), max_threads))


def _check_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")


def _build_row_base_table(
    t: int,
    starts: Sequence[int] = (0,),
    *,
    align: int = QWEN3_8_GDN_CHUNK_TILE,
) -> torch.Tensor:
    starts_tuple = tuple(int(s) for s in starts)
    if (
        not starts_tuple
        or starts_tuple[0] != 0
        or any(a >= b for a, b in zip(starts_tuple, starts_tuple[1:]))
    ):
        raise UnsupportedShapeError(
            f"row starts must be strictly increasing from 0, got {starts_tuple!r}"
        )
    if starts_tuple[-1] >= t or any(s % align != 0 for s in starts_tuple):
        raise UnsupportedShapeError(
            f"row starts must be {align}-aligned and < T={t}, got {starts_tuple!r}"
        )
    table = torch.empty(t, dtype=torch.int32)
    for start, end in zip(starts_tuple, (*starts_tuple[1:], t)):
        table[start:end] = start
    return table


def oracle_chunk_cumsum(g: torch.Tensor, chunk: int = QWEN3_8_GDN_CHUNK_TILE) -> torch.Tensor:
    """Compute chunk-local prefix sum of gate logits: [T, H] -> [T, H] FP64."""
    configure_cpu_threads()
    if g.ndim != 2:
        raise UnsupportedShapeError(f"g must be 2D [T, H], got shape {tuple(g.shape)}")
    t, h = g.shape
    _check_positive_int("t", t)
    _check_positive_int("h", h)
    _check_positive_int("chunk", chunk)
    if t % chunk != 0:
        raise UnsupportedShapeError(f"T={t} must be divisible by chunk={chunk}")

    gf = g.to(ORACLE_DTYPE)
    out = torch.zeros((t, h), dtype=ORACLE_DTYPE)
    for t0 in range(0, t, chunk):
        out[t0 : t0 + chunk] = gf[t0 : t0 + chunk].cumsum(dim=0)
    return out


def oracle_kkt(
    k: torch.Tensor,
    beta: torch.Tensor,
    g_sum_th: torch.Tensor,
    chunk: int = QWEN3_8_GDN_CHUNK_TILE,
) -> torch.Tensor:
    """Compute strictly lower-triangular gated key-key matrix: -> [T, H, chunk] FP64."""
    configure_cpu_threads()
    if k.ndim != 3:
        raise UnsupportedShapeError(f"k must be 3D [T, HG, D], got {tuple(k.shape)}")
    t, hg, d = k.shape
    _check_positive_int("t", t)
    _check_positive_int("hg", hg)
    _check_positive_int("d", d)
    _check_positive_int("chunk", chunk)
    if t % chunk != 0:
        raise UnsupportedShapeError(f"T={t} must be divisible by chunk={chunk}")
    if beta.ndim != 2 or beta.shape[0] != t:
        raise UnsupportedShapeError(f"beta must be [T, H] with T={t}, got {tuple(beta.shape)}")
    h = beta.shape[1]
    _check_positive_int("h", h)
    if h % hg != 0:
        raise UnsupportedShapeError(f"H={h} must be divisible by HG={hg}")
    if tuple(g_sum_th.shape) != (t, h):
        raise UnsupportedShapeError(
            f"g_sum_th must have shape ({t}, {h}), got {tuple(g_sum_th.shape)}"
        )

    grp = h // hg
    kf = k.to(ORACLE_DTYPE)
    bf = beta.to(ORACLE_DTYPE)
    gf = g_sum_th.to(ORACLE_DTYPE)

    rows = torch.arange(chunk)[:, None]
    cols = torch.arange(chunk)[None, :]
    strict_lower = (rows > cols).to(ORACLE_DTYPE)

    out = torch.zeros((t, h, chunk), dtype=ORACLE_DTYPE)
    for t0 in range(0, t, chunk):
        for hh in range(h):
            kc = kf[t0 : t0 + chunk, hh // grp, :]
            gc = gf[t0 : t0 + chunk, hh]
            diff = gc[:, None] - gc[None, :]
            decay = torch.where(diff <= 0.0, torch.exp(diff), torch.zeros_like(diff))
            gated = (kc @ kc.T) * decay * bf[t0 : t0 + chunk, hh, None]
            out[t0 : t0 + chunk, hh, :] = gated * strict_lower
    return out


def oracle_solve_tril(
    a: torch.Tensor,
    chunk: int = QWEN3_8_GDN_CHUNK_TILE,
) -> torch.Tensor:
    """Compute (I + A)^-1 per chunk and head in FP64: [T, H, chunk] -> [T, H, chunk]."""
    configure_cpu_threads()
    if a.ndim != 3:
        raise UnsupportedShapeError(f"a must be 3D [T, H, chunk], got {tuple(a.shape)}")
    t, h, c_dim = a.shape
    _check_positive_int("t", t)
    _check_positive_int("h", h)
    _check_positive_int("chunk", chunk)
    if t % chunk != 0 or c_dim != chunk:
        raise UnsupportedShapeError(
            f"a shape {tuple(a.shape)} incompatible with chunk={chunk}"
        )

    af = a.to(ORACLE_DTYPE)
    eye = torch.eye(chunk, dtype=ORACLE_DTYPE)
    out = torch.zeros_like(af)
    for t0 in range(0, t, chunk):
        for hh in range(h):
            out[t0 : t0 + chunk, hh, :] = torch.linalg.inv(eye + af[t0 : t0 + chunk, hh, :])
    return out


def oracle_wy_fast(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    a_inv: torch.Tensor,
    g_sum_th: torch.Tensor,
    chunk: int = QWEN3_8_GDN_CHUNK_TILE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute WY representation (W, U), both [T, H, D] FP64."""
    configure_cpu_threads()
    if k.ndim != 3 or v.ndim != 3:
        raise UnsupportedShapeError("k and v must be 3D tensors")
    t, hg, d = k.shape
    if v.shape[0] != t or v.shape[2] != d:
        raise UnsupportedShapeError(
            f"k shape {tuple(k.shape)} incompatible with v shape {tuple(v.shape)}"
        )
    h = v.shape[1]
    _check_positive_int("t", t)
    _check_positive_int("h", h)
    _check_positive_int("hg", hg)
    _check_positive_int("d", d)
    _check_positive_int("chunk", chunk)
    if t % chunk != 0 or h % hg != 0:
        raise UnsupportedShapeError(f"T={t} % chunk={chunk} or H={h} % HG={hg} != 0")
    if tuple(beta.shape) != (t, h) or tuple(g_sum_th.shape) != (t, h):
        raise UnsupportedShapeError("beta and g_sum_th must have shape [T, H]")
    if tuple(a_inv.shape) != (t, h, chunk):
        raise UnsupportedShapeError("a_inv must have shape [T, H, chunk]")

    grp = h // hg
    kf = k.to(ORACLE_DTYPE)
    vf = v.to(ORACLE_DTYPE)
    bf = beta.to(ORACLE_DTYPE)
    af = a_inv.to(ORACLE_DTYPE)
    gf = g_sum_th.to(ORACLE_DTYPE)

    w = torch.zeros((t, h, d), dtype=ORACLE_DTYPE)
    u = torch.zeros((t, h, d), dtype=ORACLE_DTYPE)
    for t0 in range(0, t, chunk):
        for hh in range(h):
            ab = af[t0 : t0 + chunk, hh, :]
            bc = bf[t0 : t0 + chunk, hh, None]
            gc = gf[t0 : t0 + chunk, hh, None]
            kg = kf[t0 : t0 + chunk, hh // grp, :] * bc * torch.exp(gc)
            u[t0 : t0 + chunk, hh, :] = ab @ (vf[t0 : t0 + chunk, hh, :] * bc)
            w[t0 : t0 + chunk, hh, :] = ab @ kg
    return w, u


def oracle_chunk_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g_sum: torch.Tensor,
    row_base: torch.Tensor | None = None,
    initial_final_state_vk: torch.Tensor | None = None,
    state_rows: Sequence[int] | torch.Tensor | None = None,
    row_ends: Sequence[int] | torch.Tensor | None = None,
    *,
    chunk: int = QWEN3_8_GDN_CHUNK_TILE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure Float64 inter-chunk state recurrence from mathematical first principles.

    Inputs follow the ``gdn_chunk_h_final`` tensor contract:
      - ``k``: ``[T, HG, D]``
      - ``w``: ``[T, H, D]``
      - ``u``: ``[T, H, D]``
      - ``g_sum``: ``[H, T]`` (head-major kernel layout)
      - ``row_base``: optional ``[T]`` int32/int64 packed sequence start offsets
      - ``initial_final_state_vk``: optional ``[pool_rows, H, D, D]`` in ``[V, K]`` layout
      - ``state_rows`` / ``row_ends``: per-owner pool row index and exclusive token end

    Returns ``(state_snapshots, v_new, final_state_vk)`` in ``torch.float64``:
      - ``state_snapshots``: ``[(T // chunk) * H * D, D]`` entering-chunk ``[K, V]`` states
      - ``v_new``: ``[T, H, D]`` residual-corrected values
      - ``final_state_vk``: ``[pool_rows, H, D, D]`` exiting ``[V, K]`` states (unowned rows
        preserved verbatim, e.g. ``-1.0`` sentinel)
    """
    configure_cpu_threads()
    if k.ndim != 3 or w.ndim != 3 or u.ndim != 3:
        raise UnsupportedShapeError("k, w, and u must be 3D tensors")
    t, hg, d = k.shape
    _check_positive_int("t", t)
    _check_positive_int("hg", hg)
    _check_positive_int("d", d)
    _check_positive_int("chunk", chunk)
    if t % chunk != 0:
        raise UnsupportedShapeError(f"T={t} must be a positive multiple of chunk={chunk}")

    if w.shape[0] != t or w.shape[2] != d or tuple(u.shape) != tuple(w.shape):
        raise UnsupportedShapeError(
            f"w shape {tuple(w.shape)} and u shape {tuple(u.shape)} must match [T={t}, H, D={d}]"
        )
    h = w.shape[1]
    _check_positive_int("h", h)
    if h % hg != 0:
        raise UnsupportedShapeError(f"H={h} must be divisible by HG={hg}")
    if g_sum.ndim != 2 or tuple(g_sum.shape) != (h, t):
        raise UnsupportedShapeError(
            f"g_sum must have shape ({h}, {t}), got {tuple(g_sum.shape)}"
        )

    if row_base is not None:
        if row_base.ndim != 1 or row_base.shape[0] != t:
            raise UnsupportedShapeError(
                f"row_base must have shape ({t},), got {tuple(row_base.shape)}"
            )
        row_base_list = [int(v) for v in row_base.tolist()]
    else:
        row_base_list = [0] * t

    if initial_final_state_vk is None:
        pool_rows = 1 if state_rows is None else max(int(r) for r in state_rows) + 1
        final_state_vk = torch.zeros((pool_rows, h, d, d), dtype=ORACLE_DTYPE)
    else:
        if initial_final_state_vk.ndim != 4 or tuple(initial_final_state_vk.shape[1:]) != (h, d, d):
            raise UnsupportedShapeError(
                f"initial_final_state_vk must have shape [pool_rows, {h}, {d}, {d}], "
                f"got {tuple(initial_final_state_vk.shape)}"
            )
        pool_rows = initial_final_state_vk.shape[0]
        _check_positive_int("pool_rows", pool_rows)
        final_state_vk = initial_final_state_vk.to(ORACLE_DTYPE).clone()

    if state_rows is None:
        if pool_rows != 1:
            raise UnsupportedShapeError(
                "state_rows must be provided when initial_final_state_vk has pool_rows > 1"
            )
        rows_list = [0]
    else:
        rows_list = [int(r) for r in (state_rows.tolist() if isinstance(state_rows, torch.Tensor) else state_rows)]
    if not rows_list:
        raise UnsupportedShapeError("state_rows must be non-empty")
    if len(set(rows_list)) != len(rows_list) or any(r < 0 or r >= pool_rows for r in rows_list):
        raise UnsupportedShapeError(
            f"state_rows={rows_list!r} must be unique and within [0, {pool_rows})"
        )

    if row_ends is None:
        if len(rows_list) != 1:
            raise UnsupportedShapeError("row_ends must be provided when multiple state_rows exist")
        ends_list = [t]
    else:
        ends_list = [int(e) for e in (row_ends.tolist() if isinstance(row_ends, torch.Tensor) else row_ends)]
    if len(ends_list) != len(rows_list):
        raise UnsupportedShapeError(
            f"len(row_ends)={len(ends_list)} must equal len(state_rows)={len(rows_list)}"
        )
    if ends_list[-1] != t or any(a >= b for a, b in zip(ends_list, ends_list[1:])):
        raise UnsupportedShapeError(f"row_ends={ends_list!r} must strictly increase to T={t}")
    starts_list = [0, *ends_list[:-1]]
    if any(start % chunk != 0 or end % chunk != 0 for start, end in zip(starts_list, ends_list)):
        raise UnsupportedShapeError(
            f"owner spans {list(zip(starts_list, ends_list))} must be aligned to chunk={chunk}"
        )

    grp = h // hg
    nc = t // chunk
    kf = k.to(ORACLE_DTYPE)
    wf = w.to(ORACLE_DTYPE)
    uf = u.to(ORACLE_DTYPE)
    gf = g_sum.to(ORACLE_DTYPE)

    state_snapshots = torch.zeros((nc * h * d, d), dtype=ORACLE_DTYPE)
    v_new = torch.zeros((t, h, d), dtype=ORACLE_DTYPE)

    for owner, (start, end) in enumerate(zip(starts_list, ends_list)):
        pool_row = rows_list[owner]
        # Pool holds [V, K]; internal chunk recurrence operates on [K, V].
        initial_kv = final_state_vk[pool_row].transpose(-2, -1).contiguous()
        owner_chunks = (end - start) // chunk
        for hh in range(h):
            kh = hh // grp
            s_cur = initial_kv[hh].clone()
            for ci in range(owner_chunks):
                t0 = start + ci * chunk
                if ci > 0 and row_base_list[t0] == t0:
                    s_cur.zero_()
                snap_row = ((t0 // chunk) * h + hh) * d
                state_snapshots[snap_row : snap_row + d, :] = s_cur

                gc = gf[hh, t0 : t0 + chunk]
                g_last = gc[-1]
                wc = wf[t0 : t0 + chunk, hh, :]
                uc = uf[t0 : t0 + chunk, hh, :]
                vc = uc - wc @ s_cur
                v_new[t0 : t0 + chunk, hh, :] = vc

                coeff = torch.exp(g_last - gc)[:, None]
                kc = kf[t0 : t0 + chunk, kh, :]
                kv = kc.t() @ (vc * coeff)
                s_cur = torch.exp(g_last) * s_cur + kv
            final_state_vk[pool_row, hh] = s_cur.t()

    return state_snapshots, v_new, final_state_vk


def oracle_chunk_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v_new: torch.Tensor,
    state_snapshots: torch.Tensor,
    g_sum: torch.Tensor,
    chunk: int = QWEN3_8_GDN_CHUNK_TILE,
) -> torch.Tensor:
    """Pure Float64 stage-6 chunk output (inter-chunk + intra-chunk): -> [T, H, D] FP64."""
    configure_cpu_threads()
    if q.ndim != 3 or k.ndim != 3 or v_new.ndim != 3:
        raise UnsupportedShapeError("q, k, and v_new must be 3D tensors")
    t, hg, d = q.shape
    _check_positive_int("t", t)
    _check_positive_int("hg", hg)
    _check_positive_int("d", d)
    _check_positive_int("chunk", chunk)
    if t % chunk != 0 or tuple(k.shape) != (t, hg, d):
        raise UnsupportedShapeError("q and k must share [T, HG, D] with T % chunk == 0")
    h = v_new.shape[1]
    _check_positive_int("h", h)
    if h % hg != 0 or tuple(v_new.shape) != (t, h, d):
        raise UnsupportedShapeError("v_new shape incompatible with q/k")
    nc = t // chunk
    if tuple(state_snapshots.shape) == (nc * h * d, d):
        sf = state_snapshots.to(ORACLE_DTYPE).reshape(nc, h, d, d)
    elif tuple(state_snapshots.shape) == (nc, h, d, d):
        sf = state_snapshots.to(ORACLE_DTYPE)
    else:
        raise UnsupportedShapeError(
            f"state_snapshots has unexpected shape {tuple(state_snapshots.shape)}"
        )
    if tuple(g_sum.shape) != (h, t):
        raise UnsupportedShapeError(f"g_sum must have shape ({h}, {t})")

    grp = h // hg
    qf = q.to(ORACLE_DTYPE)
    kf = k.to(ORACLE_DTYPE)
    vf = v_new.to(ORACLE_DTYPE)
    gf = g_sum.to(ORACLE_DTYPE)

    rows = torch.arange(chunk)[:, None]
    cols = torch.arange(chunk)[None, :]
    causal = (rows >= cols).to(ORACLE_DTYPE)
    zero = torch.zeros((chunk, chunk), dtype=ORACLE_DTYPE)

    out = torch.zeros((t, h, d), dtype=ORACLE_DTYPE)
    for ci in range(nc):
        t0 = ci * chunk
        for hh in range(h):
            qc = qf[t0 : t0 + chunk, hh // grp, :]
            kc = kf[t0 : t0 + chunk, hh // grp, :]
            gc = gf[hh, t0 : t0 + chunk]
            inter = (qc @ sf[ci, hh]) * torch.exp(gc)[:, None]
            gate = torch.exp(torch.minimum(gc[:, None] - gc[None, :], zero))
            intra = ((qc @ kc.t()) * gate * causal) @ vf[t0 : t0 + chunk, hh, :]
            out[t0 : t0 + chunk, hh, :] = inter + intra
    return out


def oracle_recurrent_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    initial_state_kv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure Float64 token-by-token GDN decode recurrence.

    For each token t and value head hh (key head kh = hh // (H // HG)):
        S = S * exp(g[t, hh])
        delta = (v[t, hh] - S^T @ k[t, kh]) * beta[t, hh]
        S = S + outer(k[t, kh], delta)
        o[t, hh] = S^T @ q[t, kh]

    Returns ``(o [T, H, D], final_state_kv [H, D, D])`` in ``torch.float64``.
    """
    configure_cpu_threads()
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise UnsupportedShapeError("q, k, and v must be 3D tensors")
    t, hg, d = k.shape
    _check_positive_int("t", t)
    _check_positive_int("hg", hg)
    _check_positive_int("d", d)
    if tuple(q.shape) != (t, hg, d):
        raise UnsupportedShapeError(f"q shape {tuple(q.shape)} must match k shape {tuple(k.shape)}")
    if v.shape[0] != t or v.shape[2] != d:
        raise UnsupportedShapeError(f"v shape {tuple(v.shape)} incompatible with [T={t}, H, D={d}]")
    h = v.shape[1]
    _check_positive_int("h", h)
    if h % hg != 0:
        raise UnsupportedShapeError(f"H={h} must be divisible by HG={hg}")
    if tuple(beta.shape) != (t, h) or tuple(g.shape) != (t, h):
        raise UnsupportedShapeError(
            f"beta {tuple(beta.shape)} and g {tuple(g.shape)} must have shape ({t}, {h})"
        )

    if initial_state_kv is None:
        state = torch.zeros((h, d, d), dtype=ORACLE_DTYPE)
    else:
        if tuple(initial_state_kv.shape) != (h, d, d):
            raise UnsupportedShapeError(
                f"initial_state_kv must have shape ({h}, {d}, {d}), "
                f"got {tuple(initial_state_kv.shape)}"
            )
        state = initial_state_kv.to(ORACLE_DTYPE).clone()

    grp = h // hg
    qf = q.to(ORACLE_DTYPE)
    kf = k.to(ORACLE_DTYPE)
    vf = v.to(ORACLE_DTYPE)
    bf = beta.to(ORACLE_DTYPE)
    gf = g.to(ORACLE_DTYPE)

    o = torch.zeros((t, h, d), dtype=ORACLE_DTYPE)
    for hh in range(h):
        kh = hh // grp
        s = state[hh]
        for ti in range(t):
            k_t = kf[ti, kh, :]
            s = s * torch.exp(gf[ti, hh])
            delta = (vf[ti, hh, :] - s.t() @ k_t) * bf[ti, hh]
            s = s + k_t[:, None] * delta[None, :]
            o[ti, hh, :] = s.t() @ qf[ti, kh, :]
        state[hh] = s
    return o, state


def oracle_chunked_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    initial_state_kv: torch.Tensor | None = None,
    *,
    chunk: int = QWEN3_8_GDN_CHUNK_TILE,
    narrow_fp16: bool = False,
) -> dict[str, torch.Tensor]:
    """Full 6-stage chunked GDN reference in FP64 (with optional FP16 boundary narrowing)."""
    configure_cpu_threads()
    g_sum_th = oracle_chunk_cumsum(g, chunk=chunk)
    a = oracle_kkt(k, beta, g_sum_th, chunk=chunk)
    a_in = a.to(torch.float16) if narrow_fp16 else a
    a_inv = oracle_solve_tril(a_in, chunk=chunk)
    a_inv_in = a_inv.to(torch.float16) if narrow_fp16 else a_inv
    w, u = oracle_wy_fast(k, v, beta, a_inv_in, g_sum_th, chunk=chunk)
    w_in = w.to(torch.float16) if narrow_fp16 else w
    u_in = u.to(torch.float16) if narrow_fp16 else u
    g_sum_ht = g_sum_th.t().contiguous()
    if initial_state_kv is not None:
        h, d, _ = initial_state_kv.shape
        init_pool = initial_state_kv.transpose(-2, -1).contiguous().reshape(1, h, d, d)
    else:
        init_pool = None
    state_snaps, v_new, final_vk = oracle_chunk_h(
        k, w_in, u_in, g_sum_ht, initial_final_state_vk=init_pool, chunk=chunk
    )
    state_in = state_snaps.to(torch.float16) if narrow_fp16 else state_snaps
    v_new_in = v_new.to(torch.float16) if narrow_fp16 else v_new
    o = oracle_chunk_o(q, k, v_new_in, state_in, g_sum_ht, chunk=chunk)
    return {
        "g_sum": g_sum_ht,
        "w": w_in,
        "u": u_in,
        "state": state_snaps,
        "v_new": v_new,
        "final_state_vk": final_vk,
        "final_state_kv": final_vk[0].transpose(-2, -1).contiguous(),
        "o": o,
    }


def generate_gdn_chunk_inputs(
    t: int = 256,
    h: int = QWEN3_8_GDN_H,
    hg: int = QWEN3_8_GDN_HG,
    d: int = QWEN3_8_GDN_D,
    chunk: int = QWEN3_8_GDN_CHUNK_TILE,
    *,
    seed: int = 42,
    resume: bool = True,
    starts: Sequence[int] = (0,),
    owner_starts: Sequence[int] = (0,),
    state_rows: Sequence[int] = (2,),
    pool_rows: int = 4,
    g_scale: float = 1.0,
) -> dict[str, Any]:
    """Generate fixed-seed synthetic GDN chunk inputs matching the Qwen3.8 contract."""
    configure_cpu_threads()
    _check_positive_int("t", t)
    _check_positive_int("h", h)
    _check_positive_int("hg", hg)
    _check_positive_int("d", d)
    _check_positive_int("chunk", chunk)
    _check_positive_int("pool_rows", pool_rows)
    if t % chunk != 0:
        raise UnsupportedShapeError(f"T={t} must be divisible by chunk={chunk}")
    if h % hg != 0:
        raise UnsupportedShapeError(f"H={h} must be divisible by HG={hg}")

    starts_tuple = tuple(int(s) for s in starts)
    owner_tuple = tuple(int(s) for s in owner_starts)
    rows_tuple = tuple(int(r) for r in state_rows)
    if (
        len(owner_tuple) != len(rows_tuple)
        or not owner_tuple
        or owner_tuple[0] != 0
        or any(s not in starts_tuple for s in owner_tuple)
        or len(set(rows_tuple)) != len(rows_tuple)
        or any(r < 0 or r >= pool_rows for r in rows_tuple)
    ):
        raise UnsupportedShapeError(
            "owner_starts must start at 0, align to starts, and map to unique pool rows"
        )

    def _gen(offset: int) -> torch.Generator:
        return torch.Generator().manual_seed(seed + offset)

    q = F.normalize(torch.randn((t, hg, d), dtype=torch.float16, generator=_gen(1)), dim=-1, p=2)
    k = F.normalize(torch.randn((t, hg, d), dtype=torch.float16, generator=_gen(2)), dim=-1, p=2)
    v = torch.randn((t, h, d), dtype=torch.float16, generator=_gen(3))
    beta = torch.rand((t, h), dtype=torch.float16, generator=_gen(4))
    g = F.logsigmoid(torch.randn((t, h), dtype=torch.float32, generator=_gen(5))) * float(g_scale)

    g_sum_th = oracle_chunk_cumsum(g, chunk=chunk)
    a16 = oracle_kkt(k, beta, g_sum_th, chunk=chunk).to(torch.float16)
    a_inv16 = oracle_solve_tril(a16, chunk=chunk).to(torch.float16)
    w_fp64, u_fp64 = oracle_wy_fast(k, v, beta, a_inv16, g_sum_th, chunk=chunk)

    row_base = _build_row_base_table(t, starts_tuple, align=chunk)
    ends_tuple = owner_tuple[1:] + (t,)

    final_state = torch.full(
        (pool_rows, h, d, d), FINAL_STATE_UNOWNED_SENTINEL, dtype=torch.float32
    )
    for owner, row in enumerate(rows_tuple):
        if resume:
            state_gen = torch.Generator().manual_seed(seed + 49 + owner)
            final_state[row] = torch.randn((h, d, d), generator=state_gen, dtype=torch.float32) * 0.02
        else:
            final_state[row] = 0.0

    return {
        "q": q,
        "k": k,
        "v": v,
        "beta": beta,
        "g": g,
        "w": w_fp64.to(torch.float16),
        "u": u_fp64.to(torch.float16),
        "g_sum": g_sum_th.t().contiguous().to(torch.float32),
        "g_sum_th": g_sum_th,
        "row_base": row_base,
        "state_rows": torch.tensor(rows_tuple, dtype=torch.int32),
        "row_ends": torch.tensor(ends_tuple, dtype=torch.int32),
        "final_state": final_state,
        "seed": seed,
        "resume": resume,
        "starts": starts_tuple,
        "owner_starts": owner_tuple,
        "weight_source": "synthetic_random",
        "precision": "FP16_io_FP32_state",
    }


def generate_short_conv_inputs(
    t: int = 256,
    c: int = QWEN3_8_GDN_QKV_WIDTH,
    k: int = QWEN3_8_GDN_CONV_K,
    *,
    seed: int = 42,
    resume: bool = True,
    state_row: int = 2,
    pool_rows: int = 4,
    starts: Sequence[int] = (0,),
) -> dict[str, Any]:
    """Generate fixed-seed synthetic short_conv inputs with optional nonzero conv_state."""
    configure_cpu_threads()
    _check_positive_int("t", t)
    _check_positive_int("c", c)
    _check_positive_int("k", k)
    _check_positive_int("pool_rows", pool_rows)
    if k < 2:
        raise UnsupportedShapeError(f"conv kernel k must be >= 2, got {k}")
    if state_row < 0 or state_row >= pool_rows:
        raise UnsupportedShapeError(
            f"state_row={state_row} must be within [0, {pool_rows})"
        )

    gen_x = torch.Generator().manual_seed(seed + 101)
    gen_w = torch.Generator().manual_seed(seed + 102)
    gen_s = torch.Generator().manual_seed(seed + 103)

    x_tokens = torch.randn((t, c), generator=gen_x, dtype=torch.float32).to(torch.bfloat16)
    conv_w = ((torch.rand((k, c), generator=gen_w, dtype=torch.float32) * 2.0 - 1.0) * (k ** -0.5))

    conv_state = torch.full(
        (pool_rows, k - 1, c), CONV_STATE_UNOWNED_SENTINEL, dtype=torch.bfloat16
    )
    if resume:
        conv_state[state_row] = torch.randn((k - 1, c), generator=gen_s, dtype=torch.float32).to(
            torch.bfloat16
        )
    else:
        conv_state[state_row] = 0.0

    x_pad = torch.cat([conv_state[state_row], x_tokens], dim=0).contiguous()
    row_base = _build_row_base_table(t, starts, align=16)

    return {
        "x_pad": x_pad,
        "w": conv_w,
        "row_base": row_base,
        "state_row": state_row,
        "conv_state": conv_state,
        "seed": seed,
        "resume": resume,
        "starts": tuple(int(s) for s in starts),
        "weight_source": "synthetic_random",
        "precision": "BF16_io_FP32_weight",
    }


def oracle_short_conv(
    x_pad: torch.Tensor,
    conv_w: torch.Tensor,
    state_row: int | None = None,
    conv_state_pool: torch.Tensor | None = None,
    row_base: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure Float64 causal short convolution + SiLU + BF16 [K-1, C] conv_state hand-off."""
    configure_cpu_threads()
    if x_pad.ndim != 2 or conv_w.ndim != 2:
        raise UnsupportedShapeError("x_pad and conv_w must be 2D tensors")
    k, c = conv_w.shape
    _check_positive_int("k", k)
    _check_positive_int("c", c)
    if k < 2:
        raise UnsupportedShapeError(f"conv kernel k must be >= 2, got {k}")
    if x_pad.shape[1] != c or x_pad.shape[0] <= k - 1:
        raise UnsupportedShapeError(
            f"x_pad shape {tuple(x_pad.shape)} incompatible with k={k}, c={c}"
        )
    t = x_pad.shape[0] - (k - 1)

    if row_base is not None:
        if row_base.ndim != 1 or row_base.shape[0] != t:
            raise UnsupportedShapeError(
                f"row_base must have shape ({t},), got {tuple(row_base.shape)}"
            )

    xf = x_pad.to(ORACLE_DTYPE)
    wf = conv_w.to(ORACLE_DTYPE)
    acc = torch.zeros((t, c), dtype=ORACLE_DTYPE)
    for j in range(k):
        acc = acc + xf[j : j + t] * wf[j]

    if row_base is not None:
        positions = torch.arange(t)
        rb = row_base.to(torch.int64)
        for j in range(k - 1):
            crossing = (rb > 0) & (positions + j - (k - 1) < rb)
            if bool(crossing.any()):
                acc[crossing] = acc[crossing] - xf[j : j + t][crossing] * wf[j]

    y_silu = acc / (1.0 + torch.exp(-acc))
    tail_bf16 = x_pad[t : t + k - 1].to(torch.bfloat16).clone()

    if conv_state_pool is not None:
        if conv_state_pool.ndim != 3 or tuple(conv_state_pool.shape[1:]) != (k - 1, c):
            raise UnsupportedShapeError(
                f"conv_state_pool must have shape [pool_rows, {k - 1}, {c}], "
                f"got {tuple(conv_state_pool.shape)}"
            )
        if state_row is None or state_row < 0 or state_row >= conv_state_pool.shape[0]:
            raise UnsupportedShapeError(
                f"state_row={state_row!r} out of range for pool_rows={conv_state_pool.shape[0]}"
            )
        pool_out = conv_state_pool.to(torch.bfloat16).clone()
        pool_out[state_row] = tail_bf16
        return y_silu, pool_out

    return y_silu, tail_bf16


@dataclass(frozen=True)
class GdnComparisonMetrics:
    """Structured numeric comparison summary against the independent oracle."""

    passed: bool
    frob: float | None
    max_abs: float
    peak_ref: float
    ratio_reldiff_ok: bool
    ratio_reldiff_error_count: int
    ratio_reldiff_worst: float
    unowned_sentinel_ok: bool | None
    bf16_allclose_ok: bool | None
    bf16_error_ratio: float | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_gdn_metrics(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    ftol: float = DEFAULT_FTOL,
    diff_thd: float = DEFAULT_DIFF_THD,
    pct_thd: float = DEFAULT_PCT_THD,
    max_diff_hd: float = DEFAULT_MAX_DIFF_HD,
    owned_rows: Sequence[int] | None = None,
    sentinel_value: float | None = None,
    bf16_atol: float | None = None,
    bf16_rtol: float | None = None,
    bf16_max_error_ratio: float | None = None,
) -> GdnComparisonMetrics:
    """Evaluate Frobenius relative error, ratio_reldiff, max abs diff, and sentinel invariance."""
    if (
        isinstance(diff_thd, bool)
        or not isinstance(diff_thd, (int, float))
        or not math.isfinite(diff_thd)
        or diff_thd <= 0.0
    ):
        raise ValueError(f"diff_thd must be a positive finite float, got {diff_thd!r}")
    if tuple(actual.shape) != tuple(expected.shape):
        return GdnComparisonMetrics(
            passed=False,
            frob=math.inf,
            max_abs=math.inf,
            peak_ref=0.0,
            ratio_reldiff_ok=False,
            ratio_reldiff_error_count=-1,
            ratio_reldiff_worst=math.inf,
            unowned_sentinel_ok=False if sentinel_value is not None else None,
            bf16_allclose_ok=False if bf16_atol is not None else None,
            bf16_error_ratio=None,
            detail=f"shape mismatch: actual={tuple(actual.shape)} vs expected={tuple(expected.shape)}",
        )

    act_cpu = actual.detach().cpu()
    exp_cpu = expected.detach().cpu()

    unowned_sentinel_ok: bool | None = None
    if owned_rows is not None:
        owned_idx = list(owned_rows)
        if sentinel_value is not None:
            others = [r for r in range(act_cpu.shape[0]) if r not in owned_idx]
            unowned_sentinel_ok = (
                True if not others else bool((act_cpu[others] == sentinel_value).all().item())
            )
        act_scored = act_cpu[owned_idx]
        exp_scored = exp_cpu[owned_idx]
    else:
        act_scored = act_cpu
        exp_scored = exp_cpu

    act_f64 = act_scored.to(ORACLE_DTYPE)
    exp_f64 = exp_scored.to(ORACLE_DTYPE)

    if bool(torch.isnan(act_f64).any() or torch.isinf(act_f64).any()):
        return GdnComparisonMetrics(
            passed=False,
            frob=math.inf,
            max_abs=math.inf,
            peak_ref=float(torch.nan_to_num(exp_f64.abs()).max().item()) if exp_f64.numel() else 0.0,
            ratio_reldiff_ok=False,
            ratio_reldiff_error_count=act_f64.numel(),
            ratio_reldiff_worst=math.inf,
            unowned_sentinel_ok=unowned_sentinel_ok,
            bf16_allclose_ok=False if bf16_atol is not None else None,
            bf16_error_ratio=1.0 if bf16_atol is not None else None,
            detail="actual contains NaN or Inf",
        )
    if bool(torch.isnan(exp_f64).any() or torch.isinf(exp_f64).any()):
        return GdnComparisonMetrics(
            passed=False,
            frob=math.inf,
            max_abs=math.inf,
            peak_ref=math.inf,
            ratio_reldiff_ok=False,
            ratio_reldiff_error_count=exp_f64.numel(),
            ratio_reldiff_worst=math.inf,
            unowned_sentinel_ok=unowned_sentinel_ok,
            bf16_allclose_ok=False if bf16_atol is not None else None,
            bf16_error_ratio=1.0 if bf16_atol is not None else None,
            detail="expected contains NaN or Inf",
        )

    diff_f64 = (act_f64 - exp_f64).abs()
    max_abs = float(diff_f64.max().item()) if diff_f64.numel() else 0.0
    peak_ref = float(exp_f64.abs().max().item()) if exp_f64.numel() else 0.0

    # Use numpy float64 norm for cross-check independence.
    exp_np = exp_f64.numpy()
    diff_np = (act_f64 - exp_f64).numpy()
    denom_frob = float(np.sqrt(np.sum(exp_np * exp_np)))
    frob = None if denom_frob == 0.0 else float(np.sqrt(np.sum(diff_np * diff_np)) / denom_frob)

    act_f32 = act_scored.to(torch.float32)
    exp_f32 = exp_scored.to(torch.float32)
    diff_abs = (act_f32 - exp_f32).abs()
    small_value_floor = (1.0 / (1 << 14)) / diff_thd
    denom = (
        torch.maximum(
            torch.maximum(act_f32.abs(), exp_f32.abs()),
            torch.full_like(act_f32, small_value_floor),
        )
        + 1e-9
    )
    rdiff = torch.where(diff_abs < diff_thd, diff_abs, diff_abs / denom)
    bad_mask = rdiff > diff_thd
    error_count = int(bad_mask.sum().item())
    numel = max(act_f32.numel(), 1)
    worst_rdiff = float(rdiff[bad_mask].max().item()) if error_count > 0 else 0.0
    pct_threshold = round(pct_thd * act_f32.numel())
    ratio_reldiff_ok = (error_count <= pct_threshold) and (worst_rdiff < max_diff_hd)

    frob_ok = True if frob is None else (frob <= ftol)

    bf16_allclose_ok: bool | None = None
    bf16_error_ratio: float | None = None
    if bf16_atol is not None and bf16_rtol is not None and bf16_max_error_ratio is not None:
        tol = bf16_atol + bf16_rtol * exp_f32.abs()
        bf16_bad = int((diff_abs > tol).sum().item())
        bf16_error_ratio = bf16_bad / numel
        bf16_allclose_ok = bf16_bad <= round(bf16_max_error_ratio * act_f32.numel())

    passed = (
        frob_ok
        and ratio_reldiff_ok
        and (unowned_sentinel_ok is not False)
        and (bf16_allclose_ok is not False)
    )
    detail_parts = [
        f"frob={frob:.4e}" if frob is not None else "frob=n/a(zero_ref)",
        f"max_abs={max_abs:.4e}",
        f"ratio_reldiff_err={error_count}/{act_f32.numel()}(worst={worst_rdiff:.4e})",
    ]
    if unowned_sentinel_ok is not None:
        detail_parts.append(f"unowned_sentinel_ok={unowned_sentinel_ok}")
    if bf16_allclose_ok is not None:
        detail_parts.append(
            f"bf16_allclose_ok={bf16_allclose_ok}(ratio={bf16_error_ratio:.4e})"
        )

    return GdnComparisonMetrics(
        passed=passed,
        frob=frob,
        max_abs=max_abs,
        peak_ref=peak_ref,
        ratio_reldiff_ok=ratio_reldiff_ok,
        ratio_reldiff_error_count=error_count,
        ratio_reldiff_worst=worst_rdiff,
        unowned_sentinel_ok=unowned_sentinel_ok,
        bf16_allclose_ok=bf16_allclose_ok,
        bf16_error_ratio=bf16_error_ratio,
        detail=", ".join(detail_parts),
    )


__all__ = [
    "CONV_STATE_UNOWNED_SENTINEL",
    "DEFAULT_BF16_ATOL",
    "DEFAULT_BF16_MAX_ERROR_RATIO",
    "DEFAULT_BF16_RTOL",
    "DEFAULT_DIFF_THD",
    "DEFAULT_FTOL",
    "DEFAULT_MAX_DIFF_HD",
    "DEFAULT_PCT_THD",
    "FINAL_STATE_UNOWNED_SENTINEL",
    "GdnComparisonMetrics",
    "ORACLE_DTYPE",
    "QWEN3_8_GDN_CHUNK_TILE",
    "QWEN3_8_GDN_CONV_K",
    "QWEN3_8_GDN_D",
    "QWEN3_8_GDN_H",
    "QWEN3_8_GDN_HG",
    "QWEN3_8_GDN_QKV_WIDTH",
    "configure_cpu_threads",
    "evaluate_gdn_metrics",
    "generate_gdn_chunk_inputs",
    "generate_short_conv_inputs",
    "oracle_chunk_cumsum",
    "oracle_chunk_h",
    "oracle_chunk_o",
    "oracle_chunked_delta_rule",
    "oracle_kkt",
    "oracle_recurrent_delta_rule",
    "oracle_short_conv",
    "oracle_solve_tril",
    "oracle_wy_fast",
]
