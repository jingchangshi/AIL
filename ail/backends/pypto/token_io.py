"""Ascend950 (A5) PyPTO Embedding Lookup, Untied LM Head, and Deterministic Argmax."""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.full_config import Qwen38FullConfig

_TOKEN_IO_PROGRAM_CACHE: WeakKeyDictionary[
    PyPTOBackend, WeakValueDictionary[str, CompiledProgramHandle]
] = WeakKeyDictionary()

_T_DYN = pl.dynamic("T_DYN")
_LM_HEAD_BATCH_TOKENS = 16
_LM_HEAD_CORES = 24
_EMBED_CORES = 24
_SUPPORTED_RUNTIMES: tuple[str, ...] = (
    "tensormap_and_ringbuffer",
    "percounter",
    "host_build_graph",
)


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_aligned_dim(name: str, value: int) -> int:
    _validate_positive_int(name, value)
    if value < A5_CUBE_FRACTAL_ALIGN or value % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"{name} must be a multiple of {A5_CUBE_FRACTAL_ALIGN} for Ascend950 A5 alignment, "
            f"got {value}"
        )
    return value


def _select_largest_divisor(dim: int, candidates: tuple[int, ...]) -> int:
    for cand in candidates:
        if dim % cand == 0:
            return cand
    return A5_CUBE_FRACTAL_ALIGN


def _backend_runtime_name(backend: PyPTOBackend) -> str:
    runtime = getattr(backend, "_runtime_name", None)
    if isinstance(runtime, str) and runtime.strip():
        return runtime.strip()
    target = getattr(backend, "_target", None)
    if target is not None and hasattr(target, "runtime_kind"):
        kind = str(target.runtime_kind).strip()
        return "tensormap_and_ringbuffer" if kind == "simpler" else kind
    raise CompilationError("Unable to determine PyPTOBackend runtime")


def make_embed_tokens_kernel(
    vocab_size: int,
    hidden_size: int,
    *,
    dynamic_valid_t: bool = False,
) -> Callable[..., object]:
    """Build dynamic-T device-resident BF16 token embedding row-gather kernel."""
    _validate_positive_int("vocab_size", vocab_size)
    _validate_aligned_dim("hidden_size", hidden_size)
    h_tile = math.gcd(256, hidden_size)
    n_h = hidden_size // h_tile

    if dynamic_valid_t:

        @pl.jit
        def embed_tokens_lookup_vt(
            token_ids: pl.Tensor[[_T_DYN], pl.INT32],
            embed_weight: pl.Tensor[[vocab_size, hidden_size], pl.BF16],
            valid_t: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[_T_DYN, hidden_size], pl.BF16]],
        ) -> pl.Tensor[[_T_DYN, hidden_size], pl.BF16]:
            token_ids.bind_dynamic(0, _T_DYN)
            out.bind_dynamic(0, _T_DYN)
            t_dim = pl.tensor.dim(token_ids, 0)
            n_work = t_dim * n_h
            workers = pl.min(n_work, _EMBED_CORES)
            for blk in pl.spmd(workers, name_hint="embed_tokens_lookup_vt"):
                for work_id in pl.range(blk, n_work, workers):
                    ti = work_id // n_h
                    h0 = (work_id % n_h) * h_tile
                    if ti < valid_t:
                        tok_raw = pl.tensor.read(token_ids, [ti])
                        tok_safe = pl.max(pl.min(tok_raw, vocab_size - 1), 0)
                        tok_idx = pl.cast(tok_safe, target_type=pl.INDEX)
                        chunk = pl.slice(embed_weight, [1, h_tile], [tok_idx, h0])
                    else:
                        chunk = pl.full([1, h_tile], dtype=pl.BF16, value=0.0)
                    out = pl.assemble(out, chunk, [ti, h0])
            return out

        return embed_tokens_lookup_vt

    @pl.jit
    def embed_tokens_lookup(
        token_ids: pl.Tensor[[_T_DYN], pl.INT32],
        embed_weight: pl.Tensor[[vocab_size, hidden_size], pl.BF16],
        out: pl.Out[pl.Tensor[[_T_DYN, hidden_size], pl.BF16]],
    ) -> pl.Tensor[[_T_DYN, hidden_size], pl.BF16]:
        token_ids.bind_dynamic(0, _T_DYN)
        out.bind_dynamic(0, _T_DYN)
        t_dim = pl.tensor.dim(token_ids, 0)
        n_work = t_dim * n_h
        workers = pl.min(n_work, _EMBED_CORES)
        for blk in pl.spmd(workers, name_hint="embed_tokens_lookup"):
            for work_id in pl.range(blk, n_work, workers):
                ti = work_id // n_h
                h0 = (work_id % n_h) * h_tile
                tok_raw = pl.tensor.read(token_ids, [ti])
                tok_safe = pl.max(pl.min(tok_raw, vocab_size - 1), 0)
                tok_idx = pl.cast(tok_safe, target_type=pl.INDEX)
                chunk = pl.slice(embed_weight, [1, h_tile], [tok_idx, h0])
                out = pl.assemble(out, chunk, [ti, h0])
        return out

    return embed_tokens_lookup


def make_lm_head_t1_kernel(
    vocab_size: int,
    hidden_size: int,
    *,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build grid-stride A5 LM head kernel: ``x[row_idx:row_idx+1] @ W^T -> [1, vocab_size]``.

    Accepts dynamic-row ``x [T_DYN, hidden_size]`` plus scalar ``row_idx`` so
    both ``T=1`` Decode (``row_idx=0``) and Prefill last-token logits
    (``row_idx=valid_t - 1``) execute without extra callables or D2H staging.
    """
    _validate_positive_int("vocab_size", vocab_size)
    if vocab_size < 2:
        raise UnsupportedShapeError(f"vocab_size must be >= 2 for A5 BF16 GEMM, got {vocab_size}")
    _validate_aligned_dim("hidden_size", hidden_size)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(f"lm_head out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}")

    k_tile = _select_largest_divisor(hidden_size, (256, 128, 64, 32, 16))
    n_tile = (
        _select_largest_divisor(vocab_size, (128, 64, 32, 16))
        if vocab_size % A5_CUBE_FRACTAL_ALIGN == 0
        else A5_CUBE_FRACTAL_ALIGN
    )
    k_steps = hidden_size // k_tile
    nb = (vocab_size + n_tile - 1) // n_tile
    n_cores = min(_LM_HEAD_CORES, nb)
    aligned_vocab = vocab_size % n_tile == 0
    out_pl = ail_dtype_to_pypto(norm_out)

    if aligned_vocab and norm_out == "bf16":

        @pl.jit
        def lm_head_t1_aligned_bf16(
            x: pl.Tensor[[_T_DYN, hidden_size], pl.BF16],
            w: pl.Tensor[[vocab_size, hidden_size], pl.BF16],
            row_idx: pl.Scalar[pl.INT32],
            y: pl.Out[pl.Tensor[[1, vocab_size], pl.BF16]],
        ) -> pl.Tensor[[1, vocab_size], pl.BF16]:
            x.bind_dynamic(0, _T_DYN)
            for blk in pl.spmd(
                n_cores,
                name_hint="lm_head_t1_bf16",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                for ni in pl.range(blk, nb, n_cores):
                    n0 = ni * n_tile
                    xv0 = pl.slice(
                        x, [16, k_tile], [row_idx, 0], valid_shape=[1, k_tile], clamp=True
                    )
                    wv0 = w[n0 : n0 + n_tile, 0:k_tile]
                    acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                    for kb in pl.pipeline(1, k_steps, stage=2):
                        k0 = kb * k_tile
                        xv = pl.slice(
                            x, [16, k_tile], [row_idx, k0], valid_shape=[1, k_tile], clamp=True
                        )
                        wv = w[n0 : n0 + n_tile, k0 : k0 + k_tile]
                        acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                    res = pl.cast(acc, pl.BF16, mode="rint")
                    y = pl.assemble(y, pl.set_validshape(res, 1, n_tile), [0, n0])
            return y

        return lm_head_t1_aligned_bf16

    if aligned_vocab and norm_out == "fp32":

        @pl.jit
        def lm_head_t1_aligned_fp32(
            x: pl.Tensor[[_T_DYN, hidden_size], pl.BF16],
            w: pl.Tensor[[vocab_size, hidden_size], pl.BF16],
            row_idx: pl.Scalar[pl.INT32],
            y: pl.Out[pl.Tensor[[1, vocab_size], pl.FP32]],
        ) -> pl.Tensor[[1, vocab_size], pl.FP32]:
            x.bind_dynamic(0, _T_DYN)
            for blk in pl.spmd(
                n_cores,
                name_hint="lm_head_t1_fp32",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                for ni in pl.range(blk, nb, n_cores):
                    n0 = ni * n_tile
                    xv0 = pl.slice(
                        x, [16, k_tile], [row_idx, 0], valid_shape=[1, k_tile], clamp=True
                    )
                    wv0 = w[n0 : n0 + n_tile, 0:k_tile]
                    acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                    for kb in pl.pipeline(1, k_steps, stage=2):
                        k0 = kb * k_tile
                        xv = pl.slice(
                            x, [16, k_tile], [row_idx, k0], valid_shape=[1, k_tile], clamp=True
                        )
                        wv = w[n0 : n0 + n_tile, k0 : k0 + k_tile]
                        acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                    y = pl.assemble(y, pl.set_validshape(acc, 1, n_tile), [0, n0])
            return y

        return lm_head_t1_aligned_fp32

    @pl.jit
    def lm_head_t1_boundary(
        x: pl.Tensor[[_T_DYN, hidden_size], pl.BF16],
        w: pl.Tensor[[vocab_size, hidden_size], pl.BF16],
        row_idx: pl.Scalar[pl.INT32],
        y: pl.Out[pl.Tensor[[1, vocab_size], out_pl]],
    ) -> pl.Tensor[[1, vocab_size], out_pl]:
        x.bind_dynamic(0, _T_DYN)
        for blk in pl.spmd(
            n_cores,
            name_hint="lm_head_t1_boundary",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            for ni in pl.range(blk, nb, n_cores):
                n0 = ni * n_tile
                n_eff = pl.min(n_tile, vocab_size - n0)
                xv0 = pl.slice(
                    x, [16, k_tile], [row_idx, 0], valid_shape=[1, k_tile], clamp=True
                )
                wv0 = pl.slice(w, [n_tile, k_tile], [n0, 0], valid_shape=[n_eff, k_tile], clamp=True)
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, k_steps, stage=2):
                    k0 = kb * k_tile
                    xv = pl.slice(
                        x, [16, k_tile], [row_idx, k0], valid_shape=[1, k_tile], clamp=True
                    )
                    wv = pl.slice(
                        w, [n_tile, k_tile], [n0, k0], valid_shape=[n_eff, k_tile], clamp=True
                    )
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                if norm_out == "bf16":
                    res = pl.cast(acc, pl.BF16, mode="rint")
                else:
                    res = acc
                y = pl.assemble(y, pl.set_validshape(res, 1, n_eff), [0, n0])
        return y

    return lm_head_t1_boundary


def make_lm_head_batch_kernel(
    chunk_tokens: int,
    vocab_size: int,
    hidden_size: int,
    *,
    out_dtype: str = "bf16",
) -> Callable[..., object]:
    """Build grid-stride batched LM head kernel for ``chunk_tokens`` rows (aligned multiple of 16)."""
    _validate_positive_int("chunk_tokens", chunk_tokens)
    if chunk_tokens % A5_CUBE_FRACTAL_ALIGN != 0:
        raise UnsupportedShapeError(
            f"lm_head_batch chunk_tokens must be a multiple of {A5_CUBE_FRACTAL_ALIGN}, "
            f"got {chunk_tokens}"
        )
    _validate_positive_int("vocab_size", vocab_size)
    if vocab_size < 2:
        raise UnsupportedShapeError(f"vocab_size must be >= 2 for A5 BF16 GEMM, got {vocab_size}")
    _validate_aligned_dim("hidden_size", hidden_size)
    norm_out = normalize_dtype_name(out_dtype)
    if norm_out not in ("bf16", "fp32"):
        raise UnsupportedShapeError(f"lm_head out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}")

    k_tile = _select_largest_divisor(hidden_size, (256, 128, 64, 32, 16))
    n_tile = (
        _select_largest_divisor(vocab_size, (128, 64, 32, 16))
        if vocab_size % A5_CUBE_FRACTAL_ALIGN == 0
        else A5_CUBE_FRACTAL_ALIGN
    )
    k_steps = hidden_size // k_tile
    nb = (vocab_size + n_tile - 1) // n_tile
    n_cores = min(_LM_HEAD_CORES, nb)
    aligned_vocab = vocab_size % n_tile == 0
    out_pl = ail_dtype_to_pypto(norm_out)

    if aligned_vocab:

        @pl.jit
        def lm_head_batch_aligned(
            x: pl.Tensor[[_T_DYN, hidden_size], pl.BF16],
            w: pl.Tensor[[vocab_size, hidden_size], pl.BF16],
            row_offset: pl.Scalar[pl.INT32],
            y: pl.Out[pl.Tensor[[chunk_tokens, vocab_size], out_pl]],
        ) -> pl.Tensor[[chunk_tokens, vocab_size], out_pl]:
            x.bind_dynamic(0, _T_DYN)
            for blk in pl.spmd(
                n_cores,
                name_hint="lm_head_batch",
                optimizations=[pl.cross_core_slot(slot_num=1)],
            ):
                for ni in pl.range(blk, nb, n_cores):
                    n0 = ni * n_tile
                    xv0 = x[row_offset : row_offset + chunk_tokens, 0:k_tile]
                    wv0 = w[n0 : n0 + n_tile, 0:k_tile]
                    acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                    for kb in pl.pipeline(1, k_steps, stage=2):
                        k0 = kb * k_tile
                        xv = x[row_offset : row_offset + chunk_tokens, k0 : k0 + k_tile]
                        wv = w[n0 : n0 + n_tile, k0 : k0 + k_tile]
                        acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                    if norm_out == "bf16":
                        y[0:chunk_tokens, n0 : n0 + n_tile] = pl.cast(acc, pl.BF16, mode="rint")
                    else:
                        y[0:chunk_tokens, n0 : n0 + n_tile] = acc
            return y

        return lm_head_batch_aligned

    @pl.jit
    def lm_head_batch_boundary(
        x: pl.Tensor[[_T_DYN, hidden_size], pl.BF16],
        w: pl.Tensor[[vocab_size, hidden_size], pl.BF16],
        row_offset: pl.Scalar[pl.INT32],
        y: pl.Out[pl.Tensor[[chunk_tokens, vocab_size], out_pl]],
    ) -> pl.Tensor[[chunk_tokens, vocab_size], out_pl]:
        x.bind_dynamic(0, _T_DYN)
        for blk in pl.spmd(
            n_cores,
            name_hint="lm_head_batch_boundary",
            optimizations=[pl.cross_core_slot(slot_num=1)],
        ):
            for ni in pl.range(blk, nb, n_cores):
                n0 = ni * n_tile
                n_eff = pl.min(n_tile, vocab_size - n0)
                xv0 = x[row_offset : row_offset + chunk_tokens, 0:k_tile]
                wv0 = pl.slice(
                    w, [n_tile, k_tile], [n0, 0], valid_shape=[n_eff, k_tile], clamp=True
                )
                acc = pl.matmul(xv0, wv0, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, k_steps, stage=2):
                    k0 = kb * k_tile
                    xv = x[row_offset : row_offset + chunk_tokens, k0 : k0 + k_tile]
                    wv = pl.slice(
                        w, [n_tile, k_tile], [n0, k0], valid_shape=[n_eff, k_tile], clamp=True
                    )
                    acc = pl.matmul_acc(acc, xv, wv, b_trans=True)
                if norm_out == "bf16":
                    res = pl.cast(acc, pl.BF16, mode="rint")
                else:
                    res = acc
                y = pl.assemble(y, pl.set_validshape(res, chunk_tokens, n_eff), [0, n0])
        return y

    return lm_head_batch_boundary


def deterministic_argmax_rows(logits: torch.Tensor) -> list[int]:
    """Return deterministic argmax token IDs per row (lowest index breaks exact ties)."""
    if logits.ndim == 1:
        rows = logits.unsqueeze(0)
    elif logits.ndim == 2:
        rows = logits
    else:
        raise UnsupportedShapeError(
            f"logits must be 1D [V] or 2D [T, V], got shape {tuple(logits.shape)}"
        )
    if rows.shape[0] <= 0 or rows.shape[1] <= 0:
        raise UnsupportedShapeError(f"logits must be non-empty, got shape {tuple(logits.shape)}")

    rows_f32 = rows.detach().cpu().to(torch.float32)
    if bool(torch.isnan(rows_f32).any().item()):
        raise ValueError("Cannot select argmax token from logits containing NaN")

    selected: list[int] = []
    for r in range(rows_f32.shape[0]):
        row = rows_f32[r]
        max_val = row.max()
        first_idx = int(torch.nonzero(row == max_val, as_tuple=False)[0].item())
        selected.append(first_idx)
    return selected


def deterministic_argmax(logits: torch.Tensor) -> int:
    """Return deterministic argmax token ID for `[V]` or `[1, V]` logits (lowest-index tie-break)."""
    if logits.ndim == 2 and logits.shape[0] != 1:
        raise UnsupportedShapeError(
            f"deterministic_argmax expects [V] or [1, V], got shape {tuple(logits.shape)}; "
            "use deterministic_argmax_rows for T > 1"
        )
    return deterministic_argmax_rows(logits)[0]


def _coerce_token_ids(
    token_ids: HostArray | Sequence[int],
    vocab_size: int,
) -> torch.Tensor:
    if isinstance(token_ids, torch.Tensor):
        if token_ids.device.type != "cpu":
            raise UnsupportedShapeError(
                f"Expected CPU host token_ids tensor, got device={token_ids.device}"
            )
        if token_ids.dtype not in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
            raise UnsupportedShapeError(
                f"token_ids must have integer dtype, got {token_ids.dtype}"
            )
        ids_long = token_ids.to(dtype=torch.int64)
    elif isinstance(token_ids, Sequence) and not isinstance(token_ids, (str, bytes)):
        if any(isinstance(v, bool) or not isinstance(v, int) for v in token_ids):
            raise UnsupportedShapeError("token_ids sequence must contain plain ints")
        ids_long = torch.tensor(list(token_ids), dtype=torch.int64)
    else:
        ids_t = to_host_torch_tensor(token_ids)
        if ids_t.dtype not in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
            raise UnsupportedShapeError(f"token_ids must have integer dtype, got {ids_t.dtype}")
        ids_long = ids_t.to(dtype=torch.int64)

    if ids_long.ndim != 1 or ids_long.numel() <= 0:
        raise UnsupportedShapeError(
            f"token_ids must be non-empty 1D, got shape {tuple(ids_long.shape)}"
        )
    min_id = int(ids_long.min().item())
    max_id = int(ids_long.max().item())
    if min_id < 0 or max_id >= vocab_size:
        raise UnsupportedShapeError(
            f"token_ids out of range [0, {vocab_size}): min={min_id}, max={max_id}"
        )
    return ids_long.to(dtype=torch.int32).contiguous()


class PyPTOTokenIO:
    """Device-resident BF16 token embedding lookup, untied LM Head, and deterministic argmax."""

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig,
        *,
        runtime: str = "tensormap_and_ringbuffer",
        out_dtype: str = "bf16",
        lm_head_batch_tokens: int = _LM_HEAD_BATCH_TOKENS,
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(runtime, str):
            raise TypeError(f"runtime must be a str, got {type(runtime).__name__}")
        try:
            req_rt = _resolve_runtime_name(runtime)
        except CompilationError:
            req_rt = runtime
        if req_rt not in _SUPPORTED_RUNTIMES:
            raise CompilationError(
                f"PyPTOTokenIO requires runtime in {_SUPPORTED_RUNTIMES!r}, got {runtime!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOTokenIO on a poisoned backend")
        backend_rt = _resolve_runtime_name(_backend_runtime_name(backend))
        if backend_rt != req_rt:
            raise CompilationError(
                f"Backend runtime {backend_rt!r} does not match runner runtime {req_rt!r}"
            )
        _validate_positive_int("vocab_size", config.vocab_size)
        _validate_aligned_dim("hidden_size", config.hidden_size)
        norm_out = normalize_dtype_name(out_dtype)
        if norm_out not in ("bf16", "fp32"):
            raise UnsupportedShapeError(
                f"PyPTOTokenIO out_dtype must be 'bf16' or 'fp32', got {out_dtype!r}"
            )
        _validate_positive_int("lm_head_batch_tokens", lm_head_batch_tokens)
        if lm_head_batch_tokens % A5_CUBE_FRACTAL_ALIGN != 0:
            raise UnsupportedShapeError(
                f"lm_head_batch_tokens must be a multiple of {A5_CUBE_FRACTAL_ALIGN}, "
                f"got {lm_head_batch_tokens}"
            )

        self._backend = backend
        self._config = config
        self._runtime = req_rt
        self._out_dtype = norm_out
        self._lm_head_batch_tokens = lm_head_batch_tokens
        self._owns_backend = bool(owns_backend)
        self._closed = False

        self._embed_program: CompiledProgramHandle | None = None
        self._embed_vt_program: CompiledProgramHandle | None = None
        self._lm_head_t1_program: CompiledProgramHandle | None = None
        self._lm_head_batch_program: CompiledProgramHandle | None = None
        self._registered_handles: dict[str, CompiledProgramHandle] = {}

        self._logits_t1_ws: BufferHandle | None = None
        self._logits_batch_ws: BufferHandle | None = None
        self._token_ids_t1_ws: BufferHandle | None = None

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def config(self) -> Qwen38FullConfig:
        return self._config

    @property
    def out_dtype(self) -> str:
        return self._out_dtype

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOTokenIO is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Underlying PyPTOBackend is poisoned")

    def _compile_and_register(
        self,
        program_id: str,
        kernel_name: str,
        dtype: str,
        shape_bucket: tuple[int, ...],
        callable_fn: Callable[..., object],
        sample_args: tuple[object, ...],
    ) -> CompiledProgramHandle:
        spec = ProgramSpec(
            program_id=program_id,
            kernel_name=kernel_name,
            dtype=dtype,
            shape_bucket=shape_bucket,
            extra_key=(f"cfg={self._config.name}", f"rt={self._runtime}", f"out={self._out_dtype}"),
        )
        backend_cache = _TOKEN_IO_PROGRAM_CACHE.get(self._backend)
        if backend_cache is None:
            backend_cache = WeakValueDictionary()
            _TOKEN_IO_PROGRAM_CACHE[self._backend] = backend_cache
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
        prog = self._backend.compile(spec, callable_fn, sample_args)
        handle = self._backend.register(prog)
        backend_cache[spec.program_id] = handle
        self._registered_handles[spec.program_id] = handle
        return handle

    def _ensure_embed_program(self) -> CompiledProgramHandle:
        if self._embed_program is not None and self._embed_program.is_registered:
            return self._embed_program
        v = self._config.vocab_size
        h = self._config.hidden_size
        prog = self._compile_and_register(
            f"p2_embed_tokens_v{v}_h{h}",
            "embed_tokens_lookup",
            "bf16",
            (v, h),
            make_embed_tokens_kernel(v, h),
            (
                torch.empty((16,), dtype=torch.int32),
                torch.empty((v, h), dtype=torch.bfloat16),
                torch.empty((16, h), dtype=torch.bfloat16),
            ),
        )
        self._embed_program = prog
        return prog

    def _ensure_embed_valid_t_program(self) -> CompiledProgramHandle:
        if self._embed_vt_program is not None and self._embed_vt_program.is_registered:
            return self._embed_vt_program
        v = self._config.vocab_size
        h = self._config.hidden_size
        prog = self._compile_and_register(
            f"p2_vt_embed_tokens_v{v}_h{h}",
            "embed_tokens_lookup_vt",
            "bf16",
            (v, h),
            make_embed_tokens_kernel(v, h, dynamic_valid_t=True),
            (
                torch.empty((64,), dtype=torch.int32),
                torch.empty((v, h), dtype=torch.bfloat16),
                64,
                torch.empty((64, h), dtype=torch.bfloat16),
            ),
        )
        self._embed_vt_program = prog
        return prog

    def _ensure_lm_head_t1_program(self) -> CompiledProgramHandle:
        if self._lm_head_t1_program is not None and self._lm_head_t1_program.is_registered:
            return self._lm_head_t1_program
        v = self._config.vocab_size
        h = self._config.hidden_size
        out_torch = torch.float32 if self._out_dtype == "fp32" else torch.bfloat16
        prog = self._compile_and_register(
            f"p2_lm_head_t1_v{v}_h{h}_{self._out_dtype}",
            "lm_head_t1",
            self._out_dtype,
            (1, h, v),
            make_lm_head_t1_kernel(v, h, out_dtype=self._out_dtype),
            (
                torch.empty((16, h), dtype=torch.bfloat16),
                torch.empty((v, h), dtype=torch.bfloat16),
                0,
                torch.empty((1, v), dtype=out_torch),
            ),
        )
        self._lm_head_t1_program = prog
        return prog

    def _ensure_lm_head_batch_program(self) -> CompiledProgramHandle:
        if self._lm_head_batch_program is not None and self._lm_head_batch_program.is_registered:
            return self._lm_head_batch_program
        v = self._config.vocab_size
        h = self._config.hidden_size
        m = self._lm_head_batch_tokens
        out_torch = torch.float32 if self._out_dtype == "fp32" else torch.bfloat16
        prog = self._compile_and_register(
            f"p2_lm_head_batch_m{m}_v{v}_h{h}_{self._out_dtype}",
            "lm_head_batch",
            self._out_dtype,
            (m, h, v),
            make_lm_head_batch_kernel(m, v, h, out_dtype=self._out_dtype),
            (
                torch.empty((m, h), dtype=torch.bfloat16),
                torch.empty((v, h), dtype=torch.bfloat16),
                0,
                torch.empty((m, v), dtype=out_torch),
            ),
        )
        self._lm_head_batch_program = prog
        return prog

    def _ensure_logits_t1_ws(self) -> BufferHandle:
        if self._logits_t1_ws is not None and self._logits_t1_ws.is_valid:
            return self._logits_t1_ws
        self._logits_t1_ws = self._backend.alloc_buffer(
            BufferSpec((1, self._config.vocab_size), self._out_dtype, "io", zero_init=True)
        )
        return self._logits_t1_ws

    def _ensure_logits_batch_ws(self) -> BufferHandle:
        if self._logits_batch_ws is not None and self._logits_batch_ws.is_valid:
            return self._logits_batch_ws
        self._logits_batch_ws = self._backend.alloc_buffer(
            BufferSpec(
                (self._lm_head_batch_tokens, self._config.vocab_size),
                self._out_dtype,
                "io",
                zero_init=True,
            )
        )
        return self._logits_batch_ws

    def _ensure_token_ids_t1_ws(self) -> BufferHandle:
        if self._token_ids_t1_ws is not None and self._token_ids_t1_ws.is_valid:
            return self._token_ids_t1_ws
        self._token_ids_t1_ws = self._backend.alloc_buffer(
            BufferSpec((1,), "int32", "io", zero_init=True)
        )
        return self._token_ids_t1_ws

    def prepare(
        self,
        *,
        include_batched_lm_head: bool = False,
        include_embed_valid_t: bool = False,
    ) -> None:
        """Compile and register shared embedding and LM head programs upfront."""
        self._require_open()
        self._ensure_embed_program()
        if include_embed_valid_t:
            self._ensure_embed_valid_t_program()
        self._ensure_lm_head_t1_program()
        self._ensure_logits_t1_ws()
        self._ensure_token_ids_t1_ws()
        if include_batched_lm_head:
            self._ensure_lm_head_batch_program()
            self._ensure_logits_batch_ws()

    def registered_program_handles(self) -> dict[str, CompiledProgramHandle]:
        """Return currently registered shared program handles owned/used by this instance."""
        return {k: v for k, v in self._registered_handles.items() if v.is_registered}

    def alloc_embed_weight(self, weight: HostArray) -> BufferHandle:
        """Allocate device-resident BF16 embedding table `[vocab_size, hidden_size]`."""
        self._require_open()
        w_t = to_host_torch_tensor(
            weight,
            expected_shape=(self._config.vocab_size, self._config.hidden_size),
            expected_dtype="bf16",
        )
        return self._backend.alloc_buffer(
            BufferSpec((self._config.vocab_size, self._config.hidden_size), "bf16", "weight"),
            init_data=w_t,
        )

    def alloc_lm_head_weight(self, weight: HostArray) -> BufferHandle:
        """Allocate device-resident BF16 LM head weight `[vocab_size, hidden_size]`."""
        self._require_open()
        w_t = to_host_torch_tensor(
            weight,
            expected_shape=(self._config.vocab_size, self._config.hidden_size),
            expected_dtype="bf16",
        )
        return self._backend.alloc_buffer(
            BufferSpec((self._config.vocab_size, self._config.hidden_size), "bf16", "weight"),
            init_data=w_t,
        )

    def _validate_vocab_weight(self, weight: BufferHandle | HostArray, name: str) -> tuple[BufferHandle, bool]:
        shape = (self._config.vocab_size, self._config.hidden_size)
        if isinstance(weight, BufferHandle):
            if not weight.is_valid:
                raise UnsupportedShapeError(f"{name} BufferHandle {weight.handle_id!r} is invalidated")
            if tuple(weight.shape) != shape or normalize_dtype_name(weight.dtype) != "bf16":
                raise UnsupportedShapeError(
                    f"{name} BufferHandle must have shape {shape} and dtype 'bf16', "
                    f"got {tuple(weight.shape)} {weight.dtype}"
                )
            return weight, False
        w_t = to_host_torch_tensor(weight, expected_shape=shape, expected_dtype="bf16")
        return (
            self._backend.alloc_buffer(BufferSpec(shape, "bf16", "weight"), init_data=w_t),
            True,
        )

    def embed_tokens(
        self,
        token_ids: BufferHandle | HostArray | Sequence[int],
        embed_weight: BufferHandle | HostArray,
        *,
        valid_t: int | None = None,
        out: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Lookup device-resident BF16 token embeddings ``[T, hidden_size]`` without table copies."""
        self._require_open()
        v = self._config.vocab_size
        h = self._config.hidden_size
        t0 = time.perf_counter()
        if valid_t is not None:
            _validate_positive_int("valid_t", valid_t)
        w_buf, owns_w = self._validate_vocab_weight(embed_weight, "embed_weight")
        ids_buf: BufferHandle
        owns_ids = False
        temp_out: BufferHandle | None = None
        h2d_extra = 0

        try:
            if isinstance(token_ids, BufferHandle):
                if not token_ids.is_valid:
                    raise UnsupportedShapeError(
                        f"token_ids BufferHandle {token_ids.handle_id!r} is invalidated"
                    )
                if len(token_ids.shape) != 1 or token_ids.shape[0] <= 0:
                    raise UnsupportedShapeError(
                        f"token_ids BufferHandle must be 1D non-empty, got {tuple(token_ids.shape)}"
                    )
                if normalize_dtype_name(token_ids.dtype) != "int32":
                    raise UnsupportedShapeError(
                        f"token_ids BufferHandle must have dtype 'int32', got {token_ids.dtype!r}"
                    )
                t_len = int(token_ids.shape[0])
                ids_buf = token_ids
                if valid_t is not None and valid_t > t_len:
                    raise UnsupportedShapeError(
                        f"valid_t ({valid_t}) exceeds token_ids capacity ({t_len})"
                    )
            else:
                ids_i32 = _coerce_token_ids(token_ids, v)
                host_len = int(ids_i32.shape[0])
                if valid_t is not None and valid_t > host_len:
                    raise UnsupportedShapeError(
                        f"valid_t ({valid_t}) exceeds token_ids length ({host_len})"
                    )
                out_cap = (
                    int(out.shape[0])
                    if (out is not None and isinstance(out, BufferHandle) and len(out.shape) == 2)
                    else host_len
                )
                if valid_t is not None and out_cap > host_len:
                    t_len = out_cap
                    padded_ids = torch.zeros((t_len,), dtype=torch.int32)
                    padded_ids[:valid_t].copy_(ids_i32[:valid_t])
                    ids_buf = self._backend.alloc_buffer(
                        BufferSpec((t_len,), "int32", "io"), init_data=padded_ids
                    )
                    owns_ids = True
                    h2d_extra += int(padded_ids.numel() * padded_ids.element_size())
                else:
                    t_len = host_len
                    if t_len == 1:
                        ids_buf = self._ensure_token_ids_t1_ws()
                        self._backend.copy_h2d(ids_buf, ids_i32)
                    else:
                        ids_buf = self._backend.alloc_buffer(
                            BufferSpec((t_len,), "int32", "io"), init_data=ids_i32
                        )
                        owns_ids = True
                    h2d_extra += int(ids_i32.numel() * ids_i32.element_size())

            eff_t = t_len if valid_t is None else valid_t

            if out is not None:
                if (
                    not isinstance(out, BufferHandle)
                    or not out.is_valid
                    or tuple(out.shape) != (t_len, h)
                    or normalize_dtype_name(out.dtype) != "bf16"
                ):
                    raise UnsupportedShapeError(
                        f"out must be valid BufferHandle ({t_len}, {h}) bf16"
                    )
                out_buf = out
            else:
                temp_out = self._backend.alloc_buffer(
                    BufferSpec((t_len, h), "bf16", "io", zero_init=False)
                )
                out_buf = temp_out

            if valid_t is None:
                prog = self._ensure_embed_program()
                res = self._backend.run(prog, [ids_buf, w_buf], [out_buf])
            else:
                prog = self._ensure_embed_valid_t_program()
                res = self._backend.run(prog, [ids_buf, w_buf, eff_t], [out_buf])
            if return_device_buffer:
                return out_buf, ExecutionResult(
                    outputs={},
                    host_time_ms=(time.perf_counter() - t0) * 1000.0,
                    device_time_ms=None,
                    copy_bytes_h2d=res.copy_bytes_h2d + h2d_extra,
                    copy_bytes_d2h=res.copy_bytes_d2h,
                    metadata=dict(res.metadata),
                )

            out_host = to_host_torch_tensor(
                self._backend.copy_d2h(out_buf), expected_shape=(t_len, h), expected_dtype="bf16"
            )
            d2h_extra = int(out_host.numel() * out_host.element_size())
            result_tensor = out_host[:eff_t].clone() if valid_t is not None else out_host
            return result_tensor, ExecutionResult(
                outputs={},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=res.copy_bytes_h2d + h2d_extra,
                copy_bytes_d2h=res.copy_bytes_d2h + d2h_extra,
                metadata=dict(res.metadata),
            )
        finally:
            if owns_w and w_buf.is_valid:
                self._backend.free_buffer(w_buf)
            if owns_ids and ids_buf.is_valid:
                self._backend.free_buffer(ids_buf)
            if temp_out is not None and not return_device_buffer and temp_out.is_valid:
                self._backend.free_buffer(temp_out)

    def lm_head(
        self,
        hidden: BufferHandle | HostArray,
        lm_head_weight: BufferHandle | HostArray,
        *,
        row_idx: int | None = None,
        all_tokens: bool = False,
        valid_t: int | None = None,
        out: BufferHandle | None = None,
        return_device_buffer: bool = False,
    ) -> tuple[torch.Tensor | BufferHandle, ExecutionResult]:
        """Compute LM Head logits ``[1, vocab]`` (last/selected token) or ``[valid_t, vocab]``."""
        self._require_open()
        h = self._config.hidden_size
        v = self._config.vocab_size
        t0 = time.perf_counter()
        if valid_t is not None:
            _validate_positive_int("valid_t", valid_t)
        w_buf, owns_w = self._validate_vocab_weight(lm_head_weight, "lm_head_weight")
        owns_hidden = False
        hidden_buf: BufferHandle
        h2d_extra = 0
        results: list[ExecutionResult] = []

        try:
            if isinstance(hidden, BufferHandle):
                if not hidden.is_valid:
                    raise UnsupportedShapeError(
                        f"hidden BufferHandle {hidden.handle_id!r} is invalidated"
                    )
                if (
                    len(hidden.shape) != 2
                    or hidden.shape[0] <= 0
                    or hidden.shape[1] != h
                    or normalize_dtype_name(hidden.dtype) != "bf16"
                ):
                    raise UnsupportedShapeError(
                        f"hidden BufferHandle must have shape [T>0, {h}] bf16, "
                        f"got {tuple(hidden.shape)} {hidden.dtype}"
                    )
                t_len = int(hidden.shape[0])
                hidden_buf = hidden
            else:
                host_h = to_host_torch_tensor(hidden, expected_dtype="bf16")
                if host_h.ndim != 2 or host_h.shape[0] <= 0 or host_h.shape[1] != h:
                    raise UnsupportedShapeError(
                        f"hidden must have shape [T>0, {h}] bf16, got {tuple(host_h.shape)}"
                    )
                t_len = int(host_h.shape[0])
                hidden_buf = self._backend.alloc_buffer(
                    BufferSpec((t_len, h), "bf16", "io"), init_data=host_h
                )
                owns_hidden = True
                h2d_extra += int(host_h.numel() * host_h.element_size())

            if valid_t is not None and valid_t > t_len:
                raise UnsupportedShapeError(
                    f"valid_t ({valid_t}) exceeds hidden capacity ({t_len})"
                )
            eff_t = t_len if valid_t is None else valid_t

            if row_idx is not None and all_tokens:
                raise UnsupportedShapeError("row_idx cannot be combined with all_tokens=True")

            if not all_tokens or eff_t == 1:
                if row_idx is None:
                    sel_row = eff_t - 1
                else:
                    if isinstance(row_idx, bool) or not isinstance(row_idx, int):
                        raise UnsupportedShapeError(f"row_idx must be int, got {row_idx!r}")
                    if row_idx < 0 or row_idx >= eff_t:
                        raise UnsupportedShapeError(
                            f"row_idx={row_idx} out of range [0, {eff_t})"
                        )
                    sel_row = row_idx
                prog = self._ensure_lm_head_t1_program()
                if out is not None:
                    if (
                        not isinstance(out, BufferHandle)
                        or not out.is_valid
                        or tuple(out.shape) != (1, v)
                        or normalize_dtype_name(out.dtype) != self._out_dtype
                    ):
                        raise UnsupportedShapeError(
                            f"out must be valid BufferHandle (1, {v}) {self._out_dtype}"
                        )
                    out_buf = out
                else:
                    out_buf = self._ensure_logits_t1_ws()
                res = self._backend.run(prog, [hidden_buf, w_buf, sel_row], [out_buf])
                results.append(res)
                if return_device_buffer:
                    return out_buf, ExecutionResult(
                        outputs={},
                        host_time_ms=(time.perf_counter() - t0) * 1000.0,
                        device_time_ms=None,
                        copy_bytes_h2d=res.copy_bytes_h2d + h2d_extra,
                        copy_bytes_d2h=res.copy_bytes_d2h,
                        metadata=dict(res.metadata),
                    )
                logits_host = to_host_torch_tensor(
                    self._backend.copy_d2h(out_buf),
                    expected_shape=(1, v),
                    expected_dtype=self._out_dtype,
                )
                d2h_extra = int(logits_host.numel() * logits_host.element_size())
                return logits_host, ExecutionResult(
                    outputs={},
                    host_time_ms=(time.perf_counter() - t0) * 1000.0,
                    device_time_ms=None,
                    copy_bytes_h2d=res.copy_bytes_h2d + h2d_extra,
                    copy_bytes_d2h=res.copy_bytes_d2h + d2h_extra,
                    metadata=dict(res.metadata),
                )

            if return_device_buffer or out is not None:
                raise UnsupportedShapeError(
                    "all_tokens=True with T > 1 returns host tensor [T, vocab]; "
                    "omit out/return_device_buffer"
                )

            m_chunk = self._lm_head_batch_tokens
            n_full_chunks = eff_t // m_chunk
            tail_rows = eff_t % m_chunk
            chunks: list[torch.Tensor] = []
            d2h_extra = 0

            if n_full_chunks > 0:
                prog_batch = self._ensure_lm_head_batch_program()
                ws_batch = self._ensure_logits_batch_ws()
                for c_idx in range(n_full_chunks):
                    row_off = c_idx * m_chunk
                    res = self._backend.run(prog_batch, [hidden_buf, w_buf, row_off], [ws_batch])
                    results.append(res)
                    chunk_host = to_host_torch_tensor(
                        self._backend.copy_d2h(ws_batch),
                        expected_shape=(m_chunk, v),
                        expected_dtype=self._out_dtype,
                    )
                    d2h_extra += int(chunk_host.numel() * chunk_host.element_size())
                    chunks.append(chunk_host.clone())

            if tail_rows > 0:
                prog_t1 = self._ensure_lm_head_t1_program()
                ws_t1 = self._ensure_logits_t1_ws()
                base_row = n_full_chunks * m_chunk
                for r_off in range(tail_rows):
                    res = self._backend.run(
                        prog_t1, [hidden_buf, w_buf, base_row + r_off], [ws_t1]
                    )
                    results.append(res)
                    row_host = to_host_torch_tensor(
                        self._backend.copy_d2h(ws_t1),
                        expected_shape=(1, v),
                        expected_dtype=self._out_dtype,
                    )
                    d2h_extra += int(row_host.numel() * row_host.element_size())
                    chunks.append(row_host.clone())

            full_logits = torch.cat(chunks, dim=0)
            last_meta: dict[str, MetadataValue] = dict(results[-1].metadata) if results else {}
            return full_logits, ExecutionResult(
                outputs={},
                host_time_ms=(time.perf_counter() - t0) * 1000.0,
                device_time_ms=None,
                copy_bytes_h2d=sum(int(r.copy_bytes_h2d) for r in results) + h2d_extra,
                copy_bytes_d2h=sum(int(r.copy_bytes_d2h) for r in results) + d2h_extra,
                metadata=last_meta,
            )
        finally:
            if owns_w and w_buf.is_valid:
                self._backend.free_buffer(w_buf)
            if owns_hidden and hidden_buf.is_valid:
                self._backend.free_buffer(hidden_buf)

    def argmax(self, logits: BufferHandle | HostArray) -> int:
        """Select deterministic greedy token ID from `[V]` or `[1, V]` logits."""
        self._require_open()
        if isinstance(logits, BufferHandle):
            if not logits.is_valid:
                raise UnsupportedShapeError(f"logits BufferHandle {logits.handle_id!r} is invalidated")
            host_logits = to_host_torch_tensor(logits_arr := self._backend.copy_d2h(logits))
            del logits_arr
        else:
            host_logits = to_host_torch_tensor(logits)
        return deterministic_argmax(host_logits)

    def argmax_rows(self, logits: BufferHandle | HostArray) -> list[int]:
        """Select deterministic greedy token IDs per row from `[T, V]` logits."""
        self._require_open()
        if isinstance(logits, BufferHandle):
            if not logits.is_valid:
                raise UnsupportedShapeError(f"logits BufferHandle {logits.handle_id!r} is invalidated")
            host_logits = to_host_torch_tensor(self._backend.copy_d2h(logits))
        else:
            host_logits = to_host_torch_tensor(logits)
        return deterministic_argmax_rows(host_logits)

    def select_next_token(
        self,
        hidden: BufferHandle | HostArray,
        lm_head_weight: BufferHandle | HostArray,
        *,
        row_idx: int | None = None,
    ) -> tuple[int, torch.Tensor, ExecutionResult]:
        """Run LM Head on selected/last token and return ``(token_id, logits [1, V], result)``."""
        logits, exec_res = self.lm_head(
            hidden,
            lm_head_weight,
            row_idx=row_idx,
            all_tokens=False,
            return_device_buffer=False,
        )
        assert isinstance(logits, torch.Tensor)
        return deterministic_argmax(logits), logits, exec_res

    def close(self) -> None:
        """Free runner-owned workspace buffers and optionally close owned backend."""
        if self._closed:
            return
        for handle in (self._logits_t1_ws, self._logits_batch_ws, self._token_ids_t1_ws):
            if handle is not None and handle.is_valid:
                self._backend.free_buffer(handle)
        self._logits_t1_ws = None
        self._logits_batch_ws = None
        self._token_ids_t1_ws = None
        self._embed_program = None
        self._embed_vt_program = None
        self._lm_head_t1_program = None
        self._lm_head_batch_program = None
        self._registered_handles.clear()
        self._closed = True
        if self._owns_backend:
            self._backend.close()


__all__ = [
    "PyPTOTokenIO",
    "deterministic_argmax",
    "deterministic_argmax_rows",
    "make_embed_tokens_kernel",
    "make_lm_head_batch_kernel",
    "make_lm_head_t1_kernel",
]
