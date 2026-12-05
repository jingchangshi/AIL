"""Resident Tail Prefill planner and execution helpers (PERF-R3).

Replaces ``T=1`` tail decode fallback with fixed-capacity (``physical_capacity = 64``)
resident chunk execution parameterized by runtime ``valid_t`` (``1 <= valid_t <= 64``)
so arbitrary prompt lengths execute with ``tail_decode_steps == 0``, zero inter-layer
H2D/D2H transfers, and zero compiled callable proliferation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import time
from typing import Literal

import torch

from ail.backends.pypto.attn_runner import AttnWeightHandles, PyPTOAttnRunner
from ail.backends.pypto.checkpoint import (
    ResidentAttnLayerWeights,
    ResidentGdnLayerWeights,
    ResidentModelWeights,
)
from ail.backends.pypto.decoder_layer import (
    DEFAULT_DECODER_CHUNK_TOKENS,
    DecoderLayerObserver,
    HybridDeviceState,
    LayerExecutionEvent,
    PyPTODecoderLayerRunner,
    PyPTOGdnCompositeExecutor,
    PyPTOGdnSharedExecutor,
    _validate_handle,
    _validate_resident_gdn_weights,
)
from ail.backends.pypto.dtypes import normalize_dtype_name, to_host_torch_tensor
from ail.backends.pypto.gdn_runner import ResidentGdnWeights
from ail.backends.pypto.token_io import PyPTOTokenIO
from ail.contracts.backend import BufferHandle, BufferSpec, ExecutionResult
from ail.contracts.errors import BackendError, UnsupportedShapeError


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UnsupportedShapeError(f"{name} must be a positive int, got {value!r}")
    return value


@dataclass(frozen=True)
class TailPrefillChunk:
    """Single fixed-capacity prefill chunk descriptor with logical ``valid_t``."""

    chunk_index: int
    offset: int
    valid_t: int
    physical_capacity: int
    is_last: bool


@dataclass(frozen=True)
class TailPrefillPlan:
    """Chunked prefill schedule using ``tail_decode_steps == 0``."""

    seq_len: int
    physical_capacity: int
    chunks: tuple[TailPrefillChunk, ...]
    tail_decode_steps: int = 0

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)


def plan_tail_prefill_chunks(
    seq_len: int,
    *,
    physical_capacity: int = DEFAULT_DECODER_CHUNK_TOKENS,
) -> TailPrefillPlan:
    """Plan ``ceil(seq_len / physical_capacity)`` resident chunks with zero tail decode steps."""
    _validate_positive_int("seq_len", seq_len)
    _validate_positive_int("physical_capacity", physical_capacity)

    total_chunks = (seq_len + physical_capacity - 1) // physical_capacity
    chunks: list[TailPrefillChunk] = []
    for idx in range(total_chunks):
        off = idx * physical_capacity
        valid_t = min(physical_capacity, seq_len - off)
        chunks.append(
            TailPrefillChunk(
                chunk_index=idx,
                offset=off,
                valid_t=valid_t,
                physical_capacity=physical_capacity,
                is_last=(idx == total_chunks - 1),
            )
        )
    return TailPrefillPlan(
        seq_len=seq_len,
        physical_capacity=physical_capacity,
        chunks=tuple(chunks),
        tail_decode_steps=0,
    )


def prepare_tail_prefill_runner(
    runner: PyPTODecoderLayerRunner,
    *,
    max_seq: int,
    token_io: PyPTOTokenIO | None = None,
    include_batched_lm_head: bool = False,
) -> None:
    """Compile and register shared fixed-capacity dynamic-``valid_t`` prefill callables."""
    runner._require_open()
    _validate_positive_int("max_seq", max_seq)
    if runner.use_layer_composite:
        runner.prepare_prefill(max_seq=max_seq)
        if token_io is not None:
            token_io.prepare(
                include_batched_lm_head=include_batched_lm_head,
                include_embed_valid_t=True,
            )
        return
    ct = runner.chunk_tokens

    runner.mlp_norm_runner.prepare_prefill(ct)
    gdn = runner.gdn_executor
    gdn._require_open()
    if isinstance(gdn, PyPTOGdnCompositeExecutor):
        gdn.prepare_prefill()
    else:
        gdn._ensure_stage_programs(ct)
        gdn._ensure_workspace(ct)
        gdn._prefill_core.prepare(ct, out_dtype=gdn.core_out_dtype, dynamic_valid_t=True)
        for prog in gdn._prefill_core._conv_dyn_programs.values():
            gdn._registered_handles[prog.program_id] = prog
        for prog in gdn._prefill_core._delta_programs.values():
            gdn._registered_handles[prog.program_id] = prog

    attn_runner = runner._ensure_attn_runner(need_prefill=True, need_decode=False)
    attn_runner.prepare_prefill(chunk_tokens=ct, max_seq=max_seq)
    runner._ensure_activation_buffers(ct)

    if token_io is not None:
        token_io.prepare(
            include_batched_lm_head=include_batched_lm_head,
            include_embed_valid_t=True,
        )


def run_gdn_mixer_tail_chunk(
    gdn_executor: PyPTOGdnSharedExecutor | PyPTOGdnCompositeExecutor,
    x_buf: BufferHandle,
    weights: ResidentGdnWeights,
    *,
    conv_state: BufferHandle,
    recurrent_state: BufferHandle,
    valid_t: int,
    physical_capacity: int = DEFAULT_DECODER_CHUNK_TOKENS,
    out_buf: BufferHandle | None = None,
) -> tuple[BufferHandle, ExecutionResult]:
    """Run one GDN mixer chunk on ``[physical_capacity, hidden]`` with runtime ``valid_t``."""
    gdn_executor._require_open()
    _validate_positive_int("physical_capacity", physical_capacity)
    if physical_capacity != gdn_executor.chunk_tokens:
        raise UnsupportedShapeError(
            f"physical_capacity ({physical_capacity}) != gdn_executor.chunk_tokens ({gdn_executor.chunk_tokens})"
        )
    _validate_positive_int("valid_t", valid_t)
    if valid_t > physical_capacity:
        raise UnsupportedShapeError(
            f"valid_t ({valid_t}) exceeds physical_capacity ({physical_capacity})"
        )
    cfg = gdn_executor.config
    _validate_resident_gdn_weights(weights, cfg)
    _validate_handle(x_buf, "x_buf", (physical_capacity, cfg.hidden_size), "bf16")
    _validate_handle(conv_state, "conv_state", gdn_executor._state_spec.conv_shape, "fp32")
    _validate_handle(
        recurrent_state, "recurrent_state", gdn_executor._state_spec.recurrent_shape, "fp32"
    )

    if isinstance(gdn_executor, PyPTOGdnCompositeExecutor):
        ws = gdn_executor._ensure_prefill_workspace()
        target_out = (
            ws.out
            if out_buf is None
            else _validate_handle(out_buf, "out_buf", (physical_capacity, cfg.hidden_size), "bf16")
        )
        out_handle, res = gdn_executor.forward_prefill_chunk(
            x_buf,
            weights,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            valid_t=valid_t,
            out_buf=target_out,
            return_device_buffer=True,
        )
        assert isinstance(out_handle, BufferHandle)
        return out_handle, res

    gdn_executor._ensure_stage_programs(physical_capacity)
    gdn_executor._prefill_core.prepare(
        physical_capacity,
        out_dtype=gdn_executor.core_out_dtype,
        dynamic_valid_t=True,
    )
    for prog in gdn_executor._prefill_core._conv_dyn_programs.values():
        gdn_executor._registered_handles[prog.program_id] = prog
    for prog in gdn_executor._prefill_core._delta_programs.values():
        gdn_executor._registered_handles[prog.program_id] = prog

    progs = gdn_executor._ensure_stage_programs(physical_capacity)
    ws = gdn_executor._ensure_workspace(physical_capacity)
    target_out = (
        ws.out
        if out_buf is None
        else _validate_handle(out_buf, "out_buf", (physical_capacity, cfg.hidden_size), "bf16")
    )

    t0 = time.perf_counter()
    backend = gdn_executor.backend
    r_qkv = backend.run(progs.in_proj_qkv, [x_buf, weights.in_proj_qkv], [ws.qkv])
    r_z = backend.run(progs.in_proj_z, [x_buf, weights.in_proj_z], [ws.z])
    r_a = backend.run(progs.in_proj_ab, [x_buf, weights.in_proj_a], [ws.a_proj])
    r_b = backend.run(progs.in_proj_ab, [x_buf, weights.in_proj_b], [ws.b_proj])
    r_core = gdn_executor._prefill_core.run_prefill_core(
        qkv_raw=ws.qkv,
        a_proj=ws.a_proj,
        b_proj=ws.b_proj,
        conv1d_weight=weights.conv1d_weight,
        a_log=weights.a_log,
        dt_bias=weights.dt_bias,
        conv_state=conv_state,
        recurrent_state=recurrent_state,
        out_o=ws.o,
        seq_len=physical_capacity,
        valid_t=valid_t,
    )
    r_norm = backend.run(progs.gated_rmsnorm, [ws.o, ws.z, weights.norm_weight], [ws.y])
    r_out = backend.run(progs.out_proj, [ws.y, weights.out_proj], [target_out])
    steps = (r_qkv, r_z, r_a, r_b, r_core, r_norm, r_out)
    return target_out, ExecutionResult(
        outputs={"out": target_out},
        host_time_ms=(time.perf_counter() - t0) * 1000.0,
        device_time_ms=None,
        copy_bytes_h2d=sum(int(r.copy_bytes_h2d) for r in steps),
        copy_bytes_d2h=sum(int(r.copy_bytes_d2h) for r in steps),
        metadata={
            "mode": "gdn_tail_prefill_chunk",
            "physical_capacity": physical_capacity,
            "valid_t": valid_t,
        },
    )


def run_attn_mixer_tail_chunk(
    attn_runner: PyPTOAttnRunner,
    x_buf: BufferHandle,
    weights: AttnWeightHandles,
    *,
    k_cache: BufferHandle,
    v_cache: BufferHandle,
    seq_pos: int,
    valid_t: int,
    physical_capacity: int = DEFAULT_DECODER_CHUNK_TOKENS,
    out_buf: BufferHandle | None = None,
) -> tuple[BufferHandle, ExecutionResult]:
    """Run one Full Attention mixer chunk on ``[physical_capacity, hidden]`` with ``valid_t``."""
    attn_runner._require_open()
    _validate_positive_int("physical_capacity", physical_capacity)
    if physical_capacity != attn_runner.chunk_tokens:
        raise UnsupportedShapeError(
            f"physical_capacity ({physical_capacity}) != attn_runner.chunk_tokens ({attn_runner.chunk_tokens})"
        )
    _validate_positive_int("valid_t", valid_t)
    if valid_t > physical_capacity:
        raise UnsupportedShapeError(
            f"valid_t ({valid_t}) exceeds physical_capacity ({physical_capacity})"
        )
    if isinstance(seq_pos, bool) or not isinstance(seq_pos, int) or seq_pos < 0:
        raise UnsupportedShapeError(f"seq_pos must be non-negative int, got {seq_pos!r}")
    cfg = attn_runner.config
    _validate_handle(x_buf, "x_buf", (physical_capacity, cfg.hidden_size), "bf16")
    if attn_runner._use_composite:
        _, io_out = attn_runner._ensure_composite_prefill_io(physical_capacity)
        target_out = (
            io_out
            if out_buf is None
            else _validate_handle(out_buf, "out_buf", (physical_capacity, cfg.hidden_size), "bf16")
        )
        res = attn_runner.block.run_composite_prefill_chunk(
            x=x_buf,
            q_proj_w=weights.q_proj,
            k_proj_w=weights.k_proj,
            v_proj_w=weights.v_proj,
            o_proj_w=weights.o_proj,
            q_norm_w=weights.q_norm,
            k_norm_w=weights.k_norm,
            k_cache=k_cache,
            v_cache=v_cache,
            out_buf=target_out,
            seq_pos=seq_pos,
            valid_t=valid_t,
        )
        return target_out, res
    ws = attn_runner._ensure_prefill_workspace(physical_capacity)
    target_out = (
        ws.out
        if out_buf is None
        else _validate_handle(out_buf, "out_buf", (physical_capacity, cfg.hidden_size), "bf16")
    )
    res = attn_runner.block.run_prefill_chunk(
        x=x_buf,
        q_proj_w=weights.q_proj,
        k_proj_w=weights.k_proj,
        v_proj_w=weights.v_proj,
        o_proj_w=weights.o_proj,
        q_norm_w=weights.q_norm,
        k_norm_w=weights.k_norm,
        k_cache=k_cache,
        v_cache=v_cache,
        q_gate_buf=ws.q_gate,
        k_buf=ws.k,
        v_buf=ws.v,
        q_rot_buf=ws.q_rot,
        attn_o_buf=ws.attn_o,
        out_buf=target_out,
        seq_pos=seq_pos,
        valid_t=valid_t,
    )
    return target_out, res


def run_decoder_layer_tail_block(
    runner: PyPTODecoderLayerRunner,
    hidden_buf: BufferHandle,
    *,
    layer_idx: int,
    layer_type: Literal["linear_attention", "full_attention"],
    weights: ResidentGdnLayerWeights | ResidentAttnLayerWeights,
    conv_state: BufferHandle | None = None,
    recurrent_state: BufferHandle | None = None,
    k_cache: BufferHandle | None = None,
    v_cache: BufferHandle | None = None,
    seq_pos: int = 0,
    valid_tokens: int,
    physical_capacity: int = DEFAULT_DECODER_CHUNK_TOKENS,
    out_buf: BufferHandle | None = None,
    observer: DecoderLayerObserver | None = None,
    fuse_mlp_residual: bool = False,
) -> tuple[BufferHandle, int, int, int]:
    """Run one GDN or FullAttn Decoder Layer completely on device with ``valid_tokens <= 64``."""
    ws = runner._ensure_activation_buffers(physical_capacity)
    target_out = hidden_buf if out_buf is None else out_buf
    h2d = 0
    d2h = 0
    launches = 0
    backend = runner.backend

    def _emit(
        stage: Literal["norm1", "mixer", "res1", "norm2", "ffn", "res2", "decoder_block"],
        t_start: float,
        r_start: int,
        step_h2d: int,
        step_d2h: int,
    ) -> None:
        if observer is not None:
            observer.on_layer_event(
                LayerExecutionEvent(
                    layer_idx=layer_idx,
                    layer_type=layer_type,
                    stage=stage,
                    host_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                    h2d_bytes=step_h2d,
                    d2h_bytes=step_d2h,
                    launch_count=int(getattr(backend, "run_count", 0)) - r_start,
                )
            )

    # 1. Input RMSNorm
    t_s = time.perf_counter()
    r0 = int(getattr(backend, "run_count", 0))
    _, r1 = runner.mlp_norm_runner.rmsnorm_zero_centered(
        hidden_buf,
        weights.norms.input_layernorm,
        out=ws.normed,
        valid_t=valid_tokens,
        zero_centered=runner.config.zero_centered_rmsnorm,
        return_device_buffer=True,
    )
    s_h2d, s_d2h = int(r1.copy_bytes_h2d), int(r1.copy_bytes_d2h)
    h2d += s_h2d
    d2h += s_d2h
    launches += int(getattr(backend, "run_count", 0)) - r0
    _emit("norm1", t_s, r0, s_h2d, s_d2h)

    # 2. Sequence Mixer (GDN or FullAttn)
    t_s = time.perf_counter()
    r0 = int(getattr(backend, "run_count", 0))
    if layer_type == "linear_attention":
        if not isinstance(weights, ResidentGdnLayerWeights):
            raise TypeError(
                f"Layer {layer_idx} expects ResidentGdnLayerWeights, got {type(weights).__name__}"
            )
        if conv_state is None or recurrent_state is None:
            raise ValueError("GDN layer execution requires conv_state and recurrent_state")
        _, r2 = run_gdn_mixer_tail_chunk(
            runner.gdn_executor,
            ws.normed,
            weights.linear_attn,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            valid_t=valid_tokens,
            physical_capacity=physical_capacity,
            out_buf=ws.mixer_out,
        )
    else:
        if not isinstance(weights, ResidentAttnLayerWeights):
            raise TypeError(
                f"Layer {layer_idx} expects ResidentAttnLayerWeights, got {type(weights).__name__}"
            )
        if k_cache is None or v_cache is None:
            raise ValueError("FullAttn layer execution requires k_cache and v_cache")
        attn_runner = runner._ensure_attn_runner(need_prefill=True, need_decode=False)
        _, r2 = run_attn_mixer_tail_chunk(
            attn_runner,
            ws.normed,
            weights.self_attn,
            k_cache=k_cache,
            v_cache=v_cache,
            seq_pos=seq_pos,
            valid_t=valid_tokens,
            physical_capacity=physical_capacity,
            out_buf=ws.mixer_out,
        )
    s_h2d, s_d2h = int(r2.copy_bytes_h2d), int(r2.copy_bytes_d2h)
    h2d += s_h2d
    d2h += s_d2h
    launches += int(getattr(backend, "run_count", 0)) - r0
    _emit("mixer", t_s, r0, s_h2d, s_d2h)

    # 3. First Residual Add
    t_s = time.perf_counter()
    r0 = int(getattr(backend, "run_count", 0))
    _, r3 = runner.mlp_norm_runner.residual_add(
        hidden_buf, ws.mixer_out, out=ws.residual, return_device_buffer=True
    )
    s_h2d, s_d2h = int(r3.copy_bytes_h2d), int(r3.copy_bytes_d2h)
    h2d += s_h2d
    d2h += s_d2h
    launches += int(getattr(backend, "run_count", 0)) - r0
    _emit("res1", t_s, r0, s_h2d, s_d2h)

    # 4. Post-Attention RMSNorm
    t_s = time.perf_counter()
    r0 = int(getattr(backend, "run_count", 0))
    _, r4 = runner.mlp_norm_runner.rmsnorm_zero_centered(
        ws.residual,
        weights.norms.post_attention_layernorm,
        out=ws.normed,
        valid_t=valid_tokens,
        zero_centered=runner.config.zero_centered_rmsnorm,
        return_device_buffer=True,
    )
    s_h2d, s_d2h = int(r4.copy_bytes_h2d), int(r4.copy_bytes_d2h)
    h2d += s_h2d
    d2h += s_d2h
    launches += int(getattr(backend, "run_count", 0)) - r0
    _emit("norm2", t_s, r0, s_h2d, s_d2h)

    # 5. SwiGLU MLP + Second Residual Add
    if fuse_mlp_residual:
        t_s = time.perf_counter()
        r0 = int(getattr(backend, "run_count", 0))
        _, r5 = runner.mlp_norm_runner.swiglu_mlp(
            ws.normed,
            weights.mlp,
            residual=ws.residual,
            out=target_out,
            valid_t=valid_tokens,
            return_device_buffer=True,
        )
        s_h2d, s_d2h = int(r5.copy_bytes_h2d), int(r5.copy_bytes_d2h)
        h2d += s_h2d
        d2h += s_d2h
        launches += int(getattr(backend, "run_count", 0)) - r0
        _emit("ffn", t_s, r0, s_h2d, s_d2h)
    else:
        t_s = time.perf_counter()
        r0 = int(getattr(backend, "run_count", 0))
        _, r5 = runner.mlp_norm_runner.swiglu_mlp(
            ws.normed,
            weights.mlp,
            residual=None,
            out=ws.mixer_out,
            valid_t=valid_tokens,
            return_device_buffer=True,
        )
        s_h2d, s_d2h = int(r5.copy_bytes_h2d), int(r5.copy_bytes_d2h)
        h2d += s_h2d
        d2h += s_d2h
        launches += int(getattr(backend, "run_count", 0)) - r0
        _emit("ffn", t_s, r0, s_h2d, s_d2h)

        t_s = time.perf_counter()
        r0 = int(getattr(backend, "run_count", 0))
        _, r6 = runner.mlp_norm_runner.residual_add(
            ws.residual, ws.mixer_out, out=target_out, return_device_buffer=True
        )
        s_h2d, s_d2h = int(r6.copy_bytes_h2d), int(r6.copy_bytes_d2h)
        h2d += s_h2d
        d2h += s_d2h
        launches += int(getattr(backend, "run_count", 0)) - r0
        _emit("res2", t_s, r0, s_h2d, s_d2h)

    return target_out, h2d, d2h, launches


def forward_layers_resident_tail(
    runner: PyPTODecoderLayerRunner,
    x_buf: BufferHandle,
    layers_weights: Sequence[ResidentGdnLayerWeights | ResidentAttnLayerWeights],
    state: HybridDeviceState,
    *,
    valid_tokens: int,
    physical_capacity: int = DEFAULT_DECODER_CHUNK_TOKENS,
    out_buf: BufferHandle | None = None,
    capture_layer_outputs: bool = False,
    observer: DecoderLayerObserver | None = None,
    fuse_mlp_residual: bool = False,
) -> tuple[BufferHandle, dict[int, torch.Tensor] | None, ExecutionResult]:
    """Run all hybrid decoder layers on ``[physical_capacity, hidden]`` for ``1 <= valid_tokens <= 64``."""
    runner._require_open()
    _validate_positive_int("physical_capacity", physical_capacity)
    if physical_capacity != runner.chunk_tokens:
        raise UnsupportedShapeError(
            f"Resident tail prefill requires physical_capacity == {runner.chunk_tokens}, "
            f"got {physical_capacity}"
        )
    _validate_positive_int("valid_tokens", valid_tokens)
    if valid_tokens > physical_capacity:
        raise UnsupportedShapeError(
            f"valid_tokens ({valid_tokens}) exceeds physical_capacity ({physical_capacity})"
        )

    cfg = runner.config
    _validate_handle(x_buf, "x_buf", (physical_capacity, cfg.hidden_size), "bf16")
    if out_buf is not None:
        _validate_handle(out_buf, "out_buf", (physical_capacity, cfg.hidden_size), "bf16")

    runner._validate_layers_and_state(layers_weights, state, valid_tokens)

    if runner.use_layer_composite:
        return runner.forward_layers_resident(
            x_buf,
            layers_weights,
            state,
            valid_tokens=valid_tokens,
            physical_capacity=physical_capacity,
            out_buf=out_buf,
            capture_layer_outputs=capture_layer_outputs,
            observer=observer,
            fuse_mlp_residual=fuse_mlp_residual,
        )

    try:
        t0 = time.perf_counter()
        prepare_tail_prefill_runner(runner, max_seq=state.max_seq)
        ws = runner._ensure_activation_buffers(physical_capacity)
        target_out = ws.hidden if out_buf is None else out_buf

        cur_pos = state.seq_pos
        cur_buf = target_out
        inter_h2d = 0
        inter_d2h = 0
        capture_d2h = 0
        total_launches = 0
        captured: dict[int, torch.Tensor] | None = {} if capture_layer_outputs else None

        for idx, (lt, lw) in enumerate(zip(state.layer_types, layers_weights)):
            src_buf = x_buf if idx == 0 else cur_buf
            if lt == "linear_attention":
                if not isinstance(lw, ResidentGdnLayerWeights):
                    raise TypeError(
                        f"Layer {idx} expects ResidentGdnLayerWeights, got {type(lw).__name__}"
                    )
                cur_buf, h2d, d2h, l_cnt = run_decoder_layer_tail_block(
                    runner,
                    src_buf,
                    layer_idx=idx,
                    layer_type="linear_attention",
                    weights=lw,
                    conv_state=state.gdn_conv_states[idx],
                    recurrent_state=state.gdn_recurrent_states[idx],
                    valid_tokens=valid_tokens,
                    physical_capacity=physical_capacity,
                    out_buf=target_out,
                    observer=observer,
                    fuse_mlp_residual=fuse_mlp_residual,
                )
            else:
                if not isinstance(lw, ResidentAttnLayerWeights):
                    raise TypeError(
                        f"Layer {idx} expects ResidentAttnLayerWeights, got {type(lw).__name__}"
                    )
                cur_buf, h2d, d2h, l_cnt = run_decoder_layer_tail_block(
                    runner,
                    src_buf,
                    layer_idx=idx,
                    layer_type="full_attention",
                    weights=lw,
                    k_cache=state.attn_k_caches[idx],
                    v_cache=state.attn_v_caches[idx],
                    seq_pos=cur_pos,
                    valid_tokens=valid_tokens,
                    physical_capacity=physical_capacity,
                    out_buf=target_out,
                    observer=observer,
                    fuse_mlp_residual=fuse_mlp_residual,
                )
            inter_h2d += h2d
            inter_d2h += d2h
            total_launches += l_cnt
            if observer is not None:
                observer.on_layer_output(idx, cur_buf)
            if captured is not None:
                layer_out = to_host_torch_tensor(
                    runner.backend.copy_d2h(cur_buf),
                    expected_shape=(physical_capacity, cfg.hidden_size),
                    expected_dtype="bf16",
                )
                capture_d2h += int(layer_out.numel() * layer_out.element_size())
                captured[idx] = layer_out[:valid_tokens].detach().cpu().clone()

        state.seq_pos += valid_tokens
        stats = runner.backend.stats()
        return cur_buf, captured, ExecutionResult(
            outputs={"out": cur_buf},
            host_time_ms=(time.perf_counter() - t0) * 1000.0,
            device_time_ms=None,
            copy_bytes_h2d=inter_h2d,
            copy_bytes_d2h=inter_d2h + capture_d2h,
            metadata={
                "mode": "forward_layers_resident_tail",
                "valid_tokens": valid_tokens,
                "physical_capacity": physical_capacity,
                "tail_decode_steps": 0,
                "seq_pos": state.seq_pos,
                "layer_count": len(layers_weights),
                "host_launch_count": total_launches,
                "inter_layer_h2d_bytes": inter_h2d,
                "inter_layer_d2h_bytes": inter_d2h,
                "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
            },
        )
    except Exception as exc:
        state.is_valid = False
        state.invalid_reason = f"{type(exc).__name__}: {exc}"
        raise


def prefill_tokens_resident_tail(
    decoder_runner: PyPTODecoderLayerRunner,
    token_io: PyPTOTokenIO,
    weights: ResidentModelWeights,
    state: HybridDeviceState,
    token_ids: Sequence[int] | torch.Tensor,
    *,
    return_all_logits: bool = False,
    capture_layer_outputs: bool = False,
    observer: DecoderLayerObserver | None = None,
    ids_buf: BufferHandle | None = None,
    fuse_mlp_residual: bool = False,
) -> tuple[torch.Tensor, dict[int, torch.Tensor] | None, ExecutionResult]:
    """Run full TokenIO + resident hybrid layers prefill using fixed ``64``-token chunks only."""
    decoder_runner._require_open()
    token_io._require_open()

    cfg = decoder_runner.config
    ct = decoder_runner.chunk_tokens
    if isinstance(token_ids, torch.Tensor):
        if token_ids.ndim != 1 or token_ids.numel() <= 0:
            raise UnsupportedShapeError(
                f"token_ids must be non-empty 1D tensor, got {tuple(token_ids.shape)}"
            )
        if token_ids.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            raise UnsupportedShapeError(f"token_ids must have integer dtype, got {token_ids.dtype}")
        ids_list = [int(v) for v in token_ids.detach().cpu().tolist()]
    elif isinstance(token_ids, Sequence) and not isinstance(token_ids, (str, bytes)):
        if not token_ids:
            raise UnsupportedShapeError("token_ids must be non-empty")
        ids_list = []
        for item in token_ids:
            if isinstance(item, bool) or not isinstance(item, int):
                raise UnsupportedShapeError(f"token_ids must contain plain ints, got {type(item).__name__}")
            ids_list.append(item)
    else:
        raise TypeError(f"token_ids must be Sequence[int] or Tensor, got {type(token_ids).__name__}")

    for pos, tid in enumerate(ids_list):
        if tid < 0 or tid >= cfg.vocab_size:
            raise UnsupportedShapeError(
                f"token_ids[{pos}]={tid} out of vocabulary range [0, {cfg.vocab_size})"
            )

    seq_len = len(ids_list)
    decoder_runner._validate_layers_and_state(weights.layers, state, seq_len)

    plan = plan_tail_prefill_chunks(seq_len, physical_capacity=ct)
    need_batched_lm_head = bool(return_all_logits and any(c.valid_t >= token_io._lm_head_batch_tokens for c in plan.chunks))
    prepare_tail_prefill_runner(
        decoder_runner,
        max_seq=state.max_seq,
        token_io=token_io,
        include_batched_lm_head=need_batched_lm_head,
    )

    backend = decoder_runner.backend
    ws = decoder_runner._ensure_activation_buffers(ct)
    owns_ids = False
    if ids_buf is None:
        chunk_ids_buf = backend.alloc_buffer(BufferSpec((ct,), "int32", "io", zero_init=True))
        owns_ids = True
    else:
        if not isinstance(ids_buf, BufferHandle) or not ids_buf.is_valid:
            raise BackendError("ids_buf must be a valid BufferHandle")
        if tuple(ids_buf.shape) != (ct,) or normalize_dtype_name(ids_buf.dtype) != "int32":
            raise UnsupportedShapeError(f"ids_buf must have shape ({ct},) int32")
        chunk_ids_buf = ids_buf

    ids_padded = torch.zeros((ct,), dtype=torch.int32)
    ids_tensor = torch.tensor(ids_list, dtype=torch.int32)
    logits_parts: list[torch.Tensor] = []
    layer_chunks: dict[int, list[torch.Tensor]] | None = (
        {i: [] for i in range(len(weights.layers))} if capture_layer_outputs else None
    )

    t0 = time.perf_counter()
    total_h2d = 0
    total_d2h = 0
    total_inter_h2d = 0
    total_inter_d2h = 0
    total_launches = 0

    try:
        for chunk in plan.chunks:
            if chunk.valid_t < ct:
                ids_padded.zero_()
            ids_padded[: chunk.valid_t].copy_(ids_tensor[chunk.offset : chunk.offset + chunk.valid_t])
            backend.copy_h2d(chunk_ids_buf, ids_padded)
            total_h2d += int(ids_padded.numel() * ids_padded.element_size())

            pre_runs = backend.run_count
            _, emb_res = token_io.embed_tokens(
                chunk_ids_buf,
                weights.embed_tokens,
                valid_t=chunk.valid_t,
                out=ws.hidden,
                return_device_buffer=True,
            )
            total_launches += backend.run_count - pre_runs
            total_h2d += int(emb_res.copy_bytes_h2d)
            total_d2h += int(emb_res.copy_bytes_d2h)

            cur_buf, captured, layer_res = forward_layers_resident_tail(
                decoder_runner,
                ws.hidden,
                weights.layers,
                state,
                valid_tokens=chunk.valid_t,
                physical_capacity=ct,
                out_buf=ws.hidden,
                capture_layer_outputs=capture_layer_outputs,
                observer=observer,
                fuse_mlp_residual=fuse_mlp_residual,
            )
            total_launches += int(layer_res.metadata["host_launch_count"])
            total_inter_h2d += int(layer_res.metadata["inter_layer_h2d_bytes"])
            total_inter_d2h += int(layer_res.metadata["inter_layer_d2h_bytes"])
            total_h2d += int(layer_res.copy_bytes_h2d)
            total_d2h += int(layer_res.copy_bytes_d2h)

            if layer_chunks is not None and captured is not None:
                for l_idx, l_t in captured.items():
                    layer_chunks[l_idx].append(l_t)

            if return_all_logits or chunk.is_last:
                pre_runs = backend.run_count
                _, norm_res = decoder_runner.mlp_norm_runner.rmsnorm_zero_centered(
                    cur_buf,
                    weights.final_norm,
                    out=ws.normed,
                    valid_t=chunk.valid_t,
                    zero_centered=cfg.zero_centered_rmsnorm,
                    return_device_buffer=True,
                )
                total_launches += backend.run_count - pre_runs
                total_h2d += int(norm_res.copy_bytes_h2d)
                total_d2h += int(norm_res.copy_bytes_d2h)

                pre_runs = backend.run_count
                chunk_logits, lm_res = token_io.lm_head(
                    ws.normed,
                    weights.lm_head,
                    row_idx=None if return_all_logits else (chunk.valid_t - 1),
                    all_tokens=return_all_logits,
                    valid_t=chunk.valid_t,
                    return_device_buffer=False,
                )
                total_launches += backend.run_count - pre_runs
                total_h2d += int(lm_res.copy_bytes_h2d)
                total_d2h += int(lm_res.copy_bytes_d2h)
                if not isinstance(chunk_logits, torch.Tensor):
                    raise TypeError("Expected host torch.Tensor logits from token_io.lm_head")
                logits_parts.append(chunk_logits.detach().cpu())

        final_logits = (
            torch.cat(logits_parts, dim=0)
            if return_all_logits and len(logits_parts) > 1
            else logits_parts[-1]
        )
        captured_all: dict[int, torch.Tensor] | None = None
        if layer_chunks is not None:
            captured_all = {
                l_idx: (torch.cat(parts, dim=0) if len(parts) > 1 else parts[0])
                for l_idx, parts in layer_chunks.items()
            }

        stats = backend.stats()
        return final_logits, captured_all, ExecutionResult(
            outputs={"logits": final_logits},
            host_time_ms=(time.perf_counter() - t0) * 1000.0,
            device_time_ms=None,
            copy_bytes_h2d=total_h2d,
            copy_bytes_d2h=total_d2h,
            metadata={
                "mode": "prefill_tokens_resident_tail",
                "seq_len": seq_len,
                "seq_pos": state.seq_pos,
                "physical_capacity": ct,
                "num_chunks": plan.num_chunks,
                "tail_decode_steps": plan.tail_decode_steps,
                "host_launch_count": total_launches,
                "inter_layer_h2d_bytes": total_inter_h2d,
                "inter_layer_d2h_bytes": total_inter_d2h,
                "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
            },
        )
    except Exception as exc:
        state.is_valid = False
        state.invalid_reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if owns_ids and chunk_ids_buf.is_valid:
            backend.free_buffer(chunk_ids_buf)


__all__ = [
    "TailPrefillChunk",
    "TailPrefillPlan",
    "forward_layers_resident_tail",
    "plan_tail_prefill_chunks",
    "prefill_tokens_resident_tail",
    "prepare_tail_prefill_runner",
    "run_attn_mixer_tail_chunk",
    "run_decoder_layer_tail_block",
    "run_gdn_mixer_tail_chunk",
]
