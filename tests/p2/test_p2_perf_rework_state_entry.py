"""Tests for P2-PERF rework Findings 4 and 6 (default runtime entry and composite layer state/cache)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re

import pytest
import torch

from ail.backends.pypto.attn_block import PyPTOAttnBlock, _config_tag as _attn_config_tag
from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.decoder_layer import PyPTODecoderLayerRunner, alloc_decoder_layer_weights
from ail.backends.pypto.handles import PyPTOCompiledProgramHandle, _ProgramRecord
from ail.backends.pypto.layer_composite import (
    PyPTOCompositeLayerExecutor,
    _config_tag as _layer_config_tag,
)
from ail.backends.pypto.qwen3_8_runner import PyPTOQwen38Runner
from ail.contracts.backend import BackendTarget, BufferHandle, BufferSpec, ProgramSpec
from ail.contracts.errors import CompilationError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import Qwen38FullConfig, make_test_full_config
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    eval_tensor_metrics,
    gdn_decoder_layer_prefill,
    qwen3_8_forward_decode_step,
    qwen3_8_forward_prefill,
)
from ail.models.qwen3_8_gdn.full_state import Qwen38RequestState
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
    make_synthetic_model_weights,
)
from runners.config import load_runtime_config
from tests.p2.test_qwen3_8_full_a5 import _make_cpu_full_contract_backend
from tests.p2.test_weights_p2_cpu import _CpuFakeCompiled, _CpuFakeParamInfo, _CpuFakeWorker

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_single_layer_cfg(
    layer_type: str,
    *,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 10_000_000.0,
    partial_rotary_factor: float = 0.25,
    zero_centered_rmsnorm: bool = True,
) -> Qwen38FullConfig:
    return make_test_full_config(
        hidden_size=256,
        intermediate_size=512,
        layer_types=(layer_type,),
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        zero_centered_rmsnorm=zero_centered_rmsnorm,
        vocab_size=256,
        linear_num_key_heads=4,
        linear_num_value_heads=16,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        chunk_size=64,
    )


def _make_hybrid4_cfg(
    *,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 10_000_000.0,
    partial_rotary_factor: float = 0.25,
    zero_centered_rmsnorm: bool = True,
) -> Qwen38FullConfig:
    return make_test_full_config(
        hidden_size=256,
        intermediate_size=512,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        zero_centered_rmsnorm=zero_centered_rmsnorm,
        vocab_size=256,
        linear_num_key_heads=4,
        linear_num_value_heads=16,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        chunk_size=64,
    )


def _make_cpu_backend_with_optional_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    target: BackendTarget | None = None,
    seen_worker_runtimes: list[str] | None = None,
) -> PyPTOBackend:
    """Create a fake CPU PyPTOBackend supporting omitted (`None`) or `simpler` target."""

    class _TrackingWorker(_CpuFakeWorker):
        def __init__(self, tgt: BackendTarget, rt_name: str) -> None:
            super().__init__(tgt, rt_name)
            if seen_worker_runtimes is not None:
                seen_worker_runtimes.append(rt_name)
            self.runtime_name = rt_name
            self.closed = False

        def close(self) -> None:
            self.closed = True
            super().close()

    bk = PyPTOBackend(
        target=target,
        compile_root=tmp_path / "build",
        worker_factory=_TrackingWorker,
        save_kernels=False,
    )

    def fake_compile(
        spec: ProgramSpec,
        callable_fn: object,
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> PyPTOCompiledProgramHandle:
        del callable_fn, kwargs
        infos: list[_CpuFakeParamInfo] = []
        kname = spec.kernel_name
        pid = spec.program_id
        is_qkn = kname.startswith("attn_qk_norm_rope_kv_")
        is_conv = kname == "gdn_prefill_conv_norm_gate"
        is_delta = kname == "gdn_delta_rule_prefill"
        is_gdn_dec = kname == "gdn_decode_step_kernel"
        is_layer_cng = kname == "gdn_layer_prefill_conv_norm_gate"
        is_layer_df = kname == "gdn_layer_prefill_delta_ffn"
        is_two_inout_one_out = (
            kname
            in (
                "gdn_prefill_chunk_composite",
                "gdn_decode_auto_jit",
                "gdn_decode_coarse_dag",
                "gdn_decode_fine_manual_dag",
                "gdn_decoder_layer_decode",
                "gdn_decoder_layer_prefill",
                "attn_decoder_layer_decode",
                "attn_decoder_layer_prefill",
            )
            or kname.startswith("attn_composite_")
        )
        tensor_indices = [
            i for i, a in enumerate(sample_args) if isinstance(a, torch.Tensor)
        ]
        for idx, arg in enumerate(sample_args):
            if isinstance(arg, torch.Tensor):
                if is_qkn or is_two_inout_one_out:
                    if idx == tensor_indices[-1] if is_two_inout_one_out else idx == tensor_indices[-3]:
                        direction = "Out"
                    elif idx in (tensor_indices[-3:-1] if is_two_inout_one_out else tensor_indices[-2:]):
                        direction = "InOut"
                    else:
                        direction = "In"
                elif is_layer_cng:
                    if idx in tensor_indices[-6:]:
                        direction = "Out"
                    elif idx == tensor_indices[-7]:
                        direction = "InOut"
                    else:
                        direction = "In"
                elif is_layer_df:
                    if idx == tensor_indices[-1]:
                        direction = "Out"
                    elif idx == tensor_indices[-2]:
                        direction = "InOut"
                    else:
                        direction = "In"
                elif is_conv:
                    if idx == 6:
                        direction = "InOut"
                    elif idx >= 7:
                        direction = "Out"
                    else:
                        direction = "In"
                elif is_delta or is_gdn_dec:
                    if idx == tensor_indices[-1]:
                        direction = "Out"
                    elif is_gdn_dec and idx in (tensor_indices[-3], tensor_indices[-2]):
                        direction = "InOut"
                    elif is_delta and idx == tensor_indices[-2]:
                        direction = "InOut"
                    else:
                        direction = "In"
                elif idx == tensor_indices[-1]:
                    direction = "Out"
                else:
                    direction = "In"
                dt_str = str(arg.dtype).replace("torch.", "")
                shape_val = tuple(int(d) for d in arg.shape)
                if pid.startswith("p2_embed_tokens") and idx in (0, 2):
                    shape_val = (-1, *shape_val[1:])
                elif pid.startswith("p2_vt_embed_tokens") and idx in (0, 3):
                    shape_val = (-1, *shape_val[1:])
                elif pid.startswith(("p2_lm_head_t1", "p2_lm_head_batch")) and idx == 0:
                    shape_val = (-1, *shape_val[1:])
                infos.append(_CpuFakeParamInfo(f"arg{idx}", direction, shape_val, dt_str))
            else:
                infos.append(_CpuFakeParamInfo(f"arg{idx}", "In", None, "int64"))
        compiled = _CpuFakeCompiled(pid, tuple(infos))
        compiled.runtime_name = bk._runtime_name
        out_idx = tuple(i for i, p in enumerate(infos) if p.direction == "Out")
        handle = PyPTOCompiledProgramHandle(
            program_id=pid,
            compile_dir=str(tmp_path / "build" / pid),
            execution_path=f"a5/{bk._runtime_name}",
            _owner_id=bk._backend_id,
            _is_registered_fn=bk._is_program_registered,
        )
        bk._programs[pid] = _ProgramRecord(
            handle=handle,
            spec=spec,
            compiled_program=compiled,
            registration_handle=None,
            param_infos=tuple(infos),
            output_indices=out_idx,
            host_tensor_indices=(),
            has_return=False,
        )
        return handle

    monkeypatch.setattr(bk, "compile", fake_compile)
    return bk


# ---------------------------------------------------------------------------
# Finding 4: Default production entry selects `percounter` cleanly
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_finding4_default_production_entry_selects_percounter_and_preserves_explicit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg4 = _make_hybrid4_cfg()
    model4 = make_synthetic_model_weights(cfg4, seed=20261250)

    # 1. PyPTOBackend() alone preserves non-P2 "simpler" -> "tensormap_and_ringbuffer" default.
    seen_default: list[str] = []
    bk_default = _make_cpu_backend_with_optional_target(
        monkeypatch, tmp_path / "bk_def", target=None, seen_worker_runtimes=seen_default
    )
    try:
        assert bk_default._runtime_name == "tensormap_and_ringbuffer"
        assert bk_default._runtime_explicit is False
        assert seen_default == ["tensormap_and_ringbuffer"]
        initial_worker = bk_default._worker

        # Passing fresh default backend to PyPTOQwen38Runner switches both to "percounter".
        runner = PyPTOQwen38Runner(bk_default, cfg4, max_seq=160)
        try:
            assert runner._runtime == "percounter"
            assert runner.use_llla_block_decode is True
            assert bk_default._runtime_name == "percounter"
            assert bk_default._target.runtime_kind == "percounter"
            assert seen_default == ["tensormap_and_ringbuffer", "percounter"]
            assert initial_worker.closed is True
            assert bk_default._worker is not initial_worker
            assert bk_default._worker.runtime_name == "percounter"

            runner.prepare()
            assert runner.registered_callable_count() == 11
            runner.load_weights(model4)
            logits = runner.prefill([1, 2, 3])
            assert tuple(logits.shape) == (1, cfg4.vocab_size)
        finally:
            runner.close()
    finally:
        bk_default.close()

    # 2. Explicit runtime_kind="simpler" is non-explicit -> PyPTOQwen38Runner selects "percounter".
    seen_simpler: list[str] = []
    bk_simpler = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_simpler",
        target=BackendTarget("ascend950", "onboard", "simpler", 0),
        seen_worker_runtimes=seen_simpler,
    )
    try:
        assert bk_simpler._runtime_explicit is False
        runner_s = PyPTOQwen38Runner(bk_simpler, cfg4, max_seq=160)
        try:
            assert runner_s._runtime == "percounter"
            assert bk_simpler._runtime_name == "percounter"
            assert seen_simpler == ["tensormap_and_ringbuffer", "percounter"]
        finally:
            runner_s.close()
    finally:
        bk_simpler.close()

    # 3. Explicit tensormap_and_ringbuffer and host_build_graph MUST NOT be overridden.
    for explicit_rt in ("tensormap_and_ringbuffer", "host_build_graph"):
        seen_exp: list[str] = []
        bk_exp = _make_cpu_backend_with_optional_target(
            monkeypatch,
            tmp_path / f"bk_exp_{explicit_rt}",
            target=BackendTarget("ascend950", "onboard", explicit_rt, 0),
            seen_worker_runtimes=seen_exp,
        )
        try:
            assert bk_exp._runtime_explicit is True
            runner_exp = PyPTOQwen38Runner(bk_exp, cfg4, max_seq=160)
            try:
                assert runner_exp._runtime == explicit_rt
                assert runner_exp.use_llla_block_decode is False
                assert bk_exp._runtime_name == explicit_rt
                assert seen_exp == [explicit_rt]
                runner_exp.prepare()
                expected_cids = 10 if explicit_rt == "tensormap_and_ringbuffer" else 9
                assert runner_exp.registered_callable_count() == expected_cids
            finally:
                runner_exp.close()

            with pytest.raises(CompilationError, match="does not match requested runtime"):
                PyPTOQwen38Runner(
                    bk_exp,
                    cfg4,
                    max_seq=160,
                    runtime=(
                        "percounter"
                        if explicit_rt != "percounter"
                        else "tensormap_and_ringbuffer"
                    ),
                )
        finally:
            bk_exp.close()

    # 4. Fresh non-explicit backend with explicit runner `runtime="host_build_graph"` adopts it.
    seen_adopt: list[str] = []
    bk_adopt = _make_cpu_backend_with_optional_target(
        monkeypatch, tmp_path / "bk_adopt", target=None, seen_worker_runtimes=seen_adopt
    )
    try:
        r_hbg = PyPTOQwen38Runner(bk_adopt, cfg4, max_seq=160, runtime="host_build_graph")
        try:
            assert r_hbg._runtime == "host_build_graph"
            assert bk_adopt._runtime_name == "host_build_graph"
            assert seen_adopt == ["tensormap_and_ringbuffer", "host_build_graph"]
        finally:
            r_hbg.close()
    finally:
        bk_adopt.close()

    # 5. Non-explicit backend already used (buffer allocated) stays on TMR and rejects mismatch.
    bk_used = _make_cpu_backend_with_optional_target(
        monkeypatch, tmp_path / "bk_used", target=None
    )
    try:
        buf = bk_used.alloc_buffer(BufferSpec((1, 16), "bf16", "io"))
        try:
            assert bk_used.select_default_runtime("percounter") == "tensormap_and_ringbuffer"
            r_used = PyPTOQwen38Runner(bk_used, cfg4, max_seq=160)
            assert r_used._runtime == "tensormap_and_ringbuffer"
            r_used.close()
            with pytest.raises(CompilationError, match="does not match requested runtime"):
                PyPTOQwen38Runner(bk_used, cfg4, max_seq=160, runtime="percounter")
        finally:
            bk_used.free_buffer(buf)
    finally:
        bk_used.close()


@pytest.mark.cpu
def test_finding4_chip_worker_reinit_order_on_default_select(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pypto.runtime as pypto_runtime

    events: list[tuple[str, str]] = []

    class _MockChipWorker:
        def __init__(self, config: object, *, level: int, runtime: str, enable_sdma: bool, auto_init: bool) -> None:
            del config, level, enable_sdma, auto_init
            self.runtime = runtime
            self.aicpu_dlopen_count = 0
            self.host_dlopen_count = 0
            events.append(("init", runtime))

        def close(self) -> None:
            events.append(("close", self.runtime))

    monkeypatch.setattr(pypto_runtime, "ChipWorker", _MockChipWorker)
    cfg4 = _make_hybrid4_cfg()
    bk = PyPTOBackend(compile_root=tmp_path / "chip_reinit", save_kernels=False)
    try:
        assert bk._runtime_name == "tensormap_and_ringbuffer"
        runner = PyPTOQwen38Runner(bk, cfg4, max_seq=160)
        try:
            assert runner._runtime == "percounter"
            assert bk._runtime_name == "percounter"
            # Old TMR worker MUST close before percounter ChipWorker initializes.
            assert events == [
                ("init", "tensormap_and_ringbuffer"),
                ("close", "tensormap_and_ringbuffer"),
                ("init", "percounter"),
            ]
        finally:
            runner.close()
    finally:
        bk.close()


# ---------------------------------------------------------------------------
# Finding 6.1: Attention overflow pre-check (zero launches, cache untouched)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_finding6_1_attn_overflow_precheck_zero_launches_and_untouched_kv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_single_layer_cfg("full_attention")
    model_w = make_synthetic_model_weights(cfg, seed=20261251)
    lw = model_w.layers[0]
    assert isinstance(lw, AttnDecoderLayerWeights)

    bk = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_61")
    runner = PyPTODecoderLayerRunner(
        bk, cfg, prefill_chunk_tokens=64, max_seq=160, use_layer_composite=True
    )
    try:
        runner.prepare(prefill=True, decode=True, max_seq=160)
        res_w = alloc_decoder_layer_weights(bk, lw, cfg)
        kv_shape = (160, cfg.num_key_value_heads, cfg.head_dim)
        k_init = torch.full(kv_shape, 1.25, dtype=torch.bfloat16)
        v_init = torch.full(kv_shape, -0.75, dtype=torch.bfloat16)
        k_buf = bk.alloc_buffer(BufferSpec(kv_shape, "bf16", "state"), init_data=k_init)
        v_buf = bk.alloc_buffer(BufferSpec(kv_shape, "bf16", "state"), init_data=v_init)
        x_dev64 = bk.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))
        try:
            # 1. Host T=65 at seq_pos=96 with max_seq=160 (96 + 65 = 161 > 160)
            x_65 = torch.randn((65, cfg.hidden_size), dtype=torch.bfloat16)
            runs_before = bk.run_count
            with pytest.raises(UnsupportedShapeError, match="capacity exceeded|overflow|Invalid valid_t"):
                runner.run_attn_layer_prefill(
                    x_65, res_w, k_cache=k_buf, v_cache=v_buf, seq_pos=96
                )
            assert bk.run_count == runs_before

            assert runner._layer_composite is not None
            with pytest.raises(UnsupportedShapeError, match="capacity exceeded|overflow|Invalid valid_t"):
                runner._layer_composite.run_attn_layer_prefill(
                    x_65, res_w, k_cache=k_buf, v_cache=v_buf, seq_pos=96
                )
            assert bk.run_count == runs_before

            # 2. Device BufferHandle T=64 at seq_pos=97 (97 + 64 = 161 > 160)
            with pytest.raises(UnsupportedShapeError, match="capacity exceeded|overflow|Invalid valid_t"):
                runner.run_attn_layer_prefill(
                    x_dev64, res_w, k_cache=k_buf, v_cache=v_buf, seq_pos=97, return_device_buffer=True
                )
            assert bk.run_count == runs_before

            # 3. Verify caller K/V buffers are untouched
            k_after = bk.copy_d2h(k_buf)
            v_after = bk.copy_d2h(v_buf)
            assert isinstance(k_after, torch.Tensor) and isinstance(v_after, torch.Tensor)
            assert torch.equal(k_after, k_init)
            assert torch.equal(v_after, v_init)
        finally:
            for h in (x_dev64, k_buf, v_buf, *res_w.all_handles()):
                if h.is_valid:
                    bk.free_buffer(h)
    finally:
        runner.close()
        bk.close()


# ---------------------------------------------------------------------------
# Finding 6.2: T=17 BufferHandle on single-layer GDN & slot validity preservation
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_finding6_2_gdn_t17_device_handle_and_precheck_slot_validity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_single_layer_cfg("linear_attention")
    model_w = make_synthetic_model_weights(cfg, seed=20261252)
    lw = model_w.layers[0]
    assert isinstance(lw, GdnDecoderLayerWeights)

    bk = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_62")
    runner = PyPTODecoderLayerRunner(
        bk, cfg, prefill_chunk_tokens=64, max_seq=160, use_layer_composite=True
    )
    try:
        runner.prepare(prefill=True, decode=True, max_seq=160)
        res_w = alloc_decoder_layer_weights(bk, lw, cfg)
        runner._gdn_executor.alloc_layer_state(0)
        slot = runner._gdn_executor._layer_states[0]
        x_17 = bk.alloc_buffer(BufferSpec((17, cfg.hidden_size), "bf16", "io", zero_init=True))
        x_bad = bk.alloc_buffer(BufferSpec((2, cfg.hidden_size), "bf16", "io", zero_init=True))
        x_1 = bk.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io", zero_init=True))
        try:
            # 1. T=17 BufferHandle with return_device_buffer=False succeeds & updates seq_pos=17.
            out_17, res_17 = runner.run_gdn_layer_prefill(
                x_17, res_w, layer_idx=0, return_device_buffer=False
            )
            assert isinstance(out_17, torch.Tensor)
            assert tuple(out_17.shape) == (17, cfg.hidden_size)
            assert res_17.metadata["seq_len"] == 17
            assert slot.is_valid is True
            assert slot.seq_pos == 17

            # 2. return_device_buffer=True for T=17 raises UnsupportedShapeError WITHOUT invalidating slot.
            with pytest.raises(UnsupportedShapeError, match="return_device_buffer=True requires T in"):
                runner.run_gdn_layer_prefill(
                    x_17, res_w, layer_idx=0, return_device_buffer=True
                )
            assert slot.is_valid is True
            assert slot.seq_pos == 17

            # 3. Invalid shape on decode step raises UnsupportedShapeError WITHOUT invalidating slot.
            with pytest.raises(UnsupportedShapeError):
                runner.run_gdn_layer_decode_step(x_bad, res_w, layer_idx=0)
            assert slot.is_valid is True
            assert slot.seq_pos == 17

            # 4. Subsequent decode step succeeds cleanly on the same slot.
            out_1, _ = runner.run_gdn_layer_decode_step(
                x_1, res_w, layer_idx=0, return_device_buffer=True
            )
            assert isinstance(out_1, BufferHandle)
            assert slot.is_valid is True
            assert slot.seq_pos == 18
        finally:
            for h in (x_17, x_bad, x_1, *res_w.all_handles()):
                if h.is_valid:
                    bk.free_buffer(h)
    finally:
        runner.close()
        bk.close()


# ---------------------------------------------------------------------------
# Finding 6.3: Single-layer model (num_hidden_layers == 1) Prefill + Decode
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@pytest.mark.parametrize("layer_type", ["linear_attention", "full_attention"])
def test_finding6_3_single_layer_model_prefill_decode_and_aliasing_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, layer_type: str
) -> None:
    cfg1 = _make_single_layer_cfg(layer_type)
    model1 = make_synthetic_model_weights(cfg1, seed=20261253)

    bk = _make_cpu_backend_with_optional_target(monkeypatch, tmp_path / f"bk_1l_{layer_type}")
    runner = PyPTOQwen38Runner(bk, cfg1, max_seq=160)
    try:
        assert runner._runtime == "percounter"
        runner.prepare()
        runner.load_weights(model1)

        # Prefill T=5, T=64, T=65, Decode T=1, generate, reset, and repeat.
        for t_len in (5, 64, 65):
            runner.reset()
            prompt = [i % cfg1.vocab_size for i in range(t_len)]
            logits_pre = runner.prefill(prompt)
            assert isinstance(logits_pre, torch.Tensor)
            assert tuple(logits_pre.shape) == (1, cfg1.vocab_size)
            assert runner._default_state is not None
            assert runner._default_state.seq_pos == t_len
            assert runner._default_state.is_valid is True

            logits_dec = runner.decode_step(3)
            assert isinstance(logits_dec, torch.Tensor)
            assert tuple(logits_dec.shape) == (1, cfg1.vocab_size)
            assert runner._default_state.seq_pos == t_len + 1

        runner.reset()
        gen = runner.generate([1, 2, 3, 4], max_new_tokens=3)
        assert len(gen) >= 1 and len(gen) <= 3

        # Direct forward_layers_resident checks: out_buf=None, out_buf aliases x_buf, and capture=True.
        dr = runner._decoder_runner
        assert dr._layer_composite is not None
        assert runner._weights is not None
        st = runner.alloc_state(max_seq=160)
        x_64 = bk.alloc_buffer(BufferSpec((64, cfg1.hidden_size), "bf16", "io", zero_init=True))
        x_1 = bk.alloc_buffer(BufferSpec((1, cfg1.hidden_size), "bf16", "io", zero_init=True))
        out_distinct = bk.alloc_buffer(BufferSpec((64, cfg1.hidden_size), "bf16", "io", zero_init=True))
        try:
            for out_arg in (None, x_64, out_distinct):
                obuf, cap, _ = dr.forward_layers_resident(
                    x_64,
                    runner._weights.layers,
                    st,
                    valid_tokens=5,
                    physical_capacity=64,
                    out_buf=out_arg,
                    capture_layer_outputs=True,
                )
                assert obuf is not x_64
                if out_arg is out_distinct:
                    assert obuf is out_distinct
                assert cap is not None and 0 in cap and tuple(cap[0].shape) == (5, cfg1.hidden_size)

            obuf_dec, _, _ = dr.forward_layers_resident(
                x_1,
                runner._weights.layers,
                st,
                valid_tokens=1,
                physical_capacity=1,
                out_buf=x_1,
                capture_layer_outputs=False,
            )
            assert obuf_dec is not x_1
        finally:
            runner.free_state(st)
            for h in (x_64, x_1, out_distinct):
                if h.is_valid:
                    bk.free_buffer(h)
    finally:
        runner.close()
        bk.close()


@pytest.mark.cpu
def test_finding6_3_two_layer_pingpong_io_handle_no_collision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg2 = make_test_full_config(
        hidden_size=256,
        intermediate_size=512,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=256,
        linear_num_key_heads=4,
        linear_num_value_heads=16,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        chunk_size=64,
    )
    model2 = make_synthetic_model_weights(cfg2, seed=20261254)
    bk = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_2l")
    dr = PyPTODecoderLayerRunner(bk, cfg2, prefill_chunk_tokens=64, max_seq=160, use_layer_composite=True)
    try:
        dr.prepare(prefill=True, decode=True, max_seq=160)
        assert dr._layer_composite is not None
        io1 = dr._layer_composite._ensure_io_buffers(1)
        res_layers = tuple(alloc_decoder_layer_weights(bk, lw, cfg2) for lw in model2.layers)
        st = dr.alloc_model_state(cfg2.layer_types, max_seq=160)
        try:
            # Passing io.hidden_a as input and io.hidden_b as out_buf on a 2-layer stack must not collide.
            out_h, _, _ = dr.forward_layers_resident(
                io1.hidden_a,
                res_layers,
                st,
                valid_tokens=1,
                physical_capacity=1,
                out_buf=io1.hidden_b,
            )
            assert isinstance(out_h, BufferHandle)
            assert st.seq_pos == 1
        finally:
            dr.free_model_state(st)
            for lw in res_layers:
                for h in lw.all_handles():
                    if h.is_valid:
                        bk.free_buffer(h)
    finally:
        dr.close()
        bk.close()


# ---------------------------------------------------------------------------
# Finding 6.4: rms_norm_eps / rope_theta / partial_rotary_factor in _config_tag
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_finding6_4_config_tag_includes_eps_theta_prf_and_separates_program_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_a = _make_hybrid4_cfg(rms_norm_eps=1e-6, rope_theta=10_000_000.0, partial_rotary_factor=0.25)
    cfg_eps = _make_hybrid4_cfg(rms_norm_eps=1e-2, rope_theta=10_000_000.0, partial_rotary_factor=0.25)
    cfg_theta = _make_hybrid4_cfg(rms_norm_eps=1e-6, rope_theta=1_000_000.0, partial_rotary_factor=0.25)
    cfg_prf = _make_hybrid4_cfg(rms_norm_eps=1e-6, rope_theta=10_000_000.0, partial_rotary_factor=0.5)
    cfg_zc = _make_hybrid4_cfg(zero_centered_rmsnorm=False)

    ident_re = re.compile(r"^[A-Za-z0-9_]+$")
    layer_tags = [
        _layer_config_tag(c) for c in (cfg_a, cfg_eps, cfg_theta, cfg_prf, cfg_zc)
    ]
    attn_tags = [
        _attn_config_tag(c) for c in (cfg_a, cfg_eps, cfg_theta, cfg_prf, cfg_zc)
    ]
    assert len(set(layer_tags)) == 5
    assert len(set(attn_tags)) == 5
    for tag in (*layer_tags, *attn_tags):
        assert ident_re.match(tag), f"Unsafe characters in tag {tag!r}"

    bk = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_64")
    try:
        comp_1 = PyPTOCompositeLayerExecutor(bk, cfg_a, max_seq=128)
        comp_2 = PyPTOCompositeLayerExecutor(bk, cfg_eps, max_seq=128)
        comp_1.prepare(prefill=True, decode=True)
        comp_2.prepare(prefill=True, decode=True)
        pids_1 = {p.program_id for p in comp_1.registered_programs().values()}
        pids_2 = {p.program_id for p in comp_2.registered_programs().values()}
        assert pids_1.isdisjoint(pids_2), f"Colliding program_ids: {pids_1 & pids_2}"
        assert len(bk._programs) == len(pids_1) + len(pids_2)

        model_a = make_synthetic_model_weights(cfg_a, seed=20261255)
        lw_a = model_a.layers[3]
        assert isinstance(lw_a, AttnDecoderLayerWeights)
        res_a = alloc_decoder_layer_weights(bk, lw_a, cfg_a)
        kv_shape = (128, cfg_a.num_key_value_heads, cfg_a.head_dim)
        k1 = bk.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
        v1 = bk.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
        x1 = torch.zeros((1, cfg_a.hidden_size), dtype=torch.bfloat16)
        try:
            _, r1 = comp_1.run_attn_layer_decode_step(x1, res_a, k_cache=k1, v_cache=v1, seq_pos=0)
            _, r2 = comp_2.run_attn_layer_decode_step(x1, res_a, k_cache=k1, v_cache=v1, seq_pos=0)
            assert r1.metadata["programs"] != r2.metadata["programs"]
        finally:
            for h in (k1, v1, *res_a.all_handles()):
                if h.is_valid:
                    bk.free_buffer(h)
        comp_1.close()
        comp_2.close()

        attn_1 = PyPTOAttnBlock(bk, cfg_a)
        attn_2 = PyPTOAttnBlock(bk, cfg_eps)
        attn_1.prepare_composite_prefill(chunk_tokens=64, max_seq=128)
        attn_1.prepare_composite_decode(max_seq=128)
        attn_2.prepare_composite_prefill(chunk_tokens=64, max_seq=128)
        attn_2.prepare_composite_decode(max_seq=128)
        apids_1 = set(attn_1.registered_programs().keys())
        apids_2 = set(attn_2.registered_programs().keys())
        assert apids_1.isdisjoint(apids_2), f"Colliding attn composite pids: {apids_1 & apids_2}"
    finally:
        bk.close()


@pytest.mark.cpu
def test_rework_state_entry_code_hygiene() -> None:
    personal_home_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+")
    type_ignore_tok = "type:" + " ignore"
    for rel in (
        "ail/backends/pypto/backend.py",
        "ail/backends/pypto/qwen3_8_runner.py",
        "ail/backends/pypto/decoder_layer.py",
        "ail/backends/pypto/layer_composite.py",
        "ail/backends/pypto/attn_block.py",
        "tests/p2/test_p2_perf_rework_state_entry.py",
    ):
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        assert type_ignore_tok not in src, f"Forbidden {type_ignore_tok} in {rel}"
        assert not personal_home_re.search(src), f"Forbidden personal home path in {rel}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if rel not in ("ail/backends/pypto/backend.py", "ail/backends/pypto/attn_block.py"):
                if isinstance(node, ast.ImportFrom) and node.module == "typing":
                    imported = {a.name for a in node.names}
                    assert "Any" not in imported, f"Forbidden typing.Any in {rel}"
                    assert "cast" not in imported, f"Forbidden typing.cast in {rel}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast", f"Forbidden cast() in {rel}"


# ---------------------------------------------------------------------------
# Real-device Ascend950 PR NPU verification tests (Wave 3)
# ---------------------------------------------------------------------------


def _make_npu_backend(tmp_path: Path, runtime_kind: str = "percounter") -> PyPTOBackend:
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    target = BackendTarget(
        backend_type=rt_cfg.backend_type,
        execution_mode="onboard",
        runtime_kind=runtime_kind,
        device_id=rt_cfg.logical_device_id,
    )
    return PyPTOBackend(
        target=target,
        compile_root=tmp_path / "build_output",
        save_kernels=False,
    )


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_finding6_all_four_composite_state_and_cache_regressions(tmp_path: Path) -> None:
    cfg_gdn = _make_single_layer_cfg("linear_attention", rms_norm_eps=1e-6)
    cfg_attn = _make_single_layer_cfg("full_attention", rms_norm_eps=1e-6)
    cfg_attn_eps = _make_single_layer_cfg("full_attention", rms_norm_eps=1e-2)

    m_gdn = make_synthetic_model_weights(cfg_gdn, seed=20261260)
    m_attn = make_synthetic_model_weights(cfg_attn, seed=20261261)

    backend = _make_npu_backend(tmp_path, "percounter")
    try:
        # 6.1 & 6.2 on PyPTODecoderLayerRunner (composite=True)
        dr = PyPTODecoderLayerRunner(
            backend, cfg_attn, prefill_chunk_tokens=64, max_seq=160, use_layer_composite=True
        )
        try:
            dr.prepare(prefill=True, decode=True, max_seq=160)
            lw_attn = m_attn.layers[0]
            assert isinstance(lw_attn, AttnDecoderLayerWeights)
            res_attn = alloc_decoder_layer_weights(backend, lw_attn, cfg_attn)
            kv_shape = (160, cfg_attn.num_key_value_heads, cfg_attn.head_dim)
            k_init = torch.full(kv_shape, 0.5, dtype=torch.bfloat16)
            v_init = torch.full(kv_shape, -0.5, dtype=torch.bfloat16)
            k_buf = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state"), init_data=k_init)
            v_buf = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state"), init_data=v_init)
            try:
                x_65 = torch.randn((65, cfg_attn.hidden_size), dtype=torch.bfloat16) * 0.1
                r0 = backend.run_count
                with pytest.raises(UnsupportedShapeError):
                    dr.run_attn_layer_prefill(
                        x_65, res_attn, k_cache=k_buf, v_cache=v_buf, seq_pos=96
                    )
                assert backend.run_count == r0
                assert torch.equal(backend.copy_d2h(k_buf), k_init)
                assert torch.equal(backend.copy_d2h(v_buf), v_init)
            finally:
                for h in (k_buf, v_buf, *res_attn.all_handles()):
                    if h.is_valid:
                        backend.free_buffer(h)
        finally:
            dr.close()

        # 6.2: T=17 device BufferHandle on single-layer GDN
        dr_gdn = PyPTODecoderLayerRunner(
            backend, cfg_gdn, prefill_chunk_tokens=64, max_seq=160, use_layer_composite=True
        )
        try:
            dr_gdn.prepare(prefill=True, decode=True, max_seq=160)
            lw_gdn = m_gdn.layers[0]
            assert isinstance(lw_gdn, GdnDecoderLayerWeights)
            res_gdn = alloc_decoder_layer_weights(backend, lw_gdn, cfg_gdn)
            dr_gdn._gdn_executor.alloc_layer_state(0)
            slot = dr_gdn._gdn_executor._layer_states[0]
            x_17_host = (torch.randn((17, cfg_gdn.hidden_size), dtype=torch.float32) * 0.1).to(
                torch.bfloat16
            )
            x_17_dev = backend.alloc_buffer(
                BufferSpec((17, cfg_gdn.hidden_size), "bf16", "io"), init_data=x_17_host
            )
            try:
                out_17, _ = dr_gdn.run_gdn_layer_prefill(
                    x_17_dev, res_gdn, layer_idx=0, return_device_buffer=False
                )
                assert isinstance(out_17, torch.Tensor)
                assert slot.is_valid is True and slot.seq_pos == 17
                init_st = Qwen38RequestState.zeros(cfg_gdn, max_seq=160).gdn_state(0)
                gold_17, _ = gdn_decoder_layer_prefill(x_17_host, lw_gdn, cfg_gdn, init_st)
                m_17 = eval_tensor_metrics(
                    out_17, gold_17, rtol=2e-2, atol=2e-2, max_rel_l2=0.02, min_cos_sim=0.999
                )
                assert m_17["passed"] is True, m_17
            finally:
                for h in (x_17_dev, *res_gdn.all_handles()):
                    if h.is_valid:
                        backend.free_buffer(h)
        finally:
            dr_gdn.close()

        # 6.3: 1-layer Qwen3.8 runner (GDN-only & Attn-only) prefill + decode + reset vs golden
        for cfg_1l, model_1l in ((cfg_gdn, m_gdn), (cfg_attn, m_attn)):
            q1 = PyPTOQwen38Runner(backend, cfg_1l, max_seq=160, verify_live_hbm=False)
            try:
                q1.prepare()
                q1.load_weights(model_1l)
                for prompt in ([1, 2, 3, 4, 5], list(range(65))):
                    q1.reset()
                    logits_pre = q1.prefill(prompt)
                    init_model_state = Qwen38RequestState.zeros(cfg_1l, max_seq=160)
                    gold_pre, g_state = qwen3_8_forward_prefill(
                        prompt, model_1l, cfg_1l, init_model_state
                    )
                    m_pre = eval_tensor_metrics(
                        logits_pre, gold_pre, rtol=2e-2, atol=2e-2, max_rel_l2=0.02, min_cos_sim=0.999
                    )
                    assert m_pre["passed"] is True, m_pre
                    logits_dec = q1.decode_step(7)
                    gold_dec, _ = qwen3_8_forward_decode_step(7, model_1l, cfg_1l, g_state)
                    m_dec = eval_tensor_metrics(
                        logits_dec, gold_dec, rtol=2e-2, atol=2e-2, max_rel_l2=0.02, min_cos_sim=0.999
                    )
                    assert m_dec["passed"] is True, m_dec
            finally:
                q1.close()

        # 6.4: Same PyPTOBackend with rms_norm_eps=1e-6 vs 1e-2 compiles distinct programs & outputs
        c1 = PyPTOCompositeLayerExecutor(backend, cfg_attn, max_seq=160)
        c2 = PyPTOCompositeLayerExecutor(backend, cfg_attn_eps, max_seq=160)
        try:
            c1.prepare_decode(max_seq=160)
            c2.prepare_decode(max_seq=160)
            lw_a = m_attn.layers[0]
            assert isinstance(lw_a, AttnDecoderLayerWeights)
            kv_shape = (160, cfg_attn.num_key_value_heads, cfg_attn.head_dim)
            k1 = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
            v1 = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
            k2 = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
            v2 = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
            x_t = (torch.randn((1, cfg_attn.hidden_size), dtype=torch.float32) * 0.05).to(torch.bfloat16)
            try:
                out_1, _ = c1.run_attn_layer_decode_step(x_t, lw_a, k_cache=k1, v_cache=v1, seq_pos=0)
                out_2, _ = c2.run_attn_layer_decode_step(x_t, lw_a, k_cache=k2, v_cache=v2, seq_pos=0)
                assert isinstance(out_1, torch.Tensor) and isinstance(out_2, torch.Tensor)
                assert not torch.equal(out_1, out_2)
                g_state1 = Qwen38RequestState.zeros(cfg_attn, max_seq=160)
                g_state2 = Qwen38RequestState.zeros(cfg_attn_eps, max_seq=160)
                gold_1, _, _ = attn_decoder_layer_decode_step(
                    x_t, lw_a, cfg_attn, g_state1.k_caches[0], g_state1.v_caches[0], seq_pos=0
                )
                gold_2, _, _ = attn_decoder_layer_decode_step(
                    x_t, lw_a, cfg_attn_eps, g_state2.k_caches[0], g_state2.v_caches[0], seq_pos=0
                )
                assert eval_tensor_metrics(out_1, gold_1, rtol=2e-2, atol=2e-2, max_rel_l2=0.02, min_cos_sim=0.999)["passed"]
                assert eval_tensor_metrics(out_2, gold_2, rtol=2e-2, atol=2e-2, max_rel_l2=0.02, min_cos_sim=0.999)["passed"]
            finally:
                for h in (k1, v1, k2, v2):
                    if h.is_valid:
                        backend.free_buffer(h)
        finally:
            c1.close()
            c2.close()
    finally:
        backend.close()
