"""Tier 5: White-box adversarial hardening tests for P2 runner, checkpoint, HTTP 206, and contracts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
from typing import Any
import urllib.error
import urllib.request

import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import (
    ResidentModelWeights,
    StreamingSafetensorsLoader,
    load_cached_layer0_gdn_weights,
)
from ail.backends.pypto.p2_contracts import (
    MAX_REGISTERED_CALLABLE_IDS,
    P21_FULL_64L_DUAL_REF_CONTRACT,
)
from ail.contracts.backend import BackendTarget, BufferSpec, ProgramSpec
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    InvalidBufferHandleError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, make_test_full_config
from ail.models.qwen3_8_gdn.full_golden import (
    eval_logits_metrics,
    eval_tensor_metrics,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
    qwen3_8_forward_decode_step,
    qwen3_8_forward_prefill,
)
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ, MIN_P2_MAX_SEQ
from ail.models.qwen3_8_gdn.full_weights import (
    _default_http_get,
    fetch_hf_group_range_slice,
    inspect_hf_group_range_plan,
    make_synthetic_full_attn_weights,
    make_synthetic_model_weights,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.tokenizer import ENDOFTEXT_TOKEN_ID, IM_END_TOKEN_ID, Qwen38Tokenizer
from ail.models.qwen3_8_gdn.weights import QWEN3_8_27B_BF16_REPO

from .conftest import (
    assert_p2_64l_dual_logits_close,
    assert_p2_logits_close,
    build_in_memory_safetensors_shard,
    build_synthetic_tokenizer,
    make_mock_hf_http_get,
    require_p2_symbol,
    stream_cpu_golden_requests,
    to_torch_tensor,
)


@dataclass
class _CpuFakeTensor:
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    tensor: torch.Tensor


class _CpuFakeParamInfo:
    def __init__(
        self, name: str, direction: str, shape: tuple[int, ...] | None, dtype: str
    ) -> None:
        self.name = name
        self.direction = direction
        self.shape = shape
        self.dtype = dtype


class _CpuFakeCompiled:
    def __init__(
        self,
        program_id: str,
        output_dir: str,
        param_infos: tuple[_CpuFakeParamInfo, ...],
    ) -> None:
        self.program_id = program_id
        self.output_dir = output_dir
        self.platform = "a5"
        self.runtime_name = "tensormap_and_ringbuffer"
        self.chip_callable = object()
        self._param_infos = param_infos

    def _get_metadata(
        self,
    ) -> tuple[tuple[_CpuFakeParamInfo, ...], tuple[int, ...], tuple[object, ...]]:
        out_idx = tuple(i for i, p in enumerate(self._param_infos) if p.direction == "Out")
        return self._param_infos, out_idx, ()


class _CpuFakeReg:
    def __init__(self, worker: _FakeContractWorker, compiled: _CpuFakeCompiled) -> None:
        self._worker = worker
        self._compiled = compiled
        self.closed = False

    def unregister(self) -> None:
        self.closed = True

    def _mark_closed(self) -> None:
        self.closed = True

    def __call__(self, *args: object) -> object:
        return self._worker.run(self._compiled, *args)


class _FakeContractWorker:
    def __init__(self, _target: BackendTarget, _runtime_name: str) -> None:
        self.aicpu_dlopen_count = 0
        self.host_dlopen_count = 0
        self._ptr_seq = 0x10000
        self._live: dict[int, _CpuFakeTensor] = {}
        self.run_log: list[str] = []
        self.lm_head_argmax_queue: list[int] = []

    def alloc_tensor(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        init: torch.Tensor | None = None,
        exportable: bool = False,
    ) -> _CpuFakeTensor:
        del exportable
        t = init.clone().contiguous() if init is not None else torch.zeros(shape, dtype=dtype)
        ptr = self._ptr_seq
        self._ptr_seq += 0x1000
        dt = _CpuFakeTensor(ptr, tuple(shape), dtype, int(t.numel() * t.element_size()), t)
        self._live[ptr] = dt
        return dt

    def free_tensor(self, dt: _CpuFakeTensor) -> None:
        self._live.pop(dt.data_ptr, None)

    def copy_to(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        import ctypes

        dst = self._live[dst_ptr].tensor
        raw = (ctypes.c_ubyte * nbytes).from_address(src_ptr)
        src_bytes = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        dst.view(torch.uint8).reshape(-1)[:nbytes].copy_(src_bytes)

    def copy_from(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        import ctypes

        src = self._live[src_ptr].tensor.contiguous().view(torch.uint8).reshape(-1)
        ctypes.memmove(dst_ptr, src.data_ptr(), nbytes)

    def register(self, compiled: _CpuFakeCompiled) -> _CpuFakeReg:
        self.aicpu_dlopen_count += 1
        return _CpuFakeReg(self, compiled)

    def run(self, compiled: _CpuFakeCompiled, *args: object) -> None:
        self.run_log.append(compiled.program_id)
        if compiled.program_id.startswith("p2_lm_head_t1") and self.lm_head_argmax_queue:
            target_tok = self.lm_head_argmax_queue.pop(0)
            out_arg = args[-1]
            if isinstance(out_arg, _CpuFakeTensor):
                out_arg.tensor.zero_()
                out_arg.tensor[:, target_tok] = 10.0

    def close(self) -> None:
        self._live.clear()


def _make_cpu_fake_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PyPTOBackend:
    target = BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0)
    backend = PyPTOBackend(
        target=target,
        compile_root=tmp_path / "build",
        worker_factory=_FakeContractWorker,
        save_kernels=False,
    )

    def fake_compile(
        spec: ProgramSpec,
        callable_fn: object,
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> object:
        del callable_fn, kwargs
        infos: list[_CpuFakeParamInfo] = []
        is_qkn = spec.kernel_name.startswith("attn_qk_norm_rope_kv_")
        is_conv = spec.kernel_name == "gdn_prefill_conv_norm_gate"
        is_delta = spec.kernel_name == "gdn_delta_rule_prefill"
        is_gdn_dec = spec.kernel_name == "gdn_decode_step_kernel"
        is_layer_cng = spec.kernel_name == "gdn_layer_prefill_conv_norm_gate"
        is_layer_df = spec.kernel_name == "gdn_layer_prefill_delta_ffn"
        is_two_inout_one_out = (
            spec.kernel_name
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
            or spec.kernel_name.startswith("attn_composite_")
        )
        tensor_indices = [
            i for i, a in enumerate(sample_args) if hasattr(a, "shape") and hasattr(a, "dtype")
        ]
        for idx, arg in enumerate(sample_args):
            if hasattr(arg, "shape") and hasattr(arg, "dtype"):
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
                elif is_delta:
                    if idx == 9:
                        direction = "InOut"
                    elif idx == 10:
                        direction = "Out"
                    else:
                        direction = "In"
                elif is_gdn_dec:
                    if idx in (6, 7):
                        direction = "InOut"
                    elif idx == 8:
                        direction = "Out"
                    else:
                        direction = "In"
                else:
                    direction = "Out" if idx == len(sample_args) - 1 else "In"
                dtype_str = str(arg.dtype).replace("torch.", "")
                shp = tuple(arg.shape)
                if spec.program_id.startswith(
                    (
                        "p2_residual_add",
                        "p2_ffn_swiglu",
                        "p2_embed_tokens",
                        "p2_vt_embed_tokens",
                        "p2_lm_head_t1",
                        "p2_lm_head_batch",
                    )
                ):
                    shp = (-1, *shp[1:])
                infos.append(_CpuFakeParamInfo(f"arg_{idx}", direction, shp, dtype_str))
            elif isinstance(arg, int):
                infos.append(_CpuFakeParamInfo(f"arg_{idx}", "In", None, "int32"))
        comp_dir = str(tmp_path / spec.program_id)
        compiled = _CpuFakeCompiled(spec.program_id, comp_dir, tuple(infos))
        from ail.backends.pypto.handles import PyPTOCompiledProgramHandle, _ProgramRecord

        out_indices = tuple(i for i, p in enumerate(infos) if p.direction == "Out")
        handle = PyPTOCompiledProgramHandle(
            program_id=spec.program_id,
            compile_dir=comp_dir,
            execution_path="a5/tensormap_and_ringbuffer",
            _owner_id=backend._backend_id,
            _is_registered_fn=backend._is_program_registered,
        )
        backend._programs[spec.program_id] = _ProgramRecord(
            handle=handle,
            spec=spec,
            compiled_program=compiled,
            param_infos=compiled._param_infos,
            output_indices=out_indices,
        )
        return handle

    monkeypatch.setattr(backend, "compile", fake_compile)
    return backend


def _make_small_cfg(*, layers: int = 4) -> Any:
    from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_LAYER_TYPES

    ltypes = (
        QWEN3_8_27B_LAYER_TYPES
        if layers == 64
        else ("linear_attention", "linear_attention", "linear_attention", "full_attention")
    )
    return make_test_full_config(
        hidden_size=256,
        intermediate_size=512,
        layer_types=ltypes,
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


def _write_raw_safetensors(
    path: Path,
    header_obj: dict[str, Any],
    payload: bytes,
    *,
    header_len_override: int | None = None,
) -> None:
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad_len = (-len(header_bytes)) % 8
    header_bytes += b" " * pad_len
    hdr_len = len(header_bytes) if header_len_override is None else header_len_override
    path.write_bytes(struct.pack("<Q", hdr_len) + header_bytes + payload)


# ---------------------------------------------------------------------------
# Tier 5 Adversarial Tests (test_t5_01 .. test_t5_12)
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m4
def test_t5_01_runner_generate_zero_negative_and_post_close_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "PyPTOQwen38Runner")
    cfg = _make_small_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=501)
    backend = _make_cpu_fake_backend(monkeypatch, tmp_path)
    runner = runner_cls(backend, cfg, max_seq=160)
    try:
        runner.prepare()
        runner.load_weights(model_w)
        assert runner.default_state is not None
        pos_before = runner.default_state.seq_pos

        assert runner.generate([1, 2, 3], max_new_tokens=0) == []
        assert runner.default_state.seq_pos == pos_before

        with pytest.raises(ValueError, match="non-negative int"):
            runner.generate([1, 2], max_new_tokens=-1)
        with pytest.raises(ValueError, match="non-negative int"):
            runner.generate([1, 2], max_new_tokens=True)

        runner.close()
        runner.close()  # idempotent

        with pytest.raises(BackendError, match="closed"):
            runner.generate([1, 2], max_new_tokens=0)
        with pytest.raises(BackendError, match="closed"):
            runner.check_hbm_preflight()
        with pytest.raises(BackendError, match="closed"):
            runner.prefill([1, 2])
        with pytest.raises(BackendError, match="closed"):
            runner.decode_step(1)
        with pytest.raises(BackendError, match="closed"):
            runner.reset()
        with pytest.raises(BackendError, match="closed"):
            runner.snapshot_state()
        with pytest.raises(BackendError, match="closed"):
            runner.profile_summary()
        with pytest.raises(BackendError, match="closed"):
            runner.alloc_state()
        with pytest.raises(BackendError, match="closed"):
            runner.prepare()
        with pytest.raises(BackendError, match="closed"):
            runner.load_weights(model_w)
    finally:
        runner.close()
        backend.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m4
def test_t5_02_runner_close_on_poisoned_backend_closes_subrunners(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "PyPTOQwen38Runner")
    cfg = _make_small_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=502)
    backend = _make_cpu_fake_backend(monkeypatch, tmp_path)
    runner = runner_cls(backend, cfg, max_seq=160)
    try:
        runner.prepare()
        runner.load_weights(model_w)
        backend._poison(RuntimeError("injected device fault"))

        runner.close()
        runner.close()  # idempotent

        assert runner._closed is True
        assert runner._token_io._closed is True
        assert runner._decoder_runner._closed is True

        with pytest.raises((BackendError, DevicePoisonedError)):
            runner.prefill([1, 2])
        with pytest.raises((BackendError, DevicePoisonedError)):
            runner._token_io.prepare()
        with pytest.raises((BackendError, DevicePoisonedError)):
            runner._decoder_runner.prepare_decode()
    finally:
        backend.close()
        assert backend.stats()["active_buffers"] == 0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m4
def test_t5_03_runner_failed_reload_preserves_weights_and_validates_resident(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "PyPTOQwen38Runner")
    live_hbm_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "LiveHbmInfo")
    cfg = _make_small_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=503)
    model_w2 = make_synthetic_model_weights(cfg, seed=504)
    backend = _make_cpu_fake_backend(monkeypatch, tmp_path)

    allow_hbm = True

    def _hbm_fn(phys_id: int) -> Any:
        free_b = 120 * (1024 ** 3) if allow_hbm else 1 * (1024 ** 2)
        return live_hbm_cls(
            physical_device_id=phys_id,
            device_model="Ascend950PR",
            health="OK",
            total_bytes=128 * (1024 ** 3),
            used_bytes=128 * (1024 ** 3) - free_b,
            free_bytes=free_b,
            occupancy="free",
            process_count=0,
            process_memory_bytes=0,
        )

    runner = runner_cls(backend, cfg, max_seq=160, hbm_query_fn=_hbm_fn)
    try:
        runner.prepare()
        loaded = runner.load_weights(model_w)
        assert runner.weights is loaded
        buf_count_before = backend.stats()["active_buffers"]

        with pytest.raises(FileNotFoundError):
            runner.load_weights(tmp_path / "does_not_exist")
        assert runner.weights is loaded
        assert backend.stats()["active_buffers"] == buf_count_before

        with pytest.raises(TypeError):
            runner.load_weights(12345)  # type: ignore[arg-type]
        assert runner.weights is loaded

        allow_hbm = False
        with pytest.raises(BackendError, match="Insufficient live HBM"):
            runner.load_weights(model_w2)
        assert runner.weights is loaded
        assert backend.stats()["active_buffers"] == buf_count_before

        # Previous resident weights remain intact and functional.
        out = runner.prefill([1, 2, 3])
        assert tuple(out.shape) == (1, cfg.vocab_size)

        # ResidentModelWeights with freed BufferHandle rejected upfront.
        freed_h = backend.alloc_buffer(BufferSpec((cfg.vocab_size, cfg.hidden_size), "bf16", "weight"))
        backend.free_buffer(freed_h)
        bad_resident = ResidentModelWeights(
            embed_tokens=freed_h,
            layers=loaded.layers,
            final_norm=loaded.final_norm,
            lm_head=loaded.lm_head,
            total_bytes=loaded.total_bytes,
            tensor_count=loaded.tensor_count,
            load_seconds=0.0,
        )
        with pytest.raises(InvalidBufferHandleError):
            runner.load_weights(bad_resident)
        assert runner.weights is loaded

        # R2-1a: Self-aliasing reload preserves weights, ownership, and live execution.
        reloaded_same = runner.load_weights(loaded)
        assert reloaded_same is loaded
        assert runner.weights is loaded
        assert runner._owns_weights is True
        assert backend.stats()["active_buffers"] == buf_count_before
        assert loaded.embed_tokens.is_valid
        out_same = runner.prefill([1, 2, 3])
        assert tuple(out_same.shape) == (1, cfg.vocab_size)

        # R2-1b/c: Foreign-backend ResidentModelWeights rejected upfront in load_weights(),
        # and partial-shared reload only frees unshared old handles.
        backend2 = _make_cpu_fake_backend(monkeypatch, tmp_path / "b2")
        runner2 = runner_cls(backend2, cfg, max_seq=160)
        try:
            runner2.prepare()
            with pytest.raises(InvalidBufferHandleError, match="another backend"):
                runner2.load_weights(loaded)
            assert runner2.weights is None

            rw2 = runner2.load_weights(model_w2)
            foreign_layer_bundle = ResidentModelWeights(
                embed_tokens=rw2.embed_tokens,
                layers=loaded.layers,
                final_norm=rw2.final_norm,
                lm_head=rw2.lm_head,
                total_bytes=rw2.total_bytes,
                tensor_count=rw2.tensor_count,
                load_seconds=0.0,
            )
            with pytest.raises(InvalidBufferHandleError, match="another backend"):
                runner2.load_weights(foreign_layer_bundle)
            assert runner2.weights is rw2

            alt_embed = backend2.alloc_buffer(
                BufferSpec((cfg.vocab_size, cfg.hidden_size), "bf16", "weight")
            )
            partial_shared = ResidentModelWeights(
                embed_tokens=alt_embed,
                layers=rw2.layers,
                final_norm=rw2.final_norm,
                lm_head=rw2.lm_head,
                total_bytes=rw2.total_bytes,
                tensor_count=rw2.tensor_count,
                load_seconds=0.0,
            )
            runner2.load_weights(partial_shared)
            assert runner2.weights is partial_shared
            assert not rw2.embed_tokens.is_valid
            assert partial_shared.embed_tokens.is_valid
            assert partial_shared.final_norm.is_valid
            assert all(h.is_valid for h in partial_shared.layers[0].all_handles())
            out_partial = runner2.prefill([1, 2])
            assert tuple(out_partial.shape) == (1, cfg.vocab_size)
        finally:
            runner2.close()
            backend2.close()
    finally:
        runner.close()
        assert all(not h.is_valid for h in loaded.all_handles())
        backend.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m3
@pytest.mark.p2_m4
def test_t5_04_callable_cap_64_enforced_across_distinct_max_seq_and_close_share(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "PyPTOQwen38Runner")
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    cfg = _make_small_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=505)

    backend = _make_cpu_fake_backend(monkeypatch, tmp_path / "b1")
    runner = runner_cls(
        backend,
        cfg,
        max_seq=160,
        use_layer_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    )
    try:
        runner.prepare()
        runner.load_weights(model_w)
        hit_cap_error = False
        for ms in range(160, 400, 10):
            try:
                st = runner.alloc_state(max_seq=ms)
                try:
                    runner.prefill([1, 2], state=st)
                finally:
                    runner.free_state(st)
            except CompilationError:
                hit_cap_error = True
                assert runner.registered_callable_count() < MAX_REGISTERED_CALLABLE_IDS
                break
            assert runner.registered_callable_count() < MAX_REGISTERED_CALLABLE_IDS
        assert hit_cap_error is True
    finally:
        runner.close()
        backend.close()

    # Selective prepare(prefill=True, decode=False) + close() preserves shared o_proj registration.
    backend2 = _make_cpu_fake_backend(monkeypatch, tmp_path / "b2")
    dr = dec_runner_cls(
        backend2,
        cfg,
        max_seq=160,
        use_gdn_composite=False,
        use_layer_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    )
    try:
        dr.prepare(prefill=True, decode=False)
        out_p = dr.gdn_executor.out_proj_program("prefill")
        assert out_p.is_registered is True
        assert dr._attn_runner is not None
        assert dr._attn_runner.block._external_o_proj_decode is None
        assert not dr._attn_runner.block.has_any_decode_programs()

        dr.close()
        assert out_p.is_registered is True
    finally:
        dr.close()
        backend2.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m2
def test_t5_05_mlp_norm_chunk1_host_multitoken_rmsnorm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mlp_norm_cls = require_p2_symbol("ail.backends.pypto.mlp_norm", "PyPTOMlpNormRunner")
    cfg = _make_small_cfg(layers=4)
    backend = _make_cpu_fake_backend(monkeypatch, tmp_path)
    runner = mlp_norm_cls(backend, cfg, prefill_chunk_tokens=1)
    try:
        x = torch.zeros((5, cfg.hidden_size), dtype=torch.bfloat16)
        w = torch.zeros((cfg.hidden_size,), dtype=torch.bfloat16)
        out, res = runner.rmsnorm_zero_centered(x, w)
        assert tuple(out.shape) == (5, cfg.hidden_size)
        assert res.copy_bytes_h2d > 0
    finally:
        runner.close()
        backend.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m3
def test_t5_06_decoder_layer_max_seq_contract_and_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dec_runner_cls = require_p2_symbol("ail.backends.pypto.decoder_layer", "PyPTODecoderLayerRunner")
    cfg = _make_small_cfg(layers=4)
    backend = _make_cpu_fake_backend(monkeypatch, tmp_path)
    dr = dec_runner_cls(backend, cfg, max_seq=160)
    try:
        with pytest.raises(ValueError, match=str(MIN_P2_MAX_SEQ)):
            dr.alloc_model_state(cfg.layer_types, max_seq=64)

        st = dr.alloc_model_state(cfg.layer_types, max_seq=160)
        try:
            snap = dr.snapshot_model_state(st)
            assert snap.spec.max_seq == 160
        finally:
            dr.free_model_state(st)

        # 1D and 0D k_cache must raise UnsupportedShapeError cleanly without buffer leaks.
        from ail.models.qwen3_8_gdn.full_weights import AttnDecoderLayerWeights, DecoderLayerNormWeights, MlpLayerWeights

        attn_lw = AttnDecoderLayerWeights(
            norms=DecoderLayerNormWeights(
                input_layernorm=torch.zeros((cfg.hidden_size,), dtype=torch.bfloat16),
                post_attention_layernorm=torch.zeros((cfg.hidden_size,), dtype=torch.bfloat16),
            ),
            self_attn=make_synthetic_full_attn_weights(cfg, seed=506),
            mlp=MlpLayerWeights(
                gate_proj=torch.zeros((cfg.intermediate_size, cfg.hidden_size), dtype=torch.bfloat16),
                up_proj=torch.zeros((cfg.intermediate_size, cfg.hidden_size), dtype=torch.bfloat16),
                down_proj=torch.zeros((cfg.hidden_size, cfg.intermediate_size), dtype=torch.bfloat16),
            ),
        )
        x = torch.zeros((2, cfg.hidden_size), dtype=torch.bfloat16)
        for bad_kv in (
            torch.zeros((160,), dtype=torch.bfloat16),
            torch.zeros((), dtype=torch.bfloat16),
        ):
            buf_before = backend.stats()["active_buffers"]
            with pytest.raises(UnsupportedShapeError):
                dr.run_attn_layer_prefill(x, attn_lw, bad_kv, bad_kv)
            assert backend.stats()["active_buffers"] == buf_before

        bad_1d_h = backend.alloc_buffer(BufferSpec((160,), "bf16", "state"))
        try:
            buf_before = backend.stats()["active_buffers"]
            with pytest.raises(UnsupportedShapeError):
                dr.run_attn_layer_decode_step(
                    torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16),
                    attn_lw,
                    bad_1d_h,
                    bad_1d_h,
                    seq_pos=0,
                )
            assert backend.stats()["active_buffers"] == buf_before
        finally:
            backend.free_buffer(bad_1d_h)
    finally:
        dr.close()
        backend.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m4
def test_t5_07_runner_return_all_logits_and_multiturn_prefill_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "PyPTOQwen38Runner")
    cfg = _make_small_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=507)
    backend = _make_cpu_fake_backend(monkeypatch, tmp_path)
    runner = runner_cls(backend, cfg, max_seq=160)
    try:
        runner.prepare()
        assert runner.registered_callable_count() == 10
        runner.load_weights(model_w)

        for t in (1, 17, 64, 65):
            runner.reset()
            logits = runner.prefill([i % cfg.vocab_size for i in range(t)], return_all_logits=True)
            assert isinstance(logits, torch.Tensor)
            assert tuple(logits.shape) == (t, cfg.vocab_size)
            expected_cids = 10 if t < 16 else 11
            assert runner.registered_callable_count() == expected_cids
            assert runner.registered_callable_count() < MAX_REGISTERED_CALLABLE_IDS

        runner.reset()
        assert runner.default_state is not None
        runner.prefill([1, 2, 3, 4, 5])
        assert runner.default_state.seq_pos == 5
        runner.prefill([(10 + i) % cfg.vocab_size for i in range(65)])
        assert runner.default_state.seq_pos == 70
        runner.decode_step(7)
        assert runner.default_state.seq_pos == 71
    finally:
        runner.close()
        backend.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m4
def test_t5_08_runner_generate_eos_248044_vs_248046_stop_and_overflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "PyPTOQwen38Runner")
    cfg = make_test_full_config(
        hidden_size=256,
        intermediate_size=512,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=248320,
        linear_num_key_heads=4,
        linear_num_value_heads=16,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        chunk_size=64,
    )
    # Build lightweight fake backend; avoid allocating 248320*256*2 bytes twice via ResidentModelWeights
    backend = _make_cpu_fake_backend(monkeypatch, tmp_path)
    runner = runner_cls(backend, cfg, max_seq=160)
    worker = backend._worker
    assert isinstance(worker, _FakeContractWorker)
    try:
        runner.prepare()
        # Allocate minimal ResidentModelWeights handles on fake backend
        embed_h = backend.alloc_buffer(BufferSpec((cfg.vocab_size, cfg.hidden_size), "bf16", "weight"))
        norm_h = backend.alloc_buffer(BufferSpec((cfg.hidden_size,), "bf16", "weight"))
        lm_h = backend.alloc_buffer(BufferSpec((cfg.vocab_size, cfg.hidden_size), "bf16", "weight"))
        from ail.backends.pypto.attn_runner import AttnWeightHandles
        from ail.backends.pypto.checkpoint import (
            ResidentAttnLayerWeights,
            ResidentDecoderNormWeights,
            ResidentGdnLayerWeights,
        )
        from ail.backends.pypto.gdn_runner import ResidentGdnWeights
        from ail.backends.pypto.mlp_norm import ResidentMlpWeights

        layers = []
        for ltype in cfg.layer_types:
            norms = ResidentDecoderNormWeights(
                input_layernorm=backend.alloc_buffer(BufferSpec((cfg.hidden_size,), "bf16", "weight")),
                post_attention_layernorm=backend.alloc_buffer(BufferSpec((cfg.hidden_size,), "bf16", "weight")),
            )
            mlp = ResidentMlpWeights(
                gate_proj=backend.alloc_buffer(BufferSpec((cfg.intermediate_size, cfg.hidden_size), "bf16", "weight")),
                up_proj=backend.alloc_buffer(BufferSpec((cfg.intermediate_size, cfg.hidden_size), "bf16", "weight")),
                down_proj=backend.alloc_buffer(BufferSpec((cfg.hidden_size, cfg.intermediate_size), "bf16", "weight")),
            )
            if ltype == "linear_attention":
                g = cfg.gdn_config
                gdn = ResidentGdnWeights(
                    in_proj_qkv=backend.alloc_buffer(BufferSpec((g.qkv_width, g.hidden_size), "bf16", "weight")),
                    in_proj_z=backend.alloc_buffer(BufferSpec((g.value_width, g.hidden_size), "bf16", "weight")),
                    in_proj_a=backend.alloc_buffer(BufferSpec((g.linear_num_value_heads, g.hidden_size), "bf16", "weight")),
                    in_proj_b=backend.alloc_buffer(BufferSpec((g.linear_num_value_heads, g.hidden_size), "bf16", "weight")),
                    conv1d_weight=backend.alloc_buffer(BufferSpec((g.qkv_width, 1, g.linear_conv_kernel_dim), "bf16", "weight")),
                    a_log=backend.alloc_buffer(BufferSpec((g.linear_num_value_heads,), "bf16", "weight")),
                    dt_bias=backend.alloc_buffer(BufferSpec((g.linear_num_value_heads,), "bf16", "weight")),
                    norm_weight=backend.alloc_buffer(BufferSpec((g.linear_value_head_dim,), "bf16", "weight")),
                    out_proj=backend.alloc_buffer(BufferSpec((g.hidden_size, g.value_width), "bf16", "weight")),
                )
                layers.append(ResidentGdnLayerWeights(norms=norms, linear_attn=gdn, mlp=mlp))
            else:
                attn = AttnWeightHandles(
                    q_proj=backend.alloc_buffer(BufferSpec((cfg.q_gate_width, cfg.hidden_size), "bf16", "weight")),
                    k_proj=backend.alloc_buffer(BufferSpec((cfg.kv_width, cfg.hidden_size), "bf16", "weight")),
                    v_proj=backend.alloc_buffer(BufferSpec((cfg.kv_width, cfg.hidden_size), "bf16", "weight")),
                    o_proj=backend.alloc_buffer(BufferSpec((cfg.hidden_size, cfg.q_width), "bf16", "weight")),
                    q_norm=backend.alloc_buffer(BufferSpec((cfg.head_dim,), "bf16", "weight")),
                    k_norm=backend.alloc_buffer(BufferSpec((cfg.head_dim,), "bf16", "weight")),
                )
                layers.append(ResidentAttnLayerWeights(norms=norms, self_attn=attn, mlp=mlp))
        res_w = ResidentModelWeights(
            embed_tokens=embed_h,
            layers=tuple(layers),
            final_norm=norm_h,
            lm_head=lm_h,
            total_bytes=1,
            tensor_count=1,
            load_seconds=0.0,
        )
        runner.load_weights(res_w)

        # 1. Stop immediately on ENDOFTEXT_TOKEN_ID (248044)
        worker.lm_head_argmax_queue = [11, ENDOFTEXT_TOKEN_ID, 22]
        out1 = runner.generate([1, 2], max_new_tokens=5, eos_token_ids=(ENDOFTEXT_TOKEN_ID,))
        assert out1 == [11, ENDOFTEXT_TOKEN_ID]

        # 2. Stop immediately on IM_END_TOKEN_ID (248046)
        runner.reset()
        worker.lm_head_argmax_queue = [IM_END_TOKEN_ID, 33]
        out2 = runner.generate([1, 2], max_new_tokens=5, eos_token_ids=(IM_END_TOKEN_ID,))
        assert out2 == [IM_END_TOKEN_ID]

        # 3. Continue past EOS when eos_token_ids=()
        runner.reset()
        worker.lm_head_argmax_queue = [IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID, 44, 55]
        out3 = runner.generate([1, 2], max_new_tokens=4, eos_token_ids=())
        assert out3 == [IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID, 44, 55]

        # 4. Mid-generation capacity overflow poisons state; reset recovers
        runner.reset()
        worker.lm_head_argmax_queue = [10, 20, 30, 40, 50]
        with pytest.raises(ValueError, match="capacity overflow"):
            runner.generate([1] * 158, max_new_tokens=5, eos_token_ids=())
        assert runner.default_state is not None
        assert runner.default_state.is_valid is False
        runner.reset()
        assert runner.default_state.is_valid is True
        assert runner.default_state.seq_pos == 0
    finally:
        runner.close()
        backend.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
@pytest.mark.p2_m3
def test_t5_09_safetensors_corrupt_header_offsets_dtype_and_rollback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_small_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=509)

    # (a) Truncated header / header_len > file_size / invalid UTF-8
    bad_hdr = tmp_path / "bad_hdr"
    bad_hdr.mkdir()
    (bad_hdr / "s.safetensors").write_bytes(struct.pack("<Q", 9999) + b"{}")
    with pytest.raises(ValueError, match="header_len"):
        StreamingSafetensorsLoader(bad_hdr, cfg, expected_revision=None)._ensure_indexed()

    bad_utf8 = tmp_path / "bad_utf8"
    bad_utf8.mkdir()
    (bad_utf8 / "s.safetensors").write_bytes(struct.pack("<Q", 8) + b"\xff\xfe\xfd\xfc    ")
    with pytest.raises(UnicodeDecodeError):
        StreamingSafetensorsLoader(bad_utf8, cfg, expected_revision=None)._ensure_indexed()

    # (b) Mismatched data_offsets ([0, 100] for [2, 2] BF16)
    bad_off = tmp_path / "bad_off"
    bad_off.mkdir()
    _write_raw_safetensors(
        bad_off / "s.safetensors",
        {"model.language_model.norm.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 100]}},
        b"\x00" * 128,
    )
    with pytest.raises(ValueError, match="data_offsets"):
        StreamingSafetensorsLoader(bad_off, cfg, expected_revision=None).load_tensor("model.language_model.norm.weight")

    # (c) Zero-byte tensor ([0], [100, 100])
    zero_byte = tmp_path / "zero_byte"
    zero_byte.mkdir()
    _write_raw_safetensors(
        zero_byte / "s.safetensors",
        {"model.language_model.norm.weight": {"dtype": "BF16", "shape": [0], "data_offsets": [100, 100]}},
        b"\x00" * 128,
    )
    with pytest.raises(ValueError):
        StreamingSafetensorsLoader(zero_byte, cfg, expected_revision=None).load_tensor("model.language_model.norm.weight")

    # (d) Negative shape [-1, 4]
    neg_shp = tmp_path / "neg_shp"
    neg_shp.mkdir()
    _write_raw_safetensors(
        neg_shp / "s.safetensors",
        {"model.language_model.norm.weight": {"dtype": "BF16", "shape": [-1, 4], "data_offsets": [0, 32]}},
        b"\x00" * 64,
    )
    with pytest.raises(ValueError, match="shape"):
        StreamingSafetensorsLoader(neg_shp, cfg, expected_revision=None).load_tensor("model.language_model.norm.weight")

    # (e) Wrong dtype (F32)
    wrong_dt = tmp_path / "wrong_dt"
    wrong_dt.mkdir()
    blob_f32, _, _ = build_in_memory_safetensors_shard(
        {"model.language_model.norm.weight": torch.zeros((cfg.hidden_size,), dtype=torch.float32)}
    )
    (wrong_dt / "s.safetensors").write_bytes(blob_f32)
    with pytest.raises(ValueError, match="BF16"):
        StreamingSafetensorsLoader(wrong_dt, cfg, expected_revision=None).load_tensor("model.language_model.norm.weight")

    # (f) Missing shard referenced by model.safetensors.index.json
    miss_sh = tmp_path / "miss_sh"
    miss_sh.mkdir()
    (miss_sh / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.language_model.norm.weight": "missing-shard.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing-shard"):
        StreamingSafetensorsLoader(miss_sh, cfg, expected_revision=None)._ensure_indexed()

    # (g) expected_revision=None with linear_attn_layer0.pt carrying custom manifest revision
    pt_dir = tmp_path / "pt_l0"
    pt_dir.mkdir()
    lw0 = model_w.layers[0]
    p0 = "model.language_model.layers.0."
    gdn_pt = pt_dir / "linear_attn_layer0.pt"
    torch.save(lw0.linear_attn.as_dict(), gdn_pt)
    gdn_sha = hashlib.sha256(gdn_pt.read_bytes()).hexdigest()
    (pt_dir / "linear_attn_layer0.manifest.json").write_text(
        json.dumps(
            {
                "repo": QWEN3_8_27B_BF16_REPO,
                "revision": "custom-test-rev",
                "layer": 0,
                "mixer": "linear_attn",
                "outputSha256": gdn_sha,
                "totalTensorBytes": sum(t.numel() * t.element_size() for t in lw0.linear_attn.as_dict().values()),
                "tensors": [
                    {
                        "name": k,
                        "shape": list(v.shape),
                        "dtype": str(v.dtype),
                        "bytes": v.numel() * v.element_size(),
                    }
                    for k, v in sorted(lw0.linear_attn.as_dict().items())
                ],
            }
        ),
        encoding="utf-8",
    )
    torch.save(
        {
            p0 + "input_layernorm.weight": lw0.norms.input_layernorm,
            p0 + "post_attention_layernorm.weight": lw0.norms.post_attention_layernorm,
            **{p0 + "mlp." + k: v for k, v in lw0.mlp.as_dict().items()},
        },
        pt_dir / "layer0_norms.pt",
    )
    loaded_l0 = StreamingSafetensorsLoader(
        pt_dir, cfg, expected_revision=None, verify_cached_sha256=False
    ).load_decoder_layer_weights(0)
    assert torch.equal(loaded_l0.linear_attn.in_proj_qkv, lw0.linear_attn.in_proj_qkv)
    loaded_direct = load_cached_layer0_gdn_weights(
        gdn_pt, pt_dir / "linear_attn_layer0.manifest.json", cfg=cfg, expected_revision=None
    )
    assert torch.equal(loaded_direct.in_proj_qkv, lw0.linear_attn.in_proj_qkv)

    # Mid-load rollback on corrupt/incomplete safetensors dir: zero leaked buffers!
    rollback_dir = tmp_path / "rollback_st"
    rollback_dir.mkdir()
    s1_blob, _, _ = build_in_memory_safetensors_shard(
        {"model.language_model.embed_tokens.weight": model_w.embed_tokens}
    )
    (rollback_dir / "s1.safetensors").write_bytes(s1_blob)
    backend = _make_cpu_fake_backend(monkeypatch, tmp_path / "bk_rb")
    try:
        loader_rb = StreamingSafetensorsLoader(rollback_dir, cfg, expected_revision=None)
        with pytest.raises((FileNotFoundError, ValueError)):
            loader_rb.stream_model_to_device(backend, validate_full_inventory=False)
        assert backend.stats()["active_buffers"] == 0
    finally:
        backend.close()


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
def test_t5_10_http206_edge_failures_and_tmp_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prefix = "model.language_model.layers.3.self_attn."
    shard = "shard-1.safetensors"
    index_bytes = json.dumps({"weight_map": {prefix + "q_norm.weight": shard}}).encode("utf-8")

    # 1. inspect_hf_group_range_plan rejects header_len == 0 cleanly
    def _zero_hdr_http(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        if url.endswith("model.safetensors.index.json"):
            return index_bytes
        if byte_range == (0, 7):
            return struct.pack("<Q", 0)
        raise AssertionError(f"Unexpected range request after zero header_len: {byte_range}")

    with pytest.raises(ValueError, match="header_len"):
        inspect_hf_group_range_plan(group="self_attn", layer=3, http_get=_zero_hdr_http)

    # 2. _default_http_get rejects HTTP 200, 404, overlong payload, and malformed Content-Range
    class _Resp:
        def __init__(self, status: int, headers: dict[str, str], payload: bytes) -> None:
            self.status = status
            self.headers = headers
            self._buf = io.BytesIO(payload)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    for scenario in ("http_200", "http_404", "overlong", "bad_cr"):
        def _fake_urlopen(req: urllib.request.Request, timeout: int = 120, _s: str = scenario) -> _Resp:
            del timeout
            if _s == "http_200":
                return _Resp(200, {}, b"01234567")
            if _s == "http_404":
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            if _s == "overlong":
                return _Resp(206, {"Content-Range": "bytes 0-7/100"}, b"0123456789")
            return _Resp(206, {"Content-Range": "bytes 1-7/100"}, b"01234567")

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        with pytest.raises((RuntimeError, urllib.error.HTTPError)):
            _default_http_get("https://example.test/s.safetensors", (0, 7))

    # 3. fetch_hf_group_range_slice leaves zero *.tmp files on save/hash failure
    blob, _, _ = build_in_memory_safetensors_shard(
        {prefix + "q_norm.weight": torch.ones((4,), dtype=torch.bfloat16)}
    )
    http_get, _ = make_mock_hf_http_get({shard: blob}, {prefix + "q_norm.weight": shard})

    def _failing_save(obj: object, path: Path | str) -> None:
        del obj
        Path(path).write_bytes(b"partial")
        raise OSError("disk full during save")

    monkeypatch.setattr(torch, "save", _failing_save)
    out_pt = tmp_path / "fail_slice.pt"
    with pytest.raises(OSError, match="disk full"):
        fetch_hf_group_range_slice(
            out_pt,
            group="self_attn",
            layer=3,
            http_get=http_get,
            min_free_margin_bytes=0,
        )
    assert not out_pt.exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.cpu
def test_t5_11_contracts_golden_and_tokenizer_hardening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. evaluate_64l_hidden_layers rejects len != 64
    single_row = [
        {
            "rel_l2": 0.001,
            "cos_sim": 0.9999,
            "nan_inf_count": 0,
            "mismatch_count": 0,
            "numel": 128,
            "mismatch_ratio": 0.0,
        }
    ]
    with pytest.raises(ValueError, match="64"):
        P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_64l_hidden_layers(single_row)

    # 2. eval_logits_metrics rejects top_k <= 0
    a = torch.randn((1, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="top_k"):
        eval_logits_metrics(a, a, top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        eval_logits_metrics(a, a, top_k=-2)

    # 3. eval_tensor_metrics flags NaN/Inf in golden
    g_nan = torch.tensor([[1.0, float("nan")]], dtype=torch.float32)
    a_fin = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    m_nan = eval_tensor_metrics(a_fin, g_nan)
    assert m_nan["nan_inf_count"] >= 1
    assert m_nan["passed"] is False

    # 4. _query_scoped_npu_hbm_info rejects unrecognized non-empty proc-mem output
    qwen_mod = require_p2_symbol("ail.backends.pypto", "__name__")
    del qwen_mod
    import ail.backends.pypto.qwen3_8_runner as _qr

    def _fake_smi(args: list[str], clean_env: dict[str, str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        del clean_env, timeout
        if args == ["npu-smi", "info", "-m"]:
            return subprocess.CompletedProcess(args, 0, "0 74 0 0 Ascend950PR\n", "")
        if args == ["npu-smi", "info", "-t", "usages", "-i", "0"]:
            return subprocess.CompletedProcess(
                args, 0, "HBM Capacity(MB) : 131072\nHBM Usage Rate(%) : 10\n", ""
            )
        if args == ["npu-smi", "info", "-t", "health", "-i", "0"]:
            return subprocess.CompletedProcess(args, 0, "Health Status : OK\n", "")
        if args == ["npu-smi", "info", "-t", "proc-mem", "-i", "0"]:
            return subprocess.CompletedProcess(args, 0, "| 0 | 12345 | python | 51200 |\n", "")
        raise AssertionError(f"Unexpected cmd: {args}")

    monkeypatch.setattr(_qr, "_run_smi_cmd", _fake_smi)
    with pytest.raises(BackendError, match="proc-mem"):
        _qr._query_scoped_npu_hbm_info(0, {})

    # 5. Qwen38Tokenizer.decode rejects bool IDs
    tok: Qwen38Tokenizer = build_synthetic_tokenizer()
    with pytest.raises(TypeError, match="integer"):
        tok.decode([True])  # type: ignore[list-item]

    # 6. qwen3_8_forward_prefill / decode_step forward gdn_linear_compute_dtype cleanly
    cfg1 = make_test_full_config(
        layer_types=("linear_attention",),
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        vocab_size=64,
    )
    w1 = make_synthetic_model_weights(cfg1, seed=511)
    st_f = None
    l_pre, st_f = qwen3_8_forward_prefill(
        [1, 2, 3],
        w1,
        cfg1,
        st_f,
        gdn_compute_dtype=torch.float32,
        attn_mlp_compute_dtype=torch.bfloat16,
        gdn_linear_compute_dtype=torch.bfloat16,
    )
    l_dec, _ = qwen3_8_forward_decode_step(
        4,
        w1,
        cfg1,
        st_f,
        gdn_compute_dtype=torch.float32,
        attn_mlp_compute_dtype=torch.bfloat16,
        gdn_linear_compute_dtype=torch.bfloat16,
    )
    # Verify exact match against direct gdn_decoder_layer_* with linear_compute_dtype=bf16
    emb_p = torch.nn.functional.embedding(torch.tensor([1, 2, 3]), w1.embed_tokens)
    h_p, gs = gdn_decoder_layer_prefill(
        emb_p,
        w1.layers[0],  # type: ignore[arg-type]
        cfg1,
        GdnRequestState.zeros(cfg1.gdn_config),
        gdn_compute_dtype=torch.float32,
        mlp_compute_dtype=torch.bfloat16,
        gdn_linear_compute_dtype=torch.bfloat16,
    )
    emb_d = torch.nn.functional.embedding(torch.tensor([4]), w1.embed_tokens)
    h_d, _ = gdn_decoder_layer_decode_step(
        emb_d,
        w1.layers[0],  # type: ignore[arg-type]
        cfg1,
        gs,
        gdn_compute_dtype=torch.float32,
        mlp_compute_dtype=torch.bfloat16,
        gdn_linear_compute_dtype=torch.bfloat16,
    )
    from ail.models.qwen3_8_gdn.full_golden import qwen3_rms_norm

    norm_p = qwen3_rms_norm(h_p[-1:], w1.norm, cfg1.rms_norm_eps, zero_centered=cfg1.zero_centered_rmsnorm)
    exp_p = torch.nn.functional.linear(norm_p.bfloat16(), w1.lm_head.bfloat16()).to(torch.bfloat16)
    norm_d = qwen3_rms_norm(h_d, w1.norm, cfg1.rms_norm_eps, zero_centered=cfg1.zero_centered_rmsnorm)
    exp_d = torch.nn.functional.linear(norm_d.bfloat16(), w1.lm_head.bfloat16()).to(torch.bfloat16)
    assert torch.equal(l_pre, exp_p)
    assert torch.equal(l_dec, exp_d)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier5
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t5_12_full_64l_return_all_logits_and_multiturn_prefill_npu(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    cfg = full_64l_e2e_session["cfg"]
    runner = full_64l_e2e_session["runner"]
    tokenizer: Qwen38Tokenizer = full_64l_e2e_session["tokenizer"]
    weights_dir: Path = full_64l_e2e_session["weights_dir"]

    prompt = (
        "<|im_start|>user\nList three properties of prime numbers and explain modular "
        "arithmetic concisely in plain English with clear examples.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    base_ids = tokenizer.encode(prompt)
    ids = (base_ids * ((90 // len(base_ids)) + 1))[:90]
    assert len(ids) == 90

    # 1. return_all_logits=True across chunk boundary (64 + 1 = 65 tokens)
    runner.reset()
    all_logits = to_torch_tensor(runner.prefill(ids[:65], return_all_logits=True))
    assert tuple(all_logits.shape) == (65, cfg.vocab_size)
    assert all_logits.dtype == torch.bfloat16
    assert torch.isfinite(all_logits).all()
    assert runner.registered_callable_count() <= 36
    assert runner.registered_callable_count() < MAX_REGISTERED_CALLABLE_IDS

    # 2. Multi-turn prefill (pos_offset=17 across 64-token boundary) + decode_step(ids[82])
    runner.reset()
    runner.prefill(ids[:17])
    runner.prefill(ids[17:82])
    dec_split = to_torch_tensor(runner.decode_step(ids[82]))
    assert runner.default_state is not None
    assert runner.default_state.seq_pos == 83
    summary_split = runner.profile_summary()
    assert int(summary_split["inter_layer_h2d_bytes"]) == 0
    assert int(summary_split["inter_layer_d2h_bytes"]) == 0

    # Monolithic prefill(ids[:82]) + decode_step(ids[82]) on NPU
    runner.reset()
    runner.prefill(ids[:82])
    dec_mono = to_torch_tensor(runner.decode_step(ids[82]))

    # Streaming CPU golden for rows [0, 63, 64] and step 82 decode
    golden_res, _ = stream_cpu_golden_requests(
        weights_dir,
        cfg,
        {
            "row0": {"prefill_ids": ids[:1], "max_seq": DEFAULT_P2_MAX_SEQ},
            "row63": {"prefill_ids": ids[:64], "max_seq": DEFAULT_P2_MAX_SEQ},
            "row64": {"prefill_ids": ids[:65], "max_seq": DEFAULT_P2_MAX_SEQ},
            "step82": {"prefill_ids": ids[:82], "decode_ids": [ids[82]], "max_seq": DEFAULT_P2_MAX_SEQ},
        },
        verify_sha256=False,
        include_bf16=True,
    )
    for row_idx, tag in ((0, "row0"), (63, "row63"), (64, "row64")):
        assert_p2_64l_dual_logits_close(
            all_logits[row_idx : row_idx + 1],
            golden_res[tag]["prefill_logits_bf16"],
            golden_res[tag]["prefill_logits"],
            is_decode=False,
            label=f"T5-12 return_all_logits[{row_idx}]",
        )
    assert_p2_64l_dual_logits_close(
        dec_split,
        golden_res["step82"]["decode_logits_bf16"][0],
        golden_res["step82"]["decode_logits"][0],
        is_decode=True,
        label="T5-12 multi-turn split decode_step(82) vs CPU golden",
    )
    assert_p2_logits_close(dec_split, dec_mono, label="T5-12 multi-turn split vs monolithic NPU")
