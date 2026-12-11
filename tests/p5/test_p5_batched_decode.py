"""P5.2 tests: True Batched Decode (`1 <= B <= 16`) & Zero-Copy Contiguous Slot Pool."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import statistics
import time

from pypto.backend import BackendType
from pypto.runtime import RunConfig
import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
import ail.backends.pypto.batched_adapter as batched_mod
from ail.backends.pypto.batched_adapter import PyPTOQwen38BatchedServingAdapter
from ail.backends.pypto.checkpoint import free_resident_model_weights
from ail.backends.pypto.layer_composite import PyPTOCompositeLayerExecutor
from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.backends.pypto.p5_batched_decode import (
    ContiguousSlotStatePool,
    PyPTOBatchedLLLAExecutor,
    make_batched_fused_final_norm_lm_head_kernel,
    make_batched_llla_block_decode_kernel,
)
from ail.backends.pypto.p5_program_granularity import LLLA_PATTERN
from ail.backends.pypto.qwen3_8_runner import PyPTOQwen38Runner
from ail.contracts.backend import BackendTarget, BufferSpec
from ail.contracts.cache import BatchPlan, DecodeBatchItem, PrefillChunkItem
from ail.contracts.errors import BackendError, UnsupportedShapeError
from ail.contracts.runtime import RequestStatus, SamplingParams
from ail.models.qwen3_8_gdn.full_config import (
    QWEN3_8_27B_FULL_CONFIG,
    QWEN3_8_27B_LAYER_TYPES,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import eval_logits_metrics, eval_tensor_metrics
from ail.models.qwen3_8_gdn.full_weights import make_synthetic_model_weights
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    Qwen38Tokenizer,
    bytes_to_unicode,
    format_chat_prompt,
)
from ail.runtime.batch_engine import ContinuousBatchingEngine
from runners.config import load_runtime_config
from tests.p2.test_p2_perf_rework_state_entry import _make_cpu_backend_with_optional_target

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_llla_cfg(*, layers: int = 4) -> Qwen38FullConfig:
    ltypes = QWEN3_8_27B_LAYER_TYPES if layers == 64 else LLLA_PATTERN * (layers // 4)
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


def _make_cpu_tokenizer() -> Qwen38Tokenizer:
    b2u = bytes_to_unicode()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    vocab["<|endoftext|>"] = ENDOFTEXT_TOKEN_ID
    vocab["<|im_start|>"] = 248045
    vocab["<|im_end|>"] = IM_END_TOKEN_ID
    return Qwen38Tokenizer.from_vocab_merges(
        vocab=vocab,
        merges=(),
        added_tokens={
            "<|endoftext|>": ENDOFTEXT_TOKEN_ID,
            "<|im_start|>": 248045,
            "<|im_end|>": IM_END_TOKEN_ID,
        },
    )


def _resolve_full_weights_dir() -> Path | None:
    for var in ("AIL_FULL_WEIGHTS_DIR", "AIL_P2_WEIGHTS_DIR", "AIL_GDN_WEIGHTS_DIR", "AIL_WEIGHTS_DIR"):
        raw = os.environ.get(var, "").strip()
        if raw:
            cand = Path(raw)
            if cand.is_dir():
                return cand
    for root in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        cand = root / ".ail_weights" / "qwen3_8_27b"
        if cand.is_dir():
            return cand
    return None


def _require_full_weights_and_tokenizer() -> tuple[Path, Path]:
    wdir = _resolve_full_weights_dir()
    if wdir is None:
        pytest.skip("Full Qwen3.8-27B weights directory not found.")
    for name in ("embed_tokens.pt", "final_norm.pt", "lm_head.pt", "layer63.pt", "tokenizer.json"):
        if not (wdir / name).is_file():
            pytest.skip(f"Incomplete full weights in {wdir} (missing {name})")
    return wdir, wdir / "tokenizer.json"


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


# ---------------------------------------------------------------------------
# CPU Hygiene, Zero-Copy View, Lowering & Engine Contract Tests (`not npu`)
# ---------------------------------------------------------------------------


def test_p5_batched_hygiene_ast_and_boundaries() -> None:
    backend_targets = (
        REPO_ROOT / "ail" / "backends" / "pypto" / "p5_program_granularity.py",
        REPO_ROOT / "ail" / "backends" / "pypto" / "p5_batched_decode.py",
        REPO_ROOT / "ail" / "backends" / "pypto" / "batched_adapter.py",
        REPO_ROOT / "ail" / "backends" / "pypto" / "serving_adapter.py",
    )
    all_targets = (*backend_targets, REPO_ROOT / "ail" / "serving" / "app.py")
    for target_path in all_targets:
        source = target_path.read_text(encoding="utf-8")
        assert "type: ignore" not in source, target_path
        assert "/home/" not in source, target_path
        forbidden_prefixes: tuple[str, ...] = (
            ("agent_gates", "ail.serving", "ail.runtime")
            if target_path in backend_targets
            else ("agent_gates",)
        )
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (target_path, alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(forbidden_prefixes), (target_path, mod)
                if mod == "typing":
                    imported = {a.name for a in node.names}
                    assert "Any" not in imported, target_path
                    assert "cast" not in imported, target_path
            elif isinstance(node, ast.Name):
                assert node.id not in ("Any", "cast"), (target_path, node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "typing":
                    assert node.attr not in ("Any", "cast"), (target_path, node.attr)


def test_p5_alloc_buffer_view_contracts_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bk = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_view",
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
    )
    try:
        parent = bk.alloc_buffer(BufferSpec((4, 8), "fp32", "state", zero_init=True))
        base_bytes = int(bk.buffer_bytes_by_role()["state"])
        assert base_bytes == 4 * 8 * 4

        v0 = bk.alloc_buffer_view(parent, (8,), byte_offset=0, role="state", slot_id=0)
        v2 = bk.alloc_buffer_view(parent, (8,), byte_offset=2 * 8 * 4, role="state", slot_id=2)
        # Views must never double-count owned resident HBM bytes.
        assert int(bk.buffer_bytes_by_role()["state"]) == base_bytes

        # Zero-copy bidirectional aliasing even at offset 0.
        data0 = torch.arange(8, dtype=torch.float32) + 1.0
        data2 = torch.arange(8, dtype=torch.float32) + 100.0
        bk.copy_h2d(v0, data0)
        bk.copy_h2d(v2, data2)
        parent_host = torch.as_tensor(bk.copy_d2h(parent))
        assert torch.equal(parent_host[0], data0)
        assert torch.equal(parent_host[1], torch.zeros(8, dtype=torch.float32))
        assert torch.equal(parent_host[2], data2)

        # Freeing view preserves parent.
        bk.free_buffer(v0)
        assert not v0.is_valid
        assert parent.is_valid
        assert v2.is_valid
        assert int(bk.buffer_bytes_by_role()["state"]) == base_bytes

        # Reject out-of-bounds / unaligned offsets.
        with pytest.raises(UnsupportedShapeError):
            bk.alloc_buffer_view(parent, (8,), byte_offset=2)
        with pytest.raises(UnsupportedShapeError):
            bk.alloc_buffer_view(parent, (8,), byte_offset=4 * 8 * 4)

        # Freeing parent invalidates remaining child view cleanly.
        bk.free_buffer(parent)
        assert not parent.is_valid
        assert not v2.is_valid
        assert bk.buffer_bytes_by_role().get("state", 0) == 0
    finally:
        bk.close()


def test_p5_batched_kernels_cpu_ir_lowering_smoke() -> None:
    run_cfg = RunConfig(backend_type=BackendType.Ascend950)
    mb = 4
    for vocab_size, out_dtype in ((256, "bf16"), (290, "fp32")):
        out_t = torch.float32 if out_dtype == "fp32" else torch.bfloat16
        kh = make_batched_fused_final_norm_lm_head_kernel(
            256, vocab_size, max_batch=mb, rms_norm_eps=1e-6, zero_centered_rms_norm=True, out_dtype=out_dtype
        )
        h_args = (
            torch.empty((mb, 256), dtype=torch.bfloat16),
            torch.empty((256,), dtype=torch.bfloat16),
            torch.empty((vocab_size, 256), dtype=torch.bfloat16),
            1,
            torch.empty((mb, vocab_size), dtype=out_t),
        )
        kh.specialize(*h_args)
        assert kh.lower(*h_args, config=run_cfg) is not None

    cfg = _make_llla_cfg(layers=4)
    g = cfg.gdn_config
    hs, inter = cfg.hidden_size, cfg.intermediate_size
    kl = make_batched_llla_block_decode_kernel(cfg, max_slots=mb, max_seq=256)
    b_args: list[object] = [
        torch.empty((mb, hs), dtype=torch.bfloat16),
        torch.empty((mb,), dtype=torch.int32),
        torch.empty((mb,), dtype=torch.int32),
        1,
    ]
    for _ in range(3):
        b_args.extend(
            [
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((g.qkv_width, hs), dtype=torch.bfloat16),
                torch.empty((g.value_width, hs), dtype=torch.bfloat16),
                torch.empty((g.linear_num_value_heads, hs), dtype=torch.bfloat16),
                torch.empty((g.linear_num_value_heads, hs), dtype=torch.bfloat16),
                torch.empty((g.qkv_width, 1, g.linear_conv_kernel_dim), dtype=torch.bfloat16),
                torch.empty((g.linear_num_value_heads,), dtype=torch.bfloat16),
                torch.empty((g.linear_num_value_heads,), dtype=torch.bfloat16),
                torch.empty((g.linear_value_head_dim,), dtype=torch.bfloat16),
                torch.empty((hs, g.value_width), dtype=torch.bfloat16),
                torch.empty((hs,), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((inter, hs), dtype=torch.bfloat16),
                torch.empty((hs, inter), dtype=torch.bfloat16),
                torch.empty((mb, g.conv_state_rows, g.qkv_width), dtype=torch.float32),
                torch.empty(
                    (mb, g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim),
                    dtype=torch.float32,
                ),
            ]
        )
    b_args.extend(
        [
            torch.empty((hs,), dtype=torch.bfloat16),
            torch.empty((cfg.q_gate_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((hs, cfg.q_width), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((1, cfg.rotary_dim // 2), dtype=torch.float32),
            torch.empty((hs,), dtype=torch.bfloat16),
            torch.empty((inter, hs), dtype=torch.bfloat16),
            torch.empty((inter, hs), dtype=torch.bfloat16),
            torch.empty((hs, inter), dtype=torch.bfloat16),
            torch.empty((mb, 256, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((mb, 256, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((mb, hs), dtype=torch.bfloat16),
        ]
    )
    kl.specialize(*b_args)
    assert kl.lower(*b_args, config=run_cfg) is not None


def test_p5_batched_adapter_18_launch_and_engine_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg64 = _make_llla_cfg(layers=64)
    w64 = make_synthetic_model_weights(cfg64, seed=20261215)
    tok = _make_cpu_tokenizer()

    # 1. Baseline serialized P4 adapter: 4 decode items -> 4 * 67 = 268 launches.
    bk_ser = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_ser",
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
    )
    r_ser = PyPTOQwen38Runner(
        bk_ser,
        cfg64,
        max_seq=256,
        runtime="percounter",
        use_layer_composite=True,
        use_llla_block_decode=False,
    )
    r_ser.prepare(prefill=True, decode=True)
    r_ser.load_weights(w64)
    ad_ser = PyPTOQwen38BatchedServingAdapter(
        bk_ser, r_ser, tok, max_slots=4, use_batched_llla_decode=False, owns_backend=True
    )
    try:
        for sid in range(4):
            ad_ser.alloc_slot(sid)
            ad_ser.execute_batch_plan(
                BatchPlan(
                    step_id=sid,
                    step_kind="decode_batch" if False else "prefill_chunk",
                    prefill_items=(
                        PrefillChunkItem(
                            request_id=f"r{sid}",
                            slot_id=sid,
                            token_ids=tuple([10 + sid] * (3 + sid)),
                            start_pos=0,
                            is_last_chunk=True,
                            compute_logits=True,
                        ),
                    ),
                )
            )
        runs_before_ser = bk_ser.run_count
        out_ser = ad_ser.execute_batch_plan(
            BatchPlan(
                step_id=10,
                step_kind="decode_batch",
                decode_items=tuple(
                    DecodeBatchItem(request_id=f"r{sid}", slot_id=sid, token_id=20 + sid, seq_pos=3 + sid)
                    for sid in range(4)
                ),
            )
        )
        assert bk_ser.run_count - runs_before_ser == 268
        assert len(out_ser.logits_by_request) == 4
    finally:
        ad_ser.close()

    # 2. P5-2 Batched LLLA adapter: 4 decode items -> 18 launches total, <= 14 CIDs, 0/0 copy.
    bk_bat = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_bat",
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
    )
    r_bat = PyPTOQwen38Runner(bk_bat, cfg64, max_seq=256, runtime="percounter", use_layer_composite=True)
    r_bat.prepare(prefill=True, decode=True)
    r_bat.load_weights(w64)
    ad_bat = PyPTOQwen38BatchedServingAdapter(
        bk_bat, r_bat, tok, max_slots=4, use_batched_llla_decode=True, owns_backend=True
    )
    try:
        assert r_bat.registered_callable_count() <= 14
        assert r_bat.registered_callable_count() < MAX_REGISTERED_CALLABLE_IDS
        for sid in (0, 2, 3, 1):
            ad_bat.alloc_slot(sid)
            ad_bat.execute_batch_plan(
                BatchPlan(
                    step_id=sid,
                    step_kind="prefill_chunk",
                    prefill_items=(
                        PrefillChunkItem(
                            request_id=f"r{sid}",
                            slot_id=sid,
                            token_ids=tuple([10 + sid] * (3 + sid)),
                            start_pos=0,
                            is_last_chunk=True,
                            compute_logits=True,
                        ),
                    ),
                )
            )
        runs_before_bat = bk_bat.run_count
        out_bat = ad_bat.execute_batch_plan(
            BatchPlan(
                step_id=10,
                step_kind="decode_batch",
                decode_items=(
                    DecodeBatchItem(request_id="r3", slot_id=3, token_id=23, seq_pos=6),
                    DecodeBatchItem(request_id="r0", slot_id=0, token_id=20, seq_pos=3),
                    DecodeBatchItem(request_id="r2", slot_id=2, token_id=22, seq_pos=5),
                ),
            )
        )
        assert bk_bat.run_count - runs_before_bat == 18
        assert len(out_bat.logits_by_request) == 3
        summary = r_bat.profile_summary()
        assert int(summary["traffic_summary"]["logical"]["inter_layer_h2d_bytes"]) == 0
        assert int(summary["traffic_summary"]["logical"]["inter_layer_d2h_bytes"]) == 0
    finally:
        ad_bat.close()

    # 3. ContinuousBatchingEngine concurrency integration on P5-2 batched adapter.
    bk_eng = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_eng",
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
    )
    r_eng = PyPTOQwen38Runner(bk_eng, cfg64, max_seq=256, runtime="percounter", use_layer_composite=True)
    r_eng.prepare(prefill=True, decode=True)
    r_eng.load_weights(w64)
    ad_eng = PyPTOQwen38BatchedServingAdapter(
        bk_eng, r_eng, tok, max_slots=4, use_batched_llla_decode=True, owns_backend=True
    )
    eng = ContinuousBatchingEngine(ad_eng, max_batch_size=4, owns_runner=True)
    try:
        eng.wait_ready(timeout=10.0)
        streams = [
            eng.submit([10 + i, 20 + i, 30 + i], sampling=SamplingParams(max_tokens=3, temperature=0.0))
            for i in range(4)
        ]
        results = [st.result(timeout=15.0) for st in streams]
        assert all(res.status == RequestStatus.COMPLETED for res in results)
        assert all(len(res.generated_token_ids) == 3 for res in results)
    finally:
        eng.close()


def test_p5_view_offset_copy_and_serving_app_wiring_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ctypes
    from ail.backends.pypto.batched_adapter import PyPTOQwen38BatchedServingAdapter
    from ail.backends.pypto.serving_adapter import PyPTOQwen38ServingAdapter
    from ail.serving.app import create_qwen38_batched_serving_server, create_qwen38_serving_server

    # 1. Verify ChipWorker-style offset copy (`_impl.copy_to` / `copy_from` on owner Buffer)
    #    never sends interior pointers to Worker.copy_to/copy_from and isolates sibling slots.
    class _SimplerOwnerBuf:
        def __init__(self, nbytes: int) -> None:
            self.data = bytearray(nbytes)

    class _ViewDeviceTensor:
        def __init__(
            self,
            *,
            data_ptr: int,
            shape: tuple[int, ...],
            dtype: torch.dtype,
            nbytes: int,
            byte_offset: int,
            buffer: _SimplerOwnerBuf,
        ) -> None:
            self.data_ptr = data_ptr
            self.shape = shape
            self.dtype = dtype
            self.nbytes = nbytes
            self.byte_offset = byte_offset
            self.buffer = buffer

    class _FakeSimplerImpl:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int, int]] = []

        def copy_to(
            self,
            dst: _SimplerOwnerBuf,
            src: ctypes.Array[ctypes.c_ubyte],
            *,
            dst_offset: int = 0,
            nbytes: int | None = None,
        ) -> None:
            count = len(src) if nbytes is None else int(nbytes)
            dst.data[dst_offset : dst_offset + count] = bytes(src)[:count]
            self.calls.append(("copy_to", int(dst_offset), count))

        def copy_from(
            self,
            dst: ctypes.Array[ctypes.c_ubyte],
            src: _SimplerOwnerBuf,
            *,
            src_offset: int = 0,
            nbytes: int | None = None,
        ) -> None:
            count = len(dst) if nbytes is None else int(nbytes)
            dst[:count] = src.data[src_offset : src_offset + count]
            self.calls.append(("copy_from", int(src_offset), count))

    class _ChipLikeWorker:
        def __init__(self) -> None:
            self._impl = _FakeSimplerImpl()
            self._owners: dict[int, _SimplerOwnerBuf] = {}
            self._ptr = 0x1200_0000_0000

        def alloc_tensor(
            self,
            shape: tuple[int, ...],
            dtype: torch.dtype,
            init: torch.Tensor | None = None,
            *,
            exportable: bool = False,
        ):
            nbytes = int(torch.empty(shape, dtype=dtype).numel() * torch.empty((), dtype=dtype).element_size())
            buf = _SimplerOwnerBuf(nbytes)
            ptr = self._ptr
            self._ptr += 0x10000
            self._owners[ptr] = buf
            if init is not None:
                raw = init.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
                buf.data[:nbytes] = raw
            return _ViewDeviceTensor(
                data_ptr=ptr,
                shape=shape,
                dtype=dtype,
                nbytes=nbytes,
                byte_offset=0,
                buffer=buf,
            )

        def view_tensor(
            self,
            source: _ViewDeviceTensor,
            shape: tuple[int, ...],
            *,
            byte_offset: int = 0,
        ) -> _ViewDeviceTensor:
            nbytes = int(
                torch.empty(shape, dtype=source.dtype).numel()
                * torch.empty((), dtype=source.dtype).element_size()
            )
            return _ViewDeviceTensor(
                data_ptr=source.data_ptr + byte_offset,
                shape=shape,
                dtype=source.dtype,
                nbytes=nbytes,
                byte_offset=source.byte_offset + byte_offset,
                buffer=source.buffer,
            )

        def copy_to(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
            buf = self._owners.get(dst_ptr)
            if buf is None:
                raise ValueError(f"Interior pointer rejected: 0x{dst_ptr:x}")
            raw = (ctypes.c_ubyte * nbytes).from_address(src_ptr)
            buf.data[:nbytes] = bytes(raw)

        def copy_from(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
            buf = self._owners.get(src_ptr)
            if buf is None:
                raise ValueError(f"Interior pointer rejected: 0x{src_ptr:x}")
            ctypes.memmove(dst_ptr, (ctypes.c_ubyte * nbytes).from_buffer(buf.data), nbytes)

        def free_tensor(self, dt: _ViewDeviceTensor) -> None:
            self._owners.pop(dt.data_ptr, None)

        def close(self) -> None:
            self._owners.clear()

    bk = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_chiplike",
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
    )
    chip_worker = _ChipLikeWorker()
    bk._worker = chip_worker
    try:
        parent = bk.alloc_buffer(BufferSpec((4, 8), "fp32", "state", zero_init=True))
        v0 = bk.alloc_buffer_view(parent, (8,), byte_offset=0, role="state", slot_id=0)
        v2 = bk.alloc_buffer_view(parent, (8,), byte_offset=2 * 8 * 4, role="state", slot_id=2)

        t0 = torch.arange(8, dtype=torch.float32) + 7.0
        t2 = torch.arange(8, dtype=torch.float32) + 70.0
        bk.copy_h2d(v0, t0)
        bk.copy_h2d(v2, t2)
        assert torch.equal(torch.as_tensor(bk.copy_d2h(v0)), t0)
        assert torch.equal(torch.as_tensor(bk.copy_d2h(v2)), t2)

        # reset_buffer on an interior view must zero only v2 without corrupting v0.
        bk.reset_buffer(v2, value=0.0)
        assert torch.equal(torch.as_tensor(bk.copy_d2h(v0)), t0)
        assert torch.equal(torch.as_tensor(bk.copy_d2h(v2)), torch.zeros(8, dtype=torch.float32))
        assert ("copy_to", 64, 32) in chip_worker._impl.calls
        assert ("copy_from", 64, 32) in chip_worker._impl.calls

        # Direct _worker_copy_* on freed parent raises BackendError cleanly.
        bk.free_buffer(parent)
        with pytest.raises(BackendError):
            bk.copy_h2d(v2, t2)
    finally:
        bk._live_buffers.clear()
        bk.close()

    # 2. Verify serving/app.py forwards P5 default flags cleanly with True defaults and opt-out support.
    import ail.serving.app as app_mod

    recorded: list[tuple[str, dict[str, object]]] = []

    class _StubEngine:
        def __init__(self, *, runner_factory: object, **kwargs: object) -> None:
            self.runner_factory = runner_factory
            self.kwargs = dict(kwargs)

        def close(self) -> None:
            pass

    class _StubServer:
        def __init__(self, engine: _StubEngine, *, host: str = "127.0.0.1", port: int = 0) -> None:
            self.engine = engine
            self.host = host
            self.port = port

        def close(self) -> None:
            pass

    def _fake_s0_from_weights(cls: type, wdir: object, **kwargs: object) -> object:
        recorded.append(("s0", dict(kwargs)))
        return object()

    def _fake_s2_from_weights(cls: type, wdir: object, **kwargs: object) -> object:
        recorded.append(("s2", dict(kwargs)))
        return object()

    monkeypatch.setattr(app_mod, "S0RequestEngine", _StubEngine)
    monkeypatch.setattr(app_mod, "ContinuousBatchingEngine", _StubEngine)
    monkeypatch.setattr(app_mod, "AILHttpServer", _StubServer)
    monkeypatch.setattr(PyPTOQwen38ServingAdapter, "from_weights_dir", classmethod(_fake_s0_from_weights))
    monkeypatch.setattr(PyPTOQwen38BatchedServingAdapter, "from_weights_dir", classmethod(_fake_s2_from_weights))

    srv0_default = create_qwen38_serving_server(weights_dir=tmp_path, port=0)
    srv0_default.engine.runner_factory()
    srv0_opt = create_qwen38_serving_server(weights_dir=tmp_path, port=0, use_llla_block_decode=False)
    srv0_opt.engine.runner_factory()

    srv2_default = create_qwen38_batched_serving_server(weights_dir=tmp_path, port=0)
    srv2_default.engine.runner_factory()
    srv2_opt = create_qwen38_batched_serving_server(
        weights_dir=tmp_path,
        port=0,
        use_llla_block_decode=False,
        use_batched_llla_decode=False,
    )
    srv2_opt.engine.runner_factory()

    assert recorded[0] == ("s0", {**recorded[0][1], "use_llla_block_decode": True})
    assert recorded[1] == ("s0", {**recorded[1][1], "use_llla_block_decode": False})
    assert recorded[2][0] == "s2"
    assert recorded[2][1]["use_llla_block_decode"] is True
    assert recorded[2][1]["use_batched_llla_decode"] is True
    assert recorded[3][0] == "s2"
    assert recorded[3][1]["use_llla_block_decode"] is False
    assert recorded[3][1]["use_batched_llla_decode"] is False

    args_default = app_mod._parse_args(["--weights-dir", str(tmp_path)])
    assert args_default.use_llla_block_decode is True
    args_disabled = app_mod._parse_args(["--weights-dir", str(tmp_path), "--no-use-llla-block-decode"])
    assert args_disabled.use_llla_block_decode is False
    args_enabled = app_mod._parse_args(["--weights-dir", str(tmp_path), "--use-llla-block-decode"])
    assert args_enabled.use_llla_block_decode is True

    # Verify PyPTOQwen38Runner auto-resolves LLLA cleanly on percounter LLLA vs non-LLLA/other runtimes.
    cfg_llla = _make_llla_cfg(layers=4)
    bk_pc = _make_cpu_backend_with_optional_target(
        monkeypatch, tmp_path / "bk_auto_pc", target=BackendTarget("ascend950", "onboard", "percounter", 0)
    )
    r_pc = PyPTOQwen38Runner(bk_pc, cfg_llla, max_seq=256)
    try:
        assert r_pc.use_llla_block_decode is True
    finally:
        r_pc.close()
        bk_pc.close()

    bk_tmr = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_auto_tmr",
        target=BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0),
    )
    r_tmr = PyPTOQwen38Runner(bk_tmr, cfg_llla, max_seq=256)
    try:
        assert r_tmr.use_llla_block_decode is False
    finally:
        r_tmr.close()
        bk_tmr.close()

    non_llla_cfg = make_test_full_config(
        hidden_size=256,
        intermediate_size=512,
        layer_types=("full_attention", "full_attention", "full_attention", "full_attention"),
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
    bk_nll = _make_cpu_backend_with_optional_target(
        monkeypatch, tmp_path / "bk_auto_nll", target=BackendTarget("ascend950", "onboard", "percounter", 0)
    )
    r_nll = PyPTOQwen38Runner(bk_nll, non_llla_cfg, max_seq=256)
    try:
        assert r_nll.use_llla_block_decode is False
    finally:
        r_nll.close()
        bk_nll.close()

def test_p5_batched_from_weights_closes_backend_on_init_failure_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify PyPTOQwen38BatchedServingAdapter.from_weights_dir closes backend if __init__/pool alloc fails."""
    wdir_fail = tmp_path / "wdir_fail"
    wdir_fail.mkdir()
    (wdir_fail / "tokenizer.json").write_text("{}", encoding="utf-8")
    (wdir_fail / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    created_backends: list[_FakeFailBackend] = []

    class _FakeFailBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.closed = False
            created_backends.append(self)

        def close(self) -> None:
            self.closed = True

    class _FakeFailRunner:
        DEFAULT_PRODUCTION_RUNTIME = "percounter"

        def __init__(self, *args: object, max_seq: int = 512, **kwargs: object) -> None:
            self._max_seq = int(max_seq)

        def prepare(self) -> None:
            pass

        def prepare_batched_decode(self, **kwargs: object) -> None:
            pass

        def load_weights(self, *args: object, **kwargs: object) -> None:
            pass

        def alloc_slot_state_pool(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("simulated slot pool allocation failure")

        def close(self) -> None:
            pass

    monkeypatch.setattr(batched_mod, "PyPTOBackend", _FakeFailBackend)
    monkeypatch.setattr(batched_mod, "PyPTOQwen38Runner", _FakeFailRunner)
    monkeypatch.setattr(batched_mod.Qwen38Tokenizer, "from_files", classmethod(lambda cls, *a, **kw: object()))
    monkeypatch.setattr(batched_mod, "release_host_memory", lambda: None)

    with pytest.raises(RuntimeError, match="simulated slot pool allocation failure"):
        PyPTOQwen38BatchedServingAdapter.from_weights_dir(wdir_fail, verify_live_hbm=False)
    assert len(created_backends) == 1 and created_backends[0].closed is True


# ---------------------------------------------------------------------------
# Real-device Ascend950 PR NPU Parity & Speedup Tests (`@pytest.mark.npu`)
# ---------------------------------------------------------------------------


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_p5_buffer_view_and_slot_pool_isolation(tmp_path: Path) -> None:
    cfg = _make_llla_cfg(layers=4)
    bk = _make_npu_backend(tmp_path, "percounter")
    pool: ContiguousSlotStatePool | None = None
    try:
        # 1. Real ChipWorker.view_tensor zero-copy aliasing check.
        parent = bk.alloc_buffer(BufferSpec((4, 8), "fp32", "state", zero_init=True))
        v0 = bk.alloc_buffer_view(parent, (8,), byte_offset=0, role="state", slot_id=0)
        v3 = bk.alloc_buffer_view(parent, (8,), byte_offset=3 * 8 * 4, role="state", slot_id=3)
        t0 = torch.arange(8, dtype=torch.float32) + 5.0
        t3 = torch.arange(8, dtype=torch.float32) + 50.0
        bk.copy_h2d(v0, t0)
        bk.copy_h2d(v3, t3)
        parent_d2h = torch.as_tensor(bk.copy_d2h(parent))
        assert torch.equal(parent_d2h[0], t0)
        assert torch.equal(parent_d2h[1], torch.zeros(8, dtype=torch.float32))
        assert torch.equal(parent_d2h[2], torch.zeros(8, dtype=torch.float32))
        assert torch.equal(parent_d2h[3], t3)
        bk.free_buffer(v0)
        bk.free_buffer(v3)
        bk.free_buffer(parent)

        # 2. ContiguousSlotStatePool 4-slot borrow / write / isolate / release check.
        pool = ContiguousSlotStatePool(bk, cfg, max_slots=4, max_seq=160)
        st1 = pool.borrow_slot_state(1)
        st2 = pool.borrow_slot_state(2)
        c1 = torch.full(st1.gdn_conv_states[0].shape, 3.25, dtype=torch.float32)
        bk.copy_h2d(st1.gdn_conv_states[0], c1)
        assert torch.equal(torch.as_tensor(bk.copy_d2h(st2.gdn_conv_states[0])), torch.zeros_like(c1))
        pool.release_slot_state(1)
        reborrowed = pool.borrow_slot_state(1)
        # Re-borrowed dirty slot must be cleanly zeroed on borrow.
        assert torch.equal(
            torch.as_tensor(bk.copy_d2h(reborrowed.gdn_conv_states[0])), torch.zeros_like(c1)
        )
    finally:
        if pool is not None:
            pool.close()
        bk.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_p5_batched_llla_4layer_heterogeneous_parity(tmp_path: Path) -> None:
    cfg = _make_llla_cfg(layers=4)
    ms = 160
    mb = 4
    mw = make_synthetic_model_weights(cfg, seed=20261216)

    bk = _make_npu_backend(tmp_path, "percounter")
    comp_exec: PyPTOCompositeLayerExecutor | None = None
    bat_exec: PyPTOBatchedLLLAExecutor | None = None
    pool: ContiguousSlotStatePool | None = None
    try:
        comp_exec = PyPTOCompositeLayerExecutor(bk, cfg, max_seq=ms, chunk_tokens=64, runtime="percounter")
        bat_exec = PyPTOBatchedLLLAExecutor(bk, cfg, max_slots=mb, max_seq=ms, runtime="percounter")
        comp_exec.prepare_decode(max_seq=ms)
        bat_exec.prepare(max_seq=ms)
        pool = ContiguousSlotStatePool(bk, cfg, max_slots=mb, max_seq=ms)

        helper_runner = PyPTOQwen38Runner(bk, cfg, max_seq=ms, runtime="percounter", use_layer_composite=True)
        res_weights = helper_runner.load_weights(mw)
        helper_runner._owns_weights = False
        helper_runner.close()

        active_slots = (0, 2, 3)
        untouched_slot = 1
        seq_pos_init = [0, 5, 11]
        active_b = len(active_slots)

        ref_states = [comp_exec.alloc_model_state(cfg.layer_types, max_seq=ms) for _ in range(active_b)]
        untouched_view = pool.borrow_slot_state(untouched_slot)
        slot_views = [pool.borrow_slot_state(sid) for sid in active_slots]

        # Seed distinct nonzero pre-existing state per slot (and untouched slot 1).
        torch.manual_seed(999)
        for s_idx, (st_view, st_ref) in enumerate(zip(slot_views, ref_states, strict=True)):
            st_ref.seq_pos = seq_pos_init[s_idx]
            for lidx in range(3):
                c_init = torch.randn(st_ref.gdn_conv_states[lidx].shape, dtype=torch.float32) * 0.05
                r_init = torch.randn(st_ref.gdn_recurrent_states[lidx].shape, dtype=torch.float32) * 0.05
                bk.copy_h2d(st_view.gdn_conv_states[lidx], c_init)
                bk.copy_h2d(st_ref.gdn_conv_states[lidx], c_init)
                bk.copy_h2d(st_view.gdn_recurrent_states[lidx], r_init)
                bk.copy_h2d(st_ref.gdn_recurrent_states[lidx], r_init)
            k_init = (torch.randn(st_ref.attn_k_caches[3].shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
            v_init = (torch.randn(st_ref.attn_v_caches[3].shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
            bk.copy_h2d(st_view.attn_k_caches[3], k_init)
            bk.copy_h2d(st_ref.attn_k_caches[3], k_init)
            bk.copy_h2d(st_view.attn_v_caches[3], v_init)
            bk.copy_h2d(st_ref.attn_v_caches[3], v_init)

        untouched_k_init = (torch.randn(untouched_view.attn_k_caches[3].shape, dtype=torch.float32) * 0.1).to(
            torch.bfloat16
        )
        untouched_c0_init = torch.randn(untouched_view.gdn_conv_states[0].shape, dtype=torch.float32) * 0.1
        bk.copy_h2d(untouched_view.attn_k_caches[3], untouched_k_init)
        bk.copy_h2d(untouched_view.gdn_conv_states[0], untouched_c0_init)

        io = bat_exec.ensure_io_buffers()
        x_single = bk.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"))
        try:
            for step in range(3):
                x_batch_h = (torch.randn((mb, cfg.hidden_size), dtype=torch.float32) * 0.2).to(torch.bfloat16)
                bk.copy_h2d(io.hidden_a, x_batch_h)
                sids_pad = torch.zeros((mb,), dtype=torch.int32)
                spos_pad = torch.zeros((mb,), dtype=torch.int32)
                sids_pad[:active_b].copy_(torch.tensor(active_slots, dtype=torch.int32))
                spos_pad[:active_b].copy_(torch.tensor([s + step for s in seq_pos_init], dtype=torch.int32))
                bk.copy_h2d(io.slot_ids, sids_pad)
                bk.copy_h2d(io.seq_positions, spos_pad)

                bat_out_buf, bat_res = bat_exec.forward_batched_llla_blocks(
                    io.hidden_a,
                    res_weights.layers,
                    pool,
                    slot_ids_buf=io.slot_ids,
                    seq_positions_buf=io.seq_positions,
                    active_b=active_b,
                )
                assert int(bat_res.metadata["launch_count"]) == 1
                assert int(bat_res.metadata["inter_layer_h2d_bytes"]) == 0
                assert int(bat_res.metadata["inter_layer_d2h_bytes"]) == 0
                bat_out_host = torch.as_tensor(bk.copy_d2h(bat_out_buf))

                for b_idx, st_ref in enumerate(ref_states):
                    bk.copy_h2d(x_single, x_batch_h[b_idx : b_idx + 1])
                    ref_out_buf, _ = comp_exec.forward_layers_resident(
                        x_single,
                        res_weights.layers,
                        st_ref,
                        valid_tokens=1,
                        physical_capacity=1,
                        advance_seq_pos=True,
                    )
                    ref_out_host = torch.as_tensor(bk.copy_d2h(ref_out_buf))
                    m_out = eval_tensor_metrics(
                        bat_out_host[b_idx : b_idx + 1],
                        ref_out_host,
                        rtol=1e-2,
                        atol=1e-2,
                        max_rel_l2=1e-3,
                        min_cos_sim=0.9999,
                    )
                    assert m_out["passed"] is True, (step, b_idx, m_out)

            # Untouched slot 1 must remain bit-exact zero diff.
            assert torch.equal(torch.as_tensor(bk.copy_d2h(untouched_view.gdn_conv_states[0])), untouched_c0_init)
            assert torch.equal(torch.as_tensor(bk.copy_d2h(untouched_view.attn_k_caches[3])), untouched_k_init)

            # Active slot states & KV caches must match independent references.
            for b_idx, (st_view, st_ref) in enumerate(zip(slot_views, ref_states, strict=True)):
                for lidx in range(3):
                    m_c = eval_tensor_metrics(
                        torch.as_tensor(bk.copy_d2h(st_view.gdn_conv_states[lidx])),
                        torch.as_tensor(bk.copy_d2h(st_ref.gdn_conv_states[lidx])),
                        max_rel_l2=1e-3,
                        min_cos_sim=0.9999,
                    )
                    m_r = eval_tensor_metrics(
                        torch.as_tensor(bk.copy_d2h(st_view.gdn_recurrent_states[lidx])),
                        torch.as_tensor(bk.copy_d2h(st_ref.gdn_recurrent_states[lidx])),
                        max_rel_l2=1e-3,
                        min_cos_sim=0.9999,
                    )
                    assert m_c["passed"] and m_r["passed"], (b_idx, lidx, m_c, m_r)
                end_pos = seq_pos_init[b_idx] + 3
                for name, vh, rh in (
                    ("k_cache", st_view.attn_k_caches[3], st_ref.attn_k_caches[3]),
                    ("v_cache", st_view.attn_v_caches[3], st_ref.attn_v_caches[3]),
                ):
                    m_kv = eval_tensor_metrics(
                        torch.as_tensor(bk.copy_d2h(vh))[:end_pos],
                        torch.as_tensor(bk.copy_d2h(rh))[:end_pos],
                        max_rel_l2=1e-3,
                        min_cos_sim=0.9999,
                    )
                    assert m_kv["passed"], (b_idx, name, m_kv)
        finally:
            if x_single.is_valid:
                bk.free_buffer(x_single)
            for st in ref_states:
                comp_exec.free_model_state(st)
            if pool is not None:
                pool.close()
                pool = None
            free_resident_model_weights(bk, res_weights)
    finally:
        if bat_exec is not None:
            bat_exec.close()
        if comp_exec is not None:
            comp_exec.close()
        bk.close()


@pytest.mark.npu
@pytest.mark.requires_full_weights
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_p5_full_64l_batched_decode_b4_and_b8_speedup(tmp_path: Path) -> None:
    wdir, tok_path = _require_full_weights_and_tokenizer()
    tok_cfg = wdir / "tokenizer_config.json"
    tokenizer = Qwen38Tokenizer.from_files(tok_path, tok_cfg if tok_cfg.is_file() else None)
    cfg = QWEN3_8_27B_FULL_CONFIG

    prompts = [
        format_chat_prompt("State the primary benefit of continuous batching in one sentence.", enable_thinking=False),
        format_chat_prompt("What is 23 + 49? Give only the integer.", enable_thinking=False),
        format_chat_prompt("Name two key differences between linear attention and softmax attention.", enable_thinking=False),
        format_chat_prompt("Write a 1-line Python expression to reverse a list.", enable_thinking=False),
        format_chat_prompt("Summarize why KV caching reduces decode complexity.", enable_thinking=False),
        format_chat_prompt("Give three prime numbers greater than 10.", enable_thinking=False),
        format_chat_prompt("Define RMSNorm briefly.", enable_thinking=False),
        format_chat_prompt("Compute 14 * 6 and reply with the number.", enable_thinking=False),
    ]
    prompt_ids_list = [tokenizer.encode(p) for p in prompts]

    max_slots = 8
    max_seq = 256
    bk = _make_npu_backend(tmp_path, "percounter")
    runner = PyPTOQwen38Runner(
        bk,
        cfg,
        max_seq=max_seq,
        prefill_chunk_tokens=64,
        runtime="percounter",
        use_layer_composite=True,
        use_llla_block_decode=True,
    )
    adapter: PyPTOQwen38BatchedServingAdapter | None = None
    try:
        runner.prepare(prefill=True, decode=True)
        t_b0 = time.perf_counter()
        runner.prepare_batched_decode(max_slots=max_slots, max_seq=max_seq)
        batched_compile_ms = (time.perf_counter() - t_b0) * 1000.0
        assert runner.registered_callable_count() <= 14

        runner.load_weights(wdir, verify_sha256=False)
        adapter = PyPTOQwen38BatchedServingAdapter(
            bk,
            runner,
            tokenizer,
            max_slots=max_slots,
            use_batched_llla_decode=True,
            owns_backend=False,
        )
        assert adapter._slot_pool is not None
        pool = adapter._slot_pool

        # 1. Heterogeneous B=4 Prefill into zero-copy view-backed slots & 6-step Decode Parity.
        ref_state = runner.alloc_state(max_seq=max_seq)
        try:
            init_next_tokens: list[int] = []
            ref_logits_by_seq: list[list[torch.Tensor]] = []
            seq_positions_after_prefill: list[int] = []
            for sid in range(4):
                adapter.alloc_slot(sid)
                slot_st = adapter._require_slot(sid)
                p_res = adapter.execute_batch_plan(
                    BatchPlan(
                        step_id=sid,
                        step_kind="prefill_chunk",
                        prefill_items=(
                            PrefillChunkItem(
                                request_id=f"p_{sid}",
                                slot_id=sid,
                                token_ids=tuple(prompt_ids_list[sid]),
                                start_pos=0,
                                is_last_chunk=True,
                                compute_logits=True,
                            ),
                        ),
                    )
                )
                first_tok = int(torch.argmax(torch.as_tensor(p_res.logits_by_request[f"p_{sid}"]).float()).item())
                init_next_tokens.append(first_tok)
                seq_positions_after_prefill.append(slot_st.seq_pos)

                # Snapshot post-prefill state into single ref_state & run 6 single-slot P5-1 steps.
                runner.copy_state(slot_st, ref_state)
                seq_ref_logits: list[torch.Tensor] = []
                cur_t = first_tok
                for _ in range(6):
                    lg = runner.decode_step(cur_t, state=ref_state)
                    assert isinstance(lg, torch.Tensor)
                    seq_ref_logits.append(lg)
                    cur_t = int(torch.argmax(lg.float()).item())
                ref_logits_by_seq.append(seq_ref_logits)
        finally:
            runner.free_state(ref_state)

        # Run 6 batched B=4 decode steps via BatchedServingAdapter (18 launches per batch step!).
        bat_toks = list(init_next_tokens)
        parity_records: list[dict[str, object]] = []
        for step in range(6):
            r_before = bk.run_count
            b_out = adapter.execute_batch_plan(
                BatchPlan(
                    step_id=100 + step,
                    step_kind="decode_batch",
                    decode_items=tuple(
                        DecodeBatchItem(
                            request_id=f"p_{sid}",
                            slot_id=sid,
                            token_id=bat_toks[sid],
                            seq_pos=seq_positions_after_prefill[sid] + step,
                        )
                        for sid in range(4)
                    ),
                )
            )
            step_launches = bk.run_count - r_before
            assert step_launches == 18
            for sid in range(4):
                lg_bat = torch.as_tensor(b_out.logits_by_request[f"p_{sid}"])
                lg_ref = ref_logits_by_seq[sid][step]
                m = eval_logits_metrics(lg_bat, lg_ref)
                sorted_vals, _ = torch.sort(lg_ref.float().reshape(-1), descending=True)
                margin = float((sorted_vals[0] - sorted_vals[1]).item())
                parity_records.append(
                    {
                        "step": step,
                        "slot_id": sid,
                        "rel_l2": float(m["rel_l2"]),
                        "cos_sim": float(m["cos_sim"]),
                        "argmax_match": bool(m["argmax_match"]),
                        "ref_margin": margin,
                    }
                )
                assert float(m["rel_l2"]) <= 1e-3, (step, sid, m)
                assert float(m["cos_sim"]) >= 0.9999, (step, sid, m)
                if margin >= 0.5:
                    assert bool(m["argmax_match"]), (step, sid, margin, m)
                bat_toks[sid] = int(torch.argmax(lg_ref.float()).item())

        # Ensure remaining slots 4..7 are initialized via prefill for B=8 throughput benchmark.
        for sid in range(4, 8):
            adapter.alloc_slot(sid)
            adapter.execute_batch_plan(
                BatchPlan(
                    step_id=sid,
                    step_kind="prefill_chunk",
                    prefill_items=(
                        PrefillChunkItem(
                            request_id=f"p_{sid}",
                            slot_id=sid,
                            token_ids=tuple(prompt_ids_list[sid]),
                            start_pos=0,
                            is_last_chunk=True,
                            compute_logits=False,
                        ),
                    ),
                )
            )

        # 2. Clean Paired Throughput Benchmark (B=1, B=4, B=8, 3 warmup + 8 steady steps each).
        def _bench_batch(batch_b: int) -> dict[str, object]:
            sids = list(range(batch_b))
            cur_tids = [100 + s for s in sids]
            base_pos = [adapter._require_slot(s).seq_pos for s in sids]
            for w in range(3):
                runner.decode_batch_step(cur_tids, sids, [p + w for p in base_pos], pool=pool)
            step_times_ms: list[float] = []
            for st_i in range(8):
                t0 = time.perf_counter()
                r0 = bk.run_count
                lg_b = runner.decode_batch_step(cur_tids, sids, [p + 3 + st_i for p in base_pos], pool=pool)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert bk.run_count - r0 == 18
                step_times_ms.append(dt_ms)
                cur_tids = [int(torch.argmax(lg_b[i].float()).item()) for i in range(batch_b)]
            for idx, sid in enumerate(sids):
                adapter._require_slot(sid).seq_pos = base_pos[idx] + 3 + 8
            mean_ms = statistics.mean(step_times_ms)
            med_ms = statistics.median(step_times_ms)
            agg_tok_s = (batch_b * 1000.0) / mean_ms
            return {
                "batch_b": batch_b,
                "launches_per_batch_step": 18,
                "mean_batch_ms": mean_ms,
                "median_batch_ms": med_ms,
                "aggregate_tok_s": agg_tok_s,
                "per_req_tok_s": 1000.0 / mean_ms,
            }

        bench_b1 = _bench_batch(1)
        bench_b4 = _bench_batch(4)
        bench_b8 = _bench_batch(8)

        # 3. `[STRACE]` breakdown pass for B=4 and B=8 (4 steps each).
        bk.begin_strace_session(tmp_path / "p5_2_strace.log")
        try:
            def _bench_strace_b(batch_b: int) -> dict[str, object]:
                sids = list(range(batch_b))
                base_pos = [adapter._require_slot(s).seq_pos for s in sids]
                tids = [200 + s for s in sids]
                snap0 = bk.strace_snapshot()
                t0 = time.perf_counter()
                n_steps = 4
                for i in range(n_steps):
                    lg = runner.decode_batch_step(tids, sids, [p + i for p in base_pos], pool=pool)
                    tids = [int(torch.argmax(lg[j].float()).item()) for j in range(batch_b)]
                host_ms = ((time.perf_counter() - t0) * 1000.0) / n_steps
                diff = bk.strace_snapshot().diff(snap0)
                for idx, sid in enumerate(sids):
                    adapter._require_slot(sid).seq_pos = base_pos[idx] + n_steps
                return {
                    "batch_b": batch_b,
                    "invocations_per_step": diff.invocation_count / n_steps,
                    "host_step_ms": host_ms,
                    "device_wall_ms": diff.device_wall_us / (1000.0 * n_steps),
                    "aicore_wall_ms": diff.aicore_wall_us / (1000.0 * n_steps),
                    "dispatch_overhead_ms": diff.dispatch_overhead_us / (1000.0 * n_steps),
                    "sync_wait_ms": diff.sync_wait_us / (1000.0 * n_steps),
                }

            strace_b4 = _bench_strace_b(4)
            strace_b8 = _bench_strace_b(8)
        finally:
            bk.end_strace_session()

        b4_speedup_vs_b1 = float(bench_b4["aggregate_tok_s"]) / float(bench_b1["aggregate_tok_s"])
        b8_speedup_vs_b1 = float(bench_b8["aggregate_tok_s"]) / float(bench_b1["aggregate_tok_s"])
        report = {
            "max_slots": max_slots,
            "cids_total": int(bk.callable_resource_status()["active_registered_handles"] or 0),
            "batched_compile_ms": batched_compile_ms,
            "b4_parity_max_rel_l2": max(float(str(r["rel_l2"])) for r in parity_records),
            "b4_parity_min_cos": min(float(str(r["cos_sim"])) for r in parity_records),
            "b4_parity_records": parity_records,
            "bench_b1": bench_b1,
            "bench_b4": bench_b4,
            "bench_b8": bench_b8,
            "b4_vs_b1_speedup": b4_speedup_vs_b1,
            "b8_vs_b1_speedup": b8_speedup_vs_b1,
            "strace_b4": strace_b4,
            "strace_b8": strace_b8,
        }
        ev_root = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
        if ev_root:
            ev_dir = Path(ev_root)
            ev_dir.mkdir(parents=True, exist_ok=True)
            (ev_dir / "p5_2_batched_64l_report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
        print(f"[P5_2_64L_REPORT] {json.dumps(report, indent=2)}", flush=True)
        assert float(report["b4_parity_max_rel_l2"]) <= 1e-3
        assert b4_speedup_vs_b1 >= 2.0
        assert float(bench_b8["aggregate_tok_s"]) > float(bench_b4["aggregate_tok_s"])
    finally:
        if adapter is not None:
            adapter.close()
        else:
            runner.close()
        bk.close()
