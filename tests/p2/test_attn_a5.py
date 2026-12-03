"""CPU contract & Ascend950 PR NPU verification tests for P2 M1 Gated Full Attention."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.attn_block import (
    ATTN_PREFILL_CHUNK_TOKENS,
    PyPTOAttnBlock,
    validate_attn_a5_config,
)
from ail.backends.pypto.attn_runner import (
    AttnWeightHandles,
    PyPTOAttnRunner,
    alloc_attn_weight_handles,
    free_attn_weight_handles,
)
from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.contracts.backend import BackendTarget, BufferHandle, BufferSpec, ProgramSpec
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    InvalidBufferHandleError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.full_config import FROZEN_P2_THRESHOLDS, QWEN3_8_27B_FULL_CONFIG
from ail.models.qwen3_8_gdn.full_golden import (
    eval_tensor_metrics,
    full_attn_decode_step,
    full_attn_prefill,
)
from ail.models.qwen3_8_gdn.full_weights import make_synthetic_full_attn_weights
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_evidence_dir(tmp_path: Path | None = None) -> Path:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    base = cfg.evidence_dir
    if base is None:
        env_dir = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
        if env_dir:
            base = Path(env_dir)
    if base is None:
        base = tmp_path if tmp_path is not None else (REPO_ROOT / ".ail_evidence_tmp")
    out = base / "attn_a5"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _make_npu_backend(evidence_dir: Path) -> PyPTOBackend:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    target = BackendTarget(
        backend_type=cfg.backend_type,
        execution_mode="onboard",
        runtime_kind="tensormap_and_ringbuffer",
        device_id=cfg.logical_device_id,
    )
    return PyPTOBackend(
        target=target,
        compile_root=evidence_dir.parent / "build_output",
        save_kernels=True,
    )


def _make_x(t: int, hidden: int, *, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((t, hidden), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)


def _assert_metrics_within(
    label: str,
    actual: torch.Tensor,
    golden: torch.Tensor,
    *,
    rtol: float,
    atol: float,
    max_rel_l2: float,
    min_cos_sim: float,
) -> dict[str, Any]:
    m = eval_tensor_metrics(
        actual,
        golden,
        rtol=rtol,
        atol=atol,
        max_rel_l2=max_rel_l2,
        min_cos_sim=min_cos_sim,
    )
    assert m["nan_count"] == 0, f"{label}: nan_count={m['nan_count']}"
    assert m["inf_count"] == 0, f"{label}: inf_count={m['inf_count']}"
    assert m["passed"], f"{label}: metrics failed frozen thresholds: {m}"
    return m


# ---------------------------------------------------------------------------
# Lightweight CPU Fake Worker (strictly for CPU contract & wiring tests)
# ---------------------------------------------------------------------------


@dataclass
class _CpuFakeTensor:
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    tensor: torch.Tensor


class _CpuFakeParamInfo:
    def __init__(
        self,
        name: str,
        direction: str,
        shape: tuple[int, ...] | None,
        dtype: str,
    ) -> None:
        self.name = name
        self.direction = direction
        self.shape = shape
        self.dtype = dtype


class _CpuFakeCompiled:
    def __init__(self, output_dir: str, param_infos: tuple[_CpuFakeParamInfo, ...]) -> None:
        self.output_dir = output_dir
        self.platform = "a5"
        self.runtime_name = "tensormap_and_ringbuffer"
        self.chip_callable = object()
        self._param_infos = param_infos

    def _get_metadata(self) -> tuple[tuple[_CpuFakeParamInfo, ...], tuple[int, ...], tuple[Any, ...]]:
        out_idx = tuple(i for i, p in enumerate(self._param_infos) if p.direction == "Out")
        return self._param_infos, out_idx, ()


class _CpuFakeReg:
    def __init__(self, worker: _CpuFakeWorker, compiled: _CpuFakeCompiled) -> None:
        self._worker = worker
        self._compiled = compiled
        self.closed = False

    def unregister(self) -> None:
        self.closed = True

    def _mark_closed(self) -> None:
        self.closed = True

    def __call__(self, *args: Any) -> Any:
        return self._worker.run(self._compiled, *args)


class _CpuFakeWorker:
    def __init__(self, _target: BackendTarget, _runtime_name: str) -> None:
        self.aicpu_dlopen_count = 0
        self.host_dlopen_count = 0
        self._ptr_seq = 0x10000
        self._live: dict[int, _CpuFakeTensor] = {}
        self.run_records: list[tuple[str, tuple[int, ...]]] = []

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

    def run(self, compiled: _CpuFakeCompiled, *args: Any) -> None:
        ptrs = tuple(getattr(a, "data_ptr", 0) for a in args)
        self.run_records.append((compiled.output_dir, ptrs))

    def close(self) -> None:
        self._live.clear()


def _make_cpu_contract_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PyPTOBackend:
    """Create a CPU-only PyPTOBackend simulating metadata and BufferHandle swapping."""
    target = BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0)
    backend = PyPTOBackend(
        target=target,
        compile_root=tmp_path / "build",
        worker_factory=_CpuFakeWorker,
        save_kernels=False,
    )

    def fake_compile(
        spec: ProgramSpec,
        callable_fn: Any,
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> Any:
        del callable_fn, kwargs
        infos: list[_CpuFakeParamInfo] = []
        is_qkn = spec.kernel_name.startswith("attn_qk_norm_rope_kv_")
        tensor_indices = [
            i for i, a in enumerate(sample_args) if hasattr(a, "shape") and hasattr(a, "dtype")
        ]
        for idx, arg in enumerate(sample_args):
            if hasattr(arg, "shape") and hasattr(arg, "dtype"):
                if is_qkn:
                    # sample_args ends with (..., q_rot_out [Out], k_cache [InOut], v_cache [InOut])
                    if idx == tensor_indices[-3]:
                        direction = "Out"
                    elif idx in tensor_indices[-2:]:
                        direction = "InOut"
                    else:
                        direction = "In"
                else:
                    direction = "Out" if idx == len(sample_args) - 1 else "In"
                dtype_str = str(arg.dtype).replace("torch.", "")
                infos.append(_CpuFakeParamInfo(f"arg_{idx}", direction, tuple(arg.shape), dtype_str))
            else:
                infos.append(_CpuFakeParamInfo(f"scalar_{idx}", "In", None, "int32"))

        comp_dir = str(tmp_path / spec.program_id)
        compiled = _CpuFakeCompiled(comp_dir, tuple(infos))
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
            has_return=False,
        )
        return handle

    monkeypatch.setattr(backend, "compile", fake_compile)
    return backend


# ---------------------------------------------------------------------------
# CPU Tests (no NPU / no CANN)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_attn_config_and_alignment_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = QWEN3_8_27B_FULL_CONFIG
    validate_attn_a5_config(cfg)

    bad_rot = replace(cfg, partial_rotary_factor=24 / cfg.head_dim)
    with pytest.raises(UnsupportedShapeError, match="rotary_dim"):
        validate_attn_a5_config(bad_rot)

    bad_d = replace(cfg, head_dim=20, partial_rotary_factor=0.8)
    with pytest.raises(UnsupportedShapeError, match="head_dim"):
        validate_attn_a5_config(bad_d)

    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    try:
        with pytest.raises(CompilationError, match="tensormap_and_ringbuffer"):
            PyPTOAttnRunner(backend, cfg, runtime="legacy_static")
    finally:
        backend.close()


@pytest.mark.cpu
def test_kv_proj_shares_single_program_and_exposes_o_proj(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = PyPTOAttnRunner(backend, cfg, max_seq=256)
    try:
        p_pref = runner.block.prepare_prefill(chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS, max_seq=256)
        p_dec = runner.block.prepare_decode(max_seq=256)

        assert runner.registered_program_count() == 10
        assert runner.registered_program_count() <= MAX_REGISTERED_CALLABLE_IDS
        assert p_pref.kv_proj is not None
        assert p_dec.kv_proj is not None
        assert p_pref.kv_proj.program_id != p_dec.kv_proj.program_id
        assert runner.o_proj_program("prefill").program_id == p_pref.o_proj.program_id
        assert runner.o_proj_program("decode").program_id == p_dec.o_proj.program_id

        # Inject shared o_proj programs into a second runner -> zero duplicate o_proj compilations
        runner2 = PyPTOAttnRunner(
            backend,
            cfg,
            max_seq=256,
            o_proj_prefill_program=runner.o_proj_program("prefill"),
            o_proj_decode_program=runner.o_proj_program("decode"),
        )
        try:
            runner2.prepare_prefill()
            runner2.prepare_decode()
            assert runner2.o_proj_program("prefill") is runner.o_proj_program("prefill")
            assert runner2.o_proj_program("decode") is runner.o_proj_program("decode")
            assert len(backend._programs) == 10
            assert int(backend.stats()["aicpu_dlopen_count"]) == 10
        finally:
            runner2.close()
    finally:
        runner.close()
        backend.close()


@pytest.mark.cpu
def test_cross_layer_sharing_and_arbitrary_t_chunking_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = PyPTOAttnRunner(backend, cfg, max_seq=256, chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS)
    w_l0_cpu = make_synthetic_full_attn_weights(cfg, seed=101)
    w_l1_cpu = make_synthetic_full_attn_weights(cfg, seed=202)
    w_l0 = alloc_attn_weight_handles(backend, w_l0_cpu, cfg)
    w_l1 = alloc_attn_weight_handles(backend, w_l1_cpu, cfg)
    kv_spec = BufferSpec((256, cfg.num_key_value_heads, cfg.head_dim), "bf16", "state", zero_init=True)
    kc0 = backend.alloc_buffer(kv_spec)
    vc0 = backend.alloc_buffer(kv_spec)
    kc1 = backend.alloc_buffer(kv_spec)
    vc1 = backend.alloc_buffer(kv_spec)
    try:
        runner.prepare_prefill(chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS, max_seq=256)
        runner.prepare_decode(max_seq=256)
        dlopen_after_prepare = backend.stats()["aicpu_dlopen_count"]
        prog_count_after_prepare = runner.registered_program_count()
        assert prog_count_after_prepare == 10

        # Run arbitrary T values including tail-chunk T=130 on Layer 0 and Layer 1
        _, r_t1 = runner.forward_prefill(_make_x(1, cfg.hidden_size, seed=1), weights=w_l0, k_cache=kc0, v_cache=vc0, seq_pos=0)
        assert r_t1.metadata["num_chunks"] == 1
        _, r_t17 = runner.forward_prefill(_make_x(17, cfg.hidden_size, seed=2), weights=w_l1, k_cache=kc1, v_cache=vc1, seq_pos=0)
        assert r_t17.metadata["num_chunks"] == 1
        _, r_t130 = runner.forward_prefill(_make_x(130, cfg.hidden_size, seed=3), weights=w_l0, k_cache=kc0, v_cache=vc0, seq_pos=1)
        assert r_t130.metadata["num_chunks"] == 3

        # Decode on both layers must NOT trigger any new program compilations/registrations
        runner.forward_decode_step(_make_x(1, cfg.hidden_size, seed=4), weights=w_l0, k_cache=kc0, v_cache=vc0, seq_pos=131)
        runner.forward_decode_step(_make_x(1, cfg.hidden_size, seed=5), weights=w_l1, k_cache=kc1, v_cache=vc1, seq_pos=17)

        assert runner.registered_program_count() == prog_count_after_prepare
        assert backend.stats()["aicpu_dlopen_count"] == dlopen_after_prepare

        # Confirm k_proj and v_proj executed through the SAME kv_proj program dir with different weight ptrs
        kv_dir = str(
            tmp_path
            / runner.block.prepare_prefill(
                chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS, max_seq=256
            ).kv_proj.program_id
        )
        kv_calls = [rec for rec in backend._worker.run_records if rec[0] == kv_dir]
        # Layer 0 (T=1: 2 calls + T=130 3 chunks: 6 calls) + Layer 1 (T=17: 2 calls) = 10 calls
        assert len(kv_calls) == 10
        weight_ptrs_seen = {ptrs[1] for _, ptrs in kv_calls}
        assert len(weight_ptrs_seen) == 4  # k_l0, v_l0, k_l1, v_l1
    finally:
        for h in (kc0, vc0, kc1, vc1):
            if h.is_valid:
                backend.free_buffer(h)
        free_attn_weight_handles(backend, w_l0)
        free_attn_weight_handles(backend, w_l1)
        runner.close()
        backend.close()


@pytest.mark.cpu
def test_capacity_overflow_reset_and_slot_invalidation_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    cfg = QWEN3_8_27B_FULL_CONFIG
    w_cpu = make_synthetic_full_attn_weights(cfg, seed=77)
    runner = PyPTOAttnRunner(backend, cfg, weights=w_cpu, max_seq=16)
    try:
        sid = runner.alloc_slot(max_seq=16)
        runner.prefill(sid, _make_x(15, cfg.hidden_size, seed=10))
        assert runner.slot_metadata(sid).seq_pos == 15
        runner.decode_step(sid, _make_x(1, cfg.hidden_size, seed=11))
        assert runner.slot_metadata(sid).seq_pos == 16

        # Capacity overflow must invalidate slot and prevent further use until reset_slot()
        with pytest.raises(UnsupportedShapeError, match="capacity"):
            runner.decode_step(sid, _make_x(1, cfg.hidden_size, seed=12))
        meta = runner.slot_metadata(sid)
        assert not meta.is_valid
        assert meta.invalid_reason is not None

        with pytest.raises(BackendError, match="invalidated"):
            runner.prefill(sid, _make_x(1, cfg.hidden_size, seed=13))

        runner.reset_slot(sid)
        assert runner.slot_metadata(sid).is_valid
        assert runner.slot_metadata(sid).seq_pos == 0

        runner.free_slot(sid)
        with pytest.raises(InvalidBufferHandleError):
            runner.slot_metadata(sid)

        # Poison propagation
        backend._poisoned = True
        backend._poison_reason = "simulated fault"
        with pytest.raises(DevicePoisonedError):
            runner.alloc_slot()
    finally:
        runner.close()
        backend.close()


# ---------------------------------------------------------------------------
# Ascend950 PR NPU Tests (AgentGates guarded)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def npu_env() -> tuple[PyPTOBackend, Path]:
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip():
        pytest.skip("ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)")
    ev_dir = _resolve_evidence_dir()
    backend = _make_npu_backend(ev_dir)
    try:
        yield backend, ev_dir
    finally:
        backend.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p2_attn_prefill_shapes_and_golden(npu_env: tuple[PyPTOBackend, Path]) -> None:
    backend, ev_dir = npu_env
    cfg = QWEN3_8_27B_FULL_CONFIG
    th = FROZEN_P2_THRESHOLDS
    weights = make_synthetic_full_attn_weights(cfg, seed=20261203)
    max_seq = 192
    runner = PyPTOAttnRunner(
        backend, cfg, weights=weights, max_seq=max_seq, chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS
    )
    metrics_report: dict[str, Any] = {"prefill_cases": {}}

    try:
        runner.prepare_prefill(chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS, max_seq=max_seq)
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        prog_base = runner.registered_program_count()
        assert prog_base <= MAX_REGISTERED_CALLABLE_IDS

        sid = runner.alloc_slot(max_seq=max_seq)
        for t_len in (1, 17, 19, 64, 128, 130):
            runner.reset_slot(sid)
            x = _make_x(t_len, cfg.hidden_size, seed=3000 + t_len)
            k_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            v_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            y_ref, k_ref, v_ref = full_attn_prefill(x, weights, cfg, k_ref, v_ref, seq_pos=0)

            y_dev, res = runner.prefill(sid, x)
            assert isinstance(y_dev, torch.Tensor)
            k_dev, v_dev = runner.get_slot_kv_cache(sid)

            m_out = _assert_metrics_within(
                f"prefill_T{t_len}_out",
                y_dev,
                y_ref,
                rtol=th.rtol,
                atol=th.atol,
                max_rel_l2=th.prefill_max_rel_l2,
                min_cos_sim=th.prefill_min_cos,
            )
            m_k = _assert_metrics_within(
                f"prefill_T{t_len}_k_cache",
                k_dev[:t_len],
                k_ref[:t_len],
                rtol=th.rtol,
                atol=th.atol,
                max_rel_l2=th.prefill_max_rel_l2,
                min_cos_sim=th.prefill_min_cos,
            )
            m_v = _assert_metrics_within(
                f"prefill_T{t_len}_v_cache",
                v_dev[:t_len],
                v_ref[:t_len],
                rtol=th.rtol,
                atol=th.atol,
                max_rel_l2=th.prefill_max_rel_l2,
                min_cos_sim=th.prefill_min_cos,
            )
            # Trailing unused KV cache rows must remain exact zero
            assert torch.count_nonzero(k_dev[t_len:]).item() == 0
            assert torch.count_nonzero(v_dev[t_len:]).item() == 0
            assert res.metadata["seq_pos"] == t_len
            metrics_report["prefill_cases"][f"T={t_len}"] = {
                "out": m_out,
                "k_cache": m_k,
                "v_cache": m_v,
                "num_chunks": res.metadata["num_chunks"],
            }

        # Non-zero initial KV offset case (pos_offset=19 -> append T=17)
        runner.reset_slot(sid)
        k_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        v_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        x_p0 = _make_x(19, cfg.hidden_size, seed=4101)
        _, k_ref, v_ref = full_attn_prefill(x_p0, weights, cfg, k_ref, v_ref, seq_pos=0)
        runner.prefill(sid, x_p0)
        x_p1 = _make_x(17, cfg.hidden_size, seed=4102)
        y_ref_off, k_ref, v_ref = full_attn_prefill(x_p1, weights, cfg, k_ref, v_ref, seq_pos=19)
        y_dev_off, res_off = runner.prefill(sid, x_p1)
        assert isinstance(y_dev_off, torch.Tensor)
        assert res_off.metadata["seq_pos"] == 36
        m_off = _assert_metrics_within(
            "prefill_pos_offset_19_T17",
            y_dev_off,
            y_ref_off,
            rtol=th.rtol,
            atol=th.atol,
            max_rel_l2=th.prefill_max_rel_l2,
            min_cos_sim=th.prefill_min_cos,
        )
        metrics_report["prefill_cases"]["pos_offset=19_T=17"] = m_off

        assert runner.registered_program_count() == prog_base
        assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        (ev_dir / "prefill_metrics.json").write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")
    finally:
        runner.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p2_attn_prefill_then_multistep_decode(npu_env: tuple[PyPTOBackend, Path]) -> None:
    backend, ev_dir = npu_env
    cfg = QWEN3_8_27B_FULL_CONFIG
    th = FROZEN_P2_THRESHOLDS
    weights = make_synthetic_full_attn_weights(cfg, seed=20261204)
    max_seq = 192
    runner = PyPTOAttnRunner(
        backend, cfg, weights=weights, max_seq=max_seq, chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS
    )
    decode_report: dict[str, Any] = {"steps": [], "kv_tile_cross": []}

    try:
        runner.prepare_prefill(chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS, max_seq=max_seq)
        runner.prepare_decode(max_seq=max_seq)
        assert runner.registered_program_count() == 10
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])

        # Case A: Prefill T=19 followed by 18 continuous T=1 decode steps (seq_pos 19..36)
        sid = runner.alloc_slot(max_seq=max_seq)
        k_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        v_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        x_pref = _make_x(19, cfg.hidden_size, seed=5001)
        y_pref_ref, k_ref, v_ref = full_attn_prefill(x_pref, weights, cfg, k_ref, v_ref, seq_pos=0)
        y_pref_dev, _ = runner.prefill(sid, x_pref)
        assert isinstance(y_pref_dev, torch.Tensor)
        _assert_metrics_within(
            "decode_suite_prefill_T19",
            y_pref_dev,
            y_pref_ref,
            rtol=th.rtol,
            atol=th.atol,
            max_rel_l2=th.prefill_max_rel_l2,
            min_cos_sim=th.prefill_min_cos,
        )

        for step in range(18):
            seq_pos = 19 + step
            x_step = _make_x(1, cfg.hidden_size, seed=5100 + step)
            y_ref, k_ref, v_ref = full_attn_decode_step(
                x_step, weights, cfg, k_ref, v_ref, seq_pos=seq_pos
            )
            y_dev, res = runner.decode_step(sid, x_step)
            assert isinstance(y_dev, torch.Tensor)
            assert res.metadata["seq_pos"] == seq_pos + 1
            m_step = _assert_metrics_within(
                f"decode_step_pos_{seq_pos}",
                y_dev,
                y_ref,
                rtol=th.rtol,
                atol=th.atol,
                max_rel_l2=th.decode_step_max_rel_l2,
                min_cos_sim=th.decode_step_min_cos,
            )
            decode_report["steps"].append({"seq_pos": seq_pos, **m_step})

        k_dev, v_dev = runner.get_slot_kv_cache(sid)
        _assert_metrics_within(
            "decode_37_k_cache",
            k_dev[:37],
            k_ref[:37],
            rtol=th.rtol,
            atol=th.atol,
            max_rel_l2=th.multi_step_max_rel_l2,
            min_cos_sim=th.multi_step_min_cos,
        )
        _assert_metrics_within(
            "decode_37_v_cache",
            v_dev[:37],
            v_ref[:37],
            rtol=th.rtol,
            atol=th.atol,
            max_rel_l2=th.multi_step_max_rel_l2,
            min_cos_sim=th.multi_step_min_cos,
        )

        # Case B: Larger effective KV length crossing KV_TILE=64 boundary (Prefill T=70 + 4 Decode steps)
        runner.reset_slot(sid)
        k_ref2 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        v_ref2 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        x_pref2 = _make_x(70, cfg.hidden_size, seed=6001)
        y_pref2_ref, k_ref2, v_ref2 = full_attn_prefill(x_pref2, weights, cfg, k_ref2, v_ref2, seq_pos=0)
        y_pref2_dev, _ = runner.prefill(sid, x_pref2)
        assert isinstance(y_pref2_dev, torch.Tensor)
        _assert_metrics_within(
            "kv_tile_cross_prefill_T70",
            y_pref2_dev,
            y_pref2_ref,
            rtol=th.rtol,
            atol=th.atol,
            max_rel_l2=th.prefill_max_rel_l2,
            min_cos_sim=th.prefill_min_cos,
        )
        for step in range(4):
            seq_pos = 70 + step
            x_step = _make_x(1, cfg.hidden_size, seed=6100 + step)
            y_ref, k_ref2, v_ref2 = full_attn_decode_step(
                x_step, weights, cfg, k_ref2, v_ref2, seq_pos=seq_pos
            )
            y_dev, _ = runner.decode_step(sid, x_step)
            assert isinstance(y_dev, torch.Tensor)
            m_cross = _assert_metrics_within(
                f"kv_tile_cross_decode_{seq_pos}",
                y_dev,
                y_ref,
                rtol=th.rtol,
                atol=th.atol,
                max_rel_l2=th.decode_step_max_rel_l2,
                min_cos_sim=th.decode_step_min_cos,
            )
            decode_report["kv_tile_cross"].append({"seq_pos": seq_pos, **m_cross})

        assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        (ev_dir / "decode_metrics.json").write_text(json.dumps(decode_report, indent=2), encoding="utf-8")
    finally:
        runner.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p2_attn_cross_layer_sharing_and_capacity(npu_env: tuple[PyPTOBackend, Path]) -> None:
    backend, ev_dir = npu_env
    cfg = QWEN3_8_27B_FULL_CONFIG
    th = FROZEN_P2_THRESHOLDS
    w_l0_cpu = make_synthetic_full_attn_weights(cfg, seed=7001)
    w_l1_cpu = make_synthetic_full_attn_weights(cfg, seed=7002)
    w_l0 = alloc_attn_weight_handles(backend, w_l0_cpu, cfg)
    w_l1 = alloc_attn_weight_handles(backend, w_l1_cpu, cfg)
    max_seq = 192
    runner = PyPTOAttnRunner(backend, cfg, max_seq=max_seq, chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS)
    cross_report: dict[str, Any] = {}

    try:
        runner.prepare_prefill(chunk_tokens=ATTN_PREFILL_CHUNK_TOKENS, max_seq=max_seq)
        runner.prepare_decode(max_seq=max_seq)
        prog_ids_before = sorted(runner.registered_programs().keys())
        dlopen_before = int(backend.stats()["aicpu_dlopen_count"])
        assert len(prog_ids_before) == 10

        sid_l0 = runner.alloc_slot(max_seq=max_seq)
        sid_l1 = runner.alloc_slot(max_seq=max_seq)

        k0_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        v0_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        k1_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        v1_ref = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)

        x0 = _make_x(19, cfg.hidden_size, seed=7101)
        x1 = _make_x(19, cfg.hidden_size, seed=7102)
        y0_ref, k0_ref, v0_ref = full_attn_prefill(x0, w_l0_cpu, cfg, k0_ref, v0_ref, seq_pos=0)
        y1_ref, k1_ref, v1_ref = full_attn_prefill(x1, w_l1_cpu, cfg, k1_ref, v1_ref, seq_pos=0)

        y0_dev, _ = runner.prefill(sid_l0, x0, weights=w_l0)
        y1_dev, _ = runner.prefill(sid_l1, x1, weights=w_l1)
        assert isinstance(y0_dev, torch.Tensor)
        assert isinstance(y1_dev, torch.Tensor)
        cross_report["l0_prefill"] = _assert_metrics_within(
            "cross_l0_prefill",
            y0_dev,
            y0_ref,
            rtol=th.rtol,
            atol=th.atol,
            max_rel_l2=th.prefill_max_rel_l2,
            min_cos_sim=th.prefill_min_cos,
        )
        cross_report["l1_prefill"] = _assert_metrics_within(
            "cross_l1_prefill",
            y1_dev,
            y1_ref,
            rtol=th.rtol,
            atol=th.atol,
            max_rel_l2=th.prefill_max_rel_l2,
            min_cos_sim=th.prefill_min_cos,
        )

        # Interleaved decode steps on Layer 0 and Layer 1 with identical compiled programs
        for step in range(4):
            pos = 19 + step
            xs0 = _make_x(1, cfg.hidden_size, seed=7200 + step)
            xs1 = _make_x(1, cfg.hidden_size, seed=7300 + step)
            d0_ref, k0_ref, v0_ref = full_attn_decode_step(xs0, w_l0_cpu, cfg, k0_ref, v0_ref, seq_pos=pos)
            d1_ref, k1_ref, v1_ref = full_attn_decode_step(xs1, w_l1_cpu, cfg, k1_ref, v1_ref, seq_pos=pos)
            d0_dev, _ = runner.decode_step(sid_l0, xs0, weights=w_l0)
            d1_dev, _ = runner.decode_step(sid_l1, xs1, weights=w_l1)
            assert isinstance(d0_dev, torch.Tensor)
            assert isinstance(d1_dev, torch.Tensor)
            cross_report[f"l0_decode_{pos}"] = _assert_metrics_within(
                f"cross_l0_decode_{pos}",
                d0_dev,
                d0_ref,
                rtol=th.rtol,
                atol=th.atol,
                max_rel_l2=th.decode_step_max_rel_l2,
                min_cos_sim=th.decode_step_min_cos,
            )
            cross_report[f"l1_decode_{pos}"] = _assert_metrics_within(
                f"cross_l1_decode_{pos}",
                d1_dev,
                d1_ref,
                rtol=th.rtol,
                atol=th.atol,
                max_rel_l2=th.decode_step_max_rel_l2,
                min_cos_sim=th.decode_step_min_cos,
            )

        assert sorted(runner.registered_programs().keys()) == prog_ids_before
        assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_before
        assert runner.o_proj_program("prefill").is_registered
        assert runner.o_proj_program("decode").is_registered

        # Capacity overflow -> slot invalidation -> reset recovery
        with pytest.raises(UnsupportedShapeError, match="capacity"):
            runner.prefill(sid_l0, _make_x(max_seq, cfg.hidden_size, seed=7400), weights=w_l0)
        assert not runner.slot_metadata(sid_l0).is_valid
        runner.reset_slot(sid_l0)
        assert runner.slot_metadata(sid_l0).is_valid
        assert runner.slot_metadata(sid_l0).seq_pos == 0

        cross_report["callable_count"] = len(prog_ids_before)
        cross_report["program_ids"] = prog_ids_before
        (ev_dir / "cross_layer_metrics.json").write_text(json.dumps(cross_report, indent=2), encoding="utf-8")
    finally:
        free_attn_weight_handles(backend, w_l0)
        free_attn_weight_handles(backend, w_l1)
        runner.close()
