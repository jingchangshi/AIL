"""CPU and Ascend950 PR NPU tests for P1.3 GDN BF16 projections, gated_rmsnorm, and PyPTOGdnRunner."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import weakref

import pytest
import torch

from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.gdn_block import (
    describe_linear_tiling,
    evaluate_block_metrics,
    make_bf16_linear_kernel,
    make_gated_rmsnorm_kernel,
    make_in_proj_ab_kernel,
    make_out_proj_kernel,
)
from ail.backends.pypto.gdn_decode import (
    _COMPILED_PROGRAM_CACHE as _DECODE_PROGRAM_CACHE,
    PyPTOGdnDecode,
)
from ail.backends.pypto.gdn_prefill import (
    _COMPILED_PROGRAM_CACHE as _PREFILL_PROGRAM_CACHE,
    PyPTOGdnPrefill,
)
from ail.backends.pypto.gdn_runner import (
    _RUNNER_PROGRAM_CACHE,
    PyPTOGdnRunner,
)
from ail.contracts.backend import BackendTarget, BufferSpec, ExecutionResult, ProgramSpec
from ail.contracts.errors import (
    CompilationError,
    DevicePoisonedError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn import (
    QWEN3_8_27B_GDN_CONFIG,
    GdnRequestState,
    expected_gdn_weight_specs,
    gdn_block_decode_step,
    gdn_block_prefill,
    gated_rmsnorm as golden_gated_rmsnorm,
    load_gdn_layer_weights,
    make_synthetic_gdn_weights,
    make_test_gdn_config,
)
from ail.models.qwen3_8_gdn.golden import (
    _linear as golden_linear,
    delta_rule_decode_step,
    delta_rule_prefill_chunked,
    qk_norm_and_gates,
    short_conv_decode_step,
    short_conv_prefill,
)
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_real_layer0_paths() -> tuple[Path, Path]:
    env_dir = os.environ.get("AIL_GDN_WEIGHTS_DIR", "").strip()
    base = Path(env_dir) if env_dir else (REPO_ROOT.parent / ".ail_weights" / "qwen3_8_27b")
    return base / "linear_attn_layer0.pt", base / "linear_attn_layer0.manifest.json"


def _resolve_evidence_dir(tmp_path: Path | None = None) -> Path:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    base = cfg.evidence_dir
    if base is None:
        env_dir = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
        if env_dir:
            base = Path(env_dir)
    if base is None:
        base = tmp_path if tmp_path is not None else (REPO_ROOT / ".ail_evidence_tmp")
    out = base / "gdn"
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
    def __init__(self, name: str, direction: str, shape: tuple[int, ...] | None, dtype: str) -> None:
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
        del compiled, args

    def close(self) -> None:
        self._live.clear()


def _make_cpu_contract_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PyPTOBackend:
    """Create a CPU-only PyPTOBackend without loading CANN or compiling via ptoas."""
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
        infos = []
        for idx, arg in enumerate(sample_args):
            if hasattr(arg, "shape") and hasattr(arg, "dtype"):
                direction = "Out" if idx == len(sample_args) - 1 else "In"
                dtype_str = str(arg.dtype).replace("torch.", "")
                infos.append(_CpuFakeParamInfo(f"arg_{idx}", direction, tuple(arg.shape), dtype_str))
        comp_dir = str(tmp_path / spec.program_id)
        compiled = _CpuFakeCompiled(comp_dir, tuple(infos))
        from ail.backends.pypto.handles import PyPTOCompiledProgramHandle, _ProgramRecord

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
            output_indices=(len(infos) - 1,),
            has_return=False,
        )
        return handle

    monkeypatch.setattr(backend, "compile", fake_compile)
    return backend


# ---------------------------------------------------------------------------
# CPU Tests (no NPU / no CANN)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_p1_real_layer0_weights_manifest_and_integrity() -> None:
    pt_path, manifest_path = _resolve_real_layer0_paths()
    if not pt_path.is_file() or not manifest_path.is_file():
        pytest.skip(f"Real Layer 0 slice not present at {pt_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["repo"] == "Qwen/Qwen3.8-27B"
    assert manifest["revision"] == "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    assert manifest["layer"] == 0
    assert manifest["mixer"] == "linear_attn"
    actual_sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    assert actual_sha == manifest["outputSha256"]

    cfg = QWEN3_8_27B_GDN_CONFIG
    weights = load_gdn_layer_weights(pt_path, cfg, strict_bf16=True)
    specs = {s.name: s for s in expected_gdn_weight_specs(cfg)}
    weight_dict = weights.as_dict()
    assert len(weight_dict) == 9
    total_bytes = 0
    for name, tensor in weight_dict.items():
        spec = specs[name]
        assert tuple(tensor.shape) == spec.shape
        assert tensor.dtype == torch.bfloat16
        assert bool(tensor.isfinite().all().item())
        total_bytes += tensor.numel() * tensor.element_size()
    assert total_bytes == manifest["totalTensorBytes"] == 231_752_128


@pytest.mark.cpu
def test_p1_gdn_block_tiling_and_contract_validation() -> None:
    t1 = describe_linear_tiling(1, 5120, 10240)
    assert t1["is_decode_t1"] is True
    assert t1["physical_box_mn"] == (16, 10240)
    assert t1["padding_rows"] == 15
    assert t1["local_slot_num_omitted"] is True
    assert t1["cross_core_slot_num"] == 1

    t19 = describe_linear_tiling(19, 6144, 5120)
    assert t19["is_decode_t1"] is False
    assert t19["physical_box_mn"] == (32, 5120)
    assert t19["padding_rows"] == 13
    assert t19["local_slot_num_omitted"] is True

    t128 = describe_linear_tiling(128, 6144, 5120)
    assert t128["aligned_mn"] is True
    assert t128["padding_rows"] == 0
    assert t128["padding_cols"] == 0

    with pytest.raises(UnsupportedShapeError):
        make_bf16_linear_kernel(16, 20, 64)
    with pytest.raises(UnsupportedShapeError):
        make_bf16_linear_kernel(16, 64, 1)
    with pytest.raises(UnsupportedShapeError):
        make_bf16_linear_kernel(16, 64, 64, out_dtype="fp16")
    with pytest.raises(UnsupportedShapeError):
        make_gated_rmsnorm_kernel(1, 6, 4)
    with pytest.raises(UnsupportedShapeError):
        make_gated_rmsnorm_kernel(1, 8, 8)
    with pytest.raises(UnsupportedShapeError):
        make_gated_rmsnorm_kernel(1, 8, 24)
    with pytest.raises(UnsupportedShapeError):
        make_gated_rmsnorm_kernel(0, 6, 16)
    with pytest.raises(UnsupportedShapeError):
        make_gated_rmsnorm_kernel(1, 6, 16, eps=0.0)


@pytest.mark.cpu
def test_p1_runner_residency_slot_lifecycle_reset_and_poison_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = make_test_gdn_config()
    weights = make_synthetic_gdn_weights(cfg, seed=77)
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)

    class _GoldenPrefillCore:
        out_dtype = "bf16"

        def prepare(self, seq_len: int) -> None:
            self.prepared = seq_len

        def run_prefill_core(
            self,
            *,
            qkv_raw: Any,
            a_proj: Any,
            b_proj: Any,
            conv1d_weight: Any,
            a_log: Any,
            dt_bias: Any,
            conv_state: Any,
            recurrent_state: Any,
            out_o: Any,
            seq_len: int,
        ) -> ExecutionResult:
            qkv_t = backend.copy_d2h(qkv_raw)
            a_t = backend.copy_d2h(a_proj)
            b_t = backend.copy_d2h(b_proj)
            cw_t = backend.copy_d2h(conv1d_weight)
            al_t = backend.copy_d2h(a_log)
            dt_t = backend.copy_d2h(dt_bias)
            cs_t = backend.copy_d2h(conv_state)
            rs_t = backend.copy_d2h(recurrent_state)

            qkv_c, next_cs = short_conv_prefill(qkv_t, cw_t, initial_conv_state=cs_t, compute_dtype=torch.float64)
            key_w = cfg.key_width
            q_r, k_r, v_r = torch.split(qkv_c, [key_w, key_w, cfg.value_width], dim=-1)
            q, k, beta, g = qk_norm_and_gates(
                q_r.reshape(seq_len, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
                k_r.reshape(seq_len, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
                a_t,
                b_t,
                al_t,
                dt_t,
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            o, next_rs = delta_rule_prefill_chunked(
                q,
                k,
                v_r.reshape(seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                beta,
                g,
                chunk_size=cfg.chunk_size,
                initial_state=rs_t,
                compute_dtype=torch.float64,
            )
            backend.copy_h2d(conv_state, next_cs.float())
            backend.copy_h2d(recurrent_state, next_rs.float())
            backend.copy_h2d(out_o, o.reshape(seq_len, cfg.value_width).to(torch.bfloat16))
            return ExecutionResult({}, 0.1, None, 0, 0)

    class _GoldenDecodeCore:
        out_dtype = "bf16"

        def prepare(self) -> None:
            self.prepared = True

        def run_decode_step(
            self,
            *,
            qkv_raw: Any,
            a_proj: Any,
            b_proj: Any,
            conv1d_weight: Any,
            a_log: Any,
            dt_bias: Any,
            conv_state: Any,
            recurrent_state: Any,
            out_o: Any,
        ) -> ExecutionResult:
            qkv_t = backend.copy_d2h(qkv_raw)
            a_t = backend.copy_d2h(a_proj)
            b_t = backend.copy_d2h(b_proj)
            cw_t = backend.copy_d2h(conv1d_weight)
            al_t = backend.copy_d2h(a_log)
            dt_t = backend.copy_d2h(dt_bias)
            cs_t = backend.copy_d2h(conv_state)
            rs_t = backend.copy_d2h(recurrent_state)

            qkv_c, next_cs = short_conv_decode_step(qkv_t, cw_t, cs_t, compute_dtype=torch.float64)
            key_w = cfg.key_width
            q_r, k_r, v_r = torch.split(qkv_c, [key_w, key_w, cfg.value_width], dim=-1)
            q, k, beta, g = qk_norm_and_gates(
                q_r.reshape(1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
                k_r.reshape(1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
                a_t,
                b_t,
                al_t,
                dt_t,
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            o, next_rs = delta_rule_decode_step(
                q,
                k,
                v_r.reshape(1, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                beta,
                g,
                rs_t,
                compute_dtype=torch.float64,
            )
            backend.copy_h2d(conv_state, next_cs.float())
            backend.copy_h2d(recurrent_state, next_rs.float())
            backend.copy_h2d(out_o, o.reshape(1, cfg.value_width).to(torch.bfloat16))
            return ExecutionResult({}, 0.1, None, 0, 0)

    # Mocked compute execution of stage kernels on _CpuFakeWorker using golden math
    def fake_run(prog: Any, inputs: Any, outputs: Any = None) -> ExecutionResult:
        pid = prog.program_id
        if "in_proj_qkv" in pid:
            x = backend.copy_d2h(inputs[0])
            w = backend.copy_d2h(inputs[1])
            backend.copy_h2d(outputs[0], golden_linear(x, w, torch.float64).to(torch.bfloat16))
        elif "in_proj_z" in pid:
            x = backend.copy_d2h(inputs[0])
            w = backend.copy_d2h(inputs[1])
            backend.copy_h2d(outputs[0], golden_linear(x, w, torch.float64).to(torch.bfloat16))
        elif "in_proj_a" in pid:
            x = backend.copy_d2h(inputs[0])
            w = backend.copy_d2h(inputs[1])
            backend.copy_h2d(outputs[0], golden_linear(x, w, torch.float64).to(torch.bfloat16))
        elif "in_proj_b" in pid:
            x = backend.copy_d2h(inputs[0])
            w = backend.copy_d2h(inputs[1])
            backend.copy_h2d(outputs[0], golden_linear(x, w, torch.float64).to(torch.bfloat16))
        elif "gated_rmsnorm" in pid:
            o = backend.copy_d2h(inputs[0]).reshape(-1, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            z = backend.copy_d2h(inputs[1]).reshape(-1, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            nw = backend.copy_d2h(inputs[2])
            y = golden_gated_rmsnorm(o, z, nw, eps=cfg.rms_norm_eps, compute_dtype=torch.float64)
            backend.copy_h2d(outputs[0], y.reshape(-1, cfg.value_width).to(torch.bfloat16))
        elif "out_proj" in pid:
            y = backend.copy_d2h(inputs[0])
            w = backend.copy_d2h(inputs[1])
            backend.copy_h2d(outputs[0], golden_linear(y, w, torch.float64).to(torch.bfloat16))
        return ExecutionResult({}, 0.1, None, 0, 0)

    monkeypatch.setattr(backend, "run", fake_run)

    runner = PyPTOGdnRunner(
        backend,
        cfg,
        weights,
        prefill_core=_GoldenPrefillCore(),
        decode_core=_GoldenDecodeCore(),
    )
    try:
        expected_weight_bytes = sum(t.numel() * t.element_size() for t in weights.as_dict().values())
        assert runner.init_weight_h2d_bytes == expected_weight_bytes

        s0 = runner.alloc_slot(0)
        s1 = runner.alloc_slot(1)
        x_p = _make_x(5, cfg.hidden_size, seed=11)
        x_d = _make_x(1, cfg.hidden_size, seed=12)

        out0, _ = runner.prefill(s0, x_p)
        out0_d, _ = runner.decode_step(s0, x_d)
        ref_s0 = GdnRequestState.zeros(cfg, slot_id=0)
        ref_out_p, ref_s0 = gdn_block_prefill(x_p, weights, cfg, ref_s0, compute_dtype=torch.float64)
        ref_out_d, ref_s0 = gdn_block_decode_step(x_d, weights, cfg, ref_s0, compute_dtype=torch.float64)
        torch.testing.assert_close(out0.float(), ref_out_p.float(), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(out0_d.float(), ref_out_d.float(), rtol=3e-2, atol=3e-2)

        snap0 = runner.get_slot_state(s0)
        torch.testing.assert_close(snap0.recurrent_state, ref_s0.recurrent_state.float(), rtol=3e-2, atol=3e-2)
        snap1 = runner.get_slot_state(s1)
        assert float(snap1.recurrent_state.abs().max()) == 0.0

        # Reset slot 0 -> zeros, slot 1 unaffected
        runner.reset_slot(s0)
        snap0_reset = runner.get_slot_state(s0)
        assert snap0_reset.seq_pos == 0
        assert float(snap0_reset.recurrent_state.abs().max()) == 0.0

        # Bad decode shape invalidates slot 1
        with pytest.raises(UnsupportedShapeError, match="shape"):
            runner.decode_step(s1, torch.zeros((2, cfg.hidden_size), dtype=torch.bfloat16))
        assert runner.slot_metadata(s1)["is_valid"] is False
        with pytest.raises(RuntimeError, match="invalidated"):
            runner.decode_step(s1, x_d)
        runner.reset_slot(s1)
        assert runner.slot_metadata(s1)["is_valid"] is True

        # Backend poisoning surfaces DevicePoisonedError on runner
        backend._poison(RuntimeError("simulated fault"))
        with pytest.raises(DevicePoisonedError):
            runner.decode_step(s0, x_d)
        with pytest.raises(DevicePoisonedError):
            runner.alloc_slot()
    finally:
        runner.close()
        backend.close()


@pytest.mark.cpu
def test_p1_runner_unmerged_core_guard_raises_explicit_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg_small = make_test_gdn_config()
    weights_small = make_synthetic_gdn_weights(cfg_small, seed=18)
    cfg_full = make_test_gdn_config(
        hidden_size=256,
        num_value_heads=16,
        num_key_heads=8,
        key_head_dim=32,
        value_head_dim=32,
        conv_kernel_dim=4,
        chunk_size=16,
    )
    weights_full = make_synthetic_gdn_weights(cfg_full, seed=19)
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    runner_small = PyPTOGdnRunner(backend, cfg_small, weights_small)
    runner_full = PyPTOGdnRunner(backend, cfg_full, weights_full)
    runner_full._prefill_core = None
    runner_full._decode_core = None
    try:
        sid_small = runner_small.alloc_slot(0)
        with pytest.raises(UnsupportedShapeError, match="linear_value_head_dim"):
            runner_small.prepare_prefill(4)
        with pytest.raises(UnsupportedShapeError, match="linear_value_head_dim"):
            runner_small.prefill(sid_small, _make_x(4, cfg_small.hidden_size, seed=1))

        sid_full = runner_full.alloc_slot(0)
        with pytest.raises(CompilationError, match="PyPTOGdnPrefill"):
            runner_full.prefill(sid_full, _make_x(4, cfg_full.hidden_size, seed=1))
        runner_full.reset_slot(sid_full)
        with pytest.raises(CompilationError, match="PyPTOGdnDecode"):
            runner_full.decode_step(sid_full, _make_x(1, cfg_full.hidden_size, seed=2))
    finally:
        runner_small.close()
        runner_full.close()
        backend.close()


@pytest.mark.cpu
def test_p1_runner_core_out_dtype_fp32_and_core_validation_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = make_test_gdn_config(
        hidden_size=256,
        num_value_heads=16,
        num_key_heads=8,
        key_head_dim=32,
        value_head_dim=32,
        conv_kernel_dim=4,
        chunk_size=16,
    )
    weights = make_synthetic_gdn_weights(cfg, seed=123)
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)

    # Mismatched caller-injected core out_dtype must fail fast.
    with pytest.raises(UnsupportedShapeError, match="decode_core.out_dtype"):
        PyPTOGdnRunner(
            backend,
            cfg,
            weights,
            core_out_dtype="fp32",
            decode_core=PyPTOGdnDecode(backend, cfg, out_dtype="bf16"),
        )
    with pytest.raises(UnsupportedShapeError, match="prefill_core.out_dtype"):
        PyPTOGdnRunner(
            backend,
            cfg,
            weights,
            core_out_dtype="bf16",
            prefill_core=PyPTOGdnPrefill(backend, cfg, out_dtype="fp32"),
        )

    # Infer core_out_dtype='fp32' from injected prefill_core when core_out_dtype=None.
    inferred_runner = PyPTOGdnRunner(
        backend,
        cfg,
        weights,
        prefill_core=PyPTOGdnPrefill(backend, cfg, out_dtype="fp32"),
    )
    assert inferred_runner.core_out_dtype == "fp32"
    assert inferred_runner._decode_core.out_dtype == "fp32"
    inferred_runner.close()

    # Explicit core_out_dtype='fp32' forwards out_dtype='fp32' to both cores and prepare_prefill().
    runner = PyPTOGdnRunner(backend, cfg, weights, core_out_dtype="fp32")
    assert runner.core_out_dtype == "fp32"
    assert runner._prefill_core.out_dtype == "fp32"
    assert runner._decode_core.out_dtype == "fp32"

    runner.prepare_prefill(16)
    assert (16, "fp32", True) in runner._prefill_core._delta_programs
    assert (16, "bf16", True) not in runner._prefill_core._delta_programs
    runner.prepare_decode()
    assert runner._decode_core.decode_program is not None

    def fake_run(prog: Any, inputs: Any, outputs: Any = None) -> ExecutionResult:
        pid = prog.program_id
        if "in_proj_qkv" in pid or "in_proj_z" in pid or "in_proj_a" in pid or "in_proj_b" in pid:
            x_h = backend.copy_d2h(inputs[0])
            w_h = backend.copy_d2h(inputs[1])
            backend.copy_h2d(outputs[0], golden_linear(x_h, w_h, torch.float64).to(torch.bfloat16))
        elif "conv_norm_gate" in pid:
            qkv_t = backend.copy_d2h(inputs[0])
            a_t = backend.copy_d2h(inputs[1])
            b_t = backend.copy_d2h(inputs[2])
            cw_t = backend.copy_d2h(inputs[3])
            al_t = backend.copy_d2h(inputs[4])
            dt_t = backend.copy_d2h(inputs[5])
            cs_t = backend.copy_d2h(inputs[6])
            t_cur = qkv_t.shape[0]
            qkv_c, next_cs = short_conv_prefill(
                qkv_t, cw_t, initial_conv_state=cs_t, compute_dtype=torch.float64
            )
            q_r, k_r, v_r = torch.split(qkv_c, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
            q, k, beta, g = qk_norm_and_gates(
                q_r.reshape(t_cur, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
                k_r.reshape(t_cur, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
                a_t,
                b_t,
                al_t,
                dt_t,
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            t_pad = outputs[0].shape[0]
            q_pad = torch.zeros((t_pad, cfg.linear_num_key_heads, cfg.linear_key_head_dim), dtype=torch.float16)
            k_pad = torch.zeros_like(q_pad)
            v_pad = torch.zeros((t_pad, cfg.linear_num_value_heads, cfg.linear_value_head_dim), dtype=torch.float16)
            beta_pad = torch.zeros((cfg.linear_num_value_heads, t_pad), dtype=torch.float32)
            g_pad = torch.zeros((t_pad, cfg.linear_num_value_heads), dtype=torch.float32)
            q_pad[:t_cur] = q.to(torch.float16)
            k_pad[:t_cur] = k.to(torch.float16)
            v_pad[:t_cur] = v_r.reshape(t_cur, cfg.linear_num_value_heads, cfg.linear_value_head_dim).to(torch.float16)
            beta_pad[:, :t_cur] = beta.t().float()
            g_pad[:t_cur] = g.float()
            backend.copy_h2d(inputs[6], next_cs.float())
            backend.copy_h2d(outputs[0], q_pad)
            backend.copy_h2d(outputs[1], k_pad)
            backend.copy_h2d(outputs[2], v_pad)
            backend.copy_h2d(outputs[3], beta_pad)
            backend.copy_h2d(outputs[4], g_pad)
        elif "delta_rule" in pid:
            q_pad = backend.copy_d2h(inputs[0])
            k_pad = backend.copy_d2h(inputs[1])
            v_pad = backend.copy_d2h(inputs[2])
            beta_pad = backend.copy_d2h(inputs[3])
            g_pad = backend.copy_d2h(inputs[4])
            rs_t = backend.copy_d2h(inputs[9])
            t_cur = outputs[0].shape[0]
            o, next_rs = delta_rule_prefill_chunked(
                q_pad[:t_cur],
                k_pad[:t_cur],
                v_pad[:t_cur],
                beta_pad[:, :t_cur].t(),
                g_pad[:t_cur],
                chunk_size=cfg.chunk_size,
                initial_state=rs_t,
                compute_dtype=torch.float64,
            )
            backend.copy_h2d(inputs[9], next_rs.float())
            backend.copy_h2d(outputs[0], o.reshape(t_cur, cfg.value_width).to(torch.float32))
        elif "gdn_decode_step" in pid:
            qkv_t = backend.copy_d2h(inputs[0])
            a_t = backend.copy_d2h(inputs[1])
            b_t = backend.copy_d2h(inputs[2])
            cw_t = backend.copy_d2h(inputs[3])
            al_t = backend.copy_d2h(inputs[4])
            dt_t = backend.copy_d2h(inputs[5])
            cs_t = backend.copy_d2h(inputs[6])
            rs_t = backend.copy_d2h(inputs[7])
            qkv_c, next_cs = short_conv_decode_step(qkv_t, cw_t, cs_t, compute_dtype=torch.float64)
            q_r, k_r, v_r = torch.split(qkv_c, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
            q, k, beta, g = qk_norm_and_gates(
                q_r.reshape(1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
                k_r.reshape(1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
                a_t,
                b_t,
                al_t,
                dt_t,
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            o, next_rs = delta_rule_decode_step(
                q,
                k,
                v_r.reshape(1, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                beta,
                g,
                rs_t,
                compute_dtype=torch.float64,
            )
            backend.copy_h2d(inputs[6], next_cs.float())
            backend.copy_h2d(inputs[7], next_rs.float())
            backend.copy_h2d(outputs[0], o.reshape(1, cfg.value_width).to(torch.float32))
        elif "gated_rmsnorm" in pid:
            o = backend.copy_d2h(inputs[0])
            assert o.dtype == torch.float32
            z = backend.copy_d2h(inputs[1])
            nw = backend.copy_d2h(inputs[2])
            y = golden_gated_rmsnorm(
                o.reshape(-1, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                z.reshape(-1, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                nw,
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            backend.copy_h2d(outputs[0], y.reshape(-1, cfg.value_width).to(torch.bfloat16))
        elif "out_proj" in pid:
            y_h = backend.copy_d2h(inputs[0])
            w_h = backend.copy_d2h(inputs[1])
            backend.copy_h2d(outputs[0], golden_linear(y_h, w_h, torch.float64).to(torch.bfloat16))
        return ExecutionResult({}, 0.1, None, 0, 0)

    monkeypatch.setattr(backend, "run", fake_run)
    try:
        sid = runner.alloc_slot(0)
        x_p = _make_x(5, cfg.hidden_size, seed=211)
        x_d = _make_x(1, cfg.hidden_size, seed=212)
        out_p, _ = runner.prefill(sid, x_p)
        out_d, _ = runner.decode_step(sid, x_d)
        snap = runner.get_slot_state(sid)

        ref_state = GdnRequestState.zeros(cfg, slot_id=0)
        ref_p, ref_state = gdn_block_prefill(x_p, weights, cfg, ref_state, compute_dtype=torch.float64)
        ref_d, ref_state = gdn_block_decode_step(x_d, weights, cfg, ref_state, compute_dtype=torch.float64)
        assert evaluate_block_metrics(out_p, ref_p, rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)["passed"]
        assert evaluate_block_metrics(out_d, ref_d, rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)["passed"]
        assert evaluate_block_metrics(snap.recurrent_state, ref_state.recurrent_state.float(), rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)["passed"]
    finally:
        runner.close()
        backend.close()


@pytest.mark.cpu
def test_p1_program_cache_weak_value_allows_backend_gc(
    tmp_path: Path,
) -> None:
    cfg = make_test_gdn_config(
        hidden_size=256,
        num_value_heads=16,
        num_key_heads=8,
        key_head_dim=32,
        value_head_dim=32,
        conv_kernel_dim=4,
        chunk_size=16,
    )
    weights = make_synthetic_gdn_weights(cfg, seed=311)
    weak_backends: list[weakref.ref[PyPTOBackend]] = []
    for idx in range(4):
        with pytest.MonkeyPatch.context() as mp:
            b = _make_cpu_contract_backend(mp, tmp_path / f"gc_{idx}")
            weak_backends.append(weakref.ref(b))
            r = PyPTOGdnRunner(b, cfg, weights)
            r.prepare_prefill(16)
            r.prepare_decode()
            assert b in _PREFILL_PROGRAM_CACHE
            assert b in _DECODE_PROGRAM_CACHE
            assert b in _RUNNER_PROGRAM_CACHE
            r.close()
            b.close()
            del r, b
    gc.collect()
    alive = sum(1 for ref in weak_backends if ref() is not None)
    assert alive == 0, f"Expected all closed backends to be GC'd, {alive} still alive"


# ---------------------------------------------------------------------------
# Real Ascend950 PR NPU Tests
# ---------------------------------------------------------------------------


_CHILD_RUNNER_POISON_SCRIPT = """
import json
import sys
import torch
from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.gdn_runner import PyPTOGdnRunner
from ail.backends.pypto.kernels import make_timeout_fault_kernel
from ail.contracts.backend import BackendTarget, ProgramSpec
from ail.contracts.errors import BackendError, DevicePoisonedError
from ail.models.qwen3_8_gdn import make_synthetic_gdn_weights, make_test_gdn_config

compile_root = sys.argv[1]
device_id = int(sys.argv[2])

cfg = make_test_gdn_config()
weights = make_synthetic_gdn_weights(cfg, seed=55)
backend = PyPTOBackend(
    target=BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", device_id),
    compile_root=compile_root,
    save_kernels=True,
)
runner = PyPTOGdnRunner(backend, cfg, weights)
sid = runner.alloc_slot(0)
conv_h, rec_h = runner.slot_handles(sid)
assert conv_h.is_valid and rec_h.is_valid

prog = backend.compile(
    ProgramSpec("p1_runner_timeout_fault", "timeout_fault_kernel", "fp32", (16, 16)),
    make_timeout_fault_kernel(16, 16),
    (torch.zeros((16, 16), dtype=torch.float32), torch.zeros((16, 16), dtype=torch.float32), 1),
)
prog = backend.register(prog)

fault_err = None
try:
    backend.run(prog, [torch.ones((16, 16), dtype=torch.float32), torch.zeros((16, 16), dtype=torch.float32), 2_000_000_000])
except BackendError as exc:
    fault_err = str(exc)

assert fault_err is not None
assert conv_h.is_valid is False and rec_h.is_valid is False
assert runner.weights.in_proj_qkv.is_valid is False

ops = {}
for name, fn in [
    ("alloc_slot", lambda: runner.alloc_slot()),
    ("reset_slot", lambda: runner.reset_slot(sid)),
    ("get_slot_state", lambda: runner.get_slot_state(sid)),
    ("run_projections", lambda: runner.run_projections(1, torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16))),
]:
    try:
        fn()
        raise AssertionError(f"{name} did not raise DevicePoisonedError")
    except DevicePoisonedError as exc:
        ops[name] = type(exc).__name__

runner.close()
backend.close()
print(json.dumps({"fault_error": fault_err, "poisoned_ops": ops, "handles_invalidated": True}))
"""


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p1_small_shape_projections_and_gated_rmsnorm(tmp_path: Path) -> None:
    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    cfg = make_test_gdn_config()
    weights = make_synthetic_gdn_weights(cfg, seed=20261202)
    rtol, atol = 3e-2, 3e-2
    results: dict[str, Any] = {}

    try:
        for seq_len in (1, 19, 64):
            x = _make_x(seq_len, cfg.hidden_size, seed=100 + seq_len)

            # 1. All 5 BF16 projections (including out_proj omitting local_slot_num and non-16 N=6)
            proj_cases = [
                ("in_proj_qkv", weights.in_proj_qkv),
                ("in_proj_z", weights.in_proj_z),
                ("in_proj_a", weights.in_proj_a),
                ("in_proj_b", weights.in_proj_b),
            ]
            proj_outs: dict[str, torch.Tensor] = {}
            for name, w_t in proj_cases:
                n_out, k_in = w_t.shape
                out = torch.zeros((seq_len, n_out), dtype=torch.bfloat16)
                prog = backend.compile(
                    ProgramSpec(f"p1_small_{name}_t{seq_len}", name, "bf16", (seq_len, k_in, n_out)),
                    make_bf16_linear_kernel(seq_len, k_in, n_out, out_dtype="bf16", name=name),
                    (x, w_t, out),
                )
                prog = backend.register(prog)
                backend.run(prog, [x, w_t], [out])
                gold = golden_linear(x, w_t, torch.float64)
                m = evaluate_block_metrics(out, gold, rtol=rtol, atol=atol, min_cos_sim=0.999, max_rel_l2=2e-2)
                assert m["passed"], f"{name} T={seq_len} failed: {m}"
                proj_outs[name] = out
                results[f"small_t{seq_len}_{name}"] = m

            # Fused in_proj_ab check (N = 2*H = 12, non-16)
            w_ab = torch.cat([weights.in_proj_a, weights.in_proj_b], dim=0).contiguous()
            a_fused = torch.zeros((seq_len, cfg.linear_num_value_heads), dtype=torch.bfloat16)
            b_fused = torch.zeros((seq_len, cfg.linear_num_value_heads), dtype=torch.bfloat16)
            prog_ab = backend.compile(
                ProgramSpec(f"p1_small_in_proj_ab_t{seq_len}", "in_proj_ab", "bf16", (seq_len, cfg.hidden_size, 2 * cfg.linear_num_value_heads)),
                make_in_proj_ab_kernel(seq_len, cfg, out_dtype="bf16"),
                (x, w_ab, a_fused, b_fused),
            )
            prog_ab = backend.register(prog_ab)
            backend.run(prog_ab, [x, w_ab], [a_fused, b_fused])
            m_af = evaluate_block_metrics(
                a_fused, golden_linear(x, weights.in_proj_a, torch.float64), rtol=rtol, atol=atol, min_cos_sim=0.999, max_rel_l2=2e-2
            )
            m_bf = evaluate_block_metrics(
                b_fused, golden_linear(x, weights.in_proj_b, torch.float64), rtol=rtol, atol=atol, min_cos_sim=0.999, max_rel_l2=2e-2
            )
            assert m_af["passed"] and m_bf["passed"]

            # 2. gated_rmsnorm (H=6 -> H_pad=8 Vec alignment path, both bf16 and fp32 o)
            gen = torch.Generator().manual_seed(500 + seq_len)
            o_in = (torch.randn((seq_len, cfg.value_width), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            z_in = proj_outs["in_proj_z"]
            y_out = torch.zeros((seq_len, cfg.value_width), dtype=torch.bfloat16)
            prog_norm = backend.compile(
                ProgramSpec(f"p1_small_norm_t{seq_len}", "gated_rmsnorm", "bf16", (seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim)),
                make_gated_rmsnorm_kernel(
                    seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim, eps=cfg.rms_norm_eps, o_dtype="bf16", out_dtype="bf16"
                ),
                (o_in, z_in, weights.norm_weight, y_out),
            )
            prog_norm = backend.register(prog_norm)
            backend.run(prog_norm, [o_in, z_in, weights.norm_weight], [y_out])
            gold_y = golden_gated_rmsnorm(
                o_in.reshape(seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                z_in.reshape(seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                weights.norm_weight,
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            ).reshape(seq_len, cfg.value_width)
            m_norm = evaluate_block_metrics(y_out, gold_y, rtol=rtol, atol=atol, min_cos_sim=0.999, max_rel_l2=2e-2)
            assert m_norm["passed"], f"gated_rmsnorm T={seq_len} failed: {m_norm}"
            results[f"small_t{seq_len}_gated_rmsnorm"] = m_norm

            if seq_len == 1:
                o_in_f32 = o_in.float()
                y_out_f32in = torch.zeros((seq_len, cfg.value_width), dtype=torch.bfloat16)
                prog_norm_f32 = backend.compile(
                    ProgramSpec("p1_small_norm_o32_t1", "gated_rmsnorm", "bf16", (seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim)),
                    make_gated_rmsnorm_kernel(
                        seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim, eps=cfg.rms_norm_eps, o_dtype="fp32", out_dtype="bf16"
                    ),
                    (o_in_f32, z_in, weights.norm_weight, y_out_f32in),
                )
                prog_norm_f32 = backend.register(prog_norm_f32)
                backend.run(prog_norm_f32, [o_in_f32, z_in, weights.norm_weight], [y_out_f32in])
                gold_y_f32 = golden_gated_rmsnorm(
                    o_in_f32.reshape(seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                    z_in.reshape(seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                    weights.norm_weight,
                    eps=cfg.rms_norm_eps,
                    compute_dtype=torch.float64,
                ).reshape(seq_len, cfg.value_width)
                m_norm_f32 = evaluate_block_metrics(y_out_f32in, gold_y_f32, rtol=rtol, atol=atol, min_cos_sim=0.999, max_rel_l2=2e-2)
                assert m_norm_f32["passed"], f"gated_rmsnorm o_dtype=fp32 T=1 failed: {m_norm_f32}"
                results["small_t1_gated_rmsnorm_o_fp32"] = m_norm_f32

            # 3. out_proj (A5 local_slot_num fix)
            out_final = torch.zeros((seq_len, cfg.hidden_size), dtype=torch.bfloat16)
            prog_out = backend.compile(
                ProgramSpec(f"p1_small_out_proj_t{seq_len}", "out_proj", "bf16", (seq_len, cfg.value_width, cfg.hidden_size)),
                make_out_proj_kernel(seq_len, cfg, out_dtype="bf16"),
                (y_out, weights.out_proj, out_final),
            )
            prog_out = backend.register(prog_out)
            backend.run(prog_out, [y_out, weights.out_proj], [out_final])
            gold_out = golden_linear(y_out, weights.out_proj, torch.float64)
            m_out = evaluate_block_metrics(out_final, gold_out, rtol=rtol, atol=atol, min_cos_sim=0.999, max_rel_l2=2e-2)
            assert m_out["passed"], f"out_proj T={seq_len} failed: {m_out}"
            results[f"small_t{seq_len}_out_proj"] = m_out
    finally:
        backend.close()

    (ev_dir / "p1_block_small_report.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p1_real_layer0_projections_norm_and_residency(tmp_path: Path) -> None:
    pt_path, manifest_path = _resolve_real_layer0_paths()
    if not pt_path.is_file() or not manifest_path.is_file():
        pytest.skip(f"Real Layer 0 slice not present at {pt_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert hashlib.sha256(pt_path.read_bytes()).hexdigest() == manifest["outputSha256"]

    cfg = QWEN3_8_27B_GDN_CONFIG
    weights = load_gdn_layer_weights(pt_path, cfg, strict_bf16=True)
    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTOGdnRunner(backend, cfg, weights)

    report: dict[str, Any] = {
        "requirement": "P1.3_Phase1_RealLayer0",
        "weight_repo": manifest["repo"],
        "weight_revision": manifest["revision"],
        "weight_sha256": manifest["outputSha256"],
        "init_weight_h2d_bytes": runner.init_weight_h2d_bytes,
        "cases": {},
    }
    assert runner.init_weight_h2d_bytes == 231_752_128

    rtol, atol = 3e-2, 3e-2
    try:
        for seq_len in (1, 19, 64, 128):
            runner.prepare_prefill(seq_len) if seq_len > 1 else runner.prepare_decode()
            x = _make_x(seq_len, cfg.hidden_size, seed=1000 + seq_len)

            # Stage x once into a BufferHandle to prove zero steady-state weight & IO H2D during execution
            x_dev = backend.alloc_buffer(
                BufferSpec((seq_len, cfg.hidden_size), "bf16", "io"),
                init_data=x,
            )
            stats_before = backend.stats()
            qkv_b, z_b, a_b, b_b, proj_meta = runner.run_projections(seq_len, x_dev)
            stats_after_proj = backend.stats()

            # Zero weight H2D, zero steady-state H2D/D2H during projections!
            assert proj_meta["copy_bytes_h2d"] == 0
            assert proj_meta["copy_bytes_d2h"] == 0
            assert stats_after_proj["h2d_bytes"] == stats_before["h2d_bytes"]
            assert stats_after_proj["d2h_bytes"] == stats_before["d2h_bytes"]

            # Test-only D2H observation to verify all 4 input projections vs float64 golden
            qkv_h = backend.copy_d2h(qkv_b)
            z_h = backend.copy_d2h(z_b)
            a_h = backend.copy_d2h(a_b)
            b_h = backend.copy_d2h(b_b)

            m_qkv = evaluate_block_metrics(qkv_h, golden_linear(x, weights.in_proj_qkv, torch.float64), rtol=rtol, atol=atol)
            m_z = evaluate_block_metrics(z_h, golden_linear(x, weights.in_proj_z, torch.float64), rtol=rtol, atol=atol)
            m_a = evaluate_block_metrics(a_h, golden_linear(x, weights.in_proj_a, torch.float64), rtol=rtol, atol=atol)
            m_b = evaluate_block_metrics(b_h, golden_linear(x, weights.in_proj_b, torch.float64), rtol=rtol, atol=atol)
            assert m_qkv["passed"] and m_z["passed"] and m_a["passed"] and m_b["passed"]

            # Upload synthetic pre-norm o (emulating GDN core output) and verify gated_rmsnorm + out_proj (0 steady-state H2D/D2H)
            gen = torch.Generator().manual_seed(2000 + seq_len)
            o_host = (torch.randn((seq_len, cfg.value_width), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            o_dev = backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io"), init_data=o_host)

            stats_pre_tail = backend.stats()
            out_b, tail_meta = runner.run_gated_rmsnorm_and_out_proj(seq_len, o_dev, z_b)
            stats_post_tail = backend.stats()
            assert tail_meta["copy_bytes_h2d"] == 0
            assert tail_meta["copy_bytes_d2h"] == 0
            assert stats_post_tail["h2d_bytes"] == stats_pre_tail["h2d_bytes"]
            assert stats_post_tail["d2h_bytes"] == stats_pre_tail["d2h_bytes"]

            ws = runner._workspaces[(seq_len, "bf16")]
            y_h = backend.copy_d2h(ws.y)
            out_h = backend.copy_d2h(out_b)
            gold_y = golden_gated_rmsnorm(
                o_host.reshape(seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                z_h.reshape(seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
                weights.norm_weight,
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            ).reshape(seq_len, cfg.value_width)
            m_norm = evaluate_block_metrics(y_h, gold_y, rtol=rtol, atol=atol)
            gold_out = golden_linear(gold_y.to(torch.bfloat16), weights.out_proj, torch.float64)
            m_out = evaluate_block_metrics(out_h, gold_out, rtol=rtol, atol=atol)
            assert m_norm["passed"] and m_out["passed"]

            backend.free_buffer(x_dev)
            backend.free_buffer(o_dev)

            report["cases"][f"T={seq_len}"] = {
                "in_proj_qkv": m_qkv,
                "in_proj_z": m_z,
                "in_proj_a": m_a,
                "in_proj_b": m_b,
                "gated_rmsnorm": m_norm,
                "out_proj": m_out,
                "aicpu_dlopen_count": stats_post_tail["aicpu_dlopen_count"],
                "host_dlopen_count": stats_post_tail["host_dlopen_count"],
            }

        # Verify T=1 repeated execution reuses compiled/registered programs (constant aicpu_dlopen_count, 0 H2D/D2H)
        dlopen_before = backend.stats()["aicpu_dlopen_count"]
        x_t1 = _make_x(1, cfg.hidden_size, seed=777)
        x_t1_dev = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"), init_data=x_t1)
        o_t1_dev = backend.alloc_buffer(BufferSpec((1, cfg.value_width), "bf16", "io", zero_init=True))
        stats_loop_before = backend.stats()
        for _ in range(4):
            _, z_b, _, _, p_m = runner.run_projections(1, x_t1_dev)
            _, t_m = runner.run_gated_rmsnorm_and_out_proj(1, o_t1_dev, z_b)
            assert p_m["copy_bytes_h2d"] == 0 and p_m["copy_bytes_d2h"] == 0
            assert t_m["copy_bytes_h2d"] == 0 and t_m["copy_bytes_d2h"] == 0
        stats_loop_after = backend.stats()
        assert stats_loop_after["aicpu_dlopen_count"] == dlopen_before
        assert stats_loop_after["h2d_bytes"] == stats_loop_before["h2d_bytes"]
        assert stats_loop_after["d2h_bytes"] == stats_loop_before["d2h_bytes"]
        backend.free_buffer(x_t1_dev)
        backend.free_buffer(o_t1_dev)
        report["t1_repeat_residency_verified"] = True
    finally:
        runner.close()
        backend.close()

    (ev_dir / "p1_block_resident_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@pytest.fixture(scope="module")
def e2e_report() -> dict[str, Any]:
    """Collect and persist full-block E2E NPU metrics to p1_full_block_e2e_report.json."""
    ev_dir = _resolve_evidence_dir()
    report_path = ev_dir / "p1_full_block_e2e_report.json"
    data: dict[str, Any] = {
        "requirement": "P1-R3_R4_R5_Full_GDN_Block_E2E",
        "thresholds": {
            "rtol": 3e-2,
            "atol": 3e-2,
            "min_cos_sim": 0.995,
            "max_rel_l2": 3e-2,
            "nan_count": 0,
            "inf_count": 0,
        },
        "cases": {},
    }
    try:
        yield data
    finally:
        if data["cases"]:
            all_passed = all(bool(v.get("passed", False)) for v in data["cases"].values())
            data["all_passed"] = all_passed
            report_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _flush_e2e_report(data: dict[str, Any]) -> None:
    ev_dir = _resolve_evidence_dir()
    report_path = ev_dir / "p1_full_block_e2e_report.json"
    if data["cases"]:
        data["all_passed"] = all(bool(v.get("passed", False)) for v in data["cases"].values())
        report_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def npu_e2e_backend() -> PyPTOBackend:
    """Module-scoped Ascend950 PR backend shared by P1.3 Phase 2 E2E tests."""
    ev_dir = _resolve_evidence_dir()
    backend = _make_npu_backend(ev_dir)
    try:
        yield backend
    finally:
        backend.close()


def _make_nonzero_state(
    cfg: Any,
    *,
    slot_id: int = 0,
    seed: int = 42,
    conv_scale: float = 0.1,
    rec_scale: float = 0.02,
) -> GdnRequestState:
    state = GdnRequestState.zeros(cfg, slot_id=slot_id, conv_dtype=torch.float32, recurrent_dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    state.conv_state.copy_((torch.randn(state.spec.conv_shape, generator=gen) * conv_scale).to(torch.float32))
    state.recurrent_state.copy_(
        (torch.randn(state.spec.recurrent_shape, generator=gen) * rec_scale).to(torch.float32)
    )
    return state


def _run_prefill_and_decode_trajectory(
    runner: PyPTOGdnRunner,
    slot_id: int,
    weights: Any,
    cfg: Any,
    x_prefill: torch.Tensor,
    x_decodes: torch.Tensor,
    initial_state: GdnRequestState,
    *,
    rtol: float = 3e-2,
    atol: float = 3e-2,
    min_cos_sim: float = 0.995,
    max_rel_l2: float = 3e-2,
) -> dict[str, Any]:
    ref_state = initial_state.clone()
    gold_prefill, ref_state = gdn_block_prefill(
        x_prefill, weights, cfg, ref_state, compute_dtype=torch.float64
    )
    gold_decodes: list[torch.Tensor] = []
    for step_idx in range(x_decodes.shape[0]):
        gold_d, ref_state = gdn_block_decode_step(
            x_decodes[step_idx : step_idx + 1], weights, cfg, ref_state, compute_dtype=torch.float64
        )
        gold_decodes.append(gold_d)

    out_prefill, prefill_res = runner.prefill(slot_id, x_prefill)
    prefill_metrics = evaluate_block_metrics(
        out_prefill,
        gold_prefill,
        rtol=rtol,
        atol=atol,
        min_cos_sim=min_cos_sim,
        max_rel_l2=max_rel_l2,
    )

    decode_trajectory: list[dict[str, Any]] = []
    decode_outputs: list[torch.Tensor] = []
    first_mismatch_step: int | None = None
    for step_idx in range(x_decodes.shape[0]):
        out_d, dec_res = runner.decode_step(slot_id, x_decodes[step_idx : step_idx + 1])
        decode_outputs.append(out_d)
        step_m = evaluate_block_metrics(
            out_d,
            gold_decodes[step_idx],
            rtol=rtol,
            atol=atol,
            min_cos_sim=min_cos_sim,
            max_rel_l2=max_rel_l2,
        )
        step_m["step"] = step_idx
        step_m["seq_pos"] = dec_res.metadata["seq_pos"]
        step_m["copy_bytes_h2d"] = dec_res.copy_bytes_h2d
        step_m["copy_bytes_d2h"] = dec_res.copy_bytes_d2h
        step_m["aicpu_dlopen_count"] = dec_res.metadata["aicpu_dlopen_count"]
        step_m["host_dlopen_count"] = dec_res.metadata["host_dlopen_count"]
        if not step_m["passed"] and first_mismatch_step is None:
            first_mismatch_step = step_idx
        decode_trajectory.append(step_m)

    # Explicit test-only D2H observation of resident slot state
    final_snap = runner.get_slot_state(slot_id)
    conv_metrics = evaluate_block_metrics(
        final_snap.conv_state,
        ref_state.conv_state.float(),
        rtol=rtol,
        atol=atol,
        min_cos_sim=min_cos_sim,
        max_rel_l2=max_rel_l2,
    )
    rec_metrics = evaluate_block_metrics(
        final_snap.recurrent_state,
        ref_state.recurrent_state.float(),
        rtol=rtol,
        atol=atol,
        min_cos_sim=min_cos_sim,
        max_rel_l2=max_rel_l2,
    )

    all_steps_passed = all(s["passed"] for s in decode_trajectory)
    worst_step = max(decode_trajectory, key=lambda s: s["relative_l2_error"]) if decode_trajectory else None
    passed = prefill_metrics["passed"] and all_steps_passed and conv_metrics["passed"] and rec_metrics["passed"]
    return {
        "passed": passed,
        "prefill_len": int(x_prefill.shape[0]),
        "decode_steps": int(x_decodes.shape[0]),
        "core_out_dtype": runner.core_out_dtype,
        "prefill_out": prefill_metrics,
        "prefill_copy_bytes_h2d": prefill_res.copy_bytes_h2d,
        "prefill_copy_bytes_d2h": prefill_res.copy_bytes_d2h,
        "first_mismatch_step": first_mismatch_step,
        "worst_decode_step": worst_step,
        "decode_trajectory": decode_trajectory,
        "final_conv_state": conv_metrics,
        "final_recurrent_state": rec_metrics,
        "_raw_prefill_out": out_prefill,
        "_raw_decode_outs": decode_outputs,
        "_raw_final_snap": final_snap,
    }


def _strip_raw(case_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in case_dict.items() if not k.startswith("_")}


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p1_runner_slot_isolation_reset_and_poison_recovery(
    tmp_path: Path,
    e2e_report: dict[str, Any],
) -> None:
    ev_dir = _resolve_evidence_dir(tmp_path)
    cfg = make_test_gdn_config()
    weights = make_synthetic_gdn_weights(cfg, seed=99)

    backend = _make_npu_backend(ev_dir)
    runner = PyPTOGdnRunner(backend, cfg, weights)
    try:
        init0 = GdnRequestState.zeros(cfg, slot_id=0)
        init0.conv_state.fill_(1.25)
        init0.recurrent_state.fill_(-0.5)
        init1 = GdnRequestState.zeros(cfg, slot_id=1)
        init1.conv_state.fill_(2.75)
        init1.recurrent_state.fill_(0.75)

        s0 = runner.alloc_slot(0, initial_state=init0)
        s1 = runner.alloc_slot(1, initial_state=init1)
        snap0 = runner.get_slot_state(s0)
        snap1 = runner.get_slot_state(s1)
        torch.testing.assert_close(snap0.conv_state, init0.conv_state, rtol=0.0, atol=0.0)
        torch.testing.assert_close(snap1.recurrent_state, init1.recurrent_state, rtol=0.0, atol=0.0)

        # Reset slot 0 -> zeros, slot 1 stays untouched
        runner.reset_slot(s0)
        snap0_r = runner.get_slot_state(s0)
        snap1_after = runner.get_slot_state(s1)
        assert float(snap0_r.conv_state.abs().max()) == 0.0
        assert float(snap0_r.recurrent_state.abs().max()) == 0.0
        torch.testing.assert_close(snap1_after.conv_state, init1.conv_state, rtol=0.0, atol=0.0)
        torch.testing.assert_close(snap1_after.recurrent_state, init1.recurrent_state, rtol=0.0, atol=0.0)
    finally:
        runner.close()
        backend.close()

    # Subprocess poison test + fresh device recovery
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    compile_root = ev_dir.parent / "build_output"
    child_env = dict(os.environ)
    child_env["SIMPLER_SCHEDULER_TIMEOUT_MS"] = "2000"
    child_env["SIMPLER_OP_EXECUTE_TIMEOUT_US"] = "3000000"
    child_env["SIMPLER_STREAM_SYNC_TIMEOUT_MS"] = "6000"
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_RUNNER_POISON_SCRIPT, str(compile_root), str(rt_cfg.logical_device_id)],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Child runner poison test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    poison_info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert poison_info["handles_invalidated"] is True
    assert set(poison_info["poisoned_ops"]) == {"alloc_slot", "reset_slot", "get_slot_state", "run_projections"}

    # Verify NPU recovers cleanly in parent process
    rec_backend = _make_npu_backend(ev_dir)
    rec_runner = PyPTOGdnRunner(rec_backend, cfg, weights)
    try:
        x1 = _make_x(1, cfg.hidden_size, seed=321)
        qkv_b, _, _, _, _ = rec_runner.run_projections(1, x1)
        torch.testing.assert_close(
            rec_backend.copy_d2h(qkv_b).float(),
            golden_linear(x1, weights.in_proj_qkv, torch.float64).to(torch.bfloat16).float(),
            rtol=3e-2,
            atol=3e-2,
        )
    finally:
        rec_runner.close()
        rec_backend.close()

    e2e_report["cases"]["poison_recovery"] = {
        "passed": True,
        "poison_info": poison_info,
    }
    _flush_e2e_report(e2e_report)


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p1_e2e_small_full_block_and_fp32_core_out(
    npu_e2e_backend: PyPTOBackend,
    e2e_report: dict[str, Any],
) -> None:
    cfg = make_test_gdn_config(
        hidden_size=256,
        num_value_heads=16,
        num_key_heads=8,
        key_head_dim=32,
        value_head_dim=32,
        conv_kernel_dim=4,
        chunk_size=16,
    )
    weights = make_synthetic_gdn_weights(cfg, seed=202601)

    # 1. core_out_dtype="fp32" end-to-end (prepare_prefill + prefill + 8 decode steps, nonzero state)
    runner_f32 = PyPTOGdnRunner(npu_e2e_backend, cfg, weights, core_out_dtype="fp32")
    try:
        runner_f32.prepare_prefill(19)
        assert (19, "fp32", True) in runner_f32._prefill_core._delta_programs
        runner_f32.prepare_decode()
        init_nz = _make_nonzero_state(cfg, slot_id=0, seed=4101)
        sid = runner_f32.alloc_slot(0, initial_state=init_nz)
        res_f32 = _run_prefill_and_decode_trajectory(
            runner_f32,
            sid,
            weights,
            cfg,
            _make_x(19, cfg.hidden_size, seed=4102),
            _make_x(8, cfg.hidden_size, seed=4103),
            init_nz,
        )
        e2e_report["cases"]["small_fp32_core_t19_nz_decode8"] = _strip_raw(res_f32)
        assert res_f32["passed"], f"small_fp32_core failed: {_strip_raw(res_f32)}"
    finally:
        runner_f32.close()

    # 2. core_out_dtype="bf16": Prefill(T=64) vs Prefill(T=60) + 4*Decode(1) consistency
    runner_bf16 = PyPTOGdnRunner(npu_e2e_backend, cfg, weights, core_out_dtype="bf16")
    try:
        x_all = _make_x(64, cfg.hidden_size, seed=4201)
        init_a = _make_nonzero_state(cfg, slot_id=0, seed=4202)
        init_b = init_a.clone()
        init_b.slot_id = 1
        s_full = runner_bf16.alloc_slot(0, initial_state=init_a)
        s_split = runner_bf16.alloc_slot(1, initial_state=init_b)

        res_full = _run_prefill_and_decode_trajectory(
            runner_bf16, s_full, weights, cfg, x_all, torch.empty((0, cfg.hidden_size), dtype=torch.bfloat16), init_a
        )
        res_split = _run_prefill_and_decode_trajectory(
            runner_bf16, s_split, weights, cfg, x_all[:60], x_all[60:64], init_b
        )
        stitched_tail = torch.cat(res_split["_raw_decode_outs"], dim=0)
        tail_consistency = evaluate_block_metrics(
            stitched_tail, res_full["_raw_prefill_out"][60:64], rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2
        )
        conv_consistency = evaluate_block_metrics(
            res_split["_raw_final_snap"].conv_state,
            res_full["_raw_final_snap"].conv_state,
            rtol=3e-2,
            atol=3e-2,
            min_cos_sim=0.995,
            max_rel_l2=3e-2,
        )
        rec_consistency = evaluate_block_metrics(
            res_split["_raw_final_snap"].recurrent_state,
            res_full["_raw_final_snap"].recurrent_state,
            rtol=3e-2,
            atol=3e-2,
            min_cos_sim=0.995,
            max_rel_l2=3e-2,
        )
        cons_passed = (
            res_full["passed"]
            and res_split["passed"]
            and tail_consistency["passed"]
            and conv_consistency["passed"]
            and rec_consistency["passed"]
        )
        e2e_report["cases"]["small_bf16_prefill64_vs_prefill60_decode4"] = {
            "passed": cons_passed,
            "prefill_64": _strip_raw(res_full),
            "prefill_60_decode_4": _strip_raw(res_split),
            "tail_output_consistency": tail_consistency,
            "final_conv_state_consistency": conv_consistency,
            "final_recurrent_state_consistency": rec_consistency,
        }
        assert cons_passed, "small_bf16 Prefill(64) vs Prefill(60)+4*Decode(1) consistency failed"
    finally:
        runner_bf16.close()
        _flush_e2e_report(e2e_report)


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p1_e2e_random_27b_prefill_decode_and_consistency(
    npu_e2e_backend: PyPTOBackend,
    e2e_report: dict[str, Any],
) -> None:
    cfg = QWEN3_8_27B_GDN_CONFIG
    weights = make_synthetic_gdn_weights(cfg, seed=27001)
    runner = PyPTOGdnRunner(npu_e2e_backend, cfg, weights)
    try:
        # 1. Zero initial state, non-aligned T=19 prefill + 2 decode steps
        init_zero = GdnRequestState.zeros(cfg, slot_id=0)
        s0 = runner.alloc_slot(0, initial_state=init_zero)
        res_t19 = _run_prefill_and_decode_trajectory(
            runner,
            s0,
            weights,
            cfg,
            _make_x(19, cfg.hidden_size, seed=27101),
            _make_x(2, cfg.hidden_size, seed=27102),
            init_zero,
        )
        e2e_report["cases"]["random_27b_t19_zero_decode2"] = _strip_raw(res_t19)
        assert res_t19["passed"], f"random_27b T=19+2 decode failed: {_strip_raw(res_t19)}"

        # 2. Prefill(T=64) vs Prefill(T=60) + 4*Decode(1) on random 27B dimensions
        x_all = _make_x(64, cfg.hidden_size, seed=27201)
        init_a = _make_nonzero_state(cfg, slot_id=1, seed=27202)
        init_b = init_a.clone()
        init_b.slot_id = 2
        s_full = runner.alloc_slot(1, initial_state=init_a)
        s_split = runner.alloc_slot(2, initial_state=init_b)

        res_full = _run_prefill_and_decode_trajectory(
            runner, s_full, weights, cfg, x_all, torch.empty((0, cfg.hidden_size), dtype=torch.bfloat16), init_a
        )
        res_split = _run_prefill_and_decode_trajectory(
            runner, s_split, weights, cfg, x_all[:60], x_all[60:64], init_b
        )
        stitched_tail = torch.cat(res_split["_raw_decode_outs"], dim=0)
        tail_consistency = evaluate_block_metrics(
            stitched_tail, res_full["_raw_prefill_out"][60:64], rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2
        )
        conv_consistency = evaluate_block_metrics(
            res_split["_raw_final_snap"].conv_state,
            res_full["_raw_final_snap"].conv_state,
            rtol=3e-2,
            atol=3e-2,
            min_cos_sim=0.995,
            max_rel_l2=3e-2,
        )
        rec_consistency = evaluate_block_metrics(
            res_split["_raw_final_snap"].recurrent_state,
            res_full["_raw_final_snap"].recurrent_state,
            rtol=3e-2,
            atol=3e-2,
            min_cos_sim=0.995,
            max_rel_l2=3e-2,
        )
        cons_passed = (
            res_full["passed"]
            and res_split["passed"]
            and tail_consistency["passed"]
            and conv_consistency["passed"]
            and rec_consistency["passed"]
        )
        e2e_report["cases"]["random_27b_prefill64_vs_prefill60_decode4"] = {
            "passed": cons_passed,
            "prefill_64": _strip_raw(res_full),
            "prefill_60_decode_4": _strip_raw(res_split),
            "tail_output_consistency": tail_consistency,
            "final_conv_state_consistency": conv_consistency,
            "final_recurrent_state_consistency": rec_consistency,
        }
        assert cons_passed, "random_27b Prefill(64) vs Prefill(60)+4*Decode(1) consistency failed"
    finally:
        runner.close()
        _flush_e2e_report(e2e_report)


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p1_e2e_real_layer0_full_block_prefill_decode_32(
    npu_e2e_backend: PyPTOBackend,
    e2e_report: dict[str, Any],
) -> None:
    pt_path, manifest_path = _resolve_real_layer0_paths()
    if not pt_path.is_file() or not manifest_path.is_file():
        pytest.skip(f"Real Layer 0 slice not present at {pt_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert hashlib.sha256(pt_path.read_bytes()).hexdigest() == manifest["outputSha256"]

    cfg = QWEN3_8_27B_GDN_CONFIG
    weights = load_gdn_layer_weights(pt_path, cfg, strict_bf16=True)
    runner = PyPTOGdnRunner(npu_e2e_backend, cfg, weights)
    try:
        assert runner.init_weight_h2d_bytes == 231_752_128
        e2e_report["weight_repo"] = manifest["repo"]
        e2e_report["weight_revision"] = manifest["revision"]
        e2e_report["weight_sha256"] = manifest["outputSha256"]
        e2e_report["init_weight_h2d_bytes"] = runner.init_weight_h2d_bytes

        # A. Zero initial state, aligned T=128 prefill + 2 decode steps
        init_zero = GdnRequestState.zeros(cfg, slot_id=0)
        s_a = runner.alloc_slot(0, initial_state=init_zero)
        res_a = _run_prefill_and_decode_trajectory(
            runner,
            s_a,
            weights,
            cfg,
            _make_x(128, cfg.hidden_size, seed=5101),
            _make_x(2, cfg.hidden_size, seed=5102),
            init_zero,
        )
        e2e_report["cases"]["real_layer0_t128_zero_decode2"] = _strip_raw(res_a)
        assert res_a["passed"], f"real_layer0 T=128+2 decode failed: {_strip_raw(res_a)}"

        # B. Nonzero initial state, non-aligned T=19 prefill + 8 decode steps
        init_b = _make_nonzero_state(cfg, slot_id=1, seed=5201)
        s_b = runner.alloc_slot(1, initial_state=init_b)
        res_b = _run_prefill_and_decode_trajectory(
            runner,
            s_b,
            weights,
            cfg,
            _make_x(19, cfg.hidden_size, seed=5202),
            _make_x(8, cfg.hidden_size, seed=5203),
            init_b,
        )
        e2e_report["cases"]["real_layer0_t19_nz_decode8"] = _strip_raw(res_b)
        assert res_b["passed"], f"real_layer0 T=19+8 decode failed: {_strip_raw(res_b)}"

        # C. Nonzero initial state, non-aligned T=130 (multi-chunk + tail) + 32 continuous decode steps
        init_c = _make_nonzero_state(cfg, slot_id=2, seed=5301)
        s_c = runner.alloc_slot(2, initial_state=init_c)
        res_c = _run_prefill_and_decode_trajectory(
            runner,
            s_c,
            weights,
            cfg,
            _make_x(130, cfg.hidden_size, seed=5302),
            _make_x(32, cfg.hidden_size, seed=5303),
            init_c,
        )
        e2e_report["cases"]["real_layer0_t130_nz_decode32"] = _strip_raw(res_c)
        assert res_c["passed"], f"real_layer0 T=130+32 decode failed: {_strip_raw(res_c)}"

        # D. Steady-state residency proof: zero full weight H2D and zero full state H2D/D2H during prefill/decode
        runner.prepare_prefill(19)
        runner.prepare_decode()
        s_res = runner.alloc_slot(3, initial_state=_make_nonzero_state(cfg, slot_id=3, seed=5401))
        x_p_dev = npu_e2e_backend.alloc_buffer(
            BufferSpec((19, cfg.hidden_size), "bf16", "io"),
            init_data=_make_x(19, cfg.hidden_size, seed=5402),
        )
        x_d_dev = npu_e2e_backend.alloc_buffer(
            BufferSpec((1, cfg.hidden_size), "bf16", "io"),
            init_data=_make_x(1, cfg.hidden_size, seed=5403),
        )
        try:
            st_pre_p = npu_e2e_backend.stats()
            _, p_exec = runner.prefill(s_res, x_p_dev, return_device_buffer=True)
            st_post_p = npu_e2e_backend.stats()
            assert p_exec.copy_bytes_h2d == 0
            assert p_exec.copy_bytes_d2h == 0
            assert st_post_p["h2d_bytes"] == st_pre_p["h2d_bytes"]
            assert st_post_p["d2h_bytes"] == st_pre_p["d2h_bytes"]

            dlopen_base = int(st_post_p["aicpu_dlopen_count"])
            decode_h2d_deltas: list[int] = []
            decode_d2h_deltas: list[int] = []
            decode_aicpu_deltas: list[int] = []
            decode_host_dlopen: list[int] = []
            for _ in range(4):
                st_b = npu_e2e_backend.stats()
                _, d_exec = runner.decode_step(s_res, x_d_dev, return_device_buffer=True)
                st_a = npu_e2e_backend.stats()
                decode_h2d_deltas.append(int(st_a["h2d_bytes"]) - int(st_b["h2d_bytes"]))
                decode_d2h_deltas.append(int(st_a["d2h_bytes"]) - int(st_b["d2h_bytes"]))
                decode_aicpu_deltas.append(int(st_a["aicpu_dlopen_count"]) - dlopen_base)
                decode_host_dlopen.append(int(st_a["host_dlopen_count"]))
                assert d_exec.copy_bytes_h2d == 0
                assert d_exec.copy_bytes_d2h == 0
                assert st_a["h2d_bytes"] == st_b["h2d_bytes"]
                assert st_a["d2h_bytes"] == st_b["d2h_bytes"]
                assert int(st_a["aicpu_dlopen_count"]) == dlopen_base
                assert int(st_a["host_dlopen_count"]) == 0

            # Explicit test-observation D2H snapshot (distinct from steady-state decode execution)
            st_obs_b = npu_e2e_backend.stats()
            _ = runner.get_slot_state(s_res)
            st_obs_a = npu_e2e_backend.stats()
            obs_d2h_bytes = int(st_obs_a["d2h_bytes"]) - int(st_obs_b["d2h_bytes"])
            expected_state_bytes = (
                cfg.conv_state_rows * cfg.qkv_width
                + cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim
            ) * 4
            assert obs_d2h_bytes == expected_state_bytes

            e2e_report["cases"]["residency_proof"] = {
                "passed": True,
                "init_weight_h2d_bytes": runner.init_weight_h2d_bytes,
                "steady_state_prefill_h2d_bytes": 0,
                "steady_state_prefill_d2h_bytes": 0,
                "steady_state_decode_h2d_bytes": decode_h2d_deltas,
                "steady_state_decode_d2h_bytes": decode_d2h_deltas,
                "decode_aicpu_dlopen_delta": decode_aicpu_deltas,
                "decode_host_dlopen_count": decode_host_dlopen,
                "test_observation_d2h_bytes": obs_d2h_bytes,
            }
        finally:
            npu_e2e_backend.free_buffer(x_p_dev)
            npu_e2e_backend.free_buffer(x_d_dev)
    finally:
        runner.close()
        _flush_e2e_report(e2e_report)


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p1_e2e_real_layer0_dual_slot_and_reset(
    npu_e2e_backend: PyPTOBackend,
    e2e_report: dict[str, Any],
) -> None:
    pt_path, _ = _resolve_real_layer0_paths()
    if not pt_path.is_file():
        pytest.skip(f"Real Layer 0 slice not present at {pt_path}")

    cfg = QWEN3_8_27B_GDN_CONFIG
    weights = load_gdn_layer_weights(pt_path, cfg, strict_bf16=True)
    runner = PyPTOGdnRunner(npu_e2e_backend, cfg, weights)
    try:
        init0 = _make_nonzero_state(cfg, slot_id=0, seed=6101)
        init1 = _make_nonzero_state(cfg, slot_id=1, seed=6201)
        s0 = runner.alloc_slot(0, initial_state=init0)
        s1 = runner.alloc_slot(1, initial_state=init1)

        x0_p = _make_x(19, cfg.hidden_size, seed=6102)
        x0_d = _make_x(4, cfg.hidden_size, seed=6103)
        x1_p = _make_x(64, cfg.hidden_size, seed=6202)
        x1_d = _make_x(4, cfg.hidden_size, seed=6203)

        # Independent golden trajectories for slot 0 and slot 1
        ref0 = init0.clone()
        gold0_p, ref0 = gdn_block_prefill(x0_p, weights, cfg, ref0, compute_dtype=torch.float64)
        gold0_ds = []
        for i in range(4):
            gd, ref0 = gdn_block_decode_step(x0_d[i : i + 1], weights, cfg, ref0, compute_dtype=torch.float64)
            gold0_ds.append(gd)

        ref1 = init1.clone()
        gold1_p, ref1 = gdn_block_prefill(x1_p, weights, cfg, ref1, compute_dtype=torch.float64)
        gold1_ds = []
        for i in range(4):
            gd, ref1 = gdn_block_decode_step(x1_d[i : i + 1], weights, cfg, ref1, compute_dtype=torch.float64)
            gold1_ds.append(gd)

        # Interleaved dual-slot execution: slot 0 prefill -> slot 1 prefill -> alternating decode steps
        out0_p, _ = runner.prefill(s0, x0_p)
        out1_p, _ = runner.prefill(s1, x1_p)
        m0_p = evaluate_block_metrics(out0_p, gold0_p, rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)
        m1_p = evaluate_block_metrics(out1_p, gold1_p, rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)
        assert m0_p["passed"] and m1_p["passed"]

        slot0_dec_m = []
        slot1_dec_m = []
        for i in range(4):
            o0, _ = runner.decode_step(s0, x0_d[i : i + 1])
            o1, _ = runner.decode_step(s1, x1_d[i : i + 1])
            m0 = evaluate_block_metrics(o0, gold0_ds[i], rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)
            m1 = evaluate_block_metrics(o1, gold1_ds[i], rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)
            assert m0["passed"] and m1["passed"]
            slot0_dec_m.append(m0)
            slot1_dec_m.append(m1)

        snap0 = runner.get_slot_state(s0)
        snap1 = runner.get_slot_state(s1)
        m0_c = evaluate_block_metrics(snap0.conv_state, ref0.conv_state.float(), rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)
        m0_r = evaluate_block_metrics(snap0.recurrent_state, ref0.recurrent_state.float(), rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)
        m1_c = evaluate_block_metrics(snap1.conv_state, ref1.conv_state.float(), rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)
        m1_r = evaluate_block_metrics(snap1.recurrent_state, ref1.recurrent_state.float(), rtol=3e-2, atol=3e-2, min_cos_sim=0.995, max_rel_l2=3e-2)
        assert m0_c["passed"] and m0_r["passed"] and m1_c["passed"] and m1_r["passed"]

        # Reset slot 0 -> zeros, slot 1 state untouched
        runner.reset_slot(s0)
        snap0_cleared = runner.get_slot_state(s0)
        snap1_post_reset = runner.get_slot_state(s1)
        assert runner.slot_metadata(s0)["seq_pos"] == 0
        assert float(snap0_cleared.conv_state.abs().max()) == 0.0
        assert float(snap0_cleared.recurrent_state.abs().max()) == 0.0
        torch.testing.assert_close(snap1_post_reset.conv_state, snap1.conv_state, rtol=0.0, atol=0.0)
        torch.testing.assert_close(snap1_post_reset.recurrent_state, snap1.recurrent_state, rtol=0.0, atol=0.0)

        # Rerun slot 0 from zero state & verify against golden + fresh slot run
        res0_rerun = _run_prefill_and_decode_trajectory(
            runner,
            s0,
            weights,
            cfg,
            x0_p,
            x0_d[:2],
            GdnRequestState.zeros(cfg, slot_id=0),
        )
        assert res0_rerun["passed"]

        s_fresh = runner.alloc_slot(2)
        res_fresh = _run_prefill_and_decode_trajectory(
            runner,
            s_fresh,
            weights,
            cfg,
            x0_p,
            x0_d[:2],
            GdnRequestState.zeros(cfg, slot_id=2),
        )
        assert res_fresh["passed"]
        torch.testing.assert_close(
            res0_rerun["_raw_prefill_out"].float(), res_fresh["_raw_prefill_out"].float(), rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            res0_rerun["_raw_final_snap"].recurrent_state,
            res_fresh["_raw_final_snap"].recurrent_state,
            rtol=0.0,
            atol=0.0,
        )

        # Exception invalidation on slot 0 leaves slot 1 valid and usable
        with pytest.raises(UnsupportedShapeError):
            runner.decode_step(s0, torch.zeros((2, cfg.hidden_size), dtype=torch.bfloat16))
        assert runner.slot_metadata(s0)["is_valid"] is False
        with pytest.raises(RuntimeError, match="invalidated"):
            runner.decode_step(s0, x0_d[0:1])
        assert runner.slot_metadata(s1)["is_valid"] is True
        o1_extra, _ = runner.decode_step(s1, x1_d[0:1])
        assert tuple(o1_extra.shape) == (1, cfg.hidden_size)
        runner.reset_slot(s0)
        assert runner.slot_metadata(s0)["is_valid"] is True

        e2e_report["cases"]["real_layer0_dual_slot_interleaved"] = {
            "passed": True,
            "slot0_prefill": m0_p,
            "slot0_decodes": slot0_dec_m,
            "slot0_final_conv": m0_c,
            "slot0_final_rec": m0_r,
            "slot1_prefill": m1_p,
            "slot1_decodes": slot1_dec_m,
            "slot1_final_conv": m1_c,
            "slot1_final_rec": m1_r,
        }
        e2e_report["cases"]["real_layer0_reset_rerun"] = _strip_raw(res0_rerun)
    finally:
        runner.close()
        _flush_e2e_report(e2e_report)
