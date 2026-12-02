"""CPU and Ascend950 PR NPU tests for P1.3 GDN BF16 projections, gated_rmsnorm, and PyPTOGdnRunner."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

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
from ail.backends.pypto.gdn_runner import PyPTOGdnRunner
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
    cfg = make_test_gdn_config()
    weights = make_synthetic_gdn_weights(cfg, seed=19)
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    runner = PyPTOGdnRunner(backend, cfg, weights)
    runner._prefill_core = None
    runner._decode_core = None
    try:
        sid = runner.alloc_slot(0)
        with pytest.raises(CompilationError, match="PyPTOGdnPrefill"):
            runner.prefill(sid, _make_x(4, cfg.hidden_size, seed=1))
        runner.reset_slot(sid)
        with pytest.raises(CompilationError, match="PyPTOGdnDecode"):
            runner.decode_step(sid, _make_x(1, cfg.hidden_size, seed=2))
    finally:
        runner.close()
        backend.close()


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


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_p1_runner_slot_isolation_reset_and_poison_recovery(tmp_path: Path) -> None:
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
