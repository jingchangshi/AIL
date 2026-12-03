"""CPU contract and Ascend950 (A5) real-device tests for P2.0 M2 MLP, Norm, Embedding & LM Head."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
from typing import Any
import weakref

import pytest
import torch
import torch.nn.functional as F

from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.mlp_norm import (
    PyPTOMlpNormRunner,
    ResidentMlpWeights,
    make_residual_add_kernel,
    make_rmsnorm_kernel,
    make_swiglu_kernel,
)
from ail.backends.pypto.p2_contracts import (
    MAX_REGISTERED_CALLABLE_IDS,
    TARGET_P2_CALLABLE_BUDGET,
)
from ail.backends.pypto.token_io import (
    PyPTOTokenIO,
    deterministic_argmax,
    deterministic_argmax_rows,
    make_embed_tokens_kernel,
    make_lm_head_batch_kernel,
    make_lm_head_t1_kernel,
)
from ail.contracts.backend import BackendTarget, BufferSpec, ProgramSpec
from ail.contracts.errors import BackendError, DevicePoisonedError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    QWEN3_8_27B_FULL_CONFIG,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import (
    eval_logits_metrics,
    eval_tensor_metrics,
    qwen3_rms_norm,
    swiglu_mlp as golden_swiglu_mlp,
)
from ail.models.qwen3_8_gdn.full_weights import make_synthetic_mlp_weights
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]
M2_TEST_LENGTHS: tuple[int, ...] = (1, 17, 19, 64, 128, 130)


def _resolve_evidence_dir(tmp_path: Path | None = None) -> Path:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    base = cfg.evidence_dir
    if base is None:
        env_dir = os.environ.get("AIL_NPU_EVIDENCE_DIR", "").strip()
        if env_dir:
            base = Path(env_dir)
    if base is None:
        base = tmp_path if tmp_path is not None else (REPO_ROOT / ".ail_evidence_tmp")
    out = base / "p2_m2"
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
        save_kernels=False,
    )


def _make_bf16_matrix(rows: int, cols: int, *, seed: int, std: float = 0.25) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((rows, cols), generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)


def _make_bf16_vector(size: int, *, seed: int, std: float = 0.25) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((size,), generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)


def _assert_finite_tensor(t: torch.Tensor, name: str) -> None:
    tf = t.float()
    assert int(torch.isnan(tf).sum().item()) == 0, f"{name} contains NaN"
    assert int(torch.isinf(tf).sum().item()) == 0, f"{name} contains Inf"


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
        self, name: str, direction: str, shape: tuple[int, ...] | None, dtype: str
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

    def _get_metadata(
        self,
    ) -> tuple[tuple[_CpuFakeParamInfo, ...], tuple[int, ...], tuple[Any, ...]]:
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
        self.run_log: list[str] = []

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
        del args
        self.run_log.append(compiled.output_dir)

    def close(self) -> None:
        self._live.clear()


def _make_cpu_contract_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PyPTOBackend:
    """Create a CPU-only PyPTOBackend without loading CANN or running ptoas."""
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
                shp = tuple(arg.shape)
                pid = spec.program_id
                if pid.startswith(("p2_residual_add", "p2_ffn_swiglu")):
                    shp = (-1, *shp[1:])
                elif pid.startswith("p2_embed_tokens") and idx in (0, 2):
                    shp = (-1, *shp[1:])
                elif pid.startswith(("p2_lm_head_t1", "p2_lm_head_batch")) and idx == 0:
                    shp = (-1, *shp[1:])
                infos.append(_CpuFakeParamInfo(f"arg_{idx}", direction, shp, dtype_str))
            elif isinstance(arg, int):
                infos.append(_CpuFakeParamInfo(f"arg_{idx}", "In", None, "int32"))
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
def test_m2_code_hygiene_no_type_ignore_cast_or_any() -> None:
    for rel in ("ail/backends/pypto/mlp_norm.py", "ail/backends/pypto/token_io.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "type: ignore" not in src, f"Forbidden type: ignore in {rel}"
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in {"cast", "Any"}:
                raise AssertionError(f"Forbidden typing.{node.id} usage in {rel}")
            if isinstance(node, ast.alias) and node.name in {"cast", "Any"}:
                raise AssertionError(f"Forbidden import {node.name} in {rel}")


@pytest.mark.cpu
def test_m2_callable_budget_and_program_sharing_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    cfg = make_test_full_config(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
    )
    mlp = PyPTOMlpNormRunner(backend, cfg, prefill_chunk_tokens=16)
    tok = PyPTOTokenIO(backend, cfg, out_dtype="bf16", lm_head_batch_tokens=16)
    try:
        mlp.prepare(prefill=True, decode=True)
        tok.prepare(include_batched_lm_head=False)

        mlp_handles = mlp.registered_program_handles()
        tok_handles = tok.registered_program_handles()
        assert len(mlp_handles) == 8
        assert len(tok_handles) == 2
        core_total = len(mlp_handles) + len(tok_handles)
        assert core_total == 10
        assert core_total < MAX_REGISTERED_CALLABLE_IDS
        # Verify combined budget against GDN (9) + Attention (6) target.
        assert 9 + 6 + core_total <= TARGET_P2_CALLABLE_BUDGET

        # gate_proj and up_proj must share one compiled handle per mode.
        gate_up_t1_ids = [
            k for k in mlp_handles if k.startswith("p2_ffn_gate_up_linear_") and k.endswith("_t1")
        ]
        gate_up_t16_ids = [
            k for k in mlp_handles if k.startswith("p2_ffn_gate_up_linear_") and k.endswith("_t16")
        ]
        down_t1_ids = [
            k for k in mlp_handles if k.startswith("p2_ffn_down_linear_") and k.endswith("_t1")
        ]
        down_t16_ids = [
            k for k in mlp_handles if k.startswith("p2_ffn_down_linear_") and k.endswith("_t16")
        ]
        assert len(gate_up_t1_ids) == 1
        assert len(gate_up_t16_ids) == 1
        assert len(down_t1_ids) == 1
        assert len(down_t16_ids) == 1

        # Prepare batched LM head -> +1 callable (11 total).
        tok.prepare(include_batched_lm_head=True)
        assert len(tok.registered_program_handles()) == 3
        assert len(mlp.registered_program_handles()) + len(tok.registered_program_handles()) == 11

        # Running across varied lengths T must NOT allocate any new callables.
        w1 = make_synthetic_mlp_weights(cfg, seed=101)
        w2 = make_synthetic_mlp_weights(cfg, seed=202)
        rw1 = mlp.alloc_mlp_weights(w1)
        rw2 = mlp.alloc_mlp_weights(w2)
        nw1 = mlp.alloc_norm_weight(_make_bf16_vector(cfg.hidden_size, seed=11))
        nw2 = mlp.alloc_norm_weight(_make_bf16_vector(cfg.hidden_size, seed=22))

        for t_len in (1, 3, 16, 17, 33):
            x = _make_bf16_matrix(t_len, cfg.hidden_size, seed=300 + t_len)
            res = _make_bf16_matrix(t_len, cfg.hidden_size, seed=400 + t_len)
            mlp.rmsnorm_zero_centered(x, nw1)
            mlp.rmsnorm_zero_centered(x, nw2)
            mlp.residual_add(x, res)
            mlp.swiglu_mlp(x, rw1, residual=res)
            mlp.swiglu_mlp(x, rw2, residual=res)

        embed_w = tok.alloc_embed_weight(_make_bf16_matrix(cfg.vocab_size, cfg.hidden_size, seed=5))
        lm_w = tok.alloc_lm_head_weight(_make_bf16_matrix(cfg.vocab_size, cfg.hidden_size, seed=6))
        for t_len in (1, 3, 16, 19):
            tok.embed_tokens(list(range(t_len)), embed_w)
            hidden = _make_bf16_matrix(t_len, cfg.hidden_size, seed=700 + t_len)
            tok.lm_head(hidden, lm_w, all_tokens=(t_len > 1))

        assert len(mlp.registered_program_handles()) == 8
        assert len(tok.registered_program_handles()) == 3

        # Verify BufferHandle sharing: gate_up_linear is invoked twice per chunk (gate + up).
        # T=1 runs 2 layers => 4 calls; T=3,16,17,33 => (1+1+2+3)=7 chunks * 2 layers * 2 => 28 calls.
        gate_up_t1_key = str(tmp_path / gate_up_t1_ids[0])
        gate_up_t16_key = str(tmp_path / gate_up_t16_ids[0])
        assert backend._worker.run_log.count(gate_up_t1_key) == 4
        assert backend._worker.run_log.count(gate_up_t16_key) == 28

        # Explicitly invoking zero_centered=False lazily adds rmsnorm_1c without affecting default.
        mlp.rmsnorm_zero_centered(_make_bf16_matrix(1, cfg.hidden_size, seed=9), nw1, zero_centered=False)
        assert any(
            k.startswith("p2_rmsnorm_1c_") and k.endswith("_t1")
            for k in mlp.registered_program_handles()
        )
    finally:
        tok.close()
        mlp.close()
        backend.close()


@pytest.mark.cpu
def test_m2_deterministic_argmax_cpu() -> None:
    tie_logits = torch.tensor([1.0, 5.0, 5.0, 3.0, 5.0], dtype=torch.bfloat16)
    assert deterministic_argmax(tie_logits) == 1
    assert deterministic_argmax(tie_logits.unsqueeze(0)) == 1

    rows = torch.tensor(
        [
            [-1.0, 2.5, 2.5, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [-4.0, -3.0, -2.0, -2.0],
        ],
        dtype=torch.float32,
    )
    assert deterministic_argmax_rows(rows) == [1, 0, 2]

    with pytest.raises(UnsupportedShapeError):
        deterministic_argmax(rows)
    with pytest.raises(ValueError, match="NaN"):
        deterministic_argmax(torch.tensor([1.0, float("nan"), 2.0], dtype=torch.float32))


@pytest.mark.cpu
def test_m2_validation_and_error_paths_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    cfg = make_test_full_config(hidden_size=64, intermediate_size=128, vocab_size=128)
    mlp = PyPTOMlpNormRunner(backend, cfg, prefill_chunk_tokens=8)
    tok = PyPTOTokenIO(backend, cfg, lm_head_batch_tokens=16)
    try:
        mlp.prepare()
        tok.prepare()

        nw = mlp.alloc_norm_weight(_make_bf16_vector(cfg.hidden_size, seed=1))
        x_bad_h = _make_bf16_matrix(4, cfg.hidden_size + 16, seed=2)
        with pytest.raises(UnsupportedShapeError):
            mlp.rmsnorm_zero_centered(x_bad_h, nw)

        x_dev_16 = backend.alloc_buffer(BufferSpec((8, cfg.hidden_size), "bf16", "io", zero_init=True))
        with pytest.raises(UnsupportedShapeError):
            mlp.rmsnorm_zero_centered(x_dev_16, nw, valid_t=9)

        x_dev_bad_t = backend.alloc_buffer(BufferSpec((3, cfg.hidden_size), "bf16", "io", zero_init=True))
        with pytest.raises(UnsupportedShapeError):
            mlp.rmsnorm_zero_centered(x_dev_bad_t, nw)

        with pytest.raises(UnsupportedShapeError):
            mlp.residual_add(x_dev_16, _make_bf16_matrix(8, cfg.hidden_size, seed=3))

        embed_w = tok.alloc_embed_weight(_make_bf16_matrix(cfg.vocab_size, cfg.hidden_size, seed=4))
        with pytest.raises(UnsupportedShapeError):
            tok.embed_tokens([-1], embed_w)
        with pytest.raises(UnsupportedShapeError):
            tok.embed_tokens([cfg.vocab_size], embed_w)
        with pytest.raises(UnsupportedShapeError):
            tok.embed_tokens(torch.tensor([True]), embed_w)

        lm_w = tok.alloc_lm_head_weight(_make_bf16_matrix(cfg.vocab_size, cfg.hidden_size, seed=5))
        hidden = _make_bf16_matrix(4, cfg.hidden_size, seed=6)
        with pytest.raises(UnsupportedShapeError):
            tok.lm_head(hidden, lm_w, row_idx=4)
        with pytest.raises(UnsupportedShapeError):
            tok.lm_head(hidden, lm_w, row_idx=0, all_tokens=True)

        # Poisoned backend rejects all runner operations.
        backend._poison(RuntimeError("simulated hardware fault"))
        with pytest.raises(DevicePoisonedError):
            mlp.rmsnorm_zero_centered(_make_bf16_matrix(1, cfg.hidden_size, seed=7), nw)
        with pytest.raises(DevicePoisonedError):
            tok.embed_tokens([0], embed_w)
    finally:
        tok.close()
        mlp.close()
        with pytest.raises(BackendError):
            mlp.prepare_decode()
        with pytest.raises(BackendError):
            tok.prepare()
        backend.close()


@pytest.mark.cpu
def test_m2_runner_close_and_gc_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    cfg = make_test_full_config(hidden_size=64, intermediate_size=128, vocab_size=128)
    mlp = PyPTOMlpNormRunner(backend, cfg, prefill_chunk_tokens=8)
    tok = PyPTOTokenIO(backend, cfg, lm_head_batch_tokens=16)
    mlp.prepare()
    tok.prepare(include_batched_lm_head=True)

    assert backend.stats()["active_buffers"] > 0
    w_mlp = weakref.ref(mlp)
    w_tok = weakref.ref(tok)

    mlp.close()
    tok.close()
    assert backend.stats()["active_buffers"] == 0

    del mlp, tok
    gc.collect()
    assert w_mlp() is None
    assert w_tok() is None
    backend.close()


@pytest.mark.cpu
def test_m2_pypto_kernels_compile_cpu(tmp_path: Path) -> None:
    from pypto.backend import BackendType
    from pypto.runtime import ExecutionMode, RunConfig

    compile_cases: list[tuple[str, Any, tuple[object, ...]]] = [
        (
            "rmsnorm_zc_t1",
            make_rmsnorm_kernel(1, 256, eps=1e-6, zero_centered=True),
            (
                torch.empty((1, 256), dtype=torch.bfloat16),
                torch.empty((256,), dtype=torch.bfloat16),
                torch.empty((1, 256), dtype=torch.bfloat16),
            ),
        ),
        (
            "rmsnorm_1c_t16",
            make_rmsnorm_kernel(16, 256, eps=1e-6, zero_centered=False),
            (
                torch.empty((16, 256), dtype=torch.bfloat16),
                torch.empty((256,), dtype=torch.bfloat16),
                5,
                torch.empty((16, 256), dtype=torch.bfloat16),
            ),
        ),
        (
            "residual_add",
            make_residual_add_kernel(256),
            (
                torch.empty((16, 256), dtype=torch.bfloat16),
                torch.empty((16, 256), dtype=torch.bfloat16),
                torch.empty((16, 256), dtype=torch.bfloat16),
            ),
        ),
        (
            "swiglu",
            make_swiglu_kernel(512),
            (
                torch.empty((16, 512), dtype=torch.bfloat16),
                torch.empty((16, 512), dtype=torch.bfloat16),
                torch.empty((16, 512), dtype=torch.bfloat16),
            ),
        ),
        (
            "embed_tokens",
            make_embed_tokens_kernel(1003, 256),
            (
                torch.empty((5,), dtype=torch.int32),
                torch.empty((1003, 256), dtype=torch.bfloat16),
                torch.empty((5, 256), dtype=torch.bfloat16),
            ),
        ),
        (
            "lm_head_t1_unaligned",
            make_lm_head_t1_kernel(1003, 256, out_dtype="bf16"),
            (
                torch.empty((5, 256), dtype=torch.bfloat16),
                torch.empty((1003, 256), dtype=torch.bfloat16),
                0,
                torch.empty((1, 1003), dtype=torch.bfloat16),
            ),
        ),
        (
            "lm_head_batch_unaligned",
            make_lm_head_batch_kernel(16, 1003, 256, out_dtype="fp32"),
            (
                torch.empty((17, 256), dtype=torch.bfloat16),
                torch.empty((1003, 256), dtype=torch.bfloat16),
                0,
                torch.empty((16, 1003), dtype=torch.float32),
            ),
        ),
    ]

    for name, kernel, sample_args in compile_cases:
        cfg = RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            device_id=0,
            save_kernels=False,
            save_kernels_dir=str(tmp_path / name),
        )
        compiled = kernel.compile(*sample_args, config=cfg)
        assert compiled is not None


# ---------------------------------------------------------------------------
# Ascend950 PR Real-Device Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def npu_env(tmp_path_factory: pytest.TempPathFactory) -> Any:
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip():
        pytest.skip("ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)")
    tmp_dir = tmp_path_factory.mktemp("p2_m2_npu")
    evidence_dir = _resolve_evidence_dir(tmp_dir)
    backend = _make_npu_backend(evidence_dir)
    try:
        yield backend, evidence_dir
    finally:
        backend.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_m2_rmsnorm_and_residual_a5_full_dims(npu_env: tuple[PyPTOBackend, Path]) -> None:
    backend, evidence_dir = npu_env
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = PyPTOMlpNormRunner(backend, cfg, prefill_chunk_tokens=128)
    report: dict[str, Any] = {"rmsnorm_zc": {}, "rmsnorm_1c": {}, "residual_add": {}}
    w_buf = None
    bx = None
    by = None

    try:
        runner.prepare(prefill=True, decode=True)
        dlopen_after_prepare = backend.stats()["aicpu_dlopen_count"]

        w_norm = _make_bf16_vector(cfg.hidden_size, seed=20261201, std=0.25)
        w_buf = runner.alloc_norm_weight(w_norm)

        for t_len in M2_TEST_LENGTHS:
            x = _make_bf16_matrix(t_len, cfg.hidden_size, seed=1000 + t_len, std=0.5)
            y = _make_bf16_matrix(t_len, cfg.hidden_size, seed=2000 + t_len, std=0.5)

            # 1. Zero-centered RMSNorm: (1 + weight)
            gold_zc = qwen3_rms_norm(x, w_norm, eps=cfg.rms_norm_eps, zero_centered=True)
            actual_zc, res_zc = runner.rmsnorm_zero_centered(x, w_buf, zero_centered=True)
            assert isinstance(actual_zc, torch.Tensor)
            _assert_finite_tensor(actual_zc, f"rmsnorm_zc_T{t_len}")
            m_zc = eval_tensor_metrics(
                actual_zc,
                gold_zc,
                rtol=FROZEN_P2_THRESHOLDS.rtol,
                atol=FROZEN_P2_THRESHOLDS.atol,
                max_rel_l2=FROZEN_P2_THRESHOLDS.decode_step_max_rel_l2,
                min_cos_sim=FROZEN_P2_THRESHOLDS.decode_step_min_cos,
            )
            assert m_zc["passed"], f"Zero-centered RMSNorm failed T={t_len}: {m_zc}"
            report["rmsnorm_zc"][str(t_len)] = m_zc

            # Verify zero-centered vs 1-centered distinction on T in (1, 17).
            if t_len in (1, 17):
                gold_1c = qwen3_rms_norm(x, w_norm, eps=cfg.rms_norm_eps, zero_centered=False)
                actual_1c, _ = runner.rmsnorm_zero_centered(x, w_buf, zero_centered=False)
                assert isinstance(actual_1c, torch.Tensor)
                _assert_finite_tensor(actual_1c, f"rmsnorm_1c_T{t_len}")
                m_1c = eval_tensor_metrics(
                    actual_1c,
                    gold_1c,
                    rtol=FROZEN_P2_THRESHOLDS.rtol,
                    atol=FROZEN_P2_THRESHOLDS.atol,
                    max_rel_l2=FROZEN_P2_THRESHOLDS.decode_step_max_rel_l2,
                    min_cos_sim=FROZEN_P2_THRESHOLDS.decode_step_min_cos,
                )
                assert m_1c["passed"], f"1-centered RMSNorm failed T={t_len}: {m_1c}"
                diff_zc_1c = float((actual_zc.float() - actual_1c.float()).abs().max().item())
                assert diff_zc_1c > 0.25, "zero_centered=True and False must be distinct"
                report["rmsnorm_1c"][str(t_len)] = m_1c

            # 2. Residual Add (host path)
            gold_add = (x.float() + y.float()).to(torch.bfloat16)
            actual_add, _ = runner.residual_add(x, y)
            assert isinstance(actual_add, torch.Tensor)
            _assert_finite_tensor(actual_add, f"residual_add_T{t_len}")
            m_add = eval_tensor_metrics(
                actual_add,
                gold_add,
                rtol=FROZEN_P2_THRESHOLDS.rtol,
                atol=FROZEN_P2_THRESHOLDS.atol,
                max_rel_l2=0.01,
                min_cos_sim=0.9999,
            )
            assert m_add["passed"], f"residual_add failed T={t_len}: {m_add}"
            report["residual_add"][str(t_len)] = m_add

        # 3. Device-resident Residual Add with zero H2D/D2H during run
        hx_dev = _make_bf16_matrix(128, cfg.hidden_size, seed=77)
        hy_dev = _make_bf16_matrix(128, cfg.hidden_size, seed=88)
        bx = backend.alloc_buffer(BufferSpec((128, cfg.hidden_size), "bf16", "io"), init_data=hx_dev)
        by = backend.alloc_buffer(BufferSpec((128, cfg.hidden_size), "bf16", "io"), init_data=hy_dev)
        bout, res_dev = runner.residual_add(bx, by, return_device_buffer=True)
        assert res_dev.copy_bytes_h2d == 0
        assert res_dev.copy_bytes_d2h == 0
        assert isinstance(bout, type(bx))
        assert torch.equal(backend.copy_d2h(bout), (hx_dev.float() + hy_dev.float()).to(torch.bfloat16))
        assert backend.stats()["aicpu_dlopen_count"] == dlopen_after_prepare + 2  # lazy 1c T=1 & T=128
        (evidence_dir / "rmsnorm_residual_metrics.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    finally:
        for buf in (w_buf, bx, by):
            if buf is not None and buf.is_valid:
                backend.free_buffer(buf)
        runner.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_m2_swiglu_mlp_and_two_layer_sharing_a5_full_dims(
    npu_env: tuple[PyPTOBackend, Path],
) -> None:
    backend, evidence_dir = npu_env
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = PyPTOMlpNormRunner(backend, cfg, prefill_chunk_tokens=128)
    report: dict[str, Any] = {"swiglu_mlp": {}, "two_layer_sharing": {}}
    res_a = None
    res_b = None
    nw_a = None
    nw_b = None
    bx1 = None
    out_dev_1 = None
    bx19 = None

    try:
        runner.prepare(prefill=True, decode=True)
        initial_handles = runner.registered_program_handles()
        assert len(initial_handles) == 8
        dlopen_after_prepare = backend.stats()["aicpu_dlopen_count"]

        w_layer_a = make_synthetic_mlp_weights(cfg, seed=20261204)
        w_layer_b = make_synthetic_mlp_weights(cfg, seed=20261299)
        res_a = runner.alloc_mlp_weights(w_layer_a)
        res_b = runner.alloc_mlp_weights(w_layer_b)

        for t_len in M2_TEST_LENGTHS:
            x = _make_bf16_matrix(t_len, cfg.hidden_size, seed=3000 + t_len, std=0.25)
            residual = _make_bf16_matrix(t_len, cfg.hidden_size, seed=4000 + t_len, std=0.25)
            gold_mlp = golden_swiglu_mlp(x, w_layer_a)
            actual_mlp, _ = runner.swiglu_mlp(x, res_a)
            assert isinstance(actual_mlp, torch.Tensor)
            _assert_finite_tensor(actual_mlp, f"swiglu_mlp_T{t_len}")
            m_mlp = eval_tensor_metrics(
                actual_mlp,
                gold_mlp,
                rtol=FROZEN_P2_THRESHOLDS.rtol,
                atol=FROZEN_P2_THRESHOLDS.atol,
                max_rel_l2=FROZEN_P2_THRESHOLDS.prefill_max_rel_l2,
                min_cos_sim=FROZEN_P2_THRESHOLDS.core_prefill_min_cos,
            )
            assert m_mlp["passed"], f"SwiGLU MLP failed T={t_len}: {m_mlp}"
            report["swiglu_mlp"][str(t_len)] = m_mlp

            if t_len in (1, 19, 128):
                gold_res = (gold_mlp.float() + residual.float()).to(torch.bfloat16)
                actual_res, _ = runner.swiglu_mlp(x, res_a, residual=residual)
                assert isinstance(actual_res, torch.Tensor)
                m_res = eval_tensor_metrics(
                    actual_res,
                    gold_res,
                    rtol=FROZEN_P2_THRESHOLDS.rtol,
                    atol=FROZEN_P2_THRESHOLDS.atol,
                    max_rel_l2=FROZEN_P2_THRESHOLDS.prefill_max_rel_l2,
                    min_cos_sim=FROZEN_P2_THRESHOLDS.core_prefill_min_cos,
                )
                assert m_res["passed"], f"SwiGLU MLP + residual failed T={t_len}: {m_res}"

        # Cross-layer BufferHandle sharing on device-resident activations (T=1 and padded T=19 in 128).
        nw_a = runner.alloc_norm_weight(_make_bf16_vector(cfg.hidden_size, seed=51))
        nw_b = runner.alloc_norm_weight(_make_bf16_vector(cfg.hidden_size, seed=52))

        x1 = _make_bf16_matrix(1, cfg.hidden_size, seed=6001, std=0.25)
        bx1 = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"), init_data=x1)
        out_dev_1 = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io", zero_init=True))

        # Layer A -> Layer B -> Layer A on T=1
        n_a1, r_na1 = runner.rmsnorm_zero_centered(bx1, nw_a, return_device_buffer=True)
        out_a1_pass1, r_ma1 = runner.swiglu_mlp(n_a1, res_a, out=out_dev_1, return_device_buffer=True)
        assert r_na1.copy_bytes_h2d == 0 and r_ma1.copy_bytes_h2d == 0
        host_a1_pass1 = backend.copy_d2h(out_a1_pass1).clone()

        n_b1, r_nb1 = runner.rmsnorm_zero_centered(bx1, nw_b, return_device_buffer=True)
        out_b1, r_mb1 = runner.swiglu_mlp(n_b1, res_b, out=out_dev_1, return_device_buffer=True)
        assert r_nb1.copy_bytes_h2d == 0 and r_mb1.copy_bytes_h2d == 0
        host_b1 = backend.copy_d2h(out_b1).clone()

        n_a1_again, _ = runner.rmsnorm_zero_centered(bx1, nw_a, return_device_buffer=True)
        out_a1_pass2, _ = runner.swiglu_mlp(n_a1_again, res_a, out=out_dev_1, return_device_buffer=True)
        host_a1_pass2 = backend.copy_d2h(out_a1_pass2).clone()

        assert torch.equal(host_a1_pass1, host_a1_pass2), "Layer A result drifted after Layer B!"
        assert not torch.equal(host_a1_pass1, host_b1), "Layer A and Layer B must produce distinct outputs"

        gold_a1 = golden_swiglu_mlp(
            qwen3_rms_norm(x1, backend.copy_d2h(nw_a), eps=cfg.rms_norm_eps, zero_centered=True),
            w_layer_a,
        )
        gold_b1 = golden_swiglu_mlp(
            qwen3_rms_norm(x1, backend.copy_d2h(nw_b), eps=cfg.rms_norm_eps, zero_centered=True),
            w_layer_b,
        )
        m_2a = eval_tensor_metrics(host_a1_pass1, gold_a1, rtol=3e-2, atol=3e-2, max_rel_l2=3e-2, min_cos_sim=0.995)
        m_2b = eval_tensor_metrics(host_b1, gold_b1, rtol=3e-2, atol=3e-2, max_rel_l2=3e-2, min_cos_sim=0.995)
        assert m_2a["passed"] and m_2b["passed"]
        report["two_layer_sharing"]["layer_a_t1"] = m_2a
        report["two_layer_sharing"]["layer_b_t1"] = m_2b

        # Cross-layer BufferHandle sharing on Prefill padded buffer (capacity=128, valid_t=19)
        x19_pad = torch.zeros((128, cfg.hidden_size), dtype=torch.bfloat16)
        x19_raw = _make_bf16_matrix(19, cfg.hidden_size, seed=6019, std=0.25)
        x19_pad[:19].copy_(x19_raw)
        bx19 = backend.alloc_buffer(BufferSpec((128, cfg.hidden_size), "bf16", "io"), init_data=x19_pad)
        n_a19, _ = runner.rmsnorm_zero_centered(bx19, nw_a, valid_t=19, return_device_buffer=True)
        out_a19, r_a19 = runner.swiglu_mlp(n_a19, res_a, valid_t=19, return_device_buffer=True)
        assert r_a19.copy_bytes_h2d == 0 and r_a19.copy_bytes_d2h == 0
        host_a19 = backend.copy_d2h(out_a19)[:19].clone()
        n_b19, _ = runner.rmsnorm_zero_centered(bx19, nw_b, valid_t=19, return_device_buffer=True)
        out_b19, r_b19 = runner.swiglu_mlp(n_b19, res_b, valid_t=19, return_device_buffer=True)
        assert r_b19.copy_bytes_h2d == 0 and r_b19.copy_bytes_d2h == 0
        host_b19 = backend.copy_d2h(out_b19)[:19].clone()
        gold_a19 = golden_swiglu_mlp(
            qwen3_rms_norm(x19_raw, backend.copy_d2h(nw_a), eps=cfg.rms_norm_eps, zero_centered=True),
            w_layer_a,
        )
        gold_b19 = golden_swiglu_mlp(
            qwen3_rms_norm(x19_raw, backend.copy_d2h(nw_b), eps=cfg.rms_norm_eps, zero_centered=True),
            w_layer_b,
        )
        m_19a = eval_tensor_metrics(host_a19, gold_a19, rtol=3e-2, atol=3e-2, max_rel_l2=3e-2, min_cos_sim=0.995)
        m_19b = eval_tensor_metrics(host_b19, gold_b19, rtol=3e-2, atol=3e-2, max_rel_l2=3e-2, min_cos_sim=0.995)
        assert m_19a["passed"] and m_19b["passed"]
        report["two_layer_sharing"]["layer_a_t19"] = m_19a
        report["two_layer_sharing"]["layer_b_t19"] = m_19b

        # Verify zero callable proliferation and zero new dlopen calls.
        assert runner.registered_program_handles() == initial_handles
        assert len(runner.registered_program_handles()) == 8
        assert backend.stats()["aicpu_dlopen_count"] == dlopen_after_prepare

        (evidence_dir / "swiglu_mlp_metrics.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    finally:
        for res_w in (res_a, res_b):
            if res_w is not None:
                for h_buf in res_w.all_handles():
                    if h_buf.is_valid:
                        backend.free_buffer(h_buf)
        for buf in (nw_a, nw_b, bx1, out_dev_1, bx19):
            if buf is not None and buf.is_valid:
                backend.free_buffer(buf)
        runner.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_m2_embed_lm_head_argmax_a5_full_dims(npu_env: tuple[PyPTOBackend, Path]) -> None:
    backend, evidence_dir = npu_env
    cfg = QWEN3_8_27B_FULL_CONFIG
    tok = PyPTOTokenIO(backend, cfg, out_dtype="bf16", lm_head_batch_tokens=16)
    report: dict[str, Any] = {"embed_tokens": {}, "lm_head": {}, "argmax": {}}

    try:
        tok.prepare(include_batched_lm_head=True)
        handles = tok.registered_program_handles()
        assert len(handles) == 3
        dlopen_after_prepare = backend.stats()["aicpu_dlopen_count"]

        # 1. Device-resident Embedding lookup across M2_TEST_LENGTHS at full [248320, 5120].
        embed_w_host = _make_bf16_matrix(cfg.vocab_size, cfg.hidden_size, seed=20261205, std=0.25)
        embed_w_buf = tok.alloc_embed_weight(embed_w_host)
        h2d_before_embed = backend.stats()["h2d_bytes"]
        try:
            for t_len in M2_TEST_LENGTHS:
                gen = torch.Generator(device="cpu").manual_seed(9000 + t_len)
                ids_i64 = torch.randint(0, cfg.vocab_size, (t_len,), generator=gen, dtype=torch.int64)
                if t_len >= 2:
                    ids_i64[0] = 0
                    ids_i64[-1] = cfg.vocab_size - 1
                gold_emb = F.embedding(ids_i64, embed_w_host)
                actual_emb, emb_res = tok.embed_tokens(ids_i64, embed_w_buf)
                assert isinstance(actual_emb, torch.Tensor)
                assert emb_res.copy_bytes_h2d == 4 * t_len
                assert torch.equal(actual_emb, gold_emb), f"embed_tokens mismatch at T={t_len}"
                report["embed_tokens"][str(t_len)] = {
                    "max_abs": float((actual_emb.float() - gold_emb.float()).abs().max().item()),
                    "copy_bytes_h2d": emb_res.copy_bytes_h2d,
                }

            # Zero H2D during steady-state device-buffer token_ids lookup with preallocated output
            dev_ids = backend.alloc_buffer(
                BufferSpec((1,), "int32", "io"),
                init_data=torch.tensor([cfg.vocab_size - 7], dtype=torch.int32),
            )
            out_dev_emb = backend.alloc_buffer(
                BufferSpec((1, cfg.hidden_size), "bf16", "io", zero_init=False)
            )
            h2d_before_dev_emb = backend.stats()["h2d_bytes"]
            dev_emb_out, dev_emb_res = tok.embed_tokens(
                dev_ids, embed_w_buf, out=out_dev_emb, return_device_buffer=True
            )
            assert backend.stats()["h2d_bytes"] == h2d_before_dev_emb
            assert dev_emb_res.copy_bytes_h2d == 0
            assert dev_emb_res.copy_bytes_d2h == 0
            assert torch.equal(
                backend.copy_d2h(dev_emb_out),
                embed_w_host[cfg.vocab_size - 7 : cfg.vocab_size - 6],
            )
            backend.free_buffer(dev_ids)
            backend.free_buffer(out_dev_emb)
            # Confirm the 2.37 GiB embedding table was never re-copied during all lookups
            # (only 4 bytes per token ID across M2_TEST_LENGTHS + 1 device token ID = 1440 B).
            expected_id_h2d = 4 * sum(M2_TEST_LENGTHS) + 4
            assert backend.stats()["h2d_bytes"] - h2d_before_embed == expected_id_h2d
        finally:
            backend.free_buffer(embed_w_buf)

        # 2. Untied LM Head at full [248320, 5120] across Decode T=1, Prefill last-token, & batched all-tokens.
        lm_w_host = _make_bf16_matrix(cfg.vocab_size, cfg.hidden_size, seed=20261206, std=0.125)
        lm_w_buf = tok.alloc_lm_head_weight(lm_w_host)
        try:
            for t_len in M2_TEST_LENGTHS:
                hidden = _make_bf16_matrix(t_len, cfg.hidden_size, seed=5000 + t_len, std=0.25)
                gold_last = F.linear(hidden[-1:].float(), lm_w_host.float()).to(torch.bfloat16)
                actual_last, lm_res = tok.lm_head(hidden, lm_w_buf)
                assert isinstance(actual_last, torch.Tensor)
                _assert_finite_tensor(actual_last, f"lm_head_last_T{t_len}")
                m_lm = eval_logits_metrics(actual_last, gold_last, thresholds=FROZEN_P2_THRESHOLDS, top_k=5)
                assert m_lm["passed"], f"LM Head failed at T={t_len}: {m_lm}"
                assert lm_res.copy_bytes_h2d == hidden.numel() * hidden.element_size()
                report["lm_head"][f"last_T{t_len}"] = m_lm

            # Explicit row_idx inside T=128 sequence
            hidden_128 = _make_bf16_matrix(128, cfg.hidden_size, seed=5128, std=0.25)
            gold_r17 = F.linear(hidden_128[17:18].float(), lm_w_host.float()).to(torch.bfloat16)
            actual_r17, _ = tok.lm_head(hidden_128, lm_w_buf, row_idx=17)
            assert isinstance(actual_r17, torch.Tensor)
            m_r17 = eval_logits_metrics(actual_r17, gold_r17, thresholds=FROZEN_P2_THRESHOLDS, top_k=5)
            assert m_r17["passed"], f"LM Head row_idx=17 failed: {m_r17}"

            # Batched full-sequence all_tokens=True parity on non-aligned T=19 (16 + 3 tail rows).
            hidden_19 = _make_bf16_matrix(19, cfg.hidden_size, seed=5019, std=0.25)
            gold_19 = F.linear(hidden_19.float(), lm_w_host.float()).to(torch.bfloat16)
            actual_19, _ = tok.lm_head(hidden_19, lm_w_buf, all_tokens=True)
            assert isinstance(actual_19, torch.Tensor)
            assert tuple(actual_19.shape) == (19, cfg.vocab_size)
            m_19 = eval_logits_metrics(actual_19, gold_19, thresholds=FROZEN_P2_THRESHOLDS, top_k=5)
            assert m_19["passed"], f"LM Head all_tokens=True T=19 failed: {m_19}"
            report["lm_head"]["all_tokens_T19"] = m_19

            # Deterministic argmax matching golden on peaked synthetic hidden state
            target_tok = 123456
            peaked_h = (lm_w_host[target_tok : target_tok + 1].float() * 0.5).to(torch.bfloat16)
            sel_tok, sel_logits, _ = tok.select_next_token(peaked_h, lm_w_buf)
            gold_sel = deterministic_argmax(F.linear(peaked_h.float(), lm_w_host.float()).to(torch.bfloat16))
            assert isinstance(sel_tok, int)
            assert sel_tok == target_tok
            assert sel_tok == gold_sel
            assert tok.argmax(sel_logits) == target_tok
            report["argmax"] = {"target_tok": target_tok, "selected": sel_tok, "gold": gold_sel}

            # Optional FP32 logits path check on Decode T=1 reusing the resident lm_w_buf
            tok_fp32 = PyPTOTokenIO(backend, cfg, out_dtype="fp32", owns_backend=False)
            try:
                tok_fp32.prepare(include_batched_lm_head=False)
                h1 = _make_bf16_matrix(1, cfg.hidden_size, seed=5555, std=0.25)
                gold_f32 = F.linear(h1.float(), lm_w_host.float())
                actual_f32, _ = tok_fp32.lm_head(h1, lm_w_buf)
                assert isinstance(actual_f32, torch.Tensor) and actual_f32.dtype == torch.float32
                m_f32 = eval_logits_metrics(actual_f32, gold_f32, thresholds=FROZEN_P2_THRESHOLDS, top_k=5)
                assert m_f32["passed"], f"LM Head fp32 failed: {m_f32}"
                report["lm_head"]["fp32_T1"] = m_f32
            finally:
                tok_fp32.close()
        finally:
            backend.free_buffer(lm_w_buf)

        assert tok.registered_program_handles() == handles
        assert len(tok.registered_program_handles()) == 3
        assert backend.stats()["aicpu_dlopen_count"] == dlopen_after_prepare + 1  # +1 for fp32 lm_head_t1
        (evidence_dir / "token_io_metrics.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    finally:
        tok.close()
