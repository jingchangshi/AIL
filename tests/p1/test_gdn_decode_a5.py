"""CPU contract checks and Ascend950 PR NPU tests for P1.2 T=1 GDN Decode & Short Conv."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import ail.backends.pypto.gdn_decode as gdn_decode_mod
from ail.backends.pypto import PyPTOBackend, PyPTOBufferHandle
from ail.backends.pypto.gdn_decode import (
    PyPTOGdnDecode,
    make_delta_rule_decode_kernel,
    make_gdn_decode_step_kernel,
    make_short_conv_decode_kernel,
)
from ail.contracts.backend import BackendTarget, BufferSpec, ProgramSpec
from ail.contracts.errors import (
    CompilationError,
    InvalidBufferHandleError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn import (
    QWEN3_8_27B_GDN_CONFIG,
    Qwen38GdnConfig,
    delta_rule_decode_step,
    load_gdn_layer_weights,
    make_synthetic_gdn_weights,
    make_test_gdn_config,
    qk_norm_and_gates,
    short_conv_decode_step,
)
from runners.config import load_runtime_config
from tests.p1._path_utils import (
    resolve_pypto_lib_gdn_dir as _shared_resolve_pypto_lib_gdn_dir,
    resolve_real_layer0_paths as _shared_resolve_real_layer0_paths,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPTO_LIB_QWEN_DIR = _shared_resolve_pypto_lib_gdn_dir(REPO_ROOT) or (
    REPO_ROOT.parent / ".ail_deps" / "pypto-lib" / "models" / "qwen3_8_27b"
)
REAL_LAYER0_WEIGHT_PATH = _shared_resolve_real_layer0_paths(REPO_ROOT)[0]

# Frozen R1 numerical thresholds (frozen prior to NPU execution).
SINGLE_STEP_RTOL = 3e-2
SINGLE_STEP_ATOL = 3e-2
SINGLE_STEP_MIN_COS = 0.999
SINGLE_STEP_MAX_REL_L2 = 2e-2

MULTI_STEP_RTOL = 3e-2
MULTI_STEP_ATOL = 3e-2
MULTI_STEP_MIN_COS = 0.995
MULTI_STEP_MAX_REL_L2 = 3e-2


def _resolve_evidence_dir(tmp_path: Path) -> Path:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    base = cfg.evidence_dir
    if base is None:
        env_dir = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
        if env_dir:
            base = Path(env_dir)
    if base is None:
        base = tmp_path
    out_dir = base / "gdn"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _evaluate_frozen_metrics(
    actual: torch.Tensor,
    golden: torch.Tensor,
    *,
    rtol: float,
    atol: float,
    min_cos: float,
    max_rel_l2: float,
) -> dict[str, Any]:
    act_cpu = actual.detach().cpu()
    gold_cpu = golden.detach().cpu()
    if tuple(act_cpu.shape) != tuple(gold_cpu.shape):
        raise AssertionError(
            f"Shape mismatch: actual={tuple(act_cpu.shape)} vs golden={tuple(gold_cpu.shape)}"
        )

    act_f = act_cpu.to(torch.float64)
    gold_f = gold_cpu.to(torch.float64)
    nan_count = int(torch.isnan(act_f).sum().item())
    inf_count = int(torch.isinf(act_f).sum().item())

    diff = (act_f - gold_f).abs()
    tol = atol + rtol * gold_f.abs()
    mismatch_mask = (diff > tol) | torch.isnan(act_f) | torch.isinf(act_f)
    mismatch_count = int(mismatch_mask.sum().item())

    first_mismatch_index: list[int] | None = None
    if mismatch_count > 0:
        flat_idx = int(torch.nonzero(mismatch_mask.reshape(-1), as_tuple=False)[0].item())
        coord: list[int] = []
        rem = flat_idx
        for dim in reversed(act_cpu.shape):
            coord.append(rem % dim)
            rem //= dim
        first_mismatch_index = list(reversed(coord))

    max_abs_error = float(diff.max().item()) if diff.numel() > 0 else 0.0
    rel_denom = gold_f.abs().clamp(min=1e-8)
    max_rel_error = float((diff / rel_denom).max().item()) if diff.numel() > 0 else 0.0

    gold_norm = float(gold_f.norm().item())
    diff_norm = float(diff.norm().item())
    relative_l2_error = diff_norm / max(gold_norm, 1e-12)

    a_flat = act_f.reshape(-1)
    g_flat = gold_f.reshape(-1)
    a_norm = float(a_flat.norm().item())
    if a_norm == 0.0 and gold_norm == 0.0:
        cosine_similarity = 1.0
    elif a_norm == 0.0 or gold_norm == 0.0:
        cosine_similarity = 0.0
    else:
        cosine_similarity = float((torch.dot(a_flat, g_flat) / (a_norm * gold_norm)).item())

    passed = (
        nan_count == 0
        and inf_count == 0
        and mismatch_count == 0
        and cosine_similarity >= min_cos
        and relative_l2_error <= max_rel_l2
    )
    return {
        "passed": passed,
        "shape": list(act_cpu.shape),
        "dtype": str(act_cpu.dtype),
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
        "relative_l2_error": relative_l2_error,
        "cosine_similarity": cosine_similarity,
        "mismatch_count": mismatch_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "first_mismatch_index": first_mismatch_index,
        "thresholds": {
            "rtol": rtol,
            "atol": atol,
            "min_cos": min_cos,
            "max_rel_l2": max_rel_l2,
        },
    }


def _load_27b_weights_and_projections(
    steps: int,
    *,
    seed: int = 2026,
) -> tuple[Qwen38GdnConfig, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, str]:
    cfg = QWEN3_8_27B_GDN_CONFIG
    if REAL_LAYER0_WEIGHT_PATH.is_file():
        layer_w = load_gdn_layer_weights(REAL_LAYER0_WEIGHT_PATH, cfg, strict_bf16=True)
        weight_source = f"real_layer0:{REAL_LAYER0_WEIGHT_PATH.name}"
    else:
        layer_w = make_synthetic_gdn_weights(cfg, seed=seed)
        weight_source = "synthetic_bf16"

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((steps, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    with torch.no_grad():
        xf = x.to(torch.float32)
        qkv_raw = (xf @ layer_w.in_proj_qkv.to(torch.float32).t()).to(torch.bfloat16)
        a_proj = (xf @ layer_w.in_proj_a.to(torch.float32).t()).to(torch.bfloat16)
        b_proj = (xf @ layer_w.in_proj_b.to(torch.float32).t()).to(torch.bfloat16)
    weights = {
        "conv1d_weight": layer_w.conv1d_weight.contiguous(),
        "a_log": layer_w.a_log.contiguous(),
        "dt_bias": layer_w.dt_bias.contiguous(),
    }
    return cfg, weights, qkv_raw, a_proj, b_proj, weight_source


def _make_initial_states(
    cfg: Qwen38GdnConfig,
    *,
    nonzero: bool,
    seed: int = 77,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not nonzero:
        conv_s = torch.zeros((cfg.conv_state_rows, cfg.qkv_width), dtype=torch.float32)
        rec_s = torch.zeros(
            (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            dtype=torch.float32,
        )
        return conv_s, rec_s
    gen = torch.Generator(device="cpu").manual_seed(seed)
    conv_s = torch.randn((cfg.conv_state_rows, cfg.qkv_width), generator=gen, dtype=torch.float32) * 0.3
    rec_s = (
        torch.randn(
            (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            generator=gen,
            dtype=torch.float32,
        )
        * 0.05
    )
    return conv_s, rec_s


def _make_onboard_backend(evidence_dir: Path) -> PyPTOBackend:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    target = BackendTarget(
        backend_type=cfg.backend_type,
        execution_mode="onboard",
        runtime_kind="tensormap_and_ringbuffer",
        device_id=cfg.logical_device_id,
    )
    compile_root = evidence_dir.parent / "build_output"
    return PyPTOBackend(target=target, compile_root=compile_root, save_kernels=True)


def _alloc_decode_buffers(
    backend: PyPTOBackend,
    cfg: Qwen38GdnConfig,
    weights: dict[str, torch.Tensor],
    conv_init: torch.Tensor,
    rec_init: torch.Tensor,
    *,
    slot_id: int,
    out_dtype: str = "bf16",
) -> dict[str, Any]:
    h = cfg.linear_num_value_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    k_dim = cfg.linear_conv_kernel_dim
    return {
        "conv1d_weight": backend.alloc_buffer(
            BufferSpec((cfg.qkv_width, 1, k_dim), "bf16", "weight"),
            slot_id=slot_id,
            init_data=weights["conv1d_weight"],
        ),
        "a_log": backend.alloc_buffer(
            BufferSpec((h,), "bf16", "weight"),
            slot_id=slot_id,
            init_data=weights["a_log"],
        ),
        "dt_bias": backend.alloc_buffer(
            BufferSpec((h,), "bf16", "weight"),
            slot_id=slot_id,
            init_data=weights["dt_bias"],
        ),
        "conv_state": backend.alloc_buffer(
            BufferSpec((cfg.conv_state_rows, cfg.qkv_width), "fp32", "state"),
            slot_id=slot_id,
            init_data=conv_init,
        ),
        "recurrent_state": backend.alloc_buffer(
            BufferSpec((h, dk, dv), "fp32", "state"),
            slot_id=slot_id,
            init_data=rec_init,
        ),
        "qkv_raw": backend.alloc_buffer(
            BufferSpec((1, cfg.qkv_width), "bf16", "io", zero_init=True),
            slot_id=slot_id,
        ),
        "a_proj": backend.alloc_buffer(
            BufferSpec((1, h), "bf16", "io", zero_init=True),
            slot_id=slot_id,
        ),
        "b_proj": backend.alloc_buffer(
            BufferSpec((1, h), "bf16", "io", zero_init=True),
            slot_id=slot_id,
        ),
        "out_o": backend.alloc_buffer(
            BufferSpec((1, cfg.value_width), out_dtype, "io", zero_init=True),
            slot_id=slot_id,
        ),
    }


def _free_buffer_dict(backend: PyPTOBackend, bufs: dict[str, Any]) -> None:
    for handle in bufs.values():
        if getattr(handle, "is_valid", False):
            backend.free_buffer(handle)


def _write_decode_evidence(evidence_dir: Path, name: str, payload: dict[str, Any]) -> None:
    path = evidence_dir / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CPU Unit & Compile-Only Contract Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_cpu_gdn_decode_contract_validation_and_tile_geometry() -> None:
    bad_cfg_qkv = Qwen38GdnConfig(
        name="bad_qkv",
        hidden_size=32,
        linear_num_value_heads=3,
        linear_num_key_heads=1,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
    )
    # qkv_width = 2*8 + 24 = 40 (not divisible by 16) -> rejected explicitly
    with pytest.raises(UnsupportedShapeError, match="qkv_width"):
        make_gdn_decode_step_kernel(bad_cfg_qkv)

    bad_cfg_dk = Qwen38GdnConfig(
        name="bad_dk",
        hidden_size=32,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
    )
    with pytest.raises(UnsupportedShapeError, match="linear_key_head_dim"):
        make_delta_rule_decode_kernel(bad_cfg_dk)

    with pytest.raises(UnsupportedShapeError, match="out_dtype"):
        make_short_conv_decode_kernel(make_test_gdn_config(), out_dtype="int8")

    # Verify dummy backend contract guards without loading CANN or touching NPU.
    class _FakeWorker:
        aicpu_dlopen_count = 0
        host_dlopen_count = 0

        def close(self) -> None:
            return None

    fake_backend = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "simpler", 0),
        worker_factory=lambda _t, _r: _FakeWorker(),
        save_kernels=False,
    )
    try:
        dec_27b = PyPTOGdnDecode(fake_backend, QWEN3_8_27B_GDN_CONFIG)
        tc_27b = dec_27b.tile_contract()
        assert tc_27b.logical_t == 1
        assert tc_27b.physical_t == 1
        assert tc_27b.uses_cube_matmul is False
        assert tc_27b.h_logical == 48 and tc_27b.h_physical_pad == 48
        assert tc_27b.hg_logical == 16 and tc_27b.hg_physical_pad == 16

        dec_small = PyPTOGdnDecode(fake_backend, make_test_gdn_config())
        tc_small = dec_small.tile_contract()
        assert tc_small.logical_t == 1 and tc_small.physical_t == 1
        assert tc_small.hg_logical == 2 and tc_small.hg_physical_pad == 8
        assert tc_small.h_logical == 6 and tc_small.h_physical_pad == 16

        with pytest.raises(CompilationError, match="prepare"):
            stub = SimpleNamespace(handle_id="x", shape=(1, 160), dtype="bf16", slot_id=0, is_valid=True)
            dec_small.run_decode_step(
                qkv_raw=stub,  # type: ignore[arg-type]
                a_proj=stub,  # type: ignore[arg-type]
                b_proj=stub,  # type: ignore[arg-type]
                conv1d_weight=stub,  # type: ignore[arg-type]
                a_log=stub,  # type: ignore[arg-type]
                dt_bias=stub,  # type: ignore[arg-type]
                conv_state=stub,  # type: ignore[arg-type]
                recurrent_state=stub,  # type: ignore[arg-type]
                out_o=stub,  # type: ignore[arg-type]
            )
    finally:
        fake_backend.close()


@pytest.mark.cpu
def test_cpu_gdn_decode_challenger_validation_and_runtime_guards() -> None:
    class _FakeWorker:
        aicpu_dlopen_count = 0
        host_dlopen_count = 0

        def close(self) -> None:
            return None

    tmr_backend = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "simpler", 0),
        worker_factory=lambda _t, _r: _FakeWorker(),
        save_kernels=False,
    )
    pc_backend = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
        worker_factory=lambda _t, _r: _FakeWorker(),
        save_kernels=False,
    )
    try:
        # Challenge 1: dv % 16 != 0 (dv=8, dv=24) must fail fast with UnsupportedShapeError for bf16,
        # while fp32 (requiring dv % 8 == 0 and val_w % dk == 0) is accepted consistently.
        for dv in (8, 24):
            cfg_dv = make_test_gdn_config(
                hidden_size=32,
                num_value_heads=4,
                num_key_heads=2,
                key_head_dim=16,
                value_head_dim=dv,
            )
            with pytest.raises(UnsupportedShapeError, match="linear_value_head_dim"):
                PyPTOGdnDecode(tmr_backend, cfg_dv, out_dtype="bf16")
            with pytest.raises(UnsupportedShapeError, match="linear_value_head_dim"):
                make_gdn_decode_step_kernel(cfg_dv, out_dtype="bf16")
            with pytest.raises(UnsupportedShapeError, match="linear_value_head_dim"):
                make_delta_rule_decode_kernel(cfg_dv, out_dtype="bf16")
            with pytest.raises(UnsupportedShapeError, match="linear_value_head_dim"):
                make_short_conv_decode_kernel(cfg_dv, out_dtype="bf16")

            dec_fp32 = PyPTOGdnDecode(tmr_backend, cfg_dv, out_dtype="fp32")
            assert dec_fp32.tile_contract().dv_tile == 8

        # Challenge 3: __init__, tile_contract, and make_* enforce identical dk / val_w % dk rules.
        bad_dk_configs = [
            make_test_gdn_config(
                hidden_size=32,
                num_value_heads=4,
                num_key_heads=2,
                key_head_dim=8,
                value_head_dim=16,
            ),
            make_test_gdn_config(
                hidden_size=32,
                num_value_heads=4,
                num_key_heads=2,
                key_head_dim=24,
                value_head_dim=48,
            ),
        ]
        for bad_cfg in bad_dk_configs:
            with pytest.raises(UnsupportedShapeError, match="linear_key_head_dim"):
                PyPTOGdnDecode(tmr_backend, bad_cfg)
            with pytest.raises(UnsupportedShapeError, match="linear_key_head_dim"):
                make_gdn_decode_step_kernel(bad_cfg)
            with pytest.raises(UnsupportedShapeError, match="linear_key_head_dim"):
                make_delta_rule_decode_kernel(bad_cfg)
            with pytest.raises(UnsupportedShapeError, match="linear_key_head_dim"):
                make_short_conv_decode_kernel(bad_cfg)

        bad_val_div_cfg = make_test_gdn_config(
            hidden_size=32,
            num_value_heads=3,
            num_key_heads=1,
            key_head_dim=32,
            value_head_dim=16,
        )
        with pytest.raises(UnsupportedShapeError, match="value_width"):
            PyPTOGdnDecode(tmr_backend, bad_val_div_cfg)
        with pytest.raises(UnsupportedShapeError, match="value_width"):
            make_gdn_decode_step_kernel(bad_val_div_cfg)

        # Challenge 4: runtime validation against backend target runtime_kind.
        with pytest.raises(CompilationError, match="does not match"):
            PyPTOGdnDecode(tmr_backend, make_test_gdn_config(), runtime="percounter")
        with pytest.raises(CompilationError, match="does not match"):
            PyPTOGdnDecode(pc_backend, make_test_gdn_config(), runtime="tensormap_and_ringbuffer")

        dec_alias = PyPTOGdnDecode(tmr_backend, make_test_gdn_config(), runtime="simpler")
        assert dec_alias.runtime == "tensormap_and_ringbuffer"
        dec_default = PyPTOGdnDecode(pc_backend, make_test_gdn_config())
        assert dec_default.runtime == "percounter"
    finally:
        tmr_backend.close()
        pc_backend.close()


@pytest.mark.cpu
def test_cpu_gdn_decode_dual_instance_shared_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Challenge 2: dual PyPTOGdnDecode instances on one PyPTOBackend never collide/unregister."""
    cfg = make_test_gdn_config()

    class _DummyParamInfo:
        def __init__(self, name: str, direction: str, shape: tuple[int, ...], dtype: str) -> None:
            self.name = name
            self.direction = direction
            self.shape = shape
            self.dtype = dtype

    class _DummyReg:
        def __init__(self, compiled: Any, worker: Any) -> None:
            self._compiled = compiled
            self._worker = worker
            self.closed = False

        def unregister(self) -> None:
            self.closed = True

        def _mark_closed(self) -> None:
            self.closed = True

        def __call__(self, *args: Any) -> None:
            if self.closed:
                raise RuntimeError("RegistrationHandle closed")
            self._worker.runs.append((self._compiled.kernel_name, len(args)))

    class _DummyCompiled:
        def __init__(self, kernel_name: str, param_infos: tuple[_DummyParamInfo, ...], out_idx: tuple[int, ...]) -> None:
            self.kernel_name = kernel_name
            self.output_dir = str(tmp_path)
            self.platform = "a5"
            self.runtime_name = "tensormap_and_ringbuffer"
            self.chip_callable = object()
            self._param_infos = param_infos
            self._out_idx = out_idx

        def _get_metadata(self) -> tuple[tuple[_DummyParamInfo, ...], tuple[int, ...], tuple[Any, ...]]:
            return self._param_infos, self._out_idx, ()

        def _host_tensor_indices(self) -> tuple[int, ...]:
            return ()

    class _DummyWorker:
        def __init__(self) -> None:
            self.aicpu_dlopen_count = 0
            self.host_dlopen_count = 0
            self.register_calls = 0
            self.runs: list[tuple[str, int]] = []
            self._next_ptr = 0x10000
            self._tensors: dict[int, torch.Tensor] = {}

        def register(self, compiled: Any) -> _DummyReg:
            self.register_calls += 1
            self.aicpu_dlopen_count += 1
            return _DummyReg(compiled, self)

        def alloc_tensor(
            self,
            shape: tuple[int, ...],
            dtype: torch.dtype,
            *,
            init: torch.Tensor | None = None,
            exportable: bool = False,
        ) -> Any:
            assert exportable is False
            ptr = self._next_ptr
            self._next_ptr += 0x1000
            t = init.clone().contiguous() if init is not None else torch.empty(shape, dtype=dtype)
            self._tensors[ptr] = t
            return SimpleNamespace(
                data_ptr=ptr,
                shape=tuple(shape),
                dtype=dtype,
                nbytes=t.numel() * t.element_size(),
                _pypto_wire_tensor=object(),
            )

        def free_tensor(self, dt: Any) -> None:
            self._tensors.pop(dt.data_ptr, None)

        def close(self) -> None:
            return None

    compile_calls = 0

    def _fake_jit(kernel_name: str, out_idx: tuple[int, ...], specs: list[tuple[str, str, tuple[int, ...], str]]) -> Any:
        param_infos = tuple(_DummyParamInfo(n, d, s, dt) for n, d, s, dt in specs)

        class _FakeJit:
            def compile(self, *args: Any, config: Any = None) -> _DummyCompiled:
                nonlocal compile_calls
                compile_calls += 1
                return _DummyCompiled(kernel_name, param_infos, out_idx)

        return _FakeJit()

    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    k_dim = cfg.linear_conv_kernel_dim

    monkeypatch.setattr(
        gdn_decode_mod,
        "make_gdn_decode_step_kernel",
        lambda _cfg, *, out_dtype="bf16": _fake_jit(
            "gdn_decode_step_kernel",
            (8,),
            [
                ("qkv_raw", "In", (1, cfg.qkv_width), "bf16"),
                ("a_proj", "In", (1, h), "bf16"),
                ("b_proj", "In", (1, h), "bf16"),
                ("conv1d_weight", "In", (cfg.qkv_width, 1, k_dim), "bf16"),
                ("a_log", "In", (h,), "bf16"),
                ("dt_bias", "In", (h,), "bf16"),
                ("conv_state", "InOut", (cfg.conv_state_rows, cfg.qkv_width), "fp32"),
                ("recurrent_state", "InOut", (h, dk, dv), "fp32"),
                ("out_o", "Out", (1, cfg.value_width), out_dtype),
            ],
        ),
    )
    monkeypatch.setattr(
        gdn_decode_mod,
        "make_short_conv_decode_kernel",
        lambda _cfg, *, out_dtype="fp32": _fake_jit(
            "short_conv_decode_kernel",
            (3,),
            [
                ("qkv_raw", "In", (1, cfg.qkv_width), "bf16"),
                ("conv1d_weight", "In", (cfg.qkv_width, 1, k_dim), "bf16"),
                ("conv_state", "InOut", (cfg.conv_state_rows, cfg.qkv_width), "fp32"),
                ("qkv_conv", "Out", (1, cfg.qkv_width), out_dtype),
            ],
        ),
    )
    monkeypatch.setattr(
        gdn_decode_mod,
        "make_delta_rule_decode_kernel",
        lambda _cfg, *, out_dtype="bf16": _fake_jit(
            "delta_rule_decode_kernel",
            (6,),
            [
                ("q", "In", (1, hg, dk), "fp32"),
                ("k", "In", (1, hg, dk), "fp32"),
                ("v", "In", (1, h, dv), "fp32"),
                ("beta", "In", (1, h), "fp32"),
                ("g", "In", (1, h), "fp32"),
                ("recurrent_state", "InOut", (h, dk, dv), "fp32"),
                ("out_o", "Out", (1, h, dv), out_dtype),
            ],
        ),
    )

    worker = _DummyWorker()
    backend = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0),
        compile_root=tmp_path,
        worker_factory=lambda _t, _r: worker,
        save_kernels=False,
    )
    try:
        dec1 = PyPTOGdnDecode(backend, cfg, out_dtype="bf16")
        dec2 = PyPTOGdnDecode(backend, cfg, out_dtype="bf16")
        dec1.prepare()
        dec2.prepare()

        assert compile_calls == 3
        assert worker.register_calls == 3
        assert dec1.decode_program is not None and dec1.decode_program.is_registered
        assert dec2.decode_program is not None and dec2.decode_program.is_registered
        assert dec1.short_conv_program is not None and dec1.short_conv_program.is_registered
        assert dec2.short_conv_program is not None and dec2.short_conv_program.is_registered
        assert dec1.delta_rule_program is not None and dec1.delta_rule_program.is_registered
        assert dec2.delta_rule_program is not None and dec2.delta_rule_program.is_registered

        bufs = {
            "qkv_raw": backend.alloc_buffer(BufferSpec((1, cfg.qkv_width), "bf16", "io", zero_init=True)),
            "a_proj": backend.alloc_buffer(BufferSpec((1, h), "bf16", "io", zero_init=True)),
            "b_proj": backend.alloc_buffer(BufferSpec((1, h), "bf16", "io", zero_init=True)),
            "conv1d_weight": backend.alloc_buffer(
                BufferSpec((cfg.qkv_width, 1, k_dim), "bf16", "weight", zero_init=True)
            ),
            "a_log": backend.alloc_buffer(BufferSpec((h,), "bf16", "weight", zero_init=True)),
            "dt_bias": backend.alloc_buffer(BufferSpec((h,), "bf16", "weight", zero_init=True)),
            "conv_state": backend.alloc_buffer(
                BufferSpec((cfg.conv_state_rows, cfg.qkv_width), "fp32", "state", zero_init=True)
            ),
            "recurrent_state": backend.alloc_buffer(
                BufferSpec((h, dk, dv), "fp32", "state", zero_init=True)
            ),
            "out_o": backend.alloc_buffer(BufferSpec((1, cfg.value_width), "bf16", "io", zero_init=True)),
        }
        dec1.run_decode_step(**bufs)
        dec2.run_decode_step(**bufs)
        dec1.run_decode_step(**bufs)
        assert len(worker.runs) == 3

        # Unregistering then calling sibling prepare() re-registers the shared handle
        # in-place without recompiling, keeping both dec1 and dec2 runnable.
        assert dec1.decode_program is dec2.decode_program
        orig_handle = dec1.decode_program
        backend.unregister(dec1.decode_program)
        assert not dec1.decode_program.is_registered
        assert not dec2.decode_program.is_registered

        compile_before = compile_calls
        reg_before = worker.register_calls
        dec2.prepare()
        assert compile_calls == compile_before
        assert worker.register_calls == reg_before + 1
        assert dec2.decode_program is orig_handle
        assert dec1.decode_program is orig_handle
        assert dec1.decode_program.is_registered is True
        assert dec2.decode_program.is_registered is True
        dec1.run_decode_step(**bufs)
        dec2.run_decode_step(**bufs)
        assert len(worker.runs) == 5

        # Differing rms_norm_eps instances must never collide on decode_program program_id/cache.
        cfg_eps_other = make_test_gdn_config(rms_norm_eps=1.0)
        dec_other_eps = PyPTOGdnDecode(backend, cfg_eps_other, out_dtype="bf16")
        dec_other_eps.prepare()
        assert dec_other_eps.decode_program is not None
        assert dec_other_eps.decode_program is not dec1.decode_program
        assert dec_other_eps.decode_program.program_id != dec1.decode_program.program_id
        assert compile_calls == compile_before + 1
        assert worker.register_calls == reg_before + 2
        assert dec_other_eps.short_conv_program is dec1.short_conv_program
        assert dec_other_eps.delta_rule_program is dec1.delta_rule_program

        # If a cached handle is no longer present in backend._programs, prepare() falls back to recompile.
        backend._programs.pop(dec_other_eps.decode_program.program_id, None)
        assert not dec_other_eps.decode_program.is_registered
        dec_other_eps.prepare()
        assert dec_other_eps.decode_program.is_registered is True
        assert compile_calls == compile_before + 2

        _free_buffer_dict(backend, bufs)
    finally:
        backend.close()


@pytest.mark.cpu
def test_cpu_decode_golden_matches_pypto_lib_reference() -> None:
    if not PYPTO_LIB_QWEN_DIR.is_dir():
        pytest.skip(f"pypto-lib not found at {PYPTO_LIB_QWEN_DIR}")
    if str(PYPTO_LIB_QWEN_DIR) not in sys.path:
        sys.path.insert(0, str(PYPTO_LIB_QWEN_DIR))

    import reference as ref_mod  # type: ignore[import-not-found]

    cfg = make_test_gdn_config()
    weights = make_synthetic_gdn_weights(cfg, seed=19)
    conv_s, rec_s = _make_initial_states(cfg, nonzero=True, seed=29)
    gen = torch.Generator(device="cpu").manual_seed(39)
    qkv = (torch.randn((4, cfg.qkv_width), generator=gen) * 0.25).to(torch.bfloat16)
    a_p = (torch.randn((4, cfg.linear_num_value_heads), generator=gen) * 0.25).to(torch.bfloat16)
    b_p = (torch.randn((4, cfg.linear_num_value_heads), generator=gen) * 0.25).to(torch.bfloat16)

    ref_conv, ref_conv_state = ref_mod.recurrent_short_conv(
        qkv, weights.conv1d_weight, initial_state=conv_s
    )
    cur_c = conv_s.double().clone()
    cur_r = rec_s.double().clone()
    outs = []
    for t in range(4):
        c_out, cur_c = short_conv_decode_step(
            qkv[t : t + 1], weights.conv1d_weight, cur_c, compute_dtype=torch.float64
        )
        assert (c_out[0] - ref_conv[t]).abs().max().item() < 1e-12
        q_r, k_r, v_r = torch.split(
            c_out, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1
        )
        qn, kn, beta, g = qk_norm_and_gates(
            q_r.reshape(1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
            k_r.reshape(1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
            a_p[t : t + 1],
            b_p[t : t + 1],
            weights.a_log,
            weights.dt_bias,
            eps=cfg.rms_norm_eps,
            compute_dtype=torch.float64,
        )
        o_t, cur_r = delta_rule_decode_step(
            qn,
            kn,
            v_r.reshape(1, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
            beta,
            g,
            cur_r,
            compute_dtype=torch.float64,
        )
        outs.append(o_t)

    assert (cur_c - ref_conv_state).abs().max().item() < 1e-12
    q_all, k_all, v_all = torch.split(ref_conv, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
    q_ref, k_ref, b_ref, g_ref = ref_mod.qk_norm_gate(
        q_all.reshape(4, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
        k_all.reshape(4, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
        a_p,
        b_p,
        weights.a_log,
        weights.dt_bias,
    )
    o_ref, r_ref = ref_mod.recurrent_delta_rule(
        q_ref,
        k_ref,
        v_all.reshape(4, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
        b_ref,
        g_ref,
        initial_state=rec_s,
    )
    assert (torch.cat(outs, dim=0) - o_ref).abs().max().item() < 1e-12
    assert (cur_r - r_ref).abs().max().item() < 1e-12


@pytest.mark.cpu
def test_cpu_compile_only_a5_decode_kernels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if importlib.util.find_spec("pypto") is None:
        pytest.skip("pypto not installed")
    if importlib.util.find_spec("ptoas") is None and not os.environ.get("PTOAS_ROOT"):
        pytest.skip("ptoas not installed")

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    from pypto.backend import BackendType
    from pypto.runtime import ExecutionMode, RunConfig

    for cfg, label, out_dtype in [
        (QWEN3_8_27B_GDN_CONFIG, "27b_bf16", "bf16"),
        (make_test_gdn_config(), "small_bf16", "bf16"),
        (
            make_test_gdn_config(
                hidden_size=32,
                num_value_heads=4,
                num_key_heads=2,
                key_head_dim=16,
                value_head_dim=32,
                conv_kernel_dim=2,
            ),
            "asym_bf16",
            "bf16",
        ),
        (
            make_test_gdn_config(
                hidden_size=32,
                num_value_heads=4,
                num_key_heads=2,
                key_head_dim=16,
                value_head_dim=8,
            ),
            "dv8_fp32",
            "fp32",
        ),
        (
            make_test_gdn_config(
                hidden_size=32,
                num_value_heads=4,
                num_key_heads=2,
                key_head_dim=16,
                value_head_dim=24,
            ),
            "dv24_fp32",
            "fp32",
        ),
    ]:
        run_cfg = RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            device_id=0,
            save_kernels=True,
            save_kernels_dir=str(tmp_path / label),
        )
        fn = make_gdn_decode_step_kernel(cfg, out_dtype=out_dtype)
        out_torch = torch.bfloat16 if out_dtype == "bf16" else torch.float32
        compiled = fn.compile(
            torch.empty((1, cfg.qkv_width), dtype=torch.bfloat16),
            torch.empty((1, cfg.linear_num_value_heads), dtype=torch.bfloat16),
            torch.empty((1, cfg.linear_num_value_heads), dtype=torch.bfloat16),
            torch.empty((cfg.qkv_width, 1, cfg.linear_conv_kernel_dim), dtype=torch.bfloat16),
            torch.empty((cfg.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((cfg.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((cfg.conv_state_rows, cfg.qkv_width), dtype=torch.float32),
            torch.empty(
                (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                dtype=torch.float32,
            ),
            torch.empty((1, cfg.value_width), dtype=out_torch),
            config=run_cfg,
        )
        assert compiled is not None


@pytest.mark.cpu
def test_cpu_compile_only_rms_norm_eps_distinct_cache_and_cpp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if importlib.util.find_spec("pypto") is None:
        pytest.skip("pypto not installed")
    if importlib.util.find_spec("ptoas") is None and not os.environ.get("PTOAS_ROOT"):
        pytest.skip("ptoas not installed")

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")

    class _Reg:
        def __init__(self) -> None:
            self.closed = False

        def unregister(self) -> None:
            self.closed = True

        def _mark_closed(self) -> None:
            self.closed = True

    class _Worker:
        def __init__(self) -> None:
            self.aicpu_dlopen_count = 0
            self.host_dlopen_count = 0
            self.register_calls = 0

        def register(self, _compiled: Any) -> _Reg:
            self.register_calls += 1
            self.aicpu_dlopen_count += 1
            return _Reg()

        def close(self) -> None:
            return None

    worker = _Worker()
    backend = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0),
        compile_root=tmp_path,
        worker_factory=lambda _t, _r: worker,
        save_kernels=True,
    )
    orig_compile = backend.compile
    monkeypatch.setattr(
        backend,
        "compile",
        lambda spec, fn, samples, **kw: orig_compile(spec, fn, samples, eager_assemble=False, **kw),
    )
    try:
        dec_a = PyPTOGdnDecode(backend, make_test_gdn_config(rms_norm_eps=1e-6), out_dtype="bf16")
        dec_b = PyPTOGdnDecode(backend, make_test_gdn_config(rms_norm_eps=1.0), out_dtype="bf16")
        dec_a.prepare()
        dec_b.prepare()

        assert dec_a.decode_program is not None and dec_b.decode_program is not None
        assert dec_a.decode_program.program_id != dec_b.decode_program.program_id
        assert dec_a.decode_program is not dec_b.decode_program
        assert worker.register_calls == 4

        cpp_a = (Path(dec_a.decode_program.compile_dir) / "kernels" / "aiv" / "qk_norm_dec.cpp").read_text(
            encoding="utf-8"
        )
        cpp_b = (Path(dec_b.decode_program.compile_dir) / "kernels" / "aiv" / "qk_norm_dec.cpp").read_text(
            encoding="utf-8"
        )
        assert "9.99999997E-7f" in cpp_a
        assert "1.0f" not in cpp_a
        assert "1.0f" in cpp_b
        assert "9.99999997E-7f" not in cpp_b
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Ascend950 PR Real-Device NPU Tests
# ---------------------------------------------------------------------------


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_short_conv_decode_isolated_zero_and_nonzero(tmp_path: Path) -> None:
    ev_dir = _resolve_evidence_dir(tmp_path)
    cfg, weights, qkv_raw, _, _, weight_source = _load_27b_weights_and_projections(steps=2, seed=101)
    backend = _make_onboard_backend(ev_dir)
    try:
        dec = PyPTOGdnDecode(backend, cfg, out_dtype="bf16")
        dec.prepare()
        dlopen_base = backend.stats()["aicpu_dlopen_count"]

        w_buf = backend.alloc_buffer(
            BufferSpec((cfg.qkv_width, 1, cfg.linear_conv_kernel_dim), "bf16", "weight"),
            slot_id=0,
            init_data=weights["conv1d_weight"],
        )
        qkv_buf = backend.alloc_buffer(
            BufferSpec((1, cfg.qkv_width), "bf16", "io", zero_init=True),
            slot_id=0,
        )
        out_buf = backend.alloc_buffer(
            BufferSpec((1, cfg.qkv_width), "bf16", "io", zero_init=True),
            slot_id=0,
        )

        # Compare zero vs nonzero initial conv_state at step 0, plus shift at step 1
        results: dict[str, Any] = {"weight_source": weight_source}
        outputs_by_mode: dict[str, torch.Tensor] = {}
        for mode_name, nonzero in (("zero_init", False), ("nonzero_init", True)):
            cstate_init, _ = _make_initial_states(cfg, nonzero=nonzero, seed=202)
            cstate_buf = backend.alloc_buffer(
                BufferSpec((cfg.conv_state_rows, cfg.qkv_width), "fp32", "state"),
                slot_id=0,
                init_data=cstate_init,
            )
            gold_c = cstate_init.double().clone()
            step_records = []
            for t in range(2):
                backend.copy_h2d(qkv_buf, qkv_raw[t : t + 1])
                stats_before = backend.stats()
                res = dec.run_short_conv_decode(
                    qkv_raw=qkv_buf,
                    conv1d_weight=w_buf,
                    conv_state=cstate_buf,
                    qkv_conv=out_buf,
                )
                stats_after = backend.stats()
                assert res.copy_bytes_h2d == 0
                assert res.copy_bytes_d2h == 0
                assert stats_after["h2d_bytes"] == stats_before["h2d_bytes"]
                assert stats_after["d2h_bytes"] == stats_before["d2h_bytes"]
                assert stats_after["aicpu_dlopen_count"] == dlopen_base

                gold_y, gold_c = short_conv_decode_step(
                    qkv_raw[t : t + 1], weights["conv1d_weight"], gold_c, compute_dtype=torch.float64
                )
                actual_y = backend.copy_d2h(out_buf)
                if t == 0:
                    outputs_by_mode[mode_name] = actual_y.clone()
                m_y = _evaluate_frozen_metrics(
                    actual_y,
                    gold_y,
                    rtol=SINGLE_STEP_RTOL,
                    atol=SINGLE_STEP_ATOL,
                    min_cos=SINGLE_STEP_MIN_COS,
                    max_rel_l2=SINGLE_STEP_MAX_REL_L2,
                )
                assert m_y["passed"], f"short_conv {mode_name} step {t} failed: {m_y}"
                step_records.append(m_y)

            actual_cstate = backend.copy_d2h(cstate_buf)
            m_state = _evaluate_frozen_metrics(
                actual_cstate,
                gold_c,
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            assert m_state["passed"], f"conv_state {mode_name} failed: {m_state}"
            results[mode_name] = {"steps": step_records, "conv_state": m_state}
            backend.free_buffer(cstate_buf)

        nz_delta = float(
            (outputs_by_mode["nonzero_init"].float() - outputs_by_mode["zero_init"].float())
            .abs()
            .max()
            .item()
        )
        assert nz_delta > 1e-4, f"Expected nonzero conv_state contrast > 1e-4, got {nz_delta}"
        results["nonzero_contrast_max_abs"] = nz_delta

        for h in (w_buf, qkv_buf, out_buf):
            backend.free_buffer(h)
        _write_decode_evidence(ev_dir, "p1_decode_short_conv_isolated.json", results)
    finally:
        backend.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_delta_rule_decode_isolated_zero_and_nonzero(tmp_path: Path) -> None:
    ev_dir = _resolve_evidence_dir(tmp_path)
    cfg = QWEN3_8_27B_GDN_CONFIG
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim

    gen = torch.Generator(device="cpu").manual_seed(303)
    q = torch.nn.functional.normalize(torch.randn((1, hg, dk), generator=gen), dim=-1) * (dk ** -0.5)
    k = torch.nn.functional.normalize(torch.randn((1, hg, dk), generator=gen), dim=-1)
    v = torch.randn((1, h, dv), generator=gen) * 0.5
    beta = torch.sigmoid(torch.randn((1, h), generator=gen))
    # Moderate decay so initial state strongly influences both out_o and final recurrent_state.
    g = -0.05 * torch.ones((1, h), dtype=torch.float32)

    backend = _make_onboard_backend(ev_dir)
    try:
        dec = PyPTOGdnDecode(backend, cfg, out_dtype="bf16")
        dec.prepare()
        dlopen_base = backend.stats()["aicpu_dlopen_count"]

        q_buf = backend.alloc_buffer(BufferSpec((1, hg, dk), "fp32", "io"), init_data=q)
        k_buf = backend.alloc_buffer(BufferSpec((1, hg, dk), "fp32", "io"), init_data=k)
        v_buf = backend.alloc_buffer(BufferSpec((1, h, dv), "fp32", "io"), init_data=v)
        b_buf = backend.alloc_buffer(BufferSpec((1, h), "fp32", "io"), init_data=beta)
        g_buf = backend.alloc_buffer(BufferSpec((1, h), "fp32", "io"), init_data=g)
        o_buf = backend.alloc_buffer(BufferSpec((1, h, dv), "bf16", "io", zero_init=True))

        results: dict[str, Any] = {}
        outs_by_mode: dict[str, torch.Tensor] = {}
        states_by_mode: dict[str, torch.Tensor] = {}
        for mode_name, nonzero in (("zero_init", False), ("nonzero_init", True)):
            _, rstate_init = _make_initial_states(cfg, nonzero=nonzero, seed=404)
            rstate_buf = backend.alloc_buffer(
                BufferSpec((h, dk, dv), "fp32", "state"),
                init_data=rstate_init,
            )
            stats_before = backend.stats()
            res = dec.run_delta_rule_decode(
                q=q_buf,
                k=k_buf,
                v=v_buf,
                beta=b_buf,
                g=g_buf,
                recurrent_state=rstate_buf,
                out_o=o_buf,
            )
            stats_after = backend.stats()
            assert res.copy_bytes_h2d == 0
            assert res.copy_bytes_d2h == 0
            assert stats_after["h2d_bytes"] == stats_before["h2d_bytes"]
            assert stats_after["d2h_bytes"] == stats_before["d2h_bytes"]
            assert stats_after["aicpu_dlopen_count"] == dlopen_base

            gold_o, gold_s = delta_rule_decode_step(
                q, k, v, beta, g, rstate_init, compute_dtype=torch.float64
            )
            actual_o = backend.copy_d2h(o_buf)
            actual_s = backend.copy_d2h(rstate_buf)
            outs_by_mode[mode_name] = actual_o.clone()
            states_by_mode[mode_name] = actual_s.clone()

            m_o = _evaluate_frozen_metrics(
                actual_o,
                gold_o,
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            m_s = _evaluate_frozen_metrics(
                actual_s,
                gold_s,
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            assert m_o["passed"], f"delta_rule out {mode_name} failed: {m_o}"
            assert m_s["passed"], f"delta_rule state {mode_name} failed: {m_s}"
            results[mode_name] = {"out_o": m_o, "recurrent_state": m_s}
            backend.free_buffer(rstate_buf)

        o_delta = float(
            (outs_by_mode["nonzero_init"].float() - outs_by_mode["zero_init"].float())
            .abs()
            .max()
            .item()
        )
        s_delta = float(
            (states_by_mode["nonzero_init"] - states_by_mode["zero_init"]).abs().max().item()
        )
        assert o_delta > 1e-4, f"Expected nonzero initial state output contrast > 1e-4, got {o_delta}"
        assert s_delta > 1e-4, f"Expected nonzero initial state update contrast > 1e-4, got {s_delta}"
        results["nonzero_out_contrast_max_abs"] = o_delta
        results["nonzero_state_contrast_max_abs"] = s_delta

        for hbuf in (q_buf, k_buf, v_buf, b_buf, g_buf, o_buf):
            backend.free_buffer(hbuf)
        _write_decode_evidence(ev_dir, "p1_decode_delta_rule_isolated.json", results)
    finally:
        backend.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_gdn_decode_single_and_continuous_2_8_32_steps(tmp_path: Path) -> None:
    ev_dir = _resolve_evidence_dir(tmp_path)
    steps = 32
    cfg, weights, qkv_raw, a_proj, b_proj, weight_source = _load_27b_weights_and_projections(
        steps=steps, seed=2026
    )
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim

    backend = _make_onboard_backend(ev_dir)
    try:
        dec = PyPTOGdnDecode(backend, cfg, out_dtype="bf16")
        dec.prepare()
        dlopen_after_prepare = backend.stats()["aicpu_dlopen_count"]

        # 1. Single-step comparison: zero vs nonzero initial state
        single_step_report: dict[str, Any] = {}
        single_outs: dict[str, torch.Tensor] = {}
        for mode_name, nonzero in (("zero_init", False), ("nonzero_init", True)):
            c_init, r_init = _make_initial_states(cfg, nonzero=nonzero, seed=505)
            bufs = _alloc_decode_buffers(backend, cfg, weights, c_init, r_init, slot_id=0, out_dtype="bf16")
            backend.copy_h2d(bufs["qkv_raw"], qkv_raw[0:1])
            backend.copy_h2d(bufs["a_proj"], a_proj[0:1])
            backend.copy_h2d(bufs["b_proj"], b_proj[0:1])

            stats_before = backend.stats()
            res = dec.run_decode_step(
                qkv_raw=bufs["qkv_raw"],
                a_proj=bufs["a_proj"],
                b_proj=bufs["b_proj"],
                conv1d_weight=bufs["conv1d_weight"],
                a_log=bufs["a_log"],
                dt_bias=bufs["dt_bias"],
                conv_state=bufs["conv_state"],
                recurrent_state=bufs["recurrent_state"],
                out_o=bufs["out_o"],
            )
            stats_after = backend.stats()
            assert res.copy_bytes_h2d == 0
            assert res.copy_bytes_d2h == 0
            assert stats_after["h2d_bytes"] == stats_before["h2d_bytes"]
            assert stats_after["d2h_bytes"] == stats_before["d2h_bytes"]
            assert stats_after["aicpu_dlopen_count"] == dlopen_after_prepare

            # Golden step
            qc_g, nc_g = short_conv_decode_step(
                qkv_raw[0:1], weights["conv1d_weight"], c_init, compute_dtype=torch.float64
            )
            qr, kr, vr = torch.split(qc_g, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
            qn, kn, beta, g = qk_norm_and_gates(
                qr.reshape(1, hg, dk),
                kr.reshape(1, hg, dk),
                a_proj[0:1],
                b_proj[0:1],
                weights["a_log"],
                weights["dt_bias"],
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            go, nr_g = delta_rule_decode_step(
                qn, kn, vr.reshape(1, h, dv), beta, g, r_init, compute_dtype=torch.float64
            )

            act_o = backend.copy_d2h(bufs["out_o"])
            act_c = backend.copy_d2h(bufs["conv_state"])
            act_r = backend.copy_d2h(bufs["recurrent_state"])
            single_outs[mode_name] = act_o.clone()

            m_o = _evaluate_frozen_metrics(
                act_o,
                go.reshape(1, cfg.value_width),
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            m_c = _evaluate_frozen_metrics(
                act_c,
                nc_g,
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            m_r = _evaluate_frozen_metrics(
                act_r,
                nr_g,
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            assert m_o["passed"], f"single step out_o {mode_name} failed: {m_o}"
            assert m_c["passed"], f"single step conv_state {mode_name} failed: {m_c}"
            assert m_r["passed"], f"single step recurrent_state {mode_name} failed: {m_r}"
            single_step_report[mode_name] = {
                "out_o": m_o,
                "conv_state": m_c,
                "recurrent_state": m_r,
            }
            _free_buffer_dict(backend, bufs)

        single_contrast = float(
            (single_outs["nonzero_init"].float() - single_outs["zero_init"].float())
            .abs()
            .max()
            .item()
        )
        assert single_contrast > 1e-4

        # 2. Continuous 32-step rollout (pre-staged per-step IO buffers so ZERO H2D/D2H occurs across all 32 steps!)
        c_init, r_init = _make_initial_states(cfg, nonzero=True, seed=606)
        roll_bufs = _alloc_decode_buffers(backend, cfg, weights, c_init, r_init, slot_id=0, out_dtype="bf16")
        step_qkv_bufs = [
            backend.alloc_buffer(
                BufferSpec((1, cfg.qkv_width), "bf16", "io"), slot_id=0, init_data=qkv_raw[t : t + 1]
            )
            for t in range(steps)
        ]
        step_a_bufs = [
            backend.alloc_buffer(
                BufferSpec((1, h), "bf16", "io"), slot_id=0, init_data=a_proj[t : t + 1]
            )
            for t in range(steps)
        ]
        step_b_bufs = [
            backend.alloc_buffer(
                BufferSpec((1, h), "bf16", "io"), slot_id=0, init_data=b_proj[t : t + 1]
            )
            for t in range(steps)
        ]
        step_out_bufs = [
            backend.alloc_buffer(
                BufferSpec((1, cfg.value_width), "bf16", "io", zero_init=True), slot_id=0
            )
            for _ in range(steps)
        ]

        gold_c = c_init.double().clone()
        gold_r = r_init.double().clone()
        gold_outs: list[torch.Tensor] = []

        stats_pre_32 = backend.stats()
        state_ptrs_seen: set[tuple[int, ...]] = set()
        for t in range(steps):
            res = dec.run_decode_step(
                qkv_raw=step_qkv_bufs[t],
                a_proj=step_a_bufs[t],
                b_proj=step_b_bufs[t],
                conv1d_weight=roll_bufs["conv1d_weight"],
                a_log=roll_bufs["a_log"],
                dt_bias=roll_bufs["dt_bias"],
                conv_state=roll_bufs["conv_state"],
                recurrent_state=roll_bufs["recurrent_state"],
                out_o=step_out_bufs[t],
            )
            assert res.copy_bytes_h2d == 0
            assert res.copy_bytes_d2h == 0
            assert res.metadata["wire_tensor_cached"] is True
            # Index 6, 7 are conv_state and recurrent_state BufferHandles in resident_data_ptrs
            ptrs = tuple(res.metadata["resident_data_ptrs"])  # type: ignore[arg-type]
            state_ptrs_seen.add((ptrs[6], ptrs[7]))

            qc_g, gold_c = short_conv_decode_step(
                qkv_raw[t : t + 1], weights["conv1d_weight"], gold_c, compute_dtype=torch.float64
            )
            qr, kr, vr = torch.split(qc_g, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
            qn, kn, beta, g = qk_norm_and_gates(
                qr.reshape(1, hg, dk),
                kr.reshape(1, hg, dk),
                a_proj[t : t + 1],
                b_proj[t : t + 1],
                weights["a_log"],
                weights["dt_bias"],
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            go, gold_r = delta_rule_decode_step(
                qn, kn, vr.reshape(1, h, dv), beta, g, gold_r, compute_dtype=torch.float64
            )
            gold_outs.append(go.reshape(1, cfg.value_width))

        stats_post_32 = backend.stats()
        # Strict residency proof: ZERO H2D, ZERO D2H, ZERO dlopen across all 32 decode steps!
        assert stats_post_32["h2d_bytes"] == stats_pre_32["h2d_bytes"]
        assert stats_post_32["d2h_bytes"] == stats_pre_32["d2h_bytes"]
        assert stats_post_32["h2d_count"] == stats_pre_32["h2d_count"]
        assert stats_post_32["d2h_count"] == stats_pre_32["d2h_count"]
        assert stats_post_32["aicpu_dlopen_count"] == dlopen_after_prepare
        assert len(state_ptrs_seen) == 1

        trajectory: list[dict[str, Any]] = []
        first_mismatch_step: int | None = None
        for t in range(steps):
            act_step = backend.copy_d2h(step_out_bufs[t])
            m_step = _evaluate_frozen_metrics(
                act_step,
                gold_outs[t],
                rtol=MULTI_STEP_RTOL,
                atol=MULTI_STEP_ATOL,
                min_cos=MULTI_STEP_MIN_COS,
                max_rel_l2=MULTI_STEP_MAX_REL_L2,
            )
            m_step["step"] = t
            trajectory.append(m_step)
            if m_step["mismatch_count"] > 0 and first_mismatch_step is None:
                first_mismatch_step = t
            assert m_step["passed"], f"32-step decode failed at step {t}: {m_step}"

        final_conv_act = backend.copy_d2h(roll_bufs["conv_state"])
        final_rec_act = backend.copy_d2h(roll_bufs["recurrent_state"])
        m_final_conv = _evaluate_frozen_metrics(
            final_conv_act,
            gold_c,
            rtol=MULTI_STEP_RTOL,
            atol=MULTI_STEP_ATOL,
            min_cos=MULTI_STEP_MIN_COS,
            max_rel_l2=MULTI_STEP_MAX_REL_L2,
        )
        m_final_rec = _evaluate_frozen_metrics(
            final_rec_act,
            gold_r,
            rtol=MULTI_STEP_RTOL,
            atol=MULTI_STEP_ATOL,
            min_cos=MULTI_STEP_MIN_COS,
            max_rel_l2=MULTI_STEP_MAX_REL_L2,
        )
        assert m_final_conv["passed"], f"32-step final conv_state failed: {m_final_conv}"
        assert m_final_rec["passed"], f"32-step final recurrent_state failed: {m_final_rec}"

        for hlist in (step_qkv_bufs, step_a_bufs, step_b_bufs, step_out_bufs):
            for hb in hlist:
                backend.free_buffer(hb)
        _free_buffer_dict(backend, roll_bufs)

        _write_decode_evidence(
            ev_dir,
            "p1_decode_a5_report.json",
            {
                "requirement": "P1-R2",
                "weight_source": weight_source,
                "tile_contract": dec.tile_contract().to_dict(),
                "single_step": single_step_report,
                "single_step_nonzero_contrast_max_abs": single_contrast,
                "rollout_32": {
                    "steps": steps,
                    "checkpoints_verified": [2, 8, 32],
                    "h2d_bytes_during_32_steps": stats_post_32["h2d_bytes"] - stats_pre_32["h2d_bytes"],
                    "d2h_bytes_during_32_steps": stats_post_32["d2h_bytes"] - stats_pre_32["d2h_bytes"],
                    "aicpu_dlopen_delta": stats_post_32["aicpu_dlopen_count"] - dlopen_after_prepare,
                    "unique_state_ptr_sets": len(state_ptrs_seen),
                    "first_mismatch_step": first_mismatch_step,
                    "checkpoint_step_2": trajectory[1],
                    "checkpoint_step_8": trajectory[7],
                    "checkpoint_step_32": trajectory[31],
                    "final_conv_state": m_final_conv,
                    "final_recurrent_state": m_final_rec,
                    "trajectory": trajectory,
                },
            },
        )
    finally:
        backend.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_gdn_decode_reset_dual_slot_isolation_and_handle_errors(tmp_path: Path) -> None:
    ev_dir = _resolve_evidence_dir(tmp_path)
    steps = 4
    cfg, weights, qkv_0, a_0, b_0, _ = _load_27b_weights_and_projections(steps=steps, seed=707)
    _, _, qkv_1, a_1, b_1, _ = _load_27b_weights_and_projections(steps=steps, seed=808)
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim

    backend = _make_onboard_backend(ev_dir)
    try:
        dec = PyPTOGdnDecode(backend, cfg, out_dtype="bf16")
        dec.prepare()

        c0_init, r0_init = _make_initial_states(cfg, nonzero=True, seed=901)
        c1_init, r1_init = _make_initial_states(cfg, nonzero=True, seed=902)
        slot0 = _alloc_decode_buffers(backend, cfg, weights, c0_init, r0_init, slot_id=0, out_dtype="bf16")
        slot1 = _alloc_decode_buffers(backend, cfg, weights, c1_init, r1_init, slot_id=1, out_dtype="bf16")

        g0_c, g0_r = c0_init.double().clone(), r0_init.double().clone()
        g1_c, g1_r = c1_init.double().clone(), r1_init.double().clone()

        def _gold_step(
            qkv_t: torch.Tensor,
            a_t: torch.Tensor,
            b_t: torch.Tensor,
            cur_c: torch.Tensor,
            cur_r: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            qc_g, nxt_c = short_conv_decode_step(
                qkv_t, weights["conv1d_weight"], cur_c, compute_dtype=torch.float64
            )
            qr, kr, vr = torch.split(qc_g, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
            qn, kn, beta, g = qk_norm_and_gates(
                qr.reshape(1, hg, dk),
                kr.reshape(1, hg, dk),
                a_t,
                b_t,
                weights["a_log"],
                weights["dt_bias"],
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            go, nxt_r = delta_rule_decode_step(
                qn, kn, vr.reshape(1, h, dv), beta, g, cur_r, compute_dtype=torch.float64
            )
            return go.reshape(1, cfg.value_width), nxt_c, nxt_r

        # Interleaved dual-slot execution: slot0 -> slot1 -> slot0 -> slot1 ...
        for t in range(steps):
            backend.copy_h2d(slot0["qkv_raw"], qkv_0[t : t + 1])
            backend.copy_h2d(slot0["a_proj"], a_0[t : t + 1])
            backend.copy_h2d(slot0["b_proj"], b_0[t : t + 1])
            dec.run_decode_step(
                qkv_raw=slot0["qkv_raw"],
                a_proj=slot0["a_proj"],
                b_proj=slot0["b_proj"],
                conv1d_weight=slot0["conv1d_weight"],
                a_log=slot0["a_log"],
                dt_bias=slot0["dt_bias"],
                conv_state=slot0["conv_state"],
                recurrent_state=slot0["recurrent_state"],
                out_o=slot0["out_o"],
            )
            go0, g0_c, g0_r = _gold_step(qkv_0[t : t + 1], a_0[t : t + 1], b_0[t : t + 1], g0_c, g0_r)

            backend.copy_h2d(slot1["qkv_raw"], qkv_1[t : t + 1])
            backend.copy_h2d(slot1["a_proj"], a_1[t : t + 1])
            backend.copy_h2d(slot1["b_proj"], b_1[t : t + 1])
            dec.run_decode_step(
                qkv_raw=slot1["qkv_raw"],
                a_proj=slot1["a_proj"],
                b_proj=slot1["b_proj"],
                conv1d_weight=slot1["conv1d_weight"],
                a_log=slot1["a_log"],
                dt_bias=slot1["dt_bias"],
                conv_state=slot1["conv_state"],
                recurrent_state=slot1["recurrent_state"],
                out_o=slot1["out_o"],
            )
            go1, g1_c, g1_r = _gold_step(qkv_1[t : t + 1], a_1[t : t + 1], b_1[t : t + 1], g1_c, g1_r)

            m0 = _evaluate_frozen_metrics(
                backend.copy_d2h(slot0["out_o"]),
                go0,
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            m1 = _evaluate_frozen_metrics(
                backend.copy_d2h(slot1["out_o"]),
                go1,
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            assert m0["passed"], f"Slot 0 step {t} failed: {m0}"
            assert m1["passed"], f"Slot 1 step {t} failed: {m1}"

        # Reset slot 0 states and verify zeroed state + clean post-reset step while slot 1 stays intact.
        slot1_r_before_reset = backend.copy_d2h(slot1["recurrent_state"])
        backend.reset_buffer(slot0["conv_state"], 0.0)
        backend.reset_buffer(slot0["recurrent_state"], 0.0)
        assert float(backend.copy_d2h(slot0["conv_state"]).abs().max().item()) == 0.0
        assert float(backend.copy_d2h(slot0["recurrent_state"]).abs().max().item()) == 0.0

        backend.copy_h2d(slot0["qkv_raw"], qkv_0[0:1])
        backend.copy_h2d(slot0["a_proj"], a_0[0:1])
        backend.copy_h2d(slot0["b_proj"], b_0[0:1])
        dec.run_decode_step(
            qkv_raw=slot0["qkv_raw"],
            a_proj=slot0["a_proj"],
            b_proj=slot0["b_proj"],
            conv1d_weight=slot0["conv1d_weight"],
            a_log=slot0["a_log"],
            dt_bias=slot0["dt_bias"],
            conv_state=slot0["conv_state"],
            recurrent_state=slot0["recurrent_state"],
            out_o=slot0["out_o"],
        )
        zero_c = torch.zeros_like(c0_init, dtype=torch.float64)
        zero_r = torch.zeros_like(r0_init, dtype=torch.float64)
        go_reset, _, _ = _gold_step(qkv_0[0:1], a_0[0:1], b_0[0:1], zero_c, zero_r)
        m_reset = _evaluate_frozen_metrics(
            backend.copy_d2h(slot0["out_o"]),
            go_reset,
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        assert m_reset["passed"], f"Post-reset slot 0 failed: {m_reset}"
        torch.testing.assert_close(backend.copy_d2h(slot1["recurrent_state"]), slot1_r_before_reset, rtol=0.0, atol=0.0)

        # InvalidBufferHandleError (freed handle / ABA / foreign handle) & UnsupportedShapeError
        freed_buf = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state", zero_init=True), slot_id=0)
        backend.free_buffer(freed_buf)
        assert freed_buf.is_valid is False
        aba_buf = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state", zero_init=True), slot_id=0)
        assert aba_buf.is_valid is True

        with pytest.raises(InvalidBufferHandleError):
            dec.run_decode_step(
                qkv_raw=slot0["qkv_raw"],
                a_proj=slot0["a_proj"],
                b_proj=slot0["b_proj"],
                conv1d_weight=slot0["conv1d_weight"],
                a_log=slot0["a_log"],
                dt_bias=slot0["dt_bias"],
                conv_state=slot0["conv_state"],
                recurrent_state=freed_buf,
                out_o=slot0["out_o"],
            )

        foreign_handle = PyPTOBufferHandle(
            handle_id="foreign-rec",
            shape=(h, dk, dv),
            dtype="fp32",
            slot_id=0,
            _owner_id="pypto-foreign",
            _is_valid_fn=lambda _id: True,
        )
        with pytest.raises(InvalidBufferHandleError, match="Foreign"):
            dec.run_decode_step(
                qkv_raw=slot0["qkv_raw"],
                a_proj=slot0["a_proj"],
                b_proj=slot0["b_proj"],
                conv1d_weight=slot0["conv1d_weight"],
                a_log=slot0["a_log"],
                dt_bias=slot0["dt_bias"],
                conv_state=slot0["conv_state"],
                recurrent_state=foreign_handle,
                out_o=slot0["out_o"],
            )

        wrong_shape_buf = backend.alloc_buffer(BufferSpec((1, h, dv), "bf16", "io", zero_init=True), slot_id=0)
        with pytest.raises(UnsupportedShapeError):
            dec.run_decode_step(
                qkv_raw=slot0["qkv_raw"],
                a_proj=slot0["a_proj"],
                b_proj=slot0["b_proj"],
                conv1d_weight=slot0["conv1d_weight"],
                a_log=slot0["a_log"],
                dt_bias=slot0["dt_bias"],
                conv_state=slot0["conv_state"],
                recurrent_state=slot0["recurrent_state"],
                out_o=wrong_shape_buf,
            )

        backend.free_buffer(aba_buf)
        backend.free_buffer(wrong_shape_buf)
        _free_buffer_dict(backend, slot0)
        _free_buffer_dict(backend, slot1)

        _write_decode_evidence(
            ev_dir,
            "p1_decode_isolation_reset.json",
            {
                "dual_slot_isolation": "PASS",
                "reset_buffer": m_reset,
                "invalid_handle_rejection": "PASS",
            },
        )
    finally:
        backend.close()


_CHILD_DECODE_POISON_SCRIPT = """
import json
import sys
import torch
from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.gdn_decode import PyPTOGdnDecode
from ail.backends.pypto.kernels import make_timeout_fault_kernel
from ail.contracts.backend import BackendTarget, BufferSpec, ProgramSpec
from ail.contracts.errors import BackendError, DevicePoisonedError
from ail.models.qwen3_8_gdn import make_test_gdn_config

compile_root = sys.argv[1]
device_id = int(sys.argv[2])

cfg = make_test_gdn_config()
backend = PyPTOBackend(
    target=BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", device_id),
    compile_root=compile_root,
    save_kernels=True,
)
dec = PyPTOGdnDecode(backend, cfg, out_dtype="bf16")
dec.prepare()

h = cfg.linear_num_value_heads
dk = cfg.linear_key_head_dim
dv = cfg.linear_value_head_dim
conv_s = backend.alloc_buffer(BufferSpec((cfg.conv_state_rows, cfg.qkv_width), "fp32", "state", zero_init=True))
rec_s = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state", zero_init=True))
qkv_b = backend.alloc_buffer(BufferSpec((1, cfg.qkv_width), "bf16", "io", zero_init=True))
a_b = backend.alloc_buffer(BufferSpec((1, h), "bf16", "io", zero_init=True))
b_b = backend.alloc_buffer(BufferSpec((1, h), "bf16", "io", zero_init=True))
w_b = backend.alloc_buffer(BufferSpec((cfg.qkv_width, 1, cfg.linear_conv_kernel_dim), "bf16", "weight", zero_init=True))
alog_b = backend.alloc_buffer(BufferSpec((h,), "bf16", "weight", zero_init=True))
bias_b = backend.alloc_buffer(BufferSpec((h,), "bf16", "weight", zero_init=True))
out_b = backend.alloc_buffer(BufferSpec((1, cfg.value_width), "bf16", "io", zero_init=True))

fault_prog = backend.compile(
    ProgramSpec("p1_decode_poison_fault", "timeout_fault_kernel", "fp32", (16, 16)),
    make_timeout_fault_kernel(16, 16),
    (torch.zeros((16, 16), dtype=torch.float32), torch.zeros((16, 16), dtype=torch.float32), 1),
)
fault_prog = backend.register(fault_prog)
fault_in = backend.alloc_buffer(BufferSpec((16, 16), "fp32", "io", zero_init=True))
fault_out = backend.alloc_buffer(BufferSpec((16, 16), "fp32", "io", zero_init=True))

try:
    backend.run(fault_prog, [fault_in, fault_out, 2_000_000_000])
    raise AssertionError("Expected BackendError from timeout fault")
except BackendError as exc:
    fault_err = str(exc)

assert backend.stats()["poisoned"] is True
assert conv_s.is_valid is False
assert rec_s.is_valid is False

try:
    dec.run_decode_step(
        qkv_raw=qkv_b,
        a_proj=a_b,
        b_proj=b_b,
        conv1d_weight=w_b,
        a_log=alog_b,
        dt_bias=bias_b,
        conv_state=conv_s,
        recurrent_state=rec_s,
        out_o=out_b,
    )
    raise AssertionError("Expected DevicePoisonedError from poisoned decode step")
except DevicePoisonedError as exc:
    poison_err = type(exc).__name__

backend.close()
print(json.dumps({
    "fault_error": fault_err,
    "poison_error": poison_err,
    "conv_state_valid": conv_s.is_valid,
    "recurrent_state_valid": rec_s.is_valid,
}))
"""


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_gdn_decode_poison_semantics_and_recovery(tmp_path: Path) -> None:
    ev_dir = _resolve_evidence_dir(tmp_path)
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    compile_root = ev_dir.parent / "build_output"

    child_env = dict(os.environ)
    child_env["SIMPLER_SCHEDULER_TIMEOUT_MS"] = "2000"
    child_env["SIMPLER_OP_EXECUTE_TIMEOUT_US"] = "3000000"
    child_env["SIMPLER_STREAM_SYNC_TIMEOUT_MS"] = "6000"

    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_DECODE_POISON_SCRIPT, str(compile_root), str(cfg.logical_device_id)],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Poison child failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    poison_info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert poison_info["poison_error"] == "DevicePoisonedError"
    assert poison_info["conv_state_valid"] is False
    assert poison_info["recurrent_state_valid"] is False

    # Verify device recovers cleanly for a subsequent decode step in a fresh backend.
    recovery_backend = _make_onboard_backend(ev_dir)
    try:
        test_cfg = make_test_gdn_config()
        dec = PyPTOGdnDecode(recovery_backend, test_cfg, out_dtype="bf16")
        dec.prepare()
        weights = make_synthetic_gdn_weights(test_cfg, seed=99)
        w_dict = {
            "conv1d_weight": weights.conv1d_weight.contiguous(),
            "a_log": weights.a_log.contiguous(),
            "dt_bias": weights.dt_bias.contiguous(),
        }
        c_init, r_init = _make_initial_states(test_cfg, nonzero=True, seed=111)
        bufs = _alloc_decode_buffers(recovery_backend, test_cfg, w_dict, c_init, r_init, slot_id=0, out_dtype="bf16")
        qkv_t = torch.randn((1, test_cfg.qkv_width), dtype=torch.float32).to(torch.bfloat16)
        a_t = torch.randn((1, test_cfg.linear_num_value_heads), dtype=torch.float32).to(torch.bfloat16)
        b_t = torch.randn((1, test_cfg.linear_num_value_heads), dtype=torch.float32).to(torch.bfloat16)
        recovery_backend.copy_h2d(bufs["qkv_raw"], qkv_t)
        recovery_backend.copy_h2d(bufs["a_proj"], a_t)
        recovery_backend.copy_h2d(bufs["b_proj"], b_t)
        dec.run_decode_step(
            qkv_raw=bufs["qkv_raw"],
            a_proj=bufs["a_proj"],
            b_proj=bufs["b_proj"],
            conv1d_weight=bufs["conv1d_weight"],
            a_log=bufs["a_log"],
            dt_bias=bufs["dt_bias"],
            conv_state=bufs["conv_state"],
            recurrent_state=bufs["recurrent_state"],
            out_o=bufs["out_o"],
        )
        act_o = recovery_backend.copy_d2h(bufs["out_o"])
        assert torch.isfinite(act_o.float()).all()
        _free_buffer_dict(recovery_backend, bufs)
    finally:
        recovery_backend.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_gdn_decode_fp32_padded_small_asymmetric_and_dual_instance(tmp_path: Path) -> None:
    """Cover Challenger Unchallenged Areas: out_dtype='fp32', padded small shape, dual instances, and D_k != D_v."""
    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_onboard_backend(ev_dir)
    try:
        # 1. Padded small shape (H=6 -> h_pad=16, Hg=2 -> hg_pad=8, D=16) with out_dtype="fp32"
        #    and dual PyPTOGdnDecode instances sharing one PyPTOBackend.
        small_cfg = make_test_gdn_config()
        small_w = make_synthetic_gdn_weights(small_cfg, seed=1201)
        w_dict_small = {
            "conv1d_weight": small_w.conv1d_weight.contiguous(),
            "a_log": small_w.a_log.contiguous(),
            "dt_bias": small_w.dt_bias.contiguous(),
        }
        c_init, r_init = _make_initial_states(small_cfg, nonzero=True, seed=1202)
        gen = torch.Generator(device="cpu").manual_seed(1203)
        qkv = (torch.randn((2, small_cfg.qkv_width), generator=gen) * 0.25).to(torch.bfloat16)
        a_p = (torch.randn((2, small_cfg.linear_num_value_heads), generator=gen) * 0.25).to(torch.bfloat16)
        b_p = (torch.randn((2, small_cfg.linear_num_value_heads), generator=gen) * 0.25).to(torch.bfloat16)

        dec1 = PyPTOGdnDecode(backend, small_cfg, out_dtype="fp32")
        dec2 = PyPTOGdnDecode(backend, small_cfg, out_dtype="fp32")
        dec1.prepare()
        dec2.prepare()
        assert dec1.decode_program is not None and dec1.decode_program.is_registered
        assert dec2.decode_program is not None and dec2.decode_program.is_registered

        bufs = _alloc_decode_buffers(
            backend, small_cfg, w_dict_small, c_init, r_init, slot_id=0, out_dtype="fp32"
        )
        gold_c = c_init.double().clone()
        gold_r = r_init.double().clone()
        small_metrics: list[dict[str, Any]] = []
        for t, dec_inst in enumerate((dec1, dec2)):
            backend.copy_h2d(bufs["qkv_raw"], qkv[t : t + 1])
            backend.copy_h2d(bufs["a_proj"], a_p[t : t + 1])
            backend.copy_h2d(bufs["b_proj"], b_p[t : t + 1])
            res = dec_inst.run_decode_step(
                qkv_raw=bufs["qkv_raw"],
                a_proj=bufs["a_proj"],
                b_proj=bufs["b_proj"],
                conv1d_weight=bufs["conv1d_weight"],
                a_log=bufs["a_log"],
                dt_bias=bufs["dt_bias"],
                conv_state=bufs["conv_state"],
                recurrent_state=bufs["recurrent_state"],
                out_o=bufs["out_o"],
            )
            assert res.copy_bytes_h2d == 0 and res.copy_bytes_d2h == 0

            qc_g, gold_c = short_conv_decode_step(
                qkv[t : t + 1], small_w.conv1d_weight, gold_c, compute_dtype=torch.float64
            )
            qr, kr, vr = torch.split(
                qc_g, [small_cfg.key_width, small_cfg.key_width, small_cfg.value_width], dim=-1
            )
            qn, kn, beta, g = qk_norm_and_gates(
                qr.reshape(1, small_cfg.linear_num_key_heads, small_cfg.linear_key_head_dim),
                kr.reshape(1, small_cfg.linear_num_key_heads, small_cfg.linear_key_head_dim),
                a_p[t : t + 1],
                b_p[t : t + 1],
                small_w.a_log,
                small_w.dt_bias,
                eps=small_cfg.rms_norm_eps,
                compute_dtype=torch.float64,
            )
            go, gold_r = delta_rule_decode_step(
                qn,
                kn,
                vr.reshape(1, small_cfg.linear_num_value_heads, small_cfg.linear_value_head_dim),
                beta,
                g,
                gold_r,
                compute_dtype=torch.float64,
            )
            m_o = _evaluate_frozen_metrics(
                backend.copy_d2h(bufs["out_o"]),
                go.reshape(1, small_cfg.value_width),
                rtol=SINGLE_STEP_RTOL,
                atol=SINGLE_STEP_ATOL,
                min_cos=SINGLE_STEP_MIN_COS,
                max_rel_l2=SINGLE_STEP_MAX_REL_L2,
            )
            assert m_o["passed"], f"fp32 padded small step {t} failed: {m_o}"
            small_metrics.append(m_o)

        m_small_c = _evaluate_frozen_metrics(
            backend.copy_d2h(bufs["conv_state"]),
            gold_c,
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        m_small_r = _evaluate_frozen_metrics(
            backend.copy_d2h(bufs["recurrent_state"]),
            gold_r,
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        assert m_small_c["passed"] and m_small_r["passed"]
        _free_buffer_dict(backend, bufs)

        # 2. Asymmetric D_k=16 != D_v=32 and K=2 (H=4, Hg=2, out_dtype="bf16").
        asym_cfg = make_test_gdn_config(
            hidden_size=32,
            num_value_heads=4,
            num_key_heads=2,
            key_head_dim=16,
            value_head_dim=32,
            conv_kernel_dim=2,
        )
        asym_w = make_synthetic_gdn_weights(asym_cfg, seed=1301)
        w_dict_asym = {
            "conv1d_weight": asym_w.conv1d_weight.contiguous(),
            "a_log": asym_w.a_log.contiguous(),
            "dt_bias": asym_w.dt_bias.contiguous(),
        }
        ac_init, ar_init = _make_initial_states(asym_cfg, nonzero=True, seed=1302)
        gen_a = torch.Generator(device="cpu").manual_seed(1303)
        qkv_a = (torch.randn((1, asym_cfg.qkv_width), generator=gen_a) * 0.25).to(torch.bfloat16)
        a_a = (torch.randn((1, asym_cfg.linear_num_value_heads), generator=gen_a) * 0.25).to(torch.bfloat16)
        b_a = (torch.randn((1, asym_cfg.linear_num_value_heads), generator=gen_a) * 0.25).to(torch.bfloat16)

        dec_asym = PyPTOGdnDecode(backend, asym_cfg, out_dtype="bf16")
        dec_asym.prepare()
        abufs = _alloc_decode_buffers(
            backend, asym_cfg, w_dict_asym, ac_init, ar_init, slot_id=0, out_dtype="bf16"
        )
        backend.copy_h2d(abufs["qkv_raw"], qkv_a)
        backend.copy_h2d(abufs["a_proj"], a_a)
        backend.copy_h2d(abufs["b_proj"], b_a)
        dec_asym.run_decode_step(
            qkv_raw=abufs["qkv_raw"],
            a_proj=abufs["a_proj"],
            b_proj=abufs["b_proj"],
            conv1d_weight=abufs["conv1d_weight"],
            a_log=abufs["a_log"],
            dt_bias=abufs["dt_bias"],
            conv_state=abufs["conv_state"],
            recurrent_state=abufs["recurrent_state"],
            out_o=abufs["out_o"],
        )

        qc_ag, gold_ac = short_conv_decode_step(
            qkv_a, asym_w.conv1d_weight, ac_init, compute_dtype=torch.float64
        )
        qr_a, kr_a, vr_a = torch.split(
            qc_ag, [asym_cfg.key_width, asym_cfg.key_width, asym_cfg.value_width], dim=-1
        )
        qn_a, kn_a, beta_a, g_a = qk_norm_and_gates(
            qr_a.reshape(1, asym_cfg.linear_num_key_heads, asym_cfg.linear_key_head_dim),
            kr_a.reshape(1, asym_cfg.linear_num_key_heads, asym_cfg.linear_key_head_dim),
            a_a,
            b_a,
            asym_w.a_log,
            asym_w.dt_bias,
            eps=asym_cfg.rms_norm_eps,
            compute_dtype=torch.float64,
        )
        go_a, gold_ar = delta_rule_decode_step(
            qn_a,
            kn_a,
            vr_a.reshape(1, asym_cfg.linear_num_value_heads, asym_cfg.linear_value_head_dim),
            beta_a,
            g_a,
            ar_init,
            compute_dtype=torch.float64,
        )
        m_asym_o = _evaluate_frozen_metrics(
            backend.copy_d2h(abufs["out_o"]),
            go_a.reshape(1, asym_cfg.value_width),
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        m_asym_c = _evaluate_frozen_metrics(
            backend.copy_d2h(abufs["conv_state"]),
            gold_ac,
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        m_asym_r = _evaluate_frozen_metrics(
            backend.copy_d2h(abufs["recurrent_state"]),
            gold_ar,
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        assert m_asym_o["passed"] and m_asym_c["passed"] and m_asym_r["passed"]
        _free_buffer_dict(backend, abufs)

        _write_decode_evidence(
            ev_dir,
            "p1_decode_fp32_asymmetric_dual.json",
            {
                "fp32_padded_small_steps": small_metrics,
                "fp32_padded_small_conv_state": m_small_c,
                "fp32_padded_small_recurrent_state": m_small_r,
                "asymmetric_dk16_dv32_k2": {
                    "out_o": m_asym_o,
                    "conv_state": m_asym_c,
                    "recurrent_state": m_asym_r,
                },
            },
        )
    finally:
        backend.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_gdn_decode_extreme_gates_beta_zero_one_and_large_decay(tmp_path: Path) -> None:
    """Cover extreme beta=0, beta=1, g=-50 (a_proj + dt_bias > 20), and g=0 on real A5 hardware."""
    ev_dir = _resolve_evidence_dir(tmp_path)
    cfg = make_test_gdn_config()  # H=6, Hg=2, D=16, K=4
    base_w = make_synthetic_gdn_weights(cfg, seed=1401)
    # Heads 0-1: g ~ -50.0 via softplus(30.0) ~ 30.0 and exp(a_log) = 5/3 -> g ~ -50.0
    # Heads 2-3: g ~ 0.0 via a_proj + dt_bias = -30.0
    # Heads 4-5: moderate g via softplus(25.0) > 20 threshold
    a_log = torch.tensor([0.5108, 0.5108, 0.0, 0.0, -3.0, -3.0], dtype=torch.bfloat16)
    dt_bias = torch.tensor([5.0, 5.0, -15.0, -15.0, 10.0, 10.0], dtype=torch.bfloat16)
    w_dict = {
        "conv1d_weight": base_w.conv1d_weight.contiguous(),
        "a_log": a_log,
        "dt_bias": dt_bias,
    }
    a_proj = torch.tensor([[25.0, 25.0, -15.0, -15.0, 15.0, 15.0]], dtype=torch.bfloat16)
    # beta ~ 0 on heads 0, 2, 4 (-30.0); beta ~ 1 on heads 1, 3, 5 (+30.0)
    b_proj = torch.tensor([[-30.0, 30.0, -30.0, 30.0, -30.0, 30.0]], dtype=torch.bfloat16)

    c_init, r_init = _make_initial_states(cfg, nonzero=True, seed=1402)
    gen = torch.Generator(device="cpu").manual_seed(1403)
    qkv_raw = (torch.randn((1, cfg.qkv_width), generator=gen) * 0.25).to(torch.bfloat16)

    backend = _make_onboard_backend(ev_dir)
    try:
        dec = PyPTOGdnDecode(backend, cfg, out_dtype="fp32")
        dec.prepare()
        bufs = _alloc_decode_buffers(
            backend, cfg, w_dict, c_init, r_init, slot_id=0, out_dtype="fp32"
        )
        backend.copy_h2d(bufs["qkv_raw"], qkv_raw)
        backend.copy_h2d(bufs["a_proj"], a_proj)
        backend.copy_h2d(bufs["b_proj"], b_proj)
        dec.run_decode_step(
            qkv_raw=bufs["qkv_raw"],
            a_proj=bufs["a_proj"],
            b_proj=bufs["b_proj"],
            conv1d_weight=bufs["conv1d_weight"],
            a_log=bufs["a_log"],
            dt_bias=bufs["dt_bias"],
            conv_state=bufs["conv_state"],
            recurrent_state=bufs["recurrent_state"],
            out_o=bufs["out_o"],
        )

        qc_g, gold_c = short_conv_decode_step(
            qkv_raw, w_dict["conv1d_weight"], c_init, compute_dtype=torch.float64
        )
        qr, kr, vr = torch.split(qc_g, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
        qn, kn, beta, g = qk_norm_and_gates(
            qr.reshape(1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
            kr.reshape(1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
            a_proj,
            b_proj,
            a_log,
            dt_bias,
            eps=cfg.rms_norm_eps,
            compute_dtype=torch.float64,
        )
        go, gold_r = delta_rule_decode_step(
            qn,
            kn,
            vr.reshape(1, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
            beta,
            g,
            r_init,
            compute_dtype=torch.float64,
        )

        m_o = _evaluate_frozen_metrics(
            backend.copy_d2h(bufs["out_o"]),
            go.reshape(1, cfg.value_width),
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        m_c = _evaluate_frozen_metrics(
            backend.copy_d2h(bufs["conv_state"]),
            gold_c,
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        m_r = _evaluate_frozen_metrics(
            backend.copy_d2h(bufs["recurrent_state"]),
            gold_r,
            rtol=SINGLE_STEP_RTOL,
            atol=SINGLE_STEP_ATOL,
            min_cos=SINGLE_STEP_MIN_COS,
            max_rel_l2=SINGLE_STEP_MAX_REL_L2,
        )
        assert m_o["passed"] and m_c["passed"] and m_r["passed"]
        _free_buffer_dict(backend, bufs)
        _write_decode_evidence(
            ev_dir,
            "p1_decode_extreme_gates.json",
            {
                "beta_values": beta.squeeze(0).tolist(),
                "g_values": g.squeeze(0).tolist(),
                "out_o": m_o,
                "conv_state": m_c,
                "recurrent_state": m_r,
            },
        )
    finally:
        backend.close()
