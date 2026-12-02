"""P1.1 Ascend950 (A5) GDN Prefill tests: compile-gap reproduction, CPU contract/delta checks, and AgentGates NPU validation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from ail.backends.pypto import PyPTOBackend
from ail.backends.pypto.dtypes import compute_numeric_metrics
import ail.backends.pypto.gdn_prefill as gdn_prefill_mod
from ail.backends.pypto.gdn_prefill import (
    CHUNK_TILE,
    FP16_IO_BOUNDARIES,
    PyPTOGdnPrefill,
    build_conv_norm_gate_program,
    build_delta_rule_pack_program,
    build_delta_rule_prefill_program,
)
from ail.contracts.backend import BackendTarget, BufferSpec
from ail.contracts.errors import CompilationError, UnsupportedShapeError
from ail.models.qwen3_8_gdn import (
    QWEN3_8_27B_GDN_CONFIG,
    delta_rule_prefill_chunked,
    load_gdn_layer_weights,
    make_test_gdn_config,
    qk_norm_and_gates,
    short_conv_prefill,
)
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_LAYER0_WEIGHT_PATH = (
    REPO_ROOT.parent / ".ail_weights" / "qwen3_8_27b" / "linear_attn_layer0.pt"
)

RTOL_FROZEN = 3e-2
ATOL_FROZEN = 3e-2
MIN_COSINE_FROZEN = 0.998
MAX_REL_L2_FROZEN = 3e-2


def _resolve_pypto_lib_gdn_dir() -> Path | None:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    deps_dir = cfg.deps_dir
    if deps_dir is None:
        env_deps = os.environ.get("AIL_DEPS_DIR", "").strip()
        if env_deps:
            deps_dir = Path(env_deps)
    if deps_dir is None:
        return None
    gdn_dir = deps_dir / "pypto-lib" / "models" / "qwen3_8_27b"
    return gdn_dir if gdn_dir.is_dir() else None


def _can_compile_a5() -> tuple[bool, str]:
    if importlib.util.find_spec("pypto") is None:
        return False, "pypto package not installed in active Python environment"
    gdn_dir = _resolve_pypto_lib_gdn_dir()
    if gdn_dir is None:
        return False, "pypto-lib models/qwen3_8_27b not found via AIL_DEPS_DIR"
    return True, ""


def _evaluate_frozen_metrics(
    name: str,
    actual: torch.Tensor,
    golden: torch.Tensor,
    *,
    rtol: float = RTOL_FROZEN,
    atol: float = ATOL_FROZEN,
    min_cosine: float = MIN_COSINE_FROZEN,
    max_rel_l2: float = MAX_REL_L2_FROZEN,
) -> dict[str, Any]:
    """Compute and assert frozen R1 numerical metrics."""
    a_cpu = actual.detach().cpu()
    g_cpu = golden.detach().cpu()
    assert tuple(a_cpu.shape) == tuple(g_cpu.shape), (
        f"{name} shape {tuple(a_cpu.shape)} != golden {tuple(g_cpu.shape)}"
    )
    a_f64 = a_cpu.to(torch.float64)
    g_f64 = g_cpu.to(torch.float64)

    nan_count = int(torch.isnan(a_f64).sum().item())
    inf_count = int(torch.isinf(a_f64).sum().item())
    assert nan_count == 0, f"{name} produced {nan_count} NaN values"
    assert inf_count == 0, f"{name} produced {inf_count} Inf values"

    base = compute_numeric_metrics(a_cpu, g_cpu)
    close = torch.isclose(a_f64, g_f64, rtol=rtol, atol=atol)
    mismatch_count = int((~close).sum().item())

    report: dict[str, Any] = {
        "name": name,
        "shape": list(a_cpu.shape),
        "dtype": str(a_cpu.dtype),
        "max_abs_error": base["max_abs_err"],
        "max_rel_error": base["max_rel_err"],
        "relative_l2_error": base["rel_l2_err"],
        "cosine_similarity": base["cosine_sim"],
        "mismatch_count": mismatch_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
    }
    print(f"[GDN_PREFILL_METRIC] {json.dumps(report)}", flush=True)

    assert base["rel_l2_err"] <= max_rel_l2, (
        f"{name} relative_l2_error={base['rel_l2_err']:.4e} > {max_rel_l2:.4e}: {report}"
    )
    assert base["cosine_sim"] >= min_cosine, (
        f"{name} cosine_similarity={base['cosine_sim']:.6f} < {min_cosine:.6f}: {report}"
    )
    assert mismatch_count == 0, (
        f"{name} mismatch_count={mismatch_count} under rtol={rtol}, atol={atol}: {report}"
    )
    ev_dir = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
    vis_devs = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if ev_dir and vis_devs:
        metrics_path = Path(ev_dir) / "p1_gdn_prefill_metrics.jsonl"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps({**report, "device": vis_devs}) + "\n")
    return report


def _make_prefill_core_inputs(
    seq_len: int,
    *,
    seed: int = 123,
    nonzero_state: bool = False,
    low_decay: bool = False,
) -> dict[str, torch.Tensor]:
    cfg = QWEN3_8_27B_GDN_CONFIG
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim

    qkv_raw = (torch.randn((seq_len, cfg.qkv_width), generator=gen) * 0.25).to(torch.bfloat16)
    a_proj = (torch.randn((seq_len, h), generator=gen) * 0.5).to(torch.bfloat16)
    b_proj = (torch.randn((seq_len, h), generator=gen) * 0.5).to(torch.bfloat16)
    conv1d_weight = (
        torch.randn((cfg.qkv_width, 1, k_conv), generator=gen) * (k_conv**-0.5)
    ).to(torch.bfloat16)
    if low_decay:
        a_log = torch.full((h,), -5.5, dtype=torch.bfloat16)
        dt_bias = torch.full((h,), -2.0, dtype=torch.bfloat16)
    else:
        a_log = (torch.rand((h,), generator=gen) * 2.0 - 2.5).to(torch.bfloat16)
        dt_bias = (torch.rand((h,), generator=gen) * 1.0).to(torch.bfloat16)

    if nonzero_state:
        conv_state = (torch.randn((k_conv - 1, cfg.qkv_width), generator=gen) * 0.2).to(
            torch.float32
        )
        recurrent_state = (torch.randn((h, dk, dv), generator=gen) * 0.05).to(torch.float32)
    else:
        conv_state = torch.zeros((k_conv - 1, cfg.qkv_width), dtype=torch.float32)
        recurrent_state = torch.zeros((h, dk, dv), dtype=torch.float32)

    return {
        "qkv_raw": qkv_raw,
        "a_proj": a_proj,
        "b_proj": b_proj,
        "conv1d_weight": conv1d_weight,
        "a_log": a_log,
        "dt_bias": dt_bias,
        "conv_state": conv_state,
        "recurrent_state": recurrent_state,
    }


def _golden_prefill_core(inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cfg = QWEN3_8_27B_GDN_CONFIG
    t = inputs["qkv_raw"].shape[0]
    h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    qkv_conv, next_conv = short_conv_prefill(
        inputs["qkv_raw"],
        inputs["conv1d_weight"],
        initial_conv_state=inputs["conv_state"],
        compute_dtype=torch.float64,
    )
    q_r, k_r, v_r = torch.split(qkv_conv, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
    q_n, k_n, beta, g = qk_norm_and_gates(
        q_r.reshape(t, hg, dk),
        k_r.reshape(t, hg, dk),
        inputs["a_proj"],
        inputs["b_proj"],
        inputs["a_log"],
        inputs["dt_bias"],
        eps=cfg.rms_norm_eps,
        compute_dtype=torch.float64,
    )
    out_o, next_rec = delta_rule_prefill_chunked(
        q_n,
        k_n,
        v_r.reshape(t, h, dv),
        beta,
        g,
        chunk_size=cfg.chunk_size,
        initial_state=inputs["recurrent_state"],
        compute_dtype=torch.float64,
    )
    return (
        out_o.reshape(t, cfg.value_width),
        next_conv.to(torch.float32),
        next_rec.to(torch.float32),
    )


@dataclass
class _MockDeviceTensor:
    shape: tuple[int, ...]
    dtype: torch.dtype
    data_ptr: int
    nbytes: int


class _MockChipWorker:
    """Minimal CPU-only mock ChipWorker for contract validation without NPU."""

    def __init__(self) -> None:
        self.aicpu_dlopen_count = 0
        self.host_dlopen_count = 0
        self._ptr_seq = 1000
        self.compiled_calls: list[str] = []
        self.registered_calls: list[str] = []

    def alloc_tensor(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        init: torch.Tensor | None = None,
        exportable: bool = False,
    ) -> _MockDeviceTensor:
        del init, exportable
        self._ptr_seq += 1
        nbytes = int(torch.empty(shape, dtype=dtype).numel() * torch.empty((), dtype=dtype).element_size())
        return _MockDeviceTensor(shape=tuple(shape), dtype=dtype, data_ptr=self._ptr_seq, nbytes=nbytes)

    def free_tensor(self, dt: _MockDeviceTensor) -> None:
        del dt

    def copy_to(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        del dst_ptr, src_ptr, nbytes

    def copy_from(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        del dst_ptr, src_ptr, nbytes

    def register(self, compiled_program: Any) -> Any:
        self.registered_calls.append(str(getattr(compiled_program, "output_dir", "mock")))
        return SimpleNamespace(closed=False, unregister=lambda: None, _mark_closed=lambda: None)

    def close(self) -> None:
        pass


@pytest.mark.cpu
def test_p1_reproduce_chunk_o_pipe_a5_blocker_and_unblock_compile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce expand_mixed_kernel_pass:1746 on chunk_o_pipe.py and verify A5 prefill compiles."""
    ok, reason = _can_compile_a5()
    if not ok:
        pytest.skip(reason)

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    gdn_dir = _resolve_pypto_lib_gdn_dir()
    assert gdn_dir is not None
    pypto_lib_root = gdn_dir.parents[1]

    from pypto.backend import BackendType
    from pypto.runtime import ExecutionMode, RunConfig

    build_dir = tmp_path / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(build_dir))

    added: list[str] = []
    for p in (str(gdn_dir), str(pypto_lib_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    try:
        import chunk_o_pipe  # type: ignore[import-not-found]
        from golden import run  # type: ignore[import-not-found]

        with pytest.raises(ValueError, match="Direct C2V promotion cannot mix"):
            run(
                fn=chunk_o_pipe.gdn_chunk_o_pipe_test,
                specs=chunk_o_pipe.build_tensor_specs(t=128),
                compile_only=True,
                config=dict(backend_type="a5", execution_mode=False, device_id=0),
            )
    finally:
        for p in added:
            if p in sys.path:
                sys.path.remove(p)

    # Verify our clean A5 prefill programs (no manual FFTS sync, no local_slot_num) compile on A5
    cfg = QWEN3_8_27B_GDN_CONFIG
    rc = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=0,
        save_kernels=True,
        save_kernels_dir=str(build_dir),
    )
    h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim
    for seq_len in (2, 3, 19, 64, 128, 129, 130):
        t_pad = ((seq_len + CHUNK_TILE - 1) // CHUNK_TILE) * CHUNK_TILE
        fn_conv = build_conv_norm_gate_program(cfg, seq_len)
        c1 = fn_conv.compile(
            torch.empty((seq_len, cfg.qkv_width), dtype=torch.bfloat16),
            torch.empty((seq_len, h), dtype=torch.bfloat16),
            torch.empty((seq_len, h), dtype=torch.bfloat16),
            torch.empty((cfg.qkv_width, 1, k_conv), dtype=torch.bfloat16),
            torch.empty((h,), dtype=torch.bfloat16),
            torch.empty((h,), dtype=torch.bfloat16),
            torch.empty((k_conv - 1, cfg.qkv_width), dtype=torch.float32),
            torch.empty((t_pad, hg, dk), dtype=torch.float16),
            torch.empty((t_pad, hg, dk), dtype=torch.float16),
            torch.empty((t_pad, h, dv), dtype=torch.float16),
            torch.empty((h, t_pad), dtype=torch.float32),
            torch.empty((t_pad, h), dtype=torch.float32),
            config=rc,
        )
        assert (Path(c1.output_dir) / "kernels").is_dir()

        fn_delta = build_delta_rule_prefill_program(cfg, seq_len, out_dtype="bf16", flat_out=True)
        c2 = fn_delta.compile(
            torch.empty((t_pad, hg, dk), dtype=torch.float16),
            torch.empty((t_pad, hg, dk), dtype=torch.float16),
            torch.empty((t_pad, h, dv), dtype=torch.float16),
            torch.empty((h, t_pad), dtype=torch.float32),
            torch.empty((t_pad, h), dtype=torch.float32),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
            torch.empty((h, dk, dv), dtype=torch.float32),
            torch.empty((seq_len, cfg.value_width), dtype=torch.bfloat16),
            config=rc,
        )
        assert (Path(c2.output_dir) / "kernels").is_dir()


@pytest.mark.cpu
def test_p1_prefill_contract_guards_and_fp16_io_delta_disclosure(tmp_path: Path) -> None:
    """Validate PyPTOGdnPrefill argument guards and quantify FP16-IO CHUNK_TILE=128 delta vs FP64."""
    assert len(FP16_IO_BOUNDARIES) >= 8

    backend = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0),
        compile_root=tmp_path / "compile",
        worker_factory=lambda _t, _r: _MockChipWorker(),
        save_kernels=False,
    )
    try:
        with pytest.raises(CompilationError):
            PyPTOGdnPrefill(backend, QWEN3_8_27B_GDN_CONFIG, runtime="host_build_graph")
        with pytest.raises(UnsupportedShapeError):
            PyPTOGdnPrefill(backend, QWEN3_8_27B_GDN_CONFIG, out_dtype="int8")
        with pytest.raises(UnsupportedShapeError, match="32"):
            PyPTOGdnPrefill(backend, make_test_gdn_config(key_head_dim=16, value_head_dim=16))
        for bad_eps in (float("nan"), float("inf")):
            bad_eps_cfg = replace(QWEN3_8_27B_GDN_CONFIG, rms_norm_eps=bad_eps)
            with pytest.raises(UnsupportedShapeError, match="rms_norm_eps"):
                PyPTOGdnPrefill(backend, bad_eps_cfg)
            with pytest.raises(UnsupportedShapeError, match="rms_norm_eps"):
                build_conv_norm_gate_program(bad_eps_cfg, 128)
        for bad_eps in (0.0, -1e-6, float("-inf"), True):
            bad_eps_cfg = replace(QWEN3_8_27B_GDN_CONFIG)
            object.__setattr__(bad_eps_cfg, "rms_norm_eps", bad_eps)
            with pytest.raises(UnsupportedShapeError, match="rms_norm_eps"):
                PyPTOGdnPrefill(backend, bad_eps_cfg)
            with pytest.raises(UnsupportedShapeError, match="rms_norm_eps"):
                build_conv_norm_gate_program(bad_eps_cfg, 128)

        prefill = PyPTOGdnPrefill(backend, QWEN3_8_27B_GDN_CONFIG)
        assert prefill.out_dtype == "bf16"
        for bad_t in (0, -4, True):
            with pytest.raises(UnsupportedShapeError):
                prefill.prepare(bad_t)  # type: ignore[arg-type]

        # Verify shape mismatch on BufferHandles is explicitly rejected
        cfg = QWEN3_8_27B_GDN_CONFIG
        qkv_bad = backend.alloc_buffer(BufferSpec((8, cfg.qkv_width), "bf16", "io"))
        a_b = backend.alloc_buffer(BufferSpec((16, cfg.linear_num_value_heads), "bf16", "io"))
        b_b = backend.alloc_buffer(BufferSpec((16, cfg.linear_num_value_heads), "bf16", "io"))
        cw_b = backend.alloc_buffer(
            BufferSpec((cfg.qkv_width, 1, cfg.linear_conv_kernel_dim), "bf16", "weight")
        )
        al_b = backend.alloc_buffer(BufferSpec((cfg.linear_num_value_heads,), "bf16", "weight"))
        db_b = backend.alloc_buffer(BufferSpec((cfg.linear_num_value_heads,), "bf16", "weight"))
        cs_b = backend.alloc_buffer(BufferSpec((cfg.conv_state_rows, cfg.qkv_width), "fp32", "state"))
        rs_b = backend.alloc_buffer(
            BufferSpec(
                (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                "fp32",
                "state",
            )
        )
        out_b = backend.alloc_buffer(BufferSpec((16, cfg.value_width), "bf16", "io"))
        with pytest.raises(UnsupportedShapeError, match="qkv_raw shape"):
            prefill.run_prefill_core(
                qkv_raw=qkv_bad,
                a_proj=a_b,
                b_proj=b_b,
                conv1d_weight=cw_b,
                a_log=al_b,
                dt_bias=db_b,
                conv_state=cs_b,
                recurrent_state=rs_b,
                out_o=out_b,
                seq_len=16,
            )
    finally:
        backend.close()

    b_hbg = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "host_build_graph", 0),
        compile_root=tmp_path / "compile_hbg",
        worker_factory=lambda _t, _r: _MockChipWorker(),
        save_kernels=False,
    )
    b_pc = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
        compile_root=tmp_path / "compile_pc",
        worker_factory=lambda _t, _r: _MockChipWorker(),
        save_kernels=False,
    )
    b_simpler = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "simpler", 0),
        compile_root=tmp_path / "compile_simpler",
        worker_factory=lambda _t, _r: _MockChipWorker(),
        save_kernels=False,
    )
    try:
        with pytest.raises(CompilationError, match="runtime"):
            PyPTOGdnPrefill(b_hbg, QWEN3_8_27B_GDN_CONFIG)
        with pytest.raises(CompilationError, match="runtime"):
            PyPTOGdnPrefill(b_pc, QWEN3_8_27B_GDN_CONFIG)
        assert (
            PyPTOGdnPrefill(b_simpler, QWEN3_8_27B_GDN_CONFIG, runtime="simpler").runtime
            == "tensormap_and_ringbuffer"
        )
    finally:
        b_hbg.close()
        b_pc.close()
        b_simpler.close()

    # Quantify FP16-IO subpath (CHUNK_TILE=128 + tail padding) vs pure FP64 golden (chunk_size=64)
    gdn_dir = _resolve_pypto_lib_gdn_dir()
    if gdn_dir is None:
        return
    pypto_lib_root = gdn_dir.parents[1]
    added: list[str] = []
    for p in (str(gdn_dir), str(pypto_lib_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    try:
        from delta_rule_reference import (  # type: ignore[import-not-found]
            chunk_h_ref,
            chunk_o_ref,
            cumsum_ref,
            kkt_ref,
            solve_tril_ref,
            wy_fast_ref,
        )

        cfg = QWEN3_8_27B_GDN_CONFIG
        h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        for seq_len in (2, 3, 19, 64, 129, 130):
            inp = _make_prefill_core_inputs(seq_len, seed=500 + seq_len, nonzero_state=True, low_decay=True)
            o_gold, conv_gold, rec_gold = _golden_prefill_core(inp)

            t_pad = ((seq_len + CHUNK_TILE - 1) // CHUNK_TILE) * CHUNK_TILE
            qkv_c, conv_sim = short_conv_prefill(
                inp["qkv_raw"], inp["conv1d_weight"], inp["conv_state"], compute_dtype=torch.float32
            )
            q_r, k_r, v_r = torch.split(qkv_c, [cfg.key_width, cfg.key_width, cfg.value_width], dim=-1)
            q_32, k_32, beta_32, g_32 = qk_norm_and_gates(
                q_r.reshape(seq_len, hg, dk),
                k_r.reshape(seq_len, hg, dk),
                inp["a_proj"],
                inp["b_proj"],
                inp["a_log"],
                inp["dt_bias"],
                eps=cfg.rms_norm_eps,
                compute_dtype=torch.float32,
            )
            q16 = torch.zeros((t_pad, hg, dk), dtype=torch.float16)
            k16 = torch.zeros((t_pad, hg, dk), dtype=torch.float16)
            v16 = torch.zeros((t_pad, h, dv), dtype=torch.float16)
            b32 = torch.zeros((t_pad, h), dtype=torch.float32)
            g32 = torch.zeros((t_pad, h), dtype=torch.float32)
            q16[:seq_len] = q_32.to(torch.float16)
            k16[:seq_len] = k_32.to(torch.float16)
            v16[:seq_len] = v_r.reshape(seq_len, h, dv).to(torch.float16)
            b32[:seq_len] = beta_32
            g32[:seq_len] = g_32

            g_sum = cumsum_ref(g32, CHUNK_TILE).float()
            a16 = kkt_ref(k16, b32, g_sum, CHUNK_TILE).to(torch.float16)
            a_inv16 = solve_tril_ref(a16, CHUNK_TILE).to(torch.float16)
            w_r, u_r = wy_fast_ref(k16, v16, b32, a_inv16, g_sum, CHUNK_TILE)
            st_r, vn_r, fs_r = chunk_h_ref(
                k16, w_r.to(torch.float16), u_r.to(torch.float16), g_sum, CHUNK_TILE, inp["recurrent_state"]
            )
            o_sim = chunk_o_ref(
                q16, k16, vn_r.to(torch.float16), st_r.to(torch.float16), g_sum, CHUNK_TILE
            )[:seq_len].reshape(seq_len, cfg.value_width).to(torch.bfloat16)

            _evaluate_frozen_metrics(f"cpu_fp16_io_delta_T{seq_len}_out", o_sim, o_gold)
            _evaluate_frozen_metrics(f"cpu_fp16_io_delta_T{seq_len}_conv", conv_sim.float(), conv_gold)
            _evaluate_frozen_metrics(f"cpu_fp16_io_delta_T{seq_len}_rec", fs_r.float(), rec_gold)
    finally:
        for p in added:
            if p in sys.path:
                sys.path.remove(p)


@pytest.mark.cpu
def test_p1_prefill_dual_instance_shared_backend_and_eps_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify dual PyPTOGdnPrefill instances share compiled programs safely and isolate rms_norm_eps."""
    cfg = QWEN3_8_27B_GDN_CONFIG
    seq_len = 128
    t_pad = ((seq_len + CHUNK_TILE - 1) // CHUNK_TILE) * CHUNK_TILE
    h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim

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
            self._worker.unregister_calls += 1

        def _mark_closed(self) -> None:
            self.closed = True

        def __call__(self, *args: Any) -> None:
            if self.closed:
                raise RuntimeError("RegistrationHandle closed")
            self._worker.runs.append((self._compiled.kernel_name, len(args)))

    class _DummyCompiled:
        def __init__(
            self,
            kernel_name: str,
            param_infos: tuple[_DummyParamInfo, ...],
            out_idx: tuple[int, ...],
        ) -> None:
            self.kernel_name = kernel_name
            self.output_dir = str(tmp_path)
            self.platform = "a5"
            self.runtime_name = "tensormap_and_ringbuffer"
            self.chip_callable = object()
            self._param_infos = param_infos
            self._out_idx = out_idx

        def _get_metadata(
            self,
        ) -> tuple[tuple[_DummyParamInfo, ...], tuple[int, ...], tuple[Any, ...]]:
            return self._param_infos, self._out_idx, ()

        def _host_tensor_indices(self) -> tuple[int, ...]:
            return ()

    class _DummyWorker:
        def __init__(self) -> None:
            self.aicpu_dlopen_count = 0
            self.host_dlopen_count = 0
            self.register_calls = 0
            self.unregister_calls = 0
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

    def _fake_jit(
        kernel_name: str,
        out_idx: tuple[int, ...],
        specs: list[tuple[str, str, tuple[int, ...], str]],
    ) -> Any:
        param_infos = tuple(_DummyParamInfo(n, d, s, dt) for n, d, s, dt in specs)

        class _FakeJit:
            def compile(self, *args: Any, config: Any = None) -> _DummyCompiled:
                del args, config
                nonlocal compile_calls
                compile_calls += 1
                return _DummyCompiled(kernel_name, param_infos, out_idx)

        return _FakeJit()

    monkeypatch.setattr(
        gdn_prefill_mod,
        "build_conv_norm_gate_program",
        lambda _cfg, sl: _fake_jit(
            "gdn_prefill_conv_norm_gate",
            (7, 8, 9, 10, 11),
            [
                ("qkv_raw", "In", (sl, cfg.qkv_width), "bf16"),
                ("a_proj", "In", (sl, h), "bf16"),
                ("b_proj", "In", (sl, h), "bf16"),
                ("conv1d_weight", "In", (cfg.qkv_width, 1, k_conv), "bf16"),
                ("a_log", "In", (h,), "bf16"),
                ("dt_bias", "In", (h,), "bf16"),
                ("conv_state", "InOut", (cfg.conv_state_rows, cfg.qkv_width), "fp32"),
                ("q_out", "Out", (t_pad, hg, dk), "fp16"),
                ("k_out", "Out", (t_pad, hg, dk), "fp16"),
                ("v_out", "Out", (t_pad, h, dv), "fp16"),
                ("beta_out", "Out", (h, t_pad), "fp32"),
                ("g_out", "Out", (t_pad, h), "fp32"),
            ],
        ),
    )
    monkeypatch.setattr(
        gdn_prefill_mod,
        "build_delta_rule_prefill_program",
        lambda _cfg, sl, *, out_dtype="bf16", flat_out=True: _fake_jit(
            "gdn_delta_rule_prefill",
            (10,),
            [
                ("q", "In", (t_pad, hg, dk), "fp16"),
                ("k", "In", (t_pad, hg, dk), "fp16"),
                ("v", "In", (t_pad, h, dv), "fp16"),
                ("beta", "In", (h, t_pad), "fp32"),
                ("g", "In", (t_pad, h), "fp32"),
                ("tril", "In", (CHUNK_TILE, CHUNK_TILE), "fp32"),
                ("mask_strict", "In", (CHUNK_TILE, CHUNK_TILE), "fp32"),
                ("eye", "In", (CHUNK_TILE, CHUNK_TILE), "fp16"),
                ("m_diag", "In", (CHUNK_TILE, CHUNK_TILE), "fp16"),
                ("recurrent_state", "InOut", (h, dk, dv), "fp32"),
                ("o_out", "Out", (sl, cfg.value_width) if flat_out else (sl, h, dv), out_dtype),
            ],
        ),
    )

    worker = _DummyWorker()
    backend = PyPTOBackend(
        target=BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0),
        compile_root=tmp_path / "compile_dual",
        worker_factory=lambda _t, _r: worker,
        save_kernels=False,
    )
    try:
        r1 = PyPTOGdnPrefill(backend, cfg)
        r2 = PyPTOGdnPrefill(backend, cfg)

        r1.prepare(seq_len)
        assert compile_calls == 2
        assert worker.register_calls == 2
        assert worker.unregister_calls == 0

        r1.prepare(seq_len)
        r2.prepare(seq_len)
        assert compile_calls == 2
        assert worker.register_calls == 2
        assert worker.unregister_calls == 0
        assert r1._conv_programs[seq_len].is_registered is True
        assert r2._conv_programs[seq_len].is_registered is True
        assert r1._delta_programs[(seq_len, "bf16", True)].is_registered is True
        assert r2._delta_programs[(seq_len, "bf16", True)].is_registered is True

        bufs = {
            "qkv_raw": backend.alloc_buffer(BufferSpec((seq_len, cfg.qkv_width), "bf16", "io", zero_init=True)),
            "a_proj": backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io", zero_init=True)),
            "b_proj": backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io", zero_init=True)),
            "conv1d_weight": backend.alloc_buffer(
                BufferSpec((cfg.qkv_width, 1, k_conv), "bf16", "weight", zero_init=True)
            ),
            "a_log": backend.alloc_buffer(BufferSpec((h,), "bf16", "weight", zero_init=True)),
            "dt_bias": backend.alloc_buffer(BufferSpec((h,), "bf16", "weight", zero_init=True)),
            "conv_state": backend.alloc_buffer(
                BufferSpec((cfg.conv_state_rows, cfg.qkv_width), "fp32", "state", zero_init=True)
            ),
            "recurrent_state": backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state", zero_init=True)),
            "out_o": backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io", zero_init=True)),
        }
        r1.run_prefill_core(**bufs, seq_len=seq_len)
        r2.run_prefill_core(**bufs, seq_len=seq_len)
        assert len(worker.runs) == 4
        assert compile_calls == 2
        assert worker.register_calls == 2
        assert worker.unregister_calls == 0

        r3 = PyPTOGdnPrefill(backend, replace(cfg, rms_norm_eps=1e-4))
        r3.prepare(seq_len)
        assert r3._conv_programs[seq_len].program_id != r1._conv_programs[seq_len].program_id
        assert compile_calls == 3
        assert worker.register_calls == 3
        assert worker.unregister_calls == 0
        assert r1._conv_programs[seq_len].is_registered is True
        assert r3._conv_programs[seq_len].is_registered is True

        assert r1._conv_programs[seq_len] is r2._conv_programs[seq_len]
        orig_conv_handle = r1._conv_programs[seq_len]
        backend.unregister(r1._conv_programs[seq_len])
        assert worker.unregister_calls == 1
        assert not r1._conv_programs[seq_len].is_registered
        assert not r2._conv_programs[seq_len].is_registered

        r2.prepare(seq_len)
        assert compile_calls == 3
        assert worker.register_calls == 4
        assert r2._conv_programs[seq_len] is orig_conv_handle
        assert r1._conv_programs[seq_len] is orig_conv_handle
        assert r1._conv_programs[seq_len].is_registered is True
        assert r2._conv_programs[seq_len].is_registered is True

        r1.prepare(seq_len)
        assert compile_calls == 3
        assert worker.register_calls == 4
        r1.run_prefill_core(**bufs, seq_len=seq_len)
        r2.run_prefill_core(**bufs, seq_len=seq_len)
        assert len(worker.runs) == 8

        # If a cached handle is no longer present in backend._programs, prepare() falls back to recompile.
        backend._programs.pop(r3._conv_programs[seq_len].program_id, None)
        assert not r3._conv_programs[seq_len].is_registered
        r3.prepare(seq_len)
        assert r3._conv_programs[seq_len].is_registered is True
        assert compile_calls == 4
        assert worker.register_calls == 5

        for buf in bufs.values():
            backend.free_buffer(buf)
    finally:
        backend.close()


@pytest.fixture(scope="module")
def npu_prefill_runner(tmp_path_factory: pytest.TempPathFactory) -> tuple[PyPTOBackend, PyPTOGdnPrefill]:
    """Module-scoped Ascend950 onboard backend and PyPTOGdnPrefill runner to reuse compiled programs."""
    cfg_rt = load_runtime_config(repo_root=REPO_ROOT)
    ev_base = cfg_rt.evidence_dir
    if ev_base is None:
        env_ev = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
        ev_base = Path(env_ev) if env_ev else tmp_path_factory.mktemp("p1_prefill_ev")
    compile_root = ev_base / "build_output_p1_prefill"
    target = BackendTarget(
        backend_type=cfg_rt.backend_type,
        execution_mode="onboard",
        runtime_kind="tensormap_and_ringbuffer",
        device_id=cfg_rt.logical_device_id,
    )
    backend = PyPTOBackend(target=target, compile_root=compile_root, save_kernels=True)
    runner = PyPTOGdnPrefill(backend, QWEN3_8_27B_GDN_CONFIG, runtime="tensormap_and_ringbuffer")
    try:
        yield backend, runner
    finally:
        backend.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
@pytest.mark.parametrize("seq_len", [19, 128, 130, 256])
def test_npu_delta_rule_prefill_isolated_zero_and_nonzero_state(
    npu_prefill_runner: tuple[PyPTOBackend, PyPTOGdnPrefill],
    seq_len: int,
) -> None:
    """Verify isolated run_delta_rule_prefill on A5 against golden.py and pypto-lib/reference.py."""
    backend, runner = npu_prefill_runner
    cfg = QWEN3_8_27B_GDN_CONFIG
    h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim

    gen = torch.Generator(device="cpu").manual_seed(700 + seq_len)
    q_raw = torch.randn((seq_len, hg, dk), generator=gen)
    k_raw = torch.randn((seq_len, hg, dk), generator=gen)
    q = (q_raw / torch.sqrt((q_raw * q_raw).sum(-1, keepdim=True) + cfg.rms_norm_eps) * (dk**-0.5)).to(
        torch.bfloat16
    )
    k = (k_raw / torch.sqrt((k_raw * k_raw).sum(-1, keepdim=True) + cfg.rms_norm_eps)).to(
        torch.bfloat16
    )
    v = (torch.randn((seq_len, h, dv), generator=gen) * 0.5).to(torch.bfloat16)
    beta = torch.sigmoid(torch.randn((seq_len, h), generator=gen) * 0.5).to(torch.float32)
    # Low-magnitude negative decay so nonzero initial_state influences both output and final state
    g = (-torch.rand((seq_len, h), generator=gen) * 0.015).to(torch.float32)
    init_nz = (torch.randn((h, dk, dv), generator=gen) * 0.05).to(torch.float32)
    init_zero = torch.zeros((h, dk, dv), dtype=torch.float32)

    q_b = backend.alloc_buffer(BufferSpec((seq_len, hg, dk), "bf16", "io"), init_data=q)
    k_b = backend.alloc_buffer(BufferSpec((seq_len, hg, dk), "bf16", "io"), init_data=k)
    v_b = backend.alloc_buffer(BufferSpec((seq_len, h, dv), "bf16", "io"), init_data=v)
    beta_b = backend.alloc_buffer(BufferSpec((seq_len, h), "fp32", "io"), init_data=beta)
    g_b = backend.alloc_buffer(BufferSpec((seq_len, h), "fp32", "io"), init_data=g)
    out_b = backend.alloc_buffer(BufferSpec((seq_len, h, dv), "bf16", "io", zero_init=True))
    state_b = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state"), init_data=init_zero)

    try:
        runner.run_delta_rule_prefill(
            q=q_b, k=k_b, v=v_b, beta=beta_b, g=g_b,
            recurrent_state=state_b, out_o=out_b, seq_len=seq_len,
        )
        out_zero = backend.copy_d2h(out_b)
        state_zero = backend.copy_d2h(state_b)
        gold_o_z, gold_s_z = delta_rule_prefill_chunked(
            q, k, v, beta, g, chunk_size=cfg.chunk_size, initial_state=init_zero, compute_dtype=torch.float64
        )
        _evaluate_frozen_metrics(f"npu_delta_T{seq_len}_zero_out", out_zero, gold_o_z)
        _evaluate_frozen_metrics(f"npu_delta_T{seq_len}_zero_state", state_zero, gold_s_z)

        # Nonzero initial state
        backend.copy_h2d(state_b, init_nz)
        res_nz = runner.run_delta_rule_prefill(
            q=q_b, k=k_b, v=v_b, beta=beta_b, g=g_b,
            recurrent_state=state_b, out_o=out_b, seq_len=seq_len,
        )
        assert res_nz.copy_bytes_h2d == 0
        assert res_nz.copy_bytes_d2h == 0
        out_nz = backend.copy_d2h(out_b)
        state_nz = backend.copy_d2h(state_b)
        gold_o_nz, gold_s_nz = delta_rule_prefill_chunked(
            q, k, v, beta, g, chunk_size=cfg.chunk_size, initial_state=init_nz, compute_dtype=torch.float64
        )
        _evaluate_frozen_metrics(f"npu_delta_T{seq_len}_nz_out", out_nz, gold_o_nz)
        _evaluate_frozen_metrics(f"npu_delta_T{seq_len}_nz_state", state_nz, gold_s_nz)

        # Nonzero initial state must materially alter both output and final state
        assert float((out_nz.float() - out_zero.float()).abs().max().item()) > 1e-3
        assert float((state_nz - state_zero).abs().max().item()) > 1e-4

        # Cross-check against pypto-lib/reference.py when available
        gdn_dir = _resolve_pypto_lib_gdn_dir()
        if gdn_dir is not None and seq_len % CHUNK_TILE == 0:
            if str(gdn_dir) not in sys.path:
                sys.path.insert(0, str(gdn_dir))
            import reference as pypto_ref  # type: ignore[import-not-found]

            ref_st = pypto_ref.delta_rule(
                q.to(torch.float16), k.to(torch.float16), v.to(torch.float16),
                beta, g, CHUNK_TILE, narrow=True, initial_state=init_nz,
            )
            _evaluate_frozen_metrics(f"npu_delta_T{seq_len}_vs_pypto_ref_out", out_nz, ref_st["o"])
            _evaluate_frozen_metrics(
                f"npu_delta_T{seq_len}_vs_pypto_ref_state", state_nz, ref_st["final_state"]
            )
    finally:
        for buf in (q_b, k_b, v_b, beta_b, g_b, out_b, state_b):
            backend.free_buffer(buf)


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
@pytest.mark.parametrize(
    ("seq_len", "out_dtype"),
    [
        (1, "bf16"),
        (3, "bf16"),
        (19, "bf16"),
        (19, "fp32"),
        (64, "bf16"),
        (65, "bf16"),
        (128, "bf16"),
        (128, "fp32"),
        (129, "bf16"),
        (130, "bf16"),
        (193, "bf16"),
        (256, "bf16"),
        (512, "bf16"),
    ],
)
def test_npu_prefill_core_aligned_and_nonaligned(
    npu_prefill_runner: tuple[PyPTOBackend, PyPTOGdnPrefill],
    seq_len: int,
    out_dtype: str,
) -> None:
    """Verify full PyPTOGdnPrefill.run_prefill_core across aligned & non-aligned T, zero & nonzero state."""
    backend, runner = npu_prefill_runner
    cfg = QWEN3_8_27B_GDN_CONFIG
    h = cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim

    runner.prepare(seq_len, out_dtype=out_dtype)

    inp_z = _make_prefill_core_inputs(seq_len, seed=1000 + seq_len, nonzero_state=False, low_decay=True)
    inp_nz = _make_prefill_core_inputs(seq_len, seed=1000 + seq_len, nonzero_state=True, low_decay=True)

    qkv_b = backend.alloc_buffer(BufferSpec((seq_len, cfg.qkv_width), "bf16", "io"), init_data=inp_nz["qkv_raw"])
    a_b = backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io"), init_data=inp_nz["a_proj"])
    b_b = backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io"), init_data=inp_nz["b_proj"])
    cw_b = backend.alloc_buffer(BufferSpec((cfg.qkv_width, 1, k_conv), "bf16", "weight"), init_data=inp_nz["conv1d_weight"])
    al_b = backend.alloc_buffer(BufferSpec((h,), "bf16", "weight"), init_data=inp_nz["a_log"])
    db_b = backend.alloc_buffer(BufferSpec((h,), "bf16", "weight"), init_data=inp_nz["dt_bias"])
    cs_b = backend.alloc_buffer(BufferSpec((k_conv - 1, cfg.qkv_width), "fp32", "state"), init_data=inp_z["conv_state"])
    rs_b = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state"), init_data=inp_z["recurrent_state"])
    out_b = backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), out_dtype, "io", zero_init=True))

    try:
        # 1. Zero initial state
        dlopen_before = backend.stats()["aicpu_dlopen_count"]
        res_z = runner.run_prefill_core(
            qkv_raw=qkv_b, a_proj=a_b, b_proj=b_b, conv1d_weight=cw_b,
            a_log=al_b, dt_bias=db_b, conv_state=cs_b, recurrent_state=rs_b,
            out_o=out_b, seq_len=seq_len,
        )
        assert res_z.copy_bytes_h2d == 0
        assert res_z.copy_bytes_d2h == 0
        assert backend.stats()["aicpu_dlopen_count"] == dlopen_before

        out_z = backend.copy_d2h(out_b)
        conv_z = backend.copy_d2h(cs_b)
        rec_z = backend.copy_d2h(rs_b)
        gold_o_z, gold_conv_z, gold_rec_z = _golden_prefill_core(inp_z)
        _evaluate_frozen_metrics(f"npu_core_T{seq_len}_{out_dtype}_zero_out", out_z, gold_o_z)
        _evaluate_frozen_metrics(f"npu_core_T{seq_len}_{out_dtype}_zero_conv", conv_z, gold_conv_z)
        _evaluate_frozen_metrics(f"npu_core_T{seq_len}_{out_dtype}_zero_rec", rec_z, gold_rec_z)

        # 2. Nonzero initial state (reuse prepared program, zero recompilation)
        backend.copy_h2d(cs_b, inp_nz["conv_state"])
        backend.copy_h2d(rs_b, inp_nz["recurrent_state"])
        res_nz = runner.run_prefill_core(
            qkv_raw=qkv_b, a_proj=a_b, b_proj=b_b, conv1d_weight=cw_b,
            a_log=al_b, dt_bias=db_b, conv_state=cs_b, recurrent_state=rs_b,
            out_o=out_b, seq_len=seq_len,
        )
        assert res_nz.copy_bytes_h2d == 0
        assert res_nz.copy_bytes_d2h == 0
        assert backend.stats()["aicpu_dlopen_count"] == dlopen_before

        out_nz = backend.copy_d2h(out_b)
        conv_nz = backend.copy_d2h(cs_b)
        rec_nz = backend.copy_d2h(rs_b)
        gold_o_nz, gold_conv_nz, gold_rec_nz = _golden_prefill_core(inp_nz)
        _evaluate_frozen_metrics(f"npu_core_T{seq_len}_{out_dtype}_nz_out", out_nz, gold_o_nz)
        _evaluate_frozen_metrics(f"npu_core_T{seq_len}_{out_dtype}_nz_conv", conv_nz, gold_conv_nz)
        _evaluate_frozen_metrics(f"npu_core_T{seq_len}_{out_dtype}_nz_rec", rec_nz, gold_rec_nz)

        # Verify nonzero initial state visibly alters outputs
        assert float((out_nz.float() - out_z.float()).abs().max().item()) > 1e-3
        assert float((rec_nz - rec_z).abs().max().item()) > 1e-4
    finally:
        for buf in (qkv_b, a_b, b_b, cw_b, al_b, db_b, cs_b, rs_b, out_b):
            backend.free_buffer(buf)


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_prefill_slot_isolation(
    npu_prefill_runner: tuple[PyPTOBackend, PyPTOGdnPrefill],
) -> None:
    """Verify running prefill on slot 0 leaves slot 1 buffers bit-exact untouched and vice versa."""
    backend, runner = npu_prefill_runner
    cfg = QWEN3_8_27B_GDN_CONFIG
    seq_len = 128
    h = cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim

    runner.prepare(seq_len, out_dtype="bf16")
    inp0 = _make_prefill_core_inputs(seq_len, seed=2001, nonzero_state=True, low_decay=True)
    inp1 = _make_prefill_core_inputs(seq_len, seed=2002, nonzero_state=True, low_decay=True)
    # Layer weights are shared across request slots; only slot-specific inputs and states differ.
    inp1["conv1d_weight"] = inp0["conv1d_weight"]
    inp1["a_log"] = inp0["a_log"]
    inp1["dt_bias"] = inp0["dt_bias"]

    sentinel_out1 = torch.full((seq_len, cfg.value_width), -7.5, dtype=torch.bfloat16)

    qkv0 = backend.alloc_buffer(BufferSpec((seq_len, cfg.qkv_width), "bf16", "io"), slot_id=0, init_data=inp0["qkv_raw"])
    a0 = backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io"), slot_id=0, init_data=inp0["a_proj"])
    b0 = backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io"), slot_id=0, init_data=inp0["b_proj"])
    cw = backend.alloc_buffer(BufferSpec((cfg.qkv_width, 1, k_conv), "bf16", "weight"), slot_id=0, init_data=inp0["conv1d_weight"])
    al = backend.alloc_buffer(BufferSpec((h,), "bf16", "weight"), slot_id=0, init_data=inp0["a_log"])
    db = backend.alloc_buffer(BufferSpec((h,), "bf16", "weight"), slot_id=0, init_data=inp0["dt_bias"])
    cs0 = backend.alloc_buffer(BufferSpec((k_conv - 1, cfg.qkv_width), "fp32", "state"), slot_id=0, init_data=inp0["conv_state"])
    rs0 = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state"), slot_id=0, init_data=inp0["recurrent_state"])
    out0 = backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io", zero_init=True), slot_id=0)

    qkv1 = backend.alloc_buffer(BufferSpec((seq_len, cfg.qkv_width), "bf16", "io"), slot_id=1, init_data=inp1["qkv_raw"])
    a1 = backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io"), slot_id=1, init_data=inp1["a_proj"])
    b1 = backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io"), slot_id=1, init_data=inp1["b_proj"])
    cs1 = backend.alloc_buffer(BufferSpec((k_conv - 1, cfg.qkv_width), "fp32", "state"), slot_id=1, init_data=inp1["conv_state"])
    rs1 = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state"), slot_id=1, init_data=inp1["recurrent_state"])
    out1 = backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io"), slot_id=1, init_data=sentinel_out1)

    try:
        # Execute slot 0; slot 1 must remain bit-exact untouched
        runner.run_prefill_core(
            qkv_raw=qkv0, a_proj=a0, b_proj=b0, conv1d_weight=cw,
            a_log=al, dt_bias=db, conv_state=cs0, recurrent_state=rs0,
            out_o=out0, seq_len=seq_len,
        )
        assert torch.equal(backend.copy_d2h(cs1), inp1["conv_state"])
        assert torch.equal(backend.copy_d2h(rs1), inp1["recurrent_state"])
        assert torch.equal(backend.copy_d2h(out1), sentinel_out1)

        snap_out0 = backend.copy_d2h(out0)
        snap_cs0 = backend.copy_d2h(cs0)
        snap_rs0 = backend.copy_d2h(rs0)

        # Execute slot 1; slot 0 must remain bit-exact untouched
        runner.run_prefill_core(
            qkv_raw=qkv1, a_proj=a1, b_proj=b1, conv1d_weight=cw,
            a_log=al, dt_bias=db, conv_state=cs1, recurrent_state=rs1,
            out_o=out1, seq_len=seq_len,
        )
        assert torch.equal(backend.copy_d2h(out0), snap_out0)
        assert torch.equal(backend.copy_d2h(cs0), snap_cs0)
        assert torch.equal(backend.copy_d2h(rs0), snap_rs0)

        gold_o1, gold_c1, gold_r1 = _golden_prefill_core(inp1)
        _evaluate_frozen_metrics("npu_slot1_out", backend.copy_d2h(out1), gold_o1)
        _evaluate_frozen_metrics("npu_slot1_conv", backend.copy_d2h(cs1), gold_c1)
        _evaluate_frozen_metrics("npu_slot1_rec", backend.copy_d2h(rs1), gold_r1)
    finally:
        for buf in (qkv0, a0, b0, cw, al, db, cs0, rs0, out0, qkv1, a1, b1, cs1, rs1, out1):
            backend.free_buffer(buf)


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
@pytest.mark.parametrize("seq_len", [130, 256])
def test_npu_prefill_core_real_layer0_weights(
    npu_prefill_runner: tuple[PyPTOBackend, PyPTOGdnPrefill],
    seq_len: int,
) -> None:
    """Verify PyPTOGdnPrefill.run_prefill_core with real Qwen3.8-27B Layer 0 BF16 weights."""
    if not REAL_LAYER0_WEIGHT_PATH.is_file():
        pytest.skip(f"Real Layer 0 weights not found at {REAL_LAYER0_WEIGHT_PATH}")

    backend, runner = npu_prefill_runner
    cfg = QWEN3_8_27B_GDN_CONFIG
    weights = load_gdn_layer_weights(REAL_LAYER0_WEIGHT_PATH, cfg, strict_bf16=True)

    gen = torch.Generator(device="cpu").manual_seed(3000 + seq_len)
    x = (torch.randn((seq_len, cfg.hidden_size), generator=gen) * 0.5).to(torch.bfloat16)
    qkv_raw = (x.float() @ weights.in_proj_qkv.float().t()).to(torch.bfloat16)
    a_proj = (x.float() @ weights.in_proj_a.float().t()).to(torch.bfloat16)
    b_proj = (x.float() @ weights.in_proj_b.float().t()).to(torch.bfloat16)

    inp = {
        "qkv_raw": qkv_raw,
        "a_proj": a_proj,
        "b_proj": b_proj,
        "conv1d_weight": weights.conv1d_weight,
        "a_log": weights.a_log,
        "dt_bias": weights.dt_bias,
        "conv_state": (torch.randn((cfg.conv_state_rows, cfg.qkv_width), generator=gen) * 0.1).to(
            torch.float32
        ),
        "recurrent_state": (
            torch.randn(
                (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                generator=gen,
            )
            * 0.02
        ).to(torch.float32),
    }

    h = cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim

    qkv_b = backend.alloc_buffer(BufferSpec((seq_len, cfg.qkv_width), "bf16", "io"), init_data=inp["qkv_raw"])
    a_b = backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io"), init_data=inp["a_proj"])
    b_b = backend.alloc_buffer(BufferSpec((seq_len, h), "bf16", "io"), init_data=inp["b_proj"])
    cw_b = backend.alloc_buffer(BufferSpec((cfg.qkv_width, 1, k_conv), "bf16", "weight"), init_data=inp["conv1d_weight"])
    al_b = backend.alloc_buffer(BufferSpec((h,), "bf16", "weight"), init_data=inp["a_log"])
    db_b = backend.alloc_buffer(BufferSpec((h,), "bf16", "weight"), init_data=inp["dt_bias"])
    cs_b = backend.alloc_buffer(BufferSpec((k_conv - 1, cfg.qkv_width), "fp32", "state"), init_data=inp["conv_state"])
    rs_b = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state"), init_data=inp["recurrent_state"])
    out_b = backend.alloc_buffer(BufferSpec((seq_len, cfg.value_width), "bf16", "io", zero_init=True))

    try:
        runner.run_prefill_core(
            qkv_raw=qkv_b, a_proj=a_b, b_proj=b_b, conv1d_weight=cw_b,
            a_log=al_b, dt_bias=db_b, conv_state=cs_b, recurrent_state=rs_b,
            out_o=out_b, seq_len=seq_len,
        )
        out_dev = backend.copy_d2h(out_b)
        conv_dev = backend.copy_d2h(cs_b)
        rec_dev = backend.copy_d2h(rs_b)
        gold_o, gold_conv, gold_rec = _golden_prefill_core(inp)
        _evaluate_frozen_metrics(f"npu_real_layer0_T{seq_len}_out", out_dev, gold_o)
        _evaluate_frozen_metrics(f"npu_real_layer0_T{seq_len}_conv", conv_dev, gold_conv)
        _evaluate_frozen_metrics(f"npu_real_layer0_T{seq_len}_rec", rec_dev, gold_rec)
    finally:
        for buf in (qkv_b, a_b, b_b, cw_b, al_b, db_b, cs_b, rs_b, out_b):
            backend.free_buffer(buf)
