"""CPU compile/contract tests and Ascend950 real-device parity tests for P2-PERF R2.

Covers:
  - Full Attention 1-launch composite Decode (T=1) & Prefill (T_chunk=64 w/ seq_pos, valid_t)
  - FFN Step 1 vs Step 2 (shared_input, packed gate+up ablation, post_norm+FFN, res_add+rmsnorm)
  - Full GDN & FullAttn Decoder Layer 1-launch composition (Real Layer 0, Layer 3, L0-3 LLLA)
  - Execution across tensormap_and_ringbuffer (TMR), percounter, and host_build_graph
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from ail.backends.pypto.attn_block import (
    PyPTOAttnBlock,
    make_attn_composite_decode_kernel,
    make_attn_composite_prefill_kernel,
)
from ail.backends.pypto.attn_runner import PyPTOAttnRunner, alloc_attn_weight_handles
from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import load_p2_layer_slice_weights
from ail.backends.pypto.decoder_layer import (
    HybridDeviceState,
    ResidentAttnLayerWeights,
    ResidentGdnLayerWeights,
    alloc_decoder_layer_weights,
    free_resident_layer_weights,
)
from ail.backends.pypto.gdn_prefill import CHUNK_TILE
from ail.backends.pypto.layer_composite import (
    PyPTOCompositeLayerExecutor,
    make_attn_decoder_layer_decode_kernel,
    make_attn_decoder_layer_prefill_kernel,
    make_gdn_decoder_layer_decode_kernel,
    make_gdn_decoder_layer_prefill_kernel,
    make_gdn_decoder_layer_prefill_split_kernels,
)
from ail.backends.pypto.mlp_norm import (
    PyPTOMlpNormRunner,
    make_ffn_packed_gate_up_swiglu_kernel,
    make_ffn_shared_input_swiglu_kernel,
    make_ffn_swiglu_composite_kernel,
    make_post_norm_ffn_kernel,
    make_residual_add_rmsnorm_kernel,
    pack_ffn_gate_up_weights,
)
from ail.backends.pypto.p2_contracts import TARGET_P2_PERF_CALLABLE_BUDGET
from ail.contracts.backend import BackendTarget, BufferHandle, BufferSpec, ExecutionResult, ProgramSpec
from ail.contracts.errors import CompilationError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    QWEN3_8_27B_FULL_CONFIG,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_tensor_metrics,
    full_attn_decode_step,
    full_attn_prefill,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
    swiglu_mlp as swiglu_mlp_golden,
)
from ail.models.qwen3_8_gdn.full_state import Qwen38RequestState
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
)
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIMES: tuple[str, ...] = (
    "tensormap_and_ringbuffer",
    "percounter",
    "host_build_graph",
)

_REQUIRED_REAL_FILES: tuple[str, ...] = (
    "linear_attn_layer0.pt",
    "linear_attn_layer0.manifest.json",
    "layer0_norms.pt",
    "layer0_norms.manifest.json",
    "layer0_mlp.pt",
    "layer0_mlp.manifest.json",
    "layer1.pt",
    "layer1.manifest.json",
    "layer2.pt",
    "layer2.manifest.json",
    "layer3.pt",
    "layer3.manifest.json",
)


def _make_small_a5_config() -> Qwen38FullConfig:
    return make_test_full_config(
        hidden_size=128,
        intermediate_size=256,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.5,
        linear_num_value_heads=16,
        linear_num_key_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        chunk_size=16,
    )


@dataclass(frozen=True)
class _FakeTensor:
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    tensor: torch.Tensor


class _FakeCpuWorker:
    def __init__(self, _target: BackendTarget, _runtime_name: str) -> None:
        self.aicpu_dlopen_count = 0
        self.host_dlopen_count = 0
        self._ptr_seq = 0x10000
        self._live: dict[int, _FakeTensor] = {}

    def alloc_tensor(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        init: torch.Tensor | None = None,
        exportable: bool = False,
    ) -> _FakeTensor:
        del exportable
        t = init.clone().contiguous() if init is not None else torch.zeros(shape, dtype=dtype)
        ptr = self._ptr_seq
        self._ptr_seq += 0x1000
        dt = _FakeTensor(ptr, tuple(shape), dtype, int(t.numel() * t.element_size()), t)
        self._live[ptr] = dt
        return dt

    def free_tensor(self, dt: _FakeTensor) -> None:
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

    def register(self, compiled: object) -> object:
        self.aicpu_dlopen_count += 1
        return compiled

    def run(self, compiled: object, *args: object) -> None:
        del compiled, args
        return None

    def close(self) -> None:
        self._live.clear()


Sequence_or_list = Any


def _make_fake_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    runtime: str = "tensormap_and_ringbuffer",
) -> PyPTOBackend:
    from ail.backends.pypto.handles import PyPTOCompiledProgramHandle, _ProgramRecord

    target = BackendTarget("ascend950", "onboard", runtime, 0)
    backend = PyPTOBackend(
        target=target,
        compile_root=tmp_path / f"build_{runtime}",
        worker_factory=_FakeCpuWorker,
        save_kernels=False,
    )

    def fake_compile(
        spec: ProgramSpec,
        callable_fn: Any,
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> PyPTOCompiledProgramHandle:
        del callable_fn, sample_args, kwargs
        h = PyPTOCompiledProgramHandle(
            program_id=spec.program_id,
            compile_dir=str(tmp_path / spec.program_id),
            execution_path=f"a5/{runtime}",
            _owner_id=backend._backend_id,
            _is_registered_fn=backend._is_program_registered,
        )
        backend._programs[spec.program_id] = _ProgramRecord(
            handle=h,
            spec=spec,
            compiled_program=object(),
            param_infos=(),
            output_indices=(),
            has_return=False,
        )
        return h

    def fake_run(
        program: PyPTOCompiledProgramHandle,
        inputs: Any,
        outputs: Any,
    ) -> ExecutionResult:
        del program, inputs, outputs
        return ExecutionResult(
            outputs={},
            host_time_ms=0.05,
            copy_bytes_h2d=0,
            copy_bytes_d2h=0,
            metadata={"execution_path": f"a5/{runtime}"},
        )

    monkeypatch.setattr(backend, "compile", fake_compile)
    monkeypatch.setattr(backend, "run", fake_run)
    return backend


def _resolve_real_weights_dir() -> Path | None:
    env_dir = os.environ.get("AIL_GDN_WEIGHTS_DIR", "").strip()
    cands: list[Path] = []
    if env_dir:
        cands.append(Path(env_dir))
    for root in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        cands.append(root / ".ail_weights" / "qwen3_8_27b")
    for cand in cands:
        if all((cand / f).is_file() for f in _REQUIRED_REAL_FILES):
            return cand
    return None


def _make_npu_backend(evidence_dir: Path, runtime_kind: str = "tensormap_and_ringbuffer") -> PyPTOBackend:
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    target = BackendTarget(
        backend_type=rt_cfg.backend_type,
        execution_mode="onboard",
        runtime_kind=runtime_kind,
        device_id=rt_cfg.logical_device_id,
    )
    return PyPTOBackend(
        target=target,
        compile_root=evidence_dir / "build_output" / runtime_kind,
        save_kernels=False,
    )


def _resolve_evidence_dir(tmp_path: Path | None = None) -> Path:
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    base = rt_cfg.evidence_dir
    if base is None:
        env_dir = os.environ.get("AIL_NPU_EVIDENCE_DIR", "").strip() or os.environ.get(
            "AIL_EVIDENCE_DIR", ""
        ).strip()
        if env_dir:
            base = Path(env_dir)
    if base is None:
        base = tmp_path if tmp_path is not None else (REPO_ROOT / ".ail_evidence_tmp")
    out = base / "p2_perf_r2_tests"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _randn_bf16(shape: tuple[int, ...], *, seed: int, std: float = 0.2) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)


def _assert_frozen_thresholds(
    label: str, actual: torch.Tensor, golden: torch.Tensor, *, mode: str = "decode"
) -> None:
    t = FROZEN_P2_THRESHOLDS
    if mode == "prefill":
        max_rel_l2 = t.prefill_max_rel_l2
        min_cos = t.prefill_min_cos
    elif mode == "decode":
        max_rel_l2 = t.decode_step_max_rel_l2
        min_cos = t.decode_step_min_cos
    elif mode == "multi_step":
        max_rel_l2 = t.multi_step_max_rel_l2
        min_cos = t.multi_step_min_cos
    else:
        raise ValueError(f"Unknown mode {mode!r}")
    metrics = eval_tensor_metrics(
        actual,
        golden,
        rtol=t.rtol,
        atol=t.atol,
        max_rel_l2=max_rel_l2,
        min_cos_sim=min_cos,
        max_mismatch_ratio=t.real_bf16_max_mismatch_ratio,
    )
    print(
        f"[R2_METRIC] {label} ({mode}): "
        f"mismatch={metrics['mismatch_count']}/{metrics['numel']} "
        f"(ratio={metrics['mismatch_ratio']:.6f}, limit={metrics['max_mismatch_ratio']:.6f}), "
        f"rel_l2={metrics['rel_l2']:.6f}, cos_sim={metrics['cos_sim']:.8f}, max_abs={metrics['max_abs']:.6g}"
    )
    assert metrics["nan_inf_count"] == 0, f"{label}: NaN/Inf detected: {metrics}"
    assert metrics["passed"] is True, f"{label} ({mode}) failed FROZEN_P2_THRESHOLDS: {metrics}"


def test_r2_ast_hygiene_and_no_forbidden_imports() -> None:
    for rel in (
        "ail/backends/pypto/mlp_norm.py",
        "ail/backends/pypto/layer_composite.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "/home/" not in src, f"{rel} contains personal /home/ path"
        assert "experiments" not in src, f"{rel} references experiments"
        assert "type: ignore" not in src, f"{rel} uses type: ignore"
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(node_root := tree):
            if isinstance(node, ast.Name) and node.id in ("Any", "cast"):
                raise AssertionError(f"{rel} uses forbidden identifier {node.id!r} at line {node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                for alias in node.names:
                    assert alias.name not in ("Any", "cast"), f"{rel} imports typing.{alias.name}"
        del node_root


def test_r2_pack_gate_up_equivalence_and_hbm_disclosure() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    inter, hidden = 256, 128
    wg = (torch.randn((inter, hidden), generator=gen) * 0.1).to(torch.bfloat16)
    wu = (torch.randn((inter, hidden), generator=gen) * 0.1).to(torch.bfloat16)
    packed = pack_ffn_gate_up_weights(wg, wu)
    assert packed.shape == (2 * inter, hidden)
    assert packed.dtype == torch.bfloat16
    assert packed.is_contiguous()
    # Interleaved at n_tile=128 boundaries: [g0(128), u0(128), g1(128), u1(128)].
    assert torch.equal(packed[0:128], wg[0:128])
    assert torch.equal(packed[128:256], wu[0:128])
    assert torch.equal(packed[256:384], wg[128:256])
    assert torch.equal(packed[384:512], wu[128:256])
    # Zero net bytes if replacing separate weights; +2*inter*hidden*2 if stored alongside.
    assert packed.numel() * packed.element_size() == (wg.numel() + wu.numel()) * 2
    with pytest.raises(UnsupportedShapeError):
        pack_ffn_gate_up_weights(wg[:-1], wu)


@pytest.mark.parametrize("cfg_tag", ("small_a5", "27b_prod"))
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_r2_cpu_compile_ptoas_all_composite_kernels(
    tmp_path: Path, runtime: str, cfg_tag: str
) -> None:
    import pypto.language as pl
    from pypto.backend import BackendType
    from pypto.pypto_core.passes import PassContext, RuntimeKind
    from pypto.runtime import ExecutionMode, RunConfig

    del pl
    cfg = _make_small_a5_config() if cfg_tag == "small_a5" else QWEN3_8_27B_FULL_CONFIG
    hs, inter = cfg.hidden_size, cfg.intermediate_size
    g = cfg.gdn_config
    ms = 128
    ct = 64
    half_rot = cfg.rotary_dim // 2

    def _ctx() -> PassContext | None:
        if runtime == "percounter":
            return PassContext(instruments=[], runtime=RuntimeKind.HOST_BUILD_GRAPH)
        if runtime == "host_build_graph":
            return PassContext(instruments=[], runtime=RuntimeKind.HOST_BUILD_GRAPH_EXPERIMENTAL)
        return None

    def _compile(fn: Any, samp: tuple[object, ...], sub: str) -> None:
        rc = RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            device_id=0,
            save_kernels=False,
            save_kernels_dir=str(tmp_path / f"{runtime}_{sub}"),
        )
        ctx = _ctx()
        if ctx is None:
            fn.compile(*samp, config=rc)
        else:
            with ctx:
                fn.compile(*samp, config=rc)

    # 1. Attention composite decode & prefill
    _compile(
        make_attn_composite_decode_kernel(cfg, max_seq=ms),
        (
            torch.empty((1, hs), dtype=torch.bfloat16),
            torch.empty((cfg.q_gate_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((hs, cfg.q_width), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((1, half_rot), dtype=torch.float32),
            0,
            torch.empty((ms, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((ms, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((1, hs), dtype=torch.bfloat16),
        ),
        "attn_dec",
    )
    _compile(
        make_attn_composite_prefill_kernel(cfg, chunk_tokens=ct, max_seq=ms),
        (
            torch.empty((ct, hs), dtype=torch.bfloat16),
            torch.empty((cfg.q_gate_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((hs, cfg.q_width), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((1, half_rot), dtype=torch.float32),
            0,
            ct,
            torch.empty((ms, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((ms, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((ct, hs), dtype=torch.bfloat16),
        ),
        "attn_pre",
    )

    # 2. FFN Step 1, Step 2A shared_input, Step 2B packed, Step 2C post_norm_ffn, Step 2D res_rmsnorm
    x1 = torch.empty((1, hs), dtype=torch.bfloat16)
    wg = torch.empty((inter, hs), dtype=torch.bfloat16)
    wu = torch.empty((inter, hs), dtype=torch.bfloat16)
    wd = torch.empty((hs, inter), dtype=torch.bfloat16)
    wp = torch.empty((2 * inter, hs), dtype=torch.bfloat16)
    wn = torch.empty((hs,), dtype=torch.bfloat16)
    _compile(make_ffn_swiglu_composite_kernel(1, hs, inter, with_residual=False), (x1, wg, wu, wd, x1), "ffn_s1")
    _compile(make_ffn_shared_input_swiglu_kernel(ct, hs, inter, with_residual=True), (torch.empty((ct, hs), dtype=torch.bfloat16), wg, wu, wd, torch.empty((ct, hs), dtype=torch.bfloat16), torch.empty((ct, hs), dtype=torch.bfloat16)), "ffn_s2a")
    _compile(make_ffn_packed_gate_up_swiglu_kernel(1, hs, inter, with_residual=True), (x1, wp, wd, x1, x1), "ffn_s2b")
    _compile(make_post_norm_ffn_kernel(1, hs, inter, with_residual=True), (x1, wn, wg, wu, wd, x1), "ffn_s2c")
    _compile(make_residual_add_rmsnorm_kernel(1, hs), (x1, x1, wn, x1, x1), "ffn_s2d")

    # 3. Full Decoder Layers (Attn dec/prefill + GDN dec/prefill)
    _compile(
        make_attn_decoder_layer_decode_kernel(cfg, max_seq=ms),
        (
            x1, wn,
            torch.empty((cfg.q_gate_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((hs, cfg.q_width), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((1, half_rot), dtype=torch.float32),
            wn, wg, wu, wd,
            0,
            torch.empty((ms, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((ms, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            x1,
        ),
        "layer_attn_dec",
    )
    _compile(
        make_attn_decoder_layer_prefill_kernel(cfg, chunk_tokens=ct, max_seq=ms),
        (
            torch.empty((ct, hs), dtype=torch.bfloat16), wn,
            torch.empty((cfg.q_gate_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((cfg.kv_width, hs), dtype=torch.bfloat16),
            torch.empty((hs, cfg.q_width), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((cfg.head_dim,), dtype=torch.bfloat16),
            torch.empty((1, half_rot), dtype=torch.float32),
            wn, wg, wu, wd,
            0, ct,
            torch.empty((ms, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((ms, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((ct, hs), dtype=torch.bfloat16),
        ),
        "layer_attn_pre",
    )
    _compile(
        make_gdn_decoder_layer_decode_kernel(cfg),
        (
            x1, wn,
            torch.empty((g.qkv_width, hs), dtype=torch.bfloat16),
            torch.empty((g.value_width, hs), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads, hs), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads, hs), dtype=torch.bfloat16),
            torch.empty((g.qkv_width, 1, g.linear_conv_kernel_dim), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((g.linear_value_head_dim,), dtype=torch.bfloat16),
            torch.empty((hs, g.value_width), dtype=torch.bfloat16),
            wn, wg, wu, wd,
            torch.empty((g.linear_conv_kernel_dim - 1, g.qkv_width), dtype=torch.float32),
            torch.empty((g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim), dtype=torch.float32),
            x1,
        ),
        "layer_gdn_dec",
    )
    _compile(
        make_gdn_decoder_layer_prefill_kernel(cfg, chunk_tokens=ct),
        (
            torch.empty((ct, hs), dtype=torch.bfloat16), wn,
            torch.empty((g.qkv_width, hs), dtype=torch.bfloat16),
            torch.empty((g.value_width, hs), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads, hs), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads, hs), dtype=torch.bfloat16),
            torch.empty((g.qkv_width, 1, g.linear_conv_kernel_dim), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((g.linear_value_head_dim,), dtype=torch.bfloat16),
            torch.empty((hs, g.value_width), dtype=torch.bfloat16),
            wn, wg, wu, wd,
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
            ct,
            torch.empty((g.linear_conv_kernel_dim - 1, g.qkv_width), dtype=torch.float32),
            torch.empty((g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim), dtype=torch.float32),
            torch.empty((ct, hs), dtype=torch.bfloat16),
        ),
        "layer_gdn_pre",
    )
    cng_fn, df_fn = make_gdn_decoder_layer_prefill_split_kernels(cfg, chunk_tokens=ct)
    _compile(
        cng_fn,
        (
            torch.empty((ct, hs), dtype=torch.bfloat16), wn,
            torch.empty((g.qkv_width, hs), dtype=torch.bfloat16),
            torch.empty((g.value_width, hs), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads, hs), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads, hs), dtype=torch.bfloat16),
            torch.empty((g.qkv_width, 1, g.linear_conv_kernel_dim), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads,), dtype=torch.bfloat16),
            torch.empty((g.linear_num_value_heads,), dtype=torch.bfloat16),
            ct,
            torch.empty((g.linear_conv_kernel_dim - 1, g.qkv_width), dtype=torch.float32),
            torch.empty((ct, g.value_width), dtype=torch.bfloat16),
            torch.empty((CHUNK_TILE, g.linear_num_key_heads, g.linear_key_head_dim), dtype=torch.float16),
            torch.empty((CHUNK_TILE, g.linear_num_key_heads, g.linear_key_head_dim), dtype=torch.float16),
            torch.empty((CHUNK_TILE, g.linear_num_value_heads, g.linear_value_head_dim), dtype=torch.float16),
            torch.empty((g.linear_num_value_heads, CHUNK_TILE), dtype=torch.float32),
            torch.empty((CHUNK_TILE, g.linear_num_value_heads), dtype=torch.float32),
        ),
        "layer_gdn_pre_cng",
    )
    _compile(
        df_fn,
        (
            torch.empty((ct, hs), dtype=torch.bfloat16),
            torch.empty((ct, g.value_width), dtype=torch.bfloat16),
            torch.empty((CHUNK_TILE, g.linear_num_key_heads, g.linear_key_head_dim), dtype=torch.float16),
            torch.empty((CHUNK_TILE, g.linear_num_key_heads, g.linear_key_head_dim), dtype=torch.float16),
            torch.empty((CHUNK_TILE, g.linear_num_value_heads, g.linear_value_head_dim), dtype=torch.float16),
            torch.empty((g.linear_num_value_heads, CHUNK_TILE), dtype=torch.float32),
            torch.empty((CHUNK_TILE, g.linear_num_value_heads), dtype=torch.float32),
            torch.empty((g.linear_value_head_dim,), dtype=torch.bfloat16),
            torch.empty((hs, g.value_width), dtype=torch.bfloat16),
            wn, wg, wu, wd,
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float32),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
            torch.empty((CHUNK_TILE, CHUNK_TILE), dtype=torch.float16),
            torch.empty((g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim), dtype=torch.float32),
            torch.empty((ct, hs), dtype=torch.bfloat16),
        ),
        "layer_gdn_pre_df",
    )


def test_r2_cpu_runner_callable_budgets_and_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = QWEN3_8_27B_FULL_CONFIG
    for runtime in RUNTIMES:
        backend = _make_fake_backend(monkeypatch, tmp_path, runtime=runtime)
        try:
            # Opt-in composite Attention collapses 10 callables -> 2 callables.
            attn_r = PyPTOAttnRunner(
                backend,
                cfg,
                max_seq=128,
                chunk_tokens=64,
                runtime=runtime,
                use_composite=True,
            )
            attn_r.prepare_prefill()
            attn_r.prepare_decode()
            assert attn_r.registered_program_count() == 2
            attn_r.close()

            # Composite Layer Executor compiles <= 5 callables across all 64 layers!
            layer_exec = PyPTOCompositeLayerExecutor(
                backend,
                cfg,
                max_seq=128,
                chunk_tokens=64,
                runtime=runtime,
            )
            layer_exec.prepare(prefill=True, decode=True)
            progs = layer_exec.registered_programs()
            expected_layer_progs = 5 if runtime == "tensormap_and_ringbuffer" else 4
            assert len(progs) == expected_layer_progs
            assert len(progs) <= TARGET_P2_PERF_CALLABLE_BUDGET
            layer_exec.close()
        finally:
            backend.close()

    # Default legacy PyPTOAttnBlock still rejects unsupported runtime matching "tensormap_and_ringbuffer"
    bad_b = _make_fake_backend(monkeypatch, tmp_path, runtime="tensormap_and_ringbuffer")
    with pytest.raises(CompilationError, match="tensormap_and_ringbuffer"):
        PyPTOAttnBlock(bad_b, cfg, runtime="legacy_static")
    with pytest.raises(CompilationError, match="tensormap_and_ringbuffer"):
        PyPTOMlpNormRunner(bad_b, cfg, runtime="legacy_static")
    bad_b.close()


@pytest.mark.npu
def test_npu_r2_attn_ffn_and_decoder_layers_real_weights(tmp_path: Path) -> None:
    weights_dir = _resolve_real_weights_dir()
    if weights_dir is None:
        pytest.fail("Real Layer 0-3 weights not found for NPU verification")
    evidence_dir = _resolve_evidence_dir(tmp_path)
    loaded = load_p2_layer_slice_weights(
        weights_dir,
        layer_indices=(0, 1, 2, 3),
        cfg=QWEN3_8_27B_FULL_CONFIG,
        cached_layer0_gdn_path=weights_dir / "linear_attn_layer0.pt",
        verify_cached_sha256=False,
    )
    l0 = loaded[0]
    l3 = loaded[3]
    assert isinstance(l0, GdnDecoderLayerWeights)
    assert isinstance(l3, AttnDecoderLayerWeights)

    cfg = QWEN3_8_27B_FULL_CONFIG
    max_seq = 256

    for rt_name in RUNTIMES:
        backend = _make_npu_backend(evidence_dir, rt_name)
        try:
            # 1. Attention 1-launch composite vs golden on Real Layer 3 self_attn (Prefill w/ valid_t + Decode)
            attn_r = PyPTOAttnRunner(
                backend,
                cfg,
                l3.self_attn,
                max_seq=max_seq,
                chunk_tokens=64,
                runtime=rt_name,
                use_composite=True,
            )
            slot = attn_r.alloc_slot(max_seq=max_seq)
            x_pre = _randn_bf16((19, cfg.hidden_size), seed=101, std=0.1)
            out_pre_npu, r_pre = attn_r.prefill(slot, x_pre)
            assert int(r_pre.metadata.get("launch_count", 0)) == 1
            assert attn_r.registered_program_count() == 1

            k_gold = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            v_gold = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            out_pre_gold, k_gold, v_gold = full_attn_prefill(x_pre, l3.self_attn, cfg, k_cache=k_gold, v_cache=v_gold, seq_pos=0)
            _assert_frozen_thresholds(
                f"attn_comp_prefill_valid19/{rt_name}", out_pre_npu, out_pre_gold, mode="prefill"
            )

            # Nonzero KV cache continuous decode step
            x_dec = _randn_bf16((1, cfg.hidden_size), seed=102, std=0.1)
            out_dec_npu, r_dec = attn_r.decode_step(slot, x_dec)
            assert int(r_dec.metadata.get("launch_count", 0)) == 1
            assert attn_r.registered_program_count() == 2
            out_dec_gold, k_gold, v_gold = full_attn_decode_step(x_dec, l3.self_attn, cfg, k_cache=k_gold, v_cache=v_gold, seq_pos=19)
            _assert_frozen_thresholds(f"attn_comp_decode_pos19/{rt_name}", out_dec_npu, out_dec_gold)
            attn_r.close()

            # 2. FFN Step 1 vs Step 2A/2B/2C/2D on Real Layer 3 MLP + norm
            mlp_r = PyPTOMlpNormRunner(backend, cfg, runtime=rt_name, prefill_chunk_tokens=64, use_composite=True)
            res_mlp = mlp_r.alloc_mlp_weights(l3.mlp)
            res_norm = mlp_r.alloc_norm_weight(l3.norms.post_attention_layernorm)
            packed_t = pack_ffn_gate_up_weights(l3.mlp.gate_proj, l3.mlp.up_proj)
            packed_h = backend.alloc_buffer(BufferSpec(tuple(packed_t.shape), "bf16", "weight"), init_data=packed_t)
            x1_host = _randn_bf16((1, cfg.hidden_size), seed=201, std=0.1)
            r1_host = _randn_bf16((1, cfg.hidden_size), seed=202, std=0.1)
            x1_b = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"), init_data=x1_host)
            r1_b = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"), init_data=r1_host)
            out1_b = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"))
            norm1_b = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"))

            ffn_gold_nores = swiglu_mlp_golden(x1_host, l3.mlp)
            ffn_gold_res = (ffn_gold_nores.float() + r1_host.float()).to(torch.bfloat16)
            for variant in ("step1", "shared_input", "packed"):
                mlp_r.run_swiglu_mlp_composite(
                    x1_b,
                    res_mlp,
                    out1_b,
                    residual=r1_b,
                    packed_gate_up=packed_h if variant == "packed" else None,
                    variant=variant,
                )
                got = backend.copy_d2h(out1_b)
                _assert_frozen_thresholds(f"ffn_{variant}_t1/{rt_name}", got, ffn_gold_res)

            # post_norm + FFN + residual fused
            mlp_r.run_post_norm_ffn(x1_b, res_norm, res_mlp, out1_b, with_residual=True)
            got_pn = backend.copy_d2h(out1_b)
            # golden for post_norm(x) + FFN(post_norm(x)) + x
            inv_rms = torch.rsqrt(x1_host.float().pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
            x_norm = (x1_host.float() * inv_rms * (l3.norms.post_attention_layernorm.float() + 1.0)).to(torch.bfloat16)
            pn_gold = (swiglu_mlp_golden(x_norm, l3.mlp).float() + x1_host.float()).to(torch.bfloat16)
            _assert_frozen_thresholds(f"post_norm_ffn_t1/{rt_name}", got_pn, pn_gold)

            # residual_add + rmsnorm fused
            mlp_r.run_residual_add_rmsnorm(x1_b, r1_b, res_norm, out1_b, norm1_b, zero_centered=True)
            res_got = backend.copy_d2h(out1_b)
            nrm_got = backend.copy_d2h(norm1_b)
            res_gold = (x1_host.float() + r1_host.float()).to(torch.bfloat16)
            inv_r2 = torch.rsqrt(res_gold.float().pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
            nrm_gold = (res_gold.float() * inv_r2 * (l3.norms.post_attention_layernorm.float() + 1.0)).to(torch.bfloat16)
            _assert_frozen_thresholds(f"res_add_out/{rt_name}", res_got, res_gold)
            _assert_frozen_thresholds(f"res_add_norm/{rt_name}", nrm_got, nrm_gold)

            for h_tmp in (packed_h, x1_b, r1_b, out1_b, norm1_b, res_norm, *res_mlp.all_handles()):
                if h_tmp.is_valid:
                    backend.free_buffer(h_tmp)
            mlp_r.close()

            # 3. Full Decoder Layer Composite: Real Layer 0, Real Layer 3, Real Layers 0-3 LLLA
            exec_comp = PyPTOCompositeLayerExecutor(
                backend, cfg, max_seq=max_seq, chunk_tokens=64, runtime=rt_name
            )
            res_layers: dict[int, ResidentGdnLayerWeights | ResidentAttnLayerWeights] = {
                idx: alloc_decoder_layer_weights(backend, loaded[idx], cfg)
                for idx in (0, 1, 2, 3)
            }
            dev_state: HybridDeviceState = exec_comp.alloc_model_state(
                ("linear_attention", "linear_attention", "linear_attention", "full_attention"),
                max_seq=max_seq,
            )
            gold_state = Qwen38RequestState.zeros(cfg, max_seq=max_seq)
            try:
                # 3.0 Explicit standalone Real Layer 0 (GDN) & Real Layer 3 (FullAttn) Prefill + Decode
                assert isinstance(l0, GdnDecoderLayerWeights)
                assert isinstance(l3, AttnDecoderLayerWeights)
                s0_gold = Qwen38RequestState.zeros(cfg, max_seq=max_seq)
                s0_c = backend.alloc_buffer(
                    BufferSpec((cfg.gdn_config.linear_conv_kernel_dim - 1, cfg.gdn_config.qkv_width), "fp32", "state", zero_init=True)
                )
                s0_r = backend.alloc_buffer(
                    BufferSpec((cfg.gdn_config.linear_num_value_heads, cfg.gdn_config.linear_key_head_dim, cfg.gdn_config.linear_value_head_dim), "fp32", "state", zero_init=True)
                )
                rw0 = res_layers[0]
                assert isinstance(rw0, ResidentGdnLayerWeights)
                x0_pre = _randn_bf16((64, cfg.hidden_size), seed=291, std=0.08)
                out0_pre, r0_pre = exec_comp.run_gdn_layer_prefill_chunk(
                    x0_pre, rw0, conv_state=s0_c, recurrent_state=s0_r, valid_t=64
                )
                expected_gdn_pre_launches = 2 if rt_name == "tensormap_and_ringbuffer" else 1
                assert int(r0_pre.metadata.get("launch_count", 0)) == expected_gdn_pre_launches
                assert isinstance(out0_pre, torch.Tensor)
                g0_pre, ns0_pre = gdn_decoder_layer_prefill(x0_pre, l0, cfg, s0_gold.gdn_state(0))
                s0_gold.conv_states[0].copy_(ns0_pre.conv_state)
                s0_gold.recurrent_states[0].copy_(ns0_pre.recurrent_state)
                _assert_frozen_thresholds(f"layer0_gdn_prefill64/{rt_name}", out0_pre, g0_pre, mode="prefill")

                x0_dec = _randn_bf16((1, cfg.hidden_size), seed=292, std=0.08)
                out0_dec, r0_dec = exec_comp.run_gdn_layer_decode_step(
                    x0_dec, rw0, conv_state=s0_c, recurrent_state=s0_r
                )
                assert int(r0_dec.metadata.get("launch_count", 0)) == 1
                assert isinstance(out0_dec, torch.Tensor)
                g0_dec, ns0_dec = gdn_decoder_layer_decode_step(x0_dec, l0, cfg, s0_gold.gdn_state(0))
                s0_gold.conv_states[0].copy_(ns0_dec.conv_state)
                s0_gold.recurrent_states[0].copy_(ns0_dec.recurrent_state)
                _assert_frozen_thresholds(f"layer0_gdn_decode/{rt_name}", out0_dec, g0_dec)
                backend.free_buffer(s0_c)
                backend.free_buffer(s0_r)

                rw3 = res_layers[3]
                assert isinstance(rw3, ResidentAttnLayerWeights)
                s3_k = backend.alloc_buffer(BufferSpec((max_seq, cfg.num_key_value_heads, cfg.head_dim), "bf16", "state", zero_init=True))
                s3_v = backend.alloc_buffer(BufferSpec((max_seq, cfg.num_key_value_heads, cfg.head_dim), "bf16", "state", zero_init=True))
                x3_pre = _randn_bf16((64, cfg.hidden_size), seed=293, std=0.08)
                out3_pre, r3_pre = exec_comp.run_attn_layer_prefill_chunk(
                    x3_pre, rw3, k_cache=s3_k, v_cache=s3_v, seq_pos=0, valid_t=64
                )
                assert int(r3_pre.metadata.get("launch_count", 0)) == 1
                assert isinstance(out3_pre, torch.Tensor)
                g3_pre, s0_gold.k_caches[3], s0_gold.v_caches[3] = attn_decoder_layer_prefill(
                    x3_pre, l3, cfg, k_cache=s0_gold.k_caches[3], v_cache=s0_gold.v_caches[3], seq_pos=0
                )
                _assert_frozen_thresholds(f"layer3_attn_prefill64/{rt_name}", out3_pre, g3_pre, mode="prefill")

                x3_dec = _randn_bf16((1, cfg.hidden_size), seed=294, std=0.08)
                out3_dec, r3_dec = exec_comp.run_attn_layer_decode_step(
                    x3_dec, rw3, k_cache=s3_k, v_cache=s3_v, seq_pos=64
                )
                assert int(r3_dec.metadata.get("launch_count", 0)) == 1
                assert isinstance(out3_dec, torch.Tensor)
                g3_dec, s0_gold.k_caches[3], s0_gold.v_caches[3] = attn_decoder_layer_decode_step(
                    x3_dec, l3, cfg, k_cache=s0_gold.k_caches[3], v_cache=s0_gold.v_caches[3], seq_pos=64
                )
                _assert_frozen_thresholds(f"layer3_attn_decode/{rt_name}", out3_dec, g3_dec)
                backend.free_buffer(s3_k)
                backend.free_buffer(s3_v)

                # 3a. Non-aligned Prefill chunk (valid_t=37) across Real Layers 0-3 LLLA in 4 launches!
                x_llla_pre = _randn_bf16((37, cfg.hidden_size), seed=301, std=0.08)
                x_stage = torch.zeros((64, cfg.hidden_size), dtype=torch.bfloat16)
                x_stage[:37].copy_(x_llla_pre)
                in_pre_b = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io"), init_data=x_stage)
                out_pre_b, r_llla_pre = exec_comp.forward_layers_resident(
                    in_pre_b,
                    [res_layers[i] for i in (0, 1, 2, 3)],
                    dev_state,
                    valid_tokens=37,
                    physical_capacity=64,
                )
                expected_llla_pre_launches = 7 if rt_name == "tensormap_and_ringbuffer" else 4
                assert int(r_llla_pre.metadata.get("launch_count", 0)) == expected_llla_pre_launches
                assert dev_state.seq_pos == 37
                got_llla_pre = backend.copy_d2h(out_pre_b)[:37]
                backend.free_buffer(in_pre_b)

                g_cur = x_llla_pre
                for idx in (0, 1, 2, 3):
                    lw = loaded[idx]
                    if isinstance(lw, GdnDecoderLayerWeights):
                        g_cur, ns_pre = gdn_decoder_layer_prefill(
                            g_cur, lw, cfg, gold_state.gdn_state(idx)
                        )
                        gold_state.conv_states[idx].copy_(ns_pre.conv_state)
                        gold_state.recurrent_states[idx].copy_(ns_pre.recurrent_state)
                    else:
                        g_cur, gold_state.k_caches[idx], gold_state.v_caches[idx] = attn_decoder_layer_prefill(
                            g_cur,
                            lw,
                            cfg,
                            k_cache=gold_state.k_caches[idx],
                            v_cache=gold_state.v_caches[idx],
                            seq_pos=0,
                        )
                gold_state.seq_pos = 37
                _assert_frozen_thresholds(
                    f"llla_prefill_valid37/{rt_name}", got_llla_pre, g_cur, mode="prefill"
                )

                # 3b. Multi-step nonzero-state Decode (3 steps) across Real Layers 0-3 LLLA in 4 launches/step!
                for step_i in range(3):
                    x_step = _randn_bf16((1, cfg.hidden_size), seed=400 + step_i, std=0.08)
                    in_dec_b = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"), init_data=x_step)
                    out_dec_b, r_llla_dec = exec_comp.forward_layers_resident(
                        in_dec_b,
                        [res_layers[i] for i in (0, 1, 2, 3)],
                        dev_state,
                        valid_tokens=1,
                        physical_capacity=1,
                    )
                    assert int(r_llla_dec.metadata.get("launch_count", 0)) == 4
                    got_step = backend.copy_d2h(out_dec_b)
                    backend.free_buffer(in_dec_b)

                    gs = x_step
                    for idx in (0, 1, 2, 3):
                        lw = loaded[idx]
                        if isinstance(lw, GdnDecoderLayerWeights):
                            gs, ns_dec = gdn_decoder_layer_decode_step(
                                gs, lw, cfg, gold_state.gdn_state(idx)
                            )
                            gold_state.conv_states[idx].copy_(ns_dec.conv_state)
                            gold_state.recurrent_states[idx].copy_(ns_dec.recurrent_state)
                        else:
                            gs, gold_state.k_caches[idx], gold_state.v_caches[idx] = (
                                attn_decoder_layer_decode_step(
                                    gs,
                                    lw,
                                    cfg,
                                    k_cache=gold_state.k_caches[idx],
                                    v_cache=gold_state.v_caches[idx],
                                    seq_pos=gold_state.seq_pos,
                                )
                            )
                    gold_state.seq_pos += 1
                    _assert_frozen_thresholds(
                        f"llla_decode_step{step_i}/{rt_name}", got_step, gs, mode="multi_step"
                    )

                # Callable budget check across Prefill+Decode
                expected_layer_progs = 5 if rt_name == "tensormap_and_ringbuffer" else 4
                assert len(exec_comp.registered_programs()) == expected_layer_progs
            finally:
                exec_comp.free_model_state(dev_state)
                for rw in res_layers.values():
                    free_resident_layer_weights(backend, rw)
                exec_comp.close()
        finally:
            backend.close()
