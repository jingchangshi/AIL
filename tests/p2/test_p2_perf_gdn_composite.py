"""CPU contract/compile and Card-0 Ascend950 PR verification tests for GDN composite programs."""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import tempfile

import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.decoder_layer import PyPTOGdnSharedExecutor
from ail.backends.pypto.gdn_composite import (
    DEFAULT_GDN_PREFILL_CHUNK_TOKENS,
    GDN_DECODE_VARIANT_NAMES,
    GDN_MK2_AUDIT_DIVERGENCES,
    PyPTOGdnCompositeExecutor,
    alloc_resident_gdn_weights,
    build_gdn_decode_auto_jit_program,
    build_gdn_decode_coarse_dag_program,
    build_gdn_decode_fine_manual_dag_program,
    build_gdn_prefill_chunk_composite_program,
    free_resident_gdn_weights,
)
from ail.contracts.backend import BackendTarget, BufferSpec, ProgramSpec
from ail.contracts.errors import UnsupportedShapeError
from ail.models.qwen3_8_gdn.config import QWEN3_8_27B_GDN_CONFIG
from ail.models.qwen3_8_gdn.full_config import FROZEN_P2_THRESHOLDS, QWEN3_8_27B_FULL_CONFIG
from ail.models.qwen3_8_gdn.full_golden import eval_tensor_metrics
from ail.models.qwen3_8_gdn.golden import (
    gdn_block_decode_rollout,
    gdn_block_decode_step,
    gdn_block_prefill,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec
from ail.models.qwen3_8_gdn.weights import load_gdn_layer_weights
from runners.config import load_runtime_config
from tests.p1._path_utils import resolve_real_layer0_paths

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeDeviceTensor:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        self.nbytes = int(tensor.numel() * tensor.element_size())
        self.data_ptr = int(tensor.data_ptr())


class _FakeRegHandle:
    def __init__(self, worker: _MockCpuWorker) -> None:
        self._worker = worker
        self.closed = False

    def __call__(self, *args: object) -> None:
        self._worker.run_calls += 1

    def close(self) -> None:
        self.closed = True


class _MockCpuWorker:
    """CPU-only mock chip worker for contract, CID-reuse, and validation tests."""

    def __init__(self, *_args: object) -> None:
        self.load_calls = 0
        self.run_calls = 0
        self._cid_seq = 0
        self._cid_cache: dict[int, _FakeRegHandle] = {}

    def alloc_tensor(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        init: torch.Tensor | None = None,
        exportable: bool = False,
    ) -> _FakeDeviceTensor:
        del exportable
        t = init.clone().contiguous() if init is not None else torch.zeros(shape, dtype=dtype)
        return _FakeDeviceTensor(t)

    def free_tensor(self, _dt: _FakeDeviceTensor) -> None:
        return None

    def copy_to(self, _dst: int, _src: int, _nbytes: int) -> None:
        return None

    def copy_from(self, _dst: int, _src: int, _nbytes: int) -> None:
        return None

    def load_program(self, compiled_prog: object) -> _FakeRegHandle:
        self.load_calls += 1
        key = id(compiled_prog)
        if key not in self._cid_cache:
            self._cid_seq += 1
            self._cid_cache[key] = _FakeRegHandle(self)
        return self._cid_cache[key]

    def register(self, compiled_prog: object) -> _FakeRegHandle:
        return self.load_program(compiled_prog)

    def run(self, _compiled_prog: object, *_args: object) -> None:
        self.run_calls += 1

    def close(self) -> None:
        for h in self._cid_cache.values():
            h.close()
        self._cid_cache.clear()


def _make_mock_backend(tmp_path: Path, runtime: str = "tensormap_and_ringbuffer") -> tuple[PyPTOBackend, _MockCpuWorker]:
    workers: list[_MockCpuWorker] = []

    def _factory(target: BackendTarget, rt: str) -> _MockCpuWorker:
        del target, rt
        w = _MockCpuWorker()
        workers.append(w)
        return w

    target = BackendTarget(
        backend_type="ascend950",
        execution_mode="onboard",
        runtime_kind=runtime,
        device_id=0,
    )
    backend = PyPTOBackend(
        target=target,
        compile_root=tmp_path,
        worker_factory=_factory,
        save_kernels=False,
    )
    orig_compile = backend.compile

    def _cpu_compile(spec: ProgramSpec, callable_fn: object, sample_args: object, **kwargs: object):
        kwargs.setdefault("eager_assemble", False)
        return orig_compile(spec, callable_fn, sample_args, **kwargs)

    setattr(backend, "compile", _cpu_compile)
    return backend, workers[0]


def _make_real_device_backend(
    tmp_path: Path, runtime: str = "tensormap_and_ringbuffer"
) -> PyPTOBackend:
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    target = BackendTarget(
        backend_type=rt_cfg.backend_type,
        execution_mode="onboard",
        runtime_kind=runtime,
        device_id=rt_cfg.logical_device_id,
    )
    return PyPTOBackend(target=target, compile_root=tmp_path, save_kernels=False)


def _load_layer0_weights():
    pt_path, _ = resolve_real_layer0_paths(REPO_ROOT)
    assert pt_path.is_file(), f"Missing real layer 0 checkpoint: {pt_path}"
    return load_gdn_layer_weights(pt_path, QWEN3_8_27B_GDN_CONFIG, strict_bf16=True)


def _make_seeded_state(seed: int = 2026) -> GdnRequestState:
    cfg = QWEN3_8_27B_GDN_CONFIG
    spec = GdnStateSpec.from_config(cfg)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    conv_s = (torch.randn(spec.conv_shape, generator=gen, dtype=torch.float32) * 0.2).contiguous()
    rec_s = (torch.randn(spec.recurrent_shape, generator=gen, dtype=torch.float32) * 0.05).contiguous()
    return GdnRequestState(
        spec=spec,
        conv_state=conv_s,
        recurrent_state=rec_s,
        slot_id=0,
        seq_pos=0,
        is_valid=True,
    )


def _decode_sample_args(cfg=QWEN3_8_27B_GDN_CONFIG) -> tuple[object, ...]:
    h = cfg.linear_num_value_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    return (
        torch.empty((1, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((cfg.qkv_width, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((cfg.value_width, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((h, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((h, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((cfg.qkv_width, 1, cfg.linear_conv_kernel_dim), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        torch.empty((dv,), dtype=torch.bfloat16),
        torch.empty((cfg.hidden_size, cfg.value_width), dtype=torch.bfloat16),
        torch.empty((cfg.conv_state_rows, cfg.qkv_width), dtype=torch.float32),
        torch.empty((h, dk, dv), dtype=torch.float32),
        torch.empty((1, cfg.hidden_size), dtype=torch.bfloat16),
    )


def _prefill_sample_args(
    cfg=QWEN3_8_27B_GDN_CONFIG, chunk_tokens: int = DEFAULT_GDN_PREFILL_CHUNK_TOKENS
) -> tuple[object, ...]:
    h = cfg.linear_num_value_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    return (
        torch.empty((chunk_tokens, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((cfg.qkv_width, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((cfg.value_width, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((h, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((h, cfg.hidden_size), dtype=torch.bfloat16),
        torch.empty((cfg.qkv_width, 1, cfg.linear_conv_kernel_dim), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        torch.empty((dv,), dtype=torch.bfloat16),
        torch.empty((cfg.hidden_size, cfg.value_width), dtype=torch.bfloat16),
        torch.empty((128, 128), dtype=torch.float32),
        torch.empty((128, 128), dtype=torch.float32),
        torch.empty((128, 128), dtype=torch.float16),
        torch.empty((128, 128), dtype=torch.float16),
        torch.empty((cfg.conv_state_rows, cfg.qkv_width), dtype=torch.float32),
        torch.empty((h, dk, dv), dtype=torch.float32),
        chunk_tokens,
        torch.empty((chunk_tokens, cfg.hidden_size), dtype=torch.bfloat16),
    )


# ---------------------------------------------------------------------------
# CPU Contract, Audit, Hygiene, and Compile IR Tests
# ---------------------------------------------------------------------------


def test_gdn_composite_mk2_audit_covers_all_6_divergences_zero_extra_hbm() -> None:
    assert len(GDN_MK2_AUDIT_DIVERGENCES) == 6
    assert sum(d.extra_hbm_bytes for d in GDN_MK2_AUDIT_DIVERGENCES) == 0
    ids = {d.id for d in GDN_MK2_AUDIT_DIVERGENCES}
    assert ids == {
        "div1_linear_weight_layout",
        "div2_conv1d_weight_layout",
        "div3_in_proj_intermediate_dtype",
        "div4_qk_norm_rsqrt_precision",
        "div5_gates_beta_softplus",
        "div6_delta_rule_tiling_and_norm_dtype",
    }
    for div in GDN_MK2_AUDIT_DIVERGENCES:
        assert div.production_behavior
        assert div.mk2_behavior
        assert div.composite_alignment


def test_gdn_composite_ast_hygiene_and_dependency_boundaries() -> None:
    src_path = REPO_ROOT / "ail" / "backends" / "pypto" / "gdn_composite.py"
    text = src_path.read_text(encoding="utf-8")
    assert "/home/" not in text
    assert "# type: ignore" not in text
    tree = ast.parse(text, filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("experiments", "runners", "agent_gates")), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("experiments", "runners", "agent_gates")), mod
            if mod == "typing":
                for alias in node.names:
                    assert alias.name not in ("Any", "cast"), alias.name
        elif isinstance(node, ast.Name):
            assert node.id not in ("Any", "cast"), node.id


def test_gdn_composite_executor_interface_parity_and_cid_reuse(tmp_path: Path) -> None:
    for method_name in (
        "prepare_prefill",
        "prepare_decode",
        "forward_decode_step",
        "forward_prefill_chunk",
        "registered_programs",
        "close",
    ):
        assert hasattr(PyPTOGdnCompositeExecutor, method_name)
        ref_sig = inspect.signature(getattr(PyPTOGdnSharedExecutor, method_name))
        comp_sig = inspect.signature(getattr(PyPTOGdnCompositeExecutor, method_name))
        for param_name, param in ref_sig.parameters.items():
            assert param_name in comp_sig.parameters, f"{method_name} missing {param_name}"
            assert comp_sig.parameters[param_name].kind == param.kind
    pref_sig = inspect.signature(PyPTOGdnCompositeExecutor.forward_prefill_chunk)
    assert "valid_t" in pref_sig.parameters
    assert pref_sig.parameters["valid_t"].default is None

    backend, worker = _make_mock_backend(tmp_path)
    ex1 = PyPTOGdnCompositeExecutor(backend, QWEN3_8_27B_FULL_CONFIG)
    assert ex1.decode_variant == "auto_jit"
    assert ex1.prefill_launch_count == 1
    assert ex1.decode_launch_count == 1
    ex1.prepare()
    regs1 = ex1.registered_programs()
    assert len(regs1) == 2
    loads_after_ex1 = worker.load_calls
    ex1.close()

    ex2 = PyPTOGdnCompositeExecutor(backend, QWEN3_8_27B_FULL_CONFIG)
    ex2.prepare()
    regs2 = ex2.registered_programs()
    assert set(regs1) == set(regs2)
    assert worker.load_calls == loads_after_ex1
    ex2.close()

    ex_base = PyPTOGdnCompositeExecutor(backend, QWEN3_8_27B_FULL_CONFIG, decode_variant="baseline_7launch")
    assert ex_base.decode_launch_count == 7
    ex_base.close()
    backend.close()


def test_gdn_composite_valid_t_validation(tmp_path: Path) -> None:
    backend, _ = _make_mock_backend(tmp_path)
    ex = PyPTOGdnCompositeExecutor(backend, QWEN3_8_27B_FULL_CONFIG)
    conv_h, rec_h = ex.alloc_layer_state(0)
    fake_w = alloc_resident_gdn_weights(
        backend,
        {
            "in_proj_qkv.weight": torch.zeros(
                (QWEN3_8_27B_GDN_CONFIG.qkv_width, QWEN3_8_27B_GDN_CONFIG.hidden_size),
                dtype=torch.bfloat16,
            ),
            "in_proj_z.weight": torch.zeros(
                (QWEN3_8_27B_GDN_CONFIG.value_width, QWEN3_8_27B_GDN_CONFIG.hidden_size),
                dtype=torch.bfloat16,
            ),
            "in_proj_a.weight": torch.zeros(
                (QWEN3_8_27B_GDN_CONFIG.linear_num_value_heads, QWEN3_8_27B_GDN_CONFIG.hidden_size),
                dtype=torch.bfloat16,
            ),
            "in_proj_b.weight": torch.zeros(
                (QWEN3_8_27B_GDN_CONFIG.linear_num_value_heads, QWEN3_8_27B_GDN_CONFIG.hidden_size),
                dtype=torch.bfloat16,
            ),
            "conv1d.weight": torch.zeros(
                (QWEN3_8_27B_GDN_CONFIG.qkv_width, 1, QWEN3_8_27B_GDN_CONFIG.linear_conv_kernel_dim),
                dtype=torch.bfloat16,
            ),
            "A_log": torch.zeros((QWEN3_8_27B_GDN_CONFIG.linear_num_value_heads,), dtype=torch.bfloat16),
            "dt_bias": torch.zeros((QWEN3_8_27B_GDN_CONFIG.linear_num_value_heads,), dtype=torch.bfloat16),
            "norm.weight": torch.zeros((QWEN3_8_27B_GDN_CONFIG.linear_value_head_dim,), dtype=torch.bfloat16),
            "out_proj.weight": torch.zeros(
                (QWEN3_8_27B_GDN_CONFIG.hidden_size, QWEN3_8_27B_GDN_CONFIG.value_width),
                dtype=torch.bfloat16,
            ),
        },
        QWEN3_8_27B_GDN_CONFIG,
    )
    x_small = torch.zeros((6, QWEN3_8_27B_GDN_CONFIG.hidden_size), dtype=torch.bfloat16)
    for bad_vt in (0, -1, 65, True):
        with pytest.raises(UnsupportedShapeError):
            ex.forward_prefill_chunk(
                x_small, fake_w, conv_state=conv_h, recurrent_state=rec_h, valid_t=bad_vt
            )
    with pytest.raises(UnsupportedShapeError):
        ex.forward_prefill_chunk(x_small, fake_w, conv_state=conv_h, recurrent_state=rec_h, valid_t=8)
    free_resident_gdn_weights(backend, fake_w)
    ex.close()
    backend.close()


def test_gdn_composite_cpu_compile_all_programs_standard_layouts(tmp_path: Path) -> None:
    cfg = QWEN3_8_27B_GDN_CONFIG
    backend, _ = _make_mock_backend(tmp_path)
    dec_samples = _decode_sample_args(cfg)
    pref_samples = _prefill_sample_args(cfg)

    programs = [
        ("decode_auto_jit", build_gdn_decode_auto_jit_program(cfg), dec_samples),
        ("decode_coarse_dag", build_gdn_decode_coarse_dag_program(cfg), dec_samples),
        ("decode_fine_manual_dag", build_gdn_decode_fine_manual_dag_program(cfg), dec_samples),
        ("prefill_chunk_64", build_gdn_prefill_chunk_composite_program(cfg, chunk_tokens=64), pref_samples),
    ]
    for name, fn, samples in programs:
        spec = ProgramSpec(
            program_id=f"cpu_ir_{name}",
            kernel_name=name,
            dtype="bf16",
            shape_bucket=(1, cfg.hidden_size),
        )
        compiled = backend.compile(
            spec, fn, samples, eager_assemble=False, runtime="tensormap_and_ringbuffer"
        )
        assert compiled.program_id == spec.program_id
    backend.close()


# ---------------------------------------------------------------------------
# Card-0 Ascend950 PR Real-Layer-0 NPU Verification Tests
# ---------------------------------------------------------------------------


@pytest.mark.npu
@pytest.mark.parametrize("variant", GDN_DECODE_VARIANT_NAMES)
def test_npu_gdn_decode_variants_1step_and_32step_real_layer0(
    tmp_path: Path, variant: str
) -> None:
    cfg = QWEN3_8_27B_GDN_CONFIG
    w_host = _load_layer0_weights()
    init_state = _make_seeded_state(seed=101)
    gen = torch.Generator(device="cpu").manual_seed(303)
    xs = (torch.randn((32, cfg.hidden_size), generator=gen, dtype=torch.bfloat16) * 0.25).contiguous()

    y1_ref, s1_ref = gdn_block_decode_step(xs[0:1], w_host, cfg, init_state)
    y32_ref, s32_ref = gdn_block_decode_rollout(xs, w_host, cfg, init_state)

    backend = _make_real_device_backend(tmp_path, runtime="tensormap_and_ringbuffer")
    ex = PyPTOGdnCompositeExecutor(backend, QWEN3_8_27B_FULL_CONFIG, decode_variant=variant)
    res_w = alloc_resident_gdn_weights(backend, w_host, cfg)
    try:
        ex.prepare_decode()
        dlopen_after_prepare = int(backend.stats().get("aicpu_dlopen_count", 0))
        conv_b, rec_b = ex.alloc_layer_state(0, initial_state=init_state)

        # 1-step decode verification
        out1, res1 = ex.forward_decode_step(
            xs[0:1], res_w, conv_state=conv_b, recurrent_state=rec_b, return_device_buffer=False
        )
        assert isinstance(out1, torch.Tensor)
        assert res1.metadata["host_launch_count"] == (7 if variant == "baseline_7launch" else 1)
        assert res1.metadata["inter_layer_h2d_bytes"] == 0
        assert res1.metadata["inter_layer_d2h_bytes"] == 0
        assert res1.metadata["aicpu_dlopen_count"] == dlopen_after_prepare

        m1 = eval_tensor_metrics(
            out1,
            y1_ref,
            rtol=FROZEN_P2_THRESHOLDS.rtol,
            atol=FROZEN_P2_THRESHOLDS.atol,
            max_rel_l2=FROZEN_P2_THRESHOLDS.decode_step_max_rel_l2,
            min_cos_sim=FROZEN_P2_THRESHOLDS.decode_step_min_cos,
            max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
        )
        assert m1["passed"], f"{variant} 1-step failed thresholds: {m1}"

        st1 = ex.get_layer_state(0)
        conv_m1 = eval_tensor_metrics(
            st1.conv_state, s1_ref.conv_state, max_rel_l2=1e-2, min_cos_sim=0.9995, max_mismatch_ratio=1.0
        )
        rec_m1 = eval_tensor_metrics(
            st1.recurrent_state,
            s1_ref.recurrent_state,
            max_rel_l2=2e-2,
            min_cos_sim=0.999,
            max_mismatch_ratio=1.0,
        )
        assert conv_m1["passed"], f"{variant} 1-step conv_state mismatch: {conv_m1}"
        assert rec_m1["passed"], f"{variant} 1-step rec_state mismatch: {rec_m1}"

        # Reset to identical initial non-zero state and run continuous 32-step decode
        backend.copy_h2d(conv_b, init_state.conv_state)
        backend.copy_h2d(rec_b, init_state.recurrent_state)

        step_outs: list[torch.Tensor] = []
        for t in range(32):
            yt, rt_res = ex.forward_decode_step(
                xs[t : t + 1], res_w, conv_state=conv_b, recurrent_state=rec_b, return_device_buffer=False
            )
            assert isinstance(yt, torch.Tensor)
            assert rt_res.metadata["aicpu_dlopen_count"] == dlopen_after_prepare
            step_outs.append(yt)
        out32 = torch.cat(step_outs, dim=0)

        m32 = eval_tensor_metrics(
            out32,
            y32_ref,
            rtol=FROZEN_P2_THRESHOLDS.rtol,
            atol=FROZEN_P2_THRESHOLDS.atol,
            max_rel_l2=FROZEN_P2_THRESHOLDS.multi_step_max_rel_l2,
            min_cos_sim=FROZEN_P2_THRESHOLDS.multi_step_min_cos,
            max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
        )
        assert m32["passed"], f"{variant} 32-step rollout failed thresholds: {m32}"

        st32 = ex.get_layer_state(0)
        conv_m32 = eval_tensor_metrics(
            st32.conv_state, s32_ref.conv_state, max_rel_l2=2e-2, min_cos_sim=0.999, max_mismatch_ratio=1.0
        )
        rec_m32 = eval_tensor_metrics(
            st32.recurrent_state,
            s32_ref.recurrent_state,
            max_rel_l2=3e-2,
            min_cos_sim=0.995,
            max_mismatch_ratio=1.0,
        )
        assert conv_m32["passed"], f"{variant} 32-step conv_state mismatch: {conv_m32}"
        assert rec_m32["passed"], f"{variant} 32-step rec_state mismatch: {rec_m32}"
    finally:
        free_resident_gdn_weights(backend, res_w)
        ex.close()
        backend.close()


@pytest.mark.npu
@pytest.mark.parametrize("valid_t", (1, 6, 17, 63, 64))
def test_npu_gdn_prefill_chunk_64_valid_t_contract_real_layer0(
    tmp_path: Path, valid_t: int
) -> None:
    cfg = QWEN3_8_27B_GDN_CONFIG
    w_host = _load_layer0_weights()
    init_state = _make_seeded_state(seed=404 + valid_t)
    gen = torch.Generator(device="cpu").manual_seed(505 + valid_t)
    x_valid = (torch.randn((valid_t, cfg.hidden_size), generator=gen, dtype=torch.bfloat16) * 0.2).contiguous()

    y_ref, state_ref = gdn_block_prefill(x_valid, w_host, cfg, init_state, chunk_size=64)

    backend = _make_real_device_backend(tmp_path, runtime="tensormap_and_ringbuffer")
    ex = PyPTOGdnCompositeExecutor(backend, QWEN3_8_27B_FULL_CONFIG, prefill_chunk_tokens=64)
    res_w = alloc_resident_gdn_weights(backend, w_host, cfg)
    try:
        ex.prepare_prefill()
        dlopen_after_prepare = int(backend.stats().get("aicpu_dlopen_count", 0))
        conv_b, rec_b = ex.alloc_layer_state(0, initial_state=init_state)

        # Feed padded [64, HS] device buffer with non-zero sentinel tokens in [valid_t:64)
        # to prove padded tokens never corrupt conv_state or recurrent_state.
        x_padded = torch.full((64, cfg.hidden_size), 3.5, dtype=torch.bfloat16)
        x_padded[:valid_t] = x_valid
        x_dev = backend.alloc_buffer(
            BufferSpec((64, cfg.hidden_size), "bf16", "io"), init_data=x_padded
        )
        out_dev, res = ex.forward_prefill_chunk(
            x_dev,
            res_w,
            conv_state=conv_b,
            recurrent_state=rec_b,
            valid_t=valid_t,
            return_device_buffer=True,
        )
        assert res.metadata["host_launch_count"] == 1
        assert res.metadata["valid_t"] == valid_t
        assert res.metadata["aicpu_dlopen_count"] == dlopen_after_prepare
        out_full = backend.copy_d2h(out_dev)
        out_actual = out_full[:valid_t].contiguous()
        backend.free_buffer(x_dev)

        m_out = eval_tensor_metrics(
            out_actual,
            y_ref,
            rtol=FROZEN_P2_THRESHOLDS.rtol,
            atol=FROZEN_P2_THRESHOLDS.atol,
            max_rel_l2=FROZEN_P2_THRESHOLDS.prefill_max_rel_l2,
            min_cos_sim=FROZEN_P2_THRESHOLDS.prefill_min_cos,
            max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
        )
        assert m_out["passed"], f"prefill valid_t={valid_t} output mismatch: {m_out}"

        st_act = ex.get_layer_state(0)
        m_conv = eval_tensor_metrics(
            st_act.conv_state, state_ref.conv_state, max_rel_l2=1e-2, min_cos_sim=0.9995, max_mismatch_ratio=1.0
        )
        m_rec = eval_tensor_metrics(
            st_act.recurrent_state,
            state_ref.recurrent_state,
            max_rel_l2=2e-2,
            min_cos_sim=0.998,
            max_mismatch_ratio=1.0,
        )
        assert m_conv["passed"], f"prefill valid_t={valid_t} conv_state mismatch: {m_conv}"
        assert m_rec["passed"], f"prefill valid_t={valid_t} rec_state mismatch: {m_rec}"
    finally:
        free_resident_gdn_weights(backend, res_w)
        ex.close()
        backend.close()


@pytest.mark.npu
def test_npu_gdn_composite_prefill_to_decode_continuity_real_layer0(tmp_path: Path) -> None:
    """Verify multi-chunk prefill (T=70: 64 + valid_t=6) + 4 decode steps matches golden."""
    cfg = QWEN3_8_27B_GDN_CONFIG
    w_host = _load_layer0_weights()
    init_state = _make_seeded_state(seed=777)
    gen = torch.Generator(device="cpu").manual_seed(888)
    x_pref = (torch.randn((70, cfg.hidden_size), generator=gen, dtype=torch.bfloat16) * 0.2).contiguous()
    x_dec = (torch.randn((4, cfg.hidden_size), generator=gen, dtype=torch.bfloat16) * 0.2).contiguous()

    y_pref_ref, state_after_pref = gdn_block_prefill(x_pref, w_host, cfg, init_state, chunk_size=64)
    y_dec_ref, state_after_dec = gdn_block_decode_rollout(x_dec, w_host, cfg, state_after_pref)

    backend = _make_real_device_backend(tmp_path, runtime="tensormap_and_ringbuffer")
    ex = PyPTOGdnCompositeExecutor(backend, QWEN3_8_27B_FULL_CONFIG, prefill_chunk_tokens=64)
    res_w = alloc_resident_gdn_weights(backend, w_host, cfg)
    try:
        ex.prepare()
        conv_b, rec_b = ex.alloc_layer_state(0, initial_state=init_state)

        y_pref_act, pref_res = ex.prefill_layer(
            0, x_pref, res_w, conv_state=conv_b, recurrent_state=rec_b
        )
        assert isinstance(y_pref_act, torch.Tensor)
        assert pref_res.metadata["chunk_count"] == 2
        assert pref_res.metadata["host_launch_count"] == 2

        m_pref = eval_tensor_metrics(
            y_pref_act,
            y_pref_ref,
            rtol=FROZEN_P2_THRESHOLDS.rtol,
            atol=FROZEN_P2_THRESHOLDS.atol,
            max_rel_l2=FROZEN_P2_THRESHOLDS.prefill_max_rel_l2,
            min_cos_sim=FROZEN_P2_THRESHOLDS.prefill_min_cos,
            max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
        )
        assert m_pref["passed"], f"multi-chunk prefill mismatch: {m_pref}"

        dec_steps: list[torch.Tensor] = []
        for t in range(4):
            yt, _ = ex.forward_decode_step(
                x_dec[t : t + 1], res_w, conv_state=conv_b, recurrent_state=rec_b
            )
            assert isinstance(yt, torch.Tensor)
            dec_steps.append(yt)
        y_dec_act = torch.cat(dec_steps, dim=0)

        m_dec = eval_tensor_metrics(
            y_dec_act,
            y_dec_ref,
            rtol=FROZEN_P2_THRESHOLDS.rtol,
            atol=FROZEN_P2_THRESHOLDS.atol,
            max_rel_l2=FROZEN_P2_THRESHOLDS.multi_step_max_rel_l2,
            min_cos_sim=FROZEN_P2_THRESHOLDS.multi_step_min_cos,
            max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
        )
        assert m_dec["passed"], f"prefill->decode continuity mismatch: {m_dec}"

        st_end = ex.get_layer_state(0)
        m_rec_end = eval_tensor_metrics(
            st_end.recurrent_state,
            state_after_dec.recurrent_state,
            max_rel_l2=3e-2,
            min_cos_sim=0.995,
            max_mismatch_ratio=1.0,
        )
        assert m_rec_end["passed"], f"end recurrent_state mismatch: {m_rec_end}"
    finally:
        free_resident_gdn_weights(backend, res_w)
        ex.close()
        backend.close()
