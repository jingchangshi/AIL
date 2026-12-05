"""CPU contract and Ascend950 (A5) real-device tests for PERF-R3 Resident Tail Prefill."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import (
    free_resident_layer_weights,
    load_p2_layer_slice_weights,
)
from ail.backends.pypto.decoder_layer import (
    DEFAULT_DECODER_CHUNK_TOKENS,
    PyPTODecoderLayerRunner,
    alloc_decoder_layer_weights,
)
from ail.backends.pypto.gdn_prefill import (
    PyPTOGdnPrefill,
    build_conv_norm_gate_program,
)
from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.backends.pypto.tail_prefill import (
    forward_layers_resident_tail,
    plan_tail_prefill_chunks,
    prefill_tokens_resident_tail,
    prepare_tail_prefill_runner,
    run_attn_mixer_tail_chunk,
    run_gdn_mixer_tail_chunk,
)
from ail.backends.pypto.token_io import (
    PyPTOTokenIO,
    make_embed_tokens_kernel,
)
from ail.contracts.backend import BackendTarget, BufferSpec
from ail.contracts.errors import BackendError, UnsupportedShapeError
from ail.models.qwen3_8_gdn import (
    QWEN3_8_27B_GDN_CONFIG,
    delta_rule_prefill_chunked,
    load_gdn_layer_weights,
    qk_norm_and_gates,
    short_conv_prefill,
)
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    QWEN3_8_27B_FULL_CONFIG,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_logits_metrics,
    eval_tensor_metrics,
    full_attn_prefill,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
)
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
    make_synthetic_model_weights,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.weights import QWEN3_8_27B_BF16_REVISION
from runners.config import load_runtime_config
from tests.p1._path_utils import resolve_weights_dir
from ail.backends.pypto.qwen3_8_runner import PyPTOQwen38Runner, _alloc_model_weights_from_host
from tests.p2.test_p2_perf_r1_cpu import _attach_cid_cache_worker
from tests.p2.test_qwen3_8_full_a5 import (
    _make_a5_test_cfg,
    _make_cpu_full_contract_backend,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

MANDATORY_TAIL_LENGTHS: tuple[int, ...] = (
    1,
    17,
    19,
    63,
    64,
    65,
    127,
    128,
    129,
    130,
    134,
    255,
    256,
    257,
)
EXTENDED_TAIL_LENGTHS: tuple[int, ...] = (*MANDATORY_TAIL_LENGTHS, 512)

_REQUIRED_OPTION_B_FILES: tuple[str, ...] = (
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


def _require_option_b_weights_dir() -> Path:
    wdir = resolve_weights_dir(REPO_ROOT)
    if wdir is None:
        pytest.skip("P2 Option B real Layer 0-3 weights directory not found")
    missing = [name for name in _REQUIRED_OPTION_B_FILES if not (wdir / name).is_file()]
    if missing:
        pytest.skip(f"P2 Option B weights incomplete in {wdir}: missing {missing[:4]}")
    return wdir


def _resolve_evidence_dir(tmp_path: Path | None = None) -> Path:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    base = cfg.evidence_dir
    if base is None:
        env_dir = os.environ.get("AIL_NPU_EVIDENCE_DIR", "").strip() or os.environ.get(
            "AIL_EVIDENCE_DIR", ""
        ).strip()
        if env_dir:
            base = Path(env_dir)
    if base is None:
        base = tmp_path if tmp_path is not None else (REPO_ROOT / ".ail_evidence_tmp")
    out = base / "p2_perf_r3_tail"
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


def _randn_bf16(shape: tuple[int, ...], *, seed: int, std: float = 0.25) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)


def _assert_metrics(
    actual: torch.Tensor,
    golden: torch.Tensor,
    *,
    mode: str,
    label: str,
) -> dict[str, object]:
    t = FROZEN_P2_THRESHOLDS
    if mode == "prefill":
        max_rel_l2 = t.prefill_max_rel_l2
        min_cos = t.prefill_min_cos
    elif mode == "core_prefill":
        max_rel_l2 = t.prefill_max_rel_l2
        min_cos = t.core_prefill_min_cos
    elif mode == "decode":
        max_rel_l2 = t.decode_step_max_rel_l2
        min_cos = t.decode_step_min_cos
    elif mode == "multi_step":
        max_rel_l2 = t.multi_step_max_rel_l2
        min_cos = t.multi_step_min_cos
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    m = eval_tensor_metrics(
        actual,
        golden,
        rtol=t.rtol,
        atol=t.atol,
        max_rel_l2=max_rel_l2,
        min_cos_sim=min_cos,
        max_mismatch_ratio=t.real_bf16_max_mismatch_ratio,
    )
    assert m["nan_inf_count"] == 0, f"{label}: NaN/Inf detected: {m}"
    assert m["passed"] is True, f"{label} ({mode}) failed FROZEN_P2_THRESHOLDS: {m}"
    return dict(m)


# ---------------------------------------------------------------------------
# CPU Contract, Planner & Hygiene Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_r3_code_hygiene_ast_and_no_personal_paths() -> None:
    personal_home_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+")
    type_ignore_tok = "type:" + " ignore"
    forbidden_ail_imports = {"experiments", "runners", "agent_gates", "AgentGates"}

    for rel in (
        "ail/backends/pypto/gdn_prefill.py",
        "ail/backends/pypto/token_io.py",
        "ail/backends/pypto/tail_prefill.py",
        "tests/p2/test_p2_perf_tail_prefill.py",
    ):
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        assert type_ignore_tok not in src, f"Forbidden {type_ignore_tok} in {rel}"
        assert not personal_home_re.search(src), f"Forbidden personal home path in {rel}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                imported = {a.name for a in node.names}
                assert "Any" not in imported, f"Forbidden typing.Any in {rel}"
                assert "cast" not in imported, f"Forbidden typing.cast in {rel}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast", f"Forbidden cast() in {rel}"
            if rel.startswith("ail/"):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_ail_imports
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden_ail_imports


@pytest.mark.cpu
def test_r3_plan_tail_prefill_chunks_all_lengths() -> None:
    for bad_t in (0, -5, True):
        with pytest.raises(UnsupportedShapeError):
            plan_tail_prefill_chunks(bad_t)

    for seq_len in EXTENDED_TAIL_LENGTHS:
        plan = plan_tail_prefill_chunks(seq_len, physical_capacity=DEFAULT_DECODER_CHUNK_TOKENS)
        assert plan.seq_len == seq_len
        assert plan.physical_capacity == 64
        assert plan.tail_decode_steps == 0
        expected_chunks = (seq_len + 63) // 64
        assert plan.num_chunks == expected_chunks
        assert sum(c.valid_t for c in plan.chunks) == seq_len
        for idx, chunk in enumerate(plan.chunks):
            assert chunk.chunk_index == idx
            assert chunk.offset == idx * 64
            assert 1 <= chunk.valid_t <= 64
            assert chunk.physical_capacity == 64
            assert chunk.is_last == (idx == expected_chunks - 1)


@pytest.mark.cpu
def test_r3_pypto_dynamic_valid_t_kernels_compile_cpu(tmp_path: Path) -> None:
    if importlib.util.find_spec("pypto") is None:
        pytest.skip("pypto package not installed")
    from pypto.backend import BackendType
    from pypto.runtime import ExecutionMode, RunConfig

    rc = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=0,
        save_kernels=False,
        save_kernels_dir=str(tmp_path / "compile"),
    )

    cfg = QWEN3_8_27B_GDN_CONFIG
    h, hg = cfg.linear_num_value_heads, cfg.linear_num_key_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    k_conv = cfg.linear_conv_kernel_dim
    fn_conv = build_conv_norm_gate_program(cfg, 64, dynamic_valid_t=True)
    c_conv = fn_conv.compile(
        torch.empty((64, cfg.qkv_width), dtype=torch.bfloat16),
        torch.empty((64, h), dtype=torch.bfloat16),
        torch.empty((64, h), dtype=torch.bfloat16),
        torch.empty((cfg.qkv_width, 1, k_conv), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        torch.empty((k_conv - 1, cfg.qkv_width), dtype=torch.float32),
        torch.empty((128, hg, dk), dtype=torch.float16),
        torch.empty((128, hg, dk), dtype=torch.float16),
        torch.empty((128, h, dv), dtype=torch.float16),
        torch.empty((h, 128), dtype=torch.float32),
        torch.empty((128, h), dtype=torch.float32),
        17,
        config=rc,
    )
    assert c_conv is not None

    fn_emb = make_embed_tokens_kernel(1003, 256, dynamic_valid_t=True)
    c_emb = fn_emb.compile(
        torch.empty((64,), dtype=torch.int32),
        torch.empty((1003, 256), dtype=torch.bfloat16),
        17,
        torch.empty((64, 256), dtype=torch.bfloat16),
        config=rc,
    )
    assert c_emb is not None


def _make_cpu_tail_contract_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PyPTOBackend:
    backend = _make_cpu_full_contract_backend(monkeypatch, tmp_path)
    orig_compile = backend.compile

    def _compile_with_vt_embed(
        spec: object,
        callable_fn: object,
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> object:
        handle = orig_compile(spec, callable_fn, sample_args, **kwargs)
        rec = backend._programs[handle.program_id]
        if getattr(spec, "program_id", "").startswith("p2_vt_embed_tokens"):
            for i in (0, 3):
                p = rec.param_infos[i]
                p.shape = (-1, *p.shape[1:])
        return handle

    monkeypatch.setattr(backend, "compile", _compile_with_vt_embed)
    return backend


@pytest.mark.cpu
def test_r3_valid_t_guards_and_zero_cid_growth_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_a5_test_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=20261230)
    backend = _make_cpu_tail_contract_backend(monkeypatch, tmp_path / "bk_r3")
    cid_cache = _attach_cid_cache_worker(backend)
    dec_runner = PyPTODecoderLayerRunner(backend, cfg, prefill_chunk_tokens=64, max_seq=320)
    tok_io = PyPTOTokenIO(backend, cfg, out_dtype="bf16", lm_head_batch_tokens=16)
    res_weights = _alloc_model_weights_from_host(backend, model_w, cfg)

    try:
        prepare_tail_prefill_runner(
            dec_runner,
            max_seq=320,
            token_io=tok_io,
            include_batched_lm_head=True,
        )
        cids_after_prepare = len(cid_cache)
        active_after_prepare = backend.callable_resource_status()["active_registered_handles"]
        dlopen_after_prepare = int(backend.stats()["aicpu_dlopen_count"])
        assert cids_after_prepare < MAX_REGISTERED_CALLABLE_IDS
        assert active_after_prepare == cids_after_prepare

        # Validate guards on GdnPrefill, PyPTOGdnCompositeExecutor & TokenIO
        gdn_core = PyPTOGdnPrefill(backend, cfg.gdn_config)
        gdn_w = res_weights.layers[0].linear_attn
        assert isinstance(res_weights.layers[0].linear_attn, type(gdn_w))
        g_cfg = cfg.gdn_config
        qkv_b = backend.alloc_buffer(BufferSpec((64, g_cfg.qkv_width), "bf16", "io", zero_init=True))
        a_b = backend.alloc_buffer(BufferSpec((64, g_cfg.linear_num_value_heads), "bf16", "io", zero_init=True))
        b_b = backend.alloc_buffer(BufferSpec((64, g_cfg.linear_num_value_heads), "bf16", "io", zero_init=True))
        cs_b = backend.alloc_buffer(BufferSpec((g_cfg.conv_state_rows, g_cfg.qkv_width), "fp32", "state", zero_init=True))
        rs_b = backend.alloc_buffer(
            BufferSpec(
                (g_cfg.linear_num_value_heads, g_cfg.linear_key_head_dim, g_cfg.linear_value_head_dim),
                "fp32",
                "state",
                zero_init=True,
            )
        )
        o_b = backend.alloc_buffer(BufferSpec((64, g_cfg.value_width), "bf16", "io", zero_init=True))
        ids_64 = backend.alloc_buffer(BufferSpec((64,), "int32", "io", zero_init=True))
        hid_64 = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))

        try:
            for bad_vt in (0, -1, 65, True):
                with pytest.raises(UnsupportedShapeError):
                    gdn_core.run_prefill_core(
                        qkv_raw=qkv_b,
                        a_proj=a_b,
                        b_proj=b_b,
                        conv1d_weight=gdn_w.conv1d_weight,
                        a_log=gdn_w.a_log,
                        dt_bias=gdn_w.dt_bias,
                        conv_state=cs_b,
                        recurrent_state=rs_b,
                        out_o=o_b,
                        seq_len=64,
                        valid_t=bad_vt,
                    )
                with pytest.raises(UnsupportedShapeError):
                    tok_io.embed_tokens(ids_64, res_weights.embed_tokens, valid_t=bad_vt)
                with pytest.raises(UnsupportedShapeError):
                    tok_io.lm_head(hid_64, res_weights.lm_head, valid_t=bad_vt)

            with pytest.raises(UnsupportedShapeError):
                tok_io.lm_head(hid_64, res_weights.lm_head, valid_t=17, row_idx=17)
            with pytest.raises(UnsupportedShapeError):
                tok_io.lm_head(hid_64, res_weights.lm_head, valid_t=17, row_idx=0, all_tokens=True)

            # Verify valid_t=17 embed_tokens & lm_head with out/all_tokens on [64, ...]
            emb_17, _ = tok_io.embed_tokens(ids_64, res_weights.embed_tokens, valid_t=17)
            assert isinstance(emb_17, torch.Tensor) and tuple(emb_17.shape) == (17, cfg.hidden_size)
            logits_17_last, _ = tok_io.lm_head(hid_64, res_weights.lm_head, valid_t=17)
            assert isinstance(logits_17_last, torch.Tensor) and tuple(logits_17_last.shape) == (1, cfg.vocab_size)
            logits_17_all, _ = tok_io.lm_head(hid_64, res_weights.lm_head, valid_t=17, all_tokens=True)
            assert isinstance(logits_17_all, torch.Tensor) and tuple(logits_17_all.shape) == (17, cfg.vocab_size)
        finally:
            for buf in (qkv_b, a_b, b_b, cs_b, rs_b, o_b, ids_64, hid_64):
                backend.free_buffer(buf)

        # Sweep all 14 mandatory lengths through prefill_tokens_resident_tail
        state = dec_runner.alloc_model_state(cfg.layer_types, max_seq=320)
        try:
            for seq_len in MANDATORY_TAIL_LENGTHS:
                dec_runner.reset_model_state(state)
                prompt = [i % cfg.vocab_size for i in range(seq_len)]
                logits_last, cap_none, res_last = prefill_tokens_resident_tail(
                    dec_runner,
                    tok_io,
                    res_weights,
                    state,
                    prompt,
                    return_all_logits=False,
                    capture_layer_outputs=False,
                )
                assert cap_none is None
                assert tuple(logits_last.shape) == (1, cfg.vocab_size)
                assert state.seq_pos == seq_len
                assert res_last.metadata["tail_decode_steps"] == 0
                assert res_last.metadata["inter_layer_h2d_bytes"] == 0
                assert res_last.metadata["inter_layer_d2h_bytes"] == 0
                assert res_last.metadata["num_chunks"] == (seq_len + 63) // 64
                assert len(cid_cache) == cids_after_prepare
                assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_after_prepare

                # Also verify return_all_logits=True returns exact (seq_len, vocab_size)
                dec_runner.reset_model_state(state)
                logits_all, cap_layers, res_all = prefill_tokens_resident_tail(
                    dec_runner,
                    tok_io,
                    res_weights,
                    state,
                    prompt,
                    return_all_logits=True,
                    capture_layer_outputs=True,
                )
                assert tuple(logits_all.shape) == (seq_len, cfg.vocab_size)
                assert cap_layers is not None
                assert all(tuple(t.shape) == (seq_len, cfg.hidden_size) for t in cap_layers.values())
                assert res_all.metadata["tail_decode_steps"] == 0
                assert res_all.metadata["inter_layer_h2d_bytes"] == 0
                assert res_all.metadata["inter_layer_d2h_bytes"] == 0
                assert len(cid_cache) == cids_after_prepare

            # Capacity overflow guard before running any layer
            dec_runner.reset_model_state(state)
            state.seq_pos = 300
            x_64 = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))
            try:
                runs_before = backend.run_count
                with pytest.raises(UnsupportedShapeError, match="capacity overflow"):
                    forward_layers_resident_tail(
                        dec_runner,
                        x_64,
                        res_weights.layers,
                        state,
                        valid_tokens=21,
                        physical_capacity=64,
                    )
                assert backend.run_count == runs_before
                assert state.is_valid is False
                with pytest.raises(BackendError, match="invalidated"):
                    forward_layers_resident_tail(
                        dec_runner,
                        x_64,
                        res_weights.layers,
                        state,
                        valid_tokens=1,
                        physical_capacity=64,
                    )
            finally:
                backend.free_buffer(x_64)
        finally:
            dec_runner.free_model_state(state)
    finally:
        for h in res_weights.all_handles():
            if h.is_valid:
                backend.free_buffer(h)
        tok_io.close()
        dec_runner.close()
        backend.close()


@pytest.mark.cpu
def test_r4_qwen38_runner_and_decoder_layers_tail_prefill_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_a5_test_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=20261231)
    backend = _make_cpu_tail_contract_backend(monkeypatch, tmp_path / "bk_r4_cpu")
    cid_cache = _attach_cid_cache_worker(backend)
    runner = PyPTOQwen38Runner(backend, cfg, max_seq=320)
    try:
        runner.prepare()
        cids_prepare = len(cid_cache)
        dlopen_prepare = int(backend.stats()["aicpu_dlopen_count"])
        assert cids_prepare == 10
        assert cids_prepare < MAX_REGISTERED_CALLABLE_IDS
        assert runner.registered_callable_count() == 10
        runner.load_weights(model_w)

        # Verify PyPTOQwen38Runner.prefill() across all 14 mandatory lengths with tail_decode_steps == 0
        for seq_len in MANDATORY_TAIL_LENGTHS:
            runner.reset()
            prompt = [i % cfg.vocab_size for i in range(seq_len)]
            logits = runner.prefill(prompt)
            assert isinstance(logits, torch.Tensor)
            assert tuple(logits.shape) == (1, cfg.vocab_size)
            assert runner.default_state is not None
            assert runner.default_state.seq_pos == seq_len
            res = runner.last_execution_result
            assert res is not None
            assert res.metadata["tail_decode_steps"] == 0
            assert res.metadata["num_chunks"] == (seq_len + 63) // 64
            assert res.metadata["inter_layer_h2d_bytes"] == 0
            assert res.metadata["inter_layer_d2h_bytes"] == 0
            assert len(cid_cache) == cids_prepare
            assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_prepare
            summary = runner.profile_summary()
            assert summary["tail_decode_steps"] == 0
            assert summary["last_prefill_num_chunks"] == (seq_len + 63) // 64

        # Verify return_all_logits=True & capture_layer_outputs=True across non-aligned T=17 and T=134
        for seq_len in (17, 134):
            runner.reset()
            prompt = [i % cfg.vocab_size for i in range(seq_len)]
            all_logits, captured = runner.prefill(
                prompt, return_all_logits=True, capture_layer_outputs=True
            )
            assert tuple(all_logits.shape) == (seq_len, cfg.vocab_size)
            assert len(captured) == 4
            assert all(tuple(t.shape) == (seq_len, cfg.hidden_size) for t in captured.values())
            assert runner.last_execution_result is not None
            assert runner.last_execution_result.metadata["tail_decode_steps"] == 0
            assert len(cid_cache) == 11  # +1 for lm_head_batch
            assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_prepare + 1

        # Verify PyPTODecoderLayerRunner.prefill_layers() directly uses tail prefill (tail_decode_steps == 0)
        dr = runner._decoder_runner
        assert runner.weights is not None
        st = dr.alloc_model_state(cfg.layer_types, max_seq=320)
        try:
            for t_len in (17, 134):
                dr.reset_model_state(st)
                x_host = torch.zeros((t_len, cfg.hidden_size), dtype=torch.bfloat16)
                out_h, res_l = dr.prefill_layers(x_host, runner.weights.layers, st)
                assert tuple(out_h.shape) == (t_len, cfg.hidden_size)
                assert st.seq_pos == t_len
                assert res_l.metadata["tail_decode_steps"] == 0
                assert res_l.metadata["num_chunks"] == (t_len + 63) // 64
                assert res_l.metadata["inter_layer_h2d_bytes"] == 0
                assert res_l.metadata["inter_layer_d2h_bytes"] == 0
        finally:
            dr.free_model_state(st)
    finally:
        runner.close()
        backend.close()


# ---------------------------------------------------------------------------
# Ascend950 PR Real-Device Verification (Exclusive Card 2 via AgentGates)
# ---------------------------------------------------------------------------


@pytest.mark.npu
@pytest.mark.requires_p2_weights
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_r3_real_layer0_gdn_all_14_lengths_plus_512(tmp_path: Path) -> None:
    """Verify Real Layer 0 GDN dynamic valid_t across all 14 lengths + 512 with sentinel padding."""
    weights_dir = _require_option_b_weights_dir()
    cfg = QWEN3_8_27B_FULL_CONFIG
    g_cfg = cfg.gdn_config
    w_host = load_gdn_layer_weights(weights_dir / "linear_attn_layer0.pt", g_cfg, strict_bf16=True)

    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTODecoderLayerRunner(
        backend, cfg, prefill_chunk_tokens=64, max_seq=512, use_layer_composite=False
    )
    lengths_report: dict[str, object] = {}
    report: dict[str, object] = {"lengths": lengths_report}

    try:
        prepare_tail_prefill_runner(runner, max_seq=512)
        gdn_exec = runner.gdn_executor
        status_base = backend.callable_resource_status()
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        report["cids_base"] = status_base
        report["dlopen_base"] = dlopen_base

        res_w = gdn_exec._resolve_weights(w_host)[0]
        h, hg = g_cfg.linear_num_value_heads, g_cfg.linear_num_key_heads
        dk, dv = g_cfg.linear_key_head_dim, g_cfg.linear_value_head_dim

        x_buf = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))
        out_buf = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))
        cs_buf = backend.alloc_buffer(
            BufferSpec((g_cfg.conv_state_rows, g_cfg.qkv_width), "fp32", "state", zero_init=True)
        )
        rs_buf = backend.alloc_buffer(BufferSpec((h, dk, dv), "fp32", "state", zero_init=True))

        try:
            for seq_len in EXTENDED_TAIL_LENGTHS:
                x_full = _randn_bf16((seq_len, cfg.hidden_size), seed=8100 + seq_len, std=0.25)
                use_nonzero_init = seq_len in (1, 17, 19, 63, 64, 65, 134, 257, 512)
                if use_nonzero_init:
                    gen = torch.Generator(device="cpu").manual_seed(9100 + seq_len)
                    init_conv = (torch.randn((g_cfg.conv_state_rows, g_cfg.qkv_width), generator=gen) * 0.1).to(
                        torch.float32
                    )
                    init_rec = (torch.randn((h, dk, dv), generator=gen) * 0.02).to(torch.float32)
                else:
                    init_conv = torch.zeros((g_cfg.conv_state_rows, g_cfg.qkv_width), dtype=torch.float32)
                    init_rec = torch.zeros((h, dk, dv), dtype=torch.float32)

                # CPU Golden over exact valid tokens
                qkv_g = (x_full.float() @ w_host.in_proj_qkv.float().t()).to(torch.bfloat16)
                z_g = (x_full.float() @ w_host.in_proj_z.float().t()).to(torch.bfloat16)
                a_g = (x_full.float() @ w_host.in_proj_a.float().t()).to(torch.bfloat16)
                b_g = (x_full.float() @ w_host.in_proj_b.float().t()).to(torch.bfloat16)
                qkv_conv, gold_conv = short_conv_prefill(
                    qkv_g, w_host.conv1d_weight, initial_conv_state=init_conv, compute_dtype=torch.float64
                )
                q_r, k_r, v_r = torch.split(
                    qkv_conv, [g_cfg.key_width, g_cfg.key_width, g_cfg.value_width], dim=-1
                )
                q_n, k_n, beta_g, g_g = qk_norm_and_gates(
                    q_r.reshape(seq_len, hg, dk),
                    k_r.reshape(seq_len, hg, dk),
                    a_g,
                    b_g,
                    w_host.a_log,
                    w_host.dt_bias,
                    eps=g_cfg.rms_norm_eps,
                    compute_dtype=torch.float64,
                )
                o_g, gold_rec = delta_rule_prefill_chunked(
                    q_n,
                    k_n,
                    v_r.reshape(seq_len, h, dv),
                    beta_g,
                    g_g,
                    chunk_size=g_cfg.chunk_size,
                    initial_state=init_rec,
                    compute_dtype=torch.float64,
                )
                o_g_f = o_g.reshape(seq_len, h, dv)
                z_g_f = z_g.reshape(seq_len, h, dv).float()
                o_rms = o_g_f * torch.rsqrt(
                    (o_g_f * o_g_f).mean(dim=-1, keepdim=True) + g_cfg.rms_norm_eps
                )
                y_g = (o_rms * w_host.norm_weight.float() * F.silu(z_g_f)).reshape(
                    seq_len, g_cfg.value_width
                )
                gold_out = (y_g.to(torch.bfloat16).float() @ w_host.out_proj.float().t()).to(
                    torch.bfloat16
                )

                backend.copy_h2d(cs_buf, init_conv)
                backend.copy_h2d(rs_buf, init_rec)

                plan = plan_tail_prefill_chunks(seq_len, physical_capacity=64)
                assert plan.tail_decode_steps == 0
                out_chunks: list[torch.Tensor] = []
                for chunk in plan.chunks:
                    # Fill padded tail rows [valid_t:64] with non-zero sentinel noise to prove zero leakage
                    x_stage = torch.full((64, cfg.hidden_size), -17.5, dtype=torch.bfloat16)
                    x_stage[: chunk.valid_t].copy_(x_full[chunk.offset : chunk.offset + chunk.valid_t])
                    backend.copy_h2d(x_buf, x_stage)
                    res_buf, res = run_gdn_mixer_tail_chunk(
                        gdn_exec,
                        x_buf,
                        res_w,
                        conv_state=cs_buf,
                        recurrent_state=rs_buf,
                        valid_t=chunk.valid_t,
                        physical_capacity=64,
                        out_buf=out_buf,
                    )
                    assert res.copy_bytes_h2d == 0 and res.copy_bytes_d2h == 0
                    out_h = backend.copy_d2h(res_buf)
                    assert isinstance(out_h, torch.Tensor)
                    out_chunks.append(out_h[: chunk.valid_t].clone())

                act_out = torch.cat(out_chunks, dim=0)
                act_conv = backend.copy_d2h(cs_buf)
                act_rec = backend.copy_d2h(rs_buf)
                assert isinstance(act_conv, torch.Tensor) and isinstance(act_rec, torch.Tensor)

                m_out = _assert_metrics(act_out, gold_out, mode="prefill", label=f"Real_L0_GDN_tail_T{seq_len}_out")
                m_conv = _assert_metrics(act_conv, gold_conv.to(torch.float32), mode="multi_step", label=f"Real_L0_GDN_tail_T{seq_len}_conv")
                m_rec = _assert_metrics(act_rec, gold_rec.to(torch.float32), mode="multi_step", label=f"Real_L0_GDN_tail_T{seq_len}_rec")
                lengths_report[str(seq_len)] = {
                    "chunks": plan.num_chunks,
                    "nonzero_init": use_nonzero_init,
                    "out": m_out,
                    "conv_state": m_conv,
                    "recurrent_state": m_rec,
                }

                assert backend.callable_resource_status()["worker_occupied_cids"] == status_base["worker_occupied_cids"]
                assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        finally:
            for buf in (x_buf, out_buf, cs_buf, rs_buf):
                if buf.is_valid:
                    backend.free_buffer(buf)
            for h_w in res_w.all_handles():
                if h_w.is_valid:
                    backend.free_buffer(h_w)
    finally:
        runner.close()
        backend.close()
        (ev_dir / "real_l0_gdn_tail_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


@pytest.mark.npu
@pytest.mark.requires_p2_weights
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_r3_real_layer3_attn_all_14_lengths_plus_512(tmp_path: Path) -> None:
    """Verify Real Layer 3 Full Attention dynamic valid_t across all 14 lengths + 512 + nonzero KV."""
    weights_dir = _require_option_b_weights_dir()
    cfg = QWEN3_8_27B_FULL_CONFIG
    loaded = load_p2_layer_slice_weights(
        weights_dir,
        layer_indices=(3,),
        cfg=cfg,
        expected_revision=QWEN3_8_27B_BF16_REVISION,
        verify_cached_sha256=True,
    )
    layer3_w = loaded[3]
    assert isinstance(layer3_w, AttnDecoderLayerWeights)

    max_seq = 512
    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTODecoderLayerRunner(
        backend, cfg, prefill_chunk_tokens=64, max_seq=max_seq, use_layer_composite=False
    )
    report: dict[str, object] = {"lengths": {}, "nonzero_kv_append": {}}

    try:
        prepare_tail_prefill_runner(runner, max_seq=max_seq)
        attn_runner = runner._ensure_attn_runner(need_prefill=True, need_decode=False)
        res_l3 = alloc_decoder_layer_weights(backend, layer3_w, cfg)
        assert hasattr(res_l3, "self_attn")
        attn_w = res_l3.self_attn

        status_base = backend.callable_resource_status()
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])

        kv_shape = (max_seq, cfg.num_key_value_heads, cfg.head_dim)
        k_buf = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
        v_buf = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
        x_buf = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))
        out_buf = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))

        try:
            for seq_len in EXTENDED_TAIL_LENGTHS:
                backend.reset_buffer(k_buf, 0.0)
                backend.reset_buffer(v_buf, 0.0)
                kc_gold = torch.zeros(kv_shape, dtype=torch.bfloat16)
                vc_gold = torch.zeros(kv_shape, dtype=torch.bfloat16)

                x_full = _randn_bf16((seq_len, cfg.hidden_size), seed=8200 + seq_len, std=0.25)
                gold_out, kc_gold, vc_gold = full_attn_prefill(
                    x_full, layer3_w.self_attn, cfg, kc_gold, vc_gold, seq_pos=0, compute_dtype=torch.float32
                )

                plan = plan_tail_prefill_chunks(seq_len, physical_capacity=64)
                out_chunks: list[torch.Tensor] = []
                for chunk in plan.chunks:
                    x_stage = torch.full((64, cfg.hidden_size), -13.25, dtype=torch.bfloat16)
                    x_stage[: chunk.valid_t].copy_(x_full[chunk.offset : chunk.offset + chunk.valid_t])
                    backend.copy_h2d(x_buf, x_stage)
                    res_buf, res = run_attn_mixer_tail_chunk(
                        attn_runner,
                        x_buf,
                        attn_w,
                        k_cache=k_buf,
                        v_cache=v_buf,
                        seq_pos=chunk.offset,
                        valid_t=chunk.valid_t,
                        physical_capacity=64,
                        out_buf=out_buf,
                    )
                    assert res.copy_bytes_h2d == 0 and res.copy_bytes_d2h == 0
                    out_h = backend.copy_d2h(res_buf)
                    assert isinstance(out_h, torch.Tensor)
                    out_chunks.append(out_h[: chunk.valid_t].clone())

                act_out = torch.cat(out_chunks, dim=0)
                k_act = backend.copy_d2h(k_buf)
                v_act = backend.copy_d2h(v_buf)
                assert isinstance(k_act, torch.Tensor) and isinstance(v_act, torch.Tensor)
                assert int(torch.count_nonzero(k_act[seq_len:]).item()) == 0
                assert int(torch.count_nonzero(v_act[seq_len:]).item()) == 0

                m_out = _assert_metrics(act_out, gold_out, mode="prefill", label=f"Real_L3_Attn_tail_T{seq_len}_out")
                m_k = _assert_metrics(k_act[:seq_len], kc_gold[:seq_len], mode="multi_step", label=f"Real_L3_Attn_tail_T{seq_len}_k")
                m_v = _assert_metrics(v_act[:seq_len], vc_gold[:seq_len], mode="multi_step", label=f"Real_L3_Attn_tail_T{seq_len}_v")
                report["lengths"][str(seq_len)] = {"out": m_out, "k_cache": m_k, "v_cache": m_v}

            # Non-zero initial KV test: prefill 19 -> append 17 -> append 70 (crossing 64 boundary)
            backend.reset_buffer(k_buf, 0.0)
            backend.reset_buffer(v_buf, 0.0)
            kc_nz = torch.zeros(kv_shape, dtype=torch.bfloat16)
            vc_nz = torch.zeros(kv_shape, dtype=torch.bfloat16)
            cur_pos = 0
            for seg_len, seg_seed in ((19, 8301), (17, 8302), (70, 8303)):
                x_seg = _randn_bf16((seg_len, cfg.hidden_size), seed=seg_seed, std=0.25)
                gold_seg, kc_nz, vc_nz = full_attn_prefill(
                    x_seg, layer3_w.self_attn, cfg, kc_nz, vc_nz, seq_pos=cur_pos, compute_dtype=torch.float32
                )
                seg_chunks: list[torch.Tensor] = []
                for chunk in plan_tail_prefill_chunks(seg_len, physical_capacity=64).chunks:
                    x_stage = torch.full((64, cfg.hidden_size), 9.5, dtype=torch.bfloat16)
                    x_stage[: chunk.valid_t].copy_(x_seg[chunk.offset : chunk.offset + chunk.valid_t])
                    backend.copy_h2d(x_buf, x_stage)
                    res_buf, _ = run_attn_mixer_tail_chunk(
                        attn_runner,
                        x_buf,
                        attn_w,
                        k_cache=k_buf,
                        v_cache=v_buf,
                        seq_pos=cur_pos + chunk.offset,
                        valid_t=chunk.valid_t,
                        physical_capacity=64,
                        out_buf=out_buf,
                    )
                    res_host = backend.copy_d2h(res_buf)
                    assert isinstance(res_host, torch.Tensor)
                    seg_chunks.append(res_host[: chunk.valid_t].clone())
                act_seg = torch.cat(seg_chunks, dim=0)
                cur_pos += seg_len
                report["nonzero_kv_append"][f"seg_{seg_len}_end_{cur_pos}"] = _assert_metrics(
                    act_seg, gold_seg, mode="prefill", label=f"Real_L3_nz_seg_{seg_len}"
                )
            k_final = backend.copy_d2h(k_buf)
            v_final = backend.copy_d2h(v_buf)
            assert isinstance(k_final, torch.Tensor) and isinstance(v_final, torch.Tensor)
            assert int(torch.count_nonzero(k_final[cur_pos:]).item()) == 0
            assert int(torch.count_nonzero(v_final[cur_pos:]).item()) == 0
            _assert_metrics(k_final[:cur_pos], kc_nz[:cur_pos], mode="multi_step", label="Real_L3_nz_k_final")
            _assert_metrics(v_final[:cur_pos], vc_nz[:cur_pos], mode="multi_step", label="Real_L3_nz_v_final")

            assert backend.callable_resource_status()["worker_occupied_cids"] == status_base["worker_occupied_cids"]
            assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        finally:
            for buf in (k_buf, v_buf, x_buf, out_buf):
                if buf.is_valid:
                    backend.free_buffer(buf)
            free_resident_layer_weights(backend, res_l3)
    finally:
        runner.close()
        backend.close()
        (ev_dir / "real_l3_attn_tail_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_r3_token_io_dynamic_valid_t_all_14_lengths(tmp_path: Path) -> None:
    """Verify PyPTOTokenIO embed_tokens & lm_head dynamic valid_t on [64, ...] buffers."""
    cfg = QWEN3_8_27B_FULL_CONFIG
    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    tok = PyPTOTokenIO(backend, cfg, out_dtype="bf16", lm_head_batch_tokens=16)
    tok_lengths_report: dict[str, object] = {}
    report: dict[str, object] = {"lengths": tok_lengths_report}

    try:
        tok.prepare(include_batched_lm_head=True, include_embed_valid_t=True)
        status_base = backend.callable_resource_status()
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])

        embed_w_host = _randn_bf16((cfg.vocab_size, cfg.hidden_size), seed=8401, std=0.25)
        lm_w_host = _randn_bf16((cfg.vocab_size, cfg.hidden_size), seed=8402, std=0.125)
        embed_w_buf = tok.alloc_embed_weight(embed_w_host)
        lm_w_buf = tok.alloc_lm_head_weight(lm_w_host)
        ids_buf = backend.alloc_buffer(BufferSpec((64,), "int32", "io", zero_init=True))
        emb_out_buf = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=False))
        hid_buf = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=False))

        try:
            for seq_len in MANDATORY_TAIL_LENGTHS:
                gen = torch.Generator(device="cpu").manual_seed(8500 + seq_len)
                seq_ids = torch.randint(0, cfg.vocab_size, (seq_len,), generator=gen, dtype=torch.int32)
                h_seq = _randn_bf16((seq_len, cfg.hidden_size), seed=8600 + seq_len, std=0.25)
                plan = plan_tail_prefill_chunks(seq_len, physical_capacity=64)

                emb_chunks: list[torch.Tensor] = []
                all_logits_chunks: list[torch.Tensor] = []
                last_logits: torch.Tensor | None = None
                for chunk in plan.chunks:
                    vt = chunk.valid_t
                    # Put out-of-range sentinel IDs in padded rows [vt:64] to prove padding is never read
                    ids_pad = torch.full((64,), -999999, dtype=torch.int32)
                    ids_pad[:vt].copy_(seq_ids[chunk.offset : chunk.offset + vt])
                    backend.copy_h2d(ids_buf, ids_pad)

                    out_dev, _ = tok.embed_tokens(
                        ids_buf, embed_w_buf, valid_t=vt, out=emb_out_buf, return_device_buffer=True
                    )
                    emb_host = backend.copy_d2h(out_dev)
                    assert isinstance(emb_host, torch.Tensor)
                    emb_chunks.append(emb_host[:vt].clone())
                    if vt < 64:
                        assert int(torch.count_nonzero(emb_host[vt:]).item()) == 0

                    h_pad = torch.full((64, cfg.hidden_size), 12.5, dtype=torch.bfloat16)
                    h_pad[:vt].copy_(h_seq[chunk.offset : chunk.offset + vt])
                    backend.copy_h2d(hid_buf, h_pad)

                    if chunk.is_last:
                        last_res, _ = tok.lm_head(hid_buf, lm_w_buf, valid_t=vt)
                        assert isinstance(last_res, torch.Tensor)
                        assert tuple(last_res.shape) == (1, cfg.vocab_size)
                        last_logits = last_res

                    chunk_all, _ = tok.lm_head(hid_buf, lm_w_buf, valid_t=vt, all_tokens=True)
                    assert isinstance(chunk_all, torch.Tensor)
                    assert tuple(chunk_all.shape) == (vt, cfg.vocab_size)
                    all_logits_chunks.append(chunk_all)

                act_emb = torch.cat(emb_chunks, dim=0)
                gold_emb = F.embedding(seq_ids.long(), embed_w_host)
                assert torch.equal(act_emb, gold_emb)

                assert last_logits is not None
                gold_last = F.linear(h_seq[-1:].float(), lm_w_host.float()).to(torch.bfloat16)
                m_last = eval_logits_metrics(last_logits, gold_last, thresholds=FROZEN_P2_THRESHOLDS, top_k=5)
                assert m_last["passed"], f"LM head last row failed T={seq_len}: {m_last}"

                act_all = torch.cat(all_logits_chunks, dim=0)
                assert tuple(act_all.shape) == (seq_len, cfg.vocab_size)
                gold_all = F.linear(h_seq.float(), lm_w_host.float()).to(torch.bfloat16)
                m_all = eval_logits_metrics(act_all, gold_all, thresholds=FROZEN_P2_THRESHOLDS, top_k=5)
                assert m_all["passed"], f"LM head all_tokens failed T={seq_len}: {m_all}"

                tok_lengths_report[str(seq_len)] = {"last_logits": m_last, "all_logits": m_all}

            assert backend.callable_resource_status()["worker_occupied_cids"] == status_base["worker_occupied_cids"]
            assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        finally:
            for buf in (embed_w_buf, lm_w_buf, ids_buf, emb_out_buf, hid_buf):
                if buf.is_valid:
                    backend.free_buffer(buf)
    finally:
        tok.close()
        backend.close()
        (ev_dir / "token_io_tail_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


@pytest.mark.npu
@pytest.mark.requires_p2_weights
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (strict no-NPU isolation)",
)
def test_npu_r3_real_llla_4layer_tail_prefill_14_lengths_and_t134_plus_32decode(
    tmp_path: Path,
) -> None:
    """Verify Real L0-L3 LLLA Resident Tail Prefill across all 14 lengths (+512) and T=134 + 32 decode."""
    weights_dir = _require_option_b_weights_dir()
    cfg = QWEN3_8_27B_FULL_CONFIG
    llla_types = ("linear_attention", "linear_attention", "linear_attention", "full_attention")
    max_seq = 512

    loaded = load_p2_layer_slice_weights(
        weights_dir,
        layer_indices=(0, 1, 2, 3),
        cfg=cfg,
        expected_revision=QWEN3_8_27B_BF16_REVISION,
        verify_cached_sha256=True,
    )
    host_layers = (loaded[0], loaded[1], loaded[2], loaded[3])
    assert isinstance(host_layers[0], GdnDecoderLayerWeights)
    assert isinstance(host_layers[1], GdnDecoderLayerWeights)
    assert isinstance(host_layers[2], GdnDecoderLayerWeights)
    assert isinstance(host_layers[3], AttnDecoderLayerWeights)

    def _golden_llla_prefill(
        x_in: torch.Tensor,
        gdn_states: list[GdnRequestState],
        kc: torch.Tensor,
        vc: torch.Tensor,
        seq_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cur = x_in
        g_idx = 0
        for lw in host_layers:
            if isinstance(lw, GdnDecoderLayerWeights):
                cur, gdn_states[g_idx] = gdn_decoder_layer_prefill(
                    cur,
                    lw,
                    cfg,
                    gdn_states[g_idx],
                    gdn_compute_dtype=torch.float64,
                    mlp_compute_dtype=torch.float32,
                )
                g_idx += 1
            else:
                cur, kc, vc = attn_decoder_layer_prefill(
                    cur, lw, cfg, kc, vc, seq_pos=seq_pos, compute_dtype=torch.float32
                )
        return cur, kc, vc

    def _golden_llla_decode_step(
        x_t: torch.Tensor,
        gdn_states: list[GdnRequestState],
        kc: torch.Tensor,
        vc: torch.Tensor,
        seq_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cur = x_t
        g_idx = 0
        for lw in host_layers:
            if isinstance(lw, GdnDecoderLayerWeights):
                cur, gdn_states[g_idx] = gdn_decoder_layer_decode_step(
                    cur,
                    lw,
                    cfg,
                    gdn_states[g_idx],
                    gdn_compute_dtype=torch.float64,
                    mlp_compute_dtype=torch.float32,
                )
                g_idx += 1
            else:
                cur, kc, vc = attn_decoder_layer_decode_step(
                    cur, lw, cfg, kc, vc, seq_pos=seq_pos, compute_dtype=torch.float32
                )
        return cur, kc, vc

    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTODecoderLayerRunner(backend, cfg, prefill_chunk_tokens=64, max_seq=max_seq)
    report: dict[str, object] = {"lengths": {}, "t134_plus_32_decode": {}}

    try:
        prepare_tail_prefill_runner(runner, max_seq=max_seq)
        runner.prepare_decode(max_seq=max_seq)
        status_base = backend.callable_resource_status()
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        report["callable_status_base"] = status_base
        report["dlopen_base"] = dlopen_base
        assert int(status_base["active_registered_handles"] or 0) < MAX_REGISTERED_CALLABLE_IDS
        if status_base["worker_occupied_cids"] is not None:
            assert int(status_base["worker_occupied_cids"]) < MAX_REGISTERED_CALLABLE_IDS

        res_layers = tuple(alloc_decoder_layer_weights(backend, lw, cfg) for lw in host_layers)
        state = runner.alloc_model_state(llla_types, max_seq=max_seq)
        x_buf = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))

        try:
            for seq_len in EXTENDED_TAIL_LENGTHS:
                runner.reset_model_state(state)
                x_full = _randn_bf16((seq_len, cfg.hidden_size), seed=7400 + seq_len, std=0.25)
                g_st = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
                kc_g = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
                vc_g = torch.zeros_like(kc_g)
                g_out, kc_g, vc_g = _golden_llla_prefill(x_full, g_st, kc_g, vc_g, seq_pos=0)

                plan = plan_tail_prefill_chunks(seq_len, physical_capacity=64)
                assert plan.tail_decode_steps == 0
                out_chunks: list[torch.Tensor] = []
                total_launches = 0
                for chunk in plan.chunks:
                    x_stage = torch.full((64, cfg.hidden_size), -7.75, dtype=torch.bfloat16)
                    x_stage[: chunk.valid_t].copy_(x_full[chunk.offset : chunk.offset + chunk.valid_t])
                    backend.copy_h2d(x_buf, x_stage)
                    cur_buf, _, l_res = forward_layers_resident_tail(
                        runner,
                        x_buf,
                        res_layers,
                        state,
                        valid_tokens=chunk.valid_t,
                        physical_capacity=64,
                        out_buf=x_buf,
                    )
                    assert l_res.metadata["tail_decode_steps"] == 0
                    assert l_res.metadata["inter_layer_h2d_bytes"] == 0
                    assert l_res.metadata["inter_layer_d2h_bytes"] == 0
                    total_launches += int(l_res.metadata["host_launch_count"])
                    out_h = backend.copy_d2h(cur_buf)
                    assert isinstance(out_h, torch.Tensor)
                    out_chunks.append(out_h[: chunk.valid_t].clone())

                assert state.seq_pos == seq_len
                act_out = torch.cat(out_chunks, dim=0)
                mode_lbl = "decode" if seq_len == 1 else "prefill"
                m_out = _assert_metrics(act_out, g_out, mode=mode_lbl, label=f"Real_LLLA_tail_T{seq_len}")
                snap = runner.snapshot_model_state(state)
                assert int(torch.count_nonzero(snap.k_caches[3][seq_len:]).item()) == 0
                assert int(torch.count_nonzero(snap.v_caches[3][seq_len:]).item()) == 0
                m_k = _assert_metrics(snap.k_caches[3][:seq_len], kc_g[:seq_len], mode="multi_step", label=f"Real_LLLA_tail_T{seq_len}_k")
                m_v = _assert_metrics(snap.v_caches[3][:seq_len], vc_g[:seq_len], mode="multi_step", label=f"Real_LLLA_tail_T{seq_len}_v")
                m_gdn0_rec = _assert_metrics(
                    snap.recurrent_states[0],
                    g_st[0].recurrent_state,
                    mode="multi_step",
                    label=f"Real_LLLA_tail_T{seq_len}_L0_rec",
                )
                m_gdn2_conv = _assert_metrics(
                    snap.conv_states[2],
                    g_st[2].conv_state,
                    mode="multi_step",
                    label=f"Real_LLLA_tail_T{seq_len}_L2_conv",
                )
                report["lengths"][str(seq_len)] = {
                    "num_chunks": plan.num_chunks,
                    "tail_decode_steps": 0,
                    "host_launch_count": total_launches,
                    "out": m_out,
                    "k_cache": m_k,
                    "v_cache": m_v,
                    "l0_rec": m_gdn0_rec,
                    "l2_conv": m_gdn2_conv,
                }
                assert backend.callable_resource_status()["worker_occupied_cids"] == status_base["worker_occupied_cids"]
                assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base

            # T=134 prefill + 32 continuous decode steps continuity
            runner.reset_model_state(state)
            x134 = _randn_bf16((134, cfg.hidden_size), seed=9500, std=0.25)
            x32_dec = [_randn_bf16((1, cfg.hidden_size), seed=9600 + s, std=0.25) for s in range(32)]
            g_st_134 = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
            kc_134 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc_134 = torch.zeros_like(kc_134)
            g_out134, kc_134, vc_134 = _golden_llla_prefill(x134, g_st_134, kc_134, vc_134, seq_pos=0)

            out_134_chunks: list[torch.Tensor] = []
            for chunk in plan_tail_prefill_chunks(134, physical_capacity=64).chunks:
                x_stage = torch.zeros((64, cfg.hidden_size), dtype=torch.bfloat16)
                x_stage[: chunk.valid_t].copy_(x134[chunk.offset : chunk.offset + chunk.valid_t])
                backend.copy_h2d(x_buf, x_stage)
                cur_buf, _, l_res = forward_layers_resident_tail(
                    runner,
                    x_buf,
                    res_layers,
                    state,
                    valid_tokens=chunk.valid_t,
                    physical_capacity=64,
                    out_buf=x_buf,
                )
                assert l_res.metadata["tail_decode_steps"] == 0
                cur_host = backend.copy_d2h(cur_buf)
                assert isinstance(cur_host, torch.Tensor)
                out_134_chunks.append(cur_host[: chunk.valid_t].clone())
            assert state.seq_pos == 134
            m_p134 = _assert_metrics(torch.cat(out_134_chunks, dim=0), g_out134, mode="prefill", label="Real_LLLA_T134_prefill")

            dec_metrics: list[dict[str, object]] = []
            for step_idx, xd in enumerate(x32_dec):
                pos = 134 + step_idx
                g_d, kc_134, vc_134 = _golden_llla_decode_step(xd, g_st_134, kc_134, vc_134, seq_pos=pos)
                a_d, dec_res = runner.decode_step_layers(xd, res_layers, state)
                assert isinstance(a_d, torch.Tensor)
                assert dec_res.metadata["inter_layer_h2d_bytes"] == 0
                assert dec_res.metadata["inter_layer_d2h_bytes"] == 0
                dec_metrics.append(
                    _assert_metrics(a_d, g_d, mode="decode", label=f"Real_LLLA_T134_dec_pos{pos}")
                )
            assert state.seq_pos == 166
            snap_134 = runner.snapshot_model_state(state)
            assert int(torch.count_nonzero(snap_134.k_caches[3][166:]).item()) == 0
            assert int(torch.count_nonzero(snap_134.v_caches[3][166:]).item()) == 0
            m_k166 = _assert_metrics(snap_134.k_caches[3][:166], kc_134[:166], mode="multi_step", label="Real_LLLA_T134_dec32_k")
            m_v166 = _assert_metrics(snap_134.v_caches[3][:166], vc_134[:166], mode="multi_step", label="Real_LLLA_T134_dec32_v")
            m_rec166 = [
                _assert_metrics(
                    snap_134.recurrent_states[g_i],
                    g_st_134[g_i].recurrent_state,
                    mode="multi_step",
                    label=f"Real_LLLA_T134_dec32_L{g_i}_rec",
                )
                for g_i in range(3)
            ]
            report["t134_plus_32_decode"] = {
                "prefill_T134": m_p134,
                "decode_32_max_rel_l2": max(float(m["rel_l2"]) for m in dec_metrics),
                "decode_32_min_cos_sim": min(float(m["cos_sim"]) for m in dec_metrics),
                "k_cache_166": m_k166,
                "v_cache_166": m_v166,
                "gdn_recurrent_states": m_rec166,
            }
            assert backend.callable_resource_status()["worker_occupied_cids"] == status_base["worker_occupied_cids"]
            assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        finally:
            if x_buf.is_valid:
                backend.free_buffer(x_buf)
            runner.free_model_state(state)
            for lw in res_layers:
                free_resident_layer_weights(backend, lw)
    finally:
        runner.close()
        backend.close()
        (ev_dir / "real_llla_tail_prefill_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
