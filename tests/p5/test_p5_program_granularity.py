"""P5.1 tests: 4-layer LLLA block decode & fused final RMSNorm+LMHead (CPU + Ascend950PR)."""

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
from ail.backends.pypto.checkpoint import free_resident_model_weights
from ail.backends.pypto.layer_composite import PyPTOCompositeLayerExecutor
from ail.backends.pypto.mlp_norm import PyPTOMlpNormRunner
from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.backends.pypto.p5_program_granularity import (
    LLLA_PATTERN,
    PyPTOLLLABlockExecutor,
    make_fused_final_norm_lm_head_kernel,
    make_llla_block_decode_kernel,
    partition_llla_blocks,
)
from ail.backends.pypto.qwen3_8_runner import PyPTOQwen38Runner
from ail.backends.pypto.token_io import PyPTOTokenIO
from ail.contracts.backend import BackendTarget, BufferSpec
from ail.contracts.errors import CompilationError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import (
    QWEN3_8_27B_FULL_CONFIG,
    QWEN3_8_27B_LAYER_TYPES,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import eval_logits_metrics, eval_tensor_metrics
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
    Qwen38ModelWeights,
    make_synthetic_model_weights,
)
from ail.models.qwen3_8_gdn.tokenizer import Qwen38Tokenizer, format_chat_prompt
from runners.config import load_runtime_config
from tests.p2.test_p2_perf_rework_state_entry import _make_cpu_backend_with_optional_target

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_llla_test_cfg(*, layers: int = 4) -> Qwen38FullConfig:
    if layers % 4 != 0 or layers <= 0:
        raise ValueError(f"layers must be positive multiple of 4, got {layers}")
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
# CPU Contract, Hygiene & PyPTO IR Lowering Tests (`not npu`)
# ---------------------------------------------------------------------------


def test_p5_hygiene_ast_and_boundaries() -> None:
    target_path = REPO_ROOT / "ail" / "backends" / "pypto" / "p5_program_granularity.py"
    source = target_path.read_text(encoding="utf-8")
    assert "type: ignore" not in source
    assert "/home/" not in source

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("agent_gates", "ail.serving", "ail.runtime")), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("agent_gates", "ail.serving", "ail.runtime")), mod
            if mod == "typing":
                imported = {a.name for a in node.names}
                assert "Any" not in imported
                assert "cast" not in imported
        elif isinstance(node, ast.Name):
            assert node.id not in ("Any", "cast"), node.id
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "typing":
                assert node.attr not in ("Any", "cast"), node.attr


def test_p5_partition_llla_blocks_contracts() -> None:
    assert partition_llla_blocks(LLLA_PATTERN) == ((0, 1, 2, 3),)
    assert partition_llla_blocks(LLLA_PATTERN * 2) == ((0, 1, 2, 3), (4, 5, 6, 7))

    blocks_64 = partition_llla_blocks(QWEN3_8_27B_LAYER_TYPES)
    assert len(blocks_64) == 16
    assert blocks_64[0] == (0, 1, 2, 3)
    assert blocks_64[-1] == (60, 61, 62, 63)

    for bad in (
        (),
        ("linear_attention", "linear_attention", "linear_attention"),
        ("linear_attention", "linear_attention", "full_attention", "linear_attention"),
        ("full_attention", "full_attention", "full_attention", "full_attention"),
    ):
        with pytest.raises(UnsupportedShapeError):
            partition_llla_blocks(bad)

    with pytest.raises(UnsupportedShapeError):
        make_fused_final_norm_lm_head_kernel(256, 256, batch_size=4)
    with pytest.raises(UnsupportedShapeError):
        make_fused_final_norm_lm_head_kernel(256, 256, out_dtype="fp16")


def test_p5_kernels_cpu_ir_lowering_smoke() -> None:
    run_cfg = RunConfig(backend_type=BackendType.Ascend950)
    for vocab_size, out_dtype in ((256, "bf16"), (290, "fp32")):
        out_t = torch.float32 if out_dtype == "fp32" else torch.bfloat16
        k_head = make_fused_final_norm_lm_head_kernel(
            256, vocab_size, rms_norm_eps=1e-6, zero_centered_rms_norm=True, out_dtype=out_dtype
        )
        head_args = (
            torch.empty((1, 256), dtype=torch.bfloat16),
            torch.empty((256,), dtype=torch.bfloat16),
            torch.empty((vocab_size, 256), dtype=torch.bfloat16),
            torch.empty((1, vocab_size), dtype=out_t),
        )
        k_head.specialize(*head_args)
        assert k_head.lower(*head_args, config=run_cfg) is not None

    cfg = _make_llla_test_cfg(layers=4)
    g = cfg.gdn_config
    hs, inter = cfg.hidden_size, cfg.intermediate_size
    k_llla = make_llla_block_decode_kernel(cfg, max_seq=256)
    llla_args: list[object] = [torch.empty((1, hs), dtype=torch.bfloat16)]
    for _ in range(3):
        llla_args.extend(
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
                torch.empty((g.conv_state_rows, g.qkv_width), dtype=torch.float32),
                torch.empty(
                    (g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim),
                    dtype=torch.float32,
                ),
            ]
        )
    llla_args.extend(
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
            0,
            torch.empty((256, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((256, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16),
            torch.empty((1, hs), dtype=torch.bfloat16),
        ]
    )
    k_llla.specialize(*llla_args)
    assert k_llla.lower(*llla_args, config=run_cfg) is not None


def test_p5_runner_llla_launch_and_budget_contracts_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg64 = _make_llla_test_cfg(layers=64)
    w64 = make_synthetic_model_weights(cfg64, seed=20261208)

    # 1. Reject non-percounter runtime cleanly.
    bk_tmr = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_tmr",
        target=BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0),
    )
    try:
        with pytest.raises(CompilationError, match="percounter"):
            PyPTOQwen38Runner(
                bk_tmr,
                cfg64,
                max_seq=256,
                runtime="tensormap_and_ringbuffer",
                use_layer_composite=True,
                use_llla_block_decode=True,
            )
    finally:
        bk_tmr.close()

    # 2. Reject non-LLLA layer pattern cleanly via generic layer_types check.
    bad_cfg = make_test_full_config(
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
    bk_bad = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_bad",
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
    )
    try:
        with pytest.raises(UnsupportedShapeError):
            PyPTOQwen38Runner(
                bk_bad,
                bad_cfg,
                max_seq=256,
                runtime="percounter",
                use_layer_composite=True,
                use_llla_block_decode=True,
            )
    finally:
        bk_bad.close()

    # 3. Verify 67-launch baseline vs 18-launch LLLA decode on identical 64L config.
    bk_base = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_base",
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
    )
    r_base = PyPTOQwen38Runner(
        bk_base,
        cfg64,
        max_seq=256,
        runtime="percounter",
        use_layer_composite=True,
        use_llla_block_decode=False,
    )
    try:
        r_base.prepare(prefill=True, decode=True)
        r_base.load_weights(w64)
        r_base.prefill(list(range(65)))
        r_base.decode_step(7)
        base_summary = r_base.profile_summary()
        assert int(base_summary["execution_counts"]["decode_per_step"]["backend_run_count"]) == 67
        assert int(base_summary["registered_callable_count"]) == 9
    finally:
        r_base.close()
        bk_base.close()

    bk_llla = _make_cpu_backend_with_optional_target(
        monkeypatch,
        tmp_path / "bk_llla",
        target=BackendTarget("ascend950", "onboard", "percounter", 0),
    )
    r_llla = PyPTOQwen38Runner(
        bk_llla,
        cfg64,
        max_seq=256,
        runtime="percounter",
        use_layer_composite=True,
        use_llla_block_decode=True,
    )
    try:
        r_llla.prepare(prefill=True, decode=True)
        cids = r_llla.registered_callable_count()
        assert cids <= 12 and cids < MAX_REGISTERED_CALLABLE_IDS
        r_llla.load_weights(w64)
        r_llla.prefill(list(range(65)))
        r_llla.decode_step(7)
        llla_summary = r_llla.profile_summary()
        assert int(llla_summary["execution_counts"]["decode_per_step"]["backend_run_count"]) == 18
        assert int(llla_summary["traffic_summary"]["logical"]["inter_layer_h2d_bytes"]) == 0
        assert int(llla_summary["traffic_summary"]["logical"]["inter_layer_d2h_bytes"]) == 0
    finally:
        r_llla.close()
        assert r_llla.registered_callable_count() == 0
        bk_llla.close()


# ---------------------------------------------------------------------------
# Real-device Ascend950 PR NPU Parity & Speedup Tests (`@pytest.mark.npu`)
# ---------------------------------------------------------------------------


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
@pytest.mark.parametrize(
    ("hidden_size", "vocab_size", "out_dtype"),
    [(256, 256, "bf16"), (256, 290, "fp32")],
)
def test_npu_p5_fused_final_norm_lm_head_parity(
    tmp_path: Path, hidden_size: int, vocab_size: int, out_dtype: str
) -> None:
    torch.manual_seed(20261210 + vocab_size)
    cfg = make_test_full_config(
        hidden_size=hidden_size,
        intermediate_size=512,
        layer_types=LLLA_PATTERN,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=vocab_size,
        linear_num_key_heads=4,
        linear_num_value_heads=16,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        chunk_size=64,
    )
    x_h = (torch.randn((1, hidden_size), dtype=torch.float32) * 0.4).to(torch.bfloat16)
    norm_w_h = (torch.randn((hidden_size,), dtype=torch.float32) * 0.25).to(torch.bfloat16)
    lm_w_h = (torch.randn((vocab_size, hidden_size), dtype=torch.float32) * 0.2).to(torch.bfloat16)

    bk = _make_npu_backend(tmp_path, "percounter")
    mlp_norm: PyPTOMlpNormRunner | None = None
    token_io: PyPTOTokenIO | None = None
    llla_exec: PyPTOLLLABlockExecutor | None = None
    try:
        mlp_norm = PyPTOMlpNormRunner(bk, cfg, prefill_chunk_tokens=64, runtime="percounter")
        token_io = PyPTOTokenIO(bk, cfg, runtime="percounter", out_dtype=out_dtype)
        llla_exec = PyPTOLLLABlockExecutor(
            bk, cfg, max_seq=64, runtime="percounter", lm_head_out_dtype=out_dtype
        )
        x_dev = bk.alloc_buffer(BufferSpec((1, hidden_size), "bf16", "io"), init_data=x_h)
        nw_dev = bk.alloc_buffer(BufferSpec((hidden_size,), "bf16", "weight"), init_data=norm_w_h)
        lw_dev = bk.alloc_buffer(BufferSpec((vocab_size, hidden_size), "bf16", "weight"), init_data=lm_w_h)
        try:
            norm_dev, _ = mlp_norm.rmsnorm_zero_centered(
                x_dev, nw_dev, zero_centered=cfg.zero_centered_rmsnorm, return_device_buffer=True
            )
            ref_logits, _ = token_io.lm_head(norm_dev, lw_dev, row_idx=0, return_device_buffer=False)
            if isinstance(norm_dev, type(x_dev)) and norm_dev.is_valid:
                bk.free_buffer(norm_dev)

            llla_exec.prepare(max_seq=64)
            fused_logits, fused_res = llla_exec.fused_final_norm_lm_head(
                x_dev, nw_dev, lw_dev, return_device_buffer=False
            )
            assert int(fused_res.metadata["launch_count"]) == 1
            assert isinstance(ref_logits, torch.Tensor)
            assert isinstance(fused_logits, torch.Tensor)
            m = eval_logits_metrics(fused_logits.squeeze(0), ref_logits.squeeze(0))
            assert float(m["rel_l2"]) <= 1e-3, m
            assert float(m["cos_sim"]) >= 0.9999, m
        finally:
            for h in (x_dev, nw_dev, lw_dev):
                if h.is_valid:
                    bk.free_buffer(h)
    finally:
        if llla_exec is not None:
            llla_exec.close()
        if token_io is not None:
            token_io.close()
        if mlp_norm is not None:
            mlp_norm.close()
        bk.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_p5_llla_4layer_block_parity(tmp_path: Path) -> None:
    cfg = _make_llla_test_cfg(layers=4)
    ms = 160
    mw = make_synthetic_model_weights(cfg, seed=20261211)

    bk = _make_npu_backend(tmp_path, "percounter")
    comp_exec = PyPTOCompositeLayerExecutor(bk, cfg, max_seq=ms, chunk_tokens=64, runtime="percounter")
    llla_exec = PyPTOLLLABlockExecutor(bk, cfg, max_seq=ms, runtime="percounter")
    try:
        comp_exec.prepare_decode(max_seq=ms)
        llla_exec.prepare(max_seq=ms)

        # Reuse runner weight uploader once via temporary runner wrapper.
        helper_runner = PyPTOQwen38Runner(bk, cfg, max_seq=ms, runtime="percounter", use_layer_composite=True)
        res_weights = helper_runner.load_weights(mw)
        helper_runner._owns_weights = False
        helper_runner.close()

        st_comp = comp_exec.alloc_model_state(cfg.layer_types, max_seq=ms)
        st_llla = comp_exec.alloc_model_state(cfg.layer_types, max_seq=ms)
        try:
            # Seed nonzero pre-existing state identically on both states so we verify nonzero state transitions.
            torch.manual_seed(777)
            for lidx in range(3):
                c_init = torch.randn(st_comp.gdn_conv_states[lidx].shape, dtype=torch.float32) * 0.05
                r_init = torch.randn(st_comp.gdn_recurrent_states[lidx].shape, dtype=torch.float32) * 0.05
                bk.copy_h2d(st_comp.gdn_conv_states[lidx], c_init)
                bk.copy_h2d(st_llla.gdn_conv_states[lidx], c_init)
                bk.copy_h2d(st_comp.gdn_recurrent_states[lidx], r_init)
                bk.copy_h2d(st_llla.gdn_recurrent_states[lidx], r_init)
            k_init = (torch.randn(st_comp.attn_k_caches[3].shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
            v_init = (torch.randn(st_comp.attn_v_caches[3].shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
            bk.copy_h2d(st_comp.attn_k_caches[3], k_init)
            bk.copy_h2d(st_llla.attn_k_caches[3], k_init)
            bk.copy_h2d(st_comp.attn_v_caches[3], v_init)
            bk.copy_h2d(st_llla.attn_v_caches[3], v_init)

            x_comp_buf = bk.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"))
            x_llla_buf = bk.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io"))
            try:
                for step in range(4):
                    x_step = (torch.randn((1, cfg.hidden_size), dtype=torch.float32) * 0.2).to(torch.bfloat16)
                    bk.copy_h2d(x_comp_buf, x_step)
                    bk.copy_h2d(x_llla_buf, x_step)

                    comp_out_buf, comp_res = comp_exec.forward_layers_resident(
                        x_comp_buf,
                        res_weights.layers,
                        st_comp,
                        valid_tokens=1,
                        physical_capacity=1,
                        advance_seq_pos=True,
                    )
                    llla_out_buf, llla_res = llla_exec.forward_llla_blocks_resident(
                        x_llla_buf,
                        res_weights.layers,
                        st_llla,
                        advance_seq_pos=True,
                    )
                    assert int(comp_res.metadata["launch_count"]) == 4
                    assert int(llla_res.metadata["launch_count"]) == 1
                    assert int(llla_res.metadata["inter_layer_h2d_bytes"]) == 0
                    assert int(llla_res.metadata["inter_layer_d2h_bytes"]) == 0
                    assert st_llla.seq_pos == st_comp.seq_pos == step + 1

                    comp_out = torch.as_tensor(bk.copy_d2h(comp_out_buf))
                    llla_out = torch.as_tensor(bk.copy_d2h(llla_out_buf))
                    m_out = eval_tensor_metrics(llla_out, comp_out, rtol=1e-2, atol=1e-2, max_rel_l2=1e-3, min_cos_sim=0.9999)
                    assert m_out["passed"] is True, f"step={step} out={m_out}"

                # Compare final conv_state, recurrent_state, and active KV cache slices [0:4]
                for lidx in range(3):
                    m_c = eval_tensor_metrics(
                        torch.as_tensor(bk.copy_d2h(st_llla.gdn_conv_states[lidx])),
                        torch.as_tensor(bk.copy_d2h(st_comp.gdn_conv_states[lidx])),
                        max_rel_l2=1e-3,
                        min_cos_sim=0.9999,
                    )
                    m_r = eval_tensor_metrics(
                        torch.as_tensor(bk.copy_d2h(st_llla.gdn_recurrent_states[lidx])),
                        torch.as_tensor(bk.copy_d2h(st_comp.gdn_recurrent_states[lidx])),
                        max_rel_l2=1e-3,
                        min_cos_sim=0.9999,
                    )
                    assert m_c["passed"] and m_r["passed"], (lidx, m_c, m_r)
                for name, h_l, h_c in (
                    ("k_cache", st_llla.attn_k_caches[3], st_comp.attn_k_caches[3]),
                    ("v_cache", st_llla.attn_v_caches[3], st_comp.attn_v_caches[3]),
                ):
                    m_kv = eval_tensor_metrics(
                        torch.as_tensor(bk.copy_d2h(h_l))[:4],
                        torch.as_tensor(bk.copy_d2h(h_c))[:4],
                        max_rel_l2=1e-3,
                        min_cos_sim=0.9999,
                    )
                    assert m_kv["passed"], (name, m_kv)
            finally:
                for h in (x_comp_buf, x_llla_buf):
                    if h.is_valid:
                        bk.free_buffer(h)
        finally:
            comp_exec.free_model_state(st_comp)
            comp_exec.free_model_state(st_llla)
            free_resident_model_weights(bk, res_weights)
    finally:
        llla_exec.close()
        comp_exec.close()
        bk.close()


@pytest.mark.npu
@pytest.mark.requires_full_weights
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_p5_full_64l_llla_parity_and_paired_speedup(tmp_path: Path) -> None:
    wdir, tok_path = _require_full_weights_and_tokenizer()
    tok_cfg = wdir / "tokenizer_config.json"
    tokenizer = Qwen38Tokenizer.from_files(tok_path, tok_cfg if tok_cfg.is_file() else None)
    prompt_text = format_chat_prompt(
        "Explain in one short sentence why kernel fusion lowers host launch overhead.",
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt_text)

    cfg = QWEN3_8_27B_FULL_CONFIG
    bk = _make_npu_backend(tmp_path, "percounter")
    base_runner = PyPTOQwen38Runner(
        bk,
        cfg,
        max_seq=256,
        prefill_chunk_tokens=64,
        runtime="percounter",
        use_layer_composite=True,
        use_llla_block_decode=False,
    )
    llla_runner = PyPTOQwen38Runner(
        bk,
        cfg,
        max_seq=256,
        prefill_chunk_tokens=64,
        runtime="percounter",
        use_layer_composite=True,
        use_llla_block_decode=True,
    )
    try:
        t_c0 = time.perf_counter()
        base_runner.prepare(prefill=True, decode=True)
        base_compile_ms = (time.perf_counter() - t_c0) * 1000.0

        t_c1 = time.perf_counter()
        llla_runner.prepare(prefill=True, decode=True)
        llla_compile_ms = (time.perf_counter() - t_c1) * 1000.0

        assert llla_runner.registered_callable_count() <= 12
        res_weights = base_runner.load_weights(wdir, verify_sha256=False)
        llla_runner.load_weights(res_weights)

        # 1. Numerical Parity (prefill + 8 autoregressive-equivalent fixed decode tokens).
        base_runner.reset()
        llla_runner.reset()
        p_base = base_runner.prefill(prompt_ids)
        p_llla = llla_runner.prefill(prompt_ids)
        assert isinstance(p_base, torch.Tensor) and isinstance(p_llla, torch.Tensor)
        m_pre = eval_logits_metrics(p_llla, p_base)
        assert float(m_pre["rel_l2"]) <= 1e-3, m_pre

        next_tid = int(torch.argmax(p_base.float()).item())
        decode_parity: list[dict[str, object]] = []
        for step in range(8):
            l_base = base_runner.decode_step(next_tid)
            l_llla = llla_runner.decode_step(next_tid)
            m_step = eval_logits_metrics(l_llla, l_base)
            sorted_vals, _ = torch.sort(l_base.float().reshape(-1), descending=True)
            margin = float((sorted_vals[0] - sorted_vals[1]).item())
            decode_parity.append(
                {
                    "step": step,
                    "rel_l2": float(m_step["rel_l2"]),
                    "cos_sim": float(m_step["cos_sim"]),
                    "argmax_match": bool(m_step["argmax_match"]),
                    "base_margin": margin,
                }
            )
            assert float(m_step["rel_l2"]) <= 1e-3, (step, m_step)
            assert float(m_step["cos_sim"]) >= 0.9999, (step, m_step)
            if margin >= 0.5:
                assert bool(m_step["argmax_match"]), (step, margin, m_step)
            next_tid = int(torch.argmax(l_base.float()).item())

        # 2. Clean paired steady-state throughput benchmark (3 warmup + 10 steady steps).
        def _bench_clean(r: PyPTOQwen38Runner) -> tuple[list[float], dict[str, object]]:
            r.reset()
            p0 = r.prefill(prompt_ids)
            assert isinstance(p0, torch.Tensor)
            tid = int(torch.argmax(p0.float()).item())
            for _ in range(3):
                tid = int(torch.argmax(r.decode_step(tid).float()).item())
            r.reset()
            p1 = r.prefill(prompt_ids)
            assert isinstance(p1, torch.Tensor)
            tid = int(torch.argmax(p1.float()).item())
            times_ms: list[float] = []
            for _ in range(10):
                t0 = time.perf_counter()
                logits_s = r.decode_step(tid)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                tid = int(torch.argmax(logits_s.float()).item())
            return times_ms, r.profile_summary()

        base_times, base_summary = _bench_clean(base_runner)
        llla_times, llla_summary = _bench_clean(llla_runner)

        assert int(base_summary["execution_counts"]["decode_per_step"]["backend_run_count"]) == 67
        assert int(llla_summary["execution_counts"]["decode_per_step"]["backend_run_count"]) == 18
        assert int(llla_summary["traffic_summary"]["logical"]["inter_layer_h2d_bytes"]) == 0
        assert int(llla_summary["traffic_summary"]["logical"]["inter_layer_d2h_bytes"]) == 0

        base_mean = statistics.mean(base_times)
        llla_mean = statistics.mean(llla_times)
        base_med = statistics.median(base_times)
        llla_med = statistics.median(llla_times)
        base_tok_s = 1000.0 / base_mean
        llla_tok_s = 1000.0 / llla_mean
        speedup = base_mean / llla_mean

        # 3. `[STRACE]` device wall / AICore wall / host sync breakdown pass (4 steps each).
        strace_path = tmp_path / "p5_1_strace.log"
        bk.begin_strace_session(strace_path)
        try:
            def _bench_strace(r: PyPTOQwen38Runner) -> dict[str, object]:
                r.reset()
                p_st = r.prefill(prompt_ids)
                assert isinstance(p_st, torch.Tensor)
                tid_st = int(torch.argmax(p_st.float()).item())
                snap0 = bk.strace_snapshot()
                t_st0 = time.perf_counter()
                n_steps = 4
                for _ in range(n_steps):
                    tid_st = int(torch.argmax(r.decode_step(tid_st).float()).item())
                host_ms = ((time.perf_counter() - t_st0) * 1000.0) / n_steps
                diff = bk.strace_snapshot().diff(snap0)
                return {
                    "steps": n_steps,
                    "invocations_per_step": diff.invocation_count / n_steps,
                    "host_step_ms": host_ms,
                    "device_wall_ms": diff.device_wall_us / (1000.0 * n_steps),
                    "aicore_wall_ms": diff.aicore_wall_us / (1000.0 * n_steps),
                    "runner_run_ms": diff.runner_run_us / (1000.0 * n_steps),
                    "dispatch_overhead_ms": diff.dispatch_overhead_us / (1000.0 * n_steps),
                    "sync_wait_ms": diff.sync_wait_us / (1000.0 * n_steps),
                }

            base_st_summary = _bench_strace(base_runner)
            llla_st_summary = _bench_strace(llla_runner)
        finally:
            bk.end_strace_session()

        report = {
            "prompt_tokens": len(prompt_ids),
            "cids_total": int(bk.callable_resource_status()["active_registered_handles"] or 0),
            "base_compile_ms": base_compile_ms,
            "llla_compile_ms": llla_compile_ms,
            "decode_parity": decode_parity,
            "base_clean_ms": {"mean": base_mean, "median": base_med, "tok_s": base_tok_s},
            "llla_clean_ms": {"mean": llla_mean, "median": llla_med, "tok_s": llla_tok_s},
            "speedup_vs_67_launch": speedup,
            "base_strace_decomp_ms": base_st_summary,
            "llla_strace_decomp_ms": llla_st_summary,
        }
        ev_root = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
        if ev_root:
            ev_dir = Path(ev_root)
            ev_dir.mkdir(parents=True, exist_ok=True)
            (ev_dir / "p5_1_64l_report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
        print(f"[P5_1_64L_REPORT] {json.dumps(report, indent=2)}", flush=True)
        assert max(float(str(d["rel_l2"])) for d in decode_parity) <= 1e-3
        assert llla_tok_s > base_tok_s
    finally:
        llla_runner.close()
        base_runner.close()
        bk.close()
