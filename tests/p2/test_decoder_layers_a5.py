"""CPU contract and Ascend950 (A5) real-device tests for M3 GDN Shared Executor & Decoder Layers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import (
    free_resident_layer_weights,
    load_cached_layer0_gdn_weights,
)
from ail.backends.pypto.decoder_layer import (
    PyPTODecoderLayerRunner,
    PyPTOGdnSharedExecutor,
    alloc_decoder_layer_weights,
)
from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.contracts.backend import BackendTarget, BufferSpec
from ail.contracts.errors import BackendError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    QWEN3_8_27B_FULL_CONFIG,
    Qwen38FullConfig,
)
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_tensor_metrics,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
)
from ail.models.qwen3_8_gdn.full_state import Qwen38RequestState
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    DecoderLayerNormWeights,
    FullAttnLayerWeights,
    GdnDecoderLayerWeights,
    MlpLayerWeights,
    make_synthetic_full_attn_weights,
    make_synthetic_mlp_weights,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.weights import GdnLayerWeights, validate_gdn_layer_weights
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_cached_layer0_paths() -> tuple[Path, Path]:
    env_dir = os.environ.get("AIL_GDN_WEIGHTS_DIR", "").strip()
    if env_dir:
        base = Path(env_dir)
        return base / "linear_attn_layer0.pt", base / "linear_attn_layer0.manifest.json"
    for root in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        base = root / ".ail_weights" / "qwen3_8_27b"
        if (base / "linear_attn_layer0.pt").is_file():
            return base / "linear_attn_layer0.pt", base / "linear_attn_layer0.manifest.json"
    base = REPO_ROOT.parent / ".ail_weights" / "qwen3_8_27b"
    return base / "linear_attn_layer0.pt", base / "linear_attn_layer0.manifest.json"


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
    out = base / "p2_m3"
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


def _randn_bf16(shape: tuple[int, ...], *, seed: int, std: float) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)


def _make_realistic_norms(cfg: Qwen38FullConfig, *, seed: int) -> DecoderLayerNormWeights:
    return DecoderLayerNormWeights(
        input_layernorm=_randn_bf16((cfg.hidden_size,), seed=seed, std=0.05),
        post_attention_layernorm=_randn_bf16((cfg.hidden_size,), seed=seed + 1, std=0.05),
    )


def _make_realistic_mlp(cfg: Qwen38FullConfig, *, seed: int) -> MlpLayerWeights:
    return make_synthetic_mlp_weights(cfg, seed=seed)


def _make_realistic_gdn(cfg: Qwen38FullConfig, *, seed: int) -> GdnLayerWeights:
    """Well-conditioned synthetic GDN weights (proj (fan_in^-0.5)*0.5, conv1d std=0.035)."""
    gc = cfg.gdn_config
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h_scale = (gc.hidden_size ** -0.5) * 0.5
    v_scale = (gc.value_width ** -0.5) * 0.5
    raw = {
        "in_proj_qkv.weight": _randn_bf16((gc.qkv_width, gc.hidden_size), seed=seed + 1, std=h_scale),
        "in_proj_z.weight": _randn_bf16((gc.value_width, gc.hidden_size), seed=seed + 2, std=h_scale),
        "in_proj_a.weight": _randn_bf16(
            (gc.linear_num_value_heads, gc.hidden_size), seed=seed + 3, std=h_scale
        ),
        "in_proj_b.weight": _randn_bf16(
            (gc.linear_num_value_heads, gc.hidden_size), seed=seed + 4, std=h_scale
        ),
        "conv1d.weight": _randn_bf16(
            (gc.qkv_width, 1, gc.linear_conv_kernel_dim), seed=seed + 5, std=0.035
        ),
        "A_log": (torch.rand((gc.linear_num_value_heads,), generator=gen, dtype=torch.float32) * 1.2 - 0.8).to(
            torch.bfloat16
        ),
        "dt_bias": (
            torch.rand((gc.linear_num_value_heads,), generator=gen, dtype=torch.float32) * 0.4 - 0.2
        ).to(torch.bfloat16),
        "norm.weight": (
            1.0 + torch.randn((gc.linear_value_head_dim,), generator=gen, dtype=torch.float32) * 0.05
        ).to(torch.bfloat16),
        "out_proj.weight": _randn_bf16((gc.hidden_size, gc.value_width), seed=seed + 6, std=v_scale),
    }
    return validate_gdn_layer_weights(raw, gc, strict_bf16=True)


def _make_realistic_attn(cfg: Qwen38FullConfig, *, seed: int) -> FullAttnLayerWeights:
    return make_synthetic_full_attn_weights(cfg, seed=seed)


def _make_realistic_gdn_layer(cfg: Qwen38FullConfig, *, seed: int) -> GdnDecoderLayerWeights:
    return GdnDecoderLayerWeights(
        norms=_make_realistic_norms(cfg, seed=seed),
        linear_attn=_make_realistic_gdn(cfg, seed=seed + 10),
        mlp=_make_realistic_mlp(cfg, seed=seed + 20),
    )


def _make_realistic_attn_layer(cfg: Qwen38FullConfig, *, seed: int) -> AttnDecoderLayerWeights:
    return AttnDecoderLayerWeights(
        norms=_make_realistic_norms(cfg, seed=seed),
        self_attn=_make_realistic_attn(cfg, seed=seed + 10),
        mlp=_make_realistic_mlp(cfg, seed=seed + 20),
    )


def _assert_metrics(
    actual: torch.Tensor,
    golden: torch.Tensor,
    *,
    mode: str,
    label: str,
) -> dict[str, Any]:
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

    m = eval_tensor_metrics(
        actual,
        golden,
        rtol=t.rtol,
        atol=t.atol,
        max_rel_l2=max_rel_l2,
        min_cos_sim=min_cos,
    )
    assert m["nan_inf_count"] == 0, f"{label}: NaN/Inf detected: {m}"
    assert m["passed"] is True, f"{label} ({mode}) failed FROZEN_P2_THRESHOLDS: {m}"
    return m


# ---------------------------------------------------------------------------
# CPU Contract Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_decoder_layers_cpu_contracts_and_guards() -> None:
    from tests.p2.test_weights_p2_cpu import _CpuFakeWorker

    target = BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0)
    backend = PyPTOBackend(target=target, worker_factory=_CpuFakeWorker, save_kernels=False)
    try:
        with pytest.raises(UnsupportedShapeError, match="64"):
            PyPTOGdnSharedExecutor(backend, QWEN3_8_27B_FULL_CONFIG, prefill_chunk_tokens=128)
        with pytest.raises(UnsupportedShapeError, match="64"):
            PyPTODecoderLayerRunner(backend, QWEN3_8_27B_FULL_CONFIG, prefill_chunk_tokens=128)
    finally:
        backend.close()


@pytest.mark.cpu
def test_decoder_layers_cpu_hybrid_state_validation_and_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.p2.test_weights_p2_cpu import _make_cpu_contract_backend

    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    runner = PyPTODecoderLayerRunner(backend, QWEN3_8_27B_FULL_CONFIG, max_seq=160)
    try:
        runner.prepare(prefill=True, decode=True)
        assert runner.registered_program_count() <= 30
        assert runner.registered_program_count() < MAX_REGISTERED_CALLABLE_IDS

        state = runner.alloc_model_state(
            ("linear_attention", "linear_attention", "linear_attention", "full_attention"),
            max_seq=160,
        )
        assert len(state.gdn_conv_states) == 3
        assert len(state.attn_k_caches) == 1
        assert state.seq_pos == 0
        assert state.is_valid is True
        runner.reset_model_state(state)
        runner.free_model_state(state)
        assert state.is_valid is False
    finally:
        runner.close()
        backend.close()


# ---------------------------------------------------------------------------
# Ascend950 PR Card 0 NPU Tests
# ---------------------------------------------------------------------------


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_real_layer0_gdn_decoder_layer(tmp_path: Path) -> None:
    pt_path, manifest_path = _resolve_cached_layer0_paths()
    if not pt_path.is_file():
        pytest.skip(f"Cached Layer 0 GDN weights not found at {pt_path}")

    cfg = QWEN3_8_27B_FULL_CONFIG
    real_gdn = load_cached_layer0_gdn_weights(pt_path, manifest_path, cfg=cfg)
    # Synthetic norms (1+w ~ 0.25 matching P1 real_layer0 GDN input scale until Gate 1 real norms) + synthetic MLP
    l0_norms = DecoderLayerNormWeights(
        input_layernorm=(-0.75 + _randn_bf16((cfg.hidden_size,), seed=1001, std=0.05).float()).to(
            torch.bfloat16
        ),
        post_attention_layernorm=_randn_bf16((cfg.hidden_size,), seed=1002, std=0.05),
    )
    layer0_w = GdnDecoderLayerWeights(
        norms=l0_norms,
        linear_attn=real_gdn,
        mlp=_make_realistic_mlp(cfg, seed=1002),
    )

    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTODecoderLayerRunner(backend, cfg, prefill_chunk_tokens=64, max_seq=192)
    report: dict[str, Any] = {"weight_source": str(pt_path), "cases": {}}
    try:
        runner.prepare(prefill=True, decode=True)
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        report["callable_count_after_prepare"] = runner.registered_program_count()
        report["aicpu_dlopen_count_after_prepare"] = dlopen_base
        assert runner.registered_program_count() <= 30
        assert runner.registered_program_count() < MAX_REGISTERED_CALLABLE_IDS

        res_l0 = alloc_decoder_layer_weights(backend, layer0_w, cfg)
        try:
            for t_len, n_decode in ((1, 2), (17, 4), (64, 4), (130, 4)):
                x_pre = _randn_bf16((t_len, cfg.hidden_size), seed=1100 + t_len, std=0.25)
                x_decs = [
                    _randn_bf16((1, cfg.hidden_size), seed=1200 + t_len * 10 + s, std=0.25)
                    for s in range(n_decode)
                ]
                runner.gdn_executor.reset_layer_state(0)

                g_pre, g_state = gdn_decoder_layer_prefill(
                    x_pre,
                    layer0_w,
                    cfg,
                    GdnRequestState.zeros(cfg.gdn_config),
                    gdn_compute_dtype=torch.float64,
                    mlp_compute_dtype=torch.float32,
                )
                a_pre, res_pre = runner.run_gdn_layer_prefill(
                    x_pre, res_l0, layer_idx=0, return_device_buffer=False
                )
                assert isinstance(a_pre, torch.Tensor)
                m_pre = _assert_metrics(
                    a_pre,
                    g_pre,
                    mode="decode" if t_len == 1 else "prefill",
                    label=f"L0_GDN_prefill_T{t_len}",
                )

                dec_metrics: list[dict[str, Any]] = []
                for step_idx, xd in enumerate(x_decs):
                    g_dec, g_state = gdn_decoder_layer_decode_step(
                        xd,
                        layer0_w,
                        cfg,
                        g_state,
                        gdn_compute_dtype=torch.float64,
                        mlp_compute_dtype=torch.float32,
                    )
                    a_dec, _ = runner.run_gdn_layer_decode_step(
                        xd, res_l0, layer_idx=0, return_device_buffer=False
                    )
                    assert isinstance(a_dec, torch.Tensor)
                    dec_metrics.append(
                        _assert_metrics(
                            a_dec,
                            g_dec,
                            mode="decode",
                            label=f"L0_GDN_T{t_len}_dec_{step_idx}",
                        )
                    )

                snap = runner.gdn_executor.get_layer_state(0)
                m_conv = _assert_metrics(
                    snap.conv_state,
                    g_state.conv_state,
                    mode="multi_step",
                    label=f"L0_GDN_T{t_len}_conv_state",
                )
                m_rec = _assert_metrics(
                    snap.recurrent_state,
                    g_state.recurrent_state,
                    mode="multi_step",
                    label=f"L0_GDN_T{t_len}_recurrent_state",
                )
                report["cases"][f"T{t_len}"] = {
                    "prefill": m_pre,
                    "decode_steps": dec_metrics,
                    "conv_state": m_conv,
                    "recurrent_state": m_rec,
                    "dlopen_count": int(res_pre.metadata["aicpu_dlopen_count"]),
                }
                assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        finally:
            free_resident_layer_weights(backend, res_l0)
    finally:
        runner.close()
        backend.close()
        (ev_dir / "l0_gdn_decoder_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_synthetic_layer3_attn_decoder_layer(tmp_path: Path) -> None:
    cfg = QWEN3_8_27B_FULL_CONFIG
    layer3_w = _make_realistic_attn_layer(cfg, seed=2001)
    max_seq = 192

    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTODecoderLayerRunner(backend, cfg, prefill_chunk_tokens=64, max_seq=max_seq)
    report: dict[str, Any] = {"weight_source": "synthetic_make_synthetic_weights", "cases": {}}
    try:
        runner.prepare(prefill=True, decode=True, max_seq=max_seq)
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        res_l3 = alloc_decoder_layer_weights(backend, layer3_w, cfg)
        kv_shape = (max_seq, cfg.num_key_value_heads, cfg.head_dim)
        k_buf = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
        v_buf = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))

        try:
            for t_len, n_decode in ((1, 2), (17, 4), (64, 4), (130, 4)):
                backend.reset_buffer(k_buf, 0.0)
                backend.reset_buffer(v_buf, 0.0)
                kc_gold = torch.zeros(kv_shape, dtype=torch.bfloat16)
                vc_gold = torch.zeros(kv_shape, dtype=torch.bfloat16)

                x_pre = _randn_bf16((t_len, cfg.hidden_size), seed=2100 + t_len, std=0.25)
                x_decs = [
                    _randn_bf16((1, cfg.hidden_size), seed=2200 + t_len * 10 + s, std=0.25)
                    for s in range(n_decode)
                ]

                g_pre, kc_gold, vc_gold = attn_decoder_layer_prefill(
                    x_pre, layer3_w, cfg, kc_gold, vc_gold, seq_pos=0, compute_dtype=torch.float32
                )
                a_pre, _ = runner.run_attn_layer_prefill(
                    x_pre, res_l3, k_buf, v_buf, seq_pos=0, return_device_buffer=False
                )
                assert isinstance(a_pre, torch.Tensor)
                m_pre = _assert_metrics(
                    a_pre,
                    g_pre,
                    mode="decode" if t_len == 1 else "prefill",
                    label=f"L3_Attn_prefill_T{t_len}",
                )

                dec_metrics: list[dict[str, Any]] = []
                for step_idx, xd in enumerate(x_decs):
                    pos = t_len + step_idx
                    g_dec, kc_gold, vc_gold = attn_decoder_layer_decode_step(
                        xd, layer3_w, cfg, kc_gold, vc_gold, seq_pos=pos, compute_dtype=torch.float32
                    )
                    a_dec, _ = runner.run_attn_layer_decode_step(
                        xd, res_l3, k_buf, v_buf, seq_pos=pos, return_device_buffer=False
                    )
                    assert isinstance(a_dec, torch.Tensor)
                    dec_metrics.append(
                        _assert_metrics(
                            a_dec,
                            g_dec,
                            mode="decode",
                            label=f"L3_Attn_T{t_len}_dec_pos{pos}",
                        )
                    )

                total_len = t_len + n_decode
                k_act = backend.copy_d2h(k_buf)
                v_act = backend.copy_d2h(v_buf)
                assert isinstance(k_act, torch.Tensor) and isinstance(v_act, torch.Tensor)
                assert int(torch.count_nonzero(k_act[total_len:]).item()) == 0
                assert int(torch.count_nonzero(v_act[total_len:]).item()) == 0
                m_k = _assert_metrics(
                    k_act[:total_len], kc_gold[:total_len], mode="multi_step", label=f"L3_k_cache_T{t_len}"
                )
                m_v = _assert_metrics(
                    v_act[:total_len], vc_gold[:total_len], mode="multi_step", label=f"L3_v_cache_T{t_len}"
                )
                report["cases"][f"T{t_len}"] = {
                    "prefill": m_pre,
                    "decode_steps": dec_metrics,
                    "k_cache": m_k,
                    "v_cache": m_v,
                }
                assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        finally:
            backend.free_buffer(k_buf)
            backend.free_buffer(v_buf)
            free_resident_layer_weights(backend, res_l3)
    finally:
        runner.close()
        backend.close()
        (ev_dir / "l3_attn_decoder_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_synthetic_llla_4layer_hybrid_prefill_decode_reset_isolation(tmp_path: Path) -> None:
    """Synthetic 4-layer LLLA hybrid test: Prefill (T=17,64,130) + 16 Decode steps + Reset + Req2."""
    cfg = QWEN3_8_27B_FULL_CONFIG
    llla_types = ("linear_attention", "linear_attention", "linear_attention", "full_attention")
    max_seq = 192

    host_layers = (
        _make_realistic_gdn_layer(cfg, seed=3000),
        _make_realistic_gdn_layer(cfg, seed=3100),
        _make_realistic_gdn_layer(cfg, seed=3200),
        _make_realistic_attn_layer(cfg, seed=3300),
    )

    def _golden_llla_prefill(
        x_in: torch.Tensor,
        gdn_states: list[GdnRequestState],
        kc: torch.Tensor,
        vc: torch.Tensor,
        seq_pos: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        cur = x_in
        per_layer_out: list[torch.Tensor] = []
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
            per_layer_out.append(cur)
        return cur, per_layer_out, kc, vc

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
    report: dict[str, Any] = {
        "model_label": "synthetic_4layer_LLLA_conv1d_0.035",
        "cases": {},
    }

    try:
        runner.prepare(prefill=True, decode=True, max_seq=max_seq)
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        cid_count = runner.registered_program_count()
        report["registered_program_count"] = cid_count
        report["aicpu_dlopen_count_base"] = dlopen_base
        assert cid_count <= 30
        assert cid_count < MAX_REGISTERED_CALLABLE_IDS

        res_layers = tuple(alloc_decoder_layer_weights(backend, lw, cfg) for lw in host_layers)
        state = runner.alloc_model_state(llla_types, max_seq=max_seq)
        try:
            # 1. T=17 Prefill check
            x17 = _randn_bf16((17, cfg.hidden_size), seed=3401, std=0.25)
            g_st17 = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
            kc17 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc17 = torch.zeros_like(kc17)
            g_out17, _, kc17, vc17 = _golden_llla_prefill(x17, g_st17, kc17, vc17, seq_pos=0)
            a_out17, res17 = runner.prefill_layers(x17, res_layers, state)
            assert isinstance(a_out17, torch.Tensor)
            assert res17.metadata["inter_layer_h2d_bytes"] == 0
            assert res17.metadata["inter_layer_d2h_bytes"] == 0
            report["cases"]["prefill_T17"] = _assert_metrics(
                a_out17, g_out17, mode="prefill", label="LLLA_T17"
            )

            # 2. Reset -> T=64 pure device-buffer residency check (h2d == 0, d2h == 0)
            runner.reset_model_state(state)
            x64 = _randn_bf16((64, cfg.hidden_size), seed=3402, std=0.25)
            g_st64 = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
            kc64 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc64 = torch.zeros_like(kc64)
            g_out64, _, kc64, vc64 = _golden_llla_prefill(x64, g_st64, kc64, vc64, seq_pos=0)

            dev_in64 = backend.alloc_buffer(
                BufferSpec((64, cfg.hidden_size), "bf16", "io"), init_data=x64
            )
            try:
                pre_h2d = int(backend.stats()["h2d_bytes"])
                pre_d2h = int(backend.stats()["d2h_bytes"])
                dev_out64, res64 = runner.prefill_layers(
                    dev_in64, res_layers, state, return_device_buffer=True
                )
                post_h2d = int(backend.stats()["h2d_bytes"])
                post_d2h = int(backend.stats()["d2h_bytes"])
                assert post_h2d - pre_h2d == 0, "Expected 0 H2D bytes for resident 64-token chunk"
                assert post_d2h - pre_d2h == 0, "Expected 0 D2H bytes for resident 64-token chunk"
                assert res64.copy_bytes_h2d == 0
                assert res64.copy_bytes_d2h == 0
                assert res64.metadata["inter_layer_h2d_bytes"] == 0
                assert res64.metadata["inter_layer_d2h_bytes"] == 0
                host_out64 = backend.copy_d2h(dev_out64)
                assert isinstance(host_out64, torch.Tensor)
                report["cases"]["prefill_T64_device_resident"] = _assert_metrics(
                    host_out64, g_out64, mode="prefill", label="LLLA_T64_resident"
                )
            finally:
                backend.free_buffer(dev_in64)

            # 3. Reset -> Request 1: T=130 Prefill + 16 Continuous Decode Steps
            runner.reset_model_state(state)
            x130 = _randn_bf16((130, cfg.hidden_size), seed=3500, std=0.25)
            x16_dec = [_randn_bf16((1, cfg.hidden_size), seed=3600 + s, std=0.25) for s in range(16)]
            g_st_r1 = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
            kc_r1 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc_r1 = torch.zeros_like(kc_r1)

            g_out130, _, kc_r1, vc_r1 = _golden_llla_prefill(x130, g_st_r1, kc_r1, vc_r1, seq_pos=0)
            a_out130, res130 = runner.prefill_layers(x130, res_layers, state)
            assert isinstance(a_out130, torch.Tensor)
            assert state.seq_pos == 130
            assert res130.metadata["inter_layer_h2d_bytes"] == 0
            assert res130.metadata["inter_layer_d2h_bytes"] == 0
            report["cases"]["req1_prefill_T130"] = _assert_metrics(
                a_out130, g_out130, mode="prefill", label="LLLA_req1_T130"
            )

            r1_dec_metrics: list[dict[str, Any]] = []
            for step_idx, xd in enumerate(x16_dec):
                pos = 130 + step_idx
                g_d, kc_r1, vc_r1 = _golden_llla_decode_step(xd, g_st_r1, kc_r1, vc_r1, seq_pos=pos)
                a_d, dec_res = runner.decode_step_layers(xd, res_layers, state)
                assert isinstance(a_d, torch.Tensor)
                assert dec_res.metadata["inter_layer_h2d_bytes"] == 0
                assert dec_res.metadata["inter_layer_d2h_bytes"] == 0
                r1_dec_metrics.append(
                    _assert_metrics(a_d, g_d, mode="decode", label=f"LLLA_req1_dec_pos{pos}")
                )
            assert state.seq_pos == 146

            snap_r1 = runner.snapshot_model_state(state)
            state_metrics_r1: dict[str, Any] = {}
            for g_idx in range(3):
                state_metrics_r1[f"gdn_L{g_idx}_conv"] = _assert_metrics(
                    snap_r1.conv_states[g_idx],
                    g_st_r1[g_idx].conv_state,
                    mode="multi_step",
                    label=f"LLLA_req1_L{g_idx}_conv",
                )
                state_metrics_r1[f"gdn_L{g_idx}_rec"] = _assert_metrics(
                    snap_r1.recurrent_states[g_idx],
                    g_st_r1[g_idx].recurrent_state,
                    mode="multi_step",
                    label=f"LLLA_req1_L{g_idx}_rec",
                )
            state_metrics_r1["attn_L3_k_cache"] = _assert_metrics(
                snap_r1.k_caches[3][:146], kc_r1[:146], mode="multi_step", label="LLLA_req1_L3_k"
            )
            state_metrics_r1["attn_L3_v_cache"] = _assert_metrics(
                snap_r1.v_caches[3][:146], vc_r1[:146], mode="multi_step", label="LLLA_req1_L3_v"
            )
            assert int(torch.count_nonzero(snap_r1.k_caches[3][146:]).item()) == 0
            assert int(torch.count_nonzero(snap_r1.v_caches[3][146:]).item()) == 0
            report["cases"]["req1_decode_16"] = r1_dec_metrics
            report["cases"]["req1_states"] = state_metrics_r1

            # 4. Reset -> Request 2 Isolation (different inputs, zero bleed from Request 1)
            runner.reset_model_state(state)
            assert state.seq_pos == 0
            x_r2 = _randn_bf16((17, cfg.hidden_size), seed=3700, std=0.25)
            x_r2_dec = [_randn_bf16((1, cfg.hidden_size), seed=3800 + s, std=0.25) for s in range(4)]
            g_st_r2 = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
            kc_r2 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc_r2 = torch.zeros_like(kc_r2)

            g_out_r2, _, kc_r2, vc_r2 = _golden_llla_prefill(x_r2, g_st_r2, kc_r2, vc_r2, seq_pos=0)
            a_out_r2, _ = runner.prefill_layers(x_r2, res_layers, state)
            assert isinstance(a_out_r2, torch.Tensor)
            report["cases"]["req2_prefill_T17"] = _assert_metrics(
                a_out_r2, g_out_r2, mode="prefill", label="LLLA_req2_T17"
            )
            r2_dec_metrics: list[dict[str, Any]] = []
            for step_idx, xd in enumerate(x_r2_dec):
                pos = 17 + step_idx
                g_d, kc_r2, vc_r2 = _golden_llla_decode_step(xd, g_st_r2, kc_r2, vc_r2, seq_pos=pos)
                a_d, _ = runner.decode_step_layers(xd, res_layers, state)
                assert isinstance(a_d, torch.Tensor)
                r2_dec_metrics.append(
                    _assert_metrics(a_d, g_d, mode="decode", label=f"LLLA_req2_dec_pos{pos}")
                )
            report["cases"]["req2_decode_4"] = r2_dec_metrics

            # 5. Overflow error invalidates state and reset recovers
            with pytest.raises(UnsupportedShapeError, match="capacity overflow"):
                runner.prefill_layers(
                    _randn_bf16((max_seq, cfg.hidden_size), seed=3900, std=0.1), res_layers, state
                )
            assert state.is_valid is False
            with pytest.raises(BackendError, match="invalidated"):
                runner.decode_step_layers(x_r2_dec[0], res_layers, state)
            runner.reset_model_state(state)
            assert state.is_valid is True
            assert state.seq_pos == 0

            dlopen_final = int(backend.stats()["aicpu_dlopen_count"])
            report["aicpu_dlopen_count_final"] = dlopen_final
            assert dlopen_final == dlopen_base
        finally:
            runner.free_model_state(state)
            for lw in res_layers:
                free_resident_layer_weights(backend, lw)
    finally:
        runner.close()
        backend.close()
        (ev_dir / "llla_4layer_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
