"""Ascend950 (A5) real-weight verification tests for P2.0 Option B (Real Layers 0-3 & LLLA)."""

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
    load_p2_layer_slice_weights,
)
from ail.backends.pypto.decoder_layer import (
    PyPTODecoderLayerRunner,
    alloc_decoder_layer_weights,
)
from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.contracts.backend import BackendTarget, BufferSpec
from ail.contracts.errors import BackendError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import FROZEN_P2_THRESHOLDS, QWEN3_8_27B_FULL_CONFIG
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_tensor_metrics,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
)
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.weights import QWEN3_8_27B_BF16_REVISION
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]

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


def _resolve_p2_weights_dir() -> Path:
    env_dir = os.environ.get("AIL_GDN_WEIGHTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for root in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        cand = root / ".ail_weights" / "qwen3_8_27b"
        if (cand / "linear_attn_layer0.pt").is_file():
            return cand
    return REPO_ROOT.parent / ".ail_weights" / "qwen3_8_27b"


def _require_option_b_weights_dir() -> Path:
    weights_dir = _resolve_p2_weights_dir()
    missing = [name for name in _REQUIRED_OPTION_B_FILES if not (weights_dir / name).is_file()]
    if missing:
        pytest.skip(
            f"P2 Option B real Layer 0-3 weights not found at {weights_dir} (missing: {missing[:4]})"
        )
    return weights_dir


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
    out = base / "p2_m3_real"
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
        max_mismatch_ratio=t.real_bf16_max_mismatch_ratio,
    )
    print(
        f"[M3_REAL_METRIC] {label} ({mode}): "
        f"mismatch={m['mismatch_count']}/{m['numel']} "
        f"(ratio={m['mismatch_ratio']:.6f}, limit={m['max_mismatch_ratio']:.6f}), "
        f"rel_l2={m['rel_l2']:.6f}, cos_sim={m['cos_sim']:.8f}, max_abs={m['max_abs']:.6g}"
    )
    assert m["nan_inf_count"] == 0, f"{label}: NaN/Inf detected: {m}"
    assert m["passed"] is True, f"{label} ({mode}) failed FROZEN_P2_THRESHOLDS: {m}"
    return m


@pytest.mark.npu
@pytest.mark.requires_p2_weights
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_real_layer0_full_gdn_decoder_layer(tmp_path: Path) -> None:
    weights_dir = _require_option_b_weights_dir()
    cfg = QWEN3_8_27B_FULL_CONFIG
    loaded = load_p2_layer_slice_weights(
        weights_dir,
        layer_indices=(0,),
        cfg=cfg,
        expected_revision=QWEN3_8_27B_BF16_REVISION,
        verify_cached_sha256=True,
    )
    layer0_w = loaded[0]
    assert isinstance(layer0_w, GdnDecoderLayerWeights)

    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTODecoderLayerRunner(backend, cfg, prefill_chunk_tokens=64, max_seq=192)
    report: dict[str, Any] = {
        "weight_source": f"{weights_dir} (real Layer 0: linear_attn_layer0.pt + layer0_norms.pt + layer0_mlp.pt)",
        "revision": QWEN3_8_27B_BF16_REVISION,
        "cases": {},
    }
    try:
        runner.prepare(prefill=True, decode=True)
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        cid_count = runner.registered_program_count()
        report["registered_program_count"] = cid_count
        report["aicpu_dlopen_count_base"] = dlopen_base
        assert cid_count <= 29
        assert cid_count < MAX_REGISTERED_CALLABLE_IDS
        assert dlopen_base == cid_count

        res_l0 = alloc_decoder_layer_weights(backend, layer0_w, cfg)
        try:
            for t_len, n_decode in ((1, 16), (17, 16), (64, 16), (130, 16)):
                x_pre = _randn_bf16((t_len, cfg.hidden_size), seed=4100 + t_len, std=0.25)
                x_decs = [
                    _randn_bf16((1, cfg.hidden_size), seed=4200 + t_len * 20 + s, std=0.25)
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
                    label=f"Real_L0_GDN_prefill_T{t_len}",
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
                            label=f"Real_L0_GDN_T{t_len}_dec_{step_idx}",
                        )
                    )

                snap = runner.gdn_executor.get_layer_state(0)
                m_conv = _assert_metrics(
                    snap.conv_state,
                    g_state.conv_state,
                    mode="multi_step",
                    label=f"Real_L0_GDN_T{t_len}_conv_state",
                )
                m_rec = _assert_metrics(
                    snap.recurrent_state,
                    g_state.recurrent_state,
                    mode="multi_step",
                    label=f"Real_L0_GDN_T{t_len}_recurrent_state",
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
        (ev_dir / "real_l0_gdn_decoder_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


@pytest.mark.npu
@pytest.mark.requires_p2_weights
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_real_layer3_full_attn_decoder_layer(tmp_path: Path) -> None:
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

    max_seq = 192
    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTODecoderLayerRunner(backend, cfg, prefill_chunk_tokens=64, max_seq=max_seq)
    report: dict[str, Any] = {
        "weight_source": f"{weights_dir} (real Layer 3: layer3.pt)",
        "revision": QWEN3_8_27B_BF16_REVISION,
        "cases": {},
    }
    try:
        runner.prepare(prefill=True, decode=True, max_seq=max_seq)
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        cid_count = runner.registered_program_count()
        report["registered_program_count"] = cid_count
        report["aicpu_dlopen_count_base"] = dlopen_base
        assert cid_count <= 29
        assert cid_count < MAX_REGISTERED_CALLABLE_IDS
        assert dlopen_base == cid_count

        res_l3 = alloc_decoder_layer_weights(backend, layer3_w, cfg)
        kv_shape = (max_seq, cfg.num_key_value_heads, cfg.head_dim)
        k_buf = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))
        v_buf = backend.alloc_buffer(BufferSpec(kv_shape, "bf16", "state", zero_init=True))

        try:
            for t_len, n_decode in ((1, 16), (17, 16), (64, 16), (130, 16)):
                backend.reset_buffer(k_buf, 0.0)
                backend.reset_buffer(v_buf, 0.0)
                kc_gold = torch.zeros(kv_shape, dtype=torch.bfloat16)
                vc_gold = torch.zeros(kv_shape, dtype=torch.bfloat16)

                x_pre = _randn_bf16((t_len, cfg.hidden_size), seed=5100 + t_len, std=0.25)
                x_decs = [
                    _randn_bf16((1, cfg.hidden_size), seed=5200 + t_len * 20 + s, std=0.25)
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
                    label=f"Real_L3_Attn_prefill_T{t_len}",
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
                            label=f"Real_L3_Attn_T{t_len}_dec_pos{pos}",
                        )
                    )

                total_len = t_len + n_decode
                k_act = backend.copy_d2h(k_buf)
                v_act = backend.copy_d2h(v_buf)
                assert isinstance(k_act, torch.Tensor) and isinstance(v_act, torch.Tensor)
                assert int(torch.count_nonzero(k_act[total_len:]).item()) == 0
                assert int(torch.count_nonzero(v_act[total_len:]).item()) == 0
                m_k = _assert_metrics(
                    k_act[:total_len],
                    kc_gold[:total_len],
                    mode="multi_step",
                    label=f"Real_L3_k_cache_T{t_len}",
                )
                m_v = _assert_metrics(
                    v_act[:total_len],
                    vc_gold[:total_len],
                    mode="multi_step",
                    label=f"Real_L3_v_cache_T{t_len}",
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
        (ev_dir / "real_l3_attn_decoder_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


@pytest.mark.npu
@pytest.mark.requires_p2_weights
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_real_llla_4layer_hybrid_prefill_decode_reset_isolation(tmp_path: Path) -> None:
    """Real independent Layers 0-3 LLLA verification: T=17, T=64 resident, T=130 + 16 decode + Reset + Req2."""
    weights_dir = _require_option_b_weights_dir()
    cfg = QWEN3_8_27B_FULL_CONFIG
    llla_types = ("linear_attention", "linear_attention", "linear_attention", "full_attention")
    max_seq = 192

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
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        cur = x_t
        per_layer_out: list[torch.Tensor] = []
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
            per_layer_out.append(cur)
        return cur, per_layer_out, kc, vc

    ev_dir = _resolve_evidence_dir(tmp_path)
    backend = _make_npu_backend(ev_dir)
    runner = PyPTODecoderLayerRunner(backend, cfg, prefill_chunk_tokens=64, max_seq=max_seq)
    report: dict[str, Any] = {
        "model_label": "real_4layer_LLLA_independent_weights_L0_L1_L2_L3",
        "weight_source": str(weights_dir),
        "revision": QWEN3_8_27B_BF16_REVISION,
        "cases": {},
    }

    try:
        runner.prepare(prefill=True, decode=True, max_seq=max_seq)
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        cid_count = runner.registered_program_count()
        report["registered_program_count"] = cid_count
        report["aicpu_dlopen_count_base"] = dlopen_base
        assert cid_count <= 29
        assert cid_count < MAX_REGISTERED_CALLABLE_IDS
        assert dlopen_base == cid_count

        res_layers = tuple(alloc_decoder_layer_weights(backend, lw, cfg) for lw in host_layers)
        state = runner.alloc_model_state(llla_types, max_seq=max_seq)
        try:
            # 1. T=17 Prefill (final L3 + per-layer L0, L1, L2, L3)
            x17 = _randn_bf16((17, cfg.hidden_size), seed=6401, std=0.25)
            g_st17 = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
            kc17 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc17 = torch.zeros_like(kc17)
            g_out17, g_per_layer17, kc17, vc17 = _golden_llla_prefill(
                x17, g_st17, kc17, vc17, seq_pos=0
            )
            a_out17, res17 = runner.prefill_layers(x17, res_layers, state)
            assert isinstance(a_out17, torch.Tensor)
            assert res17.metadata["inter_layer_h2d_bytes"] == 0
            assert res17.metadata["inter_layer_d2h_bytes"] == 0
            per_layer_t17: dict[str, Any] = {}
            for k in (1, 2, 3):
                st_k = runner.alloc_model_state(llla_types[:k], max_seq=max_seq)
                try:
                    ak, rk = runner.prefill_layers(x17, res_layers[:k], st_k)
                    assert isinstance(ak, torch.Tensor)
                    assert rk.metadata["inter_layer_h2d_bytes"] == 0
                    assert rk.metadata["inter_layer_d2h_bytes"] == 0
                    per_layer_t17[f"L{k - 1}"] = _assert_metrics(
                        ak, g_per_layer17[k - 1], mode="prefill", label=f"Real_LLLA_T17_L{k - 1}"
                    )
                finally:
                    runner.free_model_state(st_k)
            per_layer_t17["L3"] = _assert_metrics(
                a_out17, g_out17, mode="prefill", label="Real_LLLA_T17_L3"
            )
            report["cases"]["prefill_T17"] = per_layer_t17["L3"]
            report["cases"]["prefill_T17_per_layer"] = per_layer_t17

            # 2. Reset -> T=64 device-resident prefill (h2d == 0, d2h == 0)
            runner.reset_model_state(state)
            x64 = _randn_bf16((64, cfg.hidden_size), seed=6402, std=0.25)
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
                assert post_h2d - pre_h2d == 0
                assert post_d2h - pre_d2h == 0
                assert res64.copy_bytes_h2d == 0
                assert res64.copy_bytes_d2h == 0
                assert res64.metadata["inter_layer_h2d_bytes"] == 0
                assert res64.metadata["inter_layer_d2h_bytes"] == 0
                host_out64 = backend.copy_d2h(dev_out64)
                assert isinstance(host_out64, torch.Tensor)
                report["cases"]["prefill_T64_device_resident"] = _assert_metrics(
                    host_out64, g_out64, mode="prefill", label="Real_LLLA_T64_resident"
                )
            finally:
                backend.free_buffer(dev_in64)

            # 3. Reset -> Request 1: T=130 Prefill + 16 Continuous Decode Steps + Per-Layer L0..L3
            runner.reset_model_state(state)
            x130 = _randn_bf16((130, cfg.hidden_size), seed=6500, std=0.25)
            x16_dec = [_randn_bf16((1, cfg.hidden_size), seed=6600 + s, std=0.25) for s in range(16)]
            g_st_r1 = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
            kc_r1 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc_r1 = torch.zeros_like(kc_r1)

            g_out130, g_per_layer130, kc_r1, vc_r1 = _golden_llla_prefill(
                x130, g_st_r1, kc_r1, vc_r1, seq_pos=0
            )
            a_out130, res130 = runner.prefill_layers(x130, res_layers, state)
            assert isinstance(a_out130, torch.Tensor)
            assert state.seq_pos == 130
            assert res130.metadata["inter_layer_h2d_bytes"] == 0
            assert res130.metadata["inter_layer_d2h_bytes"] == 0
            report["cases"]["req1_prefill_T130"] = _assert_metrics(
                a_out130, g_out130, mode="prefill", label="Real_LLLA_req1_T130_L3"
            )

            r1_dec_metrics: list[dict[str, Any]] = []
            g_dec_per_layer: list[list[torch.Tensor]] = []
            for step_idx, xd in enumerate(x16_dec):
                pos = 130 + step_idx
                g_d, g_layers_d, kc_r1, vc_r1 = _golden_llla_decode_step(
                    xd, g_st_r1, kc_r1, vc_r1, seq_pos=pos
                )
                g_dec_per_layer.append(g_layers_d)
                a_d, dec_res = runner.decode_step_layers(xd, res_layers, state)
                assert isinstance(a_d, torch.Tensor)
                assert dec_res.metadata["inter_layer_h2d_bytes"] == 0
                assert dec_res.metadata["inter_layer_d2h_bytes"] == 0
                r1_dec_metrics.append(
                    _assert_metrics(a_d, g_d, mode="decode", label=f"Real_LLLA_req1_dec_pos{pos}_L3")
                )
            assert state.seq_pos == 146

            # Check per-layer L0, L1, L2 hidden states on T=130 prefill and all 16 decode steps
            per_layer_req1: dict[str, Any] = {
                "prefill_T130": {"L3": report["cases"]["req1_prefill_T130"]},
                "decode_step15": {"L3": r1_dec_metrics[-1]},
                "decode_16_max_rel_l2": {"L3": max(m["rel_l2"] for m in r1_dec_metrics)},
                "decode_16_min_cos_sim": {"L3": min(m["cos_sim"] for m in r1_dec_metrics)},
            }
            for k in (1, 2, 3):
                st_k = runner.alloc_model_state(llla_types[:k], max_seq=max_seq)
                try:
                    ak_pre, rk_pre = runner.prefill_layers(x130, res_layers[:k], st_k)
                    assert isinstance(ak_pre, torch.Tensor)
                    assert rk_pre.metadata["inter_layer_h2d_bytes"] == 0
                    assert rk_pre.metadata["inter_layer_d2h_bytes"] == 0
                    per_layer_req1["prefill_T130"][f"L{k - 1}"] = _assert_metrics(
                        ak_pre,
                        g_per_layer130[k - 1],
                        mode="prefill",
                        label=f"Real_LLLA_req1_T130_L{k - 1}",
                    )
                    dec_k_metrics: list[dict[str, Any]] = []
                    for step_idx, xd in enumerate(x16_dec):
                        ak_d, rk_d = runner.decode_step_layers(xd, res_layers[:k], st_k)
                        assert isinstance(ak_d, torch.Tensor)
                        assert rk_d.metadata["inter_layer_h2d_bytes"] == 0
                        assert rk_d.metadata["inter_layer_d2h_bytes"] == 0
                        dec_k_metrics.append(
                            _assert_metrics(
                                ak_d,
                                g_dec_per_layer[step_idx][k - 1],
                                mode="decode",
                                label=f"Real_LLLA_req1_dec_pos{130 + step_idx}_L{k - 1}",
                            )
                        )
                    per_layer_req1["decode_step15"][f"L{k - 1}"] = dec_k_metrics[-1]
                    per_layer_req1["decode_16_max_rel_l2"][f"L{k - 1}"] = max(
                        m["rel_l2"] for m in dec_k_metrics
                    )
                    per_layer_req1["decode_16_min_cos_sim"][f"L{k - 1}"] = min(
                        m["cos_sim"] for m in dec_k_metrics
                    )
                finally:
                    runner.free_model_state(st_k)
            report["cases"]["req1_per_layer"] = per_layer_req1

            snap_r1 = runner.snapshot_model_state(state)
            state_metrics_r1: dict[str, Any] = {}
            for g_idx in range(3):
                state_metrics_r1[f"gdn_L{g_idx}_conv"] = _assert_metrics(
                    snap_r1.conv_states[g_idx],
                    g_st_r1[g_idx].conv_state,
                    mode="multi_step",
                    label=f"Real_LLLA_req1_L{g_idx}_conv",
                )
                state_metrics_r1[f"gdn_L{g_idx}_rec"] = _assert_metrics(
                    snap_r1.recurrent_states[g_idx],
                    g_st_r1[g_idx].recurrent_state,
                    mode="multi_step",
                    label=f"Real_LLLA_req1_L{g_idx}_rec",
                )
            state_metrics_r1["attn_L3_k_cache"] = _assert_metrics(
                snap_r1.k_caches[3][:146], kc_r1[:146], mode="multi_step", label="Real_LLLA_req1_L3_k"
            )
            state_metrics_r1["attn_L3_v_cache"] = _assert_metrics(
                snap_r1.v_caches[3][:146], vc_r1[:146], mode="multi_step", label="Real_LLLA_req1_L3_v"
            )
            assert int(torch.count_nonzero(snap_r1.k_caches[3][146:]).item()) == 0
            assert int(torch.count_nonzero(snap_r1.v_caches[3][146:]).item()) == 0
            report["cases"]["req1_decode_16"] = r1_dec_metrics
            report["cases"]["req1_states"] = state_metrics_r1

            # 4. Reset -> Request 2 Isolation (different inputs, zero bleed from Request 1)
            runner.reset_model_state(state)
            assert state.seq_pos == 0
            x_r2 = _randn_bf16((17, cfg.hidden_size), seed=6700, std=0.25)
            x_r2_dec = [_randn_bf16((1, cfg.hidden_size), seed=6800 + s, std=0.25) for s in range(4)]
            g_st_r2 = [GdnRequestState.zeros(cfg.gdn_config) for _ in range(3)]
            kc_r2 = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc_r2 = torch.zeros_like(kc_r2)

            g_out_r2, _, kc_r2, vc_r2 = _golden_llla_prefill(x_r2, g_st_r2, kc_r2, vc_r2, seq_pos=0)
            a_out_r2, _ = runner.prefill_layers(x_r2, res_layers, state)
            assert isinstance(a_out_r2, torch.Tensor)
            report["cases"]["req2_prefill_T17"] = _assert_metrics(
                a_out_r2, g_out_r2, mode="prefill", label="Real_LLLA_req2_T17"
            )
            r2_dec_metrics: list[dict[str, Any]] = []
            for step_idx, xd in enumerate(x_r2_dec):
                pos = 17 + step_idx
                g_d, _, kc_r2, vc_r2 = _golden_llla_decode_step(
                    xd, g_st_r2, kc_r2, vc_r2, seq_pos=pos
                )
                a_d, _ = runner.decode_step_layers(xd, res_layers, state)
                assert isinstance(a_d, torch.Tensor)
                r2_dec_metrics.append(
                    _assert_metrics(a_d, g_d, mode="decode", label=f"Real_LLLA_req2_dec_pos{pos}")
                )
            report["cases"]["req2_decode_4"] = r2_dec_metrics

            # 5. Overflow error invalidates state and reset recovers
            with pytest.raises(UnsupportedShapeError, match="capacity overflow"):
                runner.prefill_layers(
                    _randn_bf16((max_seq, cfg.hidden_size), seed=6900, std=0.1), res_layers, state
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
            assert runner.registered_program_count() <= 29
        finally:
            runner.free_model_state(state)
            for lw in res_layers:
                free_resident_layer_weights(backend, lw)
    finally:
        runner.close()
        backend.close()
        (ev_dir / "real_llla_4layer_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
