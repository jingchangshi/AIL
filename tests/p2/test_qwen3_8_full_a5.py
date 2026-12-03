"""CPU & Ascend950 (A5) full 64-layer Qwen3.8-27B verification suite (P2.1 / M4)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import (
    StreamingCheckpointLoader,
    free_resident_model_weights,
    load_model_to_device,
    load_model_weights_from_dir,
)
from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.backends.pypto.qwen3_8_runner import (
    LiveHbmInfo,
    PyPTOQwen38Runner,
    parse_npu_smi_hbm_info,
)
from ail.contracts.backend import BackendTarget, BufferSpec
from ail.contracts.errors import BackendError
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    QWEN3_8_27B_FULL_CONFIG,
    QWEN3_8_27B_LAYER_TYPES,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import (
    eval_logits_metrics,
    eval_tensor_metrics,
    qwen3_8_forward_decode_step,
    qwen3_8_forward_prefill,
)
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ, Qwen38RequestState
from ail.models.qwen3_8_gdn.full_weights import (
    FULL_MODEL_TEXT_TENSOR_COUNT,
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
    Qwen38ModelWeights,
    expected_group_tensor_specs,
    make_synthetic_model_weights,
)
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IM_START_TOKEN_ID,
    Qwen38Tokenizer,
    format_chat_prompt,
)
from ail.models.qwen3_8_gdn.weights import (
    QWEN3_8_27B_BF16_REPO,
    QWEN3_8_27B_BF16_REVISION,
)
from runners.config import load_runtime_config
from tests.p2.test_weights_p2_cpu import _make_cpu_contract_backend

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_cpu_full_contract_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PyPTOBackend:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    orig_compile = backend.compile

    def _compile_with_token_io_dyn(
        spec: Any,
        callable_fn: Any,
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> Any:
        handle = orig_compile(spec, callable_fn, sample_args, **kwargs)
        rec = backend._programs[handle.program_id]
        if spec.program_id.startswith("p2_embed_tokens"):
            for i in (0, 2):
                p = rec.param_infos[i]
                p.shape = (-1, *p.shape[1:])
        elif spec.program_id.startswith("p2_lm_head_t1"):
            p0 = rec.param_infos[0]
            p0.shape = (-1, *p0.shape[1:])
        elif spec.program_id.startswith("p2_lm_head_batch"):
            p0 = rec.param_infos[0]
            p0.shape = (-1, *p0.shape[1:])
        return handle

    monkeypatch.setattr(backend, "compile", _compile_with_token_io_dyn)
    return backend


def _make_a5_test_cfg(*, layers: int = 4) -> Qwen38FullConfig:
    ltypes = QWEN3_8_27B_LAYER_TYPES if layers == 64 else (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )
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


def _require_full_weights_and_tokenizer() -> tuple[Path, Path, Path | None]:
    wdir = _resolve_full_weights_dir()
    if wdir is None:
        pytest.skip("Full Qwen3.8-27B weights directory not found.")
    required_files = [
        "linear_attn_layer0.pt",
        "layer0_norms.pt",
        "layer0_mlp.pt",
        "embed_tokens.pt",
        "final_norm.pt",
        "lm_head.pt",
        "layer63.pt",
        "tokenizer.json",
    ]
    missing = [name for name in required_files if not (wdir / name).is_file()]
    if missing:
        pytest.skip(f"P2.1 full weights/tokenizer incomplete in {wdir} (missing: {missing[:4]})")
    tc = wdir / "tokenizer_config.json"
    return wdir, wdir / "tokenizer.json", (tc if tc.is_file() else None)


def _resolve_evidence_dir() -> Path:
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    base = cfg.evidence_dir
    if base is None:
        env_dir = os.environ.get("AIL_NPU_EVIDENCE_DIR", "").strip() or os.environ.get(
            "AIL_EVIDENCE_DIR", ""
        ).strip()
        if env_dir:
            base = Path(env_dir)
    if base is None:
        base = REPO_ROOT / ".ail_evidence_tmp"
    out = base / "p2_m4_full"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_pt_with_manifest(
    pt_dir: Path,
    pt_name: str,
    tensors: dict[str, torch.Tensor],
    *,
    group: str,
    layer: int | None,
    manifest_tensors: list[dict[str, object]],
    mixer: str | None = None,
) -> None:
    pt_path = pt_dir / pt_name
    torch.save(tensors, pt_path)
    sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    total_bytes = sum(int(t.numel() * t.element_size()) for t in tensors.values())
    manifest: dict[str, object] = {
        "repo": QWEN3_8_27B_BF16_REPO,
        "revision": QWEN3_8_27B_BF16_REVISION,
        "group": group,
        "layer": layer,
        "totalTensorBytes": total_bytes,
        "outputSha256": sha,
        "tensors": manifest_tensors,
    }
    if mixer is not None:
        manifest["mixer"] = mixer
    (pt_dir / pt_name).with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def _build_synthetic_pt_model_dir(
    pt_dir: Path,
    cfg: Qwen38FullConfig,
    model_w: Qwen38ModelWeights,
) -> None:
    pt_dir.mkdir(parents=True, exist_ok=True)

    def _entry(name: str, t: torch.Tensor) -> dict[str, object]:
        return {
            "name": name,
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "bytes": int(t.numel() * t.element_size()),
        }

    _write_pt_with_manifest(
        pt_dir,
        "embed_tokens.pt",
        {"model.language_model.embed_tokens.weight": model_w.embed_tokens},
        group="embed_tokens",
        layer=None,
        manifest_tensors=[_entry("model.language_model.embed_tokens.weight", model_w.embed_tokens)],
    )
    _write_pt_with_manifest(
        pt_dir,
        "final_norm.pt",
        {"model.language_model.norm.weight": model_w.norm},
        group="final_norm",
        layer=None,
        manifest_tensors=[_entry("model.language_model.norm.weight", model_w.norm)],
    )
    _write_pt_with_manifest(
        pt_dir,
        "lm_head.pt",
        {"lm_head.weight": model_w.lm_head},
        group="lm_head",
        layer=None,
        manifest_tensors=[_entry("lm_head.weight", model_w.lm_head)],
    )

    lw0 = model_w.layers[0]
    assert isinstance(lw0, GdnDecoderLayerWeights)
    p0 = "model.language_model.layers.0."
    _write_pt_with_manifest(
        pt_dir,
        "linear_attn_layer0.pt",
        lw0.linear_attn.as_dict(),
        group="linear_attn",
        layer=0,
        mixer="linear_attn",
        manifest_tensors=[_entry(k, v) for k, v in sorted(lw0.linear_attn.as_dict().items())],
    )
    _write_pt_with_manifest(
        pt_dir,
        "layer0_norms.pt",
        {
            p0 + "input_layernorm.weight": lw0.norms.input_layernorm,
            p0 + "post_attention_layernorm.weight": lw0.norms.post_attention_layernorm,
        },
        group="norms",
        layer=0,
        manifest_tensors=[
            _entry(p0 + "input_layernorm.weight", lw0.norms.input_layernorm),
            _entry(p0 + "post_attention_layernorm.weight", lw0.norms.post_attention_layernorm),
        ],
    )
    _write_pt_with_manifest(
        pt_dir,
        "layer0_mlp.pt",
        {p0 + "mlp." + k: v for k, v in lw0.mlp.as_dict().items()},
        group="mlp",
        layer=0,
        manifest_tensors=[_entry(p0 + "mlp." + k, v) for k, v in sorted(lw0.mlp.as_dict().items())],
    )

    for idx in range(1, cfg.num_hidden_layers):
        lw = model_w.layers[idx]
        p = f"model.language_model.layers.{idx}."
        payload: dict[str, torch.Tensor] = {
            p + "input_layernorm.weight": lw.norms.input_layernorm,
            p + "post_attention_layernorm.weight": lw.norms.post_attention_layernorm,
        }
        for k, v in lw.mlp.as_dict().items():
            payload[p + "mlp." + k] = v
        if isinstance(lw, GdnDecoderLayerWeights):
            for k, v in lw.linear_attn.as_dict().items():
                payload[p + "linear_attn." + k] = v
        else:
            for k, v in lw.self_attn.as_dict().items():
                payload[p + "self_attn." + k] = v
        _write_pt_with_manifest(
            pt_dir,
            f"layer{idx}.pt",
            payload,
            group="full_layer",
            layer=idx,
            manifest_tensors=[_entry(k, v) for k, v in sorted(payload.items())],
        )

    (pt_dir / "p2_1_text_inventory_manifest.json").write_text(
        json.dumps(
            {
                "repo": QWEN3_8_27B_BF16_REPO,
                "revision": QWEN3_8_27B_BF16_REVISION,
                "tensor_count": len(expected_group_tensor_specs(cfg, "text_only")),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# CPU Contract, Checkpoint, HBM Preflight, and Synthetic 64-Layer Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_p2_1_code_hygiene_no_type_ignore_cast_or_any() -> None:
    for rel in (
        "ail/backends/pypto/checkpoint.py",
        "ail/backends/pypto/decoder_layer.py",
        "ail/backends/pypto/qwen3_8_runner.py",
    ):
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        assert "type: ignore" not in src, f"Found type: ignore in {rel}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                imported = {a.name for a in node.names}
                assert "Any" not in imported, f"Found typing.Any in {rel}"
                assert "cast" not in imported, f"Found typing.cast in {rel}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast", f"Found cast() call in {rel}"


@pytest.mark.cpu
def test_p2_1_checkpoint_pt_layout_inventory_and_mid_load_no_hbm_leak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = make_test_full_config()
    model_w = make_synthetic_model_weights(cfg, seed=20261209)
    pt_dir = tmp_path / "pt_model"
    _build_synthetic_pt_model_dir(pt_dir, cfg, model_w)

    loader = StreamingCheckpointLoader(pt_dir, cfg)
    manifest = loader.inspect_text_manifest()
    assert manifest["valid"] is True
    assert manifest["tensor_count"] == len(expected_group_tensor_specs(cfg, "text_only"))
    assert loader.has_tensor("model.language_model.embed_tokens.weight")
    assert loader.has_tensor("lm_head.weight")
    assert not loader.has_tensor("model.visual.patch_embed.weight")

    cpu_loaded = load_model_weights_from_dir(pt_dir, cfg)
    assert torch.equal(cpu_loaded.embed_tokens, model_w.embed_tokens)
    assert torch.equal(cpu_loaded.norm, model_w.norm)
    assert torch.equal(cpu_loaded.lm_head, model_w.lm_head)

    backend = _make_cpu_contract_backend(monkeypatch, tmp_path / "bk")
    try:
        res_model = load_model_to_device(pt_dir, backend, cfg)
        assert res_model.tensor_count == int(manifest["tensor_count"])
        assert res_model.total_bytes == int(manifest["total_bytes"])
        assert backend.stats()["active_buffers"] > 0
        free_resident_model_weights(backend, res_model)
        assert backend.stats()["active_buffers"] == 0

        # Simulate mid-load failure on the 20th tensor allocation -> zero HBM leaks!
        orig_alloc = backend.alloc_buffer
        alloc_calls = 0

        def _failing_alloc(
            spec: BufferSpec, *, slot_id: int = 0, init_data: object = None
        ) -> Any:
            nonlocal alloc_calls
            alloc_calls += 1
            if alloc_calls == 20:
                raise BackendError("Simulated mid-load HBM OOM")
            return orig_alloc(spec, slot_id=slot_id, init_data=init_data)

        monkeypatch.setattr(backend, "alloc_buffer", _failing_alloc)
        with pytest.raises(BackendError, match="Simulated mid-load HBM OOM"):
            load_model_to_device(pt_dir, backend, cfg)
        assert backend.stats()["active_buffers"] == 0
    finally:
        backend.close()

    # Corrupt SHA-256 of embed_tokens.manifest.json must fail cleanly.
    emb_mf_path = pt_dir / "embed_tokens.manifest.json"
    emb_mf = json.loads(emb_mf_path.read_text(encoding="utf-8"))
    emb_mf["outputSha256"] = "0" * 64
    emb_mf_path.write_text(json.dumps(emb_mf), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_model_weights_from_dir(pt_dir, cfg)


@pytest.mark.cpu
def test_p2_1_hbm_preflight_rejects_insufficient_hbm_and_parses_npu_smi(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sample_smi = """
+-------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1                                 Version: 25.7.rc1                              |
+--------+------------------+---------------+-----------------------------------------------------+
| NPU ID | Name             | Health        | Power(W)    Temp(C)           Hugepages-Usage(page) |
|        |                  | Bus-Id        | NPU Util(%) Memory-Usage(MB)  HBM-Usage(MB)         |
+========+==================+===============+=====================================================+
| 0      | Ascend950PR      | OK            | 234.0       62                0     / 0             |
|        |                  | 0000:0E:00.0  | 100         0    / 0          9519  / 131072        |
+========+==================+===============+=====================================================+
| 1      | Ascend950PR      | OK            | 195.1       63                0     / 0             |
|        |                  | 0000:55:00.0  | 0           0    / 0          5426  / 131072        |
+===========================+===============+=====================================================+
| NPU ID                    | Process id    | Process name             | Process memory(MB)       |
+===========================+===============+=====================================================+
| 0                         | 998958        | python3                  | 280                     |
+===========================+===============+=====================================================+
| No running processes found in NPU 1                                                             |
+===========================+===============+=====================================================+
"""
    info0 = parse_npu_smi_hbm_info(sample_smi, 0)
    assert info0.device_model == "Ascend950PR"
    assert info0.health == "OK"
    assert info0.total_bytes == 131072 * 1024 * 1024
    assert info0.used_bytes == 9519 * 1024 * 1024
    assert info0.free_bytes == (131072 - 9519) * 1024 * 1024
    assert info0.occupancy == "shared(1)"
    assert info0.process_count == 1

    info1 = parse_npu_smi_hbm_info(sample_smi, 1)
    assert info1.occupancy == "free"
    assert info1.process_count == 0

    cfg = _make_a5_test_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=777)
    backend = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "hbm_bk")

    # 1. Insufficient HBM (< weights + safety margin) must raise BackendError before alloc.
    low_hbm = LiveHbmInfo(
        physical_device_id=0,
        device_model="Ascend950PR",
        health="OK",
        total_bytes=64 * (1024 ** 3),
        used_bytes=64 * (1024 ** 3) - 10 * (1024 ** 2),
        free_bytes=10 * (1024 ** 2),
        occupancy="shared(2)",
        process_count=2,
        process_memory_bytes=1024,
    )
    runner_low = PyPTOQwen38Runner(
        backend,
        cfg,
        max_seq=160,
        hbm_safety_margin_bytes=32 * (1024 ** 2),
        hbm_query_fn=lambda _dev: low_hbm,
    )
    try:
        with pytest.raises(BackendError, match="Insufficient live HBM"):
            runner_low.load_weights(model_w)
        assert backend.stats()["active_buffers"] == 0
    finally:
        runner_low.close()

    # 2. Unhealthy NPU rejected.
    alarm_hbm = LiveHbmInfo(
        physical_device_id=0,
        device_model="Ascend950PR",
        health="ALARM",
        total_bytes=128 * (1024 ** 3),
        used_bytes=1024,
        free_bytes=128 * (1024 ** 3) - 1024,
        occupancy="free",
        process_count=0,
        process_memory_bytes=0,
    )
    runner_alarm = PyPTOQwen38Runner(
        backend,
        cfg,
        max_seq=160,
        hbm_query_fn=lambda _dev: alarm_hbm,
    )
    try:
        with pytest.raises(BackendError, match="health is 'ALARM'"):
            runner_alarm.load_weights(model_w)
    finally:
        runner_alarm.close()
        backend.close()


@pytest.mark.cpu
def test_p2_1_runner_synthetic_64l_lifecycle_callables_capture_and_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg64 = _make_a5_test_cfg(layers=64)
    assert cfg64.num_hidden_layers == 64
    assert cfg64.num_linear_layers == 48
    assert cfg64.num_full_attention_layers == 16

    model_w = make_synthetic_model_weights(cfg64, seed=20261210)
    backend = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk64")
    runner = PyPTOQwen38Runner(backend, cfg64, max_seq=160)
    try:
        runner.prepare()
        cids_after_prepare = runner.registered_callable_count()
        assert cids_after_prepare == 31
        assert cids_after_prepare < MAX_REGISTERED_CALLABLE_IDS
        assert int(backend.stats()["aicpu_dlopen_count"]) == 31

        res_w = runner.load_weights(model_w)
        assert res_w.tensor_count == FULL_MODEL_TEXT_TENSOR_COUNT

        # Prefill T=17 + layer-by-layer capture hook (all 64 layers 0..63).
        logits17, layers17 = runner.prefill(
            [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65],
            capture_layer_outputs=True,
        )
        assert tuple(logits17.shape) == (1, cfg64.vocab_size)
        assert len(layers17) == 64
        assert all(tuple(layers17[i].shape) == (17, cfg64.hidden_size) for i in range(64))

        # Reset -> Prefill T=128 (zero inter-layer H2D/D2H) + 32 decode steps.
        runner.reset()
        logits128 = runner.prefill([i % cfg64.vocab_size for i in range(128)])
        assert isinstance(logits128, torch.Tensor)
        assert tuple(logits128.shape) == (1, cfg64.vocab_size)
        assert runner.last_execution_result is not None
        assert runner.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
        assert runner.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0

        for step in range(32):
            d_logits = runner.decode_step((step * 7 + 3) % cfg64.vocab_size)
            assert isinstance(d_logits, torch.Tensor)
            assert tuple(d_logits.shape) == (1, cfg64.vocab_size)
            assert runner.last_execution_result is not None
            assert runner.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
            assert runner.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0

        assert runner.registered_callable_count() == 31
        assert int(backend.stats()["aicpu_dlopen_count"]) == 31

        # Overflow at seq_pos=160 -> ValueError & state invalidated -> RuntimeError -> reset recovers.
        with pytest.raises(ValueError, match="capacity overflow"):
            runner.decode_step(0)
        with pytest.raises(RuntimeError, match="invalidated"):
            runner.decode_step(0)

        runner.reset()
        gen = runner.generate([2, 4, 6, 8], max_new_tokens=8, eos_token_ids=())
        assert len(gen) == 8

        summary = runner.profile_summary()
        required_keys = {
            "resident_weights_bytes",
            "resident_gdn_state_bytes",
            "resident_kv_cache_bytes",
            "shared_workspace_bytes",
            "registered_callable_count",
            "prefill_latency_ms",
            "decode_latency_ms",
            "tokens_per_sec",
            "seq_pos",
            "gdn_conv_state_bytes",
            "gdn_recurrent_state_bytes",
            "runtime_workspace_and_temp_bytes",
            "peak_hbm_bytes",
            "compile_and_register_time_ms",
            "weight_load_time_ms",
            "total_h2d_bytes",
            "total_d2h_bytes",
            "inter_layer_h2d_bytes",
            "inter_layer_d2h_bytes",
            "host_launch_count",
            "decode_latency_breakdown_ms",
            "decode_latency_breakdown_pct",
            "device_occupancy",
        }
        assert not (required_keys - set(summary))
        assert int(summary["registered_callable_count"]) == 31
        assert int(summary["inter_layer_h2d_bytes"]) == 0
        assert int(summary["inter_layer_d2h_bytes"]) == 0
        assert int(summary["host_launch_count"]) > 0
        bd = summary["decode_latency_breakdown_ms"]
        assert isinstance(bd, dict)
        assert set(bd) == {
            "gdn_48_layers_ms",
            "full_attention_16_layers_ms",
            "ffn_64_layers_ms",
            "norm_residual_129n_128r_ms",
            "lm_head_embed_argmax_ms",
            "host_runtime_dispatch_overhead_ms",
            "total_decode_step_ms",
        }
    finally:
        runner.close()
        backend.close()
        assert backend.stats()["active_buffers"] == 0


# ---------------------------------------------------------------------------
# Ascend950 PR Real-Weight 64-Layer NPU Verification Suite (P2.1)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def full_64l_npu_session() -> Any:
    """Module-scoped resident 64-layer Qwen3.8-27B NPU + CPU golden session."""
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip():
        pytest.skip("ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)")
    weights_dir, tok_json, tok_cfg = _require_full_weights_and_tokenizer()

    cfg = QWEN3_8_27B_FULL_CONFIG
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    ev_dir = _resolve_evidence_dir()
    target = BackendTarget(
        backend_type=rt_cfg.backend_type,
        execution_mode="onboard",
        runtime_kind="tensormap_and_ringbuffer",
        device_id=rt_cfg.logical_device_id,
    )
    backend = PyPTOBackend(
        target=target,
        compile_root=ev_dir.parent / "build_output",
        save_kernels=False,
    )
    runner = PyPTOQwen38Runner(backend, cfg, max_seq=DEFAULT_P2_MAX_SEQ)
    tokenizer = Qwen38Tokenizer.from_files(tok_json, tok_cfg)
    cpu_weights: Qwen38ModelWeights | None = None
    try:
        runner.prepare()
        assert runner.registered_callable_count() == 31
        runner.load_weights(weights_dir)
        cpu_weights = load_model_weights_from_dir(weights_dir, cfg)
        yield {
            "cfg": cfg,
            "weights_dir": weights_dir,
            "ev_dir": ev_dir,
            "backend": backend,
            "runner": runner,
            "cpu_weights": cpu_weights,
            "tokenizer": tokenizer,
        }
    finally:
        del cpu_weights
        runner.close()
        backend.close()


def _run_cpu_golden_with_layer_capture(
    token_ids: list[int],
    weights: Qwen38ModelWeights,
    cfg: Qwen38FullConfig,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    from ail.models.qwen3_8_gdn.full_golden import (
        attn_decoder_layer_prefill,
        gdn_decoder_layer_prefill,
        qwen3_rms_norm,
    )
    from ail.models.qwen3_8_gdn.state import GdnRequestState

    ids = torch.tensor(token_ids, dtype=torch.long)
    hidden = torch.nn.functional.embedding(ids, weights.embed_tokens)
    layer_outs: dict[int, torch.Tensor] = {}
    for idx, ltype in enumerate(cfg.layer_types):
        lw = weights.layers[idx]
        if ltype == "linear_attention":
            assert isinstance(lw, GdnDecoderLayerWeights)
            hidden, _ = gdn_decoder_layer_prefill(
                hidden,
                lw,
                cfg,
                GdnRequestState.zeros(cfg.gdn_config),
                gdn_compute_dtype=torch.float32,
                mlp_compute_dtype=torch.float32,
            )
        else:
            assert isinstance(lw, AttnDecoderLayerWeights)
            kc = torch.zeros((len(token_ids), cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
            vc = torch.zeros_like(kc)
            hidden, _, _ = attn_decoder_layer_prefill(
                hidden,
                lw,
                cfg,
                kc,
                vc,
                seq_pos=0,
                compute_dtype=torch.float32,
            )
        layer_outs[idx] = hidden.detach().cpu()
    normed = qwen3_rms_norm(hidden[-1:], weights.norm, cfg.rms_norm_eps, zero_centered=cfg.zero_centered_rmsnorm)
    logits = torch.nn.functional.linear(normed.float(), weights.lm_head.float()).to(torch.bfloat16)
    return logits, layer_outs


@pytest.mark.npu
@pytest.mark.requires_full_weights
def test_npu_qwen3_8_64l_prefill_t17_and_t130_plus_32_decode_logits_parity(
    full_64l_npu_session: dict[str, Any],
) -> None:
    cfg: Qwen38FullConfig = full_64l_npu_session["cfg"]
    runner: PyPTOQwen38Runner = full_64l_npu_session["runner"]
    backend: PyPTOBackend = full_64l_npu_session["backend"]
    cpu_weights: Qwen38ModelWeights = full_64l_npu_session["cpu_weights"]
    ev_dir: Path = full_64l_npu_session["ev_dir"]

    report: dict[str, Any] = {
        "revision": QWEN3_8_27B_BF16_REVISION,
        "callable_count_prepare": runner.registered_callable_count(),
        "aicpu_dlopen_count_prepare": int(backend.stats()["aicpu_dlopen_count"]),
    }

    # 1. Non-aligned T=17 fixed Token IDs prefill + 64-layer capture parity diagnostic
    runner.reset()
    ids_17 = [IM_START_TOKEN_ID, 8948, 198, 2610, 525, 264, 10950, 17847, 13, IM_END_TOKEN_ID, 198, IM_START_TOKEN_ID, 872, 198, 9707, 11, 2117]
    npu_l17, npu_layers17 = runner.prefill(ids_17, capture_layer_outputs=True)
    assert isinstance(npu_l17, torch.Tensor) and isinstance(npu_layers17, dict)
    gold_l17, gold_layers17 = _run_cpu_golden_with_layer_capture(ids_17, cpu_weights, cfg)

    per_layer_17: dict[str, Any] = {}
    first_bad_layer: int | None = None
    for idx in range(cfg.num_hidden_layers):
        lm = eval_tensor_metrics(
            npu_layers17[idx],
            gold_layers17[idx],
            rtol=FROZEN_P2_THRESHOLDS.rtol,
            atol=FROZEN_P2_THRESHOLDS.atol,
            max_rel_l2=FROZEN_P2_THRESHOLDS.prefill_max_rel_l2,
            min_cos_sim=FROZEN_P2_THRESHOLDS.prefill_min_cos,
            max_mismatch_ratio=FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio,
        )
        per_layer_17[f"L{idx}"] = {
            "rel_l2": lm["rel_l2"],
            "cos_sim": lm["cos_sim"],
            "mismatch_count": lm["mismatch_count"],
            "mismatch_ratio": lm["mismatch_ratio"],
            "max_abs": lm["max_abs"],
            "passed": lm["passed"],
        }
        if not lm["passed"] and first_bad_layer is None:
            first_bad_layer = idx

    m_l17 = eval_logits_metrics(npu_l17, gold_l17)
    print(f"[P2.1_T17_LOGITS] {m_l17} first_bad_layer={first_bad_layer}")
    report["t17_logits"] = m_l17
    report["t17_first_bad_layer"] = first_bad_layer
    report["t17_per_layer_summary"] = per_layer_17
    assert m_l17["passed"] is True, f"T=17 64L logits parity failed (first_bad_layer={first_bad_layer}): {m_l17}"

    # 2. T=130 (>= 128) fixed Token IDs prefill + 32 continuous decode steps (pos=130..161)
    runner.reset()
    ids_130 = [IM_START_TOKEN_ID, 8948, 198, 2610, 525, 264, 10950, 17847, 13, IM_END_TOKEN_ID, 198, IM_START_TOKEN_ID, 872, 198]
    while len(ids_130) < 128:
        ids_130.extend([100 + (len(ids_130) % 500), 220, 15, 16, 17, 11])
    ids_130 = ids_130[:129] + [IM_END_TOKEN_ID]
    assert len(ids_130) == 130

    stats_before_pre = dict(backend.stats())
    npu_l130 = runner.prefill(ids_130)
    assert isinstance(npu_l130, torch.Tensor)
    assert runner.last_execution_result is not None
    assert runner.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
    assert runner.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0

    cpu_state = Qwen38RequestState.zeros(cfg, max_seq=DEFAULT_P2_MAX_SEQ)
    gold_l130, cpu_state = qwen3_8_forward_prefill(
        ids_130,
        cpu_weights,
        cfg,
        cpu_state,
        gdn_compute_dtype=torch.float32,
        attn_mlp_compute_dtype=torch.float32,
    )
    m_l130 = eval_logits_metrics(npu_l130, gold_l130)
    print(f"[P2.1_T130_LOGITS] {m_l130}")
    report["t130_logits"] = m_l130
    assert m_l130["passed"] is True, f"T=130 64L logits parity failed: {m_l130}"

    stats_before_dec = dict(backend.stats())
    decode_steps_report: list[dict[str, Any]] = []
    next_tok = int(torch.argmax(npu_l130[-1]).item())
    for step in range(32):
        npu_step = runner.decode_step(next_tok)
        assert isinstance(npu_step, torch.Tensor)
        assert runner.last_execution_result is not None
        assert runner.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
        assert runner.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0

        gold_step, cpu_state = qwen3_8_forward_decode_step(
            next_tok,
            cpu_weights,
            cfg,
            cpu_state,
            gdn_compute_dtype=torch.float32,
            attn_mlp_compute_dtype=torch.float32,
        )
        m_step = eval_logits_metrics(npu_step, gold_step)
        decode_steps_report.append({"step": step, "pos": 130 + step, "token_in": next_tok, **m_step})
        print(f"[P2.1_DEC_{step:02d}] pos={130 + step} tok={next_tok} cos={m_step['cos_sim']:.6f} rel_l2={m_step['rel_l2']:.6f} topk={m_step['top_k_overlap']:.2f} argmax={m_step['argmax_match']} low_margin={m_step['low_margin']}")
        assert m_step["passed"] is True, f"Decode step={step} failed: {m_step}"
        next_tok = int(torch.argmax(npu_step[-1]).item())

    stats_after_dec = dict(backend.stats())
    dec_h2d_delta = int(stats_after_dec["h2d_bytes"]) - int(stats_before_dec["h2d_bytes"])
    assert dec_h2d_delta == 32 * 4, f"Expected 32*4=128B H2D during 32 decode steps, got {dec_h2d_delta}"
    assert runner.registered_callable_count() == 31
    assert int(stats_after_dec["aicpu_dlopen_count"]) == int(stats_before_pre["aicpu_dlopen_count"])

    report["decode_32_steps"] = decode_steps_report
    report["decode_32_h2d_bytes"] = dec_h2d_delta
    (ev_dir / "p2_1_logits_parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


@pytest.mark.npu
@pytest.mark.requires_full_weights
def test_npu_qwen3_8_64l_two_request_reset_isolation_and_overflow(
    full_64l_npu_session: dict[str, Any],
) -> None:
    runner: PyPTOQwen38Runner = full_64l_npu_session["runner"]
    tokenizer: Qwen38Tokenizer = full_64l_npu_session["tokenizer"]
    ev_dir: Path = full_64l_npu_session["ev_dir"]

    req1 = tokenizer.encode(format_chat_prompt("Name three primary colors.", enable_thinking=False))
    req2 = tokenizer.encode(format_chat_prompt("Define kinetic energy in one sentence.", enable_thinking=False))

    runner.reset()
    l1_a = runner.prefill(req1)
    assert isinstance(l1_a, torch.Tensor)
    toks1_a: list[int] = [int(torch.argmax(l1_a[-1]).item())]
    for _ in range(16):
        ld = runner.decode_step(toks1_a[-1])
        assert isinstance(ld, torch.Tensor)
        toks1_a.append(int(torch.argmax(ld[-1]).item()))

    runner.reset()
    l2 = runner.prefill(req2)
    assert isinstance(l2, torch.Tensor)
    toks2: list[int] = [int(torch.argmax(l2[-1]).item())]
    for _ in range(8):
        ld = runner.decode_step(toks2[-1])
        assert isinstance(ld, torch.Tensor)
        toks2.append(int(torch.argmax(ld[-1]).item()))
    assert toks2 != toks1_a[: len(toks2)]

    runner.reset()
    l1_b = runner.prefill(req1)
    assert isinstance(l1_b, torch.Tensor)
    toks1_b: list[int] = [int(torch.argmax(l1_b[-1]).item())]
    for _ in range(16):
        ld = runner.decode_step(toks1_b[-1])
        assert isinstance(ld, torch.Tensor)
        toks1_b.append(int(torch.argmax(ld[-1]).item()))

    assert toks1_a == toks1_b
    m_rep = eval_logits_metrics(l1_b, l1_a)
    assert m_rep["passed"] is True

    # Test max_seq=160 capacity overflow -> state poisoning -> reset recovery using an isolated state.
    state_160 = runner.alloc_state(max_seq=160)
    try:
        prompt_160 = [IM_START_TOKEN_ID] + [100 + (i % 300) for i in range(158)] + [IM_END_TOKEN_ID]
        runner.prefill(prompt_160, state=state_160)
        assert state_160.seq_pos == 160
        with pytest.raises(ValueError, match="capacity overflow"):
            runner.decode_step(42, state=state_160)
        assert state_160.is_valid is False
        with pytest.raises(RuntimeError, match="invalidated"):
            runner.decode_step(42, state=state_160)
        runner.reset(state=state_160)
        assert state_160.is_valid is True and state_160.seq_pos == 0
        rec = runner.prefill([IM_START_TOKEN_ID, 42, IM_END_TOKEN_ID], state=state_160)
        assert isinstance(rec, torch.Tensor) and torch.isfinite(rec).all()
    finally:
        runner.free_state(state_160)

    (ev_dir / "p2_1_reset_isolation_report.json").write_text(
        json.dumps(
            {
                "req1_tokens_match_exact": toks1_a == toks1_b,
                "req1_repeat_logits": m_rep,
                "req1_decoded": tokenizer.decode(toks1_a, skip_special_tokens=True),
                "req2_decoded": tokenizer.decode(toks2, skip_special_tokens=True),
                "overflow_invalidation_and_reset_recovery": "PASS",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


@pytest.mark.npu
@pytest.mark.requires_full_weights
def test_npu_qwen3_8_64l_natural_language_generation_and_profiling(
    full_64l_npu_session: dict[str, Any],
) -> None:
    cfg: Qwen38FullConfig = full_64l_npu_session["cfg"]
    runner: PyPTOQwen38Runner = full_64l_npu_session["runner"]
    cpu_weights: Qwen38ModelWeights = full_64l_npu_session["cpu_weights"]
    tokenizer: Qwen38Tokenizer = full_64l_npu_session["tokenizer"]
    ev_dir: Path = full_64l_npu_session["ev_dir"]

    prompts = [
        ("en_math", format_chat_prompt("What is 15 * 12? Reply concisely with the number and brief step.", enable_thinking=False), 32),
        ("zh_qa", format_chat_prompt("请用一句话简短解释什么是线性注意力（Linear Attention）。", enable_thinking=False), 48),
        ("python_code", format_chat_prompt("Write a concise Python function `is_prime(n: int) -> bool`.", enable_thinking=False), 48),
    ]

    samples: list[dict[str, Any]] = []
    for tag, prompt_text, max_new in prompts:
        runner.reset()
        prompt_ids = tokenizer.encode(prompt_text)
        gen_ids = runner.generate(
            prompt_ids,
            max_new_tokens=max_new,
            eos_token_ids=(IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID),
        )
        assert len(gen_ids) >= 1
        out_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        assert out_text.strip(), f"Empty generation for prompt {tag}"
        samples.append(
            {
                "tag": tag,
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(gen_ids),
                "generated_ids": gen_ids,
                "generated_text": out_text,
            }
        )
        print(f"[P2.1_GEN_{tag}] ({len(prompt_ids)}+{len(gen_ids)} tok): {out_text!r}")

    # Verify CPU golden prefill logits parity on the Python coding prompt too.
    runner.reset()
    code_ids = tokenizer.encode(prompts[2][1])
    npu_code_logits = runner.prefill(code_ids)
    assert isinstance(npu_code_logits, torch.Tensor)
    gold_code_logits, _ = qwen3_8_forward_prefill(
        code_ids,
        cpu_weights,
        cfg,
        Qwen38RequestState.zeros(cfg, max_seq=DEFAULT_P2_MAX_SEQ),
        gdn_compute_dtype=torch.float32,
        attn_mlp_compute_dtype=torch.float32,
    )
    code_m = eval_logits_metrics(npu_code_logits, gold_code_logits)
    assert code_m["passed"] is True, f"Python prompt prefill logits failed: {code_m}"

    # Benchmark >= 128 token prefill + 32 decode steps cleanly for profile_summary
    runner.reset()
    long_items = " ".join(f"item_{i}={i * 3 + 1}," for i in range(28))
    long_prompt = format_chat_prompt(f"List the last three values from: {long_items}", enable_thinking=False)
    long_ids = tokenizer.encode(long_prompt)
    assert len(long_ids) >= 128
    _ = runner.generate(long_ids, max_new_tokens=32, eos_token_ids=())

    summary = runner.profile_summary()
    assert int(summary["resident_weights_bytes"]) == 53_791_996_928
    assert int(summary["registered_callable_count"]) == 31
    assert int(summary["inter_layer_h2d_bytes"]) == 0
    assert int(summary["inter_layer_d2h_bytes"]) == 0
    assert float(summary["prefill_latency_ms"]) > 0.0
    assert float(summary["decode_latency_ms"]) > 0.0
    assert float(summary["tokens_per_sec"]) > 0.0

    full_report = {
        "samples": samples,
        "python_prompt_logits_parity": code_m,
        "profile_summary": summary,
    }
    (ev_dir / "p2_1_generation_and_profile_report.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[P2.1_PROFILE_SUMMARY] {json.dumps(summary, indent=2)}")
