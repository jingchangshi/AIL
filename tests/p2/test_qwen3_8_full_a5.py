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
    release_host_memory,
)
from ail.backends.pypto.p2_contracts import (
    MAX_REGISTERED_CALLABLE_IDS,
    P21_FULL_64L_DUAL_REF_CONTRACT,
    P21FullModelDualReferenceContract,
)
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
        elif spec.program_id.startswith("p2_vt_embed_tokens"):
            for i in (0, 3):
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
        "ail/backends/pypto/p2_contracts.py",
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

    # 3. Timeout on global `npu-smi info` falls back cleanly to per-card scoped probes.
    import subprocess
    from ail.backends.pypto import qwen3_8_runner as _runner_mod

    def _fake_smi_run(args: list[str], *_pos: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        if args == ["npu-smi", "info"]:
            raise subprocess.TimeoutExpired(args, 15)
        if args == ["npu-smi", "info", "-m"]:
            return subprocess.CompletedProcess(
                args,
                0,
                stdout=(
                    "NPU ID  Slot ID  Chip ID  Chip Phy-ID  Chip Name\n"
                    "0       74       0        0            Ascend950PR\n"
                ),
                stderr="",
            )
        if args == ["npu-smi", "info", "-t", "usages", "-i", "0"]:
            return subprocess.CompletedProcess(
                args,
                0,
                stdout="\tHBM Capacity(MB) : 131072\n\tHBM Usage Rate(%) : 5\n",
                stderr="",
            )
        if args == ["npu-smi", "info", "-t", "health", "-i", "0"]:
            return subprocess.CompletedProcess(args, 0, stdout="\tHealth Status : OK\n", stderr="")
        if args == ["npu-smi", "info", "-t", "proc-mem", "-i", "0"]:
            return subprocess.CompletedProcess(args, 0, stdout="\tNPU ID : 0\n\tNo process in device.\n", stderr="")
        raise AssertionError(f"Unexpected smi command: {args}")

    monkeypatch.setattr(_runner_mod.subprocess, "run", _fake_smi_run)
    scoped = _runner_mod.query_live_npu_hbm_info(0)
    assert scoped.device_model == "Ascend950PR"
    assert scoped.health == "OK"
    assert scoped.total_bytes == 131072 * 1024 * 1024
    assert scoped.used_bytes == ((131072 * 5 + 99) // 100) * 1024 * 1024
    assert scoped.occupancy == "free"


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
        assert cids_after_prepare == 32
        assert cids_after_prepare < MAX_REGISTERED_CALLABLE_IDS
        assert int(backend.stats()["aicpu_dlopen_count"]) == 32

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

        assert runner.registered_callable_count() == 32
        assert int(backend.stats()["aicpu_dlopen_count"]) == 32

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
        assert int(summary["registered_callable_count"]) == 32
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


HOST_PEAK_RSS_LIMIT_BYTES = 12 * (1024 ** 3)


def _read_proc_mem_status_bytes() -> tuple[int, int]:
    """Return `(vm_rss_bytes, vm_hwm_bytes)` parsed from `/proc/self/status`."""
    vm_rss_kb = 0
    vm_hwm_kb = 0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vm_rss_kb = int(parts[1])
            elif line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vm_hwm_kb = int(parts[1])
    return vm_rss_kb * 1024, vm_hwm_kb * 1024


def _chunked_fp32_lm_head(
    normed_x: torch.Tensor,
    lm_head_bf16: torch.Tensor,
    *,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """Compute FP32-accumulated BF16 logits without casting full `lm_head` to FP32."""
    xf = normed_x.float()
    total_rows = int(lm_head_bf16.shape[0])
    parts: list[torch.Tensor] = []
    for start in range(0, total_rows, chunk_rows):
        end = min(start + chunk_rows, total_rows)
        parts.append(torch.nn.functional.linear(xf, lm_head_bf16[start:end].float()))
    return torch.cat(parts, dim=-1).to(torch.bfloat16)


def _chunked_bf16_lm_head(
    normed_x: torch.Tensor,
    lm_head_bf16: torch.Tensor,
    *,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """Compute BF16-accumulated logits without casting full `lm_head` to FP32."""
    xb = normed_x.bfloat16()
    total_rows = int(lm_head_bf16.shape[0])
    parts: list[torch.Tensor] = []
    for start in range(0, total_rows, chunk_rows):
        end = min(start + chunk_rows, total_rows)
        parts.append(torch.nn.functional.linear(xb, lm_head_bf16[start:end]))
    return torch.cat(parts, dim=-1).to(torch.bfloat16)


def _stream_cpu_golden_requests(
    weights_dir: Path,
    cfg: Qwen38FullConfig,
    requests: dict[str, dict[str, Any]],
    *,
    verify_sha256: bool = False,
    include_bf16: bool = True,
    max_host_bytes: int = HOST_PEAK_RSS_LIMIT_BYTES,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Run layer-by-layer streaming CPU golden (FP32 + optional BF16) under 12 GiB Host RSS."""
    from ail.models.qwen3_8_gdn.full_golden import (
        attn_decoder_layer_decode_step,
        attn_decoder_layer_prefill,
        gdn_decoder_layer_decode_step,
        gdn_decoder_layer_prefill,
        qwen3_rms_norm,
    )
    from ail.models.qwen3_8_gdn.state import GdnRequestState

    loader = StreamingCheckpointLoader(
        weights_dir,
        cfg,
        verify_cached_sha256=verify_sha256,
    )
    peak_rss = 0
    peak_hwm = 0

    def _sample_mem(stage: str) -> None:
        nonlocal peak_rss, peak_hwm
        rss, hwm = _read_proc_mem_status_bytes()
        peak_rss = max(peak_rss, rss)
        peak_hwm = max(peak_hwm, hwm)
        if max(rss, hwm) > max_host_bytes:
            raise AssertionError(
                f"Host memory exceeded limit at {stage}: "
                f"VmRSS={rss / (1024**3):.2f} GiB, VmHWM={hwm / (1024**3):.2f} GiB "
                f"> limit={max_host_bytes / (1024**3):.2f} GiB"
            )

    # Stage 0: Stream embed_tokens only, then release immediately.
    embed_w = loader.load_tensor("model.language_model.embed_tokens.weight")
    pre_h: dict[str, torch.Tensor] = {}
    dec_h: dict[str, list[torch.Tensor]] = {}
    pre_h_bf16: dict[str, torch.Tensor] = {}
    dec_h_bf16: dict[str, list[torch.Tensor]] = {}
    captured_layers: dict[str, dict[int, torch.Tensor]] = {}
    for tag, spec in requests.items():
        pre_ids = torch.tensor(list(spec["prefill_ids"]), dtype=torch.long)
        emb_pre = torch.nn.functional.embedding(pre_ids, embed_w).clone()
        pre_h[tag] = emb_pre
        dec_list: list[torch.Tensor] = []
        dec_list_bf16: list[torch.Tensor] = []
        for tid in spec.get("decode_ids", ()):
            tid_t = torch.tensor([int(tid)], dtype=torch.long)
            emb_tok = torch.nn.functional.embedding(tid_t, embed_w).clone()
            dec_list.append(emb_tok)
            if include_bf16:
                dec_list_bf16.append(emb_tok.clone())
        dec_h[tag] = dec_list
        if include_bf16:
            pre_h_bf16[tag] = emb_pre.clone()
            dec_h_bf16[tag] = dec_list_bf16
        if spec.get("capture_layers", False):
            captured_layers[tag] = {}
    del embed_w
    release_host_memory()
    _sample_mem("after_embed_tokens")

    # Stage 1: Stream strictly 1 decoder layer at a time (`0..num_hidden_layers-1`).
    for layer_idx in range(cfg.num_hidden_layers):
        ltype = cfg.layer_types[layer_idx]
        lw = loader.load_decoder_layer_weights(layer_idx)
        for tag, spec in requests.items():
            pre_len = len(spec["prefill_ids"])
            dec_list = dec_h[tag]
            max_seq = int(spec.get("max_seq", max(DEFAULT_P2_MAX_SEQ, pre_len + len(dec_list))))
            if ltype == "linear_attention":
                assert isinstance(lw, GdnDecoderLayerWeights)
                st_gdn = GdnRequestState.zeros(cfg.gdn_config)
                h_pre, st_gdn = gdn_decoder_layer_prefill(
                    pre_h[tag],
                    lw,
                    cfg,
                    st_gdn,
                    gdn_compute_dtype=torch.float32,
                    mlp_compute_dtype=torch.float32,
                )
                pre_h[tag] = h_pre
                if tag in captured_layers:
                    captured_layers[tag][layer_idx] = h_pre.detach().cpu().clone()
                for s_idx, h_step in enumerate(dec_list):
                    h_next, st_gdn = gdn_decoder_layer_decode_step(
                        h_step,
                        lw,
                        cfg,
                        st_gdn,
                        gdn_compute_dtype=torch.float32,
                        mlp_compute_dtype=torch.float32,
                    )
                    dec_list[s_idx] = h_next
                del st_gdn

                if include_bf16:
                    st_gdn_16 = GdnRequestState.zeros(cfg.gdn_config)
                    h_pre_16, st_gdn_16 = gdn_decoder_layer_prefill(
                        pre_h_bf16[tag],
                        lw,
                        cfg,
                        st_gdn_16,
                        gdn_compute_dtype=torch.float32,
                        mlp_compute_dtype=torch.bfloat16,
                        gdn_linear_compute_dtype=torch.bfloat16,
                    )
                    pre_h_bf16[tag] = h_pre_16
                    dec_list_16 = dec_h_bf16[tag]
                    for s_idx, h_step_16 in enumerate(dec_list_16):
                        h_next_16, st_gdn_16 = gdn_decoder_layer_decode_step(
                            h_step_16,
                            lw,
                            cfg,
                            st_gdn_16,
                            gdn_compute_dtype=torch.float32,
                            mlp_compute_dtype=torch.bfloat16,
                            gdn_linear_compute_dtype=torch.bfloat16,
                        )
                        dec_list_16[s_idx] = h_next_16
                    del st_gdn_16
            else:
                assert isinstance(lw, AttnDecoderLayerWeights)
                kc = torch.zeros(
                    (max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16
                )
                vc = torch.zeros_like(kc)
                h_pre, kc, vc = attn_decoder_layer_prefill(
                    pre_h[tag],
                    lw,
                    cfg,
                    kc,
                    vc,
                    seq_pos=0,
                    compute_dtype=torch.float32,
                )
                pre_h[tag] = h_pre
                if tag in captured_layers:
                    captured_layers[tag][layer_idx] = h_pre.detach().cpu().clone()
                for s_idx, h_step in enumerate(dec_list):
                    h_next, kc, vc = attn_decoder_layer_decode_step(
                        h_step,
                        lw,
                        cfg,
                        kc,
                        vc,
                        seq_pos=pre_len + s_idx,
                        compute_dtype=torch.float32,
                    )
                    dec_list[s_idx] = h_next
                del kc, vc

                if include_bf16:
                    kc16 = torch.zeros(
                        (max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16
                    )
                    vc16 = torch.zeros_like(kc16)
                    h_pre_16, kc16, vc16 = attn_decoder_layer_prefill(
                        pre_h_bf16[tag],
                        lw,
                        cfg,
                        kc16,
                        vc16,
                        seq_pos=0,
                        compute_dtype=torch.bfloat16,
                    )
                    pre_h_bf16[tag] = h_pre_16
                    dec_list_16 = dec_h_bf16[tag]
                    for s_idx, h_step_16 in enumerate(dec_list_16):
                        h_next_16, kc16, vc16 = attn_decoder_layer_decode_step(
                            h_step_16,
                            lw,
                            cfg,
                            kc16,
                            vc16,
                            seq_pos=pre_len + s_idx,
                            compute_dtype=torch.bfloat16,
                        )
                        dec_list_16[s_idx] = h_next_16
                    del kc16, vc16
        del lw
        release_host_memory()
        if layer_idx in (0, 15, 31, 47, cfg.num_hidden_layers - 1):
            _sample_mem(f"after_layer_{layer_idx}")

    # Stage 2: Stream final_norm, release, then stream chunked lm_head, release.
    norm_w = loader.load_tensor("model.language_model.norm.weight")
    normed_pre: dict[str, torch.Tensor] = {}
    normed_dec: dict[str, list[torch.Tensor]] = {}
    normed_pre_bf16: dict[str, torch.Tensor] = {}
    normed_dec_bf16: dict[str, list[torch.Tensor]] = {}
    for tag in requests:
        normed_pre[tag] = qwen3_rms_norm(
            pre_h[tag][-1:],
            norm_w,
            cfg.rms_norm_eps,
            zero_centered=cfg.zero_centered_rmsnorm,
        )
        normed_dec[tag] = [
            qwen3_rms_norm(
                h_step,
                norm_w,
                cfg.rms_norm_eps,
                zero_centered=cfg.zero_centered_rmsnorm,
            )
            for h_step in dec_h[tag]
        ]
        if include_bf16:
            normed_pre_bf16[tag] = qwen3_rms_norm(
                pre_h_bf16[tag][-1:],
                norm_w,
                cfg.rms_norm_eps,
                zero_centered=cfg.zero_centered_rmsnorm,
            )
            normed_dec_bf16[tag] = [
                qwen3_rms_norm(
                    h_step_16,
                    norm_w,
                    cfg.rms_norm_eps,
                    zero_centered=cfg.zero_centered_rmsnorm,
                )
                for h_step_16 in dec_h_bf16[tag]
            ]
    del norm_w, pre_h, dec_h, pre_h_bf16, dec_h_bf16
    release_host_memory()
    _sample_mem("after_final_norm")

    lm_head_w = loader.load_tensor("lm_head.weight")
    results: dict[str, dict[str, Any]] = {}
    for tag in requests:
        pre_logits = _chunked_fp32_lm_head(normed_pre[tag], lm_head_w)
        dec_logits = [_chunked_fp32_lm_head(hn, lm_head_w) for hn in normed_dec[tag]]
        entry: dict[str, Any] = {
            "prefill_logits": pre_logits,
            "decode_logits": dec_logits,
            "layer_outputs": captured_layers.get(tag),
        }
        if include_bf16:
            entry["prefill_logits_bf16"] = _chunked_bf16_lm_head(normed_pre_bf16[tag], lm_head_w)
            entry["decode_logits_bf16"] = [
                _chunked_bf16_lm_head(hn, lm_head_w) for hn in normed_dec_bf16[tag]
            ]
        results[tag] = entry
    del lm_head_w, normed_pre, normed_dec, normed_pre_bf16, normed_dec_bf16
    release_host_memory()
    _sample_mem("after_lm_head")

    mem_stats = {
        "peak_vm_rss_bytes": peak_rss,
        "peak_vm_hwm_bytes": peak_hwm,
        "limit_bytes": max_host_bytes,
    }
    return results, mem_stats


@pytest.mark.cpu
def test_p2_1_streaming_cpu_golden_equivalence_and_host_memory_guard(tmp_path: Path) -> None:
    cfg = make_test_full_config()
    model_w = make_synthetic_model_weights(cfg, seed=20261211)
    pt_dir = tmp_path / "pt_stream_golden"
    _build_synthetic_pt_model_dir(pt_dir, cfg, model_w)

    ids_pre = [1, 7, 13, 19, 25, 31, 37]
    dec_toks = [41, 43, 47, 53]

    # Monolithic baseline
    st = Qwen38RequestState.zeros(cfg, max_seq=160)
    mono_pre, st = qwen3_8_forward_prefill(
        ids_pre,
        model_w,
        cfg,
        st,
        gdn_compute_dtype=torch.float32,
        attn_mlp_compute_dtype=torch.float32,
    )
    mono_decs: list[torch.Tensor] = []
    for tok in dec_toks:
        dl, st = qwen3_8_forward_decode_step(
            tok,
            model_w,
            cfg,
            st,
            gdn_compute_dtype=torch.float32,
            attn_mlp_compute_dtype=torch.float32,
        )
        mono_decs.append(dl)

    # Layer-by-layer streaming CPU golden
    streamed, mem_stats = _stream_cpu_golden_requests(
        pt_dir,
        cfg,
        {
            "seq": {
                "prefill_ids": ids_pre,
                "decode_ids": dec_toks,
                "capture_layers": True,
                "max_seq": 160,
            }
        },
        verify_sha256=True,
    )
    seq_res = streamed["seq"]
    assert torch.equal(seq_res["prefill_logits"], mono_pre)
    assert len(seq_res["decode_logits"]) == len(dec_toks)
    for got, exp in zip(seq_res["decode_logits"], mono_decs):
        assert torch.equal(got, exp)
    assert seq_res["layer_outputs"] is not None
    assert len(seq_res["layer_outputs"]) == cfg.num_hidden_layers
    assert mem_stats["peak_vm_hwm_bytes"] < HOST_PEAK_RSS_LIMIT_BYTES


@pytest.mark.cpu
def test_p2_1_option1_dual_reference_contract_and_frozen_p2_unchanged() -> None:
    # 1. P2.0 FROZEN_P2_THRESHOLDS must remain completely unchanged.
    assert FROZEN_P2_THRESHOLDS.logits_max_rel_l2 == 0.03
    assert FROZEN_P2_THRESHOLDS.logits_min_cos == 0.995
    assert FROZEN_P2_THRESHOLDS.logits_min_top_k_overlap == 0.8
    assert FROZEN_P2_THRESHOLDS.logits_require_argmax_match is True
    assert FROZEN_P2_THRESHOLDS.max_mismatch_ratio == 0.0
    assert FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio == 1e-3

    # 2. P2.1 Option 1 explicit dual-reference contract fields & bounds validation.
    c = P21_FULL_64L_DUAL_REF_CONTRACT
    assert c.matched_bf16_max_rel_l2 == 0.03
    assert c.matched_bf16_decode_logits_max_rel_l2 == 0.045
    assert c.matched_bf16_min_cos_sim == 0.999
    assert c.matched_bf16_min_top_k_overlap == 0.8
    assert c.matched_bf16_require_argmax_match is True
    assert c.full_64l_bf16_logits_max_rel_l2 == 0.06
    assert c.cross_fp32_min_cos_sim == 0.998
    assert c.cross_fp32_min_top_k_overlap == 0.8
    assert c.cross_fp32_require_argmax_match is True
    assert c.layer_max_rel_l2 == 0.03
    assert c.layer_min_cos_sim == 0.995
    assert c.early_layer_count == 4
    assert c.early_layer_max_mismatch_ratio == 1e-3

    with pytest.raises(ValueError, match="matched_bf16_decode_logits_max_rel_l2"):
        P21FullModelDualReferenceContract(matched_bf16_decode_logits_max_rel_l2=0.02)
    with pytest.raises(ValueError, match="full_64l_bf16_logits_max_rel_l2"):
        P21FullModelDualReferenceContract(full_64l_bf16_logits_max_rel_l2=0.04)
    with pytest.raises(ValueError, match="early_layer_count"):
        P21FullModelDualReferenceContract(early_layer_count=0)
    with pytest.raises(ValueError, match="matched_bf16_min_cos_sim"):
        P21FullModelDualReferenceContract(matched_bf16_min_cos_sim=1.5)

    # 3. Dual-reference evaluator: prefill enforces <=0.03, decode enforces <=0.045, both reject violations.
    ok_bf16 = {"nan_inf_count": 0, "rel_l2": 0.025, "cos_sim": 0.9993, "min_top_k_overlap": 1.0, "argmax_match": True}
    ok_fp32 = {"nan_inf_count": 0, "rel_l2": 0.050, "cos_sim": 0.9988, "min_top_k_overlap": 1.0, "argmax_match": True}
    assert c.evaluate_dual_logits(ok_bf16, ok_fp32)["passed"] is True

    dec_edge_bf16 = {**ok_bf16, "rel_l2": 0.040}
    res_prefill_reject = c.evaluate_dual_logits(dec_edge_bf16, ok_fp32, is_decode=False)
    assert res_prefill_reject["matched_bf16_passed"] is False and res_prefill_reject["passed"] is False
    res_decode_accept = c.evaluate_dual_logits(dec_edge_bf16, ok_fp32, is_decode=True)
    assert res_decode_accept["phase"] == "decode"
    assert res_decode_accept["matched_bf16_max_rel_l2_limit"] == 0.045
    assert res_decode_accept["passed"] is True

    bad_dec_bf16 = {**ok_bf16, "rel_l2": 0.046}
    res_decode_reject = c.evaluate_dual_logits(bad_dec_bf16, ok_fp32, is_decode=True)
    assert res_decode_reject["matched_bf16_passed"] is False and res_decode_reject["passed"] is False

    bad_bf16_rel = {**ok_bf16, "rel_l2": 0.031}
    res_bad_bf16 = c.evaluate_dual_logits(bad_bf16_rel, ok_fp32)
    assert res_bad_bf16["matched_bf16_passed"] is False and res_bad_bf16["passed"] is False

    bad_fp32_rel = {**ok_fp32, "rel_l2": 0.061}
    res_bad_fp32 = c.evaluate_dual_logits(ok_bf16, bad_fp32_rel)
    assert res_bad_fp32["cross_fp32_passed"] is False and res_bad_fp32["passed"] is False

    bad_fp32_arg = {**ok_fp32, "argmax_match": False}
    assert c.evaluate_dual_logits(ok_bf16, bad_fp32_arg)["passed"] is False

    # 4. 64-layer hidden-state evaluator: enforce mismatch_ratio<=1e-3 on L0..L3, rel_l2<=0.03 & cos>=0.995 on L0..L63.
    layers_ok = [
        {
            "rel_l2": 0.02 if i >= 4 else 0.003,
            "cos_sim": 0.9998,
            "nan_inf_count": 0,
            "mismatch_count": 2000 if i >= 4 else 0,
            "numel": 87040,
            "mismatch_ratio": (2000 / 87040) if i >= 4 else 0.0,
        }
        for i in range(64)
    ]
    eval_ok = c.evaluate_64l_hidden_layers(layers_ok)
    assert eval_ok["passed"] is True
    assert eval_ok["failed_layers"] == ()

    layers_bad_l2 = [dict(x) for x in layers_ok]
    layers_bad_l2[2]["mismatch_ratio"] = 0.002
    eval_bad_l2 = c.evaluate_64l_hidden_layers(layers_bad_l2)
    assert eval_bad_l2["passed"] is False and eval_bad_l2["failed_layers"] == (2,)

    layers_bad_l50 = [dict(x) for x in layers_ok]
    layers_bad_l50[50]["rel_l2"] = 0.035
    eval_bad_l50 = c.evaluate_64l_hidden_layers(layers_bad_l50)
    assert eval_bad_l50["passed"] is False and eval_bad_l50["failed_layers"] == (50,)


@pytest.mark.cpu
def test_p2_1_gdn_linear_compute_dtype_true_bf16_and_backward_compat() -> None:
    from ail.models.qwen3_8_gdn.full_golden import (
        gdn_decoder_layer_decode_step,
        gdn_decoder_layer_prefill,
    )
    from ail.models.qwen3_8_gdn.golden import gdn_block_decode_step, gdn_block_prefill
    from ail.models.qwen3_8_gdn.state import GdnRequestState

    cfg = make_test_full_config()
    model_w = make_synthetic_model_weights(cfg, seed=20261212)
    lw0 = model_w.layers[0]
    assert isinstance(lw0, GdnDecoderLayerWeights)

    gen = torch.Generator(device="cpu").manual_seed(99)
    x_pre = torch.randn((5, cfg.hidden_size), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    x_dec = torch.randn((1, cfg.hidden_size), generator=gen, dtype=torch.float32).to(torch.bfloat16)

    # 1. Backward compatibility: `linear_compute_dtype=None` is bit-identical to default.
    st_a = GdnRequestState.zeros(cfg.gdn_config)
    st_b = GdnRequestState.zeros(cfg.gdn_config)
    o_a, st_a = gdn_block_prefill(x_pre, lw0.linear_attn, cfg.gdn_config, st_a, compute_dtype=torch.float32)
    o_b, st_b = gdn_block_prefill(
        x_pre, lw0.linear_attn, cfg.gdn_config, st_b, compute_dtype=torch.float32, linear_compute_dtype=None
    )
    assert torch.equal(o_a, o_b)
    assert torch.equal(st_a.conv_state, st_b.conv_state)
    assert torch.equal(st_a.recurrent_state, st_b.recurrent_state)

    d_a, st_a = gdn_block_decode_step(x_dec, lw0.linear_attn, cfg.gdn_config, st_a, compute_dtype=torch.float32)
    d_b, st_b = gdn_block_decode_step(
        x_dec, lw0.linear_attn, cfg.gdn_config, st_b, compute_dtype=torch.float32, linear_compute_dtype=None
    )
    assert torch.equal(d_a, d_b)

    # 2. True-BF16 mode: GDN Linear GEMMs run in BF16 while conv/recurrent states stay FP32.
    st_l_a = GdnRequestState.zeros(cfg.gdn_config)
    out_true, st_true = gdn_decoder_layer_prefill(
        x_pre,
        lw0,
        cfg,
        st_l_a,
        gdn_compute_dtype=torch.float32,
        mlp_compute_dtype=torch.bfloat16,
        gdn_linear_compute_dtype=torch.bfloat16,
    )
    assert out_true.dtype == torch.bfloat16
    assert st_true.conv_state.dtype == torch.float32
    assert st_true.recurrent_state.dtype == torch.float32
    d_true, st_true2 = gdn_decoder_layer_decode_step(
        x_dec,
        lw0,
        cfg,
        st_true,
        gdn_compute_dtype=torch.float32,
        mlp_compute_dtype=torch.bfloat16,
        gdn_linear_compute_dtype=torch.bfloat16,
    )
    assert d_true.dtype == torch.bfloat16 and torch.isfinite(d_true).all()
    assert st_true2.conv_state.dtype == torch.float32
    assert st_true2.recurrent_state.dtype == torch.float32


# ---------------------------------------------------------------------------
# Ascend950 PR Real-Weight 64-Layer NPU Verification Suite (P2.1)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def full_64l_npu_session() -> Any:
    """Module-scoped resident 64-layer Qwen3.8-27B NPU session (streaming load, <12 GiB Host RSS)."""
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
    try:
        import time as _time

        _t0 = _time.perf_counter()
        print("[P2.1_SESSION] calling runner.prepare()...", flush=True)
        runner.prepare()
        assert runner.registered_callable_count() == 32
        print(
            f"[P2.1_SESSION] prepare() done in {_time.perf_counter() - _t0:.2f}s (callables=32)",
            flush=True,
        )

        _t1 = _time.perf_counter()
        print(f"[P2.1_SESSION] streaming runner.load_weights({weights_dir})...", flush=True)
        runner.load_weights(weights_dir)
        release_host_memory()
        rss_b, hwm_b = _read_proc_mem_status_bytes()
        print(
            f"[P2.1_SESSION] runner.load_weights() done in {_time.perf_counter() - _t1:.2f}s; "
            f"Host VmRSS={rss_b / (1024**3):.2f} GiB, VmHWM={hwm_b / (1024**3):.2f} GiB",
            flush=True,
        )
        assert max(rss_b, hwm_b) < HOST_PEAK_RSS_LIMIT_BYTES, (
            f"Host memory after NPU weight load exceeded 12 GiB: "
            f"VmRSS={rss_b / (1024**3):.2f} GiB, VmHWM={hwm_b / (1024**3):.2f} GiB"
        )
        yield {
            "cfg": cfg,
            "weights_dir": weights_dir,
            "ev_dir": ev_dir,
            "backend": backend,
            "runner": runner,
            "tokenizer": tokenizer,
            "callable_count_prepare": runner.registered_callable_count(),
            "host_rss_after_load_bytes": rss_b,
            "host_hwm_after_load_bytes": hwm_b,
        }
    finally:
        runner.close()
        backend.close()
        release_host_memory()


@pytest.mark.npu
@pytest.mark.requires_full_weights
def test_npu_qwen3_8_64l_prefill_t17_and_t130_plus_32_decode_logits_parity(
    full_64l_npu_session: dict[str, Any],
) -> None:
    cfg: Qwen38FullConfig = full_64l_npu_session["cfg"]
    runner: PyPTOQwen38Runner = full_64l_npu_session["runner"]
    backend: PyPTOBackend = full_64l_npu_session["backend"]
    weights_dir: Path = full_64l_npu_session["weights_dir"]
    ev_dir: Path = full_64l_npu_session["ev_dir"]

    report: dict[str, Any] = {
        "revision": QWEN3_8_27B_BF16_REVISION,
        "callable_count_prepare": runner.registered_callable_count(),
        "aicpu_dlopen_count_prepare": int(backend.stats()["aicpu_dlopen_count"]),
        "host_rss_after_load_bytes": int(full_64l_npu_session["host_rss_after_load_bytes"]),
        "host_hwm_after_load_bytes": int(full_64l_npu_session["host_hwm_after_load_bytes"]),
    }

    # 1. NPU Non-aligned T=17 prefill (+ 64-layer capture diagnostic)
    runner.reset()
    ids_17 = [
        IM_START_TOKEN_ID, 8948, 198, 2610, 525, 264, 10950, 17847, 13,
        IM_END_TOKEN_ID, 198, IM_START_TOKEN_ID, 872, 198, 9707, 11, 2117,
    ]
    print("[P2.1_T17] running NPU prefill(T=17, capture_layer_outputs=True)...", flush=True)
    npu_l17, npu_layers17 = runner.prefill(ids_17, capture_layer_outputs=True)
    assert isinstance(npu_l17, torch.Tensor) and isinstance(npu_layers17, dict)

    # 2. NPU T=130 (>= 128) prefill + 32 continuous decode steps (pos=130..161)
    runner.reset()
    ids_130 = [
        IM_START_TOKEN_ID, 8948, 198, 2610, 525, 264, 10950, 17847, 13,
        IM_END_TOKEN_ID, 198, IM_START_TOKEN_ID, 872, 198,
    ]
    while len(ids_130) < 129:
        ids_130.extend([100 + (len(ids_130) % 500), 220, 15, 16, 17, 11])
    ids_130 = ids_130[:129] + [IM_END_TOKEN_ID]
    assert len(ids_130) == 130

    stats_before_pre = dict(backend.stats())
    print("[P2.1_T130] running NPU prefill(T=130)...", flush=True)
    npu_l130 = runner.prefill(ids_130)
    assert isinstance(npu_l130, torch.Tensor)
    assert runner.last_execution_result is not None
    assert runner.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
    assert runner.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0

    stats_before_dec = dict(backend.stats())
    dec_inputs_32: list[int] = []
    npu_dec_logits: list[torch.Tensor] = []
    next_tok = int(torch.argmax(npu_l130[-1]).item())
    print("[P2.1_DEC] running 32 continuous NPU decode steps (pos=130..161)...", flush=True)
    for step in range(32):
        dec_inputs_32.append(next_tok)
        npu_step = runner.decode_step(next_tok)
        assert isinstance(npu_step, torch.Tensor)
        assert runner.last_execution_result is not None
        assert runner.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
        assert runner.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0
        npu_dec_logits.append(npu_step)
        next_tok = int(torch.argmax(npu_step[-1]).item())

    stats_after_dec = dict(backend.stats())
    dec_h2d_delta = int(stats_after_dec["h2d_bytes"]) - int(stats_before_dec["h2d_bytes"])
    assert dec_h2d_delta == 32 * 4, f"Expected 32*4=128B H2D during 32 decode steps, got {dec_h2d_delta}"
    assert runner.registered_callable_count() == 32
    assert int(stats_after_dec["aicpu_dlopen_count"]) == int(stats_before_pre["aicpu_dlopen_count"])

    # 3. Single streaming layer-by-layer CPU golden pass for T=17 and T=130 + 32 decode steps
    print("[P2.1_GOLDEN] running streaming 64L CPU golden (T=17 + T=130 + 32 decode)...", flush=True)
    golden_res, golden_mem = _stream_cpu_golden_requests(
        weights_dir,
        cfg,
        {
            "t17": {
                "prefill_ids": ids_17,
                "decode_ids": (),
                "capture_layers": True,
                "max_seq": DEFAULT_P2_MAX_SEQ,
            },
            "t130_dec32": {
                "prefill_ids": ids_130,
                "decode_ids": dec_inputs_32,
                "capture_layers": False,
                "max_seq": DEFAULT_P2_MAX_SEQ,
            },
        },
        verify_sha256=False,
    )
    print(
        f"[P2.1_GOLDEN_MEM] peak_vm_rss={golden_mem['peak_vm_rss_bytes'] / (1024**3):.2f} GiB, "
        f"peak_vm_hwm={golden_mem['peak_vm_hwm_bytes'] / (1024**3):.2f} GiB",
        flush=True,
    )

    gold_l17 = golden_res["t17"]["prefill_logits"]
    gold_l17_bf16 = golden_res["t17"]["prefill_logits_bf16"]
    gold_layers17 = golden_res["t17"]["layer_outputs"]
    assert (
        isinstance(gold_l17, torch.Tensor)
        and isinstance(gold_l17_bf16, torch.Tensor)
        and isinstance(gold_layers17, dict)
    )

    per_layer_metrics: list[dict[str, Any]] = []
    for idx in range(cfg.num_hidden_layers):
        lm = eval_tensor_metrics(
            npu_layers17[idx],
            gold_layers17[idx],
            rtol=FROZEN_P2_THRESHOLDS.rtol,
            atol=FROZEN_P2_THRESHOLDS.atol,
            max_rel_l2=P21_FULL_64L_DUAL_REF_CONTRACT.layer_max_rel_l2,
            min_cos_sim=P21_FULL_64L_DUAL_REF_CONTRACT.layer_min_cos_sim,
            max_mismatch_ratio=P21_FULL_64L_DUAL_REF_CONTRACT.early_layer_max_mismatch_ratio,
        )
        per_layer_metrics.append(lm)

    layers_contract_eval = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_64l_hidden_layers(per_layer_metrics)
    per_layer_17: dict[str, Any] = {}
    for idx, row in enumerate(layers_contract_eval["layers"]):
        lm = per_layer_metrics[idx]
        per_layer_17[f"L{idx}"] = {
            "rel_l2": row["rel_l2"],
            "cos_sim": row["cos_sim"],
            "nan_inf_count": row["nan_inf_count"],
            "mismatch_count": row["mismatch_count"],
            "numel": row["numel"],
            "mismatch_ratio": row["mismatch_ratio"],
            "early_mismatch_enforced": row["early_mismatch_enforced"],
            "max_abs": lm["max_abs"],
            "passed": row["passed"],
        }
        print(
            f"[P2.1_T17_L{idx:02d}] ltype={cfg.layer_types[idx][:3]} "
            f"rel_l2={row['rel_l2']:.6f} cos={row['cos_sim']:.6f} "
            f"mismatch={row['mismatch_count']}/{row['numel']} ({row['mismatch_ratio']:.6f}) "
            f"max_abs={lm['max_abs']:.6f} pass={row['passed']}",
            flush=True,
        )

    m_l17_fp32 = eval_logits_metrics(npu_l17, gold_l17)
    m_l17_bf16 = eval_logits_metrics(npu_l17, gold_l17_bf16)
    m_l17_dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(m_l17_bf16, m_l17_fp32)
    print(
        f"[P2.1_T17_LOGITS] dual_pass={m_l17_dual['passed']} "
        f"vs_bf16(rel_l2={m_l17_bf16['rel_l2']:.6f}, cos={m_l17_bf16['cos_sim']:.6f}, argmax={m_l17_bf16['argmax_match']}) "
        f"vs_fp32(rel_l2={m_l17_fp32['rel_l2']:.6f}, cos={m_l17_fp32['cos_sim']:.6f}, argmax={m_l17_fp32['argmax_match']})",
        flush=True,
    )
    report["t17_logits_dual"] = m_l17_dual
    report["t17_logits_vs_cpu_bf16"] = m_l17_bf16
    report["t17_logits_vs_cpu_fp32"] = m_l17_fp32
    report["t17_layers_contract"] = {
        k: v for k, v in layers_contract_eval.items() if k != "layers"
    }
    report["t17_per_layer_summary"] = per_layer_17

    gold_l130 = golden_res["t130_dec32"]["prefill_logits"]
    gold_l130_bf16 = golden_res["t130_dec32"]["prefill_logits_bf16"]
    m_l130_fp32 = eval_logits_metrics(npu_l130, gold_l130)
    m_l130_bf16 = eval_logits_metrics(npu_l130, gold_l130_bf16)
    m_l130_dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(m_l130_bf16, m_l130_fp32)
    print(
        f"[P2.1_T130_LOGITS] dual_pass={m_l130_dual['passed']} "
        f"vs_bf16(rel_l2={m_l130_bf16['rel_l2']:.6f}, cos={m_l130_bf16['cos_sim']:.6f}, topk={m_l130_bf16['top_k_overlap']:.2f}, argmax={m_l130_bf16['argmax_match']}) "
        f"vs_fp32(rel_l2={m_l130_fp32['rel_l2']:.6f}, cos={m_l130_fp32['cos_sim']:.6f}, topk={m_l130_fp32['top_k_overlap']:.2f}, argmax={m_l130_fp32['argmax_match']})",
        flush=True,
    )
    report["t130_logits_dual"] = m_l130_dual
    report["t130_logits_vs_cpu_bf16"] = m_l130_bf16
    report["t130_logits_vs_cpu_fp32"] = m_l130_fp32

    decode_steps_report: list[dict[str, Any]] = []
    for step in range(32):
        m_step_fp32 = eval_logits_metrics(
            npu_dec_logits[step], golden_res["t130_dec32"]["decode_logits"][step]
        )
        m_step_bf16 = eval_logits_metrics(
            npu_dec_logits[step], golden_res["t130_dec32"]["decode_logits_bf16"][step]
        )
        m_step_dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(
            m_step_bf16, m_step_fp32, is_decode=True
        )
        decode_steps_report.append(
            {
                "step": step,
                "pos": 130 + step,
                "token_in": dec_inputs_32[step],
                "passed": m_step_dual["passed"],
                "matched_bf16_passed": m_step_dual["matched_bf16_passed"],
                "cross_fp32_passed": m_step_dual["cross_fp32_passed"],
                "vs_cpu_bf16": m_step_bf16,
                "vs_cpu_fp32": m_step_fp32,
            }
        )
        print(
            f"[P2.1_DEC_{step:02d}] pos={130 + step} tok={dec_inputs_32[step]} "
            f"bf16(rel={m_step_bf16['rel_l2']:.6f}, cos={m_step_bf16['cos_sim']:.6f}, topk={m_step_bf16['top_k_overlap']:.2f}, arg={m_step_bf16['argmax_match']}) "
            f"fp32(rel={m_step_fp32['rel_l2']:.6f}, cos={m_step_fp32['cos_sim']:.6f}, topk={m_step_fp32['top_k_overlap']:.2f}, arg={m_step_fp32['argmax_match']}) "
            f"pass={m_step_dual['passed']}",
            flush=True,
        )

    report["decode_32_steps"] = decode_steps_report
    report["decode_32_h2d_bytes"] = dec_h2d_delta
    report["host_memory_golden"] = golden_mem
    (ev_dir / "p2_1_logits_parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    assert layers_contract_eval["passed"] is True, (
        f"T=17 64L hidden-state contract failed on layers {layers_contract_eval['failed_layers']}"
    )
    assert m_l17_dual["passed"] is True, f"T=17 64L dual-ref logits parity failed: {m_l17_dual}"
    assert m_l130_dual["passed"] is True, f"T=130 64L dual-ref logits parity failed: {m_l130_dual}"
    for m_step in decode_steps_report:
        assert m_step["passed"] is True, f"Decode step={m_step['step']} dual-ref failed: {m_step}"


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
    weights_dir: Path = full_64l_npu_session["weights_dir"]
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
        print(f"[P2.1_GEN_{tag}] ({len(prompt_ids)}+{len(gen_ids)} tok): {out_text!r}", flush=True)

    # Verify streaming CPU golden prefill logits parity on the Python coding prompt too.
    runner.reset()
    code_ids = tokenizer.encode(prompts[2][1])
    npu_code_logits = runner.prefill(code_ids)
    assert isinstance(npu_code_logits, torch.Tensor)
    gold_code_res, code_mem = _stream_cpu_golden_requests(
        weights_dir,
        cfg,
        {
            "python_code": {
                "prefill_ids": code_ids,
                "decode_ids": (),
                "capture_layers": False,
                "max_seq": DEFAULT_P2_MAX_SEQ,
            }
        },
        verify_sha256=False,
    )
    gold_code_logits = gold_code_res["python_code"]["prefill_logits"]
    gold_code_logits_bf16 = gold_code_res["python_code"]["prefill_logits_bf16"]
    code_m_fp32 = eval_logits_metrics(npu_code_logits, gold_code_logits)
    code_m_bf16 = eval_logits_metrics(npu_code_logits, gold_code_logits_bf16)
    code_m_dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(code_m_bf16, code_m_fp32)
    print(
        f"[P2.1_CODE_LOGITS] dual_pass={code_m_dual['passed']} "
        f"vs_bf16(rel_l2={code_m_bf16['rel_l2']:.6f}, cos={code_m_bf16['cos_sim']:.6f}, topk={code_m_bf16['top_k_overlap']:.2f}, arg={code_m_bf16['argmax_match']}) "
        f"vs_fp32(rel_l2={code_m_fp32['rel_l2']:.6f}, cos={code_m_fp32['cos_sim']:.6f}, topk={code_m_fp32['top_k_overlap']:.2f}, arg={code_m_fp32['argmax_match']})",
        flush=True,
    )

    # Benchmark >= 128 token non-64-aligned prefill + 32 decode steps cleanly for profile_summary
    runner.reset()
    long_items = " ".join(f"item_{i}={i * 3 + 1}," for i in range(16))
    long_prompt = format_chat_prompt(f"List the last three values from: {long_items}", enable_thinking=False)
    long_ids = tokenizer.encode(long_prompt)
    assert len(long_ids) >= 128 and len(long_ids) % 64 != 0
    _ = runner.generate(long_ids, max_new_tokens=32, eos_token_ids=())

    summary = runner.profile_summary()
    rss_b, hwm_b = _read_proc_mem_status_bytes()
    full_report = {
        "samples": samples,
        "python_prompt_logits_dual": code_m_dual,
        "python_prompt_logits_vs_cpu_bf16": code_m_bf16,
        "python_prompt_logits_vs_cpu_fp32": code_m_fp32,
        "python_prompt_host_memory": code_mem,
        "host_vm_rss_bytes": rss_b,
        "host_vm_hwm_bytes": hwm_b,
        "profile_summary": summary,
    }
    (ev_dir / "p2_1_generation_and_profile_report.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[P2.1_PROFILE_SUMMARY] {json.dumps(summary, indent=2)}", flush=True)

    assert code_m_dual["passed"] is True, f"Python prompt dual-ref logits failed: {code_m_dual}"
    assert max(rss_b, hwm_b) < HOST_PEAK_RSS_LIMIT_BYTES
    assert int(summary["resident_weights_bytes"]) == 53_791_996_928
    assert int(full_64l_npu_session["callable_count_prepare"]) == 32
    assert 31 <= int(summary["registered_callable_count"]) <= 35
    assert int(summary["inter_layer_h2d_bytes"]) == 0
    assert int(summary["inter_layer_d2h_bytes"]) == 0
    assert float(summary["prefill_latency_ms"]) > 0.0
    assert float(summary["decode_latency_ms"]) > 0.0
    assert float(summary["tokens_per_sec"]) > 0.0
