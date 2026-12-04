"""Shared fixtures, markers, lazy M1-M4 symbol loaders, and golden helpers for P2 E2E tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import importlib
import json
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest
import torch

from ail.backends.pypto.attn_runner import (
    AttnWeightHandles,
    alloc_attn_weight_handles,
    free_attn_weight_handles,
)
from ail.backends.pypto.checkpoint import (
    StreamingSafetensorsLoader,
    release_host_memory,
)
from ail.backends.pypto.p2_contracts import P21_FULL_64L_DUAL_REF_CONTRACT
from ail.contracts import BackendTarget, BufferHandle, BufferSpec, DeviceBackend, ExecutionResult
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    P2NumericalThresholds,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_logits_metrics,
    eval_tensor_metrics,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
    qwen3_rms_norm,
)
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
    Qwen38ModelWeights,
    expected_group_tensor_specs,
    make_synthetic_model_weights,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IM_START_TOKEN_ID,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    Qwen38Tokenizer,
    bytes_to_unicode,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
STRICT_E2E_ENV = "AIL_P2_E2E_STRICT"
HOST_PEAK_RSS_LIMIT_BYTES = 12 * (1024 ** 3)

_BYTE_TO_UNI = bytes_to_unicode()
_BACKEND_PROGRAM_TRACKERS: dict[int, dict[str, Any]] = {}


def _install_backend_program_tracker(backend: DeviceBackend) -> None:
    """Attach an opaque-box compile/register tracker on a DeviceBackend instance."""
    key = id(backend)
    if key in _BACKEND_PROGRAM_TRACKERS:
        return
    state: dict[str, Any] = {
        "compiled_ids": set(),
        "registered_ids": set(),
        "compile_calls": 0,
        "register_calls": 0,
    }
    _BACKEND_PROGRAM_TRACKERS[key] = state
    orig_compile = backend.compile
    orig_register = backend.register

    def _tracked_compile(*args: Any, **kwargs: Any) -> Any:
        handle = orig_compile(*args, **kwargs)
        state["compile_calls"] += 1
        prog_id = getattr(handle, "program_id", None)
        if isinstance(prog_id, str) and prog_id:
            state["compiled_ids"].add(prog_id)
        return handle

    def _tracked_register(program: Any, *args: Any, **kwargs: Any) -> Any:
        handle = orig_register(program, *args, **kwargs)
        state["register_calls"] += 1
        prog_id = getattr(handle, "program_id", None) or getattr(program, "program_id", None)
        if isinstance(prog_id, str) and prog_id:
            state["registered_ids"].add(prog_id)
        return handle

    setattr(backend, "compile", _tracked_compile)
    setattr(backend, "register", _tracked_register)


def backend_registered_callable_count(backend: DeviceBackend) -> int:
    """Return registered callable/program count from public backend APIs or tracked calls."""
    for attr in ("registered_callable_count", "callable_count"):
        val = getattr(backend, attr, None)
        if callable(val):
            val = val()
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    for attr in ("registered_callables", "programs"):
        val = getattr(backend, attr, None)
        if isinstance(val, Mapping):
            return len(val)
        if isinstance(val, (set, frozenset, list, tuple)):
            return len(val)
    stats_fn = getattr(backend, "stats", None)
    if callable(stats_fn):
        stats = stats_fn()
        if isinstance(stats, Mapping):
            for key in ("registered_callable_count", "callable_count", "registered_programs"):
                if (
                    key in stats
                    and isinstance(stats[key], int)
                    and not isinstance(stats[key], bool)
                ):
                    return int(stats[key])
    tracker = _BACKEND_PROGRAM_TRACKERS.get(id(backend))
    if tracker is not None:
        unique_ids = tracker["registered_ids"] | tracker["compiled_ids"]
        return max(len(unique_ids), int(tracker["compile_calls"]))
    return 0


def pytest_configure(config: pytest.Config) -> None:
    """Register P2-specific tier, milestone, and weight-gate markers under --strict-markers."""
    for spec in (
        "p2_e2e_tier1: P2 E2E Tier 1 feature coverage tests",
        "p2_e2e_tier2: P2 E2E Tier 2 boundary and negative tests",
        "p2_e2e_tier3: P2 E2E Tier 3 cross-feature combination tests",
        "p2_e2e_tier4: P2 E2E Tier 4 real-world application scenario tests",
        "p2_e2e_tier5: P2 E2E Tier 5 white-box adversarial hardening tests",
        "p2_m1: Requires Milestone M1 (PyPTOAttnBlock / PyPTOAttnRunner)",
        "p2_m2: Requires Milestone M2 (PyPTOMlpNormRunner / PyPTOTokenIO)",
        "p2_m3: Requires Milestone M3 (PyPTOGdnSharedExecutor / PyPTODecoderLayerRunner / StreamingCheckpointLoader)",
        "p2_m4: Requires Milestone M4 (PyPTOQwen38Runner)",
        "requires_p2_weights: Requires P2.0 Gate-1 downloaded weights",
        "requires_full_weights: Requires P2.1 Gate-2 full 64-layer weights and tokenizer.json",
    ):
        config.addinivalue_line("markers", spec)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run non-full-weight tests before `requires_full_weights` tests so at most one ChipWorker runs."""
    regular = [item for item in items if item.get_closest_marker("requires_full_weights") is None]
    full_w = [item for item in items if item.get_closest_marker("requires_full_weights") is not None]
    if regular and full_w:
        items[:] = regular + full_w


def is_strict_e2e() -> bool:
    """Return True when strict M5 acceptance mode is enabled (`AIL_P2_E2E_STRICT=1`)."""
    return os.environ.get(STRICT_E2E_ENV, "").strip() == "1"


def require_p2_symbol(module_name: str, symbol_name: str) -> Any:
    """Lazy-import planned M1-M4 symbols inside test bodies.

    Under `AIL_P2_E2E_STRICT=1`, missing modules or missing symbols fail loudly.
    Otherwise, an unmerged milestone module (`ModuleNotFoundError` for `module_name`)
    skips cleanly while a module that exists without `symbol_name` fails loudly.
    """
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if is_strict_e2e():
            pytest.fail(
                f"Strict P2 E2E failure: required module {module_name!r} is missing ({exc})",
                pytrace=False,
            )
        if exc.name == module_name or (exc.name is not None and module_name.startswith(exc.name)):
            pytest.skip(f"Milestone module {module_name!r} is not integrated yet: {exc}")
        pytest.fail(
            f"Broken transitive import while loading {module_name!r}: {exc}",
            pytrace=False,
        )
    except ImportError as exc:
        pytest.fail(f"Failed importing module {module_name!r}: {exc}", pytrace=False)

    if not hasattr(mod, symbol_name):
        pytest.fail(
            f"Module {module_name!r} is missing required public symbol {symbol_name!r}",
            pytrace=False,
        )
    return getattr(mod, symbol_name)


def resolve_p2_npu_backend(target: BackendTarget) -> DeviceBackend:
    """Instantiate PyPTO DeviceBackend opaque-box style with strict/progressive semantics."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not visible:
        if is_strict_e2e():
            pytest.fail(
                "Strict P2 E2E failure: ASCEND_RT_VISIBLE_DEVICES is empty for NPU test.",
                pytrace=False,
            )
        pytest.skip("ASCEND_RT_VISIBLE_DEVICES is empty; NPU execution skipped.")

    try:
        mod = importlib.import_module("ail.backends.pypto")
    except ImportError as exc:
        if is_strict_e2e():
            pytest.fail(
                f"Strict P2 E2E failure: ail.backends.pypto import failed: {exc}",
                pytrace=False,
            )
        pytest.skip(f"ail.backends.pypto is unavailable: {exc}")

    if hasattr(mod, "create_backend"):
        backend = mod.create_backend(target)
    elif hasattr(mod, "PyPTOBackend"):
        backend = mod.PyPTOBackend(target, save_kernels=False)
    else:
        pytest.fail("ail.backends.pypto must export PyPTOBackend or create_backend", pytrace=False)

    assert isinstance(backend, DeviceBackend)
    _install_backend_program_tracker(backend)
    return backend


@pytest.fixture
def make_p2_npu_backend() -> Iterator[Callable[..., DeviceBackend]]:
    """Factory fixture creating isolated Ascend950PR DeviceBackend instances."""
    created: list[DeviceBackend] = []

    def _factory(
        *,
        runtime_kind: str = "tensormap_and_ringbuffer",
        execution_mode: str = "onboard",
        device_id: int | None = None,
    ) -> DeviceBackend:
        resolved_device = (
            int(os.environ.get("AIL_LOGICAL_DEVICE_ID", "0"))
            if device_id is None
            else device_id
        )
        mode = "onboard" if execution_mode == "onboard" else "sim"
        target = BackendTarget(
            backend_type="ascend950",
            execution_mode=mode,
            runtime_kind=runtime_kind,
            device_id=resolved_device,
        )
        backend = resolve_p2_npu_backend(target)
        created.append(backend)
        return backend

    yield _factory

    for backend in reversed(created):
        _BACKEND_PROGRAM_TRACKERS.pop(id(backend), None)
        try:
            backend.close()
        except Exception:
            pass


@pytest.fixture
def p2_npu_backend(
    make_p2_npu_backend: Callable[..., DeviceBackend],
) -> DeviceBackend:
    """Default Ascend950PR onboard DeviceBackend (`tensormap_and_ringbuffer`)."""
    return make_p2_npu_backend(
        runtime_kind="tensormap_and_ringbuffer",
        execution_mode="onboard",
    )


def _candidate_weight_dirs(env_vars: tuple[str, ...]) -> list[Path]:
    candidates: list[Path] = []
    for var in env_vars:
        raw = os.environ.get(var, "").strip()
        if raw:
            p = Path(raw)
            candidates.append(p.parent if p.is_file() else p)
    for root in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        candidates.append(root / ".ail_weights" / "qwen3_8_27b")
    deduped: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            deduped.append(cand)
    return deduped


def _missing_asset(message: str, *, required: bool) -> None:
    if not required:
        return None
    if is_strict_e2e():
        pytest.fail(f"Strict P2 E2E failure: {message}", pytrace=False)
    pytest.skip(message)


def resolve_cached_layer0_gdn_path(*, required: bool = True) -> Path | None:
    """Locate cached `linear_attn_layer0.pt` across env vars and worktree parent dirs."""
    raw_env = os.environ.get("AIL_GDN_WEIGHTS_DIR", "").strip()
    if raw_env:
        p = Path(raw_env)
        if p.is_file():
            return p
        if (p / "linear_attn_layer0.pt").is_file():
            return p / "linear_attn_layer0.pt"
    for wdir in _candidate_weight_dirs(("AIL_GDN_WEIGHTS_DIR", "AIL_P2_WEIGHTS_DIR", "AIL_WEIGHTS_DIR")):
        cand = wdir / "linear_attn_layer0.pt"
        if cand.is_file():
            return cand
    _missing_asset("Cached linear_attn_layer0.pt not found.", required=required)
    return None


def resolve_p2_weights_dir(*, required: bool = True) -> Path | None:
    """Locate Gate-1 P2.0 real weights directory (beyond cached L0 GDN alone)."""
    gate1_markers = (
        "p2_0_manifest.json",
        "layer3_full.pt",
        "layer3_attn.pt",
        "layer3.pt",
        "l0_l3_llla.pt",
        "layer0_norms.pt",
        "norms_layer0.pt",
        "model.safetensors.index.json",
    )
    for wdir in _candidate_weight_dirs(
        ("AIL_P2_WEIGHTS_DIR", "AIL_FULL_WEIGHTS_DIR", "AIL_GDN_WEIGHTS_DIR", "AIL_WEIGHTS_DIR")
    ):
        if not wdir.is_dir():
            continue
        if any((wdir / m).is_file() for m in gate1_markers) or any(wdir.glob("*.safetensors")):
            return wdir
    _missing_asset(
        "P2.0 Gate-1 real weights directory not present (awaiting human weight approval).",
        required=required,
    )
    return None


def resolve_full_weights_dir(*, required: bool = True) -> Path | None:
    """Locate Gate-2 full 64-layer Qwen3.8-27B BF16 weights directory."""
    for wdir in _candidate_weight_dirs(
        ("AIL_FULL_WEIGHTS_DIR", "AIL_P2_WEIGHTS_DIR", "AIL_GDN_WEIGHTS_DIR", "AIL_WEIGHTS_DIR")
    ):
        if not wdir.is_dir():
            continue
        has_index = (wdir / "model.safetensors.index.json").is_file()
        has_shards = any(wdir.glob("*.safetensors"))
        has_manifest = (wdir / "full_model.manifest.json").is_file()
        has_pt_layout = (wdir / "p2_1_text_inventory_manifest.json").is_file() or (
            (wdir / "embed_tokens.pt").is_file()
            and (wdir / "final_norm.pt").is_file()
            and (wdir / "lm_head.pt").is_file()
            and (wdir / "layer63.pt").is_file()
        )
        if (has_index and has_shards) or has_manifest or has_pt_layout:
            return wdir
    _missing_asset(
        "P2.1 Gate-2 full 64-layer weights directory not present (awaiting human weight approval).",
        required=required,
    )
    return None


def resolve_tokenizer_files(*, required: bool = True) -> tuple[Path, Path | None] | None:
    """Locate `tokenizer.json` and optional `tokenizer_config.json`."""
    for wdir in _candidate_weight_dirs(
        (
            "AIL_TOKENIZER_DIR",
            "AIL_FULL_WEIGHTS_DIR",
            "AIL_P2_WEIGHTS_DIR",
            "AIL_GDN_WEIGHTS_DIR",
            "AIL_WEIGHTS_DIR",
        )
    ):
        tj = wdir / "tokenizer.json"
        if tj.is_file():
            tc = wdir / "tokenizer_config.json"
            return tj, (tc if tc.is_file() else None)
    _missing_asset(
        "Qwen3.8 tokenizer.json not found in external weights directory.",
        required=required,
    )
    return None


def resolve_survey_2_dir() -> Path | None:
    """Locate optional Survey 2 reference spec directory via `AIL_P2_SURVEY_2_DIR`."""
    env_dir = os.environ.get("AIL_P2_SURVEY_2_DIR", "").strip()
    if env_dir:
        cand = Path(env_dir)
        if cand.is_dir():
            return cand
    return None


def read_proc_mem_status_bytes() -> tuple[int, int]:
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


def chunked_fp32_lm_head(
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


def chunked_bf16_lm_head(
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


def stream_cpu_golden_requests(
    weights_dir: Path | str,
    cfg: Qwen38FullConfig,
    requests: Mapping[str, Mapping[str, Any]],
    *,
    verify_sha256: bool = False,
    include_bf16: bool = True,
    max_host_bytes: int = HOST_PEAK_RSS_LIMIT_BYTES,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Run strictly layer-by-layer streaming CPU golden (FP32 + optional BF16) under 12 GiB Host RAM."""
    loader = StreamingSafetensorsLoader(
        weights_dir,
        cfg,
        verify_cached_sha256=verify_sha256,
    )
    peak_rss = 0
    peak_hwm = 0

    def _sample_mem(stage: str) -> None:
        nonlocal peak_rss, peak_hwm
        rss, hwm = read_proc_mem_status_bytes()
        peak_rss = max(peak_rss, rss)
        peak_hwm = max(peak_hwm, hwm)
        if max(rss, hwm) > max_host_bytes:
            raise AssertionError(
                f"Host memory exceeded limit at {stage}: "
                f"VmRSS={rss / (1024**3):.2f} GiB, VmHWM={hwm / (1024**3):.2f} GiB "
                f"> limit={max_host_bytes / (1024**3):.2f} GiB"
            )

    embed_w = loader.load_tensor("model.language_model.embed_tokens.weight")
    pre_h: dict[str, torch.Tensor] = {}
    dec_h: dict[str, list[torch.Tensor]] = {}
    pre_h_bf16: dict[str, torch.Tensor] = {}
    dec_h_bf16: dict[str, list[torch.Tensor]] = {}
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
    del embed_w
    release_host_memory()
    _sample_mem("after_embed_tokens")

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
        pre_logits = chunked_fp32_lm_head(normed_pre[tag], lm_head_w)
        dec_logits = [chunked_fp32_lm_head(hn, lm_head_w) for hn in normed_dec[tag]]
        entry: dict[str, Any] = {
            "prefill_logits": pre_logits,
            "decode_logits": dec_logits,
        }
        if include_bf16:
            entry["prefill_logits_bf16"] = chunked_bf16_lm_head(normed_pre_bf16[tag], lm_head_w)
            entry["decode_logits_bf16"] = [
                chunked_bf16_lm_head(hn, lm_head_w) for hn in normed_dec_bf16[tag]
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


def to_torch_tensor(value: Any) -> torch.Tensor:
    """Convert `(Tensor, ExecutionResult)` tuple / HostArray / ExecutionResult into CPU torch.Tensor."""
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], ExecutionResult):
        return to_torch_tensor(value[0])
    if isinstance(value, ExecutionResult):
        for key in ("out", "output", "logits", "hidden", "y", "result"):
            if key in value.outputs:
                return to_torch_tensor(value.outputs[key])
        first_key = next(iter(value.outputs))
        return to_torch_tensor(value.outputs[first_key])
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    return torch.as_tensor(value)


def assert_p2_tensor_close(
    actual: Any,
    golden: torch.Tensor,
    *,
    mode: str = "prefill",
    core: bool = False,
    max_mismatch_ratio: float | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Assert tensor closeness using frozen `FROZEN_P2_THRESHOLDS`."""
    act_t = to_torch_tensor(actual)
    t = FROZEN_P2_THRESHOLDS
    if mode == "prefill":
        max_rel_l2 = t.prefill_max_rel_l2
        min_cos = t.core_prefill_min_cos if core else t.prefill_min_cos
    elif mode == "decode":
        max_rel_l2 = t.decode_step_max_rel_l2
        min_cos = t.decode_step_min_cos
    elif mode == "multi_step":
        max_rel_l2 = t.multi_step_max_rel_l2
        min_cos = t.multi_step_min_cos
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    eff_mismatch = t.max_mismatch_ratio if max_mismatch_ratio is None else float(max_mismatch_ratio)
    metrics = eval_tensor_metrics(
        act_t,
        golden,
        rtol=t.rtol,
        atol=t.atol,
        max_rel_l2=max_rel_l2,
        min_cos_sim=min_cos,
        max_mismatch_ratio=eff_mismatch,
    )
    assert metrics["passed"] is True, f"{label} failed FROZEN_P2_THRESHOLDS ({mode}): {metrics}"
    return metrics


def assert_p2_logits_close(
    actual_logits: Any,
    golden_logits: torch.Tensor,
    *,
    thresholds: P2NumericalThresholds = FROZEN_P2_THRESHOLDS,
    label: str = "",
) -> dict[str, Any]:
    """Assert full-model logits error, Top-K overlap, and Argmax/low-margin compliance."""
    act_t = to_torch_tensor(actual_logits)
    metrics = eval_logits_metrics(act_t, golden_logits, thresholds=thresholds)
    assert metrics["passed"] is True, f"{label} failed frozen logits metrics: {metrics}"
    return metrics


def assert_p2_64l_dual_logits_close(
    actual_logits: Any,
    golden_bf16: torch.Tensor,
    golden_fp32: torch.Tensor,
    *,
    is_decode: bool = False,
    label: str = "",
) -> dict[str, Any]:
    """Assert 64-layer real-BF16 logits under Project-Lead-approved `P21FullModelDualReferenceContract`."""
    act_t = to_torch_tensor(actual_logits)
    npu_last = act_t[-1:] if act_t.ndim == 2 and act_t.shape[0] > 1 else act_t.reshape(1, -1)
    m_bf16 = eval_logits_metrics(npu_last, golden_bf16)
    m_fp32 = eval_logits_metrics(npu_last, golden_fp32)
    dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(m_bf16, m_fp32, is_decode=is_decode)
    assert dual["passed"] is True, f"{label} failed P2.1 dual-reference contract: {dual}"
    return dual


def alloc_kv_cache_pair(
    backend: DeviceBackend,
    cfg: Qwen38FullConfig,
    max_seq: int,
    *,
    k_init: torch.Tensor | None = None,
    v_init: torch.Tensor | None = None,
) -> tuple[BufferHandle, BufferHandle]:
    """Allocate a device `[max_seq, num_kv_heads, head_dim]` BF16 `(k_cache, v_cache)` pair."""
    kv_shape = (max_seq, cfg.num_key_value_heads, cfg.head_dim)
    k_buf = backend.alloc_buffer(
        BufferSpec(kv_shape, "bf16", "state", zero_init=(k_init is None)),
        init_data=None if k_init is None else k_init.contiguous(),
    )
    v_buf = backend.alloc_buffer(
        BufferSpec(kv_shape, "bf16", "state", zero_init=(v_init is None)),
        init_data=None if v_init is None else v_init.contiguous(),
    )
    return k_buf, v_buf


def build_synthetic_tokenizer() -> Qwen38Tokenizer:
    """Create a deterministic byte-level Qwen38Tokenizer covering all 256 bytes and P2 special tokens."""
    vocab: dict[str, int] = {}
    for idx, ch in enumerate(_BYTE_TO_UNI.values()):
        vocab[ch] = idx
    next_id = len(vocab)

    raw_words = (
        "hello",
        " world",
        "def",
        " fib",
        "return",
        "system",
        "user",
        "assistant",
        "Qwen",
        "Python",
        "test",
        "ing",
    )
    merges: list[str] = []
    seen_merges: set[str] = set()
    for word in raw_words:
        encoded_chars = [_BYTE_TO_UNI[b] for b in word.encode("utf-8")]
        cur = encoded_chars[:]
        while len(cur) > 1:
            pair_str = f"{cur[0]} {cur[1]}"
            merged = cur[0] + cur[1]
            if pair_str not in seen_merges:
                seen_merges.add(pair_str)
                merges.append(pair_str)
            if merged not in vocab:
                vocab[merged] = next_id
                next_id += 1
            cur = [merged, *cur[2:]]

    added = {
        "<|endoftext|>": ENDOFTEXT_TOKEN_ID,
        "<|im_start|>": IM_START_TOKEN_ID,
        "<|im_end|>": IM_END_TOKEN_ID,
        "<think>": THINK_START_TOKEN_ID,
        "</think>": THINK_END_TOKEN_ID,
    }
    return Qwen38Tokenizer.from_vocab_merges(
        vocab=vocab,
        merges=merges,
        added_tokens=added,
        special_tokens=("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"),
        eos_token_ids=(IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID),
        pad_token_id=ENDOFTEXT_TOKEN_ID,
    )


def build_in_memory_safetensors_shard(
    tensors: Mapping[str, torch.Tensor],
    *,
    gap_between_tensors: int = 0,
) -> tuple[bytes, dict[str, Any], int]:
    """Serialize tensors into a valid safetensors binary blob with optional byte gaps."""
    dtype_names = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
    }
    header: dict[str, Any] = {}
    payload_parts: list[bytes] = []
    offset = 0
    for idx, (name, tensor) in enumerate(tensors.items()):
        if idx > 0 and gap_between_tensors > 0:
            payload_parts.append(b"\x00" * gap_between_tensors)
            offset += gap_between_tensors
        raw = bytes(tensor.contiguous().untyped_storage())
        header[name] = {
            "dtype": dtype_names[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload_parts.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (-len(header_bytes)) % 8
    header_bytes = header_bytes + (b" " * pad_len)
    shard_blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_parts)
    return shard_blob, header, len(header_bytes)


def make_mock_hf_http_get(
    shard_blobs: Mapping[str, bytes],
    weight_map: Mapping[str, str],
) -> tuple[Callable[[str, tuple[int, int] | None], bytes], list[tuple[str, tuple[int, int] | None]]]:
    """Return an opaque-box mock `http_get` callback and call-log for HTTP 206 Range testing."""
    calls: list[tuple[str, tuple[int, int] | None]] = []
    index_bytes = json.dumps({"weight_map": dict(weight_map)}).encode("utf-8")

    def _http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        calls.append((url, byte_range))
        if url.endswith("model.safetensors.index.json"):
            return index_bytes
        if byte_range is None:
            raise AssertionError(f"Unexpected non-Range GET for shard {url}")
        shard_name = url.rsplit("/", 1)[-1]
        blob = shard_blobs[shard_name]
        lo, hi = byte_range
        return blob[lo : hi + 1]

    return _http_get, calls


@pytest.fixture
def tiny_full_cfg() -> Qwen38FullConfig:
    """Deterministic 4-layer LLLA test configuration."""
    return make_test_full_config()


@pytest.fixture
def tiny_model_weights(tiny_full_cfg: Qwen38FullConfig) -> Qwen38ModelWeights:
    """Deterministic synthetic BF16 weights matching `tiny_full_cfg`."""
    return make_synthetic_model_weights(tiny_full_cfg, seed=20261205)


@pytest.fixture
def synthetic_tokenizer() -> Qwen38Tokenizer:
    """Deterministic byte-level Qwen38Tokenizer fixture."""
    return build_synthetic_tokenizer()


@pytest.fixture(scope="session")
def full_64l_e2e_session() -> Iterator[dict[str, Any]]:
    """Session-scoped resident 64-layer Qwen3.8-27B NPU runner (single 50 GiB load, <12 GiB Host RAM)."""
    from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG

    runner_cls = require_p2_symbol("ail.backends.pypto.qwen3_8_runner", "PyPTOQwen38Runner")
    weights_dir = resolve_full_weights_dir(required=True)
    tok_files = resolve_tokenizer_files(required=True)
    assert weights_dir is not None and tok_files is not None

    resolved_device = int(os.environ.get("AIL_LOGICAL_DEVICE_ID", "0"))
    target = BackendTarget(
        backend_type="ascend950",
        execution_mode="onboard",
        runtime_kind="tensormap_and_ringbuffer",
        device_id=resolved_device,
    )
    backend = resolve_p2_npu_backend(target)
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = runner_cls(backend, cfg, max_seq=DEFAULT_P2_MAX_SEQ)
    tokenizer = Qwen38Tokenizer.from_files(*tok_files)
    try:
        runner.prepare()
        runner.load_weights(weights_dir)
        release_host_memory()
        rss_b, hwm_b = read_proc_mem_status_bytes()
        assert max(rss_b, hwm_b) < HOST_PEAK_RSS_LIMIT_BYTES, (
            f"Host memory after 64L NPU weight load exceeded 12 GiB: "
            f"VmRSS={rss_b / (1024**3):.2f} GiB, VmHWM={hwm_b / (1024**3):.2f} GiB"
        )
        yield {
            "cfg": cfg,
            "weights_dir": weights_dir,
            "backend": backend,
            "runner": runner,
            "tokenizer": tokenizer,
            "host_rss_after_load_bytes": rss_b,
            "host_hwm_after_load_bytes": hwm_b,
        }
    finally:
        _BACKEND_PROGRAM_TRACKERS.pop(id(backend), None)
        try:
            runner.close()
        except Exception:
            pass
        try:
            backend.close()
        except Exception:
            pass
        release_host_memory()
