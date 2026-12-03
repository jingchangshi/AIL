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

from ail.contracts import BackendTarget, DeviceBackend, ExecutionResult
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    P2NumericalThresholds,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import eval_logits_metrics, eval_tensor_metrics
from ail.models.qwen3_8_gdn.full_weights import (
    Qwen38ModelWeights,
    make_synthetic_model_weights,
)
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

_BYTE_TO_UNI = bytes_to_unicode()


def pytest_configure(config: pytest.Config) -> None:
    """Register P2-specific tier, milestone, and weight-gate markers under --strict-markers."""
    for spec in (
        "p2_e2e_tier1: P2 E2E Tier 1 feature coverage tests",
        "p2_e2e_tier2: P2 E2E Tier 2 boundary and negative tests",
        "p2_e2e_tier3: P2 E2E Tier 3 cross-feature combination tests",
        "p2_e2e_tier4: P2 E2E Tier 4 real-world application scenario tests",
        "p2_m1: Requires Milestone M1 (PyPTOAttnBlock / PyPTOAttnRunner)",
        "p2_m2: Requires Milestone M2 (PyPTOMlpNormRunner / PyPTOTokenIO)",
        "p2_m3: Requires Milestone M3 (PyPTOGdnSharedExecutor / PyPTODecoderLayerRunner / StreamingCheckpointLoader)",
        "p2_m4: Requires Milestone M4 (PyPTOQwen38Runner)",
        "requires_p2_weights: Requires P2.0 Gate-1 downloaded weights",
        "requires_full_weights: Requires P2.1 Gate-2 full 64-layer weights and tokenizer.json",
    ):
        config.addinivalue_line("markers", spec)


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
        backend = mod.PyPTOBackend(target)
    else:
        pytest.fail("ail.backends.pypto must export PyPTOBackend or create_backend", pytrace=False)

    assert isinstance(backend, DeviceBackend)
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
        "l0_l3_llla.pt",
        "layer0_norms.pt",
        "norms_layer0.pt",
        "model.safetensors.index.json",
    )
    for wdir in _candidate_weight_dirs(("AIL_P2_WEIGHTS_DIR", "AIL_FULL_WEIGHTS_DIR", "AIL_WEIGHTS_DIR")):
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
    for wdir in _candidate_weight_dirs(("AIL_FULL_WEIGHTS_DIR", "AIL_P2_WEIGHTS_DIR", "AIL_WEIGHTS_DIR")):
        if not wdir.is_dir():
            continue
        has_index = (wdir / "model.safetensors.index.json").is_file()
        has_shards = any(wdir.glob("*.safetensors"))
        has_manifest = (wdir / "full_model.manifest.json").is_file()
        if (has_index and has_shards) or has_manifest:
            return wdir
    _missing_asset(
        "P2.1 Gate-2 full 64-layer weights directory not present (awaiting human weight approval).",
        required=required,
    )
    return None


def resolve_tokenizer_files(*, required: bool = True) -> tuple[Path, Path | None] | None:
    """Locate `tokenizer.json` and optional `tokenizer_config.json`."""
    for wdir in _candidate_weight_dirs(
        ("AIL_TOKENIZER_DIR", "AIL_FULL_WEIGHTS_DIR", "AIL_P2_WEIGHTS_DIR", "AIL_WEIGHTS_DIR")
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
    """Locate optional Survey 2 reference spec directory without personal home literals."""
    env_dir = os.environ.get("AIL_P2_SURVEY_2_DIR", "").strip()
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(
        Path.home()
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / "58200787-a31a-458c-ad5e-a93f88c5ed22"
        / "scratch"
        / ".agents"
        / "teamwork"
        / "teamwork_spec_miner_survey_2"
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def to_torch_tensor(value: Any) -> torch.Tensor:
    """Convert HostArray / ExecutionResult into CPU torch.Tensor."""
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

    metrics = eval_tensor_metrics(
        act_t,
        golden,
        rtol=t.rtol,
        atol=t.atol,
        max_rel_l2=max_rel_l2,
        min_cos_sim=min_cos,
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
