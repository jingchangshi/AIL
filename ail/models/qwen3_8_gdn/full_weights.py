"""Full-model weight specs, synthetic fixtures, HTTP 206 Range planner, and P2 download budgets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import struct
from typing import Any
import urllib.request

import torch

from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.weights import (
    QWEN3_8_27B_BF16_REPO,
    QWEN3_8_27B_BF16_REVISION,
    GdnLayerWeights,
    expected_gdn_weight_specs,
    make_synthetic_gdn_weights,
)

FULL_MODEL_TEXT_TENSOR_COUNT = 851
SPLIT_SHARD_LAYERS: tuple[int, ...] = (4, 15, 21, 29, 37, 45, 53, 61)
VALID_WEIGHT_GROUPS: tuple[str, ...] = (
    "linear_attn",
    "self_attn",
    "mlp",
    "norms",
    "embed_tokens",
    "lm_head",
    "final_norm",
    "full_layer",
    "text_only",
)

_FETCH_GAP_BYTES = 1 << 20
_SAFETENSOR_DTYPES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}
_TORCH_DTYPE_BYTES: dict[torch.dtype, int] = {
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.float32: 4,
}


@dataclass(frozen=True)
class WeightTensorSpec:
    """Expected contract for one model weight tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype = torch.bfloat16

    @property
    def numel(self) -> int:
        out = 1
        for dim in self.shape:
            out *= dim
        return out

    @property
    def expected_bytes(self) -> int:
        return self.numel * _TORCH_DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class FullAttnLayerWeights:
    """Validated BF16 weights for one Qwen3.8 Gated Full Attention mixer."""

    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    o_proj: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            "q_proj.weight": self.q_proj,
            "k_proj.weight": self.k_proj,
            "v_proj.weight": self.v_proj,
            "o_proj.weight": self.o_proj,
            "q_norm.weight": self.q_norm,
            "k_norm.weight": self.k_norm,
        }


@dataclass(frozen=True)
class MlpLayerWeights:
    """Validated BF16 weights for one Qwen3.8 SwiGLU MLP block."""

    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            "gate_proj.weight": self.gate_proj,
            "up_proj.weight": self.up_proj,
            "down_proj.weight": self.down_proj,
        }


@dataclass(frozen=True)
class DecoderLayerNormWeights:
    """Zero-centered RMSNorm weights for one decoder layer."""

    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor


@dataclass(frozen=True)
class GdnDecoderLayerWeights:
    """Complete weights for a GDN (`linear_attention`) decoder layer."""

    norms: DecoderLayerNormWeights
    linear_attn: GdnLayerWeights
    mlp: MlpLayerWeights


@dataclass(frozen=True)
class AttnDecoderLayerWeights:
    """Complete weights for a Full Attention (`full_attention`) decoder layer."""

    norms: DecoderLayerNormWeights
    self_attn: FullAttnLayerWeights
    mlp: MlpLayerWeights


@dataclass(frozen=True)
class Qwen38ModelWeights:
    """Complete text-only weights for Qwen3.8-27B (or reduced LLLA test stack)."""

    embed_tokens: torch.Tensor
    layers: tuple[GdnDecoderLayerWeights | AttnDecoderLayerWeights, ...]
    norm: torch.Tensor
    lm_head: torch.Tensor


@dataclass(frozen=True)
class WeightRangePlan:
    """Remote HTTP 206 Range inspection summary before fetching payload bytes."""

    repo: str
    revision: str
    group: str
    layer: int | None
    shards: tuple[str, ...]
    tensor_names: tuple[str, ...]
    tensor_specs: tuple[WeightTensorSpec, ...]
    total_tensor_bytes: int
    total_range_bytes: int
    range_count: int
    shard_runs: dict[str, tuple[int, list[tuple[int, int]], dict[str, dict[str, Any]]]]


def _is_text_key(name: str) -> bool:
    return name.startswith("model.language_model.") or name == "lm_head.weight"


def _select_group_keys(
    all_keys: list[str] | tuple[str, ...],
    *,
    group: str,
    layer: int | None = None,
    cached_keys: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    if group not in VALID_WEIGHT_GROUPS:
        raise ValueError(f"group must be one of {VALID_WEIGHT_GROUPS}, got {group!r}")
    layer_groups = {"linear_attn", "self_attn", "mlp", "norms", "full_layer"}
    if group in layer_groups:
        if layer is None or isinstance(layer, bool) or layer < 0:
            raise ValueError(f"group={group!r} requires non-negative int layer, got {layer!r}")
        prefix = f"model.language_model.layers.{layer}."
        if group == "linear_attn":
            matched = [k for k in all_keys if k.startswith(prefix + "linear_attn.")]
        elif group == "self_attn":
            matched = [k for k in all_keys if k.startswith(prefix + "self_attn.")]
        elif group == "mlp":
            matched = [k for k in all_keys if k.startswith(prefix + "mlp.")]
        elif group == "norms":
            matched = [
                k
                for k in all_keys
                if k in (prefix + "input_layernorm.weight", prefix + "post_attention_layernorm.weight")
            ]
        else:  # full_layer
            matched = [k for k in all_keys if k.startswith(prefix)]
    elif group == "embed_tokens":
        matched = [k for k in all_keys if k == "model.language_model.embed_tokens.weight"]
    elif group == "lm_head":
        matched = [k for k in all_keys if k == "lm_head.weight"]
    elif group == "final_norm":
        matched = [k for k in all_keys if k == "model.language_model.norm.weight"]
    else:  # text_only
        matched = [k for k in all_keys if _is_text_key(k)]

    selected = sorted(k for k in matched if k not in cached_keys)
    return selected


def expected_group_tensor_specs(
    cfg: Qwen38FullConfig,
    group: str,
    *,
    layer: int | None = None,
) -> tuple[WeightTensorSpec, ...]:
    """Return expected tensor names, shapes, and dtypes for a weight group."""
    if group not in VALID_WEIGHT_GROUPS:
        raise ValueError(f"group must be one of {VALID_WEIGHT_GROUPS}, got {group!r}")

    def _norms_specs(idx: int) -> tuple[WeightTensorSpec, ...]:
        p = f"model.language_model.layers.{idx}."
        return (
            WeightTensorSpec(p + "input_layernorm.weight", (cfg.hidden_size,)),
            WeightTensorSpec(p + "post_attention_layernorm.weight", (cfg.hidden_size,)),
        )

    def _mlp_specs(idx: int) -> tuple[WeightTensorSpec, ...]:
        p = f"model.language_model.layers.{idx}.mlp."
        return (
            WeightTensorSpec(p + "down_proj.weight", (cfg.hidden_size, cfg.intermediate_size)),
            WeightTensorSpec(p + "gate_proj.weight", (cfg.intermediate_size, cfg.hidden_size)),
            WeightTensorSpec(p + "up_proj.weight", (cfg.intermediate_size, cfg.hidden_size)),
        )

    def _gdn_specs(idx: int) -> tuple[WeightTensorSpec, ...]:
        p = f"model.language_model.layers.{idx}.linear_attn."
        return tuple(
            WeightTensorSpec(p + s.name, s.shape, torch.bfloat16)
            for s in expected_gdn_weight_specs(cfg.gdn_config)
        )

    def _attn_specs(idx: int) -> tuple[WeightTensorSpec, ...]:
        p = f"model.language_model.layers.{idx}.self_attn."
        return (
            WeightTensorSpec(p + "k_norm.weight", (cfg.head_dim,)),
            WeightTensorSpec(p + "k_proj.weight", (cfg.kv_width, cfg.hidden_size)),
            WeightTensorSpec(p + "o_proj.weight", (cfg.hidden_size, cfg.q_width)),
            WeightTensorSpec(p + "q_norm.weight", (cfg.head_dim,)),
            WeightTensorSpec(p + "q_proj.weight", (cfg.q_gate_width, cfg.hidden_size)),
            WeightTensorSpec(p + "v_proj.weight", (cfg.kv_width, cfg.hidden_size)),
        )

    specs: list[WeightTensorSpec] = []
    if group in ("linear_attn", "self_attn", "mlp", "norms", "full_layer"):
        if layer is None or isinstance(layer, bool) or not (0 <= layer < cfg.num_hidden_layers):
            raise ValueError(f"layer must be in [0, {cfg.num_hidden_layers}), got {layer!r}")
        ltype = cfg.layer_types[layer]
        if group == "linear_attn":
            if ltype != "linear_attention":
                raise ValueError(f"Layer {layer} is {ltype!r}, not 'linear_attention'")
            specs.extend(_gdn_specs(layer))
        elif group == "self_attn":
            if ltype != "full_attention":
                raise ValueError(f"Layer {layer} is {ltype!r}, not 'full_attention'")
            specs.extend(_attn_specs(layer))
        elif group == "mlp":
            specs.extend(_mlp_specs(layer))
        elif group == "norms":
            specs.extend(_norms_specs(layer))
        else:  # full_layer
            specs.extend(_norms_specs(layer))
            if ltype == "linear_attention":
                specs.extend(_gdn_specs(layer))
            else:
                specs.extend(_attn_specs(layer))
            specs.extend(_mlp_specs(layer))
    elif group == "embed_tokens":
        specs.append(WeightTensorSpec("model.language_model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size)))
    elif group == "final_norm":
        specs.append(WeightTensorSpec("model.language_model.norm.weight", (cfg.hidden_size,)))
    elif group == "lm_head":
        specs.append(WeightTensorSpec("lm_head.weight", (cfg.vocab_size, cfg.hidden_size)))
    else:  # text_only
        specs.append(WeightTensorSpec("model.language_model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size)))
        for idx, ltype in enumerate(cfg.layer_types):
            specs.extend(_norms_specs(idx))
            if ltype == "linear_attention":
                specs.extend(_gdn_specs(idx))
            else:
                specs.extend(_attn_specs(idx))
            specs.extend(_mlp_specs(idx))
        specs.append(WeightTensorSpec("model.language_model.norm.weight", (cfg.hidden_size,)))
        if not cfg.tie_word_embeddings:
            specs.append(WeightTensorSpec("lm_head.weight", (cfg.vocab_size, cfg.hidden_size)))
    return tuple(sorted(specs, key=lambda s: s.name))


def make_synthetic_full_attn_weights(
    cfg: Qwen38FullConfig,
    *,
    seed: int = 20261203,
    dtype: torch.dtype = torch.bfloat16,
) -> FullAttnLayerWeights:
    """Generate deterministic BF16 Full Attention weights matching Qwen3.8 specs."""
    if dtype != torch.bfloat16:
        raise ValueError(f"P2 mainline requires torch.bfloat16, got {dtype!r}")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _randn(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    return FullAttnLayerWeights(
        q_proj=_randn((cfg.q_gate_width, cfg.hidden_size), (cfg.hidden_size ** -0.5) * 0.5),
        k_proj=_randn((cfg.kv_width, cfg.hidden_size), (cfg.hidden_size ** -0.5) * 0.5),
        v_proj=_randn((cfg.kv_width, cfg.hidden_size), (cfg.hidden_size ** -0.5) * 0.5),
        o_proj=_randn((cfg.hidden_size, cfg.q_width), (cfg.q_width ** -0.5) * 0.5),
        q_norm=_randn((cfg.head_dim,), 0.05),  # zero-centered (1.0 + weight)
        k_norm=_randn((cfg.head_dim,), 0.05),
    )


def make_synthetic_mlp_weights(
    cfg: Qwen38FullConfig,
    *,
    seed: int = 20261204,
    dtype: torch.dtype = torch.bfloat16,
) -> MlpLayerWeights:
    """Generate deterministic BF16 SwiGLU MLP weights matching Qwen3.8 specs."""
    if dtype != torch.bfloat16:
        raise ValueError(f"P2 mainline requires torch.bfloat16, got {dtype!r}")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _randn(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    return MlpLayerWeights(
        gate_proj=_randn((cfg.intermediate_size, cfg.hidden_size), (cfg.hidden_size ** -0.5) * 0.5),
        up_proj=_randn((cfg.intermediate_size, cfg.hidden_size), (cfg.hidden_size ** -0.5) * 0.5),
        down_proj=_randn((cfg.hidden_size, cfg.intermediate_size), (cfg.intermediate_size ** -0.5) * 0.5),
    )


def make_synthetic_model_weights(
    cfg: Qwen38FullConfig,
    *,
    seed: int = 20261205,
    dtype: torch.dtype = torch.bfloat16,
) -> Qwen38ModelWeights:
    """Generate deterministic synthetic BF16 weights for all layers of `cfg`."""
    if dtype != torch.bfloat16:
        raise ValueError(f"P2 mainline requires torch.bfloat16, got {dtype!r}")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _randn(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    embed = _randn((cfg.vocab_size, cfg.hidden_size), 0.02)
    layers: list[GdnDecoderLayerWeights | AttnDecoderLayerWeights] = []
    for idx, ltype in enumerate(cfg.layer_types):
        norms = DecoderLayerNormWeights(
            input_layernorm=_randn((cfg.hidden_size,), 0.05),
            post_attention_layernorm=_randn((cfg.hidden_size,), 0.05),
        )
        mlp = make_synthetic_mlp_weights(cfg, seed=seed + 1000 + idx * 17, dtype=dtype)
        if ltype == "linear_attention":
            gdn = make_synthetic_gdn_weights(cfg.gdn_config, seed=seed + 2000 + idx * 19, dtype=dtype)
            layers.append(GdnDecoderLayerWeights(norms=norms, linear_attn=gdn, mlp=mlp))
        else:
            attn = make_synthetic_full_attn_weights(cfg, seed=seed + 3000 + idx * 23, dtype=dtype)
            layers.append(AttnDecoderLayerWeights(norms=norms, self_attn=attn, mlp=mlp))
    final_norm = _randn((cfg.hidden_size,), 0.05)
    lm_head = embed if cfg.tie_word_embeddings else _randn((cfg.vocab_size, cfg.hidden_size), 0.02)
    return Qwen38ModelWeights(
        embed_tokens=embed,
        layers=tuple(layers),
        norm=final_norm,
        lm_head=lm_head,
    )


def _default_http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers: dict[str, str] = {}
    if byte_range is not None:
        lo, hi = int(byte_range[0]), int(byte_range[1])
        if lo < 0 or hi < lo:
            raise ValueError(f"Invalid HTTP byte range {byte_range!r} for {url}")
        headers["Range"] = f"bytes={lo}-{hi}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        if byte_range is not None:
            if response.status != 206:
                raise RuntimeError(
                    f"HTTP Range request not honoured (status={response.status}) for {url}; "
                    "refusing full shard download"
                )
            content_range = (response.headers.get("Content-Range") or "").strip()
            expected_prefix = f"bytes {byte_range[0]}-{byte_range[1]}/"
            if not content_range.startswith(expected_prefix):
                raise RuntimeError(
                    f"HTTP 206 Content-Range mismatch for {url}: got {content_range!r}, "
                    f"expected prefix {expected_prefix!r}"
                )
            suffix = content_range[len(expected_prefix) :]
            if suffix != "*" and (not suffix.isdigit() or int(suffix) <= byte_range[1]):
                raise RuntimeError(
                    f"HTTP 206 Content-Range total size invalid for {url}: {content_range!r}"
                )
        payload = response.read()
        if byte_range is not None:
            expected_len = byte_range[1] - byte_range[0] + 1
            if len(payload) != expected_len:
                raise RuntimeError(
                    f"HTTP 206 payload length mismatch for {url}: got {len(payload)} bytes != "
                    f"expected {expected_len} bytes"
                )
        return payload


def plan_range_from_headers(
    *,
    weight_map: Mapping[str, str],
    shard_headers: Mapping[str, Mapping[str, Any]],
    shard_header_lens: Mapping[str, int] | None = None,
    group: str,
    layer: int | None = None,
    repo: str = QWEN3_8_27B_BF16_REPO,
    revision: str = QWEN3_8_27B_BF16_REVISION,
    cached_keys: set[str] | frozenset[str] = frozenset(),
    max_bytes: int | None = None,
    gap_bytes: int = _FETCH_GAP_BYTES,
) -> WeightRangePlan:
    """Build a coalesced HTTP 206 Range plan from parsed safetensors index & headers."""
    selected = _select_group_keys(
        list(weight_map.keys()),
        group=group,
        layer=layer,
        cached_keys=cached_keys,
    )
    if not selected:
        raise RuntimeError(
            f"No tensors selected for group={group!r}, layer={layer!r} in {repo}@{revision}"
        )

    by_shard: dict[str, list[str]] = {}
    for key in selected:
        by_shard.setdefault(weight_map[key], []).append(key)

    shards = tuple(sorted(by_shard))
    specs: list[WeightTensorSpec] = []
    shard_runs: dict[str, tuple[int, list[tuple[int, int]], dict[str, dict[str, Any]]]] = {}
    total_tensor_bytes = 0
    total_range_bytes = 0
    range_count = 0

    for shard in shards:
        header = dict(shard_headers[shard])
        header.pop("__metadata__", None)
        header_len = int(shard_header_lens[shard]) if shard_header_lens is not None else 0
        entries: dict[str, dict[str, Any]] = {}
        for key in by_shard[shard]:
            if key not in header:
                raise RuntimeError(f"Tensor {key!r} missing from header of shard {shard!r}")
            entries[key] = header[key]
        ordered = sorted(entries.items(), key=lambda kv: kv[1]["data_offsets"][0])
        runs: list[list[int]] = []
        for full_name, info in ordered:
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            nbytes = end - start
            total_tensor_bytes += nbytes
            dtype = _SAFETENSOR_DTYPES[info["dtype"]]
            spec = WeightTensorSpec(full_name, tuple(int(d) for d in info["shape"]), dtype)
            if spec.expected_bytes != nbytes:
                raise RuntimeError(
                    f"Tensor {full_name!r} offset span {nbytes} != expected {spec.expected_bytes}"
                )
            specs.append(spec)
            if runs and start - runs[-1][1] <= gap_bytes:
                runs[-1][1] = max(runs[-1][1], end)
            else:
                runs.append([start, end])
        total_range_bytes += sum(hi - lo for lo, hi in runs)
        range_count += len(runs)
        shard_runs[shard] = (header_len, [(lo, hi) for lo, hi in runs], entries)

    if max_bytes is not None and total_range_bytes > max_bytes:
        raise RuntimeError(
            f"Planned HTTP Range download {total_range_bytes} bytes exceeds approved limit "
            f"{max_bytes} bytes; stopping"
        )

    return WeightRangePlan(
        repo=repo,
        revision=revision,
        group=group,
        layer=layer,
        shards=shards,
        tensor_names=tuple(sorted(selected)),
        tensor_specs=tuple(sorted(specs, key=lambda s: s.name)),
        total_tensor_bytes=total_tensor_bytes,
        total_range_bytes=total_range_bytes,
        range_count=range_count,
        shard_runs=shard_runs,
    )


def inspect_hf_group_range_plan(
    *,
    group: str,
    layer: int | None = None,
    repo: str = QWEN3_8_27B_BF16_REPO,
    revision: str = QWEN3_8_27B_BF16_REVISION,
    max_bytes: int | None = None,
    cached_keys: set[str] | frozenset[str] = frozenset(),
    http_get: Callable[[str, tuple[int, int] | None], bytes] = _default_http_get,
) -> WeightRangePlan:
    """Inspect remote index & safetensors headers via HTTP 206 Range before payload download."""
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    index = json.loads(http_get(base + "model.safetensors.index.json", None))["weight_map"]
    selected = _select_group_keys(
        list(index.keys()),
        group=group,
        layer=layer,
        cached_keys=cached_keys,
    )
    if not selected:
        raise RuntimeError(
            f"No tensors found for group={group!r}, layer={layer!r} in {repo}@{revision}"
        )

    shards = sorted({index[k] for k in selected})
    shard_headers: dict[str, dict[str, Any]] = {}
    shard_header_lens: dict[str, int] = {}
    for shard in shards:
        raw_len = http_get(base + shard, (0, 7))
        if len(raw_len) != 8:
            raise RuntimeError(f"Expected 8-byte header length for {shard}, got {len(raw_len)} bytes")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0:
            raise ValueError(f"Invalid safetensors header_len={header_len} for {shard}")
        raw_header = fh_bytes = http_get(base + shard, (8, 8 + header_len - 1))
        if len(raw_header) != header_len:
            raise RuntimeError(
                f"Expected {header_len}-byte header for {shard}, got {len(raw_header)} bytes"
            )
        shard_header_lens[shard] = header_len
        shard_headers[shard] = json.loads(raw_header)

    return plan_range_from_headers(
        weight_map=index,
        shard_headers=shard_headers,
        shard_header_lens=shard_header_lens,
        group=group,
        layer=layer,
        repo=repo,
        revision=revision,
        cached_keys=cached_keys,
        max_bytes=max_bytes,
    )


def check_disk_space_preflight(
    target_path: str | Path,
    required_bytes: int,
    *,
    min_free_margin_bytes: int = 1 << 30,
) -> dict[str, int]:
    """Verify sufficient filesystem free space before downloading weights."""
    if required_bytes < 0:
        raise ValueError(f"required_bytes must be >= 0, got {required_bytes}")
    path = Path(target_path)
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    needed = required_bytes + min_free_margin_bytes
    if usage.free < needed:
        raise RuntimeError(
            f"Insufficient disk space at {probe}: free={usage.free} bytes < "
            f"required ({required_bytes}) + safety margin ({min_free_margin_bytes}) = {needed} bytes"
        )
    return {
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "required_bytes": int(required_bytes),
        "min_free_margin_bytes": int(min_free_margin_bytes),
    }


def fetch_hf_group_range_slice(
    out_path: str | Path,
    *,
    group: str,
    layer: int | None = None,
    repo: str = QWEN3_8_27B_BF16_REPO,
    revision: str = QWEN3_8_27B_BF16_REVISION,
    max_bytes: int | None = None,
    cached_keys: set[str] | frozenset[str] = frozenset(),
    http_get: Callable[[str, tuple[int, int] | None], bytes] = _default_http_get,
    manifest_path: str | Path | None = None,
    min_free_margin_bytes: int = 1 << 30,
    strip_prefix: str | None = None,
) -> dict[str, Any]:
    """Fetch a bounded tensor group exclusively via HTTP 206 Range and write `.pt` + manifest."""
    plan = inspect_hf_group_range_plan(
        group=group,
        layer=layer,
        repo=repo,
        revision=revision,
        max_bytes=max_bytes,
        cached_keys=cached_keys,
        http_get=http_get,
    )
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    disk_info = check_disk_space_preflight(
        out_file.parent,
        plan.total_range_bytes,
        min_free_margin_bytes=min_free_margin_bytes,
    )

    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    raw_tensors: dict[str, torch.Tensor] = {}
    for shard in plan.shards:
        header_len, runs, entries = plan.shard_runs[shard]
        data_start = 8 + header_len
        blobs: list[bytes] = []
        for lo, hi in runs:
            expected_len = hi - lo
            blob = http_get(base + shard, (data_start + lo, data_start + hi - 1))
            if len(blob) != expected_len:
                raise RuntimeError(
                    f"HTTP 206 slice size mismatch on {shard} [{lo}, {hi}): "
                    f"got {len(blob)} bytes != expected {expected_len}"
                )
            blobs.append(blob)
        for full_name, info in entries.items():
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            run_idx = next(i for i, (lo, hi) in enumerate(runs) if lo <= start and end <= hi)
            lo, _ = runs[run_idx]
            raw = bytearray(blobs[run_idx][start - lo : end - lo])
            key_out = (
                full_name[len(strip_prefix) :]
                if strip_prefix and full_name.startswith(strip_prefix)
                else full_name
            )
            raw_tensors[key_out] = (
                torch.frombuffer(raw, dtype=_SAFETENSOR_DTYPES[info["dtype"]])
                .reshape(info["shape"])
                .clone()
            )

    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
    try:
        torch.save(raw_tensors, tmp_file)
        tmp_file.replace(out_file)
        pt_sha256 = hashlib.sha256(out_file.read_bytes()).hexdigest()
    finally:
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass

    manifest: dict[str, Any] = {
        "repo": repo,
        "revision": revision,
        "group": group,
        "layer": layer,
        "shards": list(plan.shards),
        "rangeCount": plan.range_count,
        "totalTensorBytes": plan.total_tensor_bytes,
        "totalRangeBytes": plan.total_range_bytes,
        "diskPreflight": disk_info,
        "outputPath": str(out_file),
        "outputSha256": pt_sha256,
        "tensors": [
            {
                "name": spec.name,
                "shape": list(spec.shape),
                "dtype": str(spec.dtype),
                "bytes": spec.expected_bytes,
            }
            for spec in plan.tensor_specs
        ],
    }
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def compute_p2_weight_budgets(
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    *,
    cached_layer0_gdn: bool = True,
) -> dict[str, Any]:
    """Compute exact P2.0 and P2.1 BF16 weight byte budgets from the frozen model config."""
    text_specs = expected_group_tensor_specs(cfg, "text_only")
    total_text_bytes = sum(s.expected_bytes for s in text_specs)
    l0_gdn_specs = expected_group_tensor_specs(cfg, "linear_attn", layer=0)
    l0_gdn_bytes = sum(s.expected_bytes for s in l0_gdn_specs)

    l0_norms_bytes = sum(s.expected_bytes for s in expected_group_tensor_specs(cfg, "norms", layer=0))
    l0_mlp_bytes = sum(s.expected_bytes for s in expected_group_tensor_specs(cfg, "mlp", layer=0))
    l3_full_specs = expected_group_tensor_specs(cfg, "full_layer", layer=3)
    l3_full_bytes = sum(s.expected_bytes for s in l3_full_specs)

    option_a_bytes = l0_norms_bytes + l0_mlp_bytes + l3_full_bytes
    option_a_tensors = 2 + 3 + len(l3_full_specs)

    option_b_bytes = 0
    option_b_tensors = 0
    for idx in range(min(4, cfg.num_hidden_layers)):
        layer_specs = expected_group_tensor_specs(cfg, "full_layer", layer=idx)
        for s in layer_specs:
            if cached_layer0_gdn and idx == 0 and ".linear_attn." in s.name:
                continue
            option_b_bytes += s.expected_bytes
            option_b_tensors += 1

    cached_bytes = l0_gdn_bytes if cached_layer0_gdn else 0
    cached_tensors = len(l0_gdn_specs) if cached_layer0_gdn else 0
    p2_1_net_new_bytes = total_text_bytes - cached_bytes
    p2_1_net_new_tensors = len(text_specs) - cached_tensors

    embed_bytes = sum(s.expected_bytes for s in expected_group_tensor_specs(cfg, "embed_tokens"))
    lm_head_bytes = 0 if cfg.tie_word_embeddings else sum(
        s.expected_bytes for s in expected_group_tensor_specs(cfg, "lm_head")
    )
    final_norm_bytes = sum(s.expected_bytes for s in expected_group_tensor_specs(cfg, "final_norm"))
    attn_layer_bytes = sum(
        s.expected_bytes for s in expected_group_tensor_specs(cfg, "self_attn", layer=cfg.full_attention_layer_indices[0])
    )
    return {
        "repo": QWEN3_8_27B_BF16_REPO,
        "revision": QWEN3_8_27B_BF16_REVISION,
        "text_only_tensor_count": len(text_specs),
        "text_only_total_bytes": total_text_bytes,
        "text_only_total_gib": total_text_bytes / (1024 ** 3),
        "cached_layer0_gdn_tensors": cached_tensors,
        "cached_layer0_gdn_bytes": cached_bytes,
        "p2_1_net_new_tensors": p2_1_net_new_tensors,
        "p2_1_net_new_bytes": p2_1_net_new_bytes,
        "p2_1_net_new_gib": p2_1_net_new_bytes / (1024 ** 3),
        "p2_0_option_a_tensors": option_a_tensors,
        "p2_0_option_a_bytes": option_a_bytes,
        "p2_0_option_a_gib": option_a_bytes / (1024 ** 3),
        "p2_0_option_b_tensors": option_b_tensors,
        "p2_0_option_b_bytes": option_b_bytes,
        "p2_0_option_b_gib": option_b_bytes / (1024 ** 3),
        "split_shard_layers": SPLIT_SHARD_LAYERS,
        "breakdown_bytes": {
            "embed_tokens": embed_bytes,
            "lm_head": lm_head_bytes,
            "final_norm": final_norm_bytes,
            "gdn_mixers": l0_gdn_bytes * cfg.num_linear_layers,
            "self_attn_mixers": attn_layer_bytes * cfg.num_full_attention_layers,
            "mlp_layers": l0_mlp_bytes * cfg.num_hidden_layers,
            "layer_norms": l0_norms_bytes * cfg.num_hidden_layers,
        },
    }


__all__ = [
    "AttnDecoderLayerWeights",
    "DecoderLayerNormWeights",
    "FULL_MODEL_TEXT_TENSOR_COUNT",
    "FullAttnLayerWeights",
    "GdnDecoderLayerWeights",
    "MlpLayerWeights",
    "Qwen38ModelWeights",
    "SPLIT_SHARD_LAYERS",
    "VALID_WEIGHT_GROUPS",
    "WeightRangePlan",
    "WeightTensorSpec",
    "check_disk_space_preflight",
    "compute_p2_weight_budgets",
    "expected_group_tensor_specs",
    "fetch_hf_group_range_slice",
    "inspect_hf_group_range_plan",
    "make_synthetic_full_attn_weights",
    "make_synthetic_mlp_weights",
    "make_synthetic_model_weights",
    "plan_range_from_headers",
]
