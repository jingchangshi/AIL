"""Minimal BF16 single-layer weight loader and bounded HTTP Range slice fetcher."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Callable
import urllib.request

import torch

from ail.models.qwen3_8_gdn.config import Qwen38GdnConfig


QWEN3_8_27B_BF16_REPO = "Qwen/Qwen3.8-27B"
QWEN3_8_27B_BF16_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
DEFAULT_MAX_SLICE_BYTES = 260 * 1024 * 1024  # Hard cap covering 1 linear_attn BF16 layer (~221 MiB).
_FETCH_GAP_BYTES = 1 << 20
_SAFETENSOR_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


@dataclass(frozen=True)
class GdnWeightTensorSpec:
    """Expected contract for one GDN layer tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype = torch.bfloat16
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,)

    @property
    def numel(self) -> int:
        out = 1
        for dim in self.shape:
            out *= dim
        return out

    @property
    def bf16_bytes(self) -> int:
        return self.numel * 2


@dataclass(frozen=True)
class GdnLayerWeights:
    """Validated BF16 mainline weights for one Qwen3.8 GDN layer."""

    in_proj_qkv: torch.Tensor
    in_proj_z: torch.Tensor
    in_proj_a: torch.Tensor
    in_proj_b: torch.Tensor
    conv1d_weight: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    norm_weight: torch.Tensor
    out_proj: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            "in_proj_qkv.weight": self.in_proj_qkv,
            "in_proj_z.weight": self.in_proj_z,
            "in_proj_a.weight": self.in_proj_a,
            "in_proj_b.weight": self.in_proj_b,
            "conv1d.weight": self.conv1d_weight,
            "A_log": self.a_log,
            "dt_bias": self.dt_bias,
            "norm.weight": self.norm_weight,
            "out_proj.weight": self.out_proj,
        }


@dataclass(frozen=True)
class GdnWeightRangePlan:
    """Remote HTTP Range inspection summary before fetching bytes."""

    repo: str
    revision: str
    layer: int
    shards: tuple[str, ...]
    tensor_specs: tuple[GdnWeightTensorSpec, ...]
    total_tensor_bytes: int
    total_range_bytes: int
    range_count: int
    shard_runs: dict[str, tuple[int, list[tuple[int, int]], dict[str, dict[str, Any]]]]


def expected_gdn_weight_specs(cfg: Qwen38GdnConfig) -> tuple[GdnWeightTensorSpec, ...]:
    """Return the exact 9 weight tensor specs for one Qwen3.8 GDN block."""
    h = cfg.linear_num_value_heads
    d = cfg.linear_value_head_dim
    k_dim = cfg.linear_conv_kernel_dim
    hidden = cfg.hidden_size
    qkv = cfg.qkv_width
    val = cfg.value_width
    return (
        GdnWeightTensorSpec("A_log", (h,), torch.bfloat16, (torch.bfloat16, torch.float32)),
        GdnWeightTensorSpec("conv1d.weight", (qkv, 1, k_dim), torch.bfloat16, (torch.bfloat16, torch.float32)),
        GdnWeightTensorSpec("dt_bias", (h,), torch.bfloat16, (torch.bfloat16, torch.float32)),
        GdnWeightTensorSpec("in_proj_a.weight", (h, hidden), torch.bfloat16, (torch.bfloat16,)),
        GdnWeightTensorSpec("in_proj_b.weight", (h, hidden), torch.bfloat16, (torch.bfloat16,)),
        GdnWeightTensorSpec("in_proj_qkv.weight", (qkv, hidden), torch.bfloat16, (torch.bfloat16,)),
        GdnWeightTensorSpec("in_proj_z.weight", (val, hidden), torch.bfloat16, (torch.bfloat16,)),
        GdnWeightTensorSpec("norm.weight", (d,), torch.bfloat16, (torch.bfloat16, torch.float32)),
        GdnWeightTensorSpec("out_proj.weight", (hidden, val), torch.bfloat16, (torch.bfloat16,)),
    )


def validate_gdn_layer_weights(
    raw_tensors: dict[str, torch.Tensor],
    cfg: Qwen38GdnConfig,
    *,
    strict_bf16: bool = True,
) -> GdnLayerWeights:
    """Validate keys, shapes, and dtypes of a raw weight dict against `cfg`."""
    specs = {spec.name: spec for spec in expected_gdn_weight_specs(cfg)}
    stripped: dict[str, torch.Tensor] = {}
    for key, tensor in raw_tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Weight {key!r} must be a torch.Tensor, got {type(tensor).__name__}")
        short = key.split(".linear_attn.", 1)[-1] if ".linear_attn." in key else key
        stripped[short] = tensor

    missing = sorted(set(specs) - set(stripped))
    if missing:
        raise ValueError(f"Missing GDN weight tensor(s): {missing}")
    unexpected = sorted(set(stripped) - set(specs))
    if unexpected:
        raise ValueError(f"Unexpected GDN weight tensor(s): {unexpected}")

    for name, spec in specs.items():
        tensor = stripped[name]
        if tuple(tensor.shape) != spec.shape:
            raise ValueError(
                f"Weight {name!r} shape {tuple(tensor.shape)} != expected {spec.shape}"
            )
        allowed = (torch.bfloat16,) if strict_bf16 else spec.allowed_dtypes
        if tensor.dtype not in allowed:
            raise ValueError(
                f"Weight {name!r} dtype {tensor.dtype} not in allowed {allowed}"
            )

    return GdnLayerWeights(
        in_proj_qkv=stripped["in_proj_qkv.weight"],
        in_proj_z=stripped["in_proj_z.weight"],
        in_proj_a=stripped["in_proj_a.weight"],
        in_proj_b=stripped["in_proj_b.weight"],
        conv1d_weight=stripped["conv1d.weight"],
        a_log=stripped["A_log"],
        dt_bias=stripped["dt_bias"],
        norm_weight=stripped["norm.weight"],
        out_proj=stripped["out_proj.weight"],
    )


def load_gdn_layer_weights(
    path: str | Path,
    cfg: Qwen38GdnConfig,
    *,
    strict_bf16: bool = True,
) -> GdnLayerWeights:
    """Load and strictly validate one extracted BF16 GDN layer `.pt` slice."""
    loaded = torch.load(Path(path), map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: expected dict of weight tensors, got {type(loaded).__name__}")
    return validate_gdn_layer_weights(loaded, cfg, strict_bf16=strict_bf16)


def make_synthetic_gdn_weights(
    cfg: Qwen38GdnConfig,
    *,
    seed: int = 20261202,
    dtype: torch.dtype = torch.bfloat16,
) -> GdnLayerWeights:
    """Generate deterministic BF16 weights matching Qwen3.8 GDN contracts."""
    if dtype != torch.bfloat16:
        raise ValueError(f"P1 mainline synthetic weights require torch.bfloat16, got {dtype!r}")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn_scaled(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    h = cfg.linear_num_value_heads
    d = cfg.linear_value_head_dim
    hidden = cfg.hidden_size
    qkv = cfg.qkv_width
    val = cfg.value_width
    k_dim = cfg.linear_conv_kernel_dim
    # Keep A_log in moderate range [-1.0, 0.5] and dt_bias small so gates stay well-conditioned.
    raw = {
        "in_proj_qkv.weight": randn_scaled((qkv, hidden), (hidden ** -0.5) * 0.5),
        "in_proj_z.weight": randn_scaled((val, hidden), (hidden ** -0.5) * 0.5),
        "in_proj_a.weight": randn_scaled((h, hidden), (hidden ** -0.5) * 0.5),
        "in_proj_b.weight": randn_scaled((h, hidden), (hidden ** -0.5) * 0.5),
        "conv1d.weight": randn_scaled((qkv, 1, k_dim), 0.25),
        "A_log": (torch.rand((h,), generator=gen, dtype=torch.float32) * 1.5 - 1.0).to(torch.bfloat16),
        "dt_bias": (torch.rand((h,), generator=gen, dtype=torch.float32) * 0.4 - 0.2).to(torch.bfloat16),
        "norm.weight": (1.0 + torch.randn((d,), generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16),
        "out_proj.weight": randn_scaled((hidden, val), (val ** -0.5) * 0.5),
    }
    return validate_gdn_layer_weights(raw, cfg, strict_bf16=True)


def _default_http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        if byte_range is not None and response.status != 206:
            raise RuntimeError(
                f"HTTP Range request not honoured (status={response.status}) for {url}; "
                "refusing full shard download"
            )
        return response.read()


def inspect_hf_layer_range_plan(
    *,
    layer: int = 0,
    repo: str = QWEN3_8_27B_BF16_REPO,
    revision: str = QWEN3_8_27B_BF16_REVISION,
    max_bytes: int = DEFAULT_MAX_SLICE_BYTES,
    http_get: Callable[[str, tuple[int, int] | None], bytes] = _default_http_get,
) -> GdnWeightRangePlan:
    """Inspect remote safetensors headers and verify HTTP Range budget before fetching tensors."""
    if layer < 0:
        raise ValueError(f"layer must be >= 0, got {layer}")
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    prefix = f"model.language_model.layers.{layer}.linear_attn."
    index = json.loads(http_get(base + "model.safetensors.index.json", None))["weight_map"]
    names = sorted(name for name in index if name.startswith(prefix))
    if not names:
        raise RuntimeError(f"Layer {layer}: no linear_attn tensors found in {repo}@{revision}")

    shards = sorted({index[name] for name in names})
    specs: list[GdnWeightTensorSpec] = []
    shard_runs: dict[str, tuple[int, list[tuple[int, int]], dict[str, dict[str, Any]]]] = {}
    total_tensor_bytes = 0
    total_range_bytes = 0
    range_count = 0

    for shard in shards:
        header_len = struct.unpack("<Q", http_get(base + shard, (0, 7)))[0]
        header = json.loads(http_get(base + shard, (8, 8 + header_len - 1)))
        header.pop("__metadata__", None)
        entries = {
            name[len(prefix):]: info
            for name, info in header.items()
            if name.startswith(prefix)
        }
        ordered = sorted(entries.items(), key=lambda kv: kv[1]["data_offsets"][0])
        runs: list[list[int]] = []
        for short_name, info in ordered:
            start, end = info["data_offsets"]
            total_tensor_bytes += end - start
            dtype = _SAFETENSOR_DTYPES[info["dtype"]]
            specs.append(GdnWeightTensorSpec(short_name, tuple(info["shape"]), dtype, (dtype,)))
            if runs and start - runs[-1][1] <= _FETCH_GAP_BYTES:
                runs[-1][1] = max(runs[-1][1], end)
            else:
                runs.append([start, end])
        total_range_bytes += sum(hi - lo for lo, hi in runs)
        range_count += len(runs)
        shard_runs[shard] = (header_len, [(lo, hi) for lo, hi in runs], entries)

    if total_range_bytes > max_bytes:
        raise RuntimeError(
            f"Planned HTTP Range download {total_range_bytes} bytes exceeds approved limit {max_bytes} bytes; stopping"
        )

    return GdnWeightRangePlan(
        repo=repo,
        revision=revision,
        layer=layer,
        shards=tuple(shards),
        tensor_specs=tuple(sorted(specs, key=lambda s: s.name)),
        total_tensor_bytes=total_tensor_bytes,
        total_range_bytes=total_range_bytes,
        range_count=range_count,
        shard_runs=shard_runs,
    )


def fetch_hf_layer_range_slice(
    out_path: str | Path,
    cfg: Qwen38GdnConfig,
    *,
    layer: int = 0,
    repo: str = QWEN3_8_27B_BF16_REPO,
    revision: str = QWEN3_8_27B_BF16_REVISION,
    max_bytes: int = DEFAULT_MAX_SLICE_BYTES,
    http_get: Callable[[str, tuple[int, int] | None], bytes] = _default_http_get,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fetch one BF16 GDN layer exclusively via bounded HTTP 206 Range requests."""
    plan = inspect_hf_layer_range_plan(
        layer=layer,
        repo=repo,
        revision=revision,
        max_bytes=max_bytes,
        http_get=http_get,
    )
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    raw_tensors: dict[str, torch.Tensor] = {}
    for shard in plan.shards:
        header_len, runs, entries = plan.shard_runs[shard]
        data_start = 8 + header_len
        blobs = [http_get(base + shard, (data_start + lo, data_start + hi - 1)) for lo, hi in runs]
        for short_name, info in entries.items():
            start, end = info["data_offsets"]
            run_idx = next(i for i, (lo, hi) in enumerate(runs) if lo <= start and end <= hi)
            lo, _ = runs[run_idx]
            raw = bytearray(blobs[run_idx][start - lo : end - lo])
            raw_tensors[short_name] = (
                torch.frombuffer(raw, dtype=_SAFETENSOR_DTYPES[info["dtype"]])
                .reshape(info["shape"])
                .clone()
            )

    validate_gdn_layer_weights(raw_tensors, cfg, strict_bf16=True)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(raw_tensors, out_file)
    pt_sha256 = hashlib.sha256(out_file.read_bytes()).hexdigest()

    manifest: dict[str, Any] = {
        "repo": repo,
        "revision": revision,
        "layer": layer,
        "mixer": "linear_attn",
        "shards": list(plan.shards),
        "rangeCount": plan.range_count,
        "totalTensorBytes": plan.total_tensor_bytes,
        "totalRangeBytes": plan.total_range_bytes,
        "outputPath": str(out_file),
        "outputSha256": pt_sha256,
        "tensors": [
            {
                "name": spec.name,
                "shape": list(spec.shape),
                "dtype": str(spec.dtype),
                "bytes": spec.bf16_bytes,
            }
            for spec in plan.tensor_specs
        ],
    }
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
