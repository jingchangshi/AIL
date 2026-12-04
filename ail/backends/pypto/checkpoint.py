"""Checkpoint loading, manifest verification, and streaming safetensors loader for P2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import torch

from ail.backends.pypto.attn_runner import AttnWeightHandles, free_attn_weight_handles
from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.gdn_runner import ResidentGdnWeights
from ail.backends.pypto.mlp_norm import ResidentMlpWeights
from ail.contracts.backend import BufferHandle, BufferSpec
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_weights import (
    FULL_MODEL_TEXT_TENSOR_COUNT,
    AttnDecoderLayerWeights,
    DecoderLayerNormWeights,
    FullAttnLayerWeights,
    GdnDecoderLayerWeights,
    MlpLayerWeights,
    Qwen38ModelWeights,
    WeightTensorSpec,
    expected_group_tensor_specs,
)
from ail.models.qwen3_8_gdn.weights import (
    QWEN3_8_27B_BF16_REPO,
    QWEN3_8_27B_BF16_REVISION,
    GdnLayerWeights,
    validate_gdn_layer_weights,
)

_SAFETENSOR_TORCH_DTYPES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


@dataclass(frozen=True)
class ResidentDecoderNormWeights:
    """Device-resident BF16 norm weights for one decoder layer."""

    input_layernorm: BufferHandle
    post_attention_layernorm: BufferHandle

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (self.input_layernorm, self.post_attention_layernorm)


@dataclass(frozen=True)
class ResidentGdnLayerWeights:
    """Device-resident BF16 weights for one GDN decoder layer."""

    norms: ResidentDecoderNormWeights
    linear_attn: ResidentGdnWeights
    mlp: ResidentMlpWeights

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (
            *self.norms.all_handles(),
            *self.linear_attn.all_handles(),
            *self.mlp.all_handles(),
        )


@dataclass(frozen=True)
class ResidentAttnLayerWeights:
    """Device-resident BF16 weights for one Full Attention decoder layer."""

    norms: ResidentDecoderNormWeights
    self_attn: AttnWeightHandles
    mlp: ResidentMlpWeights

    def all_handles(self) -> tuple[BufferHandle, ...]:
        return (
            *self.norms.all_handles(),
            *self.self_attn.all_handles(),
            *self.mlp.all_handles(),
        )


@dataclass(frozen=True)
class ResidentModelWeights:
    """Device-resident BF16 weights for all text layers + token I/O."""

    embed_tokens: BufferHandle
    layers: tuple[ResidentGdnLayerWeights | ResidentAttnLayerWeights, ...]
    final_norm: BufferHandle
    lm_head: BufferHandle
    total_bytes: int
    tensor_count: int
    load_seconds: float

    def all_handles(self) -> tuple[BufferHandle, ...]:
        handles: list[BufferHandle] = [self.embed_tokens]
        for layer in self.layers:
            handles.extend(layer.all_handles())
        handles.append(self.final_norm)
        if self.lm_head is not self.embed_tokens:
            handles.append(self.lm_head)
        return tuple(handles)


@dataclass(frozen=True)
class SafetensorsTensorLocation:
    """Exact byte offset location of one tensor inside a safetensors shard."""

    name: str
    shard_path: Path
    header_len: int
    start: int
    end: int
    shape: tuple[int, ...]
    dtype_str: str

    @property
    def nbytes(self) -> int:
        return self.end - self.start


def _compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_text_tensor_key(name: str) -> bool:
    return name.startswith("model.language_model.") or name == "lm_head.weight"


def _parse_safetensors_header(shard_path: Path) -> tuple[int, dict[str, object]]:
    file_size = shard_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors shard too small ({file_size} B): {shard_path}")
    with shard_path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Failed reading 8-byte header length from {shard_path}")
        header_len = int(struct.unpack("<Q", raw_len)[0])
        if header_len <= 0 or 8 + header_len > file_size:
            raise ValueError(
                f"Invalid safetensors header_len={header_len} for {shard_path} (size={file_size})"
            )
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"Truncated safetensors header in {shard_path}")
    parsed = json.loads(raw_header.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in safetensors header of {shard_path}")
    return header_len, parsed


def _read_safetensors_tensor(loc: SafetensorsTensorLocation) -> torch.Tensor:
    torch_dtype = _SAFETENSOR_TORCH_DTYPES.get(loc.dtype_str)
    if torch_dtype is None:
        raise ValueError(f"Unsupported safetensors dtype {loc.dtype_str!r} for {loc.name!r}")
    if any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in loc.shape):
        raise ValueError(
            f"Invalid non-positive shape {loc.shape!r} for safetensors tensor {loc.name!r}"
        )
    elem_size = torch.empty((), dtype=torch_dtype).element_size()
    expected_nbytes = math.prod(loc.shape) * elem_size
    if loc.nbytes <= 0 or loc.nbytes != expected_nbytes:
        raise ValueError(
            f"Safetensors span {loc.nbytes} B != expected {expected_nbytes} B "
            f"for {loc.name!r} (shape={loc.shape}, dtype={loc.dtype_str!r})"
        )
    raw = bytearray(loc.nbytes)
    with loc.shard_path.open("rb") as fh:
        fh.seek(8 + loc.header_len + loc.start)
        read_bytes = fh.readinto(raw)
    if read_bytes != loc.nbytes:
        raise ValueError(
            f"Truncated tensor read for {loc.name!r} from {loc.shard_path}: "
            f"got {read_bytes} B != expected {loc.nbytes} B"
        )
    return torch.frombuffer(raw, dtype=torch_dtype).reshape(loc.shape)


def _alloc_bf16_weight(backend: PyPTOBackend, tensor: torch.Tensor, *, slot_id: int = 0) -> BufferHandle:
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"Expected torch.bfloat16 weight tensor, got {tensor.dtype}")
    host_tensor = tensor if tensor.is_contiguous() else tensor.contiguous()
    return backend.alloc_buffer(
        BufferSpec(tuple(int(d) for d in host_tensor.shape), "bf16", "weight"),
        slot_id=slot_id,
        init_data=host_tensor,
    )


def release_host_memory() -> None:
    """Reclaim Python references and release free glibc heap pages back to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def free_resident_layer_weights(
    backend: PyPTOBackend,
    layer_weights: ResidentGdnLayerWeights | ResidentAttnLayerWeights,
) -> None:
    """Free all device BufferHandles belonging to one resident decoder layer."""
    if isinstance(layer_weights, ResidentAttnLayerWeights):
        for handle in layer_weights.norms.all_handles():
            if handle.is_valid:
                backend.free_buffer(handle)
        free_attn_weight_handles(backend, layer_weights.self_attn)
        for handle in layer_weights.mlp.all_handles():
            if handle.is_valid:
                backend.free_buffer(handle)
        return
    for handle in layer_weights.all_handles():
        if handle.is_valid:
            backend.free_buffer(handle)


def free_resident_model_weights(
    backend: PyPTOBackend,
    model_weights: ResidentModelWeights,
) -> None:
    """Free all device BufferHandles belonging to a ResidentModelWeights bundle."""
    if model_weights.embed_tokens.is_valid:
        backend.free_buffer(model_weights.embed_tokens)
    for layer in model_weights.layers:
        free_resident_layer_weights(backend, layer)
    if model_weights.final_norm.is_valid:
        backend.free_buffer(model_weights.final_norm)
    if model_weights.lm_head is not model_weights.embed_tokens and model_weights.lm_head.is_valid:
        backend.free_buffer(model_weights.lm_head)


def load_cached_layer0_gdn_weights(
    pt_path: str | Path,
    manifest_path: str | Path | None = None,
    *,
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    verify_sha256: bool = True,
    expected_repo: str = QWEN3_8_27B_BF16_REPO,
    expected_revision: str | None = QWEN3_8_27B_BF16_REVISION,
) -> GdnLayerWeights:
    """Load and verify cached Layer 0 GDN BF16 weights against its manifest."""
    pt_file = Path(pt_path)
    if not pt_file.is_file():
        raise FileNotFoundError(f"Cached Layer 0 GDN checkpoint not found: {pt_file}")

    resolved_manifest: Path | None = None
    if manifest_path is not None:
        resolved_manifest = Path(manifest_path)
        if not resolved_manifest.is_file():
            raise FileNotFoundError(f"Layer 0 GDN manifest not found: {resolved_manifest}")
    else:
        cand_a = pt_file.with_suffix(".manifest.json")
        if cand_a.is_file():
            resolved_manifest = cand_a
        elif verify_sha256:
            raise FileNotFoundError(
                f"Manifest required for SHA-256 verification not found next to {pt_file}: {cand_a}"
            )

    if resolved_manifest is not None:
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"Expected JSON dict in {resolved_manifest}")
        if manifest.get("repo") != expected_repo:
            raise ValueError(
                f"Manifest repo mismatch: got {manifest.get('repo')!r}, expected {expected_repo!r}"
            )
        if expected_revision is not None and manifest.get("revision") != expected_revision:
            raise ValueError(
                f"Manifest revision mismatch: got {manifest.get('revision')!r}, "
                f"expected {expected_revision!r}"
            )
        if manifest.get("layer") != 0 or manifest.get("mixer") != "linear_attn":
            raise ValueError(
                f"Manifest must describe layer=0 mixer='linear_attn', got "
                f"layer={manifest.get('layer')!r}, mixer={manifest.get('mixer')!r}"
            )
        if verify_sha256:
            expected_sha = manifest.get("outputSha256")
            if not isinstance(expected_sha, str) or not expected_sha:
                raise ValueError(f"Manifest {resolved_manifest} missing outputSha256")
            actual_sha = _compute_file_sha256(pt_file)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {pt_file}: got {actual_sha}, expected {expected_sha}"
                )
        manifest_tensors = manifest.get("tensors")
        if not isinstance(manifest_tensors, list):
            raise ValueError(f"Manifest {resolved_manifest} missing 'tensors' list")
        expected_specs = {
            s.name.split(".linear_attn.", 1)[-1]: s
            for s in expected_group_tensor_specs(cfg, "linear_attn", layer=0)
        }
        seen_names: set[str] = set()
        total_manifest_bytes = 0
        for item in manifest_tensors:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid tensor entry in manifest: {item!r}")
            tname = str(item.get("name", ""))
            if tname in seen_names:
                raise ValueError(f"Duplicate tensor {tname!r} in Layer 0 manifest")
            seen_names.add(tname)
            spec = expected_specs.get(tname)
            if spec is None:
                raise ValueError(f"Unexpected tensor {tname!r} in Layer 0 manifest")
            if tuple(int(d) for d in item.get("shape", ())) != spec.shape:
                raise ValueError(
                    f"Manifest shape mismatch for {tname!r}: {item.get('shape')} != {list(spec.shape)}"
                )
            if str(item.get("dtype", "")) != str(spec.dtype):
                raise ValueError(
                    f"Manifest dtype mismatch for {tname!r}: {item.get('dtype')} != {spec.dtype}"
                )
            tbytes = int(item.get("bytes", -1))
            if tbytes != spec.expected_bytes:
                raise ValueError(
                    f"Manifest bytes mismatch for {tname!r}: {tbytes} != {spec.expected_bytes}"
                )
            total_manifest_bytes += tbytes
        if len(manifest_tensors) != len(expected_specs) or seen_names != set(expected_specs):
            raise ValueError(
                f"Manifest tensor inventory mismatch: count={len(manifest_tensors)}/{len(expected_specs)}, "
                f"missing={sorted(set(expected_specs) - seen_names)}"
            )
        if int(manifest.get("totalTensorBytes", -1)) != total_manifest_bytes:
            raise ValueError(
                f"Manifest totalTensorBytes mismatch: {manifest.get('totalTensorBytes')} != {total_manifest_bytes}"
            )

    loaded = torch.load(pt_file, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected dict in {pt_file}, got {type(loaded).__name__}")
    return validate_gdn_layer_weights(loaded, cfg.gdn_config, strict_bf16=True)


def _validate_and_build_norms(
    tensors: Mapping[str, torch.Tensor],
    layer_idx: int,
    cfg: Qwen38FullConfig,
) -> DecoderLayerNormWeights:
    prefix = f"model.language_model.layers.{layer_idx}."
    in_w = _pick_tensor(tensors, prefix + "input_layernorm.weight", "input_layernorm.weight")
    post_w = _pick_tensor(
        tensors, prefix + "post_attention_layernorm.weight", "post_attention_layernorm.weight"
    )
    for name, t in (("input_layernorm.weight", in_w), ("post_attention_layernorm.weight", post_w)):
        if tuple(t.shape) != (cfg.hidden_size,) or t.dtype != torch.bfloat16:
            raise ValueError(
                f"Layer {layer_idx} {name} invalid: shape={tuple(t.shape)} dtype={t.dtype}, "
                f"expected ({cfg.hidden_size},) torch.bfloat16"
            )
    return DecoderLayerNormWeights(input_layernorm=in_w, post_attention_layernorm=post_w)


def _validate_and_build_mlp(
    tensors: Mapping[str, torch.Tensor],
    layer_idx: int,
    cfg: Qwen38FullConfig,
) -> MlpLayerWeights:
    prefix = f"model.language_model.layers.{layer_idx}.mlp."
    gate = _pick_tensor(tensors, prefix + "gate_proj.weight", "gate_proj.weight", "mlp.gate_proj.weight")
    up = _pick_tensor(tensors, prefix + "up_proj.weight", "up_proj.weight", "mlp.up_proj.weight")
    down = _pick_tensor(tensors, prefix + "down_proj.weight", "down_proj.weight", "mlp.down_proj.weight")
    expected = {
        "gate_proj.weight": (gate, (cfg.intermediate_size, cfg.hidden_size)),
        "up_proj.weight": (up, (cfg.intermediate_size, cfg.hidden_size)),
        "down_proj.weight": (down, (cfg.hidden_size, cfg.intermediate_size)),
    }
    for name, (t, shape) in expected.items():
        if tuple(t.shape) != shape or t.dtype != torch.bfloat16:
            raise ValueError(
                f"Layer {layer_idx} mlp.{name} invalid: shape={tuple(t.shape)} dtype={t.dtype}, "
                f"expected {shape} torch.bfloat16"
            )
    return MlpLayerWeights(gate_proj=gate, up_proj=up, down_proj=down)


def _validate_and_build_full_attn(
    tensors: Mapping[str, torch.Tensor],
    layer_idx: int,
    cfg: Qwen38FullConfig,
) -> FullAttnLayerWeights:
    prefix = f"model.language_model.layers.{layer_idx}.self_attn."
    q_proj = _pick_tensor(tensors, prefix + "q_proj.weight", "q_proj.weight", "self_attn.q_proj.weight")
    k_proj = _pick_tensor(tensors, prefix + "k_proj.weight", "k_proj.weight", "self_attn.k_proj.weight")
    v_proj = _pick_tensor(tensors, prefix + "v_proj.weight", "v_proj.weight", "self_attn.v_proj.weight")
    o_proj = _pick_tensor(tensors, prefix + "o_proj.weight", "o_proj.weight", "self_attn.o_proj.weight")
    q_norm = _pick_tensor(tensors, prefix + "q_norm.weight", "q_norm.weight", "self_attn.q_norm.weight")
    k_norm = _pick_tensor(tensors, prefix + "k_norm.weight", "k_norm.weight", "self_attn.k_norm.weight")
    expected = {
        "q_proj.weight": (q_proj, (cfg.q_gate_width, cfg.hidden_size)),
        "k_proj.weight": (k_proj, (cfg.kv_width, cfg.hidden_size)),
        "v_proj.weight": (v_proj, (cfg.kv_width, cfg.hidden_size)),
        "o_proj.weight": (o_proj, (cfg.hidden_size, cfg.q_width)),
        "q_norm.weight": (q_norm, (cfg.head_dim,)),
        "k_norm.weight": (k_norm, (cfg.head_dim,)),
    }
    for name, (t, shape) in expected.items():
        if tuple(t.shape) != shape or t.dtype != torch.bfloat16:
            raise ValueError(
                f"Layer {layer_idx} self_attn.{name} invalid: shape={tuple(t.shape)} dtype={t.dtype}, "
                f"expected {shape} torch.bfloat16"
            )
    return FullAttnLayerWeights(
        q_proj=q_proj,
        k_proj=k_proj,
        v_proj=v_proj,
        o_proj=o_proj,
        q_norm=q_norm,
        k_norm=k_norm,
    )


def _pick_tensor(tensors: Mapping[str, torch.Tensor], *keys: str) -> torch.Tensor:
    for k in keys:
        if k in tensors:
            t = tensors[k]
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"Weight {k!r} must be a torch.Tensor, got {type(t).__name__}")
            return t
    raise KeyError(f"Missing weight tensor; tried keys {keys!r}")


def _load_pt_dict(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict checkpoint in {path}, got {type(obj).__name__}")
    out: dict[str, torch.Tensor] = {}
    for k, v in obj.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            raise ValueError(f"Expected str->Tensor entries in {path}")
        out[k] = v
    return out


def _infer_slice_group_from_filename(pt_name: str, layer_idx: int) -> str | None:
    mapping = {
        f"layer{layer_idx}.pt": "full_layer",
        f"layer{layer_idx}_norms.pt": "norms",
        f"layer{layer_idx}_mlp.pt": "mlp",
        f"layer{layer_idx}_linear_attn.pt": "linear_attn",
        f"layer{layer_idx}_self_attn.pt": "self_attn",
    }
    return mapping.get(pt_name)


def _verify_pt_slice_manifest(
    pt_file: Path,
    *,
    cfg: Qwen38FullConfig,
    layer_idx: int,
    expected_repo: str,
    expected_revision: str | None,
    verify_sha256: bool,
) -> None:
    manifest_path = pt_file.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        if verify_sha256:
            raise FileNotFoundError(
                f"Manifest required for SHA-256 verification not found next to {pt_file}: {manifest_path}"
            )
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected JSON dict in {manifest_path}")
    if manifest.get("repo") != expected_repo:
        raise ValueError(
            f"Slice manifest repo mismatch in {manifest_path}: "
            f"got {manifest.get('repo')!r}, expected {expected_repo!r}"
        )
    if expected_revision is not None and manifest.get("revision") != expected_revision:
        raise ValueError(
            f"Slice manifest revision mismatch in {manifest_path}: "
            f"got {manifest.get('revision')!r}, expected {expected_revision!r}"
        )
    if manifest.get("layer") != layer_idx:
        raise ValueError(
            f"Slice manifest layer mismatch in {manifest_path}: "
            f"got {manifest.get('layer')!r}, expected {layer_idx!r}"
        )
    if verify_sha256:
        expected_sha = manifest.get("outputSha256")
        if not isinstance(expected_sha, str) or not expected_sha:
            raise ValueError(f"Slice manifest {manifest_path} missing outputSha256")
        actual_sha = _compute_file_sha256(pt_file)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {pt_file}: got {actual_sha}, expected {expected_sha}"
            )

    group_raw = manifest.get("group") or _infer_slice_group_from_filename(pt_file.name, layer_idx)
    if not isinstance(group_raw, str) or group_raw not in (
        "norms",
        "mlp",
        "linear_attn",
        "self_attn",
        "full_layer",
    ):
        raise ValueError(f"Slice manifest {manifest_path} has invalid group {group_raw!r}")

    manifest_tensors = manifest.get("tensors")
    if not isinstance(manifest_tensors, list):
        raise ValueError(f"Slice manifest {manifest_path} missing 'tensors' list")

    expected_list = list(expected_group_tensor_specs(cfg, group_raw, layer=layer_idx))
    if (
        group_raw == "full_layer"
        and layer_idx == 0
        and cfg.layer_types[0] == "linear_attention"
        and len(manifest_tensors) < len(expected_list)
    ):
        expected_list = [s for s in expected_list if ".linear_attn." not in s.name]
    expected_specs = {s.name: s for s in expected_list}

    seen_names: set[str] = set()
    total_manifest_bytes = 0
    for item in manifest_tensors:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid tensor entry in slice manifest {manifest_path}: {item!r}")
        tname = str(item.get("name", ""))
        if tname in seen_names:
            raise ValueError(f"Duplicate tensor {tname!r} in slice manifest {manifest_path}")
        seen_names.add(tname)
        spec = expected_specs.get(tname)
        if spec is None:
            raise ValueError(f"Unexpected tensor {tname!r} in slice manifest {manifest_path}")
        if tuple(int(d) for d in item.get("shape", ())) != spec.shape:
            raise ValueError(
                f"Slice manifest shape mismatch for {tname!r}: "
                f"{item.get('shape')} != {list(spec.shape)}"
            )
        if str(item.get("dtype", "")) != str(spec.dtype):
            raise ValueError(
                f"Slice manifest dtype mismatch for {tname!r}: "
                f"{item.get('dtype')} != {spec.dtype}"
            )
        tbytes = int(item.get("bytes", -1))
        if tbytes != spec.expected_bytes:
            raise ValueError(
                f"Slice manifest bytes mismatch for {tname!r}: {tbytes} != {spec.expected_bytes}"
            )
        total_manifest_bytes += tbytes

    if len(manifest_tensors) != len(expected_specs) or seen_names != set(expected_specs):
        raise ValueError(
            f"Slice manifest {manifest_path} tensor inventory mismatch: "
            f"count={len(manifest_tensors)}/{len(expected_specs)}, "
            f"missing={sorted(set(expected_specs) - seen_names)}"
        )
    if int(manifest.get("totalTensorBytes", -1)) != total_manifest_bytes:
        raise ValueError(
            f"Slice manifest {manifest_path} totalTensorBytes mismatch: "
            f"{manifest.get('totalTensorBytes')} != {total_manifest_bytes}"
        )


def _verify_pt_nonlayer_manifest(
    pt_file: Path,
    *,
    cfg: Qwen38FullConfig,
    group: str,
    expected_repo: str,
    expected_revision: str | None,
    verify_sha256: bool,
) -> dict[str, object]:
    if group not in ("embed_tokens", "final_norm", "lm_head"):
        raise ValueError(f"Unsupported non-layer group {group!r}")
    manifest_path = pt_file.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found for {pt_file}: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected JSON dict in {manifest_path}")
    if manifest.get("repo") != expected_repo:
        raise ValueError(
            f"Manifest repo mismatch in {manifest_path}: "
            f"got {manifest.get('repo')!r}, expected {expected_repo!r}"
        )
    if expected_revision is not None and manifest.get("revision") != expected_revision:
        raise ValueError(
            f"Manifest revision mismatch in {manifest_path}: "
            f"got {manifest.get('revision')!r}, expected {expected_revision!r}"
        )
    if manifest.get("layer") is not None:
        raise ValueError(
            f"Non-layer manifest {manifest_path} must have layer=None, got {manifest.get('layer')!r}"
        )
    if manifest.get("group") != group:
        raise ValueError(
            f"Manifest group mismatch in {manifest_path}: "
            f"got {manifest.get('group')!r}, expected {group!r}"
        )
    if verify_sha256:
        expected_sha = manifest.get("outputSha256")
        if not isinstance(expected_sha, str) or not expected_sha:
            raise ValueError(f"Manifest {manifest_path} missing outputSha256")
        actual_sha = _compute_file_sha256(pt_file)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {pt_file}: got {actual_sha}, expected {expected_sha}"
            )
    manifest_tensors = manifest.get("tensors")
    if not isinstance(manifest_tensors, list):
        raise ValueError(f"Manifest {manifest_path} missing 'tensors' list")
    expected_specs = {s.name: s for s in expected_group_tensor_specs(cfg, group)}
    seen_names: set[str] = set()
    total_manifest_bytes = 0
    for item in manifest_tensors:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid tensor entry in manifest {manifest_path}: {item!r}")
        tname = str(item.get("name", ""))
        if tname in seen_names:
            raise ValueError(f"Duplicate tensor {tname!r} in manifest {manifest_path}")
        seen_names.add(tname)
        spec = expected_specs.get(tname)
        if spec is None:
            raise ValueError(f"Unexpected tensor {tname!r} in manifest {manifest_path}")
        if tuple(int(d) for d in item.get("shape", ())) != spec.shape:
            raise ValueError(
                f"Manifest shape mismatch for {tname!r}: {item.get('shape')} != {list(spec.shape)}"
            )
        if str(item.get("dtype", "")) != str(spec.dtype):
            raise ValueError(
                f"Manifest dtype mismatch for {tname!r}: {item.get('dtype')} != {spec.dtype}"
            )
        tbytes = int(item.get("bytes", -1))
        if tbytes != spec.expected_bytes:
            raise ValueError(
                f"Manifest bytes mismatch for {tname!r}: {tbytes} != {spec.expected_bytes}"
            )
        total_manifest_bytes += tbytes
    if len(manifest_tensors) != len(expected_specs) or seen_names != set(expected_specs):
        raise ValueError(
            f"Manifest {manifest_path} tensor inventory mismatch: "
            f"count={len(manifest_tensors)}/{len(expected_specs)}, "
            f"missing={sorted(set(expected_specs) - seen_names)}"
        )
    if int(manifest.get("totalTensorBytes", -1)) != total_manifest_bytes:
        raise ValueError(
            f"Manifest {manifest_path} totalTensorBytes mismatch: "
            f"{manifest.get('totalTensorBytes')} != {total_manifest_bytes}"
        )
    return manifest


class StreamingSafetensorsLoader:
    """Header-verified streaming loader reading text BF16 tensors directly from shards."""

    def __init__(
        self,
        weights_dir: str | Path,
        cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        *,
        expected_revision: str | None = QWEN3_8_27B_BF16_REVISION,
        cached_layer0_gdn_path: str | Path | None = None,
        verify_cached_sha256: bool = True,
    ) -> None:
        self._weights_dir = Path(weights_dir)
        if not self._weights_dir.is_dir():
            raise FileNotFoundError(f"Weights directory not found: {self._weights_dir}")
        self._cfg = cfg
        self._expected_revision = expected_revision
        self._cached_layer0_gdn_path = (
            Path(cached_layer0_gdn_path) if cached_layer0_gdn_path is not None else None
        )
        self._verify_cached_sha256 = bool(verify_cached_sha256)

        self._index_metadata: dict[str, object] = {}
        self._shards: tuple[str, ...] = ()
        self._text_locations: dict[str, SafetensorsTensorLocation] = {}
        self._indexed = False

    @property
    def weights_dir(self) -> Path:
        return self._weights_dir

    @property
    def config(self) -> Qwen38FullConfig:
        return self._cfg

    def _has_safetensors(self) -> bool:
        return (self._weights_dir / "model.safetensors.index.json").is_file() or any(
            self._weights_dir.glob("*.safetensors")
        )

    def _nonlayer_pt_group_for_tensor(self, name: str) -> tuple[str, str, tuple[str, ...]] | None:
        if name == "model.language_model.embed_tokens.weight":
            return (
                "embed_tokens",
                "embed_tokens.pt",
                ("model.language_model.embed_tokens.weight", "embed_tokens.weight", "weight"),
            )
        if name == "model.language_model.norm.weight":
            return (
                "final_norm",
                "final_norm.pt",
                ("model.language_model.norm.weight", "norm.weight", "final_norm.weight", "weight"),
            )
        if name == "lm_head.weight":
            return (
                "lm_head",
                "lm_head.pt",
                ("lm_head.weight", "weight"),
            )
        return None

    def _pt_layer_files(self, layer_idx: int) -> list[Path]:
        files: list[Path] = []
        if layer_idx == 0 and self._cfg.layer_types[0] == "linear_attention":
            l0_gdn = self._cached_layer0_gdn_path or (self._weights_dir / "linear_attn_layer0.pt")
            if l0_gdn.is_file() and not (self._weights_dir / "layer0.pt").is_file():
                files.append(l0_gdn)
        for pt_name in (
            f"layer{layer_idx}.pt",
            f"layer{layer_idx}_norms.pt",
            f"layer{layer_idx}_mlp.pt",
            f"layer{layer_idx}_linear_attn.pt",
            f"layer{layer_idx}_self_attn.pt",
        ):
            cand = self._weights_dir / pt_name
            if cand.is_file():
                files.append(cand)
        return files

    def _ensure_indexed(self) -> None:
        if self._indexed:
            return
        if not self._has_safetensors():
            # Allow `.pt` slice layout when shards are absent; validate inventory manifest metadata.
            inv_path = self._weights_dir / "p2_1_text_inventory_manifest.json"
            if inv_path.is_file():
                inv_data = json.loads(inv_path.read_text(encoding="utf-8"))
                if isinstance(inv_data, dict):
                    rev = inv_data.get("revision")
                    if (
                        self._expected_revision is not None
                        and rev is not None
                        and str(rev) != self._expected_revision
                    ):
                        raise ValueError(
                            f"Inventory manifest revision {rev!r} != expected {self._expected_revision!r}"
                        )
            self._indexed = True
            return
        index_path = self._weights_dir / "model.safetensors.index.json"
        shard_paths: list[Path] = []
        weight_map: dict[str, str] | None = None

        if index_path.is_file():
            raw_index = json.loads(index_path.read_text(encoding="utf-8"))
            if not isinstance(raw_index, dict) or not isinstance(raw_index.get("weight_map"), dict):
                raise ValueError(f"Invalid safetensors index JSON in {index_path}")
            meta = raw_index.get("metadata")
            if isinstance(meta, dict):
                self._index_metadata = dict(meta)
            rev_val = raw_index.get("revision") or self._index_metadata.get("revision")
            if (
                self._expected_revision is not None
                and rev_val is not None
                and str(rev_val) != self._expected_revision
            ):
                raise ValueError(
                    f"Safetensors index revision {rev_val!r} != expected {self._expected_revision!r}"
                )
            weight_map = {str(k): str(v) for k, v in raw_index["weight_map"].items()}
            text_shards = sorted({v for k, v in weight_map.items() if _is_text_tensor_key(k)})
            for shard_name in text_shards:
                cand = self._weights_dir / shard_name
                if not cand.is_file():
                    raise FileNotFoundError(f"Referenced safetensors shard missing: {cand}")
                shard_paths.append(cand)
        else:
            shard_paths = sorted(self._weights_dir.glob("*.safetensors"))
            if not shard_paths:
                raise FileNotFoundError(
                    f"No model.safetensors.index.json or *.safetensors shards in {self._weights_dir}"
                )

        # Also check optional companion manifest for revision binding.
        manifest_path = self._weights_dir / "manifest.json"
        if manifest_path.is_file():
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(m_data, dict):
                m_rev = m_data.get("revision")
                if (
                    self._expected_revision is not None
                    and m_rev is not None
                    and str(m_rev) != self._expected_revision
                ):
                    raise ValueError(
                        f"Manifest revision {m_rev!r} != expected {self._expected_revision!r}"
                    )

        locations: dict[str, SafetensorsTensorLocation] = {}
        shard_names: list[str] = []
        for shard_path in shard_paths:
            shard_names.append(shard_path.name)
            header_len, header = _parse_safetensors_header(shard_path)
            meta_obj = header.get("__metadata__")
            if isinstance(meta_obj, dict) and self._expected_revision is not None:
                s_rev = meta_obj.get("revision")
                if s_rev is not None and str(s_rev) != self._expected_revision:
                    raise ValueError(
                        f"Shard {shard_path.name} revision {s_rev!r} != expected {self._expected_revision!r}"
                    )
            file_size = shard_path.stat().st_size
            for key, raw_info in header.items():
                if key == "__metadata__" or not _is_text_tensor_key(key):
                    continue
                if weight_map is not None and weight_map.get(key) != shard_path.name:
                    continue
                if not isinstance(raw_info, dict):
                    raise ValueError(f"Invalid header entry for {key!r} in {shard_path}")
                dtype_str = str(raw_info.get("dtype", ""))
                torch_dtype = _SAFETENSOR_TORCH_DTYPES.get(dtype_str)
                if torch_dtype is None:
                    raise ValueError(
                        f"Unsupported safetensors dtype {dtype_str!r} for {key!r} in {shard_path}"
                    )
                shape_raw = raw_info.get("shape")
                offsets_raw = raw_info.get("data_offsets")
                if not isinstance(shape_raw, list) or not isinstance(offsets_raw, list) or len(offsets_raw) != 2:
                    raise ValueError(f"Malformed shape/data_offsets for {key!r} in {shard_path}")
                if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape_raw):
                    raise ValueError(f"Invalid negative/non-int shape {shape_raw!r} for {key!r} in {shard_path}")
                if any(isinstance(o, bool) or not isinstance(o, int) for o in offsets_raw):
                    raise ValueError(f"Invalid non-int data_offsets {offsets_raw!r} for {key!r} in {shard_path}")
                shape = tuple(int(d) for d in shape_raw)
                start, end = int(offsets_raw[0]), int(offsets_raw[1])
                if start < 0 or end < start or 8 + header_len + end > file_size:
                    raise ValueError(
                        f"Out-of-bounds data_offsets [{start}, {end}) for {key!r} in {shard_path}"
                    )
                elem_size = torch.empty((), dtype=torch_dtype).element_size()
                expected_nbytes = math.prod(shape) * elem_size
                if end - start != expected_nbytes or expected_nbytes == 0:
                    raise ValueError(
                        f"Invalid data_offsets [{start}, {end}) (span={end - start} B) for {key!r} "
                        f"with shape={shape} dtype={dtype_str!r} (expected {expected_nbytes} B > 0) in {shard_path}"
                    )
                if key in locations:
                    raise ValueError(f"Duplicate text tensor {key!r} across safetensors shards")
                locations[key] = SafetensorsTensorLocation(
                    name=key,
                    shard_path=shard_path,
                    header_len=header_len,
                    start=start,
                    end=end,
                    shape=shape,
                    dtype_str=dtype_str,
                )

        if weight_map is not None:
            expected_from_map = {k for k in weight_map if _is_text_tensor_key(k)}
            missing_from_shards = sorted(expected_from_map - set(locations))
            if missing_from_shards:
                raise ValueError(
                    f"Index references {len(missing_from_shards)} text tensor(s) missing from shards: "
                    f"{missing_from_shards[:5]}"
                )

        self._shards = tuple(shard_names)
        self._text_locations = locations
        self._indexed = True

    def _inspect_pt_text_manifest(self) -> dict[str, object]:
        expected_specs = expected_group_tensor_specs(self._cfg, "text_only")
        expected_by_name = {s.name: s for s in expected_specs}
        found_tensors: dict[str, tuple[tuple[int, ...], str, int]] = {}
        shards: list[str] = []
        mismatches: list[str] = []

        inv_path = self._weights_dir / "p2_1_text_inventory_manifest.json"
        if inv_path.is_file():
            inv_data = json.loads(inv_path.read_text(encoding="utf-8"))
            if isinstance(inv_data, dict):
                inv_repo = inv_data.get("repo")
                if inv_repo is not None and inv_repo != QWEN3_8_27B_BF16_REPO:
                    raise ValueError(
                        f"Inventory manifest repo {inv_repo!r} != expected {QWEN3_8_27B_BF16_REPO!r}"
                    )
                inv_rev = inv_data.get("revision")
                if (
                    self._expected_revision is not None
                    and inv_rev is not None
                    and str(inv_rev) != self._expected_revision
                ):
                    raise ValueError(
                        f"Inventory manifest revision {inv_rev!r} != expected {self._expected_revision!r}"
                    )

        nonlayer_groups: list[tuple[str, str]] = [
            ("embed_tokens", "embed_tokens.pt"),
            ("final_norm", "final_norm.pt"),
        ]
        if not self._cfg.tie_word_embeddings:
            nonlayer_groups.append(("lm_head", "lm_head.pt"))

        for group_name, fname in nonlayer_groups:
            pt_file = self._weights_dir / fname
            if not pt_file.is_file():
                continue
            shards.append(pt_file.name)
            mf = _verify_pt_nonlayer_manifest(
                pt_file,
                cfg=self._cfg,
                group=group_name,
                expected_repo=QWEN3_8_27B_BF16_REPO,
                expected_revision=self._expected_revision,
                verify_sha256=False,
            )
            for item in mf.get("tensors", []):
                if isinstance(item, dict):
                    tname = str(item["name"])
                    if tname in found_tensors:
                        mismatches.append(f"duplicate tensor {tname!r}")
                    found_tensors[tname] = (
                        tuple(int(d) for d in item["shape"]),
                        str(item["dtype"]),
                        int(item["bytes"]),
                    )

        for idx in range(self._cfg.num_hidden_layers):
            layer_files = self._pt_layer_files(idx)
            for pt_file in layer_files:
                shards.append(pt_file.name)
                if pt_file.name == "linear_attn_layer0.pt":
                    mf_path = pt_file.with_suffix(".manifest.json")
                    if not mf_path.is_file():
                        raise FileNotFoundError(
                            f"Manifest not found next to {pt_file}: {mf_path}"
                        )
                    mf = json.loads(mf_path.read_text(encoding="utf-8"))
                    if mf.get("repo") != QWEN3_8_27B_BF16_REPO:
                        raise ValueError(
                            f"Manifest repo mismatch in {mf_path}: {mf.get('repo')!r}"
                        )
                    if (
                        self._expected_revision is not None
                        and mf.get("revision") != self._expected_revision
                    ):
                        raise ValueError(
                            f"Manifest revision mismatch in {mf_path}: {mf.get('revision')!r}"
                        )
                    prefix0 = "model.language_model.layers.0.linear_attn."
                    for item in mf.get("tensors", []):
                        if isinstance(item, dict):
                            raw_name = str(item["name"])
                            full_name = (
                                raw_name
                                if raw_name.startswith("model.language_model.")
                                else prefix0 + raw_name
                            )
                            if full_name in found_tensors:
                                mismatches.append(f"duplicate tensor {full_name!r}")
                            found_tensors[full_name] = (
                                tuple(int(d) for d in item["shape"]),
                                str(item["dtype"]),
                                int(item["bytes"]),
                            )
                else:
                    _verify_pt_slice_manifest(
                        pt_file,
                        cfg=self._cfg,
                        layer_idx=idx,
                        expected_repo=QWEN3_8_27B_BF16_REPO,
                        expected_revision=self._expected_revision,
                        verify_sha256=False,
                    )
                    mf = json.loads(pt_file.with_suffix(".manifest.json").read_text(encoding="utf-8"))
                    for item in mf.get("tensors", []):
                        if isinstance(item, dict):
                            tname = str(item["name"])
                            if tname in found_tensors:
                                mismatches.append(f"duplicate tensor {tname!r}")
                            found_tensors[tname] = (
                                tuple(int(d) for d in item["shape"]),
                                str(item["dtype"]),
                                int(item["bytes"]),
                            )

        total_bytes = 0
        for name, (shape, dtype_str, nbytes) in found_tensors.items():
            total_bytes += nbytes
            if dtype_str != "torch.bfloat16":
                mismatches.append(f"{name}: dtype={dtype_str!r} != 'torch.bfloat16'")
                continue
            spec = expected_by_name.get(name)
            if spec is not None:
                if shape != spec.shape:
                    mismatches.append(f"{name}: shape={shape} != {spec.shape}")
                elif nbytes != spec.expected_bytes:
                    mismatches.append(f"{name}: bytes={nbytes} != {spec.expected_bytes}")

        missing = sorted(set(expected_by_name) - set(found_tensors))
        extra = sorted(set(found_tensors) - set(expected_by_name))
        return {
            "revision": self._expected_revision,
            "shards": tuple(shards),
            "tensor_count": len(found_tensors),
            "expected_tensor_count": len(expected_specs),
            "total_bytes": total_bytes,
            "dtype": "bfloat16",
            "missing_text_tensors": tuple(missing),
            "extra_text_tensors": tuple(extra),
            "mismatches": tuple(mismatches),
            "valid": (not missing and not extra and not mismatches),
        }

    def inspect_text_manifest(self) -> dict[str, object]:
        """Inspect shard headers or `.pt` manifests and return verified text-only inventory."""
        self._ensure_indexed()
        if not self._has_safetensors():
            return self._inspect_pt_text_manifest()
        expected_specs = expected_group_tensor_specs(self._cfg, "text_only")
        expected_by_name = {s.name: s for s in expected_specs}
        total_bytes = 0
        mismatches: list[str] = []

        for name, loc in self._text_locations.items():
            total_bytes += loc.nbytes
            if loc.dtype_str != "BF16":
                mismatches.append(f"{name}: dtype={loc.dtype_str!r} != 'BF16'")
                continue
            spec = expected_by_name.get(name)
            if spec is not None:
                if loc.shape != spec.shape:
                    mismatches.append(f"{name}: shape={loc.shape} != {spec.shape}")
                elif loc.nbytes != spec.expected_bytes:
                    mismatches.append(f"{name}: bytes={loc.nbytes} != {spec.expected_bytes}")

        missing = sorted(set(expected_by_name) - set(self._text_locations))
        extra = sorted(set(self._text_locations) - set(expected_by_name))
        return {
            "revision": self._expected_revision,
            "shards": self._shards,
            "tensor_count": len(self._text_locations),
            "expected_tensor_count": len(expected_specs),
            "total_bytes": total_bytes,
            "dtype": "bfloat16",
            "missing_text_tensors": tuple(missing),
            "extra_text_tensors": tuple(extra),
            "mismatches": tuple(mismatches),
            "valid": (not missing and not extra and not mismatches),
        }

    def validate_full_text_inventory(self) -> tuple[WeightTensorSpec, ...]:
        """Strictly validate all expected text tensors (851 for full Qwen3.8-27B)."""
        manifest = self.inspect_text_manifest()
        expected_specs = expected_group_tensor_specs(self._cfg, "text_only")
        if self._cfg == QWEN3_8_27B_FULL_CONFIG and len(expected_specs) != FULL_MODEL_TEXT_TENSOR_COUNT:
            raise AssertionError("Config expected_specs count mismatch against 851")
        if not manifest["valid"]:
            raise ValueError(
                "Safetensors full text inventory validation failed: "
                f"count={manifest['tensor_count']}/{manifest['expected_tensor_count']}, "
                f"missing={manifest['missing_text_tensors'][:5]}, "
                f"extra={manifest['extra_text_tensors'][:5]}, "
                f"mismatches={manifest['mismatches'][:5]}"
            )
        return expected_specs

    def has_tensor(self, name: str) -> bool:
        self._ensure_indexed()
        if self._has_safetensors():
            return name in self._text_locations
        manifest = self._inspect_pt_text_manifest()
        expected_by_name = {s.name for s in expected_group_tensor_specs(self._cfg, "text_only")}
        missing = set(manifest["missing_text_tensors"]) if isinstance(manifest["missing_text_tensors"], tuple) else set()
        return name in expected_by_name and name not in missing

    def _load_nonlayer_pt_tensor(self, name: str) -> torch.Tensor:
        info = self._nonlayer_pt_group_for_tensor(name)
        if info is None:
            raise KeyError(f"Tensor {name!r} not found in {self._weights_dir}")
        group_name, fname, candidate_keys = info
        pt_file = self._weights_dir / fname
        if not pt_file.is_file():
            raise FileNotFoundError(f"Missing non-layer checkpoint file: {pt_file}")
        _verify_pt_nonlayer_manifest(
            pt_file,
            cfg=self._cfg,
            group=group_name,
            expected_repo=QWEN3_8_27B_BF16_REPO,
            expected_revision=self._expected_revision,
            verify_sha256=self._verify_cached_sha256,
        )
        raw = _load_pt_dict(pt_file)
        tensor = _pick_tensor(raw, *candidate_keys)
        expected_spec = expected_group_tensor_specs(self._cfg, group_name)[0]
        if tuple(tensor.shape) != expected_spec.shape or tensor.dtype != expected_spec.dtype:
            raise ValueError(
                f"Tensor {name!r} in {pt_file} invalid: shape={tuple(tensor.shape)} "
                f"dtype={tensor.dtype}, expected {expected_spec.shape} {expected_spec.dtype}"
            )
        return tensor

    def load_tensor(self, name: str) -> torch.Tensor:
        """Stream one text tensor from safetensors shard or `.pt` slice into CPU BF16 Tensor."""
        self._ensure_indexed()
        if self._has_safetensors():
            loc = self._text_locations.get(name)
            if loc is None:
                raise KeyError(f"Tensor {name!r} not found in {self._weights_dir}")
            if loc.dtype_str != "BF16":
                raise ValueError(f"Tensor {name!r} has dtype {loc.dtype_str!r}, expected 'BF16'")
            return _read_safetensors_tensor(loc)
        if self._nonlayer_pt_group_for_tensor(name) is not None:
            return self._load_nonlayer_pt_tensor(name)
        prefix = "model.language_model.layers."
        if name.startswith(prefix):
            rest = name[len(prefix) :]
            layer_str = rest.split(".", 1)[0]
            if layer_str.isdigit():
                layer_idx = int(layer_str)
                lw = self.load_decoder_layer_weights(layer_idx)
                lp = f"{prefix}{layer_idx}."
                sub = name[len(lp) :]
                if sub == "input_layernorm.weight":
                    return lw.norms.input_layernorm
                if sub == "post_attention_layernorm.weight":
                    return lw.norms.post_attention_layernorm
                if sub.startswith("mlp."):
                    return lw.mlp.as_dict()[sub[len("mlp.") :]]
                if sub.startswith("linear_attn.") and isinstance(lw, GdnDecoderLayerWeights):
                    return lw.linear_attn.as_dict()[sub[len("linear_attn.") :]]
                if sub.startswith("self_attn.") and isinstance(lw, AttnDecoderLayerWeights):
                    return lw.self_attn.as_dict()[sub[len("self_attn.") :]]
        raise KeyError(f"Tensor {name!r} not found in {self._weights_dir}")

    def stream_tensor_to_device(
        self,
        backend: PyPTOBackend,
        name: str,
        *,
        slot_id: int = 0,
        expected_shape: tuple[int, ...] | None = None,
    ) -> tuple[BufferHandle, int]:
        """Stream one tensor from shard or `.pt` slice directly into a device BufferHandle."""
        self._ensure_indexed()
        if self._has_safetensors():
            loc = self._text_locations.get(name)
            if loc is None:
                raise KeyError(f"Tensor {name!r} not found in {self._weights_dir}")
            if loc.dtype_str != "BF16":
                raise ValueError(f"Tensor {name!r} has dtype {loc.dtype_str!r}, expected 'BF16'")
            if expected_shape is not None and loc.shape != expected_shape:
                raise ValueError(f"Tensor {name!r} shape {loc.shape} != expected {expected_shape}")
            tensor = _read_safetensors_tensor(loc)
        else:
            tensor = self.load_tensor(name)
            if expected_shape is not None and tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"Tensor {name!r} shape {tuple(tensor.shape)} != expected {expected_shape}"
                )
        nbytes = int(tensor.numel() * tensor.element_size())
        handle = _alloc_bf16_weight(backend, tensor, slot_id=slot_id)
        del tensor
        release_host_memory()
        return handle, nbytes

    def load_decoder_layer_weights(
        self,
        layer_idx: int,
    ) -> GdnDecoderLayerWeights | AttnDecoderLayerWeights:
        """Load and validate all BF16 weights for one decoder layer (`GDN` or `FullAttn`)."""
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or not (0 <= layer_idx < self._cfg.num_hidden_layers):
            raise ValueError(f"layer_idx must be in [0, {self._cfg.num_hidden_layers}), got {layer_idx!r}")

        ltype = self._cfg.layer_types[layer_idx]
        prefix = f"model.language_model.layers.{layer_idx}."
        needed_specs = expected_group_tensor_specs(self._cfg, "full_layer", layer=layer_idx)

        # Support either safetensors shards or `.pt` layer slice files in weights_dir.
        has_shards = any(self._weights_dir.glob("*.safetensors"))
        raw: dict[str, torch.Tensor] = {}

        if has_shards:
            self._ensure_indexed()
            for spec in needed_specs:
                if spec.name in self._text_locations:
                    raw[spec.name] = self.load_tensor(spec.name)

        # Overlay any `.pt` slice files if missing from shards (or if dir uses `.pt` slices).
        for pt_name in (
            f"layer{layer_idx}.pt",
            f"layer{layer_idx}_norms.pt",
            f"layer{layer_idx}_mlp.pt",
            f"layer{layer_idx}_linear_attn.pt",
            f"layer{layer_idx}_self_attn.pt",
        ):
            pt_file = self._weights_dir / pt_name
            if pt_file.is_file():
                _verify_pt_slice_manifest(
                    pt_file,
                    cfg=self._cfg,
                    layer_idx=layer_idx,
                    expected_repo=QWEN3_8_27B_BF16_REPO,
                    expected_revision=self._expected_revision,
                    verify_sha256=self._verify_cached_sha256,
                )
                for k, v in _load_pt_dict(pt_file).items():
                    if k.startswith("model.language_model."):
                        raw.setdefault(k, v)
                    elif k in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                        raw.setdefault(prefix + k, v)
                    elif k in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
                        raw.setdefault(prefix + "mlp." + k, v)
                    elif k in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight"):
                        raw.setdefault(prefix + "self_attn." + k, v)
                    elif k in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight"):
                        raw.setdefault(prefix + "linear_attn." + k, v)
                    else:
                        raw.setdefault(k, v)

        if layer_idx == 0 and ltype == "linear_attention":
            gdn_prefix = prefix + "linear_attn."
            gdn_missing = any(
                s.name not in raw for s in expected_group_tensor_specs(self._cfg, "linear_attn", layer=0)
            )
            if gdn_missing:
                l0_path = self._cached_layer0_gdn_path
                if l0_path is None:
                    cand = self._weights_dir / "linear_attn_layer0.pt"
                    if cand.is_file():
                        l0_path = cand
                if l0_path is not None:
                    gdn_w = load_cached_layer0_gdn_weights(
                        l0_path,
                        cfg=self._cfg,
                        verify_sha256=self._verify_cached_sha256,
                        expected_revision=self._expected_revision,
                    )
                    for short_k, t in gdn_w.as_dict().items():
                        raw[gdn_prefix + short_k] = t

        for spec in needed_specs:
            if spec.name not in raw:
                raise FileNotFoundError(
                    f"Missing weight tensor {spec.name!r} for layer {layer_idx} in {self._weights_dir}"
                )
            t = raw[spec.name]
            if tuple(t.shape) != spec.shape or t.dtype != spec.dtype:
                raise ValueError(
                    f"Weight {spec.name!r} invalid: shape={tuple(t.shape)} dtype={t.dtype}, "
                    f"expected {spec.shape} {spec.dtype}"
                )

        norms = _validate_and_build_norms(raw, layer_idx, self._cfg)
        mlp = _validate_and_build_mlp(raw, layer_idx, self._cfg)
        if ltype == "linear_attention":
            gdn_dict = {
                s.name.split(".linear_attn.", 1)[-1]: raw[s.name]
                for s in expected_group_tensor_specs(self._cfg, "linear_attn", layer=layer_idx)
            }
            raw.clear()
            del raw
            gdn_w = validate_gdn_layer_weights(gdn_dict, self._cfg.gdn_config, strict_bf16=True)
            del gdn_dict
            return GdnDecoderLayerWeights(norms=norms, linear_attn=gdn_w, mlp=mlp)
        attn_w = _validate_and_build_full_attn(raw, layer_idx, self._cfg)
        raw.clear()
        del raw
        return AttnDecoderLayerWeights(norms=norms, self_attn=attn_w, mlp=mlp)

    def stream_decoder_layer_to_device(
        self,
        backend: PyPTOBackend,
        layer_idx: int,
        *,
        slot_id: int = 0,
    ) -> ResidentGdnLayerWeights | ResidentAttnLayerWeights:
        """Stream one decoder layer's BF16 weights directly into device BufferHandles."""
        layer_w = self.load_decoder_layer_weights(layer_idx)
        allocated: list[BufferHandle] = []
        try:
            in_h = _alloc_bf16_weight(backend, layer_w.norms.input_layernorm, slot_id=slot_id)
            allocated.append(in_h)
            post_h = _alloc_bf16_weight(
                backend, layer_w.norms.post_attention_layernorm, slot_id=slot_id
            )
            allocated.append(post_h)
            norms = ResidentDecoderNormWeights(
                input_layernorm=in_h,
                post_attention_layernorm=post_h,
            )
            gate_h = _alloc_bf16_weight(backend, layer_w.mlp.gate_proj, slot_id=slot_id)
            allocated.append(gate_h)
            up_h = _alloc_bf16_weight(backend, layer_w.mlp.up_proj, slot_id=slot_id)
            allocated.append(up_h)
            down_h = _alloc_bf16_weight(backend, layer_w.mlp.down_proj, slot_id=slot_id)
            allocated.append(down_h)
            mlp = ResidentMlpWeights(gate_proj=gate_h, up_proj=up_h, down_proj=down_h)
            if isinstance(layer_w, GdnDecoderLayerWeights):
                g = layer_w.linear_attn
                qkv_h = _alloc_bf16_weight(backend, g.in_proj_qkv, slot_id=slot_id)
                allocated.append(qkv_h)
                z_h = _alloc_bf16_weight(backend, g.in_proj_z, slot_id=slot_id)
                allocated.append(z_h)
                a_h = _alloc_bf16_weight(backend, g.in_proj_a, slot_id=slot_id)
                allocated.append(a_h)
                b_h = _alloc_bf16_weight(backend, g.in_proj_b, slot_id=slot_id)
                allocated.append(b_h)
                conv_h = _alloc_bf16_weight(backend, g.conv1d_weight, slot_id=slot_id)
                allocated.append(conv_h)
                alog_h = _alloc_bf16_weight(backend, g.a_log, slot_id=slot_id)
                allocated.append(alog_h)
                dt_h = _alloc_bf16_weight(backend, g.dt_bias, slot_id=slot_id)
                allocated.append(dt_h)
                norm_h = _alloc_bf16_weight(backend, g.norm_weight, slot_id=slot_id)
                allocated.append(norm_h)
                out_h = _alloc_bf16_weight(backend, g.out_proj, slot_id=slot_id)
                allocated.append(out_h)
                res_gdn = ResidentGdnWeights(
                    in_proj_qkv=qkv_h,
                    in_proj_z=z_h,
                    in_proj_a=a_h,
                    in_proj_b=b_h,
                    conv1d_weight=conv_h,
                    a_log=alog_h,
                    dt_bias=dt_h,
                    norm_weight=norm_h,
                    out_proj=out_h,
                )
                del layer_w
                release_host_memory()
                return ResidentGdnLayerWeights(norms=norms, linear_attn=res_gdn, mlp=mlp)
            a = layer_w.self_attn
            qp_h = _alloc_bf16_weight(backend, a.q_proj, slot_id=slot_id)
            allocated.append(qp_h)
            kp_h = _alloc_bf16_weight(backend, a.k_proj, slot_id=slot_id)
            allocated.append(kp_h)
            vp_h = _alloc_bf16_weight(backend, a.v_proj, slot_id=slot_id)
            allocated.append(vp_h)
            op_h = _alloc_bf16_weight(backend, a.o_proj, slot_id=slot_id)
            allocated.append(op_h)
            qn_h = _alloc_bf16_weight(backend, a.q_norm, slot_id=slot_id)
            allocated.append(qn_h)
            kn_h = _alloc_bf16_weight(backend, a.k_norm, slot_id=slot_id)
            allocated.append(kn_h)
            res_attn = AttnWeightHandles(
                q_proj=qp_h,
                k_proj=kp_h,
                v_proj=vp_h,
                o_proj=op_h,
                q_norm=qn_h,
                k_norm=kn_h,
            )
            del layer_w
            release_host_memory()
            return ResidentAttnLayerWeights(norms=norms, self_attn=res_attn, mlp=mlp)
        except Exception:
            for handle in allocated:
                if handle.is_valid:
                    try:
                        backend.free_buffer(handle)
                    except Exception:
                        pass
            raise

    def stream_model_to_device(
        self,
        backend: PyPTOBackend,
        *,
        slot_id: int = 0,
        validate_full_inventory: bool = True,
    ) -> ResidentModelWeights:
        """Stream all validated text model tensors directly into resident device HBM."""
        t0 = time.perf_counter()
        self._ensure_indexed()
        if validate_full_inventory:
            self.validate_full_text_inventory()

        allocated: list[BufferHandle] = []
        total_bytes = 0
        tensor_count = 0
        try:
            embed_h, embed_b = self.stream_tensor_to_device(
                backend,
                "model.language_model.embed_tokens.weight",
                slot_id=slot_id,
                expected_shape=(self._cfg.vocab_size, self._cfg.hidden_size),
            )
            allocated.append(embed_h)
            total_bytes += embed_b
            tensor_count += 1

            layers: list[ResidentGdnLayerWeights | ResidentAttnLayerWeights] = []
            for idx in range(self._cfg.num_hidden_layers):
                layer_h = self.stream_decoder_layer_to_device(backend, idx, slot_id=slot_id)
                layer_handles = layer_h.all_handles()
                allocated.extend(layer_handles)
                for spec in expected_group_tensor_specs(self._cfg, "full_layer", layer=idx):
                    total_bytes += spec.expected_bytes
                    tensor_count += 1
                layers.append(layer_h)

            final_norm_h, final_norm_b = self.stream_tensor_to_device(
                backend,
                "model.language_model.norm.weight",
                slot_id=slot_id,
                expected_shape=(self._cfg.hidden_size,),
            )
            allocated.append(final_norm_h)
            total_bytes += final_norm_b
            tensor_count += 1

            if self._cfg.tie_word_embeddings:
                lm_head_h = embed_h
            else:
                lm_head_h, lm_head_b = self.stream_tensor_to_device(
                    backend,
                    "lm_head.weight",
                    slot_id=slot_id,
                    expected_shape=(self._cfg.vocab_size, self._cfg.hidden_size),
                )
                allocated.append(lm_head_h)
                total_bytes += lm_head_b
                tensor_count += 1

            return ResidentModelWeights(
                embed_tokens=embed_h,
                layers=tuple(layers),
                final_norm=final_norm_h,
                lm_head=lm_head_h,
                total_bytes=total_bytes,
                tensor_count=tensor_count,
                load_seconds=time.perf_counter() - t0,
            )
        except Exception:
            for handle in allocated:
                if handle.is_valid:
                    try:
                        backend.free_buffer(handle)
                    except Exception:
                        pass
            raise

    def load_model_to_device(
        self,
        backend: PyPTOBackend,
        *,
        slot_id: int = 0,
        validate_full_inventory: bool = True,
    ) -> ResidentModelWeights:
        """Alias for `stream_model_to_device` supporting safetensors and `.pt` layouts."""
        return self.stream_model_to_device(
            backend,
            slot_id=slot_id,
            validate_full_inventory=validate_full_inventory,
        )

    def load_cpu_model_weights(self) -> Qwen38ModelWeights:
        """Load full validated CPU `Qwen38ModelWeights` from safetensors or `.pt` slices."""
        self.validate_full_text_inventory()
        embed = self.load_tensor("model.language_model.embed_tokens.weight")
        final_norm = self.load_tensor("model.language_model.norm.weight")
        lm_head = (
            embed
            if self._cfg.tie_word_embeddings
            else self.load_tensor("lm_head.weight")
        )
        layers = tuple(
            self.load_decoder_layer_weights(idx)
            for idx in range(self._cfg.num_hidden_layers)
        )
        return Qwen38ModelWeights(
            embed_tokens=embed,
            layers=layers,
            norm=final_norm,
            lm_head=lm_head,
        )


StreamingCheckpointLoader = StreamingSafetensorsLoader


def load_model_to_device(
    weights_dir: str | Path,
    backend: PyPTOBackend,
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    *,
    slot_id: int = 0,
    expected_revision: str | None = QWEN3_8_27B_BF16_REVISION,
    verify_sha256: bool = True,
    validate_full_inventory: bool = True,
) -> ResidentModelWeights:
    """Validate and stream all text model weights into resident device HBM with zero leaks on error."""
    loader = StreamingSafetensorsLoader(
        weights_dir,
        cfg,
        expected_revision=expected_revision,
        verify_cached_sha256=verify_sha256,
    )
    return loader.stream_model_to_device(
        backend,
        slot_id=slot_id,
        validate_full_inventory=validate_full_inventory,
    )


def load_model_weights_from_dir(
    weights_dir: str | Path,
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    *,
    expected_revision: str | None = QWEN3_8_27B_BF16_REVISION,
    verify_sha256: bool = True,
) -> Qwen38ModelWeights:
    """Load validated full `Qwen38ModelWeights` on CPU from safetensors shards or `.pt` slices."""
    loader = StreamingSafetensorsLoader(
        weights_dir,
        cfg,
        expected_revision=expected_revision,
        verify_cached_sha256=verify_sha256,
    )
    return loader.load_cpu_model_weights()


def load_p2_layer_slice_weights(
    weights_dir: str | Path,
    *,
    layer_indices: Sequence[int] = (0, 1, 2, 3),
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    expected_revision: str | None = QWEN3_8_27B_BF16_REVISION,
    cached_layer0_gdn_path: str | Path | None = None,
    verify_cached_sha256: bool = True,
) -> dict[int, GdnDecoderLayerWeights | AttnDecoderLayerWeights]:
    """Load and strictly validate Gate-1 layer slice weights (`.pt` or `.safetensors`)."""
    loader = StreamingSafetensorsLoader(
        weights_dir,
        cfg,
        expected_revision=expected_revision,
        cached_layer0_gdn_path=cached_layer0_gdn_path,
        verify_cached_sha256=verify_cached_sha256,
    )
    loaded: dict[int, GdnDecoderLayerWeights | AttnDecoderLayerWeights] = {}
    for idx in layer_indices:
        loaded[int(idx)] = loader.load_decoder_layer_weights(int(idx))
    return loaded


__all__ = [
    "ResidentAttnLayerWeights",
    "ResidentDecoderNormWeights",
    "ResidentGdnLayerWeights",
    "ResidentModelWeights",
    "SafetensorsTensorLocation",
    "StreamingCheckpointLoader",
    "StreamingSafetensorsLoader",
    "free_resident_layer_weights",
    "free_resident_model_weights",
    "load_cached_layer0_gdn_weights",
    "load_model_to_device",
    "load_model_weights_from_dir",
    "load_p2_layer_slice_weights",
    "release_host_memory",
]
