"""CPU tests for P2 Content-Range checks, checkpoint.py, and M3 callable sharing."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import urllib.request

import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import (
    ResidentAttnLayerWeights,
    ResidentGdnLayerWeights,
    StreamingCheckpointLoader,
    StreamingSafetensorsLoader,
    free_resident_layer_weights,
    load_cached_layer0_gdn_weights,
    load_p2_layer_slice_weights,
)
from ail.backends.pypto.decoder_layer import (
    PyPTODecoderLayerRunner,
    PyPTOGdnSharedExecutor,
    alloc_decoder_layer_weights,
)
from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.contracts.backend import BackendTarget, BufferSpec, ProgramSpec
from ail.contracts.errors import BackendError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, make_test_full_config
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
    _default_http_get,
    make_synthetic_full_attn_weights,
    make_synthetic_mlp_weights,
    make_synthetic_model_weights,
)
from ail.models.qwen3_8_gdn.weights import (
    QWEN3_8_27B_BF16_REPO,
    QWEN3_8_27B_BF16_REVISION,
    make_synthetic_gdn_weights,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_cached_layer0_paths() -> tuple[Path, Path]:
    for root in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        cand_dir = root / ".ail_weights" / "qwen3_8_27b"
        pt = cand_dir / "linear_attn_layer0.pt"
        mf = cand_dir / "linear_attn_layer0.manifest.json"
        if pt.is_file() and mf.is_file():
            return pt, mf
    return (
        REPO_ROOT.parent / ".ail_weights" / "qwen3_8_27b" / "linear_attn_layer0.pt",
        REPO_ROOT.parent / ".ail_weights" / "qwen3_8_27b" / "linear_attn_layer0.manifest.json",
    )


def _write_safetensors_shard(path: Path, tensors: Mapping[str, torch.Tensor]) -> int:
    header: dict[str, object] = {}
    payloads: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        raw = bytes(tensor.contiguous().untyped_storage())
        dtype_name = {
            torch.bfloat16: "BF16",
            torch.float16: "F16",
            torch.float32: "F32",
        }[tensor.dtype]
        header[name] = {
            "dtype": dtype_name,
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (-len(header_bytes)) % 8
    header_bytes += b" " * pad_len
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payloads)
    path.write_bytes(blob)
    return len(header_bytes)


class _FakeHttpResponse:
    def __init__(self, status: int, headers: dict[str, str], payload: bytes) -> None:
        self.status = status
        self.headers = headers
        self._buf = io.BytesIO(payload)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None


@dataclass
class _CpuFakeTensor:
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    tensor: torch.Tensor


class _CpuFakeParamInfo:
    def __init__(
        self, name: str, direction: str, shape: tuple[int, ...] | None, dtype: str
    ) -> None:
        self.name = name
        self.direction = direction
        self.shape = shape
        self.dtype = dtype


class _CpuFakeCompiled:
    def __init__(self, output_dir: str, param_infos: tuple[_CpuFakeParamInfo, ...]) -> None:
        self.output_dir = output_dir
        self.platform = "a5"
        self.runtime_name = "tensormap_and_ringbuffer"
        self.chip_callable = object()
        self._param_infos = param_infos

    def _get_metadata(
        self,
    ) -> tuple[tuple[_CpuFakeParamInfo, ...], tuple[int, ...], tuple[object, ...]]:
        out_idx = tuple(i for i, p in enumerate(self._param_infos) if p.direction == "Out")
        return self._param_infos, out_idx, ()


class _CpuFakeReg:
    def __init__(self, worker: _CpuFakeWorker, compiled: _CpuFakeCompiled) -> None:
        self._worker = worker
        self._compiled = compiled
        self.closed = False

    def unregister(self) -> None:
        self.closed = True

    def _mark_closed(self) -> None:
        self.closed = True

    def __call__(self, *args: object) -> object:
        return self._worker.run(self._compiled, *args)


class _CpuFakeWorker:
    def __init__(self, _target: BackendTarget, _runtime_name: str) -> None:
        self.aicpu_dlopen_count = 0
        self.host_dlopen_count = 0
        self._ptr_seq = 0x10000
        self._live: dict[int, _CpuFakeTensor] = {}
        self.run_log: list[str] = []

    def alloc_tensor(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        init: torch.Tensor | None = None,
        exportable: bool = False,
    ) -> _CpuFakeTensor:
        del exportable
        t = init.clone().contiguous() if init is not None else torch.zeros(shape, dtype=dtype)
        ptr = self._ptr_seq
        self._ptr_seq += 0x1000
        dt = _CpuFakeTensor(ptr, tuple(shape), dtype, int(t.numel() * t.element_size()), t)
        self._live[ptr] = dt
        return dt

    def free_tensor(self, dt: _CpuFakeTensor) -> None:
        self._live.pop(dt.data_ptr, None)

    def view_tensor(
        self,
        source: _CpuFakeTensor,
        shape: Sequence[int],
        *,
        byte_offset: int = 0,
    ) -> _CpuFakeTensor:
        if source.data_ptr not in self._live:
            raise RuntimeError("view_tensor source is not owned by worker")
        if type(byte_offset) is not int or byte_offset < 0:
            raise ValueError("view_tensor byte_offset must be a nonnegative int")
        view_shape = tuple(int(d) for d in shape)
        elem_size = int(source.tensor.element_size())
        if byte_offset % elem_size != 0:
            raise ValueError("view_tensor byte_offset must be dtype-aligned")
        nbytes = int(math.prod(view_shape)) * elem_size
        if byte_offset + nbytes > source.nbytes:
            raise ValueError("view_tensor range exceeds its source")
        flat_u8 = source.tensor.contiguous().view(torch.uint8).reshape(-1)
        sub_t = flat_u8[byte_offset : byte_offset + nbytes].view(source.dtype).reshape(view_shape)
        # Keep unique synthetic key in _live even at byte_offset == 0 while sharing sub_t storage.
        ptr = self._ptr_seq
        self._ptr_seq += 0x1000
        dt = _CpuFakeTensor(ptr, view_shape, source.dtype, nbytes, sub_t)
        self._live[ptr] = dt
        return dt

    def copy_to(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        import ctypes

        dst = self._live[dst_ptr].tensor
        raw = (ctypes.c_ubyte * nbytes).from_address(src_ptr)
        src_bytes = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        dst.view(torch.uint8).reshape(-1)[:nbytes].copy_(src_bytes)

    def copy_from(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        import ctypes

        src = self._live[src_ptr].tensor.contiguous().view(torch.uint8).reshape(-1)
        ctypes.memmove(dst_ptr, src.data_ptr(), nbytes)

    def register(self, compiled: _CpuFakeCompiled) -> _CpuFakeReg:
        self.aicpu_dlopen_count += 1
        return _CpuFakeReg(self, compiled)

    def run(self, compiled: _CpuFakeCompiled, *args: object) -> None:
        del args
        self.run_log.append(compiled.output_dir)

    def close(self) -> None:
        self._live.clear()


def _make_cpu_contract_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PyPTOBackend:
    target = BackendTarget("ascend950", "onboard", "tensormap_and_ringbuffer", 0)
    backend = PyPTOBackend(
        target=target,
        compile_root=tmp_path / "build",
        worker_factory=_CpuFakeWorker,
        save_kernels=False,
    )

    def fake_compile(
        spec: ProgramSpec,
        callable_fn: object,
        sample_args: tuple[object, ...],
        **kwargs: object,
    ) -> object:
        del callable_fn, kwargs
        infos: list[_CpuFakeParamInfo] = []
        is_qkn = spec.kernel_name.startswith("attn_qk_norm_rope_kv_")
        is_conv = spec.kernel_name == "gdn_prefill_conv_norm_gate"
        is_delta = spec.kernel_name == "gdn_delta_rule_prefill"
        is_gdn_dec = spec.kernel_name == "gdn_decode_step_kernel"
        is_layer_cng = spec.kernel_name == "gdn_layer_prefill_conv_norm_gate"
        is_layer_df = spec.kernel_name == "gdn_layer_prefill_delta_ffn"
        is_two_inout_one_out = (
            spec.kernel_name
            in (
                "gdn_prefill_chunk_composite",
                "gdn_decode_auto_jit",
                "gdn_decode_coarse_dag",
                "gdn_decode_fine_manual_dag",
                "gdn_decoder_layer_decode",
                "gdn_decoder_layer_prefill",
                "attn_decoder_layer_decode",
                "attn_decoder_layer_prefill",
            )
            or spec.kernel_name.startswith("attn_composite_")
        )
        tensor_indices = [
            i for i, a in enumerate(sample_args) if hasattr(a, "shape") and hasattr(a, "dtype")
        ]
        for idx, arg in enumerate(sample_args):
            if hasattr(arg, "shape") and hasattr(arg, "dtype"):
                if is_qkn or is_two_inout_one_out:
                    if idx == tensor_indices[-1] if is_two_inout_one_out else idx == tensor_indices[-3]:
                        direction = "Out"
                    elif idx in (tensor_indices[-3:-1] if is_two_inout_one_out else tensor_indices[-2:]):
                        direction = "InOut"
                    else:
                        direction = "In"
                elif is_layer_cng:
                    if idx in tensor_indices[-6:]:
                        direction = "Out"
                    elif idx == tensor_indices[-7]:
                        direction = "InOut"
                    else:
                        direction = "In"
                elif is_layer_df:
                    if idx == tensor_indices[-1]:
                        direction = "Out"
                    elif idx == tensor_indices[-2]:
                        direction = "InOut"
                    else:
                        direction = "In"
                elif is_conv:
                    if idx == 6:
                        direction = "InOut"
                    elif idx >= 7:
                        direction = "Out"
                    else:
                        direction = "In"
                elif is_delta:
                    if idx == 9:
                        direction = "InOut"
                    elif idx == 10:
                        direction = "Out"
                    else:
                        direction = "In"
                elif is_gdn_dec:
                    if idx in (6, 7):
                        direction = "InOut"
                    elif idx == 8:
                        direction = "Out"
                    else:
                        direction = "In"
                else:
                    direction = "Out" if idx == len(sample_args) - 1 else "In"
                dtype_str = str(arg.dtype).replace("torch.", "")
                shp = tuple(arg.shape)
                if spec.program_id.startswith(("p2_residual_add", "p2_ffn_swiglu")):
                    shp = (-1, *shp[1:])
                infos.append(_CpuFakeParamInfo(f"arg_{idx}", direction, shp, dtype_str))
            elif isinstance(arg, int):
                infos.append(_CpuFakeParamInfo(f"arg_{idx}", "In", None, "int32"))
        comp_dir = str(tmp_path / spec.program_id)
        compiled = _CpuFakeCompiled(comp_dir, tuple(infos))
        from ail.backends.pypto.handles import PyPTOCompiledProgramHandle, _ProgramRecord

        out_indices = tuple(i for i, p in enumerate(infos) if p.direction == "Out")
        handle = PyPTOCompiledProgramHandle(
            program_id=spec.program_id,
            compile_dir=comp_dir,
            execution_path="a5/tensormap_and_ringbuffer",
            _owner_id=backend._backend_id,
            _is_registered_fn=backend._is_program_registered,
        )
        backend._programs[spec.program_id] = _ProgramRecord(
            handle=handle,
            spec=spec,
            compiled_program=compiled,
            param_infos=compiled._param_infos,
            output_indices=out_indices,
        )
        return handle

    monkeypatch.setattr(backend, "compile", fake_compile)
    return backend


@pytest.mark.cpu
def test_m3_code_hygiene_no_type_ignore_cast_or_any() -> None:
    for rel in ("ail/backends/pypto/checkpoint.py", "ail/backends/pypto/decoder_layer.py"):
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
def test_default_http_get_content_range_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Valid 206 with exact Content-Range and wildcard total
    def _ok_exact(req: urllib.request.Request, timeout: int = 120) -> _FakeHttpResponse:
        del req, timeout
        return _FakeHttpResponse(206, {"Content-Range": "bytes 0-7/1024"}, b"12345678")

    monkeypatch.setattr(urllib.request, "urlopen", _ok_exact)
    assert _default_http_get("https://example.test/s.safetensors", (0, 7)) == b"12345678"

    def _ok_wildcard(req: urllib.request.Request, timeout: int = 120) -> _FakeHttpResponse:
        del req, timeout
        return _FakeHttpResponse(206, {"Content-Range": "bytes 10-13/*"}, b"abcd")

    monkeypatch.setattr(urllib.request, "urlopen", _ok_wildcard)
    assert _default_http_get("https://example.test/s.safetensors", (10, 13)) == b"abcd"

    # 2. Reject non-206
    def _non_206(req: urllib.request.Request, timeout: int = 120) -> _FakeHttpResponse:
        del req, timeout
        return _FakeHttpResponse(200, {}, b"12345678")

    monkeypatch.setattr(urllib.request, "urlopen", _non_206)
    with pytest.raises(RuntimeError, match="not honoured"):
        _default_http_get("https://example.test/s.safetensors", (0, 7))

    # 3. Reject missing or mismatched Content-Range
    for bad_cr in ("", "bytes 0-8/1024", "bytes 1-7/1024", "items 0-7/1024", "bytes 0-7/5"):
        def _bad_header(
            req: urllib.request.Request, timeout: int = 120, cr: str = bad_cr
        ) -> _FakeHttpResponse:
            del req, timeout
            return _FakeHttpResponse(206, {"Content-Range": cr} if cr else {}, b"12345678")

        monkeypatch.setattr(urllib.request, "urlopen", _bad_header)
        with pytest.raises(RuntimeError, match="Content-Range"):
            _default_http_get("https://example.test/s.safetensors", (0, 7))

    # 4. Reject truncated payload
    def _short_payload(req: urllib.request.Request, timeout: int = 120) -> _FakeHttpResponse:
        del req, timeout
        return _FakeHttpResponse(206, {"Content-Range": "bytes 0-7/1024"}, b"1234")

    monkeypatch.setattr(urllib.request, "urlopen", _short_payload)
    with pytest.raises(RuntimeError, match="payload length mismatch"):
        _default_http_get("https://example.test/s.safetensors", (0, 7))


@pytest.mark.cpu
def test_load_cached_layer0_gdn_weights_and_manifest_validation(tmp_path: Path) -> None:
    cfg = make_test_full_config()
    gdn_w = make_synthetic_gdn_weights(cfg.gdn_config, seed=42)
    pt_path = tmp_path / "linear_attn_layer0.pt"
    torch.save(gdn_w.as_dict(), pt_path)
    sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()

    manifest = {
        "repo": QWEN3_8_27B_BF16_REPO,
        "revision": QWEN3_8_27B_BF16_REVISION,
        "layer": 0,
        "mixer": "linear_attn",
        "totalTensorBytes": sum(t.numel() * t.element_size() for t in gdn_w.as_dict().values()),
        "outputSha256": sha,
        "tensors": [
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "bytes": tensor.numel() * tensor.element_size(),
            }
            for name, tensor in sorted(gdn_w.as_dict().items())
        ],
    }
    mf_path = tmp_path / "linear_attn_layer0.manifest.json"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = load_cached_layer0_gdn_weights(pt_path, mf_path, cfg=cfg)
    assert torch.equal(loaded.in_proj_qkv, gdn_w.in_proj_qkv)

    # Corrupt SHA-256
    bad_mf = dict(manifest, outputSha256="0" * 64)
    mf_path.write_text(json.dumps(bad_mf), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_cached_layer0_gdn_weights(pt_path, mf_path, cfg=cfg)

    # Corrupt revision
    bad_rev = dict(manifest, revision="deadbeef")
    mf_path.write_text(json.dumps(bad_rev), encoding="utf-8")
    with pytest.raises(ValueError, match="revision mismatch"):
        load_cached_layer0_gdn_weights(pt_path, mf_path, cfg=cfg)

    # Duplicate tensor entry rejected even if set(names) matches
    dup_tensors = list(manifest["tensors"])
    dup_tensors.append(dict(dup_tensors[0]))
    dup_mf = dict(
        manifest,
        tensors=dup_tensors,
        totalTensorBytes=int(manifest["totalTensorBytes"]) + int(dup_tensors[0]["bytes"]),
    )
    mf_path.write_text(json.dumps(dup_mf), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate tensor"):
        load_cached_layer0_gdn_weights(pt_path, mf_path, cfg=cfg)

    # Also verify real cached Layer 0 weights if present on host.
    real_pt, real_mf = _resolve_cached_layer0_paths()
    if real_pt.is_file() and real_mf.is_file():
        real_gdn = load_cached_layer0_gdn_weights(real_pt, real_mf, cfg=QWEN3_8_27B_FULL_CONFIG)
        assert tuple(real_gdn.in_proj_qkv.shape) == (10240, 5120)
        assert real_gdn.in_proj_qkv.dtype == torch.bfloat16


@pytest.mark.cpu
def test_streaming_safetensors_loader_and_slice_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = make_test_full_config()
    model_w = make_synthetic_model_weights(cfg, seed=77)

    # Build 2 safetensors shards + extra ignored visual/mtp tensors.
    shard1_tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": model_w.embed_tokens,
        "model.language_model.norm.weight": model_w.norm,
        "model.visual.patch_embed.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
    }
    shard2_tensors: dict[str, torch.Tensor] = {
        "lm_head.weight": model_w.lm_head,
        "mtp.fc.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
    }
    for idx, lw in enumerate(model_w.layers):
        p = f"model.language_model.layers.{idx}."
        target = shard1_tensors if idx < 2 else shard2_tensors
        target[p + "input_layernorm.weight"] = lw.norms.input_layernorm
        target[p + "post_attention_layernorm.weight"] = lw.norms.post_attention_layernorm
        for k, t in lw.mlp.as_dict().items():
            target[p + "mlp." + k] = t
        if isinstance(lw, GdnDecoderLayerWeights):
            for k, t in lw.linear_attn.as_dict().items():
                target[p + "linear_attn." + k] = t
        else:
            for k, t in lw.self_attn.as_dict().items():
                target[p + "self_attn." + k] = t

    s1 = tmp_path / "model-00001-of-00002.safetensors"
    s2 = tmp_path / "model-00002-of-00002.safetensors"
    _write_safetensors_shard(s1, shard1_tensors)
    _write_safetensors_shard(s2, shard2_tensors)
    weight_map = {k: s1.name for k in shard1_tensors}
    weight_map.update({k: s2.name for k in shard2_tensors})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"revision": QWEN3_8_27B_BF16_REVISION}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    loader: StreamingSafetensorsLoader = StreamingCheckpointLoader(tmp_path, cfg)
    manifest = loader.inspect_text_manifest()
    assert manifest["valid"] is True
    assert manifest["tensor_count"] == manifest["expected_tensor_count"]
    specs = loader.validate_full_text_inventory()
    assert len(specs) == int(manifest["tensor_count"])
    assert not loader.has_tensor("model.visual.patch_embed.weight")
    assert not loader.has_tensor("mtp.fc.weight")

    # Slice loader across L0..L3
    slices = load_p2_layer_slice_weights(tmp_path, layer_indices=(0, 1, 2, 3), cfg=cfg)
    assert isinstance(slices[0], GdnDecoderLayerWeights)
    assert isinstance(slices[3], AttnDecoderLayerWeights)
    assert torch.equal(slices[3].self_attn.q_proj, model_w.layers[3].self_attn.q_proj)

    # Stream entire model directly into device handles on CPU fake backend
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path / "cpu_bk")
    try:
        res_model = loader.stream_model_to_device(backend)
        assert res_model.tensor_count == int(manifest["tensor_count"])
        assert res_model.total_bytes == int(manifest["total_bytes"])
        assert len(res_model.layers) == 4
        for layer in res_model.layers:
            free_resident_layer_weights(backend, layer)
        backend.free_buffer(res_model.embed_tokens)
        backend.free_buffer(res_model.final_norm)
        backend.free_buffer(res_model.lm_head)
    finally:
        backend.close()

    # Revision mismatch rejected
    bad_loader = StreamingSafetensorsLoader(tmp_path, cfg, expected_revision="wrong-rev")
    with pytest.raises(ValueError, match="revision"):
        bad_loader.inspect_text_manifest()


@pytest.mark.cpu
def test_load_p2_layer_slice_weights_option_b_pt_manifests(tmp_path: Path) -> None:
    cfg = make_test_full_config()
    model_w = make_synthetic_model_weights(cfg, seed=91)
    pt_dir = tmp_path / "opt_b"
    pt_dir.mkdir()

    def _save_with_manifest(
        pt_name: str,
        mf_name: str,
        tensors: dict[str, torch.Tensor],
        *,
        group: str,
        layer: int,
        mixer: str | None = None,
    ) -> tuple[Path, dict[str, object]]:
        pt_file = pt_dir / pt_name
        torch.save(tensors, pt_file)
        sha = hashlib.sha256(pt_file.read_bytes()).hexdigest()
        total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        manifest: dict[str, object] = {
            "repo": QWEN3_8_27B_BF16_REPO,
            "revision": QWEN3_8_27B_BF16_REVISION,
            "group": group,
            "layer": layer,
            "totalTensorBytes": total_bytes,
            "outputSha256": sha,
            "tensors": [
                {
                    "name": name,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "bytes": tensor.numel() * tensor.element_size(),
                }
                for name, tensor in sorted(tensors.items())
            ],
        }
        if mixer is not None:
            manifest["mixer"] = mixer
        (pt_dir / mf_name).write_text(json.dumps(manifest), encoding="utf-8")
        return pt_file, manifest

    l0_gdn = model_w.layers[0].linear_attn.as_dict()
    _save_with_manifest(
        "linear_attn_layer0.pt",
        "linear_attn_layer0.manifest.json",
        l0_gdn,
        group="linear_attn",
        layer=0,
        mixer="linear_attn",
    )
    l0_prefix = "model.language_model.layers.0."
    _save_with_manifest(
        "layer0_norms.pt",
        "layer0_norms.manifest.json",
        {
            l0_prefix + "input_layernorm.weight": model_w.layers[0].norms.input_layernorm,
            l0_prefix + "post_attention_layernorm.weight": model_w.layers[0].norms.post_attention_layernorm,
        },
        group="norms",
        layer=0,
    )
    _save_with_manifest(
        "layer0_mlp.pt",
        "layer0_mlp.manifest.json",
        {l0_prefix + "mlp." + k: v for k, v in model_w.layers[0].mlp.as_dict().items()},
        group="mlp",
        layer=0,
    )
    for idx in (1, 2, 3):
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
        _save_with_manifest(
            f"layer{idx}.pt",
            f"layer{idx}.manifest.json",
            payload,
            group="full_layer",
            layer=idx,
        )

    loaded = load_p2_layer_slice_weights(pt_dir, layer_indices=(0, 1, 2, 3), cfg=cfg)
    assert isinstance(loaded[0], GdnDecoderLayerWeights)
    assert isinstance(loaded[1], GdnDecoderLayerWeights)
    assert isinstance(loaded[2], GdnDecoderLayerWeights)
    assert isinstance(loaded[3], AttnDecoderLayerWeights)
    assert torch.equal(loaded[0].norms.input_layernorm, model_w.layers[0].norms.input_layernorm)
    assert torch.equal(loaded[3].self_attn.q_proj, model_w.layers[3].self_attn.q_proj)

    # Wrong revision in slice manifest rejected
    with pytest.raises(ValueError, match="revision"):
        load_p2_layer_slice_weights(pt_dir, layer_indices=(0, 1, 2, 3), cfg=cfg, expected_revision="bad-rev")

    # Tampered SHA-256 in slice manifest rejected
    l3_mf = pt_dir / "layer3.manifest.json"
    orig_l3_mf = l3_mf.read_text(encoding="utf-8")
    l3_data = json.loads(orig_l3_mf)
    l3_data["outputSha256"] = "0" * 64
    l3_mf.write_text(json.dumps(l3_data), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_p2_layer_slice_weights(pt_dir, layer_indices=(3,), cfg=cfg)

    # Duplicate tensor entry in slice manifest rejected
    l3_mf.write_text(orig_l3_mf, encoding="utf-8")
    l3_dup = json.loads(orig_l3_mf)
    first_entry = dict(l3_dup["tensors"][0])
    l3_dup["tensors"].append(first_entry)
    l3_dup["totalTensorBytes"] = int(l3_dup["totalTensorBytes"]) + int(first_entry["bytes"])
    l3_mf.write_text(json.dumps(l3_dup), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate tensor"):
        load_p2_layer_slice_weights(pt_dir, layer_indices=(3,), cfg=cfg)


@pytest.mark.cpu
def test_m3_shared_callables_budget_and_invariance_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    cfg = QWEN3_8_27B_FULL_CONFIG
    runner = PyPTODecoderLayerRunner(
        backend,
        cfg,
        prefill_chunk_tokens=64,
        max_seq=192,
        use_gdn_composite=False,
        use_layer_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    )
    try:
        runner.prepare(prefill=True, decode=True)
        dlopen_after_prepare = int(backend.stats()["aicpu_dlopen_count"])
        progs = runner.registered_programs()

        # Verify shared callable count is <= 30 and << 64 (expected 29: 8 MLP/Norm + 13 GDN + 8 Attn)
        assert len(progs) == dlopen_after_prepare
        assert len(progs) <= 30
        assert len(progs) < MAX_REGISTERED_CALLABLE_IDS

        # Verify in_proj_a/b sharing, o_proj/out_proj sharing, and zero standalone GDN decode units
        assert "p2_linear_t64_k5120_n48_tensormap_and_ringbuffer" in progs
        assert "p2_linear_t1_k5120_n48_tensormap_and_ringbuffer" in progs
        assert "p2_linear_t64_k6144_n5120_tensormap_and_ringbuffer" in progs
        assert "p2_linear_t1_k6144_n5120_tensormap_and_ringbuffer" in progs
        assert runner.gdn_executor.out_proj_program("prefill") is runner.attn_runner.o_proj_program("prefill")
        assert runner.gdn_executor.out_proj_program("decode") is runner.attn_runner.o_proj_program("decode")
        assert not any("short_conv_decode" in k or "delta_rule_decode" in k for k in progs)

        # Build small synthetic LLLA weights using tiny helper shapes? No, use 27B fake buffers
        # Wait: on fake CPU worker, torch.zeros allocates full 27B bytes if we call alloc_decoder_layer_weights;
        # use fake lightweight config or verify invariance with PyPTOGdnSharedExecutor + PyPTODecoderLayerRunner!
        # Let's check with a tiny 4-layer config on a second runner for multi-layer/multi-T execution!
    finally:
        runner.close()
        backend.close()


@pytest.mark.cpu
def test_m3_llla_execution_invariance_overflow_and_reset_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _make_cpu_contract_backend(monkeypatch, tmp_path)
    cfg = make_test_full_config(
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        linear_num_key_heads=4,
        linear_num_value_heads=16,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        vocab_size=256,
    )
    runner = PyPTODecoderLayerRunner(backend, cfg, prefill_chunk_tokens=64, max_seq=160)
    try:
        runner.prepare(prefill=True, decode=True)
        dlopen_base = int(backend.stats()["aicpu_dlopen_count"])
        assert dlopen_base <= 30

        model_w = make_synthetic_model_weights(cfg, seed=123)
        res_layers = tuple(alloc_decoder_layer_weights(backend, lw, cfg) for lw in model_w.layers)
        state = runner.alloc_model_state(cfg.layer_types, max_seq=160)

        try:
            # Arbitrary T prefill: T=17, T=64, T=130 -> 0 new callables, 0 inter-layer H2D/D2H
            for t_len in (17, 64):
                x = torch.zeros((t_len, cfg.hidden_size), dtype=torch.bfloat16)
                out, res = runner.prefill_layers(x, res_layers, state)
                assert tuple(out.shape) == (t_len, cfg.hidden_size)
                assert res.metadata["inter_layer_h2d_bytes"] == 0
                assert res.metadata["inter_layer_d2h_bytes"] == 0
                assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base

            # Decode step with device BufferHandle -> 0 total H2D & 0 total D2H
            dev_in = backend.alloc_buffer(
                BufferSpec((1, cfg.hidden_size), "bf16", "io", zero_init=True)
            )
            try:
                dev_out, dec_res = runner.decode_step_layers(
                    dev_in, res_layers, state, return_device_buffer=True
                )
                assert dec_res.copy_bytes_h2d == 0
                assert dec_res.copy_bytes_d2h == 0
                assert dec_res.metadata["inter_layer_h2d_bytes"] == 0
                assert dec_res.metadata["inter_layer_d2h_bytes"] == 0
                assert tuple(dev_out.shape) == (1, cfg.hidden_size)
            finally:
                backend.free_buffer(dev_in)

            # Snapshot device state to Qwen38RequestState cleanly
            snap = runner.snapshot_model_state(state)
            assert snap.seq_pos == 17 + 64 + 1
            assert len(snap.conv_states) == 3
            assert len(snap.k_caches) == 1

            # Overflow invalidates state, reset_model_state restores it
            assert state.seq_pos == 17 + 64 + 1
            with pytest.raises(UnsupportedShapeError, match="capacity overflow"):
                runner.prefill_layers(
                    torch.zeros((80, cfg.hidden_size), dtype=torch.bfloat16), res_layers, state
                )
            assert state.is_valid is False
            with pytest.raises(BackendError, match="invalidated"):
                runner.decode_step_layers(
                    torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16), res_layers, state
                )

            runner.reset_model_state(state)
            assert state.is_valid is True
            assert state.seq_pos == 0
            out_r2, _ = runner.prefill_layers(
                torch.zeros((130, cfg.hidden_size), dtype=torch.bfloat16), res_layers, state
            )
            assert tuple(out_r2.shape) == (130, cfg.hidden_size)
            assert state.seq_pos == 130
            assert int(backend.stats()["aicpu_dlopen_count"]) == dlopen_base
        finally:
            runner.free_model_state(state)
            for lw in res_layers:
                free_resident_layer_weights(backend, lw)
    finally:
        runner.close()
        backend.close()
