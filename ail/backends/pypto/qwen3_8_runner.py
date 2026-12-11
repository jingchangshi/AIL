"""Single-request 64-layer Qwen3.8-27B BF16 resident runner on Ascend950 (PyPTO A5)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

import torch

from ail.backends.pypto.attn_runner import validate_attn_weight_handles
from ail.backends.pypto.backend import PyPTOBackend, _resolve_runtime_name
from ail.backends.pypto.checkpoint import (
    ResidentAttnLayerWeights,
    ResidentGdnLayerWeights,
    ResidentModelWeights,
    StreamingCheckpointLoader,
    free_resident_model_weights,
)
from ail.backends.pypto.decoder_layer import (
    DEFAULT_DECODER_CHUNK_TOKENS,
    HybridDeviceState,
    LayerExecutionEvent,
    PyPTODecoderLayerRunner,
    PyPTOGdnCompositeExecutor,
    PyPTOGdnSharedExecutor,
    _validate_resident_gdn_weights,
    alloc_decoder_layer_weights,
)
from ail.backends.pypto.dtypes import normalize_dtype_name
from ail.backends.pypto.layer_composite import _config_tag as _layer_config_tag
from ail.backends.pypto.mlp_norm import _backend_runtime_name, _validate_resident_mlp_weights
from ail.backends.pypto.p2_contracts import (
    MAX_REGISTERED_CALLABLE_IDS,
    SharedActivationWorkspaceSpec,
)
from ail.backends.pypto.p5_program_granularity import (
    PyPTOLLLABlockExecutor,
    fused_final_norm_lm_head_program_id,
    llla_block_program_id,
    partition_llla_blocks,
)
from ail.backends.pypto.p5_batched_decode import (
    ContiguousSlotStatePool,
    PyPTOBatchedLLLAExecutor,
    batched_fused_head_program_id,
    batched_llla_block_program_id,
    validate_batched_max_slots,
)
from ail.backends.pypto.strace import StraceAggregate
from ail.backends.pypto.tail_prefill import plan_tail_prefill_chunks
from ail.backends.pypto.token_io import PyPTOTokenIO, deterministic_argmax
from ail.contracts.backend import (
    BufferHandle,
    BufferSpec,
    CompiledProgramHandle,
    ExecutionResult,
    ProfileTrace,
)
from ail.contracts.errors import (
    BackendError,
    CompilationError,
    DevicePoisonedError,
    InvalidBufferHandleError,
    UnsupportedShapeError,
)
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ, MIN_P2_MAX_SEQ
from ail.models.qwen3_8_gdn.full_weights import (
    Qwen38ModelWeights,
    expected_group_tensor_specs,
)
from ail.models.qwen3_8_gdn.weights import QWEN3_8_27B_BF16_REVISION

DEFAULT_HBM_SAFETY_MARGIN_BYTES = 4 * (1024 ** 3)  # 4 GiB reserve for runtime/kernels/temps.
_MIB = 1024 * 1024


@dataclass(frozen=True)
class LiveHbmInfo:
    """Live device HBM and occupancy snapshot from `npu-smi info`."""

    physical_device_id: int
    device_model: str
    health: str
    total_bytes: int
    used_bytes: int
    free_bytes: int
    occupancy: str
    process_count: int
    process_memory_bytes: int


def resolve_physical_device_id(logical_device_id: int) -> int:
    """Map logical `device_id` through `ASCEND_RT_VISIBLE_DEVICES` when set."""
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not raw:
        return logical_device_id
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if 0 <= logical_device_id < len(tokens) and tokens[logical_device_id].isdigit():
        return int(tokens[logical_device_id])
    return logical_device_id


def parse_npu_smi_hbm_info(smi_output: str, physical_device_id: int) -> LiveHbmInfo:
    """Parse live HBM capacity, usage, health, and process occupancy for `physical_device_id`."""
    lines = smi_output.splitlines()
    row_head_re = re.compile(
        r"^\|\s*(\d+)\s*(?:\|\s*)?(Ascend\S+)\s*\|\s*([A-Za-z0-9_-]+)\s*\|"
    )
    row_mem_re = re.compile(
        r"(\d+)\s*/\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s*\|$"
    )
    proc_re = re.compile(
        r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|$"
    )

    found_model: str | None = None
    found_health: str | None = None
    hbm_used_mb: int | None = None
    hbm_total_mb: int | None = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        m_head = row_head_re.match(stripped)
        if m_head and int(m_head.group(1)) == physical_device_id:
            found_model = m_head.group(2).strip()
            found_health = m_head.group(3).strip()
            if idx + 1 < len(lines):
                next_line = lines[idx + 1].strip()
                m_mem = row_mem_re.search(next_line)
                if m_mem:
                    hbm_used_mb = int(m_mem.group(3))
                    hbm_total_mb = int(m_mem.group(4))
            break

    if found_model is None or found_health is None or hbm_used_mb is None or hbm_total_mb is None:
        raise BackendError(
            f"Unable to parse live HBM usage for physical NPU {physical_device_id} from npu-smi info"
        )

    proc_count = 0
    proc_mem_mb = 0
    for line in lines:
        m_proc = proc_re.match(line.strip())
        if m_proc and int(m_proc.group(1)) == physical_device_id:
            proc_count += 1
            proc_mem_mb += int(m_proc.group(4))

    total_bytes = hbm_total_mb * _MIB
    used_bytes = hbm_used_mb * _MIB
    free_bytes = max(0, total_bytes - used_bytes)
    occupancy = "free" if proc_count == 0 else f"shared({proc_count})"
    return LiveHbmInfo(
        physical_device_id=physical_device_id,
        device_model=found_model,
        health=found_health,
        total_bytes=total_bytes,
        used_bytes=used_bytes,
        free_bytes=free_bytes,
        occupancy=occupancy,
        process_count=proc_count,
        process_memory_bytes=proc_mem_mb * _MIB,
    )


def _run_smi_cmd(
    args: list[str],
    clean_env: dict[str, str],
    *,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=clean_env,
        check=False,
    )


def _query_scoped_npu_hbm_info(
    physical_device_id: int,
    clean_env: dict[str, str],
) -> LiveHbmInfo:
    """Query single-device HBM/health/occupancy via `-i <npu_id>` when global `npu-smi info` stalls."""
    try:
        map_proc = _run_smi_cmd(["npu-smi", "info", "-m"], clean_env, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BackendError(
            f"Pre-flight live HBM check failed invoking `npu-smi info -m` for NPU {physical_device_id}: {exc}"
        ) from exc
    if map_proc.returncode != 0:
        detail = ((map_proc.stdout or "") + (map_proc.stderr or "")).strip()
        raise BackendError(f"Pre-flight `npu-smi info -m` failed (exit={map_proc.returncode}): {detail}")

    npu_id: int | None = None
    found_model = f"NPU_{physical_device_id}"
    for line in (map_proc.stdout or "").splitlines():
        fields = line.split()
        if len(fields) >= 4 and all(f.isdigit() for f in fields[:4]):
            if int(fields[3]) == physical_device_id:
                npu_id = int(fields[0])
                found_model = " ".join(fields[4:]).strip() or found_model
                break
        elif len(fields) >= 3 and all(f.isdigit() for f in fields[:3]):
            if int(fields[2]) == physical_device_id:
                npu_id = int(fields[0])
                found_model = " ".join(fields[3:]).strip() or found_model
                break
    if npu_id is None:
        raise BackendError(
            f"Physical NPU {physical_device_id} not found in `npu-smi info -m` output"
        )

    try:
        usages_proc = _run_smi_cmd(
            ["npu-smi", "info", "-t", "usages", "-i", str(npu_id)], clean_env, timeout=15
        )
        health_proc = _run_smi_cmd(
            ["npu-smi", "info", "-t", "health", "-i", str(npu_id)], clean_env, timeout=15
        )
        proc_proc = _run_smi_cmd(
            ["npu-smi", "info", "-t", "proc-mem", "-i", str(npu_id)], clean_env, timeout=15
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BackendError(
            f"Pre-flight scoped npu-smi probe failed for NPU {physical_device_id} (npu_id={npu_id}): {exc}"
        ) from exc

    for label, p in (("usages", usages_proc), ("health", health_proc), ("proc-mem", proc_proc)):
        if p.returncode != 0:
            detail = ((p.stdout or "") + (p.stderr or "")).strip()
            raise BackendError(
                f"Pre-flight `npu-smi info -t {label} -i {npu_id}` failed (exit={p.returncode}): {detail}"
            )

    usages_out = usages_proc.stdout or ""
    m_cap = re.search(r"HBM\s+Capacity\s*\(\s*MB\s*\)\s*:\s*(\d+)", usages_out)
    m_pct = re.search(r"HBM\s+Usage\s+Rate\s*\(\s*%\s*\)\s*:\s*(\d+)", usages_out)
    if m_cap is None or m_pct is None:
        raise BackendError(
            f"Unable to parse HBM capacity/usage from scoped `npu-smi info -t usages -i {npu_id}`"
        )
    hbm_total_mb = int(m_cap.group(1))
    hbm_pct = int(m_pct.group(1))

    m_health = re.search(
        r"Health(?:\s+Status)?\s*:\s*([A-Za-z0-9_-]+)",
        health_proc.stdout or "",
        re.IGNORECASE,
    )
    if m_health is None:
        raise BackendError(
            f"Unable to parse Health Status from scoped `npu-smi info -t health -i {npu_id}`"
        )
    found_health = m_health.group(1).strip()

    proc_out = proc_proc.stdout or ""
    proc_line_re = re.compile(
        r"Process id\s*:\s*(\d+)\s+Process name\s*:\s*(.*?)\s+Process memory\(MB\)\s*:\s*(\d+)"
    )
    proc_matches = list(proc_line_re.finditer(proc_out))
    if not proc_matches and "no process in device" not in proc_out.lower():
        raise BackendError(
            f"Unable to parse process occupancy from scoped `npu-smi info -t proc-mem -i {npu_id}`: "
            f"{proc_out.strip()!r}"
        )
    proc_count = len(proc_matches)
    proc_mem_mb = sum(int(m.group(3)) for m in proc_matches)

    hbm_used_mb = max((hbm_total_mb * hbm_pct + 99) // 100, proc_mem_mb)
    total_bytes = hbm_total_mb * _MIB
    used_bytes = min(total_bytes, hbm_used_mb * _MIB)
    free_bytes = max(0, total_bytes - used_bytes)
    occupancy = "free" if proc_count == 0 else f"shared({proc_count})"
    return LiveHbmInfo(
        physical_device_id=physical_device_id,
        device_model=found_model,
        health=found_health,
        total_bytes=total_bytes,
        used_bytes=used_bytes,
        free_bytes=free_bytes,
        occupancy=occupancy,
        process_count=proc_count,
        process_memory_bytes=proc_mem_mb * _MIB,
    )


def query_live_npu_hbm_info(physical_device_id: int) -> LiveHbmInfo:
    """Query `npu-smi info` (with scoped `-i <id>` fallback on timeout) for live free HBM."""
    clean_env = dict(os.environ)
    clean_env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    try:
        proc = _run_smi_cmd(["npu-smi", "info"], clean_env, timeout=15)
    except subprocess.TimeoutExpired:
        return _query_scoped_npu_hbm_info(physical_device_id, clean_env)
    except OSError as exc:
        raise BackendError(
            f"Pre-flight live HBM check failed invoking npu-smi for NPU {physical_device_id}: {exc}"
        ) from exc
    if proc.returncode != 0:
        detail = ((proc.stdout or "") + (proc.stderr or "")).strip()
        raise BackendError(
            f"Pre-flight live HBM check failed (npu-smi exit={proc.returncode}): {detail}"
        )
    return parse_npu_smi_hbm_info(proc.stdout or "", physical_device_id)


def _coerce_token_id_list(
    token_ids: Sequence[int] | torch.Tensor,
    vocab_size: int,
) -> list[int]:
    if isinstance(token_ids, torch.Tensor):
        if token_ids.ndim != 1 or token_ids.numel() <= 0:
            raise ValueError(
                f"token_ids must be non-empty 1D tensor, got shape {tuple(token_ids.shape)}"
            )
        if token_ids.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            raise ValueError(f"token_ids must have integer dtype, got {token_ids.dtype}")
        raw_list = [int(v) for v in token_ids.detach().cpu().tolist()]
    elif isinstance(token_ids, Sequence) and not isinstance(token_ids, (str, bytes)):
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        raw_list = []
        for item in token_ids:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"token_ids must contain plain ints, got {type(item).__name__}")
            raw_list.append(item)
    else:
        raise TypeError(f"token_ids must be Sequence[int] or Tensor, got {type(token_ids).__name__}")

    for pos, tid in enumerate(raw_list):
        if tid < 0 or tid >= vocab_size:
            raise ValueError(
                f"token_ids[{pos}]={tid} out of vocabulary range [0, {vocab_size})"
            )
    return raw_list


def _coerce_single_token_id(token_id: int | torch.Tensor, vocab_size: int) -> int:
    if isinstance(token_id, torch.Tensor):
        if token_id.ndim == 0:
            tid = int(token_id.item())
        elif token_id.ndim == 1 and token_id.numel() == 1:
            tid = int(token_id[0].item())
        else:
            raise ValueError(
                f"decode_step token_id tensor must be scalar or [1], got {tuple(token_id.shape)}"
            )
        if token_id.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            raise ValueError(f"token_id must have integer dtype, got {token_id.dtype}")
    elif isinstance(token_id, bool) or not isinstance(token_id, int):
        raise TypeError(f"decode_step token_id must be int or Tensor, got {type(token_id).__name__}")
    else:
        tid = token_id

    if tid < 0 or tid >= vocab_size:
        raise ValueError(f"token_id={tid} out of vocabulary range [0, {vocab_size})")
    return tid


def _alloc_model_weights_from_host(
    backend: PyPTOBackend,
    weights: Qwen38ModelWeights,
    cfg: Qwen38FullConfig,
    *,
    slot_id: int = 0,
) -> ResidentModelWeights:
    t0 = time.perf_counter()
    if len(weights.layers) != cfg.num_hidden_layers:
        raise ValueError(
            f"weights.layers length ({len(weights.layers)}) != num_hidden_layers ({cfg.num_hidden_layers})"
        )
    allocated: list[BufferHandle] = []
    total_bytes = 0
    tensor_count = 0
    try:
        embed_t = weights.embed_tokens.detach().cpu().contiguous()
        embed_h = backend.alloc_buffer(
            BufferSpec((cfg.vocab_size, cfg.hidden_size), "bf16", "weight"),
            slot_id=slot_id,
            init_data=embed_t,
        )
        allocated.append(embed_h)
        total_bytes += int(embed_t.numel() * embed_t.element_size())
        tensor_count += 1

        layers: list[ResidentGdnLayerWeights | ResidentAttnLayerWeights] = []
        for idx, lw in enumerate(weights.layers):
            res_lw = alloc_decoder_layer_weights(backend, lw, cfg, slot_id=slot_id)
            allocated.extend(res_lw.all_handles())
            for spec in expected_group_tensor_specs(cfg, "full_layer", layer=idx):
                total_bytes += spec.expected_bytes
                tensor_count += 1
            layers.append(res_lw)

        norm_t = weights.norm.detach().cpu().contiguous()
        norm_h = backend.alloc_buffer(
            BufferSpec((cfg.hidden_size,), "bf16", "weight"),
            slot_id=slot_id,
            init_data=norm_t,
        )
        allocated.append(norm_h)
        total_bytes += int(norm_t.numel() * norm_t.element_size())
        tensor_count += 1

        if cfg.tie_word_embeddings:
            lm_head_h = embed_h
        else:
            lm_t = weights.lm_head.detach().cpu().contiguous()
            lm_head_h = backend.alloc_buffer(
                BufferSpec((cfg.vocab_size, cfg.hidden_size), "bf16", "weight"),
                slot_id=slot_id,
                init_data=lm_t,
            )
            allocated.append(lm_head_h)
            total_bytes += int(lm_t.numel() * lm_t.element_size())
            tensor_count += 1

        return ResidentModelWeights(
            embed_tokens=embed_h,
            layers=tuple(layers),
            final_norm=norm_h,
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


def _add_strace_agg(lhs: StraceAggregate, rhs: StraceAggregate) -> StraceAggregate:
    return StraceAggregate(
        invocation_count=lhs.invocation_count + rhs.invocation_count,
        host_wall_us=lhs.host_wall_us + rhs.host_wall_us,
        device_wall_us=lhs.device_wall_us + rhs.device_wall_us,
        device_wall_count=lhs.device_wall_count + rhs.device_wall_count,
        aicore_wall_us=lhs.aicore_wall_us + rhs.aicore_wall_us,
        aicore_wall_count=lhs.aicore_wall_count + rhs.aicore_wall_count,
        effective_us=lhs.effective_us + rhs.effective_us,
        effective_count=lhs.effective_count + rhs.effective_count,
        bind_us=lhs.bind_us + rhs.bind_us,
        stage_inputs_us=lhs.stage_inputs_us + rhs.stage_inputs_us,
        prepare_execution_us=lhs.prepare_execution_us + rhs.prepare_execution_us,
        runner_run_us=lhs.runner_run_us + rhs.runner_run_us,
        orch_us=lhs.orch_us + rhs.orch_us,
        orch_count=lhs.orch_count + rhs.orch_count,
        sched_us=lhs.sched_us + rhs.sched_us,
        sched_count=lhs.sched_count + rhs.sched_count,
        device_init_teardown_us=lhs.device_init_teardown_us + rhs.device_init_teardown_us,
        validate_us=lhs.validate_us + rhs.validate_us,
        dispatch_overhead_us=lhs.dispatch_overhead_us + rhs.dispatch_overhead_us,
        sync_wait_us=lhs.sync_wait_us + rhs.sync_wait_us,
        task_count=lhs.task_count + rhs.task_count,
        task_count_samples=lhs.task_count_samples + rhs.task_count_samples,
        kernel_count=lhs.kernel_count + rhs.kernel_count,
        kernel_count_samples=lhs.kernel_count_samples + rhs.kernel_count_samples,
    )


def _compute_series_distribution(values: Sequence[float]) -> dict[str, float | int]:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "iqr": 0.0,
            "p95": 0.0,
            "stdev": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    def _pct(p: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = (p / 100.0) * (len(ordered) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return ordered[lo]
        frac = pos - lo
        return ordered[lo] * (1.0 - frac) + ordered[hi] * frac

    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "iqr": _pct(75.0) - _pct(25.0),
        "p95": _pct(95.0),
        "stdev": statistics.stdev(ordered) if len(ordered) >= 2 else 0.0,
        "min": ordered[0],
        "max": ordered[-1],
    }


def _build_strace_decomposition(
    agg: StraceAggregate,
    total_host_ms: float,
    output_selection_ms: float,
    *,
    divisor: int = 1,
) -> dict[str, object]:
    scale = float(max(1, divisor))
    tot_ms = total_host_ms / scale
    sel_ms = output_selection_ms / scale
    if agg.invocation_count <= 0 or agg.device_wall_count <= 0:
        return {
            "strace_available": False,
            "total_step_host_ms": tot_ms,
            "python_loop_glue_ms": "NOT_RUN",
            "output_token_selection_ms": sel_ms,
            "sync_wait_ms": "NOT_RUN",
            "host_dispatch_overhead_ms": "NOT_RUN",
            "bind_ms": "NOT_RUN",
            "stage_inputs_ms": "NOT_RUN",
            "prepare_execution_ms": "NOT_RUN",
            "dispatch_other_ms": "NOT_RUN",
            "device_wall_ms": "NOT_RUN",
            "effective_exec_ms": "NOT_RUN",
            "aicpu_orch_ms": "NOT_RUN",
            "aicpu_sched_ms": "NOT_RUN",
            "device_init_teardown_ms": "NOT_RUN",
            "aicore_wall_ms": "NOT_RUN",
            "accounting_residual_ms": "NOT_RUN",
            "accounting_residual_pct": "NOT_RUN",
        }

    step_no_sel_ms = max(0.0, tot_ms - sel_ms)
    chip_run_host_ms = agg.host_wall_us / (1000.0 * scale)
    device_wall_ms = agg.device_wall_us / (1000.0 * scale)
    host_dispatch_ms = max(0.0, chip_run_host_ms - device_wall_ms)
    bind_ms = agg.bind_us / (1000.0 * scale)
    stage_inputs_ms = agg.stage_inputs_us / (1000.0 * scale)
    prep_ms = agg.prepare_execution_us / (1000.0 * scale)
    dispatch_other_ms = max(0.0, host_dispatch_ms - bind_ms - stage_inputs_ms - prep_ms)
    sync_wait_ms: float | str = (
        agg.sync_wait_us / (1000.0 * scale) if agg.runner_run_us > 0.0 else "NOT_RUN"
    )
    python_glue_ms = max(0.0, step_no_sel_ms - chip_run_host_ms)

    effective_ms: float | str = (
        agg.effective_us / (1000.0 * scale) if agg.effective_count > 0 else "NOT_RUN"
    )
    orch_ms: float | str = (
        agg.orch_us / (1000.0 * scale) if agg.orch_count > 0 else "NOT_RUN"
    )
    sched_ms: float | str = (
        agg.sched_us / (1000.0 * scale) if agg.sched_count > 0 else "NOT_RUN"
    )
    aicore_ms: float | str = (
        agg.aicore_wall_us / (1000.0 * scale) if agg.aicore_wall_count > 0 else "NOT_RUN"
    )
    init_td_ms: float | str = (
        agg.device_init_teardown_us / (1000.0 * scale)
        if (agg.effective_count > 0 or agg.aicore_wall_count > 0)
        else "NOT_RUN"
    )

    accounted = python_glue_ms + sel_ms + host_dispatch_ms + device_wall_ms
    residual_ms = tot_ms - accounted
    residual_pct = (100.0 * abs(residual_ms) / tot_ms) if tot_ms > 0.0 else 0.0
    return {
        "strace_available": True,
        "total_step_host_ms": tot_ms,
        "python_loop_glue_ms": python_glue_ms,
        "output_token_selection_ms": sel_ms,
        "sync_wait_ms": sync_wait_ms,
        "host_dispatch_overhead_ms": host_dispatch_ms,
        "bind_ms": bind_ms,
        "stage_inputs_ms": stage_inputs_ms,
        "prepare_execution_ms": prep_ms,
        "dispatch_other_ms": dispatch_other_ms,
        "device_wall_ms": device_wall_ms,
        "effective_exec_ms": effective_ms,
        "aicpu_orch_ms": orch_ms,
        "aicpu_sched_ms": sched_ms,
        "device_init_teardown_ms": init_td_ms,
        "aicore_wall_ms": aicore_ms,
        "accounting_residual_ms": residual_ms,
        "accounting_residual_pct": residual_pct,
    }


@dataclass
class _DecodeBreakdownAccumulator:
    steps: int = 0
    total_step_ms: float = 0.0
    last_step_ms: float = 0.0
    min_step_ms: float = float("inf")
    max_step_ms: float = 0.0
    gdn_ms: float = 0.0
    full_attn_ms: float = 0.0
    ffn_ms: float = 0.0
    norm_residual_ms: float = 0.0
    lm_head_embed_argmax_ms: float = 0.0
    output_token_selection_ms: float = 0.0
    step_host_ms_series: list[float] = field(default_factory=list)
    step_device_ms_series: list[float] = field(default_factory=list)
    strace_total: StraceAggregate = field(default_factory=StraceAggregate)
    strace_gdn: StraceAggregate = field(default_factory=StraceAggregate)
    strace_attn: StraceAggregate = field(default_factory=StraceAggregate)
    strace_ffn: StraceAggregate = field(default_factory=StraceAggregate)
    strace_norm_res: StraceAggregate = field(default_factory=StraceAggregate)
    strace_lm_emb: StraceAggregate = field(default_factory=StraceAggregate)
    launch_gdn: int = 0
    launch_attn: int = 0
    launch_ffn: int = 0
    launch_norm_res: int = 0
    launch_lm_emb: int = 0

    def record_step(
        self,
        *,
        step_ms: float,
        gdn_ms: float,
        full_attn_ms: float,
        ffn_ms: float,
        norm_residual_ms: float,
        lm_head_embed_argmax_ms: float,
        step_strace: StraceAggregate | None = None,
        gdn_strace: StraceAggregate | None = None,
        attn_strace: StraceAggregate | None = None,
        ffn_strace: StraceAggregate | None = None,
        norm_res_strace: StraceAggregate | None = None,
        lm_emb_strace: StraceAggregate | None = None,
        gdn_launches: int = 0,
        attn_launches: int = 0,
        ffn_launches: int = 0,
        norm_res_launches: int = 0,
        lm_emb_launches: int = 0,
    ) -> None:
        self.steps += 1
        self.total_step_ms += step_ms
        self.last_step_ms = step_ms
        self.min_step_ms = min(self.min_step_ms, step_ms)
        self.max_step_ms = max(self.max_step_ms, step_ms)
        self.gdn_ms += gdn_ms
        self.full_attn_ms += full_attn_ms
        self.ffn_ms += ffn_ms
        self.norm_residual_ms += norm_residual_ms
        self.lm_head_embed_argmax_ms += lm_head_embed_argmax_ms
        self.step_host_ms_series.append(step_ms)
        if step_strace is not None and step_strace.device_wall_count > 0:
            self.step_device_ms_series.append(step_strace.device_wall_us / 1000.0)
            self.strace_total = _add_strace_agg(self.strace_total, step_strace)
        if gdn_strace is not None:
            self.strace_gdn = _add_strace_agg(self.strace_gdn, gdn_strace)
        if attn_strace is not None:
            self.strace_attn = _add_strace_agg(self.strace_attn, attn_strace)
        if ffn_strace is not None:
            self.strace_ffn = _add_strace_agg(self.strace_ffn, ffn_strace)
        if norm_res_strace is not None:
            self.strace_norm_res = _add_strace_agg(self.strace_norm_res, norm_res_strace)
        if lm_emb_strace is not None:
            self.strace_lm_emb = _add_strace_agg(self.strace_lm_emb, lm_emb_strace)
        self.launch_gdn += gdn_launches
        self.launch_attn += attn_launches
        self.launch_ffn += ffn_launches
        self.launch_norm_res += norm_res_launches
        self.launch_lm_emb += lm_emb_launches

    def record_selection_ms(self, selection_ms: float) -> None:
        self.output_token_selection_ms += selection_ms
        self.total_step_ms += selection_ms
        if self.step_host_ms_series:
            self.step_host_ms_series[-1] += selection_ms
            self.last_step_ms = self.step_host_ms_series[-1]
            self.min_step_ms = min(self.min_step_ms, self.last_step_ms)
            self.max_step_ms = max(self.max_step_ms, self.last_step_ms)


class _QwenRunnerLayerObserver:
    """Lightweight `DecoderLayerObserver` aggregating stage wall time, launches, and [STRACE]."""

    def __init__(self, backend: PyPTOBackend) -> None:
        self._backend = backend
        self._strace_on = backend.strace_active
        self._last_strace = backend.strace_snapshot() if self._strace_on else None
        self.t_gdn = 0.0
        self.t_attn = 0.0
        self.t_ffn = 0.0
        self.t_norm_res = 0.0
        self.s_gdn = StraceAggregate()
        self.s_attn = StraceAggregate()
        self.s_ffn = StraceAggregate()
        self.s_norm_res = StraceAggregate()
        self.l_gdn = 0
        self.l_attn = 0
        self.l_ffn = 0
        self.l_norm_res = 0

    def on_layer_event(self, event: LayerExecutionEvent) -> None:
        delta_s: StraceAggregate | None = None
        if self._strace_on:
            cur_s = self._backend.strace_snapshot()
            assert self._last_strace is not None
            delta_s = cur_s.diff(self._last_strace)
            self._last_strace = cur_s
        if event.stage in ("norm1", "res1", "norm2", "res2"):
            self.t_norm_res += event.host_wall_ms
            self.l_norm_res += event.launch_count
            if delta_s is not None:
                self.s_norm_res = _add_strace_agg(self.s_norm_res, delta_s)
        elif event.stage == "ffn":
            self.t_ffn += event.host_wall_ms
            self.l_ffn += event.launch_count
            if delta_s is not None:
                self.s_ffn = _add_strace_agg(self.s_ffn, delta_s)
        elif event.layer_type == "linear_attention":
            self.t_gdn += event.host_wall_ms
            self.l_gdn += event.launch_count
            if delta_s is not None:
                self.s_gdn = _add_strace_agg(self.s_gdn, delta_s)
        else:
            self.t_attn += event.host_wall_ms
            self.l_attn += event.launch_count
            if delta_s is not None:
                self.s_attn = _add_strace_agg(self.s_attn, delta_s)

    def on_layer_output(self, layer_idx: int, out_buf: BufferHandle) -> None:
        del layer_idx, out_buf


class PyPTOQwen38Runner:
    """Device-resident 64-layer single-request runner for Qwen3.8-27B BF16 on Ascend950 PR."""

    DEFAULT_PRODUCTION_RUNTIME = "percounter"

    def __init__(
        self,
        backend: PyPTOBackend,
        config: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        *,
        max_seq: int = DEFAULT_P2_MAX_SEQ,
        prefill_chunk_tokens: int = DEFAULT_DECODER_CHUNK_TOKENS,
        runtime: str | None = None,
        gdn_core_out_dtype: str = "bf16",
        use_gdn_composite: bool = True,
        gdn_decode_variant: str = "auto_jit",
        use_layer_composite: bool = True,
        use_attn_composite: bool = True,
        use_mlp_composite: bool = True,
        use_llla_block_decode: bool | None = None,
        lm_head_out_dtype: str = "bf16",
        hbm_safety_margin_bytes: int | None = None,
        verify_live_hbm: bool | None = None,
        hbm_query_fn: Callable[[int], LiveHbmInfo] | None = None,
        owns_backend: bool = False,
    ) -> None:
        if not isinstance(backend, PyPTOBackend):
            raise TypeError(f"Expected PyPTOBackend, got {type(backend).__name__}")
        if not isinstance(config, Qwen38FullConfig):
            raise TypeError(f"Expected Qwen38FullConfig, got {type(config).__name__}")
        if isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq < MIN_P2_MAX_SEQ:
            raise ValueError(
                f"max_seq must be an int >= {MIN_P2_MAX_SEQ}, got {max_seq!r}"
            )
        if max_seq > config.max_position_embeddings:
            raise ValueError(
                f"max_seq ({max_seq}) exceeds max_position_embeddings ({config.max_position_embeddings})"
            )
        supported_rts = ("tensormap_and_ringbuffer", "percounter", "host_build_graph")
        if runtime is None:
            if hasattr(backend, "select_default_runtime"):
                req_rt = backend.select_default_runtime(self.DEFAULT_PRODUCTION_RUNTIME)
            else:
                try:
                    req_rt = _backend_runtime_name(backend)
                except CompilationError:
                    req_rt = self.DEFAULT_PRODUCTION_RUNTIME
        else:
            req_rt = _resolve_runtime_name(runtime)
            if req_rt not in supported_rts:
                raise CompilationError(
                    f"PyPTOQwen38Runner requires runtime in {supported_rts!r}, got {runtime!r}"
                )
            is_fresh_non_explicit = (
                not bool(getattr(backend, "_runtime_explicit", True))
                and not bool(getattr(backend, "_programs", None))
                and not bool(getattr(backend, "_live_buffers", None))
                and int(getattr(backend, "run_count", 0)) == 0
                and int(backend.stats().get("h2d_count", 0)) == 0
                and int(backend.stats().get("d2h_count", 0)) == 0
            )
            if is_fresh_non_explicit and hasattr(backend, "select_default_runtime"):
                adopted = backend.select_default_runtime(req_rt)
                if adopted != req_rt:
                    raise CompilationError(
                        f"Backend runtime {adopted!r} does not match requested runtime {req_rt!r}"
                    )
            else:
                backend_rt = _backend_runtime_name(backend)
                if backend_rt != req_rt:
                    raise CompilationError(
                        f"Backend runtime {backend_rt!r} does not match requested runtime {req_rt!r}"
                    )
        if req_rt not in supported_rts:
            raise CompilationError(
                f"PyPTOQwen38Runner requires runtime in {supported_rts!r}, got {runtime!r}"
            )
        if bool(backend.stats().get("poisoned", False)):
            raise DevicePoisonedError("Cannot initialize PyPTOQwen38Runner on poisoned backend")

        self._backend = backend
        self._config = config
        self._max_seq = max_seq
        self._chunk_tokens = prefill_chunk_tokens
        self._runtime = req_rt
        self._owns_backend = bool(owns_backend)
        self._closed = False

        default_margin = (
            DEFAULT_HBM_SAFETY_MARGIN_BYTES
            if config.hidden_size >= 4096
            else 16 * _MIB
        )
        self._hbm_safety_margin_bytes = (
            default_margin if hbm_safety_margin_bytes is None else int(hbm_safety_margin_bytes)
        )
        if self._hbm_safety_margin_bytes < 0:
            raise ValueError("hbm_safety_margin_bytes must be >= 0")
        self._verify_live_hbm = verify_live_hbm
        self._hbm_query_fn = hbm_query_fn
        if use_llla_block_decode is None:
            auto_llla = False
            if req_rt == "percounter" and use_layer_composite:
                try:
                    partition_llla_blocks(config.layer_types)
                    auto_llla = True
                except UnsupportedShapeError:
                    auto_llla = False
            self._use_llla_block_decode = auto_llla
        else:
            self._use_llla_block_decode = bool(use_llla_block_decode)
            if self._use_llla_block_decode:
                if req_rt != "percounter":
                    raise CompilationError(
                        f"use_llla_block_decode requires runtime='percounter', got {req_rt!r}"
                    )
                if not use_layer_composite:
                    raise CompilationError("use_llla_block_decode requires use_layer_composite=True")
                partition_llla_blocks(config.layer_types)

        self._decoder_runner = PyPTODecoderLayerRunner(
            backend,
            config,
            prefill_chunk_tokens=prefill_chunk_tokens,
            max_seq=max_seq,
            runtime=req_rt,
            gdn_core_out_dtype=gdn_core_out_dtype,
            use_gdn_composite=use_gdn_composite,
            gdn_decode_variant=gdn_decode_variant,
            use_layer_composite=use_layer_composite,
            use_attn_composite=use_attn_composite,
            use_mlp_composite=use_mlp_composite,
            owns_backend=False,
        )
        self._llla_executor: PyPTOLLLABlockExecutor | None = (
            PyPTOLLLABlockExecutor(
                backend,
                config,
                max_seq=max_seq,
                runtime=req_rt,
                lm_head_out_dtype=lm_head_out_dtype,
                owns_backend=False,
            )
            if self._use_llla_block_decode
            else None
        )
        self._token_io = PyPTOTokenIO(
            backend,
            config,
            runtime=req_rt,
            out_dtype=lm_head_out_dtype,
            owns_backend=False,
        )

        self._weights: ResidentModelWeights | None = None
        self._owns_weights = False
        self._default_state: HybridDeviceState | None = None
        self._token_ids_ws: dict[int, BufferHandle] = {}
        self._batched_llla_executors: dict[tuple[int, int], PyPTOBatchedLLLAExecutor] = {}
        self._prepared = False

        # Telemetry & profiling state
        self._initial_run_count = backend.run_count
        self._compile_and_register_time_ms = 0.0
        self._weight_load_time_ms = 0.0
        self._hbm_before_load: LiveHbmInfo | None = None
        self._hbm_after_load: LiveHbmInfo | None = None
        self._peak_hbm_bytes = 0
        self._device_occupancy = "unknown"

        self._last_prefill_ms = 0.0
        self._last_prefill_tokens = 0
        self._last_prefill_num_chunks = 0
        self._last_prefill_tail_decode_steps = 0
        self._last_prefill_h2d_bytes = 0
        self._last_prefill_d2h_bytes = 0
        self._last_prefill_host_launches = 0
        self._last_prefill_strace = StraceAggregate()
        self._last_prefill_comp_timings: dict[str, float] = {}
        self._last_prefill_comp_strace: dict[str, StraceAggregate] = {}
        self._last_prefill_comp_launches: dict[str, int] = {}
        self._warmup_decode_steps = 0
        self._warmup_prefill_calls = 0

        self._last_decode_h2d_bytes = 0
        self._last_decode_d2h_bytes = 0
        self._last_decode_host_launches = 0
        self._inter_layer_h2d_bytes = 0
        self._inter_layer_d2h_bytes = 0
        self._decode_acc = _DecodeBreakdownAccumulator()

        self._last_execution_result: ExecutionResult | None = None
        self._last_layer_outputs: dict[int, torch.Tensor] | None = None

    def reset_profiling_stats(
        self,
        *,
        warmup_decode_steps: int = 0,
        warmup_prefill_calls: int = 0,
    ) -> None:
        """Clear steady-state timing accumulators after warmup while retaining cold load/compile metrics."""
        self._require_open()
        self._warmup_decode_steps = int(warmup_decode_steps)
        self._warmup_prefill_calls = int(warmup_prefill_calls)
        self._initial_run_count = self._backend.run_count
        self._last_prefill_ms = 0.0
        self._last_prefill_tokens = 0
        self._last_prefill_num_chunks = 0
        self._last_prefill_tail_decode_steps = 0
        self._last_prefill_h2d_bytes = 0
        self._last_prefill_d2h_bytes = 0
        self._last_prefill_host_launches = 0
        self._last_prefill_strace = StraceAggregate()
        self._last_prefill_comp_timings = {}
        self._last_prefill_comp_strace = {}
        self._last_prefill_comp_launches = {}
        self._last_decode_h2d_bytes = 0
        self._last_decode_d2h_bytes = 0
        self._last_decode_host_launches = 0
        self._inter_layer_h2d_bytes = 0
        self._inter_layer_d2h_bytes = 0
        self._decode_acc = _DecodeBreakdownAccumulator()

    @property
    def backend(self) -> PyPTOBackend:
        return self._backend

    @property
    def config(self) -> Qwen38FullConfig:
        return self._config

    @property
    def max_seq(self) -> int:
        return self._max_seq

    @property
    def weights(self) -> ResidentModelWeights | None:
        return self._weights

    @property
    def default_state(self) -> HybridDeviceState | None:
        return self._default_state

    @property
    def last_execution_result(self) -> ExecutionResult | None:
        return self._last_execution_result

    @property
    def last_layer_outputs(self) -> dict[int, torch.Tensor] | None:
        return self._last_layer_outputs

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("PyPTOQwen38Runner is closed")
        if bool(self._backend.stats().get("poisoned", False)):
            reason = self._backend.stats().get("poison_reason") or "device failure"
            raise DevicePoisonedError(f"Underlying PyPTOBackend is poisoned: {reason}")

    def _is_real_npu_backend(self) -> bool:
        target = getattr(self._backend, "_target", None)
        mode = getattr(target, "execution_mode", "onboard")
        worker = getattr(self._backend, "_worker", None)
        return mode == "onboard" and type(worker).__name__ == "ChipWorker"

    def _should_verify_live_hbm(self) -> bool:
        if self._hbm_query_fn is not None:
            return True
        if self._verify_live_hbm is not None:
            return bool(self._verify_live_hbm)
        return self._is_real_npu_backend()

    def _query_live_hbm(self) -> LiveHbmInfo | None:
        if not self._should_verify_live_hbm():
            self._device_occupancy = "cpu_mock"
            return None
        target = getattr(self._backend, "_target", None)
        logical_id = int(getattr(target, "device_id", 0))
        physical_id = resolve_physical_device_id(logical_id)
        if self._hbm_query_fn is not None:
            info = self._hbm_query_fn(physical_id)
        else:
            info = query_live_npu_hbm_info(physical_id)
        self._device_occupancy = info.occupancy
        self._peak_hbm_bytes = max(self._peak_hbm_bytes, info.used_bytes)
        return info

    def _theoretical_state_breakdown_bytes(self, max_seq: int | None = None) -> tuple[int, int, int]:
        ms = self._max_seq if max_seq is None else max_seq
        cfg = self._config
        n_gdn = cfg.num_linear_layers
        n_attn = cfg.num_full_attention_layers
        conv_b = n_gdn * cfg.gdn_config.conv_state_rows * cfg.gdn_config.qkv_width * 4
        rec_b = (
            n_gdn
            * cfg.gdn_config.linear_num_value_heads
            * cfg.gdn_config.linear_key_head_dim
            * cfg.gdn_config.linear_value_head_dim
            * 4
        )
        kv_b = n_attn * 2 * ms * cfg.num_key_value_heads * cfg.head_dim * 2
        return conv_b, rec_b, kv_b

    def _theoretical_weights_bytes(self) -> int:
        return sum(s.expected_bytes for s in expected_group_tensor_specs(self._config, "text_only"))

    def _ensure_token_ids_buf(self, tokens: int) -> BufferHandle:
        buf = self._token_ids_ws.get(tokens)
        if buf is not None and buf.is_valid:
            return buf
        buf = self._backend.alloc_buffer(BufferSpec((tokens,), "int32", "io", zero_init=True))
        self._token_ids_ws[tokens] = buf
        return buf

    @property
    def use_llla_block_decode(self) -> bool:
        """Return whether 4-layer LLLA decode block + fused final head execution is enabled."""
        return self._use_llla_block_decode

    def registered_programs(self) -> dict[str, CompiledProgramHandle]:
        """Return deduplicated registered CompiledProgramHandles across all sub-runners."""
        out: dict[str, CompiledProgramHandle] = {}
        out.update(self._decoder_runner.registered_programs())
        if self._llla_executor is not None:
            out.update(self._llla_executor.registered_programs())
        for bexec in self._batched_llla_executors.values():
            out.update(bexec.registered_programs())
        out.update(self._token_io.registered_program_handles())
        return {k: v for k, v in out.items() if v.is_registered}

    def registered_callable_count(self) -> int:
        return len(self.registered_programs())

    def _backend_registered_callable_count(self) -> int:
        status = self._backend.callable_resource_status()
        active = int(status["active_registered_handles"] or 0)
        occupied = status["worker_occupied_cids"]
        if occupied is not None:
            return max(self.registered_callable_count(), active, int(occupied))
        return max(self.registered_callable_count(), active)

    def _estimate_callable_delta(
        self,
        *,
        max_seq: int,
        need_prefill: bool,
        need_decode: bool,
        include_batched_lm_head: bool = False,
        include_embed_valid_t: bool = False,
    ) -> tuple[int, int]:
        """Return `(additional_registrations, additional_new_cids)` needed for requested mode."""
        backend_programs = getattr(self._backend, "_programs", {})

        def _check_pid(pid: str) -> tuple[int, int]:
            rec = backend_programs.get(pid)
            if rec is None:
                return 1, 1
            reg = getattr(rec, "registration_handle", None)
            is_reg = reg is not None and not bool(getattr(reg, "closed", False))
            return (0 if is_reg else 1), 0

        def _check_spec(
            kernel_name: str,
            shape_prefix: tuple[int, ...],
            *,
            extra_contains: str | None = None,
        ) -> tuple[int, int]:
            for rec in backend_programs.values():
                spec = getattr(rec, "spec", None)
                if (
                    spec is not None
                    and getattr(spec, "kernel_name", None) == kernel_name
                    and tuple(getattr(spec, "shape_bucket", ()))[: len(shape_prefix)] == shape_prefix
                    and (
                        extra_contains is None
                        or extra_contains in tuple(getattr(spec, "extra_key", ()))
                    )
                ):
                    reg = getattr(rec, "registration_handle", None)
                    is_reg = reg is not None and not bool(getattr(reg, "closed", False))
                    return (0 if is_reg else 1), 0
            return 1, 1

        add_reg = 0
        add_cids = 0
        ct = self._chunk_tokens
        cfg = self._config
        gdn_cfg = cfg.gdn_config
        mlp_norm = self._decoder_runner.mlp_norm_runner
        gdn_exec = self._decoder_runner.gdn_executor
        is_layer_composite = self._decoder_runner.use_layer_composite
        is_gdn_composite = isinstance(gdn_exec, PyPTOGdnCompositeExecutor)
        is_attn_composite = self._decoder_runner.use_attn_composite
        is_mlp_composite = self._decoder_runner.use_mlp_composite
        share_o_proj = (
            (not is_attn_composite)
            and isinstance(gdn_exec, PyPTOGdnSharedExecutor)
            and gdn_cfg.value_width == cfg.q_width
        )

        tag = mlp_norm._cfg_tag()
        eps_id = f"{float(gdn_cfg.rms_norm_eps):.17g}".replace("-", "m").replace("+", "p").replace(".", "d")
        rt = self._runtime
        o_dt = gdn_exec._core_out_dtype
        h_gdn = gdn_cfg.linear_num_value_heads
        dv = gdn_cfg.linear_value_head_dim
        hidden = cfg.hidden_size
        qkv_w = gdn_cfg.qkv_width
        val_w = gdn_cfg.value_width

        required_pids: list[str] = [
            f"p2_embed_tokens_v{cfg.vocab_size}_h{hidden}",
            f"p2_lm_head_t1_v{cfg.vocab_size}_h{hidden}_{self._token_io.out_dtype}",
        ]
        if not is_layer_composite and not is_mlp_composite:
            required_pids.extend(
                [
                    f"p2_residual_add_{tag}",
                    f"p2_ffn_swiglu_{tag}",
                ]
            )
        if include_embed_valid_t or need_prefill:
            required_pids.append(f"p2_vt_embed_tokens_v{cfg.vocab_size}_h{hidden}")
        if include_batched_lm_head:
            required_pids.append(
                f"p2_lm_head_batch_m{self._token_io._lm_head_batch_tokens}"
                f"_v{cfg.vocab_size}_h{hidden}_{self._token_io.out_dtype}"
            )

        modes: list[tuple[str, int]] = []
        if need_prefill:
            modes.append(("prefill", ct))
        if need_decode:
            modes.append(("decode", 1))

        if is_layer_composite:
            ltag = _layer_config_tag(cfg)
            for mode_name, tok in modes:
                required_pids.append(f"p2_rmsnorm_zc_{tag}_t{tok}")
                if mode_name == "prefill":
                    required_pids.append(f"comp_attn_layer_prefill_{ltag}_ct{ct}_ms{max_seq}_rt_{rt}")
                    if rt == "tensormap_and_ringbuffer":
                        required_pids.append(f"comp_gdn_layer_prefill_cng_{ltag}_ct{ct}_rt_{rt}")
                        required_pids.append(f"comp_gdn_layer_prefill_df_{ltag}_ct{ct}_rt_{rt}")
                    else:
                        required_pids.append(f"comp_gdn_layer_prefill_{ltag}_ct{ct}_rt_{rt}")
                else:
                    required_pids.append(f"comp_gdn_layer_dec_{ltag}_rt_{rt}")
                    required_pids.append(f"comp_attn_layer_dec_{ltag}_ms{max_seq}_rt_{rt}")
                    if self._use_llla_block_decode:
                        required_pids.append(llla_block_program_id(cfg, max_seq=max_seq, runtime=rt))
                        required_pids.append(
                            fused_final_norm_lm_head_program_id(
                                cfg, out_dtype=self._token_io.out_dtype, runtime=rt
                            )
                        )
            for pid in dict.fromkeys(required_pids):
                dr, dc = _check_pid(pid)
                add_reg += dr
                add_cids += dc
            return add_reg, add_cids

        for mode_name, tok in modes:
            required_pids.append(f"p2_rmsnorm_zc_{tag}_t{tok}")
            if is_mlp_composite:
                required_pids.extend(
                    [
                        f"p2_ffn_shared_res_{tag}_t{tok}",
                        f"p2_ffn_shared_nores_{tag}_t{tok}",
                    ]
                )
            else:
                required_pids.extend(
                    [
                        f"p2_ffn_gate_up_linear_{tag}_t{tok}",
                        f"p2_ffn_down_linear_{tag}_t{tok}",
                    ]
                )
            if not is_attn_composite:
                required_pids.extend(
                    [
                        f"p2_linear_t{tok}_k{hidden}_n{cfg.q_gate_width}_{rt}",
                        f"p2_linear_t{tok}_k{hidden}_n{cfg.kv_width}_{rt}",
                    ]
                )
                if not share_o_proj:
                    required_pids.append(f"p2_linear_t{tok}_k{cfg.q_width}_n{hidden}_{rt}")

            if is_gdn_composite:
                assert isinstance(gdn_exec, PyPTOGdnCompositeExecutor)
                gdn_tag = gdn_exec._cfg_tag()
                if mode_name == "prefill":
                    required_pids.append(f"p2_perf_gdn_prefill_comp_t{ct}_{gdn_tag}_{rt}")
                elif gdn_exec.decode_variant == "baseline_7launch":
                    required_pids.extend(
                        [
                            f"p2_linear_t1_k{hidden}_n{qkv_w}_{rt}",
                            f"p2_linear_t1_k{hidden}_n{val_w}_{rt}",
                            f"p2_linear_t1_k{hidden}_n{h_gdn}_{rt}",
                            f"p2_gdn_gated_rmsnorm_{gdn_tag}_t1_{o_dt}_{rt}",
                            f"p2_linear_t1_k{val_w}_n{hidden}_{rt}",
                        ]
                    )
                    dr, dc = _check_spec("gdn_decode_step_kernel", (1,))
                    add_reg += dr
                    add_cids += dc
                else:
                    required_pids.append(
                        f"p2_perf_gdn_dec_{gdn_exec.decode_variant}_{gdn_tag}_{rt}"
                    )
            else:
                required_pids.extend(
                    [
                        f"p2_linear_t{tok}_k{hidden}_n{qkv_w}_{rt}",
                        f"p2_linear_t{tok}_k{hidden}_n{val_w}_{rt}",
                        f"p2_linear_t{tok}_k{hidden}_n{h_gdn}_{rt}",
                        f"p2_gdn_gated_rmsnorm_t{tok}_h{h_gdn}_d{dv}_eps{eps_id}_{o_dt}_{rt}",
                        f"p2_linear_t{tok}_k{val_w}_n{hidden}_{rt}",
                    ]
                )
                if mode_name == "prefill":
                    for kname, prefix, extra in (
                        ("gdn_prefill_conv_norm_gate", (ct,), "dynamic_valid_t=1"),
                        ("gdn_delta_rule_prefill", (ct,), None),
                    ):
                        dr, dc = _check_spec(kname, prefix, extra_contains=extra)
                        add_reg += dr
                        add_cids += dc
                else:
                    dr, dc = _check_spec("gdn_decode_step_kernel", (1,))
                    add_reg += dr
                    add_cids += dc

            if is_attn_composite:
                dr, dc = _check_spec(
                    f"attn_composite_{mode_name}",
                    (tok, max_seq),
                )
                add_reg += dr
                add_cids += dc
            elif mode_name == "prefill":
                for kname, prefix, extra in (
                    ("attn_qk_norm_rope_kv_prefill", (ct, max_seq), None),
                    ("attn_causal_gqa_gate_prefill", (ct, max_seq), None),
                ):
                    dr, dc = _check_spec(kname, prefix, extra_contains=extra)
                    add_reg += dr
                    add_cids += dc
            else:
                for kname, prefix in (
                    ("attn_qk_norm_rope_kv_decode", (1, max_seq)),
                    ("attn_causal_gqa_gate_decode", (1, max_seq)),
                ):
                    dr, dc = _check_spec(kname, prefix)
                    add_reg += dr
                    add_cids += dc

        for pid in dict.fromkeys(required_pids):
            dr, dc = _check_pid(pid)
            add_reg += dr
            add_cids += dc
        return add_reg, add_cids

    def _estimate_additional_callables(
        self,
        *,
        max_seq: int,
        need_prefill: bool,
        need_decode: bool,
        include_batched_lm_head: bool = False,
        include_embed_valid_t: bool = False,
    ) -> int:
        add_reg, _ = self._estimate_callable_delta(
            max_seq=max_seq,
            need_prefill=need_prefill,
            need_decode=need_decode,
            include_batched_lm_head=include_batched_lm_head,
            include_embed_valid_t=include_embed_valid_t,
        )
        return add_reg

    def _enforce_callable_budget(
        self,
        *,
        max_seq: int,
        need_prefill: bool,
        need_decode: bool,
        include_batched_lm_head: bool = False,
        include_embed_valid_t: bool = False,
    ) -> None:
        status = self._backend.callable_resource_status()
        active = int(status["active_registered_handles"] or 0)
        occupied = status["worker_occupied_cids"]
        add_reg, add_new_cids = self._estimate_callable_delta(
            max_seq=max_seq,
            need_prefill=need_prefill,
            need_decode=need_decode,
            include_batched_lm_head=include_batched_lm_head,
            include_embed_valid_t=include_embed_valid_t,
        )
        if active >= MAX_REGISTERED_CALLABLE_IDS or (active + add_reg) >= MAX_REGISTERED_CALLABLE_IDS:
            raise CompilationError(
                f"Callable budget exceeded: active_registered_handles={active} "
                f"+ additional={add_reg} >= MAX_REGISTERED_CALLABLE_IDS="
                f"{MAX_REGISTERED_CALLABLE_IDS} (max_seq={max_seq})"
            )
        if occupied is not None and (
            occupied >= MAX_REGISTERED_CALLABLE_IDS
            or (occupied + add_new_cids) >= MAX_REGISTERED_CALLABLE_IDS
        ):
            raise CompilationError(
                f"Worker CID budget exceeded: worker_occupied_cids={occupied} "
                f"+ additional_new_cids={add_new_cids} >= MAX_REGISTERED_CALLABLE_IDS="
                f"{MAX_REGISTERED_CALLABLE_IDS} (max_seq={max_seq})"
            )

    def _assert_callable_budget_after_prepare(self) -> None:
        status = self._backend.callable_resource_status()
        active = int(status["active_registered_handles"] or 0)
        occupied = status["worker_occupied_cids"]
        if active >= MAX_REGISTERED_CALLABLE_IDS:
            raise CompilationError(
                f"Registered callable count {active} violates MAX_REGISTERED_CALLABLE_IDS={MAX_REGISTERED_CALLABLE_IDS}"
            )
        if occupied is not None and occupied >= MAX_REGISTERED_CALLABLE_IDS:
            raise CompilationError(
                f"Worker occupied CID count {occupied} violates MAX_REGISTERED_CALLABLE_IDS={MAX_REGISTERED_CALLABLE_IDS}"
            )

    def alloc_state(self, *, max_seq: int | None = None) -> HybridDeviceState:
        """Allocate a resident device state for one request (48 GDN + 16 KV)."""
        self._require_open()
        ms = self._max_seq if max_seq is None else max_seq
        if isinstance(ms, bool) or not isinstance(ms, int) or ms < MIN_P2_MAX_SEQ:
            raise ValueError(f"max_seq must be an int >= {MIN_P2_MAX_SEQ}, got {ms!r}")
        if ms > self._config.max_position_embeddings:
            raise ValueError(
                f"max_seq ({ms}) exceeds max_position_embeddings ({self._config.max_position_embeddings})"
            )
        if self._decoder_runner.use_layer_composite:
            layer_comp = self._decoder_runner.layer_composite_executor
            already_has_ms = layer_comp is not None and (
                (ms in layer_comp._attn_decode_progs and layer_comp._attn_decode_progs[ms].is_registered)
                or (
                    ms in layer_comp._attn_prefill_progs
                    and layer_comp._attn_prefill_progs[ms].is_registered
                )
            )
            if self._llla_executor is not None:
                already_has_ms = already_has_ms or self._llla_executor.has_decode_programs(max_seq=ms)
        else:
            attn_runner = self._decoder_runner._attn_runner
            already_has_ms = attn_runner is not None and (
                attn_runner.block.has_decode_programs(max_seq=ms)
                or attn_runner.block.has_prefill_programs(chunk_tokens=self._chunk_tokens, max_seq=ms)
            )
        if not already_has_ms:
            self._enforce_callable_budget(
                max_seq=ms,
                need_prefill=False,
                need_decode=True,
                include_batched_lm_head=False,
            )
        return self._decoder_runner.alloc_model_state(self._config.layer_types, max_seq=ms)

    def free_state(self, state: HybridDeviceState) -> None:
        """Release all device buffers owned by `state`."""
        self._decoder_runner.free_model_state(state)

    def alloc_slot_state_pool(
        self,
        max_slots: int,
        *,
        max_seq: int | None = None,
    ) -> ContiguousSlotStatePool:
        """Allocate contiguous `[max_slots, ...]` state pools for true batched decode."""
        self._require_open()
        ms = self._max_seq if max_seq is None else max_seq
        return ContiguousSlotStatePool(self._backend, self._config, max_slots=max_slots, max_seq=ms)

    def prepare_batched_decode(
        self,
        *,
        max_slots: int,
        max_seq: int | None = None,
    ) -> PyPTOBatchedLLLAExecutor:
        """Compile and register P5.2 batched LLLA decode & batched fused head programs."""
        self._require_open()
        validate_batched_max_slots(max_slots)
        ms = self._max_seq if max_seq is None else max_seq
        if isinstance(ms, bool) or not isinstance(ms, int) or ms < MIN_P2_MAX_SEQ:
            raise ValueError(f"max_seq must be an int >= {MIN_P2_MAX_SEQ}, got {ms!r}")
        if self._runtime != "percounter":
            raise CompilationError(
                f"Batched LLLA decode requires runtime='percounter', got {self._runtime!r}"
            )
        if not self._decoder_runner.use_layer_composite:
            raise CompilationError("Batched LLLA decode requires use_layer_composite=True")
        partition_llla_blocks(self._config.layer_types)

        key = (int(max_slots), int(ms))
        existing = self._batched_llla_executors.get(key)
        if existing is not None:
            existing.prepare(max_seq=ms)
            self._token_io.prepare(include_batched_lm_head=False, include_embed_valid_t=True)
            return existing

        backend_programs = getattr(self._backend, "_programs", {})
        needed_pids = (
            f"p2_vt_embed_tokens_v{self._config.vocab_size}_h{self._config.hidden_size}",
            batched_llla_block_program_id(self._config, max_slots=max_slots, max_seq=ms, runtime=self._runtime),
            batched_fused_head_program_id(
                self._config,
                max_slots=max_slots,
                out_dtype=self._token_io.out_dtype,
                runtime=self._runtime,
            ),
        )
        add_reg = 0
        for pid in needed_pids:
            rec = backend_programs.get(pid)
            reg = None if rec is None else getattr(rec, "registration_handle", None)
            if not (reg is not None and not bool(getattr(reg, "closed", False))):
                add_reg += 1
        status = self._backend.callable_resource_status()
        active = int(status["active_registered_handles"] or 0)
        if active + add_reg >= MAX_REGISTERED_CALLABLE_IDS:
            raise CompilationError(
                f"Callable budget exceeded preparing batched decode: active={active} + {add_reg} "
                f">= MAX_REGISTERED_CALLABLE_IDS={MAX_REGISTERED_CALLABLE_IDS}"
            )

        t0 = time.perf_counter()
        self._token_io.prepare(include_batched_lm_head=False, include_embed_valid_t=True)
        bexec = PyPTOBatchedLLLAExecutor(
            self._backend,
            self._config,
            max_slots=max_slots,
            max_seq=ms,
            runtime=self._runtime,
            lm_head_out_dtype=self._token_io.out_dtype,
            owns_backend=False,
        )
        bexec.prepare(max_seq=ms)
        self._batched_llla_executors[key] = bexec
        self._compile_and_register_time_ms += (time.perf_counter() - t0) * 1000.0
        self._assert_callable_budget_after_prepare()
        return bexec

    def _ensure_default_state(self) -> HybridDeviceState:
        if self._default_state is None:
            self._default_state = self.alloc_state(max_seq=self._max_seq)
        return self._default_state

    def _resolve_state(self, state: HybridDeviceState | None) -> HybridDeviceState:
        target = self._ensure_default_state() if state is None else state
        if target.config != self._config:
            raise ValueError("HybridDeviceState config does not match runner config")
        if target.layer_types != self._config.layer_types:
            raise ValueError("HybridDeviceState layer_types do not match runner config")
        return target

    def prepare(
        self,
        *,
        prefill: bool = True,
        decode: bool = True,
        include_batched_lm_head: bool = False,
    ) -> None:
        """Compile & register all shared callables (`<= 33` core) and allocate resident state."""
        self._require_open()
        include_embed_vt = bool(prefill)
        self._enforce_callable_budget(
            max_seq=self._max_seq,
            need_prefill=prefill,
            need_decode=decode,
            include_batched_lm_head=include_batched_lm_head,
            include_embed_valid_t=include_embed_vt,
        )
        t0 = time.perf_counter()
        self._decoder_runner.prepare(prefill=prefill, decode=decode, max_seq=self._max_seq)
        if decode and self._llla_executor is not None:
            self._llla_executor.prepare(max_seq=self._max_seq)
        self._token_io.prepare(
            include_batched_lm_head=include_batched_lm_head,
            include_embed_valid_t=include_embed_vt,
        )
        if decode:
            self._ensure_token_ids_buf(1)
        if prefill:
            self._ensure_token_ids_buf(self._chunk_tokens)
        self._ensure_default_state()
        self._compile_and_register_time_ms += (time.perf_counter() - t0) * 1000.0
        self._prepared = True
        self._assert_callable_budget_after_prepare()

    def check_hbm_preflight(self) -> LiveHbmInfo | None:
        """Verify live free HBM on target NPU suffices for resident weights + states + margin."""
        self._require_open()
        info = self._query_live_hbm()
        if info is None:
            return None
        if info.health.upper() != "OK":
            raise BackendError(
                f"Target NPU {info.physical_device_id} ({info.device_model}) health is {info.health!r} (expected 'OK')"
            )
        weights_bytes = self._theoretical_weights_bytes()
        conv_b, rec_b, kv_b = self._theoretical_state_breakdown_bytes()
        ws_bytes = SharedActivationWorkspaceSpec.from_config(
            self._config, max_tokens=self._chunk_tokens
        ).total_bytes()
        pending_state = 0 if self._default_state is not None else (conv_b + rec_b + kv_b)
        pending_ws = 0 if self._prepared else ws_bytes
        required_bytes = weights_bytes + pending_state + pending_ws
        needed_total = required_bytes + self._hbm_safety_margin_bytes
        if info.free_bytes < needed_total:
            raise BackendError(
                f"Insufficient live HBM on NPU {info.physical_device_id} ({info.device_model}): "
                f"free={info.free_bytes / (1024**3):.2f} GiB < "
                f"required_resident={required_bytes / (1024**3):.2f} GiB + "
                f"safety_margin={self._hbm_safety_margin_bytes / (1024**3):.2f} GiB "
                f"(= {needed_total / (1024**3):.2f} GiB)"
            )
        return info

    def _validate_resident_model_weights(self, res_weights: ResidentModelWeights) -> None:
        cfg = self._config
        for name, handle, exp_shape in (
            ("embed_tokens", res_weights.embed_tokens, (cfg.vocab_size, cfg.hidden_size)),
            ("final_norm", res_weights.final_norm, (cfg.hidden_size,)),
            ("lm_head", res_weights.lm_head, (cfg.vocab_size, cfg.hidden_size)),
        ):
            if not isinstance(handle, BufferHandle):
                raise TypeError(f"{name} must be BufferHandle, got {type(handle).__name__}")
            self._backend._require_live_buffer(handle)
            if tuple(handle.shape) != exp_shape or normalize_dtype_name(handle.dtype) != "bf16":
                raise UnsupportedShapeError(
                    f"{name} must have shape {exp_shape} and dtype 'bf16', "
                    f"got shape={tuple(handle.shape)} dtype={handle.dtype!r}"
                )
        if len(res_weights.layers) != cfg.num_hidden_layers:
            raise ValueError(
                f"ResidentModelWeights has {len(res_weights.layers)} layers, "
                f"expected {cfg.num_hidden_layers}"
            )
        for idx, (ltype, lw) in enumerate(zip(cfg.layer_types, res_weights.layers)):
            if ltype == "linear_attention":
                if not isinstance(lw, ResidentGdnLayerWeights):
                    raise TypeError(
                        f"Layer {idx} expects ResidentGdnLayerWeights, got {type(lw).__name__}"
                    )
            else:
                if not isinstance(lw, ResidentAttnLayerWeights):
                    raise TypeError(
                        f"Layer {idx} expects ResidentAttnLayerWeights, got {type(lw).__name__}"
                    )
            for norm_name, nh in (
                (f"layer_{idx}.input_layernorm", lw.norms.input_layernorm),
                (f"layer_{idx}.post_attention_layernorm", lw.norms.post_attention_layernorm),
            ):
                if not isinstance(nh, BufferHandle):
                    raise TypeError(f"{norm_name} must be BufferHandle, got {type(nh).__name__}")
                self._backend._require_live_buffer(nh)
                if tuple(nh.shape) != (cfg.hidden_size,) or normalize_dtype_name(nh.dtype) != "bf16":
                    raise UnsupportedShapeError(
                        f"{norm_name} must have shape {(cfg.hidden_size,)} and dtype 'bf16'"
                    )
            for mlp_name, mh in (
                (f"layer_{idx}.mlp.gate_proj", lw.mlp.gate_proj),
                (f"layer_{idx}.mlp.up_proj", lw.mlp.up_proj),
                (f"layer_{idx}.mlp.down_proj", lw.mlp.down_proj),
            ):
                if not isinstance(mh, BufferHandle):
                    raise TypeError(f"{mlp_name} must be BufferHandle, got {type(mh).__name__}")
                self._backend._require_live_buffer(mh)
            _validate_resident_mlp_weights(lw.mlp, cfg)
            if isinstance(lw, ResidentGdnLayerWeights):
                _validate_resident_gdn_weights(lw.linear_attn, cfg.gdn_config)
                for handle in lw.linear_attn.all_handles():
                    self._backend._require_live_buffer(handle)
            else:
                validate_attn_weight_handles(lw.self_attn, cfg)
                for handle in lw.self_attn.all_handles():
                    self._backend._require_live_buffer(handle)

    def load_weights(
        self,
        weights_or_dir: str | Path | ResidentModelWeights | Qwen38ModelWeights,
        *,
        expected_revision: str | None = QWEN3_8_27B_BF16_REVISION,
        verify_sha256: bool = True,
        validate_full_inventory: bool = True,
    ) -> ResidentModelWeights:
        """Validate and load all 64-layer text weights into resident HBM (with HBM preflight)."""
        self._require_open()
        if isinstance(weights_or_dir, ResidentModelWeights):
            self._validate_resident_model_weights(weights_or_dir)
            if weights_or_dir is self._weights:
                self._weight_load_time_ms = float(weights_or_dir.load_seconds) * 1000.0
                return weights_or_dir
            if self._owns_weights and self._weights is not None:
                keep_handle_ids = {h.handle_id for h in weights_or_dir.all_handles()}
                for old_h in self._weights.all_handles():
                    if old_h.handle_id not in keep_handle_ids and old_h.is_valid:
                        self._backend.free_buffer(old_h)
            self._weights = weights_or_dir
            self._owns_weights = False
            self._weight_load_time_ms = float(weights_or_dir.load_seconds) * 1000.0
            return weights_or_dir

        if isinstance(weights_or_dir, Qwen38ModelWeights):
            if len(weights_or_dir.layers) != self._config.num_hidden_layers:
                raise ValueError(
                    f"weights.layers length ({len(weights_or_dir.layers)}) != "
                    f"num_hidden_layers ({self._config.num_hidden_layers})"
                )
            hbm_before = self.check_hbm_preflight()
            t0 = time.perf_counter()
            res_weights = _alloc_model_weights_from_host(
                self._backend, weights_or_dir, self._config
            )
            if self._owns_weights and self._weights is not None:
                try:
                    free_resident_model_weights(self._backend, self._weights)
                except Exception:
                    free_resident_model_weights(self._backend, res_weights)
                    raise
            self._hbm_before_load = hbm_before
            self._weight_load_time_ms = (time.perf_counter() - t0) * 1000.0
            self._weights = res_weights
            self._owns_weights = True
            self._hbm_after_load = self._query_live_hbm()
            return res_weights

        if not isinstance(weights_or_dir, (str, Path)):
            raise TypeError(
                "weights_or_dir must be Path/str, Qwen38ModelWeights, or ResidentModelWeights, "
                f"got {type(weights_or_dir).__name__}"
            )

        wdir = Path(weights_or_dir)
        if not wdir.is_dir():
            raise FileNotFoundError(f"Weights directory not found: {wdir}")
        loader = StreamingCheckpointLoader(
            wdir,
            self._config,
            expected_revision=expected_revision,
            verify_cached_sha256=verify_sha256,
        )
        loader._ensure_indexed()
        if validate_full_inventory:
            loader.validate_full_text_inventory()

        hbm_before = self.check_hbm_preflight()
        self._hbm_before_load = hbm_before

        # Free previously owned resident weights only after pre-validation and HBM preflight pass,
        # so 50 GiB reloads do not exceed 128 GiB HBM while preserving weights on preflight failure.
        if self._owns_weights and self._weights is not None:
            free_resident_model_weights(self._backend, self._weights)
            self._weights = None
            self._owns_weights = False

        t0 = time.perf_counter()
        res_weights = loader.stream_model_to_device(
            self._backend,
            validate_full_inventory=validate_full_inventory,
        )
        self._weight_load_time_ms = (time.perf_counter() - t0) * 1000.0
        self._weights = res_weights
        self._owns_weights = True
        self._hbm_after_load = self._query_live_hbm()
        return res_weights

    def _require_weights(self) -> ResidentModelWeights:
        if self._weights is None:
            raise BackendError("Model weights not loaded; call load_weights() before inference")
        return self._weights

    def _validate_and_check_state_capacity(
        self,
        state: HybridDeviceState,
        add_tokens: int,
    ) -> None:
        if not state.is_valid:
            raise RuntimeError(
                f"Request state is invalidated ({state.invalid_reason or 'error'}); "
                "call reset() before reuse"
            )
        weights = self._require_weights()
        if len(weights.layers) != len(state.layer_types):
            state.is_valid = False
            state.invalid_reason = (
                f"layer count mismatch: {len(weights.layers)} != {len(state.layer_types)}"
            )
            raise RuntimeError(state.invalid_reason)
        for handle in state.all_handles():
            if not handle.is_valid:
                state.is_valid = False
                state.invalid_reason = f"state BufferHandle {handle.handle_id!r} invalidated"
                raise RuntimeError(state.invalid_reason)
        if state.seq_pos + add_tokens > state.max_seq:
            state.is_valid = False
            state.invalid_reason = (
                f"capacity overflow: seq_pos={state.seq_pos} + add={add_tokens} > max_seq={state.max_seq}"
            )
            raise ValueError(state.invalid_reason)

    def _run_chunk_device(
        self,
        chunk_ids: torch.Tensor,
        weights: ResidentModelWeights,
        state: HybridDeviceState,
        *,
        valid_t: int | None = None,
        compute_logits: bool,
        all_logits_in_chunk: bool,
        capture_layer_outputs: bool,
    ) -> tuple[
        torch.Tensor | None,
        dict[int, torch.Tensor] | None,
        dict[str, float],
        int,
        int,
        int,
        int,
        int,
        dict[str, StraceAggregate],
        dict[str, int],
    ]:
        chunk_t = int(chunk_ids.shape[0])
        if chunk_t not in (1, self._chunk_tokens):
            raise ValueError(f"Internal chunk size must be 1 or {self._chunk_tokens}, got {chunk_t}")
        eff_valid_t = chunk_t if valid_t is None else valid_t
        if isinstance(eff_valid_t, bool) or not isinstance(eff_valid_t, int) or not (1 <= eff_valid_t <= chunk_t):
            raise UnsupportedShapeError(
                f"valid_t must be in [1, {chunk_t}], got {eff_valid_t!r}"
            )

        cfg = self._config
        mlp_norm = self._decoder_runner.mlp_norm_runner
        ws = self._decoder_runner._ensure_activation_buffers(chunk_t)
        ids_buf = self._ensure_token_ids_buf(chunk_t)

        t_lm_emb = 0.0
        s_lm_emb = StraceAggregate()
        l_lm_emb = 0

        pre_stats = self._backend.stats()
        pre_runs = self._backend.run_count
        strace_on = self._backend.strace_active

        # 1. Embed token chunk directly into ws.hidden on device.
        t_stage = time.perf_counter()
        s0 = self._backend.strace_snapshot() if strace_on else None
        r0 = self._backend.run_count
        ids_i32 = chunk_ids.to(dtype=torch.int32).contiguous()
        self._backend.copy_h2d(ids_buf, ids_i32)
        self._token_io.embed_tokens(
            ids_buf,
            weights.embed_tokens,
            valid_t=eff_valid_t if (chunk_t > 1 or valid_t is not None) else None,
            out=ws.hidden,
            return_device_buffer=True,
        )
        t_lm_emb += (time.perf_counter() - t_stage) * 1000.0
        l_lm_emb += self._backend.run_count - r0
        if s0 is not None:
            s_lm_emb = _add_strace_agg(s_lm_emb, self._backend.strace_snapshot().diff(s0))

        # 2. All Decoder Layers strictly resident on device.
        use_llla_fast_decode = (
            self._llla_executor is not None
            and chunk_t == 1
            and eff_valid_t == 1
            and not capture_layer_outputs
        )
        if use_llla_fast_decode:
            assert self._llla_executor is not None
            t_blk = time.perf_counter()
            s0 = self._backend.strace_snapshot() if strace_on else None
            r0 = self._backend.run_count
            cur_buf, layer_res = self._llla_executor.forward_llla_blocks_resident(
                ws.hidden,
                weights.layers,
                state,
                advance_seq_pos=True,
            )
            t_gdn = (time.perf_counter() - t_blk) * 1000.0
            t_attn = 0.0
            t_ffn = 0.0
            t_norm_res = 0.0
            s_gdn = self._backend.strace_snapshot().diff(s0) if s0 is not None else StraceAggregate()
            s_attn = StraceAggregate()
            s_ffn = StraceAggregate()
            s_norm_res = StraceAggregate()
            l_gdn = self._backend.run_count - r0
            l_attn = 0
            l_ffn = 0
            l_norm_res = 0
            captured = None
            inter_h2d = int(layer_res.metadata["inter_layer_h2d_bytes"])
            inter_d2h = int(layer_res.metadata["inter_layer_d2h_bytes"])
        else:
            layer_obs = _QwenRunnerLayerObserver(self._backend)
            cur_buf, captured, layer_res = self._decoder_runner.forward_layers_resident(
                ws.hidden,
                weights.layers,
                state,
                valid_tokens=eff_valid_t,
                physical_capacity=chunk_t,
                out_buf=None,
                capture_layer_outputs=capture_layer_outputs,
                observer=layer_obs,
                fuse_mlp_residual=False,
            )
            t_gdn = layer_obs.t_gdn
            t_attn = layer_obs.t_attn
            t_ffn = layer_obs.t_ffn
            t_norm_res = layer_obs.t_norm_res
            s_gdn = layer_obs.s_gdn
            s_attn = layer_obs.s_attn
            s_ffn = layer_obs.s_ffn
            s_norm_res = layer_obs.s_norm_res
            l_gdn = layer_obs.l_gdn
            l_attn = layer_obs.l_attn
            l_ffn = layer_obs.l_ffn
            l_norm_res = layer_obs.l_norm_res
            inter_h2d = int(layer_res.metadata["inter_layer_h2d_bytes"])
            inter_d2h = int(layer_res.metadata["inter_layer_d2h_bytes"])

        # 3. Final RMSNorm + LM Head (only on requested rows).
        logits_out: torch.Tensor | None = None
        if compute_logits:
            use_all = bool(all_logits_in_chunk and eff_valid_t > 1)
            if use_llla_fast_decode and not use_all:
                assert self._llla_executor is not None
                t_s = time.perf_counter()
                s0 = self._backend.strace_snapshot() if strace_on else None
                r0 = self._backend.run_count
                raw_logits, _ = self._llla_executor.fused_final_norm_lm_head(
                    cur_buf,
                    weights.final_norm,
                    weights.lm_head,
                    return_device_buffer=False,
                )
                if not isinstance(raw_logits, torch.Tensor):
                    raw_logits = torch.as_tensor(raw_logits)
                logits_out = raw_logits.detach().cpu()
                t_lm_emb += (time.perf_counter() - t_s) * 1000.0
                l_lm_emb += self._backend.run_count - r0
                if s0 is not None:
                    s_lm_emb = _add_strace_agg(s_lm_emb, self._backend.strace_snapshot().diff(s0))
            else:
                t_s = time.perf_counter()
                s0 = self._backend.strace_snapshot() if strace_on else None
                r0 = self._backend.run_count
                mlp_norm.rmsnorm_zero_centered(
                    cur_buf,
                    weights.final_norm,
                    out=ws.normed,
                    valid_t=eff_valid_t,
                    zero_centered=cfg.zero_centered_rmsnorm,
                    return_device_buffer=True,
                )
                t_norm_res += (time.perf_counter() - t_s) * 1000.0
                l_norm_res += self._backend.run_count - r0
                if s0 is not None:
                    s_norm_res = _add_strace_agg(s_norm_res, self._backend.strace_snapshot().diff(s0))

                t_s = time.perf_counter()
                s0 = self._backend.strace_snapshot() if strace_on else None
                r0 = self._backend.run_count
                raw_logits, _ = self._token_io.lm_head(
                    ws.normed,
                    weights.lm_head,
                    row_idx=None if use_all else (eff_valid_t - 1),
                    all_tokens=use_all,
                    valid_t=eff_valid_t if (chunk_t > 1 or valid_t is not None) else None,
                    return_device_buffer=False,
                )
                if not isinstance(raw_logits, torch.Tensor):
                    raw_logits = torch.as_tensor(raw_logits)
                logits_out = raw_logits.detach().cpu()
                t_lm_emb += (time.perf_counter() - t_s) * 1000.0
                l_lm_emb += self._backend.run_count - r0
                if s0 is not None:
                    s_lm_emb = _add_strace_agg(s_lm_emb, self._backend.strace_snapshot().diff(s0))

        post_stats = self._backend.stats()
        post_runs = self._backend.run_count
        h2d_delta = int(post_stats.get("h2d_bytes", 0)) - int(pre_stats.get("h2d_bytes", 0))
        d2h_delta = int(post_stats.get("d2h_bytes", 0)) - int(pre_stats.get("d2h_bytes", 0))
        launches = post_runs - pre_runs

        timings = {
            "gdn_ms": t_gdn,
            "full_attn_ms": t_attn,
            "ffn_ms": t_ffn,
            "norm_residual_ms": t_norm_res,
            "lm_head_embed_argmax_ms": t_lm_emb,
        }
        comp_strace = {
            "gdn": s_gdn,
            "full_attn": s_attn,
            "ffn": s_ffn,
            "norm_residual": s_norm_res,
            "lm_head_embed": s_lm_emb,
        }
        comp_launches = {
            "gdn": l_gdn,
            "full_attn": l_attn,
            "ffn": l_ffn,
            "norm_residual": l_norm_res,
            "lm_head_embed": l_lm_emb,
        }
        return (
            logits_out,
            captured,
            timings,
            h2d_delta,
            d2h_delta,
            inter_h2d,
            inter_d2h,
            launches,
            comp_strace,
            comp_launches,
        )

    def prefill(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        state: HybridDeviceState | None = None,
        return_all_logits: bool = False,
        capture_layer_outputs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run device-resident prefill for arbitrary length `T` and return `[1, V]` or `[T, V]` logits."""
        self._require_open()
        weights = self._require_weights()
        target_state = self._resolve_state(state)

        try:
            ids_list = _coerce_token_id_list(token_ids, self._config.vocab_size)
        except Exception as exc:
            target_state.is_valid = False
            target_state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

        seq_len = len(ids_list)
        self._validate_and_check_state_capacity(target_state, seq_len)

        ct = self._chunk_tokens
        plan = plan_tail_prefill_chunks(seq_len, physical_capacity=ct)
        need_batched_lm_head = bool(
            return_all_logits
            and any(c.valid_t >= self._token_io._lm_head_batch_tokens for c in plan.chunks)
        )
        self._enforce_callable_budget(
            max_seq=target_state.max_seq,
            need_prefill=True,
            need_decode=False,
            include_batched_lm_head=need_batched_lm_head,
            include_embed_valid_t=True,
        )
        self._decoder_runner.prepare_prefill(max_seq=target_state.max_seq)
        self._token_io.prepare(
            include_batched_lm_head=need_batched_lm_head,
            include_embed_valid_t=True,
        )
        self._ensure_token_ids_buf(ct)
        self._prepared = True
        self._assert_callable_budget_after_prepare()

        ids_t = torch.tensor(ids_list, dtype=torch.int32)
        ids_padded = torch.zeros((ct,), dtype=torch.int32)

        t0 = time.perf_counter()
        logits_parts: list[torch.Tensor] = []
        layer_chunks: dict[int, list[torch.Tensor]] | None = (
            {i: [] for i in range(self._config.num_hidden_layers)}
            if capture_layer_outputs
            else None
        )
        total_h2d = 0
        total_d2h = 0
        total_inter_h2d = 0
        total_inter_d2h = 0
        total_launches = 0
        pref_comp_t: dict[str, float] = {
            "gdn_ms": 0.0,
            "full_attn_ms": 0.0,
            "ffn_ms": 0.0,
            "norm_residual_ms": 0.0,
            "lm_head_embed_argmax_ms": 0.0,
        }
        pref_comp_s: dict[str, StraceAggregate] = {
            "gdn": StraceAggregate(),
            "full_attn": StraceAggregate(),
            "ffn": StraceAggregate(),
            "norm_residual": StraceAggregate(),
            "lm_head_embed": StraceAggregate(),
        }
        pref_comp_l: dict[str, int] = {
            "gdn": 0,
            "full_attn": 0,
            "ffn": 0,
            "norm_residual": 0,
            "lm_head_embed": 0,
        }
        pref_strace_start = (
            self._backend.strace_snapshot() if self._backend.strace_active else None
        )

        try:
            for chunk in plan.chunks:
                if chunk.valid_t < ct:
                    ids_padded.zero_()
                ids_padded[: chunk.valid_t].copy_(
                    ids_t[chunk.offset : chunk.offset + chunk.valid_t]
                )
                need_logits = return_all_logits or chunk.is_last
                (
                    c_logits,
                    c_layers,
                    c_timings,
                    h2d_b,
                    d2h_b,
                    ih2d,
                    id2h,
                    launches,
                    c_strace,
                    c_launches,
                ) = self._run_chunk_device(
                    ids_padded,
                    weights,
                    target_state,
                    valid_t=chunk.valid_t,
                    compute_logits=need_logits,
                    all_logits_in_chunk=return_all_logits,
                    capture_layer_outputs=capture_layer_outputs,
                )
                total_h2d += h2d_b
                total_d2h += d2h_b
                total_inter_h2d += ih2d
                total_inter_d2h += id2h
                total_launches += launches
                for k, v in c_timings.items():
                    pref_comp_t[k] = pref_comp_t.get(k, 0.0) + v
                for k, s_val in c_strace.items():
                    pref_comp_s[k] = _add_strace_agg(pref_comp_s[k], s_val)
                for k, l_val in c_launches.items():
                    pref_comp_l[k] = pref_comp_l.get(k, 0) + l_val
                if need_logits and c_logits is not None:
                    logits_parts.append(c_logits)
                if layer_chunks is not None and c_layers is not None:
                    for l_idx, l_t in c_layers.items():
                        layer_chunks[l_idx].append(l_t)

            final_logits = (
                torch.cat(logits_parts, dim=0)
                if return_all_logits and len(logits_parts) > 1
                else logits_parts[-1]
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pref_strace_delta = (
                self._backend.strace_snapshot().diff(pref_strace_start)
                if pref_strace_start is not None
                else StraceAggregate()
            )
            self._last_prefill_ms = elapsed_ms
            self._last_prefill_tokens = seq_len
            self._last_prefill_num_chunks = plan.num_chunks
            self._last_prefill_tail_decode_steps = plan.tail_decode_steps
            self._last_prefill_h2d_bytes = total_h2d
            self._last_prefill_d2h_bytes = total_d2h
            self._last_prefill_host_launches = total_launches
            self._last_prefill_strace = pref_strace_delta
            self._last_prefill_comp_timings = pref_comp_t
            self._last_prefill_comp_strace = pref_comp_s
            self._last_prefill_comp_launches = pref_comp_l
            self._inter_layer_h2d_bytes += total_inter_h2d
            self._inter_layer_d2h_bytes += total_inter_d2h

            layer_outputs: dict[int, torch.Tensor] | None = None
            if layer_chunks is not None:
                layer_outputs = {
                    l_idx: (torch.cat(parts, dim=0) if len(parts) > 1 else parts[0])
                    for l_idx, parts in layer_chunks.items()
                }
            self._last_layer_outputs = layer_outputs

            stats = self._backend.stats()
            pref_dev_ms = (
                pref_strace_delta.device_wall_us / 1000.0
                if pref_strace_delta.device_wall_count > 0
                else None
            )
            pref_profile = (
                ProfileTrace(
                    steady_state_ms=pref_dev_ms,
                    host_wall_ms=pref_strace_delta.host_wall_us / 1000.0,
                    device_wall_ms=pref_dev_ms,
                    aicore_wall_ms=(
                        pref_strace_delta.aicore_wall_us / 1000.0
                        if pref_strace_delta.aicore_wall_count > 0
                        else None
                    ),
                    effective_ms=(
                        pref_strace_delta.effective_us / 1000.0
                        if pref_strace_delta.effective_count > 0
                        else None
                    ),
                    bind_ms=pref_strace_delta.bind_us / 1000.0,
                    stage_inputs_ms=pref_strace_delta.stage_inputs_us / 1000.0,
                    prepare_execution_ms=pref_strace_delta.prepare_execution_us / 1000.0,
                    runner_run_ms=pref_strace_delta.runner_run_us / 1000.0,
                    orch_ms=(
                        pref_strace_delta.orch_us / 1000.0
                        if pref_strace_delta.orch_count > 0
                        else None
                    ),
                    sched_ms=(
                        pref_strace_delta.sched_us / 1000.0
                        if pref_strace_delta.sched_count > 0
                        else None
                    ),
                    device_init_teardown_ms=(
                        pref_strace_delta.device_init_teardown_us / 1000.0
                        if (pref_strace_delta.effective_count > 0 or pref_strace_delta.aicore_wall_count > 0)
                        else None
                    ),
                    dispatch_overhead_ms=pref_strace_delta.dispatch_overhead_us / 1000.0,
                    sync_wait_ms=(
                        pref_strace_delta.sync_wait_us / 1000.0
                        if pref_strace_delta.runner_run_us > 0.0
                        else None
                    ),
                    invocation_count=pref_strace_delta.invocation_count,
                    task_count=(
                        pref_strace_delta.task_count
                        if pref_strace_delta.task_count_samples > 0
                        else None
                    ),
                    kernel_count=(
                        pref_strace_delta.kernel_count
                        if pref_strace_delta.kernel_count_samples > 0
                        else None
                    ),
                    raw_trace_path=(
                        str(self._backend.strace_log_path)
                        if self._backend.strace_log_path is not None
                        else None
                    ),
                )
                if pref_strace_delta.invocation_count > 0
                else None
            )
            self._last_execution_result = ExecutionResult(
                outputs={"logits": final_logits},
                host_time_ms=elapsed_ms,
                device_time_ms=pref_dev_ms,
                copy_bytes_h2d=total_h2d,
                copy_bytes_d2h=total_d2h,
                metadata={
                    "mode": "qwen3_8_prefill",
                    "seq_len": seq_len,
                    "seq_pos": target_state.seq_pos,
                    "physical_capacity": ct,
                    "num_chunks": plan.num_chunks,
                    "tail_decode_steps": plan.tail_decode_steps,
                    "inter_layer_h2d_bytes": total_inter_h2d,
                    "inter_layer_d2h_bytes": total_inter_d2h,
                    "host_launch_count": total_launches,
                    "registered_callable_count": self.registered_callable_count(),
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
                profile=pref_profile,
            )
            if capture_layer_outputs:
                assert layer_outputs is not None
                return final_logits, layer_outputs
            return final_logits
        except Exception as exc:
            target_state.is_valid = False
            target_state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def prefill_chunk(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        state: HybridDeviceState | None = None,
        compute_logits: bool = True,
    ) -> torch.Tensor | None:
        """Run one chunk (`1 <= T <= chunk_tokens`) of incremental prefill on `state`."""
        self._require_open()
        weights = self._require_weights()
        target_state = self._resolve_state(state)

        try:
            ids_list = _coerce_token_id_list(token_ids, self._config.vocab_size)
        except Exception as exc:
            target_state.is_valid = False
            target_state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

        ct = self._chunk_tokens
        valid_t = len(ids_list)
        if valid_t <= 0 or valid_t > ct:
            raise UnsupportedShapeError(
                f"prefill_chunk expects 1 <= len(token_ids) <= {ct}, got {valid_t}"
            )
        self._validate_and_check_state_capacity(target_state, valid_t)
        self._enforce_callable_budget(
            max_seq=target_state.max_seq,
            need_prefill=True,
            need_decode=False,
            include_batched_lm_head=False,
            include_embed_valid_t=True,
        )
        self._decoder_runner.prepare_prefill(max_seq=target_state.max_seq)
        self._token_io.prepare(
            include_batched_lm_head=False,
            include_embed_valid_t=True,
        )
        self._ensure_token_ids_buf(ct)
        self._prepared = True
        self._assert_callable_budget_after_prepare()

        ids_t = torch.tensor(ids_list, dtype=torch.int32)
        ids_padded = torch.zeros((ct,), dtype=torch.int32)
        ids_padded[:valid_t].copy_(ids_t)
        try:
            c_logits, _, _, _, _, _, _, _, _, _ = self._run_chunk_device(
                ids_padded,
                weights,
                target_state,
                valid_t=valid_t,
                compute_logits=compute_logits,
                all_logits_in_chunk=False,
                capture_layer_outputs=False,
            )
            return c_logits
        except Exception as exc:
            target_state.is_valid = False
            target_state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def copy_state(self, src: HybridDeviceState, dst: HybridDeviceState) -> None:
        """Duplicate resident device buffers and sequence position from `src` to `dst`."""
        self._require_open()
        src_state = self._resolve_state(src)
        dst_state = self._resolve_state(dst)
        if not src_state.is_valid:
            raise BackendError(
                f"Cannot copy from invalidated HybridDeviceState: {src_state.invalid_reason or 'error'}"
            )
        if src_state.config != dst_state.config or src_state.layer_types != dst_state.layer_types:
            raise ValueError("Source and destination HybridDeviceState configs do not match")
        if src_state.max_seq != dst_state.max_seq:
            raise ValueError(
                f"HybridDeviceState max_seq mismatch: {src_state.max_seq} != {dst_state.max_seq}"
            )
        dst_state.is_valid = False
        dst_state.invalid_reason = "copy_state in progress"
        try:
            for map_src, map_dst in (
                (src_state.gdn_conv_states, dst_state.gdn_conv_states),
                (src_state.gdn_recurrent_states, dst_state.gdn_recurrent_states),
                (src_state.attn_k_caches, dst_state.attn_k_caches),
                (src_state.attn_v_caches, dst_state.attn_v_caches),
            ):
                for layer_idx, src_buf in map_src.items():
                    dst_buf = map_dst[layer_idx]
                    self._backend.copy_h2d(dst_buf, self._backend.copy_d2h(src_buf))
        except Exception as exc:
            dst_state.invalid_reason = f"copy_state failed: {type(exc).__name__}: {exc}"
            raise
        dst_state.seq_pos = int(src_state.seq_pos)
        dst_state.is_valid = True
        dst_state.invalid_reason = None

    def decode_step(
        self,
        token_id: int | torch.Tensor,
        *,
        state: HybridDeviceState | None = None,
        capture_layer_outputs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run one device-resident `T=1` decode step and return `[1, vocab_size]` logits."""
        self._require_open()
        weights = self._require_weights()
        target_state = self._resolve_state(state)

        try:
            tid = _coerce_single_token_id(token_id, self._config.vocab_size)
        except Exception as exc:
            target_state.is_valid = False
            target_state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

        self._validate_and_check_state_capacity(target_state, 1)
        self._enforce_callable_budget(
            max_seq=target_state.max_seq,
            need_prefill=False,
            need_decode=True,
            include_batched_lm_head=False,
        )
        self._decoder_runner.prepare_decode(max_seq=target_state.max_seq)
        if self._llla_executor is not None:
            self._llla_executor.prepare(max_seq=target_state.max_seq)
        self._token_io.prepare(include_batched_lm_head=False)
        self._prepared = True
        self._assert_callable_budget_after_prepare()

        t0 = time.perf_counter()
        step_strace_start = (
            self._backend.strace_snapshot() if self._backend.strace_active else None
        )
        try:
            chunk = torch.tensor([tid], dtype=torch.int32)
            (
                logits,
                layer_outputs,
                timings,
                h2d_b,
                d2h_b,
                ih2d,
                id2h,
                launches,
                comp_strace,
                comp_launches,
            ) = self._run_chunk_device(
                chunk,
                weights,
                target_state,
                compute_logits=True,
                all_logits_in_chunk=False,
                capture_layer_outputs=capture_layer_outputs,
            )
            assert logits is not None
            step_ms = (time.perf_counter() - t0) * 1000.0
            step_strace_delta = (
                self._backend.strace_snapshot().diff(step_strace_start)
                if step_strace_start is not None
                else None
            )
            self._decode_acc.record_step(
                step_ms=step_ms,
                gdn_ms=timings["gdn_ms"],
                full_attn_ms=timings["full_attn_ms"],
                ffn_ms=timings["ffn_ms"],
                norm_residual_ms=timings["norm_residual_ms"],
                lm_head_embed_argmax_ms=timings["lm_head_embed_argmax_ms"],
                step_strace=step_strace_delta,
                gdn_strace=comp_strace["gdn"],
                attn_strace=comp_strace["full_attn"],
                ffn_strace=comp_strace["ffn"],
                norm_res_strace=comp_strace["norm_residual"],
                lm_emb_strace=comp_strace["lm_head_embed"],
                gdn_launches=comp_launches["gdn"],
                attn_launches=comp_launches["full_attn"],
                ffn_launches=comp_launches["ffn"],
                norm_res_launches=comp_launches["norm_residual"],
                lm_emb_launches=comp_launches["lm_head_embed"],
            )
            self._last_decode_h2d_bytes = h2d_b
            self._last_decode_d2h_bytes = d2h_b
            self._last_decode_host_launches = launches
            self._inter_layer_h2d_bytes += ih2d
            self._inter_layer_d2h_bytes += id2h
            self._last_layer_outputs = layer_outputs

            stats = self._backend.stats()
            dec_dev_ms = (
                step_strace_delta.device_wall_us / 1000.0
                if step_strace_delta is not None and step_strace_delta.device_wall_count > 0
                else None
            )
            dec_profile = (
                ProfileTrace(
                    steady_state_ms=dec_dev_ms,
                    host_wall_ms=step_strace_delta.host_wall_us / 1000.0,
                    device_wall_ms=dec_dev_ms,
                    aicore_wall_ms=(
                        step_strace_delta.aicore_wall_us / 1000.0
                        if step_strace_delta.aicore_wall_count > 0
                        else None
                    ),
                    effective_ms=(
                        step_strace_delta.effective_us / 1000.0
                        if step_strace_delta.effective_count > 0
                        else None
                    ),
                    bind_ms=step_strace_delta.bind_us / 1000.0,
                    stage_inputs_ms=step_strace_delta.stage_inputs_us / 1000.0,
                    prepare_execution_ms=step_strace_delta.prepare_execution_us / 1000.0,
                    runner_run_ms=step_strace_delta.runner_run_us / 1000.0,
                    orch_ms=(
                        step_strace_delta.orch_us / 1000.0
                        if step_strace_delta.orch_count > 0
                        else None
                    ),
                    sched_ms=(
                        step_strace_delta.sched_us / 1000.0
                        if step_strace_delta.sched_count > 0
                        else None
                    ),
                    device_init_teardown_ms=(
                        step_strace_delta.device_init_teardown_us / 1000.0
                        if (step_strace_delta.effective_count > 0 or step_strace_delta.aicore_wall_count > 0)
                        else None
                    ),
                    dispatch_overhead_ms=step_strace_delta.dispatch_overhead_us / 1000.0,
                    sync_wait_ms=(
                        step_strace_delta.sync_wait_us / 1000.0
                        if step_strace_delta.runner_run_us > 0.0
                        else None
                    ),
                    invocation_count=step_strace_delta.invocation_count,
                    task_count=(
                        step_strace_delta.task_count
                        if step_strace_delta.task_count_samples > 0
                        else None
                    ),
                    kernel_count=(
                        step_strace_delta.kernel_count
                        if step_strace_delta.kernel_count_samples > 0
                        else None
                    ),
                    raw_trace_path=(
                        str(self._backend.strace_log_path)
                        if self._backend.strace_log_path is not None
                        else None
                    ),
                )
                if step_strace_delta is not None and step_strace_delta.invocation_count > 0
                else None
            )
            self._last_execution_result = ExecutionResult(
                outputs={"logits": logits},
                host_time_ms=step_ms,
                device_time_ms=dec_dev_ms,
                copy_bytes_h2d=h2d_b,
                copy_bytes_d2h=d2h_b,
                metadata={
                    "mode": "qwen3_8_decode_t1",
                    "seq_len": 1,
                    "seq_pos": target_state.seq_pos,
                    "inter_layer_h2d_bytes": ih2d,
                    "inter_layer_d2h_bytes": id2h,
                    "host_launch_count": launches,
                    "registered_callable_count": self.registered_callable_count(),
                    "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
                },
                profile=dec_profile,
            )
            if capture_layer_outputs:
                assert layer_outputs is not None
                return logits, layer_outputs
            return logits
        except Exception as exc:
            target_state.is_valid = False
            target_state.invalid_reason = f"{type(exc).__name__}: {exc}"
            raise

    def decode_batch_step(
        self,
        token_ids: Sequence[int],
        slot_ids: Sequence[int],
        seq_positions: Sequence[int],
        *,
        pool: ContiguousSlotStatePool,
    ) -> torch.Tensor:
        """Run one batched T=1 decode step across `1 <= B <= pool.max_slots` slots in 18 launches."""
        self._require_open()
        weights = self._require_weights()
        pool.validate_all_pools_live()
        if pool.config != self._config:
            raise ValueError("ContiguousSlotStatePool config does not match runner config")

        active_b = len(token_ids)
        if active_b <= 0 or active_b > pool.max_slots:
            raise UnsupportedShapeError(
                f"decode_batch_step batch size must be in [1, {pool.max_slots}], got {active_b}"
            )
        if len(slot_ids) != active_b or len(seq_positions) != active_b:
            raise UnsupportedShapeError(
                "token_ids, slot_ids, and seq_positions must have matching lengths"
            )

        vocab = self._config.vocab_size
        tids_list = _coerce_token_id_list(token_ids, vocab)
        sids_list: list[int] = []
        seen_sids: set[int] = set()
        for sid in slot_ids:
            if isinstance(sid, bool) or not isinstance(sid, int) or not (0 <= sid < pool.max_slots):
                raise ValueError(f"slot_id must be int in [0, {pool.max_slots}), got {sid!r}")
            if sid in seen_sids:
                raise ValueError(f"Duplicate slot_id {sid} in decode_batch_step")
            seen_sids.add(sid)
            sids_list.append(sid)

        spos_list: list[int] = []
        for sp in seq_positions:
            if isinstance(sp, bool) or not isinstance(sp, int) or not (0 <= sp < pool.max_seq):
                raise ValueError(f"seq_pos must be int in [0, {pool.max_seq}), got {sp!r}")
            spos_list.append(sp)

        bexec = self.prepare_batched_decode(max_slots=pool.max_slots, max_seq=pool.max_seq)
        io = bexec.ensure_io_buffers()

        mb = pool.max_slots
        pad_tids = torch.zeros((mb,), dtype=torch.int32)
        pad_sids = torch.zeros((mb,), dtype=torch.int32)
        pad_spos = torch.zeros((mb,), dtype=torch.int32)
        pad_tids[:active_b].copy_(torch.tensor(tids_list, dtype=torch.int32))
        pad_sids[:active_b].copy_(torch.tensor(sids_list, dtype=torch.int32))
        pad_spos[:active_b].copy_(torch.tensor(spos_list, dtype=torch.int32))

        pre_stats = self._backend.stats()
        pre_runs = self._backend.run_count
        self._backend.copy_h2d(io.token_ids, pad_tids)
        self._backend.copy_h2d(io.slot_ids, pad_sids)
        self._backend.copy_h2d(io.seq_positions, pad_spos)

        self._token_io.embed_tokens(
            io.token_ids,
            weights.embed_tokens,
            valid_t=active_b,
            out=io.hidden_a,
            return_device_buffer=True,
        )
        cur_buf, llla_res = bexec.forward_batched_llla_blocks(
            io.hidden_a,
            weights.layers,
            pool,
            slot_ids_buf=io.slot_ids,
            seq_positions_buf=io.seq_positions,
            active_b=active_b,
        )
        logits_batch, _ = bexec.fused_final_norm_lm_head_batched(
            cur_buf,
            weights.final_norm,
            weights.lm_head,
            active_b=active_b,
            return_device_buffer=False,
        )
        if not isinstance(logits_batch, torch.Tensor):
            logits_batch = torch.as_tensor(logits_batch)
        logits_cpu = logits_batch.detach().cpu()

        post_stats = self._backend.stats()
        self._last_decode_h2d_bytes = int(post_stats.get("h2d_bytes", 0)) - int(
            pre_stats.get("h2d_bytes", 0)
        )
        self._last_decode_d2h_bytes = int(post_stats.get("d2h_bytes", 0)) - int(
            pre_stats.get("d2h_bytes", 0)
        )
        self._last_decode_host_launches = self._backend.run_count - pre_runs
        self._inter_layer_h2d_bytes += int(llla_res.metadata["inter_layer_h2d_bytes"])
        self._inter_layer_d2h_bytes += int(llla_res.metadata["inter_layer_d2h_bytes"])
        return logits_cpu

    def generate(
        self,
        prompt_ids: Sequence[int] | torch.Tensor,
        max_new_tokens: int = 32,
        *,
        state: HybridDeviceState | None = None,
        eos_token_ids: Sequence[int] | None = None,
    ) -> list[int]:
        """Run single-request greedy `argmax` generation (`prefill` + autoregressive `decode_step`)."""
        self._require_open()
        self._require_weights()
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be a non-negative int, got {max_new_tokens!r}")
        if max_new_tokens == 0:
            target_state = self._resolve_state(state)
            _coerce_token_id_list(prompt_ids, self._config.vocab_size)
            self._validate_and_check_state_capacity(target_state, 0)
            return []

        eos_set = set(
            self._config.eos_token_ids if eos_token_ids is None else eos_token_ids
        )
        logits = self.prefill(
            prompt_ids,
            state=state,
            return_all_logits=False,
            capture_layer_outputs=False,
        )
        assert isinstance(logits, torch.Tensor)
        next_tok = deterministic_argmax(logits)
        generated: list[int] = [next_tok]
        if next_tok in eos_set:
            return generated

        for _ in range(1, max_new_tokens):
            step_logits = self.decode_step(
                next_tok,
                state=state,
                capture_layer_outputs=False,
            )
            assert isinstance(step_logits, torch.Tensor)
            t_sel = time.perf_counter()
            next_tok = deterministic_argmax(step_logits)
            argmax_ms = (time.perf_counter() - t_sel) * 1000.0
            self._decode_acc.record_selection_ms(argmax_ms)
            generated.append(next_tok)
            if next_tok in eos_set:
                break
        return generated

    def reset(self, state: HybridDeviceState | None = None) -> None:
        """Zero all device state buffers (`48` GDN states + `16` KV caches) and restore validity."""
        self._require_open()
        target = self._resolve_state(state)
        self._decoder_runner.reset_model_state(target)
        self._last_layer_outputs = None

    def snapshot_state(
        self,
        state: HybridDeviceState | None = None,
        *,
        allow_invalid: bool = False,
    ) -> object:
        """Copy device state back to host `Qwen38RequestState` (diagnostics/tests only)."""
        self._require_open()
        target = self._resolve_state(state)
        return self._decoder_runner.snapshot_model_state(target, allow_invalid=allow_invalid)

    def profile_summary(self, state: HybridDeviceState | None = None) -> dict[str, object]:
        """Return comprehensive memory residency, transfer, callable, and decode breakdown metrics."""
        self._require_open()
        target = self._default_state if state is None else state
        seq_pos = 0 if target is None else int(target.seq_pos)
        max_seq = self._max_seq if target is None else int(target.max_seq)

        conv_b, rec_b, kv_b = self._theoretical_state_breakdown_bytes(max_seq)
        gdn_state_b = conv_b + rec_b
        ws_spec_bytes = SharedActivationWorkspaceSpec.from_config(
            self._config, max_tokens=self._chunk_tokens
        ).total_bytes()
        role_bytes = self._backend.buffer_bytes_by_role()
        runtime_temp_bytes = int(role_bytes.get("io", 0))
        weights_bytes = (
            int(self._weights.total_bytes)
            if self._weights is not None
            else self._theoretical_weights_bytes()
        )
        measured_weight_bytes = int(role_bytes.get("weight", 0))
        measured_state_bytes = int(role_bytes.get("state", 0))
        tracked_total_bytes = measured_weight_bytes + measured_state_bytes + runtime_temp_bytes
        peak_hbm = max(self._peak_hbm_bytes, tracked_total_bytes)

        acc = self._decode_acc
        steps = acc.steps
        mean_dec_ms = (acc.total_step_ms / steps) if steps > 0 else 0.0
        tokens_per_sec = (1000.0 / mean_dec_ms) if mean_dec_ms > 0.0 else 0.0
        prefill_tps = (
            (self._last_prefill_tokens * 1000.0 / self._last_prefill_ms)
            if self._last_prefill_ms > 0.0 and self._last_prefill_tokens > 0
            else 0.0
        )

        has_strace_decode = steps > 0 and acc.strace_total.device_wall_count > 0
        if steps > 0:
            if has_strace_decode:
                gdn_step = acc.strace_gdn.device_wall_us / (1000.0 * steps)
                attn_step = acc.strace_attn.device_wall_us / (1000.0 * steps)
                ffn_step = acc.strace_ffn.device_wall_us / (1000.0 * steps)
                norm_res_step = acc.strace_norm_res.device_wall_us / (1000.0 * steps)
                lm_emb_step = (acc.strace_lm_emb.device_wall_us / (1000.0 * steps)) + (
                    acc.output_token_selection_ms / steps
                )
            else:
                gdn_step = acc.gdn_ms / steps
                attn_step = acc.full_attn_ms / steps
                ffn_step = acc.ffn_ms / steps
                norm_res_step = acc.norm_residual_ms / steps
                lm_emb_step = (acc.lm_head_embed_argmax_ms + acc.output_token_selection_ms) / steps
            components_sum = gdn_step + attn_step + ffn_step + norm_res_step + lm_emb_step
            overhead_step = max(0.0, mean_dec_ms - components_sum)
            denom = mean_dec_ms if mean_dec_ms > 0.0 else 1.0
            breakdown_ms = {
                "gdn_48_layers_ms": gdn_step,
                "full_attention_16_layers_ms": attn_step,
                "ffn_64_layers_ms": ffn_step,
                "norm_residual_129n_128r_ms": norm_res_step,
                "lm_head_embed_argmax_ms": lm_emb_step,
                "host_runtime_dispatch_overhead_ms": overhead_step,
                "total_decode_step_ms": mean_dec_ms,
            }
            breakdown_pct = {
                "gdn_48_layers_pct": 100.0 * gdn_step / denom,
                "full_attention_16_layers_pct": 100.0 * attn_step / denom,
                "ffn_64_layers_pct": 100.0 * ffn_step / denom,
                "norm_residual_129n_128r_pct": 100.0 * norm_res_step / denom,
                "lm_head_embed_argmax_pct": 100.0 * lm_emb_step / denom,
                "host_runtime_dispatch_overhead_pct": 100.0 * overhead_step / denom,
            }
        else:
            breakdown_ms = {
                "gdn_48_layers_ms": 0.0,
                "full_attention_16_layers_ms": 0.0,
                "ffn_64_layers_ms": 0.0,
                "norm_residual_129n_128r_ms": 0.0,
                "lm_head_embed_argmax_ms": 0.0,
                "host_runtime_dispatch_overhead_ms": 0.0,
                "total_decode_step_ms": 0.0,
            }
            breakdown_pct = {
                "gdn_48_layers_pct": 0.0,
                "full_attention_16_layers_pct": 0.0,
                "ffn_64_layers_pct": 0.0,
                "norm_residual_129n_128r_pct": 0.0,
                "lm_head_embed_argmax_pct": 0.0,
                "host_runtime_dispatch_overhead_pct": 0.0,
            }

        decode_decomp = _build_strace_decomposition(
            acc.strace_total,
            acc.total_step_ms,
            acc.output_token_selection_ms,
            divisor=max(1, steps),
        )
        prefill_decomp = _build_strace_decomposition(
            self._last_prefill_strace,
            self._last_prefill_ms,
            0.0,
            divisor=1,
        )
        decode_host_dist = _compute_series_distribution(acc.step_host_ms_series)
        decode_dev_dist: dict[str, object] | str = (
            _compute_series_distribution(acc.step_device_ms_series)
            if acc.step_device_ms_series
            else "NOT_RUN"
        )
        comp_host_ms: dict[str, float] = {
            "gdn_48_layers_ms": (acc.gdn_ms / steps) if steps > 0 else 0.0,
            "full_attention_16_layers_ms": (acc.full_attn_ms / steps) if steps > 0 else 0.0,
            "ffn_64_layers_ms": (acc.ffn_ms / steps) if steps > 0 else 0.0,
            "norm_residual_129n_128r_ms": (acc.norm_residual_ms / steps) if steps > 0 else 0.0,
            "lm_head_embed_ms": (acc.lm_head_embed_argmax_ms / steps) if steps > 0 else 0.0,
            "output_token_selection_ms": (acc.output_token_selection_ms / steps) if steps > 0 else 0.0,
        }
        comp_device_ms: dict[str, object] = (
            {
                "gdn_48_layers_ms": acc.strace_gdn.device_wall_us / (1000.0 * steps),
                "full_attention_16_layers_ms": acc.strace_attn.device_wall_us / (1000.0 * steps),
                "ffn_64_layers_ms": acc.strace_ffn.device_wall_us / (1000.0 * steps),
                "norm_residual_129n_128r_ms": acc.strace_norm_res.device_wall_us / (1000.0 * steps),
                "lm_head_embed_ms": acc.strace_lm_emb.device_wall_us / (1000.0 * steps),
            }
            if has_strace_decode
            else {
                "gdn_48_layers_ms": "NOT_RUN",
                "full_attention_16_layers_ms": "NOT_RUN",
                "ffn_64_layers_ms": "NOT_RUN",
                "norm_residual_129n_128r_ms": "NOT_RUN",
                "lm_head_embed_ms": "NOT_RUN",
            }
        )
        comp_launches: dict[str, float | int] = {
            "gdn_48_layers": (acc.launch_gdn // steps) if steps > 0 else 0,
            "full_attention_16_layers": (acc.launch_attn // steps) if steps > 0 else 0,
            "ffn_64_layers": (acc.launch_ffn // steps) if steps > 0 else 0,
            "norm_residual_129n_128r": (acc.launch_norm_res // steps) if steps > 0 else 0,
            "lm_head_embed": (acc.launch_lm_emb // steps) if steps > 0 else 0,
        }

        progs = self.registered_programs()
        cid_status = self._backend.callable_resource_status()
        stats = self._backend.stats()
        total_backend_runs = self._backend.run_count - self._initial_run_count
        total_invocations = self._last_prefill_strace.invocation_count + acc.strace_total.invocation_count
        total_task_samples = (
            self._last_prefill_strace.task_count_samples + acc.strace_total.task_count_samples
        )
        total_kernel_samples = (
            self._last_prefill_strace.kernel_count_samples + acc.strace_total.kernel_count_samples
        )
        execution_counts: dict[str, object] = {
            "backend_run_count": total_backend_runs,
            "host_dispatch_count": total_backend_runs,
            "runtime_invocation_count": total_invocations if total_invocations > 0 else "NOT_RUN",
            "task_count": (
                self._last_prefill_strace.task_count + acc.strace_total.task_count
                if total_task_samples > 0
                else "NOT_RUN"
            ),
            "kernel_count": (
                self._last_prefill_strace.kernel_count + acc.strace_total.kernel_count
                if total_kernel_samples > 0
                else "NOT_RUN"
            ),
            "last_prefill": {
                "backend_run_count": self._last_prefill_host_launches,
                "host_dispatch_count": self._last_prefill_host_launches,
                "runtime_invocation_count": (
                    self._last_prefill_strace.invocation_count
                    if self._last_prefill_strace.invocation_count > 0
                    else "NOT_RUN"
                ),
                "task_count": (
                    self._last_prefill_strace.task_count
                    if self._last_prefill_strace.task_count_samples > 0
                    else "NOT_RUN"
                ),
                "kernel_count": (
                    self._last_prefill_strace.kernel_count
                    if self._last_prefill_strace.kernel_count_samples > 0
                    else "NOT_RUN"
                ),
            },
            "decode_per_step": {
                "backend_run_count": self._last_decode_host_launches,
                "host_dispatch_count": self._last_decode_host_launches,
                "runtime_invocation_count": (
                    acc.strace_total.invocation_count // steps
                    if has_strace_decode
                    else "NOT_RUN"
                ),
                "task_count": (
                    acc.strace_total.task_count // steps
                    if steps > 0 and acc.strace_total.task_count_samples > 0
                    else "NOT_RUN"
                ),
                "kernel_count": (
                    acc.strace_total.kernel_count // steps
                    if steps > 0 and acc.strace_total.kernel_count_samples > 0
                    else "NOT_RUN"
                ),
            },
        }
        traffic_summary: dict[str, object] = {
            "logical": {
                "total_h2d_bytes": int(stats.get("h2d_bytes", 0)),
                "total_d2h_bytes": int(stats.get("d2h_bytes", 0)),
                "last_prefill_h2d_bytes": self._last_prefill_h2d_bytes,
                "last_prefill_d2h_bytes": self._last_prefill_d2h_bytes,
                "last_decode_h2d_bytes": self._last_decode_h2d_bytes,
                "last_decode_d2h_bytes": self._last_decode_d2h_bytes,
                "inter_layer_h2d_bytes": self._inter_layer_h2d_bytes,
                "inter_layer_d2h_bytes": self._inter_layer_d2h_bytes,
            },
            "measured_hardware_pmu": "NOT_RUN",
        }
        hbm_before_b = None if self._hbm_before_load is None else self._hbm_before_load.used_bytes
        hbm_after_b = None if self._hbm_after_load is None else self._hbm_after_load.used_bytes
        hbm_delta_b = (
            (hbm_after_b - hbm_before_b)
            if (hbm_before_b is not None and hbm_after_b is not None)
            else None
        )
        return {
            # Required E2E contract keys
            "resident_weights_bytes": weights_bytes,
            "resident_gdn_state_bytes": gdn_state_b,
            "resident_kv_cache_bytes": kv_b,
            "shared_workspace_bytes": ws_spec_bytes,
            "registered_callable_count": len(progs),
            "use_llla_block_decode": self._use_llla_block_decode,
            "active_registered_handles": cid_status["active_registered_handles"],
            "worker_occupied_cids": cid_status["worker_occupied_cids"],
            "remaining_cid_headroom": cid_status["remaining_cid_headroom"],
            "callable_resource_status": cid_status,
            "prefill_latency_ms": self._last_prefill_ms,
            "decode_latency_ms": mean_dec_ms,
            "tokens_per_sec": tokens_per_sec,
            "seq_pos": seq_pos,
            # Extended residency, transfer, launch & breakdown metrics
            "max_seq": max_seq,
            "gdn_conv_state_bytes": conv_b,
            "gdn_recurrent_state_bytes": rec_b,
            "kv_cache_bytes": kv_b,
            "runtime_workspace_and_temp_bytes": runtime_temp_bytes,
            "measured_resident_weight_bytes": measured_weight_bytes,
            "measured_resident_state_bytes": measured_state_bytes,
            "peak_hbm_bytes": peak_hbm,
            "hbm_before_load_bytes": hbm_before_b,
            "hbm_after_load_bytes": hbm_after_b,
            "hbm_delta_load_bytes": hbm_delta_b,
            "hbm_free_before_load_bytes": (
                None if self._hbm_before_load is None else self._hbm_before_load.free_bytes
            ),
            "hbm_free_after_load_bytes": (
                None if self._hbm_after_load is None else self._hbm_after_load.free_bytes
            ),
            "device_total_hbm_bytes": (
                None if self._hbm_before_load is None else self._hbm_before_load.total_bytes
            ),
            "device_occupancy": self._device_occupancy,
            "compile_and_register_time_ms": self._compile_and_register_time_ms,
            "weight_load_time_ms": self._weight_load_time_ms,
            "prefill_tokens": self._last_prefill_tokens,
            "prefill_tokens_per_sec": prefill_tps,
            "last_prefill_num_chunks": self._last_prefill_num_chunks,
            "tail_decode_steps": self._last_prefill_tail_decode_steps,
            "decode_steps": steps,
            "decode_last_step_ms": acc.last_step_ms,
            "decode_min_step_ms": (0.0 if steps == 0 else acc.min_step_ms),
            "decode_max_step_ms": acc.max_step_ms,
            "total_h2d_bytes": int(stats.get("h2d_bytes", 0)),
            "total_d2h_bytes": int(stats.get("d2h_bytes", 0)),
            "last_prefill_h2d_bytes": self._last_prefill_h2d_bytes,
            "last_prefill_d2h_bytes": self._last_prefill_d2h_bytes,
            "last_decode_h2d_bytes": self._last_decode_h2d_bytes,
            "last_decode_d2h_bytes": self._last_decode_d2h_bytes,
            "inter_layer_h2d_bytes": self._inter_layer_h2d_bytes,
            "inter_layer_d2h_bytes": self._inter_layer_d2h_bytes,
            "host_launch_count": total_backend_runs,
            "last_prefill_host_launches": self._last_prefill_host_launches,
            "last_decode_host_launches": self._last_decode_host_launches,
            "aicpu_dlopen_count": int(stats.get("aicpu_dlopen_count", 0)),
            "host_dlopen_count": int(stats.get("host_dlopen_count", 0)),
            "registered_program_ids": tuple(sorted(progs)),
            "decode_latency_breakdown_ms": breakdown_ms,
            "decode_latency_breakdown_pct": breakdown_pct,
            "strace_active": self._backend.strace_active,
            "cold_vs_steady_state": {
                "compile_and_register_time_ms": self._compile_and_register_time_ms,
                "weight_load_time_ms": self._weight_load_time_ms,
                "warmup_prefill_calls": self._warmup_prefill_calls,
                "warmup_decode_steps": self._warmup_decode_steps,
                "steady_decode_steps": steps,
            },
            "decode_step_distribution_host_ms": decode_host_dist,
            "decode_step_distribution_device_ms": decode_dev_dist,
            "decode_step_decomposition_ms": decode_decomp,
            "prefill_decomposition_ms": prefill_decomp,
            "decode_component_breakdown_host_ms": comp_host_ms,
            "decode_component_breakdown_device_ms": comp_device_ms,
            "component_launch_counts": comp_launches,
            "execution_counts": execution_counts,
            "traffic_summary": traffic_summary,
            "measurement_basis": {
                "memory_capacity": "theoretical_from_config_plus_npu_smi_hbm_delta",
                "logical_traffic": "backend_h2d_d2h_counters_and_inter_layer_delta",
                "measured_hardware_pmu": "NOT_RUN",
                "timing": (
                    "strace_host_and_device_wall_decomposition"
                    if has_strace_decode
                    else "host_wall_clock_around_synchronous_simpler_dispatch"
                ),
                "occupancy": self._device_occupancy,
            },
        }

    def close(self) -> None:
        """Release all resident weights, request states, workspaces, and optional backend."""
        if self._closed:
            return
        try:
            if not bool(self._backend.stats().get("poisoned", False)):
                for handle in self._token_ids_ws.values():
                    if handle.is_valid:
                        try:
                            self._backend.free_buffer(handle)
                        except Exception:
                            pass
                if self._default_state is not None:
                    try:
                        self.free_state(self._default_state)
                    except Exception:
                        pass
                if self._owns_weights and self._weights is not None:
                    try:
                        free_resident_model_weights(self._backend, self._weights)
                    except Exception:
                        pass
        finally:
            for bexec in self._batched_llla_executors.values():
                try:
                    bexec.close()
                except Exception:
                    pass
            self._batched_llla_executors.clear()
            if self._llla_executor is not None:
                try:
                    self._llla_executor.close()
                except Exception:
                    pass
            try:
                self._token_io.close()
            except Exception:
                pass
            try:
                self._decoder_runner.close()
            except Exception:
                pass
            self._token_ids_ws.clear()
            self._default_state = None
            self._weights = None
            self._owns_weights = False
            self._closed = True
            if self._owns_backend:
                self._backend.close()


__all__ = [
    "DEFAULT_HBM_SAFETY_MARGIN_BYTES",
    "LiveHbmInfo",
    "PyPTOQwen38Runner",
    "parse_npu_smi_hbm_info",
    "query_live_npu_hbm_info",
    "resolve_physical_device_id",
]
