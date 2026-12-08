"""Backend-neutral Hybrid Cache and BatchPlan contracts for AIL (P4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ail.contracts.backend import HostArray


@dataclass(frozen=True)
class HybridCacheConfig:
    """Configuration for P4 two-level Hybrid Cache (KV pages + isolated GDN/Conv slots)."""

    model_id: str
    model_revision: str
    dtype: str
    page_size: int = 64
    num_kv_pages: int = 64
    max_active_slots: int = 4
    max_prefix_snapshots: int = 2

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        if not self.model_revision.strip():
            raise ValueError("model_revision must be non-empty")
        if not self.dtype.strip():
            raise ValueError("dtype must be non-empty")
        for name, val in (
            ("page_size", self.page_size),
            ("num_kv_pages", self.num_kv_pages),
            ("max_active_slots", self.max_active_slots),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if (
            isinstance(self.max_prefix_snapshots, bool)
            or not isinstance(self.max_prefix_snapshots, int)
            or self.max_prefix_snapshots < 0
        ):
            raise ValueError(
                f"max_prefix_snapshots must be a non-negative integer, got {self.max_prefix_snapshots!r}"
            )


@dataclass(frozen=True)
class CacheHandle:
    """Logical Hybrid Cache lease handle owned by one active request."""

    model_id: str
    request_id: str
    generation: int
    computed_len: int
    kv_pages: tuple[int, ...]
    gdn_slot: int
    conv_slot: int
    prefix_key: tuple[str, str, str, tuple[int, ...]] | None = None
    is_valid: bool = True


@dataclass(frozen=True)
class HybridCacheStats:
    """Point-in-time Hybrid Cache occupancy and prefix reuse counters."""

    active_slots: int
    free_slots: int
    used_kv_pages: int
    free_kv_pages: int
    shared_kv_pages: int
    prefix_snapshots: int
    prefix_hits: int
    prefix_misses: int
    invalidated_handles: int


@dataclass(frozen=True)
class PrefillChunkItem:
    """One chunked prefill slice scheduled for a single request slot."""

    request_id: str
    slot_id: int
    token_ids: tuple[int, ...]
    start_pos: int
    is_last_chunk: bool
    compute_logits: bool

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id must be non-empty")
        if self.slot_id < 0:
            raise ValueError(f"slot_id must be non-negative, got {self.slot_id}")
        if not self.token_ids:
            raise ValueError("token_ids must be non-empty")
        if self.start_pos < 0:
            raise ValueError(f"start_pos must be non-negative, got {self.start_pos}")


@dataclass(frozen=True)
class DecodeBatchItem:
    """One T=1 decode item scheduled for a concurrent request slot."""

    request_id: str
    slot_id: int
    token_id: int
    seq_pos: int

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id must be non-empty")
        if self.slot_id < 0:
            raise ValueError(f"slot_id must be non-negative, got {self.slot_id}")
        if self.token_id < 0:
            raise ValueError(f"token_id must be non-negative, got {self.token_id}")
        if self.seq_pos < 0:
            raise ValueError(f"seq_pos must be non-negative, got {self.seq_pos}")


@dataclass(frozen=True)
class BatchPlan:
    """Explicit backend execution plan separating chunked prefill and batched decode steps."""

    step_id: int
    step_kind: Literal["prefill_chunk", "decode_batch"]
    prefill_items: tuple[PrefillChunkItem, ...] = ()
    decode_items: tuple[DecodeBatchItem, ...] = ()

    def __post_init__(self) -> None:
        if self.step_id < 0:
            raise ValueError(f"step_id must be non-negative, got {self.step_id}")
        if self.step_kind == "prefill_chunk":
            if not self.prefill_items or self.decode_items:
                raise ValueError("prefill_chunk BatchPlan requires non-empty prefill_items and empty decode_items")
        elif self.step_kind == "decode_batch":
            if not self.decode_items or self.prefill_items:
                raise ValueError("decode_batch BatchPlan requires non-empty decode_items and empty prefill_items")
        else:
            raise ValueError(f"Unsupported step_kind {self.step_kind!r}")


@dataclass(frozen=True)
class BatchStepOutput:
    """Host logits outputs and committed token counts returned from executing one BatchPlan."""

    logits_by_request: Mapping[str, HostArray]
    committed_tokens: Mapping[str, int]


__all__ = [
    "BatchPlan",
    "BatchStepOutput",
    "CacheHandle",
    "DecodeBatchItem",
    "HybridCacheConfig",
    "HybridCacheStats",
    "PrefillChunkItem",
]
