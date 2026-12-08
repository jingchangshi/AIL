"""Two-level Hybrid Cache manager (paged KV + isolated GDN/Conv slots) for AIL P4."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import threading

from ail.contracts.cache import CacheHandle, HybridCacheConfig, HybridCacheStats
from ail.contracts.errors import QueueFullError, RequestRejectedError


@dataclass(frozen=True)
class _PrefixSnapshotRecord:
    key: tuple[str, str, str, tuple[int, ...]]
    kv_pages: tuple[int, ...]
    snapshot_slot_id: int
    prefix_len: int


class HybridCacheManager:
    """Manage request-shared KV pages and strictly request-isolated GDN/Conv state slots."""

    def __init__(self, config: HybridCacheConfig) -> None:
        self._config = config
        self._free_slots: deque[int] = deque(range(config.max_active_slots))
        self._active_slots: set[int] = set()

        snapshot_base = config.max_active_slots
        self._free_snapshot_slots: deque[int] = deque(
            range(snapshot_base, snapshot_base + config.max_prefix_snapshots)
        )
        self._snapshot_lru: deque[tuple[str, str, str, tuple[int, ...]]] = deque()
        self._snapshots: dict[tuple[str, str, str, tuple[int, ...]], _PrefixSnapshotRecord] = {}

        self._free_pages: deque[int] = deque(range(config.num_kv_pages))
        self._page_refcounts: dict[int, int] = {}

        self._handles: dict[str, CacheHandle] = {}
        self._in_flight: set[str] = set()
        self._pending_release: set[str] = set()
        self._released_slots: list[int] = []

        self._prefix_hits = 0
        self._prefix_misses = 0
        self._invalidated_handles = 0
        self._lock = threading.RLock()

    @property
    def config(self) -> HybridCacheConfig:
        return self._config

    def _prefix_key(
        self,
        prefix_tokens: Sequence[int],
    ) -> tuple[str, str, str, tuple[int, ...]]:
        return (
            self._config.model_id,
            self._config.model_revision,
            self._config.dtype,
            tuple(int(t) for t in prefix_tokens),
        )

    def _pages_needed(self, token_len: int) -> int:
        if token_len <= 0:
            return 0
        ps = self._config.page_size
        return (token_len + ps - 1) // ps

    def _evict_oldest_snapshot(self) -> int | None:
        if not self._snapshot_lru:
            return None
        oldest_key = self._snapshot_lru.popleft()
        rec = self._snapshots.pop(oldest_key, None)
        if rec is None:
            return None
        for page_id in rec.kv_pages:
            self._decref_page(page_id)
        self._free_snapshot_slots.append(rec.snapshot_slot_id)
        return rec.snapshot_slot_id

    def _ensure_free_pages(self, count: int) -> bool:
        while len(self._free_pages) < count and self._snapshot_lru:
            self._evict_oldest_snapshot()
        return len(self._free_pages) >= count

    def _alloc_pages(self, count: int) -> tuple[int, ...]:
        if count <= 0:
            return ()
        if not self._ensure_free_pages(count):
            raise QueueFullError(
                f"Insufficient KV cache pages: need {count}, free {len(self._free_pages)}"
            )
        allocated: list[int] = []
        for _ in range(count):
            pid = self._free_pages.popleft()
            self._page_refcounts[pid] = self._page_refcounts.get(pid, 0) + 1
            allocated.append(pid)
        return tuple(allocated)

    def _incref_pages(self, pages: Sequence[int]) -> None:
        for pid in pages:
            self._page_refcounts[pid] = self._page_refcounts.get(pid, 0) + 1

    def _decref_page(self, page_id: int) -> None:
        cur = self._page_refcounts.get(page_id, 0)
        if cur <= 1:
            self._page_refcounts.pop(page_id, None)
            self._free_pages.append(page_id)
        else:
            self._page_refcounts[page_id] = cur - 1

    def match_prefix(
        self,
        prompt_token_ids: Sequence[int],
    ) -> _PrefixSnapshotRecord | None:
        """Return longest page-aligned cached prefix leaving at least 1 uncomputed token."""
        with self._lock:
            if not self._snapshots or len(prompt_token_ids) <= self._config.page_size:
                return None
            ps = self._config.page_size
            max_aligned = ((len(prompt_token_ids) - 1) // ps) * ps
            for prefix_len in range(max_aligned, 0, -ps):
                key = self._prefix_key(prompt_token_ids[:prefix_len])
                rec = self._snapshots.get(key)
                if rec is not None:
                    # Refresh LRU position on hit.
                    try:
                        self._snapshot_lru.remove(key)
                    except ValueError:
                        pass
                    self._snapshot_lru.append(key)
                    return rec
            return None

    def match_and_allocate(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        *,
        initial_target_len: int | None = None,
    ) -> tuple[CacheHandle, int, int | None]:
        """Match cached prefix and reserve isolated GDN/Conv slot plus initial KV pages."""
        with self._lock:
            if not request_id.strip():
                raise RequestRejectedError("request_id must be non-empty")
            if request_id in self._handles:
                raise RequestRejectedError(f"Duplicate CacheHandle for request {request_id!r}")
            if not prompt_token_ids:
                raise RequestRejectedError("prompt_token_ids must be non-empty")
            total_pages_needed = self._pages_needed(
                len(prompt_token_ids) if initial_target_len is None else initial_target_len
            )
            if total_pages_needed > self._config.num_kv_pages:
                raise RequestRejectedError(
                    f"Prompt requires {total_pages_needed} KV pages exceeding pool capacity "
                    f"{self._config.num_kv_pages}"
                )
            if not self._free_slots:
                raise QueueFullError(
                    f"All {self._config.max_active_slots} GDN/Conv slots occupied"
                )

            slot_id = self._free_slots.popleft()
            self._active_slots.add(slot_id)
            matched_rec = self.match_prefix(prompt_token_ids)
            prefix_pages: tuple[int, ...] = ()
            matched_len = 0
            snapshot_slot_id: int | None = None
            matched_key: tuple[str, str, str, tuple[int, ...]] | None = None
            if matched_rec is not None and total_pages_needed >= len(matched_rec.kv_pages):
                prefix_pages = matched_rec.kv_pages
                matched_len = matched_rec.prefix_len
                snapshot_slot_id = matched_rec.snapshot_slot_id
                matched_key = matched_rec.key
                self._incref_pages(prefix_pages)
                self._prefix_hits += 1
            else:
                self._prefix_misses += 1

            new_pages_count = max(0, total_pages_needed - len(prefix_pages))
            try:
                tail_pages = self._alloc_pages(new_pages_count)
            except Exception:
                for pid in prefix_pages:
                    self._decref_page(pid)
                self._active_slots.discard(slot_id)
                self._free_slots.appendleft(slot_id)
                raise

            handle = CacheHandle(
                model_id=self._config.model_id,
                request_id=request_id,
                generation=0,
                computed_len=matched_len,
                kv_pages=prefix_pages + tail_pages,
                gdn_slot=slot_id,
                conv_slot=slot_id,
                prefix_key=matched_key,
                is_valid=True,
            )
            self._handles[request_id] = handle
            return handle, matched_len, snapshot_slot_id

    def get_handle(self, request_id: str) -> CacheHandle:
        with self._lock:
            handle = self._handles.get(request_id)
            if handle is None:
                raise KeyError(f"Unknown cache handle for request {request_id!r}")
            return handle

    def ensure_capacity(self, request_id: str, target_len: int) -> CacheHandle:
        """Grow KV page table atomically when sequence advances into a new page."""
        with self._lock:
            handle = self.get_handle(request_id)
            if not handle.is_valid:
                raise RequestRejectedError(f"Cannot grow invalidated CacheHandle {request_id!r}")
            needed_total = self._pages_needed(target_len)
            if needed_total <= len(handle.kv_pages):
                return handle
            if needed_total > self._config.num_kv_pages:
                raise RequestRejectedError(
                    f"Target length {target_len} requires {needed_total} pages > pool {self._config.num_kv_pages}"
                )
            extra = self._alloc_pages(needed_total - len(handle.kv_pages))
            updated = CacheHandle(
                model_id=handle.model_id,
                request_id=handle.request_id,
                generation=handle.generation,
                computed_len=handle.computed_len,
                kv_pages=handle.kv_pages + extra,
                gdn_slot=handle.gdn_slot,
                conv_slot=handle.conv_slot,
                prefix_key=handle.prefix_key,
                is_valid=handle.is_valid,
            )
            self._handles[request_id] = updated
            return updated

    def commit(self, request_id: str, added_tokens: int) -> CacheHandle:
        """Advance `computed_len` and `generation` strictly after device completion."""
        if added_tokens < 0:
            raise ValueError(f"added_tokens must be non-negative, got {added_tokens}")
        with self._lock:
            handle = self.get_handle(request_id)
            if not handle.is_valid:
                raise RequestRejectedError(f"Cannot commit invalidated CacheHandle {request_id!r}")
            new_len = handle.computed_len + added_tokens
            if self._pages_needed(new_len) > len(handle.kv_pages):
                raise RequestRejectedError(
                    f"Committed length {new_len} exceeds reserved KV pages ({len(handle.kv_pages)})"
                )
            updated = CacheHandle(
                model_id=handle.model_id,
                request_id=handle.request_id,
                generation=handle.generation + 1,
                computed_len=new_len,
                kv_pages=handle.kv_pages,
                gdn_slot=handle.gdn_slot,
                conv_slot=handle.conv_slot,
                prefix_key=handle.prefix_key,
                is_valid=True,
            )
            self._handles[request_id] = updated
            return updated

    def register_prefix_snapshot(
        self,
        request_id: str,
        prefix_tokens: Sequence[int],
    ) -> tuple[int, int] | None:
        """Register an aligned prefix snapshot and return `(src_slot, snapshot_slot)` for state copy."""
        with self._lock:
            if self._config.max_prefix_snapshots <= 0:
                return None
            handle = self.get_handle(request_id)
            if not handle.is_valid:
                return None
            plen = len(prefix_tokens)
            if plen <= 0 or (plen % self._config.page_size) != 0 or plen > handle.computed_len:
                return None
            key = self._prefix_key(prefix_tokens)
            if key in self._snapshots:
                return None
            pages_needed = self._pages_needed(plen)
            snap_pages = handle.kv_pages[:pages_needed]
            if len(snap_pages) < pages_needed:
                return None

            if not self._free_snapshot_slots:
                self._evict_oldest_snapshot()
            if not self._free_snapshot_slots:
                return None

            snap_slot = self._free_snapshot_slots.popleft()
            self._incref_pages(snap_pages)
            rec = _PrefixSnapshotRecord(
                key=key,
                kv_pages=snap_pages,
                snapshot_slot_id=snap_slot,
                prefix_len=plen,
            )
            self._snapshots[key] = rec
            self._snapshot_lru.append(key)
            return handle.gdn_slot, snap_slot

    def discard_prefix_snapshot(self, prefix_tokens: Sequence[int]) -> int | None:
        """Roll back a registered prefix snapshot (e.g. after a failed device state copy)."""
        with self._lock:
            key = self._prefix_key(prefix_tokens)
            rec = self._snapshots.pop(key, None)
            if rec is None:
                return None
            try:
                self._snapshot_lru.remove(key)
            except ValueError:
                pass
            for page_id in rec.kv_pages:
                self._decref_page(page_id)
            self._free_snapshot_slots.append(rec.snapshot_slot_id)
            return rec.snapshot_slot_id

    def mark_in_flight(self, request_ids: Sequence[str]) -> None:
        with self._lock:
            for rid in request_ids:
                if rid in self._handles:
                    self._in_flight.add(rid)

    def clear_in_flight(self, request_ids: Sequence[str]) -> list[int]:
        with self._lock:
            freed_slots: list[int] = []
            for rid in request_ids:
                self._in_flight.discard(rid)
                if rid in self._pending_release:
                    self._pending_release.discard(rid)
                    slot = self._finalize_release(rid)
                    if slot is not None:
                        freed_slots.append(slot)
            return freed_slots

    def invalidate(self, request_id: str) -> CacheHandle | None:
        """Mark a single request's handle invalid while keeping all sibling handles untouched."""
        with self._lock:
            handle = self._handles.get(request_id)
            if handle is None:
                return None
            if handle.is_valid:
                self._invalidated_handles += 1
            updated = CacheHandle(
                model_id=handle.model_id,
                request_id=handle.request_id,
                generation=handle.generation,
                computed_len=handle.computed_len,
                kv_pages=handle.kv_pages,
                gdn_slot=handle.gdn_slot,
                conv_slot=handle.conv_slot,
                prefix_key=handle.prefix_key,
                is_valid=False,
            )
            self._handles[request_id] = updated
            return updated

    def _finalize_release(self, request_id: str) -> int | None:
        handle = self._handles.pop(request_id, None)
        if handle is None:
            return None
        for pid in handle.kv_pages:
            self._decref_page(pid)
        self._active_slots.discard(handle.gdn_slot)
        self._free_slots.append(handle.gdn_slot)
        return handle.gdn_slot

    def release(self, request_id: str) -> int | None:
        """Release slot and KV page refs, deferring reclamation if request is currently in-flight."""
        with self._lock:
            if request_id not in self._handles:
                return None
            if request_id in self._in_flight:
                self._pending_release.add(request_id)
                return None
            return self._finalize_release(request_id)

    def clear_snapshots(self) -> list[int]:
        """Evict all cached prefix snapshots and return released snapshot slot IDs."""
        with self._lock:
            freed: list[int] = []
            while self._snapshot_lru:
                sid = self._evict_oldest_snapshot()
                if sid is not None:
                    freed.append(sid)
            return freed

    def stats(self) -> HybridCacheStats:
        with self._lock:
            shared = sum(1 for rc in self._page_refcounts.values() if rc > 1)
            return HybridCacheStats(
                active_slots=len(self._active_slots),
                free_slots=len(self._free_slots),
                used_kv_pages=len(self._page_refcounts),
                free_kv_pages=len(self._free_pages),
                shared_kv_pages=shared,
                prefix_snapshots=len(self._snapshots),
                prefix_hits=self._prefix_hits,
                prefix_misses=self._prefix_misses,
                invalidated_handles=self._invalidated_handles,
            )


__all__ = ["HybridCacheManager"]
