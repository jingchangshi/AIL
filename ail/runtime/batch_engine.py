"""S1/S2 Continuous Batching & Chunked Prefill runtime engine for AIL (P4)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import threading
import time
import uuid

import torch

from ail.contracts.cache import (
    BatchPlan,
    CacheHandle,
    DecodeBatchItem,
    HybridCacheConfig,
    HybridCacheStats,
    PrefillChunkItem,
)
from ail.contracts.errors import (
    BackendError,
    DevicePoisonedError,
    QueueFullError,
    RequestRejectedError,
)
from ail.contracts.runtime import (
    BatchedTextModelRunner,
    FinishReason,
    GenerationRequest,
    IncrementalDecoder,
    RequestResult,
    RequestStatus,
    RunnerHealthSnapshot,
    SamplingParams,
    TokenEvent,
)
from ail.runtime.engine import (
    RequestStream,
    RuntimeMetricsSnapshot,
    _read_proc_mem_status_bytes,
    _StopSequenceBuffer,
)
from ail.runtime.hybrid_cache import HybridCacheManager
from ail.runtime.sampling import sample_next_token


@dataclass
class _ActiveBatchRequest:
    """Mutable per-request execution state owned exclusively by the S2 worker thread."""

    req: GenerationRequest
    stream: RequestStream
    handle: CacheHandle
    decoder: IncrementalDecoder
    stop_buf: _StopSequenceBuffer
    generator: torch.Generator | None
    max_gen: int
    prompt_cursor: int
    is_prefill_done: bool
    t_start: float
    emitted_text_parts: list[str] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)
    ttft_ms: float | None = None
    step_idx: int = 0
    pending_next_token: int | None = None


class ContinuousBatchingEngine:
    """P4 S1/S2 Continuous Batching + Chunked Prefill + Hybrid Cache runtime engine."""

    def __init__(
        self,
        runner: BatchedTextModelRunner | None = None,
        *,
        runner_factory: Callable[[], BatchedTextModelRunner] | None = None,
        cache_config: HybridCacheConfig | None = None,
        max_queue_size: int = 32,
        max_batch_size: int = 4,
        max_prefill_chunks_per_turn: int = 1,
        enable_prefix_caching: bool = False,
        owns_runner: bool = True,
    ) -> None:
        if (runner is None) == (runner_factory is None):
            raise ValueError("Provide exactly one of `runner` or `runner_factory`")
        if max_queue_size <= 0:
            raise ValueError(f"max_queue_size must be > 0, got {max_queue_size}")
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be > 0, got {max_batch_size}")
        if max_prefill_chunks_per_turn <= 0:
            raise ValueError(
                f"max_prefill_chunks_per_turn must be > 0, got {max_prefill_chunks_per_turn}"
            )

        self._runner: BatchedTextModelRunner | None = runner
        self._runner_factory = runner_factory
        self._runner_created_on_worker = runner is None
        self._runner_closed = False
        self._explicit_cache_config = cache_config
        self._cache: HybridCacheManager | None = None
        self._max_queue_size = int(max_queue_size)
        self._max_batch_size = int(max_batch_size)
        self._max_prefill_chunks_per_turn = int(max_prefill_chunks_per_turn)
        self._enable_prefix_caching = bool(enable_prefix_caching)
        self._owns_runner = bool(owns_runner)

        self._cond = threading.Condition()
        self._waiting: deque[tuple[GenerationRequest, RequestStream]] = deque()
        self._active: dict[str, _ActiveBatchRequest] = {}
        self._closed = False
        self._poisoned = False
        self._poison_reason: str | None = None
        self._startup_error: BaseException | None = None
        self._ready_event = threading.Event()

        self._completed_requests = 0
        self._cancelled_requests = 0
        self._failed_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._batch_step_count = 0
        self._prefill_chunk_count = 0
        self._decode_batch_count = 0

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="ail-s2-worker",
            daemon=True,
        )
        self._worker.start()

    @property
    def batch_step_count(self) -> int:
        with self._cond:
            return self._batch_step_count

    @property
    def prefill_chunk_count(self) -> int:
        with self._cond:
            return self._prefill_chunk_count

    @property
    def decode_batch_count(self) -> int:
        with self._cond:
            return self._decode_batch_count

    def wait_ready(self, timeout: float | None = None) -> None:
        if not self._ready_event.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for ContinuousBatchingEngine worker startup")
        if self._startup_error is not None:
            raise self._startup_error

    @property
    def runner(self) -> BatchedTextModelRunner:
        self.wait_ready()
        assert self._runner is not None
        return self._runner

    def cache_stats(self) -> HybridCacheStats:
        self.wait_ready()
        with self._cond:
            assert self._cache is not None
            return self._cache.stats()

    def submit(
        self,
        prompt_token_ids: Sequence[int],
        *,
        sampling: SamplingParams | None = None,
        request_id: str | None = None,
    ) -> RequestStream:
        """Validate and enqueue a request for continuous batching."""
        self.wait_ready()
        assert self._runner is not None

        params = sampling if sampling is not None else SamplingParams()
        rid = request_id or f"req-{uuid.uuid4().hex[:16]}"
        ids_tuple = tuple(int(t) for t in prompt_token_ids)
        if not ids_tuple:
            raise RequestRejectedError("Prompt must contain at least 1 token")
        vocab_size = self._runner.vocab_size
        for tid in ids_tuple:
            if tid < 0 or tid >= vocab_size:
                raise RequestRejectedError(
                    f"Prompt token ID {tid} out of range [0, {vocab_size})"
                )
        max_seq = self._runner.max_seq
        if len(ids_tuple) >= max_seq:
            raise RequestRejectedError(
                f"Prompt length {len(ids_tuple)} exceeds or equals model max_seq={max_seq}"
            )

        req = GenerationRequest(
            request_id=rid,
            prompt_token_ids=ids_tuple,
            sampling=params,
            created_at_monotonic=time.monotonic(),
        )
        stream = RequestStream(req)
        with self._cond:
            if self._closed:
                raise RequestRejectedError("Serving engine is shutting down")
            if self._poisoned:
                raise DevicePoisonedError(
                    f"Serving engine device poisoned: {self._poison_reason or 'unknown'}"
                )
            if len(self._waiting) >= self._max_queue_size:
                raise QueueFullError(
                    f"Request queue full (max_queue_size={self._max_queue_size})"
                )
            self._waiting.append((req, stream))
            self._cond.notify_all()
        return stream

    def metrics_snapshot(self) -> RuntimeMetricsSnapshot:
        """Return live queue/active counts, host memory, and merged runner health."""
        with self._cond:
            queued = len(self._waiting)
            active = len(self._active)
            completed = self._completed_requests
            cancelled = self._cancelled_requests
            failed = self._failed_requests
            prompt_toks = self._total_prompt_tokens
            comp_toks = self._total_completion_tokens
            poisoned = self._poisoned
            poison_reason = self._poison_reason
            closed = self._closed
            startup_err = self._startup_error
            runner = self._runner

        rss, hwm = _read_proc_mem_status_bytes()
        if runner is None:
            err_poisoned = poisoned or (startup_err is not None)
            reason = poison_reason
            if reason is None:
                if startup_err is not None:
                    reason = f"{type(startup_err).__name__}: {startup_err}"
                elif closed:
                    reason = "closed"
                else:
                    reason = "initializing"
            health = RunnerHealthSnapshot(
                is_ready=False,
                is_poisoned=err_poisoned,
                model_id="",
                max_seq=0,
                runtime_name="unavailable",
                worker_occupied_cids=None,
                max_registered_cids=None,
                hbm_used_bytes=None,
                hbm_total_bytes=None,
                poison_reason=reason,
            )
        else:
            try:
                raw_health = runner.health_snapshot()
                merged_poisoned = raw_health.is_poisoned or poisoned or (startup_err is not None)
                merged_ready = raw_health.is_ready and not merged_poisoned and not closed
                merged_reason = (poison_reason or raw_health.poison_reason) if merged_poisoned else None
                health = RunnerHealthSnapshot(
                    is_ready=merged_ready,
                    is_poisoned=merged_poisoned,
                    model_id=raw_health.model_id,
                    max_seq=raw_health.max_seq,
                    runtime_name=raw_health.runtime_name,
                    worker_occupied_cids=raw_health.worker_occupied_cids,
                    max_registered_cids=raw_health.max_registered_cids,
                    hbm_used_bytes=raw_health.hbm_used_bytes,
                    hbm_total_bytes=raw_health.hbm_total_bytes,
                    poison_reason=merged_reason,
                )
            except Exception as exc:
                health = RunnerHealthSnapshot(
                    is_ready=False,
                    is_poisoned=True,
                    model_id=runner.model_id,
                    max_seq=runner.max_seq,
                    runtime_name="unavailable",
                    worker_occupied_cids=None,
                    max_registered_cids=None,
                    hbm_used_bytes=None,
                    hbm_total_bytes=None,
                    poison_reason=poison_reason or f"{type(exc).__name__}: {exc}",
                )

        return RuntimeMetricsSnapshot(
            queued_requests=queued,
            active_requests=active,
            completed_requests=completed,
            cancelled_requests=cancelled,
            failed_requests=failed,
            total_prompt_tokens=prompt_toks,
            total_completion_tokens=comp_toks,
            vm_rss_bytes=rss,
            vm_hwm_bytes=hwm,
            runner_health=health,
        )

    def close(self, timeout: float | None = 30.0) -> None:
        """Stop accepting requests, cancel queued/active work, and free runner cleanly."""
        with self._cond:
            if self._closed and not self._worker.is_alive():
                return
            self._closed = True
            while self._waiting:
                req, stream = self._waiting.popleft()
                self._cancelled_requests += 1
                res = RequestResult(
                    request_id=req.request_id,
                    status=RequestStatus.CANCELLED,
                    finish_reason=FinishReason.CANCELLED,
                    generated_token_ids=(),
                    text="",
                    prompt_tokens=len(req.prompt_token_ids),
                    completion_tokens=0,
                    ttft_ms=None,
                    total_ms=0.0,
                    error_message="Engine shutting down",
                )
                stream._finish(
                    res,
                    TokenEvent(
                        request_id=req.request_id,
                        step_index=0,
                        token_id=None,
                        text_delta="",
                        finish_reason=FinishReason.CANCELLED,
                        prompt_tokens=len(req.prompt_token_ids),
                        completion_tokens=0,
                    ),
                )
            for state in self._active.values():
                state.stream.cancel()
            self._cond.notify_all()
        self._worker.join(timeout=timeout)
        if (
            self._owns_runner
            and self._runner is not None
            and not self._runner_closed
            and not self._runner_created_on_worker
        ):
            self._runner_closed = True
            try:
                self._runner.close()
            except Exception:
                pass

    def _build_cache_manager(self, runner: BatchedTextModelRunner) -> HybridCacheManager:
        if self._explicit_cache_config is not None:
            cfg = self._explicit_cache_config
        else:
            page_sz = max(1, runner.prefill_chunk_tokens)
            pages_per_req = max(1, (runner.max_seq + page_sz - 1) // page_sz)
            snap_slots = (
                min(2, max(0, runner.max_slots - self._max_batch_size))
                if self._enable_prefix_caching
                else 0
            )
            cfg = HybridCacheConfig(
                model_id=runner.model_id,
                model_revision=runner.model_revision,
                dtype=runner.dtype,
                page_size=page_sz,
                num_kv_pages=max(16, pages_per_req * self._max_batch_size * 2),
                max_active_slots=min(self._max_batch_size, runner.max_slots),
                max_prefix_snapshots=snap_slots,
            )
        if cfg.max_active_slots + cfg.max_prefix_snapshots > runner.max_slots:
            raise ValueError(
                f"HybridCacheConfig requires {cfg.max_active_slots + cfg.max_prefix_snapshots} slots "
                f"exceeding runner.max_slots={runner.max_slots}"
            )
        self._max_batch_size = min(self._max_batch_size, cfg.max_active_slots)
        return HybridCacheManager(cfg)

    def _release_slot_safe(
        self,
        runner: BatchedTextModelRunner,
        cache: HybridCacheManager,
        rid: str,
    ) -> str | None:
        freed_slot = cache.release(rid)
        if freed_slot is not None and not self._poisoned:
            try:
                runner.reset_slot(freed_slot)
            except Exception as reset_exc:
                reason = f"reset_slot({freed_slot}) failed: {reset_exc}"
                with self._cond:
                    self._poisoned = True
                    self._poison_reason = reason
                return reason
        return None

    def _retire_active_request(
        self,
        runner: BatchedTextModelRunner,
        cache: HybridCacheManager,
        state: _ActiveBatchRequest,
        *,
        status: RequestStatus,
        finish_reason: FinishReason,
        terminal_event: TokenEvent,
        error_message: str | None = None,
        invalidate_cache: bool = False,
    ) -> None:
        rid = state.req.request_id
        if invalidate_cache:
            cache.invalidate(rid)
        reset_poison_reason = self._release_slot_safe(runner, cache, rid)

        total_ms = (time.perf_counter() - state.t_start) * 1000.0
        res = RequestResult(
            request_id=rid,
            status=status,
            finish_reason=finish_reason,
            generated_token_ids=tuple(state.generated_ids),
            text="".join(state.emitted_text_parts),
            prompt_tokens=len(state.req.prompt_token_ids),
            completion_tokens=len(state.generated_ids),
            ttft_ms=state.ttft_ms,
            total_ms=total_ms,
            error_message=error_message,
        )
        with self._cond:
            self._active.pop(rid, None)
            if status == RequestStatus.COMPLETED:
                self._completed_requests += 1
            elif status == RequestStatus.CANCELLED:
                self._cancelled_requests += 1
            else:
                self._failed_requests += 1
            self._total_prompt_tokens += len(state.req.prompt_token_ids)
            self._total_completion_tokens += len(state.generated_ids)
            self._cond.notify_all()
        state.stream._finish(res, terminal_event)
        if reset_poison_reason is not None:
            self._retire_device_poisoned(runner, cache, reset_poison_reason)

    def _finish_cancelled_active(
        self,
        runner: BatchedTextModelRunner,
        cache: HybridCacheManager,
        state: _ActiveBatchRequest,
    ) -> None:
        tail = state.stop_buf.flush()
        if tail:
            state.emitted_text_parts.append(tail)
        ev = TokenEvent(
            request_id=state.req.request_id,
            step_index=state.step_idx,
            token_id=None,
            text_delta=tail,
            finish_reason=FinishReason.CANCELLED,
            prompt_tokens=len(state.req.prompt_token_ids),
            completion_tokens=len(state.generated_ids),
        )
        self._retire_active_request(
            runner,
            cache,
            state,
            status=RequestStatus.CANCELLED,
            finish_reason=FinishReason.CANCELLED,
            terminal_event=ev,
            error_message="Request cancelled",
        )

    def _fail_queued_locked(self) -> None:
        while self._waiting:
            req, stream = self._waiting.popleft()
            self._failed_requests += 1
            res = RequestResult(
                request_id=req.request_id,
                status=RequestStatus.FAILED,
                finish_reason=FinishReason.ERROR,
                generated_token_ids=(),
                text="",
                prompt_tokens=len(req.prompt_token_ids),
                completion_tokens=0,
                ttft_ms=None,
                total_ms=0.0,
                error_message=f"Device poisoned: {self._poison_reason}",
            )
            stream._finish(
                res,
                TokenEvent(
                    request_id=req.request_id,
                    step_index=0,
                    token_id=None,
                    text_delta="",
                    finish_reason=FinishReason.ERROR,
                    prompt_tokens=len(req.prompt_token_ids),
                    completion_tokens=0,
                ),
            )

    def _admit_waiting(
        self,
        runner: BatchedTextModelRunner,
        cache: HybridCacheManager,
    ) -> None:
        while True:
            with self._cond:
                if self._poisoned or self._closed or not self._waiting:
                    return
                if len(self._active) >= self._max_batch_size:
                    return
                req, stream = self._waiting[0]
                if stream.is_cancelled:
                    self._waiting.popleft()
                    self._cancelled_requests += 1
                    cancelled_direct = True
                else:
                    cancelled_direct = False

            if cancelled_direct:
                res = RequestResult(
                    request_id=req.request_id,
                    status=RequestStatus.CANCELLED,
                    finish_reason=FinishReason.CANCELLED,
                    generated_token_ids=(),
                    text="",
                    prompt_tokens=len(req.prompt_token_ids),
                    completion_tokens=0,
                    ttft_ms=None,
                    total_ms=0.0,
                    error_message="Request cancelled",
                )
                stream._finish(
                    res,
                    TokenEvent(
                        request_id=req.request_id,
                        step_index=0,
                        token_id=None,
                        text_delta="",
                        finish_reason=FinishReason.CANCELLED,
                        prompt_tokens=len(req.prompt_token_ids),
                        completion_tokens=0,
                    ),
                )
                continue

            try:
                handle, matched_len, snapshot_slot_id = cache.match_and_allocate(
                    req.request_id,
                    req.prompt_token_ids,
                )
            except QueueFullError:
                return
            except RequestRejectedError as exc:
                with self._cond:
                    if self._waiting and self._waiting[0][0].request_id == req.request_id:
                        self._waiting.popleft()
                    self._failed_requests += 1
                res = RequestResult(
                    request_id=req.request_id,
                    status=RequestStatus.FAILED,
                    finish_reason=FinishReason.ERROR,
                    generated_token_ids=(),
                    text="",
                    prompt_tokens=len(req.prompt_token_ids),
                    completion_tokens=0,
                    ttft_ms=None,
                    total_ms=0.0,
                    error_message=str(exc),
                )
                stream._finish(
                    res,
                    TokenEvent(
                        request_id=req.request_id,
                        step_index=0,
                        token_id=None,
                        text_delta="",
                        finish_reason=FinishReason.ERROR,
                        prompt_tokens=len(req.prompt_token_ids),
                        completion_tokens=0,
                    ),
                )
                continue

            with self._cond:
                if self._waiting and self._waiting[0][0].request_id == req.request_id:
                    self._waiting.popleft()

            slot_id = handle.gdn_slot
            try:
                runner.alloc_slot(slot_id)
                if snapshot_slot_id is not None:
                    runner.copy_slot_state(snapshot_slot_id, slot_id)
                else:
                    runner.reset_slot(slot_id)
            except Exception as exc:
                cache.release(req.request_id)
                with self._cond:
                    self._poisoned = True
                    self._poison_reason = f"Slot setup failed for {slot_id}: {exc}"
                    self._failed_requests += 1
                    self._fail_queued_locked()
                stream._finish(
                    RequestResult(
                        request_id=req.request_id,
                        status=RequestStatus.FAILED,
                        finish_reason=FinishReason.ERROR,
                        generated_token_ids=(),
                        text="",
                        prompt_tokens=len(req.prompt_token_ids),
                        completion_tokens=0,
                        ttft_ms=None,
                        total_ms=0.0,
                        error_message=f"{type(exc).__name__}: {exc}",
                    ),
                    TokenEvent(
                        request_id=req.request_id,
                        step_index=0,
                        token_id=None,
                        text_delta="",
                        finish_reason=FinishReason.ERROR,
                        prompt_tokens=len(req.prompt_token_ids),
                        completion_tokens=0,
                    ),
                )
                return

            gen: torch.Generator | None = None
            if req.sampling.seed is not None and req.sampling.temperature > 0.0:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(req.sampling.seed)
            max_gen = min(
                req.sampling.max_tokens,
                max(0, runner.max_seq - len(req.prompt_token_ids)),
            )
            state = _ActiveBatchRequest(
                req=req,
                stream=stream,
                handle=handle,
                decoder=runner.new_incremental_decoder(),
                stop_buf=_StopSequenceBuffer(req.sampling.stop),
                generator=gen,
                max_gen=max_gen,
                prompt_cursor=matched_len,
                is_prefill_done=False,
                t_start=time.perf_counter(),
            )
            stream._set_status(RequestStatus.PREFILLING)
            with self._cond:
                self._active[req.request_id] = state
                self._cond.notify_all()

    def _emit_sampled_token(
        self,
        runner: BatchedTextModelRunner,
        cache: HybridCacheManager,
        state: _ActiveBatchRequest,
        logits: object,
    ) -> None:
        sampling = state.req.sampling
        prompt_len = len(state.req.prompt_token_ids)
        if state.ttft_ms is None:
            state.ttft_ms = (time.perf_counter() - state.t_start) * 1000.0

        if state.max_gen <= 0:
            tail = state.stop_buf.flush()
            if tail:
                state.emitted_text_parts.append(tail)
            ev = TokenEvent(
                request_id=state.req.request_id,
                step_index=state.step_idx,
                token_id=None,
                text_delta=tail,
                finish_reason=FinishReason.LENGTH,
                prompt_tokens=prompt_len,
                completion_tokens=len(state.generated_ids),
            )
            self._retire_active_request(
                runner,
                cache,
                state,
                status=RequestStatus.COMPLETED,
                finish_reason=FinishReason.LENGTH,
                terminal_event=ev,
            )
            return

        next_tok = sample_next_token(logits, sampling, generator=state.generator)
        state.generated_ids.append(next_tok)

        eos_set = (
            set()
            if sampling.ignore_eos
            else (set(runner.eos_token_ids) | set(sampling.stop_token_ids))
        )
        is_eos = next_tok in eos_set
        raw_piece = "" if is_eos else state.decoder.push_token(next_tok)
        delta, hit_stop = state.stop_buf.push(raw_piece)
        hit_length = (len(state.generated_ids) >= state.max_gen) and not is_eos and not hit_stop

        terminal_reason: FinishReason | None = None
        if is_eos or hit_stop:
            terminal_reason = FinishReason.STOP
            if is_eos:
                flushed_dec = state.decoder.flush()
                if flushed_dec:
                    d2, hit_stop2 = state.stop_buf.push(flushed_dec)
                    delta += d2
                    if not hit_stop2:
                        delta += state.stop_buf.flush()
                else:
                    delta += state.stop_buf.flush()
        elif hit_length:
            terminal_reason = FinishReason.LENGTH
            flushed_dec = state.decoder.flush()
            if flushed_dec:
                d2, hit_stop2 = state.stop_buf.push(flushed_dec)
                delta += d2
                if hit_stop2:
                    terminal_reason = FinishReason.STOP
            if terminal_reason == FinishReason.LENGTH:
                delta += state.stop_buf.flush()

        if delta:
            state.emitted_text_parts.append(delta)

        ev = TokenEvent(
            request_id=state.req.request_id,
            step_index=state.step_idx,
            token_id=next_tok,
            text_delta=delta,
            finish_reason=terminal_reason,
            prompt_tokens=prompt_len,
            completion_tokens=len(state.generated_ids),
        )
        state.step_idx += 1

        if terminal_reason is not None:
            self._retire_active_request(
                runner,
                cache,
                state,
                status=RequestStatus.COMPLETED,
                finish_reason=terminal_reason,
                terminal_event=ev,
            )
            return

        state.pending_next_token = next_tok
        state.stream._push_event(ev)

    def _retire_device_poisoned(
        self,
        runner: BatchedTextModelRunner,
        cache: HybridCacheManager,
        reason: str,
    ) -> None:
        with self._cond:
            self._poisoned = True
            self._poison_reason = reason
            active_list = list(self._active.values())
        for state in active_list:
            ev = TokenEvent(
                request_id=state.req.request_id,
                step_index=state.step_idx,
                token_id=None,
                text_delta="",
                finish_reason=FinishReason.ERROR,
                prompt_tokens=len(state.req.prompt_token_ids),
                completion_tokens=len(state.generated_ids),
            )
            self._retire_active_request(
                runner,
                cache,
                state,
                status=RequestStatus.FAILED,
                finish_reason=FinishReason.ERROR,
                terminal_event=ev,
                error_message=reason,
                invalidate_cache=True,
            )
        with self._cond:
            self._fail_queued_locked()
            self._cond.notify_all()

    def _worker_loop(self) -> None:
        try:
            if self._runner is None:
                assert self._runner_factory is not None
                self._runner = self._runner_factory()
            self._cache = self._build_cache_manager(self._runner)
            total_resident_slots = (
                self._cache.config.max_active_slots + self._cache.config.max_prefix_snapshots
            )
            for sid in range(total_resident_slots):
                self._runner.alloc_slot(sid)
        except BaseException as exc:
            if (
                self._owns_runner
                and self._runner_created_on_worker
                and self._runner is not None
                and not self._runner_closed
            ):
                self._runner_closed = True
                try:
                    self._runner.close()
                except Exception:
                    pass
            with self._cond:
                self._startup_error = exc
                self._poisoned = True
                self._poison_reason = f"{type(exc).__name__}: {exc}"
            self._ready_event.set()
            return
        self._ready_event.set()

        runner = self._runner
        cache = self._cache
        step_seq = 0
        prefill_chunks_since_decode = 0

        try:
            while True:
                with self._cond:
                    if self._poisoned and self._waiting:
                        self._fail_queued_locked()
                    while (not self._waiting or self._poisoned) and not self._active and not self._closed:
                        self._cond.wait()
                    if self._closed and not self._waiting and not self._active:
                        return
                    active_snapshot = list(self._active.values())

                # 1. Retire cancelled requests before admitting or scheduling new steps
                for state in active_snapshot:
                    if state.stream.is_cancelled:
                        self._finish_cancelled_active(runner, cache, state)
                        if self._poisoned:
                            break

                # 2. Admit queued requests into available HybridCache slots
                self._admit_waiting(runner, cache)

                with self._cond:
                    active_now = list(self._active.values())
                    if self._closed and not active_now and not self._waiting:
                        return
                    if not active_now:
                        continue

                prefill_ready = [s for s in active_now if not s.is_prefill_done]
                decode_ready = [
                    s for s in active_now if s.is_prefill_done and s.pending_next_token is not None
                ]

                choose_prefill = bool(prefill_ready) and (
                    not decode_ready or prefill_chunks_since_decode < self._max_prefill_chunks_per_turn
                )

                if choose_prefill:
                    chunk_limit = runner.prefill_chunk_tokens
                    items: list[PrefillChunkItem] = []
                    step_states: list[_ActiveBatchRequest] = []
                    for s in prefill_ready:
                        total_len = len(s.req.prompt_token_ids)
                        take = min(chunk_limit, total_len - s.prompt_cursor)
                        chunk_toks = s.req.prompt_token_ids[s.prompt_cursor : s.prompt_cursor + take]
                        is_last = (s.prompt_cursor + take) == total_len
                        try:
                            s.handle = cache.ensure_capacity(s.req.request_id, s.prompt_cursor + take)
                        except (RequestRejectedError, QueueFullError) as cap_exc:
                            err_ev = TokenEvent(
                                request_id=s.req.request_id,
                                step_index=s.step_idx,
                                token_id=None,
                                text_delta="",
                                finish_reason=FinishReason.ERROR,
                                prompt_tokens=total_len,
                                completion_tokens=len(s.generated_ids),
                            )
                            self._retire_active_request(
                                runner,
                                cache,
                                s,
                                status=RequestStatus.FAILED,
                                finish_reason=FinishReason.ERROR,
                                terminal_event=err_ev,
                                error_message=str(cap_exc),
                                invalidate_cache=True,
                            )
                            continue
                        items.append(
                            PrefillChunkItem(
                                request_id=s.req.request_id,
                                slot_id=s.handle.gdn_slot,
                                token_ids=chunk_toks,
                                start_pos=s.prompt_cursor,
                                is_last_chunk=is_last,
                                compute_logits=is_last,
                            )
                        )
                        step_states.append(s)
                    if not items:
                        continue
                    plan = BatchPlan(
                        step_id=step_seq,
                        step_kind="prefill_chunk",
                        prefill_items=tuple(items),
                    )
                    prefill_chunks_since_decode += 1
                    with self._cond:
                        self._prefill_chunk_count += 1
                elif decode_ready:
                    decode_items: list[DecodeBatchItem] = []
                    step_states = []
                    for s in decode_ready:
                        assert s.pending_next_token is not None
                        target_pos = s.handle.computed_len + 1
                        try:
                            s.handle = cache.ensure_capacity(s.req.request_id, target_pos)
                        except (RequestRejectedError, QueueFullError) as cap_exc:
                            err_ev = TokenEvent(
                                request_id=s.req.request_id,
                                step_index=s.step_idx,
                                token_id=None,
                                text_delta="",
                                finish_reason=FinishReason.ERROR,
                                prompt_tokens=len(s.req.prompt_token_ids),
                                completion_tokens=len(s.generated_ids),
                            )
                            self._retire_active_request(
                                runner,
                                cache,
                                s,
                                status=RequestStatus.FAILED,
                                finish_reason=FinishReason.ERROR,
                                terminal_event=err_ev,
                                error_message=str(cap_exc),
                                invalidate_cache=True,
                            )
                            continue
                        decode_items.append(
                            DecodeBatchItem(
                                request_id=s.req.request_id,
                                slot_id=s.handle.gdn_slot,
                                token_id=s.pending_next_token,
                                seq_pos=s.handle.computed_len,
                            )
                        )
                        step_states.append(s)
                    if not decode_items:
                        continue
                    plan = BatchPlan(
                        step_id=step_seq,
                        step_kind="decode_batch",
                        decode_items=tuple(decode_items),
                    )
                    prefill_chunks_since_decode = 0
                    with self._cond:
                        self._decode_batch_count += 1
                else:
                    continue

                step_seq += 1
                with self._cond:
                    self._batch_step_count += 1

                rids = [s.req.request_id for s in step_states]
                cache.mark_in_flight(rids)
                try:
                    step_out = runner.execute_batch_plan(plan)
                except DevicePoisonedError as exc:
                    cache.clear_in_flight(rids)
                    self._retire_device_poisoned(runner, cache, str(exc))
                    continue
                except Exception as exc:
                    cache.clear_in_flight(rids)
                    if isinstance(exc, BackendError) and "poisoned" in str(exc).lower():
                        self._retire_device_poisoned(runner, cache, str(exc))
                    else:
                        self._retire_device_poisoned(runner, cache, f"{type(exc).__name__}: {exc}")
                    continue

                freed_slots = cache.clear_in_flight(rids)
                deferred_reset_failed = False
                for sid in freed_slots:
                    if not self._poisoned:
                        try:
                            runner.reset_slot(sid)
                        except Exception as reset_exc:
                            self._retire_device_poisoned(
                                runner, cache, f"deferred reset_slot({sid}) failed: {reset_exc}"
                            )
                            deferred_reset_failed = True
                            break
                if deferred_reset_failed or self._poisoned:
                    continue

                # Commit computed tokens strictly after device step completion
                for s in step_states:
                    if self._poisoned:
                        break
                    rid = s.req.request_id
                    added = int(step_out.committed_tokens.get(rid, 0))
                    s.handle = cache.commit(rid, added)
                    if plan.step_kind == "prefill_chunk":
                        s.prompt_cursor += added
                        if s.prompt_cursor >= len(s.req.prompt_token_ids):
                            s.is_prefill_done = True
                            s.stream._set_status(RequestStatus.DECODING)
                        elif (
                            self._enable_prefix_caching
                            and cache.config.max_prefix_snapshots > 0
                            and (s.prompt_cursor % cache.config.page_size) == 0
                        ):
                            prefix_slice = s.req.prompt_token_ids[: s.prompt_cursor]
                            snap_pair = cache.register_prefix_snapshot(
                                rid,
                                prefix_slice,
                            )
                            if snap_pair is not None:
                                src_s, dst_s = snap_pair
                                try:
                                    runner.alloc_slot(dst_s)
                                    runner.copy_slot_state(src_s, dst_s)
                                except Exception as snap_exc:
                                    cache.discard_prefix_snapshot(prefix_slice)
                                    try:
                                        runner.free_slot(dst_s)
                                    except Exception:
                                        pass
                                    self._retire_device_poisoned(
                                        runner,
                                        cache,
                                        f"prefix snapshot ({src_s}->{dst_s}) failed: {snap_exc}",
                                    )
                                    break

                    if s.stream.is_cancelled:
                        self._finish_cancelled_active(runner, cache, s)
                        if self._poisoned:
                            break
                        continue

                    if rid in step_out.logits_by_request:
                        try:
                            self._emit_sampled_token(
                                runner,
                                cache,
                                s,
                                step_out.logits_by_request[rid],
                            )
                        except Exception as sample_exc:
                            # Per-request sampling/NaN fault isolates ONLY this request.
                            err_ev = TokenEvent(
                                request_id=rid,
                                step_index=s.step_idx,
                                token_id=None,
                                text_delta="",
                                finish_reason=FinishReason.ERROR,
                                prompt_tokens=len(s.req.prompt_token_ids),
                                completion_tokens=len(s.generated_ids),
                            )
                            self._retire_active_request(
                                runner,
                                cache,
                                s,
                                status=RequestStatus.FAILED,
                                finish_reason=FinishReason.ERROR,
                                terminal_event=err_ev,
                                error_message=f"{type(sample_exc).__name__}: {sample_exc}",
                                invalidate_cache=True,
                            )
                        if self._poisoned:
                            break
        finally:
            snapshot_slots = cache.clear_snapshots()
            for sid in snapshot_slots:
                if not self._poisoned:
                    try:
                        runner.free_slot(sid)
                    except Exception:
                        pass
            if self._owns_runner and self._runner_created_on_worker and not self._runner_closed:
                self._runner_closed = True
                try:
                    runner.close()
                except Exception:
                    pass


__all__ = ["ContinuousBatchingEngine"]
