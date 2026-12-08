"""Single-request S0 lifecycle engine, queueing, stop-sequence holdback, and cancel isolation (P3)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import time
import uuid

import torch

from ail.contracts.errors import (
    BackendError,
    DevicePoisonedError,
    QueueFullError,
    RequestCancelledError,
    RequestRejectedError,
)
from ail.contracts.runtime import (
    FinishReason,
    GenerationRequest,
    RequestResult,
    RequestStatus,
    RunnerHealthSnapshot,
    SamplingParams,
    TextModelRunner,
    TokenEvent,
)
from ail.runtime.sampling import sample_next_token


def _read_proc_mem_status_bytes() -> tuple[int, int]:
    """Read Linux `/proc/self/status` `VmRSS` and `VmHWM` in bytes without external deps."""
    rss_bytes = 0
    hwm_bytes = 0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    rss_bytes = int(parts[1]) * 1024
            elif line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    hwm_bytes = int(parts[1]) * 1024
    except OSError:
        pass
    return rss_bytes, hwm_bytes


@dataclass(frozen=True)
class RuntimeMetricsSnapshot:
    """Aggregated lifecycle and process resource telemetry for `S0RequestEngine`."""

    queued_requests: int
    active_requests: int
    completed_requests: int
    cancelled_requests: int
    failed_requests: int
    total_prompt_tokens: int
    total_completion_tokens: int
    vm_rss_bytes: int
    vm_hwm_bytes: int
    runner_health: RunnerHealthSnapshot


class _StopSequenceBuffer:
    """Holdback buffer ensuring partial stop prefixes are never emitted prematurely."""

    def __init__(self, stop_sequences: tuple[str, ...]) -> None:
        self._stops = stop_sequences
        self._max_stop_len = max((len(s) for s in stop_sequences), default=0)
        self._pending = ""

    def push(self, piece: str) -> tuple[str, bool]:
        if not self._stops:
            return piece, False
        self._pending += piece
        earliest_idx = -1
        for seq in self._stops:
            idx = self._pending.find(seq)
            if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                earliest_idx = idx
        if earliest_idx != -1:
            emit = self._pending[:earliest_idx]
            self._pending = ""
            return emit, True
        holdback = max(0, self._max_stop_len - 1)
        if holdback == 0:
            emit = self._pending
            self._pending = ""
            return emit, False
        if len(self._pending) <= holdback:
            return "", False
        cut = len(self._pending) - holdback
        emit = self._pending[:cut]
        self._pending = self._pending[cut:]
        return emit, False

    def flush(self) -> str:
        out = self._pending
        self._pending = ""
        return out


class RequestStream:
    """Thread-safe stream handle for observing and cancelling one submitted request."""

    def __init__(self, request: GenerationRequest) -> None:
        self._request = request
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._done_event = threading.Event()
        self._events: queue.Queue[TokenEvent | None] = queue.Queue()
        self._status = RequestStatus.QUEUED
        self._result: RequestResult | None = None

    @property
    def request_id(self) -> str:
        return self._request.request_id

    @property
    def status(self) -> RequestStatus:
        with self._lock:
            return self._status

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def cancel(self) -> bool:
        """Request cooperative cancellation; return False if already terminal."""
        with self._lock:
            if self._status in (
                RequestStatus.COMPLETED,
                RequestStatus.CANCELLED,
                RequestStatus.FAILED,
            ):
                return False
            self._cancel_event.set()
            return True

    def _set_status(self, status: RequestStatus) -> None:
        with self._lock:
            self._status = status

    def _push_event(self, event: TokenEvent) -> None:
        self._events.put(event)

    def _finish(self, result: RequestResult, terminal_event: TokenEvent | None = None) -> None:
        with self._lock:
            self._status = result.status
            self._result = result
        if terminal_event is not None:
            self._events.put(terminal_event)
        self._events.put(None)
        self._done_event.set()

    def events(self) -> Iterator[TokenEvent]:
        """Yield incremental `TokenEvent` instances until the request reaches a terminal state."""
        while True:
            item = self._events.get()
            if item is None:
                break
            yield item

    def result(self, timeout: float | None = None) -> RequestResult:
        """Block until completion/cancellation/failure and return the aggregated `RequestResult`."""
        if not self._done_event.wait(timeout=timeout):
            raise TimeoutError(f"Timed out waiting for request {self.request_id}")
        assert self._result is not None
        return self._result


class S0RequestEngine:
    """Single-device S0 FIFO request engine owning one `TextModelRunner` on a dedicated thread."""

    def __init__(
        self,
        *,
        runner: TextModelRunner | None = None,
        runner_factory: Callable[[], TextModelRunner] | None = None,
        max_queue_size: int = 32,
        owns_runner: bool = True,
    ) -> None:
        if (runner is None) == (runner_factory is None):
            raise ValueError("Provide exactly one of `runner` or `runner_factory`")
        if isinstance(max_queue_size, bool) or not isinstance(max_queue_size, int) or max_queue_size < 1:
            raise ValueError(f"max_queue_size must be a positive int, got {max_queue_size!r}")

        self._runner: TextModelRunner | None = runner
        self._runner_factory = runner_factory
        self._runner_created_on_worker = runner is None
        self._runner_closed = False
        self._max_queue_size = max_queue_size
        self._owns_runner = bool(owns_runner)

        self._cond = threading.Condition()
        self._queue: deque[tuple[GenerationRequest, RequestStream]] = deque()
        self._active_stream: RequestStream | None = None
        self._closed = False
        self._poisoned = False
        self._poison_reason: str | None = None
        self._ready_event = threading.Event()
        self._startup_error: BaseException | None = None

        self._completed_requests = 0
        self._cancelled_requests = 0
        self._failed_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="ail-s0-worker",
            daemon=True,
        )
        self._worker.start()

    def wait_ready(self, timeout: float | None = None) -> None:
        """Block until the runner is initialized on the worker thread, raising any startup error."""
        if not self._ready_event.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for S0RequestEngine worker startup")
        if self._startup_error is not None:
            raise self._startup_error

    @property
    def runner(self) -> TextModelRunner:
        """Return initialized `TextModelRunner` (wait for `wait_ready()` first)."""
        self.wait_ready()
        assert self._runner is not None
        return self._runner

    def submit(
        self,
        prompt_token_ids: Sequence[int],
        *,
        sampling: SamplingParams | None = None,
        request_id: str | None = None,
    ) -> RequestStream:
        """Validate and enqueue a request; raise `QueueFullError` or `RequestRejectedError` on reject."""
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
            if len(self._queue) >= self._max_queue_size:
                raise QueueFullError(
                    f"Request queue full (max_queue_size={self._max_queue_size})"
                )
            self._queue.append((req, stream))
            self._cond.notify_all()
        return stream

    def metrics_snapshot(self) -> RuntimeMetricsSnapshot:
        """Return live request counters, host RSS/HWM, and merged runner/engine health telemetry."""
        with self._cond:
            queued = len(self._queue)
            active = 1 if self._active_stream is not None else 0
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
        """Stop accepting new requests, cancel queued work, wait for worker exit, and close runner."""
        with self._cond:
            if self._closed and not self._worker.is_alive():
                return
            self._closed = True
            while self._queue:
                req, stream = self._queue.popleft()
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
            if self._active_stream is not None:
                self._active_stream.cancel()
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

    def _worker_loop(self) -> None:
        try:
            if self._runner is None:
                assert self._runner_factory is not None
                self._runner = self._runner_factory()
        except BaseException as exc:
            self._startup_error = exc
            self._poisoned = True
            self._poison_reason = f"{type(exc).__name__}: {exc}"
            self._ready_event.set()
            return
        self._ready_event.set()

        assert self._runner is not None
        runner = self._runner
        try:
            while True:
                with self._cond:
                    while not self._queue and not self._closed:
                        self._cond.wait()
                    if self._closed and not self._queue:
                        return
                    if not self._queue:
                        continue
                    req, stream = self._queue.popleft()
                    if self._poisoned:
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
                        continue
                    self._active_stream = stream

                self._execute_request(runner, req, stream)

                with self._cond:
                    self._active_stream = None
                    if self._poisoned:
                        self._fail_queued_locked()
                    self._cond.notify_all()
        finally:
            if self._owns_runner and self._runner_created_on_worker and not self._runner_closed:
                self._runner_closed = True
                try:
                    runner.close()
                except Exception:
                    pass

    def _fail_queued_locked(self) -> None:
        while self._queue:
            req, stream = self._queue.popleft()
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

    def _execute_request(
        self,
        runner: TextModelRunner,
        req: GenerationRequest,
        stream: RequestStream,
    ) -> None:
        t_start = time.perf_counter()
        prompt_len = len(req.prompt_token_ids)
        generated_ids: list[int] = []
        emitted_text_parts: list[str] = []
        ttft_ms: float | None = None
        sampling = req.sampling
        eos_set = set() if sampling.ignore_eos else (set(runner.eos_token_ids) | set(sampling.stop_token_ids))
        stop_buf = _StopSequenceBuffer(sampling.stop)
        decoder = runner.new_incremental_decoder()
        generator: torch.Generator | None = None
        if sampling.seed is not None and sampling.temperature > 0.0:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(sampling.seed)

        reset_done = False

        def _reset_once() -> None:
            nonlocal reset_done
            if reset_done:
                return
            reset_done = True
            with self._cond:
                already_poisoned = self._poisoned
            if already_poisoned:
                return
            try:
                runner.reset()
            except Exception as reset_exc:
                with self._cond:
                    self._poisoned = True
                    self._poison_reason = f"reset failed: {reset_exc}"

        def _release_active_and_finish(res: RequestResult, terminal_ev: TokenEvent) -> None:
            with self._cond:
                if self._active_stream is stream:
                    self._active_stream = None
                if self._poisoned:
                    self._fail_queued_locked()
                self._cond.notify_all()
            stream._finish(res, terminal_ev)

        def _finish_cancelled(step_idx: int) -> None:
            _reset_once()
            tail = stop_buf.flush()
            if tail:
                emitted_text_parts.append(tail)
            full_text = "".join(emitted_text_parts)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            with self._cond:
                self._cancelled_requests += 1
                self._total_prompt_tokens += prompt_len
                self._total_completion_tokens += len(generated_ids)
            res = RequestResult(
                request_id=req.request_id,
                status=RequestStatus.CANCELLED,
                finish_reason=FinishReason.CANCELLED,
                generated_token_ids=tuple(generated_ids),
                text=full_text,
                prompt_tokens=prompt_len,
                completion_tokens=len(generated_ids),
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                error_message="Request cancelled",
            )
            _release_active_and_finish(
                res,
                TokenEvent(
                    request_id=req.request_id,
                    step_index=step_idx,
                    token_id=None,
                    text_delta=tail,
                    finish_reason=FinishReason.CANCELLED,
                    prompt_tokens=prompt_len,
                    completion_tokens=len(generated_ids),
                ),
            )

        try:
            if stream.is_cancelled:
                _finish_cancelled(0)
                return

            stream._set_status(RequestStatus.PREFILLING)
            runner.reset()
            logits = runner.prefill(req.prompt_token_ids)
            ttft_ms = (time.perf_counter() - t_start) * 1000.0

            if stream.is_cancelled:
                _finish_cancelled(0)
                return

            max_gen = min(sampling.max_tokens, max(0, runner.max_seq - prompt_len))
            stream._set_status(RequestStatus.DECODING)

            step_idx = 0
            while len(generated_ids) < max_gen:
                if stream.is_cancelled:
                    _finish_cancelled(step_idx)
                    return

                next_tok = sample_next_token(logits, sampling, generator=generator)
                generated_ids.append(next_tok)
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0

                is_eos = next_tok in eos_set
                raw_piece = "" if is_eos else decoder.push_token(next_tok)
                delta, hit_stop = stop_buf.push(raw_piece)

                hit_length = (len(generated_ids) >= max_gen) and not is_eos and not hit_stop
                terminal_reason: FinishReason | None = None
                if is_eos or hit_stop:
                    terminal_reason = FinishReason.STOP
                    if is_eos:
                        flushed_dec = decoder.flush()
                        if flushed_dec:
                            d2, hit_stop2 = stop_buf.push(flushed_dec)
                            delta += d2
                            if not hit_stop2:
                                delta += stop_buf.flush()
                        else:
                            delta += stop_buf.flush()
                elif hit_length:
                    terminal_reason = FinishReason.LENGTH
                    flushed_dec = decoder.flush()
                    if flushed_dec:
                        d2, hit_stop2 = stop_buf.push(flushed_dec)
                        delta += d2
                        if hit_stop2:
                            terminal_reason = FinishReason.STOP
                    if terminal_reason == FinishReason.LENGTH:
                        delta += stop_buf.flush()

                if delta:
                    emitted_text_parts.append(delta)

                ev = TokenEvent(
                    request_id=req.request_id,
                    step_index=step_idx,
                    token_id=next_tok,
                    text_delta=delta,
                    finish_reason=terminal_reason,
                    prompt_tokens=prompt_len,
                    completion_tokens=len(generated_ids),
                )
                step_idx += 1

                if terminal_reason is not None:
                    _reset_once()
                    total_ms = (time.perf_counter() - t_start) * 1000.0
                    with self._cond:
                        self._completed_requests += 1
                        self._total_prompt_tokens += prompt_len
                        self._total_completion_tokens += len(generated_ids)
                    res = RequestResult(
                        request_id=req.request_id,
                        status=RequestStatus.COMPLETED,
                        finish_reason=terminal_reason,
                        generated_token_ids=tuple(generated_ids),
                        text="".join(emitted_text_parts),
                        prompt_tokens=prompt_len,
                        completion_tokens=len(generated_ids),
                        ttft_ms=ttft_ms,
                        total_ms=total_ms,
                    )
                    _release_active_and_finish(res, ev)
                    return

                stream._push_event(ev)
                if len(generated_ids) < max_gen:
                    if stream.is_cancelled:
                        _finish_cancelled(step_idx)
                        return
                    logits = runner.decode_step(next_tok)

            raise RequestCancelledError("Unexpected loop termination")

        except DevicePoisonedError as exc:
            with self._cond:
                self._poisoned = True
                self._poison_reason = str(exc)
                self._failed_requests += 1
            total_ms = (time.perf_counter() - t_start) * 1000.0
            res = RequestResult(
                request_id=req.request_id,
                status=RequestStatus.FAILED,
                finish_reason=FinishReason.ERROR,
                generated_token_ids=tuple(generated_ids),
                text="".join(emitted_text_parts),
                prompt_tokens=prompt_len,
                completion_tokens=len(generated_ids),
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                error_message=str(exc),
            )
            _release_active_and_finish(
                res,
                TokenEvent(
                    request_id=req.request_id,
                    step_index=len(generated_ids),
                    token_id=None,
                    text_delta="",
                    finish_reason=FinishReason.ERROR,
                    prompt_tokens=prompt_len,
                    completion_tokens=len(generated_ids),
                ),
            )
        except Exception as exc:
            if isinstance(exc, BackendError) and "poisoned" in str(exc).lower():
                with self._cond:
                    self._poisoned = True
                    self._poison_reason = str(exc)
            _reset_once()
            with self._cond:
                self._failed_requests += 1
            total_ms = (time.perf_counter() - t_start) * 1000.0
            res = RequestResult(
                request_id=req.request_id,
                status=RequestStatus.FAILED,
                finish_reason=FinishReason.ERROR,
                generated_token_ids=tuple(generated_ids),
                text="".join(emitted_text_parts),
                prompt_tokens=prompt_len,
                completion_tokens=len(generated_ids),
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                error_message=f"{type(exc).__name__}: {exc}",
            )
            _release_active_and_finish(
                res,
                TokenEvent(
                    request_id=req.request_id,
                    step_index=len(generated_ids),
                    token_id=None,
                    text_delta="",
                    finish_reason=FinishReason.ERROR,
                    prompt_tokens=prompt_len,
                    completion_tokens=len(generated_ids),
                ),
            )
        finally:
            _reset_once()


__all__ = ["RequestStream", "RuntimeMetricsSnapshot", "S0RequestEngine"]
