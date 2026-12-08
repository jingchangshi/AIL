"""Backend-neutral request runtime and serving runner contracts (P3)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math
from typing import Protocol, runtime_checkable

from ail.contracts.backend import HostArray
from ail.contracts.cache import BatchPlan, BatchStepOutput


class RequestStatus(str, Enum):
    """Lifecycle states of a single generation request."""

    QUEUED = "queued"
    PREFILLING = "prefilling"
    DECODING = "decoding"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class FinishReason(str, Enum):
    """Terminal finish reasons aligned with OpenAI Serving semantics."""

    STOP = "stop"
    LENGTH = "length"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass(frozen=True)
class ChatMessage:
    """Validated single chat turn message."""

    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError(
                f"role must be 'system', 'user', or 'assistant', got {self.role!r}"
            )
        if not isinstance(self.content, str):
            raise TypeError(f"content must be str, got {type(self.content).__name__}")


@dataclass(frozen=True)
class SamplingParams:
    """Validated sampling and stopping configuration for one request."""

    max_tokens: int = 256
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    stop: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None
    ignore_eos: bool = False
    enable_thinking: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError(f"max_tokens must be a positive int, got {self.max_tokens!r}")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0.0
        ):
            raise ValueError(f"temperature must be finite >= 0.0, got {self.temperature!r}")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 0:
            raise ValueError(f"top_k must be a non-negative int, got {self.top_k!r}")
        if (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not math.isfinite(self.top_p)
            or not (0.0 < float(self.top_p) <= 1.0)
        ):
            raise ValueError(f"top_p must be finite in (0.0, 1.0], got {self.top_p!r}")
        for seq in self.stop:
            if not isinstance(seq, str) or not seq:
                raise ValueError(f"stop sequences must be non-empty strings, got {seq!r}")
        for tid in self.stop_token_ids:
            if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                raise ValueError(f"stop_token_ids must be non-negative ints, got {tid!r}")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise ValueError(f"seed must be int or None, got {self.seed!r}")


@dataclass(frozen=True)
class GenerationRequest:
    """Normalized token-level generation request submitted to S0 runtime."""

    request_id: str
    prompt_token_ids: tuple[int, ...]
    sampling: SamplingParams
    created_at_monotonic: float

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id must be non-empty")
        if not self.prompt_token_ids:
            raise ValueError("prompt_token_ids must be non-empty")
        for tid in self.prompt_token_ids:
            if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                raise ValueError(f"prompt_token_ids entries must be non-negative ints, got {tid!r}")


@dataclass(frozen=True)
class TokenEvent:
    """Incremental decoded text/token event emitted during streaming."""

    request_id: str
    step_index: int
    token_id: int | None
    text_delta: str
    finish_reason: FinishReason | None
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class RequestResult:
    """Final aggregated outcome for a completed, cancelled, or failed request."""

    request_id: str
    status: RequestStatus
    finish_reason: FinishReason
    generated_token_ids: tuple[int, ...]
    text: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float | None
    total_ms: float
    error_message: str | None = None


@dataclass(frozen=True)
class RunnerHealthSnapshot:
    """Backend health and resource occupancy snapshot exported by the runtime."""

    is_ready: bool
    is_poisoned: bool
    model_id: str
    max_seq: int
    runtime_name: str
    worker_occupied_cids: int | None
    max_registered_cids: int | None
    hbm_used_bytes: int | None
    hbm_total_bytes: int | None
    poison_reason: str | None = None


@runtime_checkable
class IncrementalDecoder(Protocol):
    """Streaming token-to-UTF-8 incremental decoder boundary."""

    def push_token(self, token_id: int) -> str: ...

    def flush(self) -> str: ...


@runtime_checkable
class TextModelRunner(Protocol):
    """Backend-neutral single-request model execution interface for S0 runtime."""

    @property
    def model_id(self) -> str: ...

    @property
    def max_seq(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_ids(self) -> tuple[int, ...]: ...

    def encode_text(self, text: str) -> list[int]: ...

    def encode_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> list[int]: ...

    def new_incremental_decoder(self) -> IncrementalDecoder: ...

    def prefill(self, token_ids: Sequence[int]) -> HostArray: ...

    def decode_step(self, token_id: int) -> HostArray: ...

    def reset(self) -> None: ...

    def health_snapshot(self) -> RunnerHealthSnapshot: ...

    def close(self) -> None: ...


@runtime_checkable
class BatchedTextModelRunner(Protocol):
    """Backend-neutral multi-slot batched model execution contract for P4 runtime."""

    @property
    def model_id(self) -> str: ...

    @property
    def model_revision(self) -> str: ...

    @property
    def dtype(self) -> str: ...

    @property
    def max_seq(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_ids(self) -> tuple[int, ...]: ...

    @property
    def max_slots(self) -> int: ...

    @property
    def prefill_chunk_tokens(self) -> int: ...

    def encode_text(self, text: str) -> list[int]: ...

    def encode_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> list[int]: ...

    def new_incremental_decoder(self) -> IncrementalDecoder: ...

    def alloc_slot(self, slot_id: int) -> None: ...

    def reset_slot(self, slot_id: int) -> None: ...

    def free_slot(self, slot_id: int) -> None: ...

    def copy_slot_state(self, src_slot_id: int, dst_slot_id: int) -> None: ...

    def execute_batch_plan(self, plan: BatchPlan) -> BatchStepOutput: ...

    def health_snapshot(self) -> RunnerHealthSnapshot: ...

    def close(self) -> None: ...


@runtime_checkable
class RequestStreamProtocol(Protocol):
    """Stream handle contract returned by serving engines."""

    def events(self) -> Iterator[TokenEvent]: ...

    def result(self, timeout: float | None = None) -> RequestResult: ...

    def cancel(self) -> None: ...


@runtime_checkable
class RuntimeMetricsProtocol(Protocol):
    """Metrics snapshot contract consumed by HTTP /healthz and /metrics."""

    @property
    def queued_requests(self) -> int: ...

    @property
    def active_requests(self) -> int: ...

    @property
    def completed_requests(self) -> int: ...

    @property
    def cancelled_requests(self) -> int: ...

    @property
    def failed_requests(self) -> int: ...

    @property
    def total_prompt_tokens(self) -> int: ...

    @property
    def total_completion_tokens(self) -> int: ...

    @property
    def vm_rss_bytes(self) -> int: ...

    @property
    def vm_hwm_bytes(self) -> int: ...

    @property
    def runner_health(self) -> RunnerHealthSnapshot: ...


@runtime_checkable
class ServingRunnerMetaProtocol(Protocol):
    """Minimal runner metadata/tokenization contract exposed by engines to HTTP handlers."""

    @property
    def model_id(self) -> str: ...

    @property
    def max_seq(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_ids(self) -> tuple[int, ...]: ...

    def encode_text(self, text: str) -> list[int]: ...

    def encode_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> list[int]: ...


@runtime_checkable
class ServingEngineProtocol(Protocol):
    """Common engine contract implemented by S0 and S1/S2 serving engines."""

    def wait_ready(self, timeout: float | None = None) -> None: ...

    @property
    def runner(self) -> ServingRunnerMetaProtocol: ...

    def submit(
        self,
        prompt_token_ids: Sequence[int],
        *,
        sampling: SamplingParams | None = None,
        request_id: str | None = None,
    ) -> RequestStreamProtocol: ...

    def metrics_snapshot(self) -> RuntimeMetricsProtocol: ...

    def close(self, timeout: float | None = 30.0) -> None: ...


__all__ = [
    "BatchedTextModelRunner",
    "ChatMessage",
    "FinishReason",
    "GenerationRequest",
    "IncrementalDecoder",
    "RequestResult",
    "RequestStatus",
    "RequestStreamProtocol",
    "RunnerHealthSnapshot",
    "RuntimeMetricsProtocol",
    "SamplingParams",
    "ServingEngineProtocol",
    "ServingRunnerMetaProtocol",
    "TextModelRunner",
    "TokenEvent",
]
