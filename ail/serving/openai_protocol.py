"""OpenAI-compatible JSON/SSE serialization and request validation (P3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import uuid

from ail.contracts.errors import RequestRejectedError
from ail.contracts.runtime import (
    ChatMessage,
    FinishReason,
    RequestResult,
    SamplingParams,
    ServingRunnerMetaProtocol,
    TokenEvent,
)
from ail.runtime.engine import RuntimeMetricsSnapshot

type JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

SSE_DONE_BYTES = b"data: [DONE]\n\n"


@dataclass(frozen=True)
class ParsedHttpRequest:
    """Validated HTTP completion/chat request converted to prompt token IDs."""

    request_id: str
    is_chat: bool
    model: str
    prompt_token_ids: tuple[int, ...]
    sampling: SamplingParams
    stream: bool


def _require_bool(val: JsonValue, name: str, *, default: bool) -> bool:
    if val is None:
        return default
    if not isinstance(val, bool):
        raise RequestRejectedError(f"{name} must be boolean, got {type(val).__name__}")
    return val


def _require_int(val: JsonValue, name: str, *, default: int) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise RequestRejectedError(f"{name} must be integer, got {val!r}")
    return val


def _require_float(val: JsonValue, name: str, *, default: float) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise RequestRejectedError(f"{name} must be finite number, got {val!r}")
    return float(val)


def _parse_stop_sequences(raw_stop: JsonValue) -> tuple[str, ...]:
    if raw_stop is None:
        return ()
    if isinstance(raw_stop, str):
        return (raw_stop,) if raw_stop else ()
    if isinstance(raw_stop, list):
        out: list[str] = []
        for item in raw_stop:
            if not isinstance(item, str) or not item:
                raise RequestRejectedError("stop list entries must be non-empty strings")
            out.append(item)
        return tuple(out)
    raise RequestRejectedError("stop must be a string or list of strings")


def _parse_stop_token_ids(raw_ids: JsonValue) -> tuple[int, ...]:
    if raw_ids is None:
        return ()
    if not isinstance(raw_ids, list):
        raise RequestRejectedError("stop_token_ids must be a list of integers")
    out: list[int] = []
    for item in raw_ids:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise RequestRejectedError(f"Invalid stop_token_id {item!r}")
        out.append(item)
    return tuple(out)


def _parse_sampling(payload: dict[str, JsonValue]) -> SamplingParams:
    max_tokens = _require_int(payload.get("max_tokens"), "max_tokens", default=256)
    max_completion = payload.get("max_completion_tokens")
    if max_completion is not None and payload.get("max_tokens") is None:
        max_tokens = _require_int(max_completion, "max_completion_tokens", default=256)
    temperature = _require_float(payload.get("temperature"), "temperature", default=0.0)
    top_k = _require_int(payload.get("top_k"), "top_k", default=0)
    top_p = _require_float(payload.get("top_p"), "top_p", default=1.0)
    stop = _parse_stop_sequences(payload.get("stop"))
    stop_token_ids = _parse_stop_token_ids(payload.get("stop_token_ids"))
    raw_seed = payload.get("seed")
    seed: int | None = None
    if raw_seed is not None:
        seed = _require_int(raw_seed, "seed", default=0)
    ignore_eos = _require_bool(payload.get("ignore_eos"), "ignore_eos", default=False)
    enable_thinking = _require_bool(payload.get("enable_thinking"), "enable_thinking", default=False)
    chat_kwargs = payload.get("chat_template_kwargs")
    if isinstance(chat_kwargs, dict) and "enable_thinking" in chat_kwargs:
        enable_thinking = _require_bool(
            chat_kwargs.get("enable_thinking"),
            "chat_template_kwargs.enable_thinking",
            default=enable_thinking,
        )
    try:
        return SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop=stop,
            stop_token_ids=stop_token_ids,
            seed=seed,
            ignore_eos=ignore_eos,
            enable_thinking=enable_thinking,
        )
    except ValueError as exc:
        raise RequestRejectedError(str(exc)) from exc


def parse_completion_request(
    raw_body: bytes,
    *,
    is_chat: bool,
    runner: ServingRunnerMetaProtocol,
) -> ParsedHttpRequest:
    """Parse and validate an OpenAI `/v1/chat/completions` or `/v1/completions` payload."""
    try:
        decoded = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RequestRejectedError(f"Invalid JSON request body: {exc}") from exc
    if not isinstance(decoded, dict):
        raise RequestRejectedError("Request body must be a JSON object")

    raw_model = decoded.get("model")
    if raw_model is None:
        model = runner.model_id
    elif isinstance(raw_model, str) and raw_model.strip():
        model = raw_model.strip()
    else:
        raise RequestRejectedError("model must be a non-empty string")
    if model != runner.model_id:
        raise RequestRejectedError(
            f"Unknown model {model!r}; active model is {runner.model_id!r}"
        )

    stream = _require_bool(decoded.get("stream"), "stream", default=False)
    sampling = _parse_sampling(decoded)

    if is_chat:
        raw_msgs = decoded.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise RequestRejectedError("messages must be a non-empty list")
        validated_msgs: list[dict[str, str]] = []
        for idx, item in enumerate(raw_msgs):
            if not isinstance(item, dict):
                raise RequestRejectedError(f"messages[{idx}] must be an object")
            role = item.get("role")
            content = item.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise RequestRejectedError(
                    f"messages[{idx}] must contain string 'role' and 'content'"
                )
            try:
                cm = ChatMessage(role=role, content=content)
            except (TypeError, ValueError) as exc:
                raise RequestRejectedError(str(exc)) from exc
            validated_msgs.append({"role": cm.role, "content": cm.content})
        prompt_ids = runner.encode_chat(
            validated_msgs,
            enable_thinking=sampling.enable_thinking,
        )
        prefix = "chatcmpl"
    else:
        raw_prompt = decoded.get("prompt")
        if isinstance(raw_prompt, str):
            prompt_ids = runner.encode_text(raw_prompt)
        elif isinstance(raw_prompt, list) and all(
            isinstance(x, int) and not isinstance(x, bool) for x in raw_prompt
        ):
            prompt_ids = [int(x) for x in raw_prompt]
        else:
            raise RequestRejectedError("prompt must be a string or list of token IDs")
        if not prompt_ids:
            raise RequestRejectedError("prompt must encode to at least 1 token")
        prefix = "cmpl"

    return ParsedHttpRequest(
        request_id=f"{prefix}-{uuid.uuid4().hex[:16]}",
        is_chat=is_chat,
        model=model,
        prompt_token_ids=tuple(prompt_ids),
        sampling=sampling,
        stream=stream,
    )


def format_openai_error(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
) -> bytes:
    """Serialize standard OpenAI JSON error payload."""
    payload: dict[str, JsonValue] = {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
        }
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def format_models_response(model_id: str, max_seq: int, *, created: int = 0) -> bytes:
    """Serialize `/v1/models` response."""
    payload: dict[str, JsonValue] = {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": created,
                "owned_by": "ail",
                "max_model_len": max_seq,
            }
        ],
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def format_health_response(snapshot: RuntimeMetricsSnapshot) -> bytes:
    """Serialize `/healthz` JSON status."""
    rh = snapshot.runner_health
    payload: dict[str, JsonValue] = {
        "status": "ok" if rh.is_ready else "unhealthy",
        "ready": rh.is_ready,
        "poisoned": rh.is_poisoned,
        "poison_reason": rh.poison_reason,
        "model_id": rh.model_id,
        "runtime": rh.runtime_name,
        "max_seq": rh.max_seq,
        "worker_occupied_cids": rh.worker_occupied_cids,
        "max_registered_cids": rh.max_registered_cids,
        "queued_requests": snapshot.queued_requests,
        "active_requests": snapshot.active_requests,
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def format_metrics_json(snapshot: RuntimeMetricsSnapshot) -> bytes:
    """Serialize `/metrics?format=json` telemetry payload."""
    rh = snapshot.runner_health
    payload: dict[str, JsonValue] = {
        "queued_requests": snapshot.queued_requests,
        "active_requests": snapshot.active_requests,
        "completed_requests": snapshot.completed_requests,
        "cancelled_requests": snapshot.cancelled_requests,
        "failed_requests": snapshot.failed_requests,
        "total_prompt_tokens": snapshot.total_prompt_tokens,
        "total_completion_tokens": snapshot.total_completion_tokens,
        "vm_rss_bytes": snapshot.vm_rss_bytes,
        "vm_hwm_bytes": snapshot.vm_hwm_bytes,
        "worker_occupied_cids": rh.worker_occupied_cids,
        "max_registered_cids": rh.max_registered_cids,
        "hbm_used_bytes": rh.hbm_used_bytes,
        "hbm_total_bytes": rh.hbm_total_bytes,
        "is_ready": rh.is_ready,
        "is_poisoned": rh.is_poisoned,
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def format_metrics_text(snapshot: RuntimeMetricsSnapshot) -> bytes:
    """Serialize Prometheus exposition text metrics."""
    rh = snapshot.runner_health
    lines = [
        f"ail_requests_queued {snapshot.queued_requests}",
        f"ail_requests_active {snapshot.active_requests}",
        f"ail_requests_completed_total {snapshot.completed_requests}",
        f"ail_requests_cancelled_total {snapshot.cancelled_requests}",
        f"ail_requests_failed_total {snapshot.failed_requests}",
        f"ail_prompt_tokens_total {snapshot.total_prompt_tokens}",
        f"ail_completion_tokens_total {snapshot.total_completion_tokens}",
        f"ail_host_vm_rss_bytes {snapshot.vm_rss_bytes}",
        f"ail_host_vm_hwm_bytes {snapshot.vm_hwm_bytes}",
        f"ail_runner_ready {1 if rh.is_ready else 0}",
        f"ail_runner_poisoned {1 if rh.is_poisoned else 0}",
    ]
    if rh.worker_occupied_cids is not None:
        lines.append(f"ail_worker_occupied_cids {rh.worker_occupied_cids}")
    if rh.hbm_used_bytes is not None:
        lines.append(f"ail_hbm_used_bytes {rh.hbm_used_bytes}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _api_finish_reason(reason: FinishReason | None) -> str | None:
    if reason is None:
        return None
    return reason.value


def format_chat_completion_response(
    result: RequestResult,
    *,
    model_id: str,
    created: int,
) -> bytes:
    """Serialize non-streaming `/v1/chat/completions` JSON response."""
    payload: dict[str, JsonValue] = {
        "id": result.request_id,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result.text,
                },
                "finish_reason": _api_finish_reason(result.finish_reason),
            }
        ],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        },
        "ail_timing_ms": {
            "ttft_ms": result.ttft_ms,
            "total_ms": result.total_ms,
        },
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def format_text_completion_response(
    result: RequestResult,
    *,
    model_id: str,
    created: int,
) -> bytes:
    """Serialize non-streaming `/v1/completions` JSON response."""
    payload: dict[str, JsonValue] = {
        "id": result.request_id,
        "object": "text_completion",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "text": result.text,
                "finish_reason": _api_finish_reason(result.finish_reason),
            }
        ],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        },
        "ail_timing_ms": {
            "ttft_ms": result.ttft_ms,
            "total_ms": result.total_ms,
        },
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def format_sse_chunk(
    event: TokenEvent,
    *,
    is_chat: bool,
    model_id: str,
    created: int,
    include_role: bool,
) -> bytes:
    """Serialize one `TokenEvent` as an OpenAI SSE `data: ...\\n\\n` frame."""
    fin = _api_finish_reason(event.finish_reason)
    if is_chat:
        delta: dict[str, JsonValue] = {}
        if include_role:
            delta["role"] = "assistant"
        if event.text_delta or fin is None:
            delta["content"] = event.text_delta
        payload: dict[str, JsonValue] = {
            "id": event.request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": fin,
                }
            ],
        }
    else:
        payload = {
            "id": event.request_id,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "text": event.text_delta,
                    "finish_reason": fin,
                }
            ],
        }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


__all__ = [
    "JsonValue",
    "ParsedHttpRequest",
    "SSE_DONE_BYTES",
    "format_chat_completion_response",
    "format_health_response",
    "format_metrics_json",
    "format_metrics_text",
    "format_models_response",
    "format_openai_error",
    "format_sse_chunk",
    "format_text_completion_response",
    "parse_completion_request",
]
