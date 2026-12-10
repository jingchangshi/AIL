"""Per-model `CollabSessionProtocol` implementation over AIL `ServingEngineProtocol`."""

from __future__ import annotations

from collections.abc import Sequence
import time

from ail.contracts.collaboration import (
    CollabSessionProtocol,
    ModelRoleSpec,
    StepGenerationResult,
    SyncResult,
)
from ail.contracts.errors import BackendError
from ail.contracts.runtime import RequestStatus, SamplingParams, ServingEngineProtocol


def _longest_common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


class EngineModelSession(CollabSessionProtocol):
    """Stateful model session tracking token cursor, prefix delta, and rollback over an engine."""

    def __init__(
        self,
        engine: ServingEngineProtocol,
        role_spec: ModelRoleSpec,
        *,
        use_chat_template: bool = True,
        request_timeout_s: float = 120.0,
    ) -> None:
        self._engine = engine
        self._role = role_spec
        self._use_chat_template = bool(use_chat_template)
        self._request_timeout_s = float(request_timeout_s)
        self._cached_tokens: list[int] = []
        self._state_version = 0

    @property
    def role_spec(self) -> ModelRoleSpec:
        return self._role

    @property
    def model_id(self) -> str:
        return self._role.model_id

    @property
    def token_cursor(self) -> int:
        return len(self._cached_tokens)

    @property
    def state_version(self) -> int:
        return self._state_version

    def _encode_shared_text(self, shared_text: str) -> list[int]:
        runner = self._engine.runner
        if not self._use_chat_template:
            return list(runner.encode_text(shared_text))
        messages: list[dict[str, str]] = []
        if self._role.system_prompt.strip():
            messages.append({"role": "system", "content": self._role.system_prompt.strip()})
        messages.append({"role": "user", "content": shared_text})
        return list(runner.encode_chat(messages, enable_thinking=self._role.enable_thinking))

    def sync_prefix(self, shared_text: str) -> SyncResult:
        t0 = time.perf_counter()
        target_tokens = self._encode_shared_text(shared_text)
        lcp = _longest_common_prefix(self._cached_tokens, target_tokens)
        rolled_back = len(self._cached_tokens) - lcp
        sync_tokens = len(target_tokens) - lcp
        self._cached_tokens = target_tokens
        if rolled_back > 0 or sync_tokens > 0:
            self._state_version += 1
        elapsed = max(0.0, time.perf_counter() - t0)
        return SyncResult(
            sync_tokens=sync_tokens,
            rolled_back_tokens=rolled_back,
            new_cursor=len(self._cached_tokens),
            state_version=self._state_version,
            device_seconds=elapsed,
        )

    def generate_step(
        self,
        shared_text: str,
        *,
        max_tokens: int,
        sampling: SamplingParams,
        stop_sequences: Sequence[str] = (),
    ) -> StepGenerationResult:
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        sync_res = self.sync_prefix(shared_text)
        prompt_tokens_ids = list(self._cached_tokens)
        stops = tuple(stop_sequences) if stop_sequences else sampling.stop
        eff_sampling = SamplingParams(
            max_tokens=max_tokens,
            temperature=sampling.temperature,
            top_k=sampling.top_k,
            top_p=sampling.top_p,
            stop=stops,
            stop_token_ids=sampling.stop_token_ids,
            seed=sampling.seed,
            ignore_eos=sampling.ignore_eos,
            enable_thinking=self._role.enable_thinking,
        )

        t0 = time.perf_counter()
        stream = self._engine.submit(prompt_tokens_ids, sampling=eff_sampling)
        res = stream.result(timeout=self._request_timeout_s)
        wall_s = max(0.0, time.perf_counter() - t0)
        if res.status != RequestStatus.COMPLETED:
            raise BackendError(
                f"ModelSession {self._role.role_id!r} failed ({res.status.value}): {res.error_message}"
            )
        self._cached_tokens = [*prompt_tokens_ids, *(int(t) for t in res.generated_token_ids)]
        self._state_version += 1
        device_s = max(wall_s, float(res.total_ms) / 1000.0) * self._role.cost_weight
        return StepGenerationResult(
            text=res.text,
            prompt_tokens=int(res.prompt_tokens),
            generated_tokens=int(res.completion_tokens),
            sync_tokens=sync_res.sync_tokens,
            device_seconds=device_s,
            wall_seconds=wall_s,
            finish_reason=res.finish_reason.value,
            mean_logprob=None,
        )

    def reset(self) -> None:
        self._cached_tokens.clear()
        self._state_version = 0


__all__ = ["EngineModelSession"]
