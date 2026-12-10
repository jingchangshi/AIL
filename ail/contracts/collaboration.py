"""Collaborative inference contracts for P6 task controller, model sessions, and Pareto evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Literal, Protocol, runtime_checkable

from ail.contracts.runtime import SamplingParams

CollabPolicyKind = Literal[
    "single_a",
    "single_b",
    "multi_a",
    "multi_b",
    "independent_fusion",
    "dynamic_collab",
]
StepAction = Literal["generate", "sync", "verify", "route", "commit", "finish"]
TokenFusionDecision = Literal["recommend_further_study", "defer_token_level_fusion"]


@dataclass(frozen=True)
class CollabBudget:
    """Hard resource limits enforced across a single collaborative task execution."""

    max_total_tokens: int
    max_steps: int
    max_wall_seconds: float
    max_sync_tokens: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_total_tokens, bool)
            or not isinstance(self.max_total_tokens, int)
            or self.max_total_tokens < 1
        ):
            raise ValueError(f"max_total_tokens must be >= 1, got {self.max_total_tokens!r}")
        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps < 1
        ):
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps!r}")
        if (
            isinstance(self.max_wall_seconds, bool)
            or not isinstance(self.max_wall_seconds, (int, float))
            or not math.isfinite(self.max_wall_seconds)
            or float(self.max_wall_seconds) <= 0.0
        ):
            raise ValueError(f"max_wall_seconds must be finite > 0, got {self.max_wall_seconds!r}")
        if self.max_sync_tokens is not None and (
            isinstance(self.max_sync_tokens, bool)
            or not isinstance(self.max_sync_tokens, int)
            or self.max_sync_tokens < 0
        ):
            raise ValueError(
                f"max_sync_tokens must be >= 0 or None, got {self.max_sync_tokens!r}"
            )


@dataclass(frozen=True)
class ModelRoleSpec:
    """Configuration for a logical model role (`ModelSession A` / `ModelSession B`)."""

    role_id: str
    model_id: str
    temperature: float = 0.0
    top_p: float = 1.0
    max_step_tokens: int = 128
    enable_thinking: bool = False
    system_prompt: str = ""
    cost_weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.role_id.strip():
            raise ValueError("role_id must be non-empty")
        if not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        if (
            isinstance(self.max_step_tokens, bool)
            or not isinstance(self.max_step_tokens, int)
            or self.max_step_tokens < 1
        ):
            raise ValueError(f"max_step_tokens must be >= 1, got {self.max_step_tokens!r}")
        if (
            isinstance(self.cost_weight, bool)
            or not isinstance(self.cost_weight, (int, float))
            or not math.isfinite(self.cost_weight)
            or float(self.cost_weight) <= 0.0
        ):
            raise ValueError(f"cost_weight must be finite > 0, got {self.cost_weight!r}")


@dataclass(frozen=True)
class SyncResult:
    """Accounting result returned when synchronizing a `ModelSession` to shared context."""

    sync_tokens: int
    rolled_back_tokens: int
    new_cursor: int
    state_version: int
    device_seconds: float


@dataclass(frozen=True)
class StepGenerationResult:
    """Outcome of a single bounded generation step executed by a `ModelSession`."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    sync_tokens: int
    device_seconds: float
    wall_seconds: float
    finish_reason: str
    mean_logprob: float | None = None


@dataclass(frozen=True)
class CollabStepRecord:
    """Structured trace event emitted for every action inside `TaskController`."""

    step_index: int
    action: StepAction
    role_id: str
    model_id: str
    prompt_tokens: int
    generated_tokens: int
    rejected_tokens: int
    sync_tokens: int
    device_seconds: float
    wall_seconds: float
    accepted: bool
    confidence: float | None = None
    text_delta: str = ""
    note: str = ""


@dataclass
class TaskState:
    """Mutable logical task state shared across collaborating model sessions."""

    task_id: str
    prompt: str
    budget: CollabBudget
    shared_text: str = ""
    branches: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    history: list[CollabStepRecord] = field(default_factory=list)
    finished: bool = False
    final_answer: str = ""
    stop_reason: str = ""

    @property
    def total_prompt_tokens(self) -> int:
        return sum(r.prompt_tokens for r in self.history)

    @property
    def total_generated_tokens(self) -> int:
        return sum(r.generated_tokens for r in self.history)

    @property
    def total_rejected_tokens(self) -> int:
        return sum(r.rejected_tokens for r in self.history)

    @property
    def total_sync_tokens(self) -> int:
        return sum(r.sync_tokens for r in self.history)

    @property
    def total_device_seconds(self) -> float:
        return sum(r.device_seconds for r in self.history)

    @property
    def total_wall_seconds(self) -> float:
        return sum(r.wall_seconds for r in self.history)


@dataclass(frozen=True)
class CollabTaskResult:
    """Completed per-task outcome and cost summary for one policy execution."""

    task_id: str
    policy: CollabPolicyKind
    passed: bool
    final_answer: str
    extracted_answer: str
    verify_reason: str
    prompt_tokens: int
    generated_tokens: int
    rejected_tokens: int
    sync_tokens: int
    device_seconds: float
    wall_seconds: float
    steps: int
    escalated_to_b: bool
    stop_reason: str
    history: tuple[CollabStepRecord, ...]

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.generated_tokens


@dataclass(frozen=True)
class ParetoPoint:
    """Aggregated quality-cost point with bootstrap confidence interval for one policy."""

    policy: CollabPolicyKind
    num_tasks: int
    num_passed: int
    success_rate: float
    success_rate_ci_low: float
    success_rate_ci_high: float
    mean_prompt_tokens: float
    mean_generated_tokens: float
    mean_rejected_tokens: float
    mean_sync_tokens: float
    mean_total_tokens: float
    mean_device_seconds: float
    mean_wall_seconds: float
    cost_per_success_tokens: float | None
    cost_per_success_device_s: float | None
    is_pareto_optimal: bool


@dataclass(frozen=True)
class ParetoReport:
    """Complete P6 comparison report across baseline and collaborative arms."""

    cost_metric: Literal["device_seconds", "total_tokens"]
    bootstrap_samples: int
    seed: int
    points: tuple[ParetoPoint, ...]
    pareto_policies: tuple[CollabPolicyKind, ...]
    token_fusion_decision: TokenFusionDecision
    decision_reason: str


@runtime_checkable
class CollabSessionProtocol(Protocol):
    """Per-model logical session owning its tokenizer cursor, prefix state, and engine link."""

    @property
    def role_spec(self) -> ModelRoleSpec: ...

    @property
    def model_id(self) -> str: ...

    @property
    def token_cursor(self) -> int: ...

    @property
    def state_version(self) -> int: ...

    def sync_prefix(self, shared_text: str) -> SyncResult: ...

    def generate_step(
        self,
        shared_text: str,
        *,
        max_tokens: int,
        sampling: SamplingParams,
        stop_sequences: Sequence[str] = (),
    ) -> StepGenerationResult: ...

    def reset(self) -> None: ...


@runtime_checkable
class CollabVerifierProtocol(Protocol):
    """Task-level deterministic verifier or calibration scorer used for routing & evaluation."""

    def extract_answer(self, text: str) -> str: ...

    def verify(self, prompt: str, text: str) -> tuple[bool, float, str]: ...


__all__ = [
    "CollabBudget",
    "CollabPolicyKind",
    "CollabSessionProtocol",
    "CollabStepRecord",
    "CollabTaskResult",
    "CollabVerifierProtocol",
    "ModelRoleSpec",
    "ParetoPoint",
    "ParetoReport",
    "StepAction",
    "StepGenerationResult",
    "SyncResult",
    "TaskState",
    "TokenFusionDecision",
]
