"""TaskController implementing P6 single-model, multi-sample, fusion, and dynamic routing arms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ail.collaboration.verifier import estimate_answer_confidence, majority_vote_answers
from ail.contracts.collaboration import (
    CollabBudget,
    CollabPolicyKind,
    CollabSessionProtocol,
    CollabStepRecord,
    CollabTaskResult,
    CollabVerifierProtocol,
    StepAction,
    StepGenerationResult,
    TaskState,
)
from ail.contracts.runtime import SamplingParams


@dataclass(frozen=True)
class ControllerConfig:
    """Tunable parameters governing `TaskController` routing, voting, and early exit."""

    multi_samples: int = 2
    early_exit_threshold: float = 0.75
    require_verifier_for_early_exit: bool = True
    fusion_reconcile_on_disagree: bool = True
    fusion_reconcile_tokens: int = 64

    def __post_init__(self) -> None:
        if self.multi_samples < 2:
            raise ValueError(f"multi_samples must be >= 2, got {self.multi_samples}")
        if not (0.0 <= self.early_exit_threshold <= 1.0):
            raise ValueError(
                f"early_exit_threshold must be in [0.0, 1.0], got {self.early_exit_threshold}"
            )
        if self.fusion_reconcile_tokens < 8:
            raise ValueError(
                f"fusion_reconcile_tokens must be >= 8, got {self.fusion_reconcile_tokens}"
            )


@dataclass(frozen=True)
class _CandidateEval:
    text: str
    extracted: str
    passed: bool
    confidence: float
    reason: str
    step_gen: StepGenerationResult
    role_id: str
    model_id: str


class TaskController:
    """Orchestrates `Generate/Sync/Verify/Route/Commit/Finish` across ModelSession A and B."""

    def __init__(
        self,
        session_a: CollabSessionProtocol,
        session_b: CollabSessionProtocol,
        *,
        config: ControllerConfig = ControllerConfig(),
    ) -> None:
        self._session_a = session_a
        self._session_b = session_b
        self._cfg = config

    def run_task(
        self,
        task_id: str,
        prompt: str,
        *,
        policy: CollabPolicyKind,
        budget: CollabBudget,
        verifier: CollabVerifierProtocol,
    ) -> CollabTaskResult:
        """Execute one task under `policy` within `budget`, accounting every token & second."""
        self._session_a.reset()
        self._session_b.reset()
        state = TaskState(
            task_id=task_id,
            prompt=prompt,
            budget=budget,
            shared_text=prompt,
        )

        if policy == "single_a":
            escalated = self._run_single(state, self._session_a, verifier, is_b=False)
        elif policy == "single_b":
            escalated = self._run_single(state, self._session_b, verifier, is_b=True)
        elif policy == "multi_a":
            escalated = self._run_multi(state, self._session_a, verifier, is_b=False)
        elif policy == "multi_b":
            escalated = self._run_multi(state, self._session_b, verifier, is_b=True)
        elif policy == "independent_fusion":
            escalated = self._run_independent_fusion(state, verifier)
        elif policy == "dynamic_collab":
            escalated = self._run_dynamic_collab(state, verifier)
        else:
            raise ValueError(f"Unsupported CollabPolicyKind: {policy!r}")

        if not state.finished:
            state.finished = True
            if not state.stop_reason:
                state.stop_reason = "completed"
            self._append_record(
                state,
                action="finish",
                role_id=self._session_b.role_spec.role_id if escalated else self._session_a.role_spec.role_id,
                model_id=self._session_b.model_id if escalated else self._session_a.model_id,
                accepted=bool(state.final_answer),
                note=state.stop_reason,
            )

        final_passed, _, final_reason = verifier.verify(prompt, state.final_answer)
        extracted = verifier.extract_answer(state.final_answer)
        return CollabTaskResult(
            task_id=task_id,
            policy=policy,
            passed=final_passed,
            final_answer=state.final_answer,
            extracted_answer=extracted,
            verify_reason=final_reason,
            prompt_tokens=state.total_prompt_tokens,
            generated_tokens=state.total_generated_tokens,
            rejected_tokens=state.total_rejected_tokens,
            sync_tokens=state.total_sync_tokens,
            device_seconds=state.total_device_seconds,
            wall_seconds=state.total_wall_seconds,
            steps=len(state.history),
            escalated_to_b=escalated,
            stop_reason=state.stop_reason,
            history=tuple(state.history),
        )

    def _sampling_for(self, session: CollabSessionProtocol, *, sample_idx: int = 0) -> SamplingParams:
        role = session.role_spec
        temp = role.temperature if sample_idx == 0 else max(role.temperature, 0.35)
        seed = 1000 + sample_idx if temp > 0.0 else None
        return SamplingParams(
            max_tokens=role.max_step_tokens,
            temperature=temp,
            top_p=role.top_p,
            seed=seed,
            enable_thinking=role.enable_thinking,
        )

    def _remaining_tokens_budget(self, state: TaskState, requested_max: int) -> int:
        used = state.total_prompt_tokens + state.total_generated_tokens
        rem = state.budget.max_total_tokens - used
        if rem <= 0:
            return 0
        return min(requested_max, rem)

    def _budget_block_reason(self, state: TaskState) -> str | None:
        if state.total_prompt_tokens + state.total_generated_tokens >= state.budget.max_total_tokens:
            return "budget_exhausted_tokens"
        if len(state.history) >= state.budget.max_steps:
            return "budget_exhausted_steps"
        if state.total_wall_seconds >= state.budget.max_wall_seconds:
            return "budget_exhausted_wall"
        if (
            state.budget.max_sync_tokens is not None
            and state.total_sync_tokens >= state.budget.max_sync_tokens
        ):
            return "budget_exhausted_sync"
        return None

    def _append_record(
        self,
        state: TaskState,
        *,
        action: StepAction,
        role_id: str,
        model_id: str,
        prompt_tokens: int = 0,
        generated_tokens: int = 0,
        rejected_tokens: int = 0,
        sync_tokens: int = 0,
        device_seconds: float = 0.0,
        wall_seconds: float = 0.0,
        accepted: bool = True,
        confidence: float | None = None,
        text_delta: str = "",
        note: str = "",
    ) -> bool:
        if len(state.history) >= state.budget.max_steps:
            if not state.stop_reason:
                state.stop_reason = "budget_exhausted_steps"
            return False
        state.history.append(
            CollabStepRecord(
                step_index=len(state.history),
                action=action,
                role_id=role_id,
                model_id=model_id,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                rejected_tokens=rejected_tokens,
                sync_tokens=sync_tokens,
                device_seconds=device_seconds,
                wall_seconds=wall_seconds,
                accepted=accepted,
                confidence=confidence,
                text_delta=text_delta,
                note=note,
            )
        )
        return True

    def _generate_candidate(
        self,
        state: TaskState,
        session: CollabSessionProtocol,
        verifier: CollabVerifierProtocol,
        *,
        shared_text: str,
        sample_idx: int = 0,
        max_tokens_override: int | None = None,
    ) -> _CandidateEval | None:
        block = self._budget_block_reason(state)
        if block is not None:
            state.stop_reason = block
            return None
        if len(state.history) + 2 > state.budget.max_steps:
            state.stop_reason = "budget_exhausted_steps"
            return None
        role = session.role_spec
        desired = role.max_step_tokens if max_tokens_override is None else max_tokens_override
        pre_rem = self._remaining_tokens_budget(state, desired)
        if pre_rem <= 0:
            state.stop_reason = "budget_exhausted_tokens"
            return None

        pre_sync = session.sync_prefix(shared_text)
        used = state.total_prompt_tokens + state.total_generated_tokens
        max_tok = min(desired, state.budget.max_total_tokens - used - pre_sync.new_cursor)
        if max_tok <= 0:
            session.reset()
            state.stop_reason = "budget_exhausted_tokens"
            return None
        if (
            state.budget.max_sync_tokens is not None
            and state.total_sync_tokens + pre_sync.sync_tokens > state.budget.max_sync_tokens
        ):
            session.reset()
            state.stop_reason = "budget_exhausted_sync"
            return None

        sampling = self._sampling_for(session, sample_idx=sample_idx)
        gen = session.generate_step(shared_text, max_tokens=max_tok, sampling=sampling)
        total_step_sync = pre_sync.sync_tokens + gen.sync_tokens
        total_step_dev_s = pre_sync.device_seconds + gen.device_seconds
        passed, conf, reason = verifier.verify(state.prompt, gen.text)
        extracted = verifier.extract_answer(gen.text)
        state.branches.append(gen.text)
        self._append_record(
            state,
            action="generate",
            role_id=role.role_id,
            model_id=session.model_id,
            prompt_tokens=gen.prompt_tokens,
            generated_tokens=gen.generated_tokens,
            rejected_tokens=0,
            sync_tokens=total_step_sync,
            device_seconds=total_step_dev_s,
            wall_seconds=gen.wall_seconds,
            accepted=passed,
            confidence=conf,
            text_delta=gen.text,
            note=f"sample={sample_idx}:{reason}",
        )
        self._append_record(
            state,
            action="verify",
            role_id="verifier",
            model_id=session.model_id,
            accepted=passed,
            confidence=conf,
            note=f"extracted={extracted!r};{reason}",
        )
        return _CandidateEval(
            text=gen.text,
            extracted=extracted,
            passed=passed,
            confidence=conf,
            reason=reason,
            step_gen=gen,
            role_id=role.role_id,
            model_id=session.model_id,
        )

    def _commit_winner(
        self,
        state: TaskState,
        winner: _CandidateEval,
        all_candidates: Sequence[_CandidateEval],
        *,
        stop_reason: str,
    ) -> None:
        rejected = sum(
            cand.step_gen.generated_tokens
            for cand in all_candidates
            if cand is not winner
        )
        state.final_answer = winner.text
        state.shared_text = f"{state.prompt}\n\n{winner.text}"
        state.stop_reason = stop_reason
        self._append_record(
            state,
            action="commit",
            role_id=winner.role_id,
            model_id=winner.model_id,
            rejected_tokens=rejected,
            accepted=winner.passed,
            confidence=winner.confidence,
            text_delta=winner.text,
            note=stop_reason,
        )

    def _select_best_candidate(self, candidates: Sequence[_CandidateEval]) -> _CandidateEval:
        passing = [c for c in candidates if c.passed]
        if passing:
            return max(passing, key=lambda c: c.confidence)
        win_ans, win_cnt = majority_vote_answers([c.extracted for c in candidates])
        if win_ans and win_cnt >= 2:
            matching = [c for c in candidates if c.extracted == win_ans]
            return max(matching, key=lambda c: c.confidence)
        return max(candidates, key=lambda c: c.confidence)

    def _run_single(
        self,
        state: TaskState,
        session: CollabSessionProtocol,
        verifier: CollabVerifierProtocol,
        *,
        is_b: bool,
    ) -> bool:
        cand = self._generate_candidate(state, session, verifier, shared_text=state.prompt)
        if cand is not None:
            self._commit_winner(
                state,
                cand,
                (cand,),
                stop_reason="single_b_complete" if is_b else "single_a_complete",
            )
        return is_b

    def _run_multi(
        self,
        state: TaskState,
        session: CollabSessionProtocol,
        verifier: CollabVerifierProtocol,
        *,
        is_b: bool,
    ) -> bool:
        candidates: list[_CandidateEval] = []
        for idx in range(self._cfg.multi_samples):
            session.reset()
            cand = self._generate_candidate(
                state, session, verifier, shared_text=state.prompt, sample_idx=idx
            )
            if cand is None:
                break
            candidates.append(cand)
        if candidates:
            winner = self._select_best_candidate(candidates)
            self._commit_winner(
                state,
                winner,
                candidates,
                stop_reason=state.stop_reason or ("multi_b_voted" if is_b else "multi_a_voted"),
            )
        return is_b

    def _run_independent_fusion(
        self,
        state: TaskState,
        verifier: CollabVerifierProtocol,
    ) -> bool:
        candidates: list[_CandidateEval] = []
        cand_a = self._generate_candidate(state, self._session_a, verifier, shared_text=state.prompt)
        if cand_a is not None:
            candidates.append(cand_a)

        self._session_b.reset()
        cand_b = self._generate_candidate(state, self._session_b, verifier, shared_text=state.prompt)
        if cand_b is not None:
            candidates.append(cand_b)

        if not candidates:
            return cand_b is not None

        reconciled = False
        if (
            cand_a is not None
            and cand_b is not None
            and self._cfg.fusion_reconcile_on_disagree
            and cand_a.extracted != cand_b.extracted
            and self._budget_block_reason(state) is None
            and len(state.history) + 3 <= state.budget.max_steps
        ):
            reconcile_prompt = (
                f"{state.prompt}\n\n"
                f"Candidate A answer: {cand_a.extracted or cand_a.text}\n"
                f"Candidate B answer: {cand_b.extracted or cand_b.text}\n"
                "Verify which candidate is exact and output only `FINAL: <answer>`."
            )
            sync_b = self._session_b.sync_prefix(reconcile_prompt)
            if (
                state.budget.max_sync_tokens is not None
                and state.total_sync_tokens + sync_b.sync_tokens > state.budget.max_sync_tokens
            ):
                self._session_b.reset()
                state.stop_reason = "budget_exhausted_sync"
            else:
                self._append_record(
                    state,
                    action="sync",
                    role_id=self._session_b.role_spec.role_id,
                    model_id=self._session_b.model_id,
                    sync_tokens=sync_b.sync_tokens,
                    device_seconds=sync_b.device_seconds,
                    note=f"reconcile_rollback={sync_b.rolled_back_tokens}",
                )
                cand_r = self._generate_candidate(
                    state,
                    self._session_b,
                    verifier,
                    shared_text=reconcile_prompt,
                    max_tokens_override=self._cfg.fusion_reconcile_tokens,
                )
                if cand_r is not None:
                    candidates.append(cand_r)
                    reconciled = True

        winner = self._select_best_candidate(candidates)
        if cand_a is not None and cand_b is not None and cand_a.extracted == cand_b.extracted:
            stop = "fusion_agreed"
        elif reconciled:
            stop = "fusion_reconciled"
        else:
            stop = "fusion_selected_best"
        self._commit_winner(state, winner, candidates, stop_reason=state.stop_reason or stop)
        return cand_b is not None

    def _run_dynamic_collab(
        self,
        state: TaskState,
        verifier: CollabVerifierProtocol,
    ) -> bool:
        cand_a = self._generate_candidate(state, self._session_a, verifier, shared_text=state.prompt)
        if cand_a is None:
            return False

        exit_conf = (
            cand_a.confidence
            if self._cfg.require_verifier_for_early_exit
            else estimate_answer_confidence(cand_a.text, parsed=bool(cand_a.extracted))
        )
        should_exit = exit_conf >= self._cfg.early_exit_threshold and (
            cand_a.passed or not self._cfg.require_verifier_for_early_exit
        )
        if should_exit:
            self._commit_winner(state, cand_a, (cand_a,), stop_reason="early_exit_a")
            return False

        block_reason = self._budget_block_reason(state)
        if block_reason is None and len(state.history) + 4 > state.budget.max_steps:
            block_reason = "budget_exhausted_steps"
        if block_reason is not None:
            self._commit_winner(
                state, cand_a, (cand_a,), stop_reason=state.stop_reason or block_reason
            )
            return False

        # Route / escalate to ModelSession B with shared draft context.
        self._append_record(
            state,
            action="route",
            role_id=self._session_b.role_spec.role_id,
            model_id=self._session_b.model_id,
            note=f"escalate_from_a:passed={cand_a.passed},conf={cand_a.confidence:.2f}",
        )

        escalated_prompt = (
            f"{state.prompt}\n\n"
            f"Draft attempt ({cand_a.reason}): {cand_a.text}\n"
            "Re-solve carefully and finish with `FINAL: <answer>`."
        )
        sync_b = self._session_b.sync_prefix(escalated_prompt)
        if (
            state.budget.max_sync_tokens is not None
            and state.total_sync_tokens + sync_b.sync_tokens > state.budget.max_sync_tokens
        ):
            self._session_b.reset()
            self._commit_winner(
                state, cand_a, (cand_a,), stop_reason="budget_exhausted_sync"
            )
            return False
        self._append_record(
            state,
            action="sync",
            role_id=self._session_b.role_spec.role_id,
            model_id=self._session_b.model_id,
            sync_tokens=sync_b.sync_tokens,
            device_seconds=sync_b.device_seconds,
            note=f"escalate_rollback={sync_b.rolled_back_tokens}",
        )
        cand_b = self._generate_candidate(
            state, self._session_b, verifier, shared_text=escalated_prompt
        )
        if cand_b is None:
            self._commit_winner(
                state, cand_a, (cand_a,), stop_reason=state.stop_reason or "fallback_a_budget"
            )
            return True

        winner = self._select_best_candidate((cand_b, cand_a))
        self._commit_winner(
            state, winner, (cand_a, cand_b), stop_reason="escalated_b_commit"
        )
        return True


__all__ = ["ControllerConfig", "TaskController"]
