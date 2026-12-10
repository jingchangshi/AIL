"""P6 Collaborative Inference Pareto benchmark CLI & simulation/real-NPU experiment runner."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import sys

from ail.collaboration.controller import ControllerConfig, TaskController
from ail.collaboration.pareto import evaluate_pareto_frontier
from ail.collaboration.session import EngineModelSession
from ail.contracts.collaboration import (
    CollabBudget,
    CollabPolicyKind,
    CollabSessionProtocol,
    CollabTaskResult,
    ModelRoleSpec,
    ParetoReport,
    StepGenerationResult,
    SyncResult,
)
from ail.contracts.runtime import SamplingParams, ServingEngineProtocol
from experiments.collaboration.tasks import CollabBenchmarkTask, build_p6_benchmark_tasks

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_POLICIES: tuple[CollabPolicyKind, ...] = (
    "single_a",
    "single_b",
    "multi_a",
    "multi_b",
    "independent_fusion",
    "dynamic_collab",
)
_RECON_A_RE = re.compile(r"Candidate A answer:\s*([^\n\r]+)")
_RECON_B_RE = re.compile(r"Candidate B answer:\s*([^\n\r]+)")


def default_evidence_dir() -> Path:
    env_dir = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "p6" if Path(env_dir).name != "p6" else Path(env_dir)
    for base in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        cand = base / ".ail_evidence"
        if cand.is_dir():
            return cand / "p6"
    return REPO_ROOT / ".tmp_p6_evidence"


def resolve_weights_dir() -> Path | None:
    for env_key in ("AIL_FULL_WEIGHTS_DIR", "AIL_GDN_WEIGHTS_DIR", "AIL_WEIGHTS_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw and (Path(raw) / "p2_1_text_inventory_manifest.json").is_file():
            return Path(raw)
    for base in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        cand = base / ".ail_weights" / "qwen3_8_27b"
        if (cand / "p2_1_text_inventory_manifest.json").is_file():
            return cand
    return None


class _CalibratedSimSession(CollabSessionProtocol):
    """Deterministic calibrated CPU simulation session modeling A/B accuracy-cost tradeoffs."""

    def __init__(
        self,
        role_spec: ModelRoleSpec,
        task_map: dict[str, CollabBenchmarkTask],
        *,
        easy_correct: bool,
        hard_correct: bool,
        sec_per_token: float,
        prompt_token_scale: float = 1.0,
        gen_tokens: int = 24,
        weak_on_easy: bool = False,
        fail_multi_retry: bool = False,
    ) -> None:
        self._role = role_spec
        self._tasks = task_map
        self._easy_correct = easy_correct
        self._hard_correct = hard_correct
        self._sec_per_token = sec_per_token
        self._prompt_token_scale = prompt_token_scale
        self._gen_tokens = gen_tokens
        self._weak_on_easy = weak_on_easy
        self._fail_multi_retry = fail_multi_retry
        self._cached_words: list[str] = []
        self._state_version = 0
        self._calls = 0

    @property
    def role_spec(self) -> ModelRoleSpec:
        return self._role

    @property
    def model_id(self) -> str:
        return self._role.model_id

    @property
    def token_cursor(self) -> int:
        return len(self._cached_words)

    @property
    def state_version(self) -> int:
        return self._state_version

    def _match_task(self, shared_text: str) -> CollabBenchmarkTask | None:
        for task in self._tasks.values():
            if task.prompt in shared_text:
                return task
        return None

    def sync_prefix(self, shared_text: str) -> SyncResult:
        words = shared_text.split()
        limit = min(len(words), len(self._cached_words))
        lcp = 0
        while lcp < limit and words[lcp] == self._cached_words[lcp]:
            lcp += 1
        rolled_back = len(self._cached_words) - lcp
        sync_tokens = max(0, int(round((len(words) - lcp) * self._prompt_token_scale)))
        self._cached_words = list(words)
        if rolled_back > 0 or sync_tokens > 0:
            self._state_version += 1
        return SyncResult(
            sync_tokens=sync_tokens,
            rolled_back_tokens=rolled_back,
            new_cursor=len(self._cached_words),
            state_version=self._state_version,
            device_seconds=sync_tokens * 0.0005 * self._role.cost_weight,
        )

    def generate_step(
        self,
        shared_text: str,
        *,
        max_tokens: int,
        sampling: SamplingParams,
        stop_sequences: Sequence[str] = (),
    ) -> StepGenerationResult:
        _ = stop_sequences
        sync_res = self.sync_prefix(shared_text)
        self._calls += 1
        prompt_toks = max(8, int(round(len(shared_text.split()) * 1.3 * self._prompt_token_scale)))
        task = self._match_task(shared_text)
        is_reconcile = "Candidate A answer:" in shared_text and "Candidate B answer:" in shared_text

        correct = True
        ans = "0"
        if task is not None:
            ans = task.expected_answer
            if is_reconcile and self._hard_correct:
                correct = True
            elif task.tier == "easy":
                correct = self._easy_correct and not (self._weak_on_easy and sampling.temperature > 0.0)
            else:
                if sampling.temperature > 0.0 and not self._fail_multi_retry and task.task_id.endswith(("07", "09")):
                    correct = True
                else:
                    correct = self._hard_correct

        gen_tok = min(max_tokens, self._gen_tokens)
        if correct:
            text = f"Verified result.\nFINAL: {ans}"
        else:
            wrong = "999" if ans.lstrip("-").isdigit() else ("D" if ans != "D" else "B")
            text = f"Maybe unsure estimate.\nFINAL: {wrong}"

        self._cached_words.extend(text.split())
        self._state_version += 1
        dev_s = (prompt_toks * 0.0004 + gen_tok * self._sec_per_token) * self._role.cost_weight
        return StepGenerationResult(
            text=text,
            prompt_tokens=prompt_toks,
            generated_tokens=gen_tok,
            sync_tokens=sync_res.sync_tokens,
            device_seconds=dev_s,
            wall_seconds=dev_s,
            finish_reason="stop",
            mean_logprob=-0.12 if correct else -1.45,
        )

    def reset(self) -> None:
        self._cached_words.clear()
        self._state_version = 0
        self._calls = 0


def _report_to_dict(report: ParetoReport) -> dict[str, object]:
    return {
        "cost_metric": report.cost_metric,
        "bootstrap_samples": report.bootstrap_samples,
        "seed": report.seed,
        "pareto_policies": list(report.pareto_policies),
        "token_fusion_decision": report.token_fusion_decision,
        "decision_reason": report.decision_reason,
        "points": [asdict(pt) for pt in report.points],
    }


def run_six_arm_suite(
    session_a: CollabSessionProtocol,
    session_b: CollabSessionProtocol,
    tasks: Sequence[CollabBenchmarkTask],
    *,
    budget: CollabBudget,
    controller_cfg: ControllerConfig = ControllerConfig(),
) -> tuple[list[CollabTaskResult], ParetoReport, ParetoReport]:
    """Execute all 6 P6 policies across `tasks` and return results + device/token Pareto reports."""
    controller = TaskController(session_a, session_b, config=controller_cfg)
    results: list[CollabTaskResult] = []
    for policy in ALL_POLICIES:
        for task in tasks:
            results.append(
                controller.run_task(
                    task.task_id,
                    task.prompt,
                    policy=policy,
                    budget=budget,
                    verifier=task.verifier,
                )
            )
    pareto_dev = evaluate_pareto_frontier(results, cost_metric="device_seconds", bootstrap_samples=2000, seed=42)
    pareto_tok = evaluate_pareto_frontier(results, cost_metric="total_tokens", bootstrap_samples=2000, seed=42)
    return results, pareto_dev, pareto_tok


def run_cpu_sim_experiment(*, output_path: Path | None = None) -> dict[str, object]:
    """Run calibrated CPU simulation benchmark across both beneficial & adversarial regimes."""
    tasks = build_p6_benchmark_tasks()
    task_map = {t.task_id: t for t in tasks}
    budget = CollabBudget(max_total_tokens=2048, max_steps=16, max_wall_seconds=60.0)

    # Regime 1: Complementary Model A (fast, solves easy) + Model B (strong/expensive, solves all).
    role_a = ModelRoleSpec("model_a_fast", "sim-fast-a", max_step_tokens=64, cost_weight=1.0)
    role_b = ModelRoleSpec("model_b_strong", "sim-strong-b", max_step_tokens=192, cost_weight=2.8)
    sess_a = _CalibratedSimSession(
        role_a, task_map, easy_correct=True, hard_correct=False, sec_per_token=0.012, gen_tokens=24
    )
    sess_b = _CalibratedSimSession(
        role_b, task_map, easy_correct=True, hard_correct=True, sec_per_token=0.032, gen_tokens=96
    )
    comp_results, comp_dev, comp_tok = run_six_arm_suite(sess_a, sess_b, tasks, budget=budget)

    # Regime 2 (Adversarial deferral check): Strong Model A already solves easy+hard cheaply -> A+B fails frontier.
    role_a_adv = ModelRoleSpec("model_a_already_strong", "sim-strong-a", max_step_tokens=64, cost_weight=1.0)
    role_b_adv = ModelRoleSpec("model_b_redundant", "sim-slow-b", max_step_tokens=192, cost_weight=3.2)
    sess_a_adv = _CalibratedSimSession(
        role_a_adv, task_map, easy_correct=True, hard_correct=True, sec_per_token=0.012, gen_tokens=24
    )
    sess_b_adv = _CalibratedSimSession(
        role_b_adv, task_map, easy_correct=True, hard_correct=True, sec_per_token=0.045, gen_tokens=110
    )
    _adv_results, adv_dev, adv_tok = run_six_arm_suite(
        sess_a_adv,
        sess_b_adv,
        tasks,
        budget=budget,
        controller_cfg=ControllerConfig(early_exit_threshold=1.0, require_verifier_for_early_exit=True),
    )

    payload: dict[str, object] = {
        "mode": "cpu-sim",
        "num_tasks": len(tasks),
        "complementary_regime": {
            "pareto_device_seconds": _report_to_dict(comp_dev),
            "pareto_total_tokens": _report_to_dict(comp_tok),
            "dynamic_early_exit_count": sum(
                1 for r in comp_results if r.policy == "dynamic_collab" and not r.escalated_to_b
            ),
            "dynamic_escalated_count": sum(
                1 for r in comp_results if r.policy == "dynamic_collab" and r.escalated_to_b
            ),
        },
        "adversarial_deferral_regime": {
            "pareto_device_seconds": _report_to_dict(adv_dev),
            "pareto_total_tokens": _report_to_dict(adv_tok),
        },
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def select_stratified_tasks(
    tasks: Sequence[CollabBenchmarkTask],
    max_tasks: int | None,
) -> tuple[CollabBenchmarkTask, ...]:
    """Interleave easy and hard tasks so bounded runs sample all tiers evenly."""
    ordered = tuple(tasks)
    if max_tasks is None or max_tasks >= len(ordered):
        return ordered
    if max_tasks < 1:
        raise ValueError(f"max_tasks must be >= 1 or None, got {max_tasks}")
    easy = [t for t in ordered if t.tier == "easy"]
    hard = [t for t in ordered if t.tier != "easy"]
    interleaved: list[CollabBenchmarkTask] = []
    idx = 0
    while len(interleaved) < max_tasks and (idx < len(easy) or idx < len(hard)):
        if idx < len(easy) and len(interleaved) < max_tasks:
            interleaved.append(easy[idx])
        if idx < len(hard) and len(interleaved) < max_tasks:
            interleaved.append(hard[idx])
        idx += 1
    return tuple(interleaved)


def run_npu_real_experiment(
    engine: ServingEngineProtocol,
    *,
    output_path: Path | None = None,
    max_tasks: int | None = None,
) -> dict[str, object]:
    """Run real 64-layer NPU 6-arm comparison (single-model dual-profile A/B until P7 adds 2nd model)."""
    all_tasks = build_p6_benchmark_tasks()
    tasks = select_stratified_tasks(all_tasks, max_tasks)
    model_id = engine.runner.model_id
    role_a = ModelRoleSpec(
        role_id="profile_a_fast_direct",
        model_id=model_id,
        temperature=0.0,
        max_step_tokens=24,
        enable_thinking=False,
        system_prompt="Reply concisely and end immediately with FINAL: <answer>.",
        cost_weight=1.0,
    )
    role_b = ModelRoleSpec(
        role_id="profile_b_detailed_reasoner",
        model_id=model_id,
        temperature=0.0,
        max_step_tokens=160,
        enable_thinking=False,
        system_prompt=(
            "Show concise intermediate arithmetic steps (at most 3 short lines), "
            "then end with FINAL: <answer>."
        ),
        cost_weight=1.0,
    )
    sess_a = EngineModelSession(engine, role_a, use_chat_template=True, request_timeout_s=120.0)
    sess_b = EngineModelSession(engine, role_b, use_chat_template=True, request_timeout_s=120.0)
    budget = CollabBudget(max_total_tokens=2048, max_steps=16, max_wall_seconds=180.0)
    results, pareto_dev, pareto_tok = run_six_arm_suite(sess_a, sess_b, tasks, budget=budget)

    health = engine.metrics_snapshot().runner_health
    payload: dict[str, object] = {
        "mode": "npu-real-single-model-dual-profile",
        "note": "Distinct 2nd physical model is deferred to P7; P6 real-NPU compares fast vs detailed profiles on Qwen/Qwen3.8-27B BF16 with P5 LLLA 18-launch decode.",
        "model_id": model_id,
        "runtime_name": health.runtime_name,
        "worker_occupied_cids": health.worker_occupied_cids,
        "num_tasks": len(tasks),
        "pareto_device_seconds": _report_to_dict(pareto_dev),
        "pareto_total_tokens": _report_to_dict(pareto_tok),
        "dynamic_early_exit_count": sum(
            1 for r in results if r.policy == "dynamic_collab" and not r.escalated_to_b
        ),
        "dynamic_escalated_count": sum(
            1 for r in results if r.policy == "dynamic_collab" and r.escalated_to_b
        ),
        "sample_records": [
            {
                "task_id": r.task_id,
                "policy": r.policy,
                "passed": r.passed,
                "extracted_answer": r.extracted_answer,
                "prompt_tokens": r.prompt_tokens,
                "generated_tokens": r.generated_tokens,
                "rejected_tokens": r.rejected_tokens,
                "sync_tokens": r.sync_tokens,
                "device_seconds": round(r.device_seconds, 4),
                "escalated_to_b": r.escalated_to_b,
                "stop_reason": r.stop_reason,
            }
            for r in results
        ],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIL P6 collaborative inference Pareto benchmark")
    parser.add_argument("--mode", choices=("cpu-sim", "npu-real"), default="cpu-sim")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-seq", type=int, default=512)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    ev_dir = default_evidence_dir()
    if args.mode == "cpu-sim":
        out = Path(args.output) if args.output else ev_dir / "p6_cpu_sim_pareto.json"
        payload = run_cpu_sim_experiment(output_path=out)
        print(json.dumps(payload, indent=2))
        return 0

    from ail.backends.pypto.serving_adapter import PyPTOQwen38ServingAdapter
    from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG
    from ail.runtime.engine import S0RequestEngine

    wdir = resolve_weights_dir()
    if wdir is None:
        print("Qwen/Qwen3.8-27B weights directory unavailable for --mode npu-real", file=sys.stderr)
        return 2

    def _build_runner() -> PyPTOQwen38ServingAdapter:
        return PyPTOQwen38ServingAdapter.from_weights_dir(
            wdir,
            config=QWEN3_8_27B_FULL_CONFIG,
            max_seq=int(args.max_seq),
            validate_full_inventory=False,
            verify_live_hbm=True,
            use_llla_block_decode=True,
        )

    out = Path(args.output) if args.output else ev_dir / "p6_real_card2_pareto.json"
    engine = S0RequestEngine(runner_factory=_build_runner, owns_runner=True)
    try:
        engine.wait_ready(timeout=600.0)
        payload = run_npu_real_experiment(engine, output_path=out, max_tasks=args.max_tasks)
        print(json.dumps(payload, indent=2))
    finally:
        engine.close(timeout=30.0)
    return 0


__all__ = [
    "ALL_POLICIES",
    "default_evidence_dir",
    "main",
    "resolve_weights_dir",
    "run_cpu_sim_experiment",
    "run_npu_real_experiment",
    "run_six_arm_suite",
    "select_stratified_tasks",
]

if __name__ == "__main__":
    raise SystemExit(main())
