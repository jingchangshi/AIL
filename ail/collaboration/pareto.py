"""Pareto frontier evaluator and bootstrap CI analyzer for P6 collaborative experiments."""

from __future__ import annotations

from collections.abc import Sequence
import random
import statistics
from typing import Literal

from ail.contracts.collaboration import (
    CollabPolicyKind,
    CollabTaskResult,
    ParetoPoint,
    ParetoReport,
    TokenFusionDecision,
)

_BASELINE_POLICIES: frozenset[CollabPolicyKind] = frozenset(
    {"single_a", "single_b", "multi_a", "multi_b"}
)
_COLLAB_POLICIES: frozenset[CollabPolicyKind] = frozenset(
    {"independent_fusion", "dynamic_collab"}
)


def _bootstrap_success_ci(
    outcomes: Sequence[bool],
    *,
    bootstrap_samples: int,
    seed: int,
) -> tuple[float, float]:
    n = len(outcomes)
    if n == 0:
        return 0.0, 0.0
    if bootstrap_samples <= 1:
        p = sum(1 for ok in outcomes if ok) / n
        return p, p
    rng = random.Random(seed)
    vals = [1.0 if ok else 0.0 for ok in outcomes]
    rates: list[float] = []
    for _ in range(bootstrap_samples):
        hit = 0.0
        for _idx in range(n):
            hit += vals[rng.randrange(n)]
        rates.append(hit / n)
    rates.sort()
    lo_idx = max(0, int(0.025 * (len(rates) - 1)))
    hi_idx = min(len(rates) - 1, int(0.975 * (len(rates) - 1)))
    return rates[lo_idx], rates[hi_idx]


def _dominates(
    a_rate: float,
    a_cost: float,
    b_rate: float,
    b_cost: float,
    *,
    eps: float = 1e-12,
) -> bool:
    """Return True if point `a` strictly Pareto-dominates `b` (higher rate, lower cost)."""
    no_worse = (a_rate + eps >= b_rate) and (a_cost <= b_cost + eps)
    strictly_better = (a_rate > b_rate + eps) or (a_cost + eps < b_cost)
    return no_worse and strictly_better


def evaluate_pareto_frontier(
    results: Sequence[CollabTaskResult],
    *,
    cost_metric: Literal["device_seconds", "total_tokens"] = "device_seconds",
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> ParetoReport:
    """Aggregate per-policy metrics, compute bootstrap 95% CIs, and evaluate Pareto optimality."""
    if not results:
        raise ValueError("results must be non-empty")
    if cost_metric not in ("device_seconds", "total_tokens"):
        raise ValueError(f"Unsupported cost_metric: {cost_metric!r}")
    if bootstrap_samples < 1:
        raise ValueError(f"bootstrap_samples must be >= 1, got {bootstrap_samples}")

    by_policy: dict[CollabPolicyKind, list[CollabTaskResult]] = {}
    for row in results:
        by_policy.setdefault(row.policy, []).append(row)

    ordered_policies = sorted(by_policy.keys())
    raw_stats: list[tuple[CollabPolicyKind, float, float, ParetoPoint]] = []
    for policy in ordered_policies:
        rows = by_policy[policy]
        n = len(rows)
        n_pass = sum(1 for r in rows if r.passed)
        rate = n_pass / n
        ci_lo, ci_hi = _bootstrap_success_ci(
            [r.passed for r in rows],
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        mean_prompt = statistics.fmean(r.prompt_tokens for r in rows)
        mean_gen = statistics.fmean(r.generated_tokens for r in rows)
        mean_rej = statistics.fmean(r.rejected_tokens for r in rows)
        mean_sync = statistics.fmean(r.sync_tokens for r in rows)
        mean_tot = statistics.fmean(r.total_tokens for r in rows)
        mean_dev = statistics.fmean(r.device_seconds for r in rows)
        mean_wall = statistics.fmean(r.wall_seconds for r in rows)
        tot_tok_sum = sum(r.total_tokens for r in rows)
        tot_dev_sum = sum(r.device_seconds for r in rows)
        cps_tok = (tot_tok_sum / n_pass) if n_pass > 0 else None
        cps_dev = (tot_dev_sum / n_pass) if n_pass > 0 else None
        cost_val = mean_dev if cost_metric == "device_seconds" else mean_tot
        stub = ParetoPoint(
            policy=policy,
            num_tasks=n,
            num_passed=n_pass,
            success_rate=rate,
            success_rate_ci_low=ci_lo,
            success_rate_ci_high=ci_hi,
            mean_prompt_tokens=mean_prompt,
            mean_generated_tokens=mean_gen,
            mean_rejected_tokens=mean_rej,
            mean_sync_tokens=mean_sync,
            mean_total_tokens=mean_tot,
            mean_device_seconds=mean_dev,
            mean_wall_seconds=mean_wall,
            cost_per_success_tokens=cps_tok,
            cost_per_success_device_s=cps_dev,
            is_pareto_optimal=False,
        )
        raw_stats.append((policy, rate, cost_val, stub))

    # Determine full-set Pareto optimality.
    final_points: list[ParetoPoint] = []
    pareto_policies: list[CollabPolicyKind] = []
    for idx, (pol, rate, cost, stub) in enumerate(raw_stats):
        dominated = any(
            j != idx and _dominates(other_r, other_c, rate, cost)
            for j, (_opol, other_r, other_c, _ostub) in enumerate(raw_stats)
        )
        is_opt = not dominated
        if is_opt:
            pareto_policies.append(pol)
        final_points.append(
            ParetoPoint(
                policy=stub.policy,
                num_tasks=stub.num_tasks,
                num_passed=stub.num_passed,
                success_rate=stub.success_rate,
                success_rate_ci_low=stub.success_rate_ci_low,
                success_rate_ci_high=stub.success_rate_ci_high,
                mean_prompt_tokens=stub.mean_prompt_tokens,
                mean_generated_tokens=stub.mean_generated_tokens,
                mean_rejected_tokens=stub.mean_rejected_tokens,
                mean_sync_tokens=stub.mean_sync_tokens,
                mean_total_tokens=stub.mean_total_tokens,
                mean_device_seconds=stub.mean_device_seconds,
                mean_wall_seconds=stub.mean_wall_seconds,
                cost_per_success_tokens=stub.cost_per_success_tokens,
                cost_per_success_device_s=stub.cost_per_success_device_s,
                is_pareto_optimal=is_opt,
            )
        )

    # Architecture §7 gate: if neither collaborative policy improves upon single/multi baselines
    # on the non-dominated Pareto frontier, defer token-level fusion.
    baseline_stats = [
        (pol, rate, cost)
        for pol, rate, cost, _ in raw_stats
        if pol in _BASELINE_POLICIES
    ]
    collab_improves = False
    improving_names: list[str] = []
    if baseline_stats:
        for pol, rate, cost, _ in raw_stats:
            if pol not in _COLLAB_POLICIES:
                continue
            dominated_by_baseline = any(
                _dominates(br, bc, rate, cost) for _bp, br, bc in baseline_stats
            )
            tied_with_baseline = any(
                abs(br - rate) <= 1e-12 and abs(bc - cost) <= 1e-12
                for _bp, br, bc in baseline_stats
            )
            if not dominated_by_baseline and not tied_with_baseline:
                collab_improves = True
                improving_names.append(pol)

    decision: TokenFusionDecision = (
        "recommend_further_study" if collab_improves else "defer_token_level_fusion"
    )
    reason = (
        f"Collaborative policies {tuple(improving_names)} sit on/improve the non-dominated "
        f"{cost_metric} quality-cost Pareto frontier over single/multi baselines."
        if collab_improves
        else f"Collaborative policies failed to expand the {cost_metric} Pareto frontier over "
        "single/multi-sample baselines; deferring Token-level Fusion per architecture.md §7."
    )
    return ParetoReport(
        cost_metric=cost_metric,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        points=tuple(final_points),
        pareto_policies=tuple(pareto_policies),
        token_fusion_decision=decision,
        decision_reason=reason,
    )


__all__ = ["evaluate_pareto_frontier"]
