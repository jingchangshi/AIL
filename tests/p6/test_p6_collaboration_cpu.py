"""CPU tests for AIL P6 collaborative contracts, sessions, TaskController, Pareto & engines."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ail.collaboration import (
    CallableTaskVerifier,
    ControllerConfig,
    EngineModelSession,
    ExactNumericVerifier,
    StructuredChoiceVerifier,
    TaskController,
    evaluate_pareto_frontier,
    extract_final_answer,
    majority_vote_answers,
)
from ail.contracts.collaboration import (
    CollabBudget,
    CollabTaskResult,
    ModelRoleSpec,
)
from ail.contracts.runtime import SamplingParams
from ail.models.qwen3_8_gdn.tokenizer import ENDOFTEXT_TOKEN_ID, IM_END_TOKEN_ID, Qwen38Tokenizer, bytes_to_unicode
from ail.runtime.batch_engine import ContinuousBatchingEngine
from ail.runtime.engine import S0RequestEngine
from experiments.collaboration.p6_benchmark import (
    ALL_POLICIES,
    run_cpu_sim_experiment,
    select_stratified_tasks,
)
from experiments.collaboration.tasks import build_p6_benchmark_tasks
from tests.serving.test_p3_serving_cpu import _FakeTextModelRunner
from tests.serving.test_p4_batching_cpu import _FakeBatchedTextModelRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_byte_tokenizer() -> Qwen38Tokenizer:
    b2u = bytes_to_unicode()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    vocab["<|endoftext|>"] = ENDOFTEXT_TOKEN_ID
    vocab["<|im_start|>"] = 248045
    vocab["<|im_end|>"] = IM_END_TOKEN_ID
    return Qwen38Tokenizer.from_vocab_merges(
        vocab=vocab,
        merges=(),
        added_tokens={
            "<|endoftext|>": ENDOFTEXT_TOKEN_ID,
            "<|im_start|>": 248045,
            "<|im_end|>": IM_END_TOKEN_ID,
        },
    )


def test_p6_hygiene_ast_and_dependency_boundaries() -> None:
    contract_paths = (REPO_ROOT / "ail" / "contracts" / "collaboration.py",)
    collab_paths = tuple(sorted((REPO_ROOT / "ail" / "collaboration").glob("*.py")))
    exp_paths = tuple(sorted((REPO_ROOT / "experiments" / "collaboration").glob("*.py")))
    all_paths = (*contract_paths, *collab_paths, *exp_paths)
    assert len(all_paths) >= 7

    for path in all_paths:
        src = path.read_text(encoding="utf-8")
        assert "type: ignore" not in src, path
        assert "/home/" not in src, path
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("agent_gates"), (path, alias.name)
                    if path in contract_paths or path in collab_paths:
                        assert not alias.name.startswith("ail.backends"), (path, alias.name)
                    if path in contract_paths:
                        assert not alias.name.startswith(("ail.runtime", "ail.serving")), (path, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                assert not mod.startswith("agent_gates"), (path, mod)
                if path in contract_paths or path in collab_paths:
                    assert not mod.startswith("ail.backends"), (path, mod)
                if path in contract_paths:
                    assert not mod.startswith(("ail.runtime", "ail.serving")), (path, mod)
                if mod == "typing":
                    names = {a.name for a in node.names}
                    assert "Any" not in names, path
                    assert "cast" not in names, path
            elif isinstance(node, ast.Name):
                assert node.id not in ("Any", "cast"), (path, node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "typing":
                    assert node.attr not in ("Any", "cast"), (path, node.attr)


def test_p6_contracts_and_verifiers_cpu() -> None:
    with pytest.raises(ValueError, match="max_total_tokens"):
        CollabBudget(max_total_tokens=0, max_steps=4, max_wall_seconds=10.0)
    with pytest.raises(ValueError, match="max_steps"):
        CollabBudget(max_total_tokens=16, max_steps=0, max_wall_seconds=10.0)
    with pytest.raises(ValueError, match="max_wall_seconds"):
        CollabBudget(max_total_tokens=16, max_steps=4, max_wall_seconds=0.0)
    with pytest.raises(ValueError, match="max_sync_tokens"):
        CollabBudget(max_total_tokens=16, max_steps=4, max_wall_seconds=10.0, max_sync_tokens=-1)
    with pytest.raises(ValueError, match="cost_weight"):
        ModelRoleSpec("a", "m", cost_weight=0.0)

    assert extract_final_answer("Reasoning\nFINAL: 42.") == "42"
    assert extract_final_answer(r"So \boxed{17}.") == "17"
    v_num = ExactNumericVerifier(397)
    ok, conf, _ = v_num.verify("q", "27 * 14 + 19 = 397\nFINAL: 397")
    assert ok and conf >= 0.85
    bad, conf_bad, _ = v_num.verify("q", "FINAL: 396")
    assert not bad and conf_bad <= 0.45

    v_choice = StructuredChoiceVerifier("C")
    ok_c, _, _ = v_choice.verify("q", "Option FINAL: c")
    assert ok_c
    ans, cnt = majority_vote_answers(["12", "15", "12"])
    assert (ans, cnt) == ("12", 2)


def test_p6_engine_session_sync_rollback_and_real_engines_cpu() -> None:
    # Deterministic answer generator responding `FINAL: 42` via S0RequestEngine
    # plus multi-slot batched execution via ContinuousBatchingEngine.
    runner_s0 = _FakeTextModelRunner(scripted_bytes=b"FINAL: 42", max_seq=256)
    eng_s0 = S0RequestEngine(runner=runner_s0, owns_runner=False)

    runner_s2 = _FakeBatchedTextModelRunner(max_slots=2, max_seq=256, max_output_bytes=8)
    eng_s2 = ContinuousBatchingEngine(runner_s2, max_batch_size=2, owns_runner=False)
    try:
        eng_s0.wait_ready(timeout=5.0)
        eng_s2.wait_ready(timeout=5.0)
        sess_a = EngineModelSession(
            eng_s0, ModelRoleSpec("a", "qwen-s0", max_step_tokens=16), use_chat_template=False
        )
        sess_b = EngineModelSession(
            eng_s2, ModelRoleSpec("b", "qwen-s2", max_step_tokens=16), use_chat_template=False
        )

        # Prefix sync tracks incremental growth and divergence rollback accurately.
        s1 = sess_a.sync_prefix("hello world")
        assert s1.sync_tokens > 0 and s1.rolled_back_tokens == 0
        s2 = sess_a.sync_prefix("hello world again")
        assert 0 < s2.sync_tokens < s1.sync_tokens and s2.rolled_back_tokens == 0
        s3 = sess_a.sync_prefix("different prompt entirely")
        assert s3.rolled_back_tokens > 0 and s3.sync_tokens > 0

        budget = CollabBudget(max_total_tokens=512, max_steps=16, max_wall_seconds=30.0)
        verifier = CallableTaskVerifier(lambda _p, ext: (ext == "42", 0.9, "ok" if ext == "42" else "no"))
        ctrl = TaskController(sess_a, sess_b)
        for pol in ALL_POLICIES:
            res = ctrl.run_task(f"t_{pol}", "Compute?", policy=pol, budget=budget, verifier=verifier)
            assert res.prompt_tokens > 0
            assert res.generated_tokens > 0
            assert res.steps >= 3
        # Tight budget triggers explicit stop_reason without exceeding token cap.
        tight_budget = CollabBudget(max_total_tokens=20, max_steps=16, max_wall_seconds=30.0)
        tight_res = ctrl.run_task("tight", "hello world again", policy="dynamic_collab", budget=tight_budget, verifier=verifier)
        assert tight_res.total_tokens <= 20
        assert tight_res.stop_reason in ("budget_exhausted_tokens", "early_exit_a", "escalated_b_commit")
    finally:
        eng_s0.close(timeout=5.0)
        eng_s2.close(timeout=5.0)


def test_p6_controller_pareto_and_deferral_gate_cpu(tmp_path: Path) -> None:
    out_path = tmp_path / "p6_cpu_sim_pareto.json"
    payload = run_cpu_sim_experiment(output_path=out_path)
    assert out_path.is_file()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["num_tasks"] == 12

    comp = loaded["complementary_regime"]
    assert comp["dynamic_early_exit_count"] == 6
    assert comp["dynamic_escalated_count"] == 6
    dev_rep = comp["pareto_device_seconds"]
    assert dev_rep["token_fusion_decision"] == "recommend_further_study"
    pts_by_pol = {p["policy"]: p for p in dev_rep["points"]}
    assert pts_by_pol["single_a"]["success_rate"] == pytest.approx(0.5)
    assert pts_by_pol["single_b"]["success_rate"] == pytest.approx(1.0)
    assert pts_by_pol["dynamic_collab"]["success_rate"] == pytest.approx(1.0)
    assert pts_by_pol["dynamic_collab"]["mean_device_seconds"] < pts_by_pol["single_b"]["mean_device_seconds"]
    assert pts_by_pol["dynamic_collab"]["is_pareto_optimal"] is True

    # Adversarial regime: strong baseline dominates or ties A+B fusion -> defer_token_level_fusion.
    adv_dev = loaded["adversarial_deferral_regime"]["pareto_device_seconds"]
    assert adv_dev["token_fusion_decision"] == "defer_token_level_fusion"
    assert "single_a" in adv_dev["pareto_policies"]

    # Explicit monotonic dominance & zero-pass cost_per_success=None unit check.
    fake_rows = [
        CollabTaskResult("1", "single_a", False, "", "", "", 10, 5, 0, 10, 0.2, 0.2, 2, False, "ok", ()),
        CollabTaskResult("1", "single_b", True, "1", "1", "ok", 10, 10, 0, 10, 0.5, 0.5, 2, True, "ok", ()),
        CollabTaskResult("1", "dynamic_collab", True, "1", "1", "ok", 12, 12, 3, 12, 0.8, 0.8, 4, True, "ok", ()),
    ]
    rep = evaluate_pareto_frontier(fake_rows, cost_metric="device_seconds", bootstrap_samples=100, seed=7)
    by_p = {p.policy: p for p in rep.points}
    assert by_p["single_a"].cost_per_success_device_s is None
    assert rep.token_fusion_decision == "defer_token_level_fusion"

    # Stratified subset selection yields 3 easy + 3 hard tasks when max_tasks=6.
    subset = select_stratified_tasks(build_p6_benchmark_tasks(), 6)
    assert len(subset) == 6
    assert sum(1 for t in subset if t.tier == "easy") == 3
    assert sum(1 for t in subset if t.tier == "hard") == 3

    # Confidence-only early exit (`require_verifier_for_early_exit=False`) exits on confident A
    # even when A's answer does not pass the verifier.
    from ail.contracts.collaboration import StepGenerationResult, SyncResult

    class _ConfidentWrongSession:
        def __init__(self, role: ModelRoleSpec, answer_text: str) -> None:
            self._role = role
            self._answer_text = answer_text
            self.calls = 0

        @property
        def role_spec(self) -> ModelRoleSpec:
            return self._role

        @property
        def model_id(self) -> str:
            return self._role.model_id

        @property
        def token_cursor(self) -> int:
            return 10

        @property
        def state_version(self) -> int:
            return 1

        def sync_prefix(self, shared_text: str) -> SyncResult:
            return SyncResult(len(shared_text.split()), 0, 10, 1, 0.01)

        def generate_step(
            self,
            shared_text: str,
            *,
            max_tokens: int,
            sampling: SamplingParams,
            stop_sequences: tuple[str, ...] = (),
        ) -> StepGenerationResult:
            _ = (shared_text, max_tokens, sampling, stop_sequences)
            self.calls += 1
            return StepGenerationResult(self._answer_text, 10, 4, 10, 0.02, 0.02, "stop")

        def reset(self) -> None:
            pass

    sess_fast = _ConfidentWrongSession(ModelRoleSpec("a", "fast"), "FINAL: 0")
    sess_strong = _ConfidentWrongSession(ModelRoleSpec("b", "strong"), "FINAL: 42")
    verifier_only = ExactNumericVerifier(42)
    # `estimate_answer_confidence("FINAL: 0", parsed=True)` is 0.90 (passes >= 0.80 threshold, fails verifier -> capped at 0.45).
    # Test non-verifier calibration path using a callable verifier returning (False, 0.85, "unverified_high_conf").
    unverified_high_conf = CallableTaskVerifier(lambda _p, ext: (ext == "42", 0.85, "high_conf"))
    ctrl_conf = TaskController(
        sess_fast,
        sess_strong,
        config=ControllerConfig(early_exit_threshold=0.80, require_verifier_for_early_exit=False),
    )
    res_conf = ctrl_conf.run_task(
        "conf_only",
        "Compute 42",
        policy="dynamic_collab",
        budget=CollabBudget(max_total_tokens=256, max_steps=8, max_wall_seconds=10.0),
        verifier=unverified_high_conf,
    )
    assert res_conf.stop_reason == "early_exit_a"
    assert res_conf.escalated_to_b is False
    assert sess_strong.calls == 0
    _ = verifier_only


def test_p6_review_r1_fixes_truths_budgets_ties_and_early_exit_cpu() -> None:
    from ail.contracts.collaboration import StepGenerationResult, SyncResult

    # 1. Critical-1: Verify all 12 benchmark ground truths independently (notably p6_hard_08 == 11).
    expected_math = {
        "p6_math_01": str(27 * 14 + 19),
        "p6_math_02": str((144 // 12) + 85),
        "p6_math_03": str(1000 - 347 - 153),
        "p6_logic_04": "C",
        "p6_code_05": str(3 * 4 + 2),
        "p6_word_06": str(75 * 4),
        "p6_hard_07": str((4 * 10) // 2 + 17),
        "p6_hard_08": str((17 * 23 + 45 * 19) % 13),
        "p6_hard_09": str(sum(i * i if i % 2 == 0 else i for i in range(1, 7))),
        "p6_hard_10": str((16 + 2) * 3),
        "p6_hard_11": str((19 + 27) * (27 - 19) + 12),
        "p6_hard_12": "A",
    }
    tasks_by_id = {t.task_id: t for t in build_p6_benchmark_tasks()}
    assert expected_math["p6_hard_08"] == "11"
    for tid, exp in expected_math.items():
        t = tasks_by_id[tid]
        assert t.expected_answer == exp, tid
        ok, _, _ = t.verifier.verify(t.prompt, f"FINAL: {exp}")
        assert ok, tid
    bad_hard8, _, _ = tasks_by_id["p6_hard_08"].verifier.verify("", "FINAL: 2")
    assert not bad_hard8

    # 2. Important-1: Hard max_steps, max_sync_tokens, and max_wall_seconds caps.
    class _FixedSession:
        def __init__(self, role: ModelRoleSpec, text: str, *, wall_s: float = 0.02, sync_len: int = 12) -> None:
            self._role = role
            self._text = text
            self._wall_s = wall_s
            self._sync_len = sync_len
            self.calls = 0

        @property
        def role_spec(self) -> ModelRoleSpec:
            return self._role

        @property
        def model_id(self) -> str:
            return self._role.model_id

        @property
        def token_cursor(self) -> int:
            return self._sync_len

        @property
        def state_version(self) -> int:
            return 1

        def sync_prefix(self, shared_text: str) -> SyncResult:
            _ = shared_text
            return SyncResult(self._sync_len, 0, self._sync_len, 1, 0.01)

        def generate_step(
            self,
            shared_text: str,
            *,
            max_tokens: int,
            sampling: SamplingParams,
            stop_sequences: tuple[str, ...] = (),
        ) -> StepGenerationResult:
            _ = (shared_text, max_tokens, sampling, stop_sequences)
            self.calls += 1
            return StepGenerationResult(self._text, 8, 6, self._sync_len, self._wall_s, self._wall_s, "stop")

        def reset(self) -> None:
            pass

    verifier42 = ExactNumericVerifier(42)
    sa = _FixedSession(ModelRoleSpec("a", "fast"), "FINAL: 0", wall_s=0.05, sync_len=10)
    sb = _FixedSession(ModelRoleSpec("b", "strong"), "FINAL: 42", wall_s=0.05, sync_len=30)
    ctrl = TaskController(sa, sb)

    # max_steps=2 allows generate+verify? No, commit+finish also count in history, or max_steps=2 stops at 2!
    r_step2 = ctrl.run_task(
        "s2",
        "q",
        policy="single_a",
        budget=CollabBudget(max_total_tokens=256, max_steps=2, max_wall_seconds=10.0),
        verifier=verifier42,
    )
    assert r_step2.steps <= 2

    r_step3 = ctrl.run_task(
        "s3",
        "q",
        policy="multi_a",
        budget=CollabBudget(max_total_tokens=256, max_steps=3, max_wall_seconds=10.0),
        verifier=verifier42,
    )
    assert r_step3.steps <= 3
    assert r_step3.stop_reason == "budget_exhausted_steps"

    # max_sync_tokens=25 allows A sync (10) + generate, then blocks escalation sync to B (30 -> 40 > 25).
    sb.calls = 0
    r_sync_esc = ctrl.run_task(
        "sync_esc",
        "q",
        policy="dynamic_collab",
        budget=CollabBudget(max_total_tokens=256, max_steps=16, max_wall_seconds=10.0, max_sync_tokens=25),
        verifier=verifier42,
    )
    assert r_sync_esc.sync_tokens <= 25
    assert r_sync_esc.stop_reason == "budget_exhausted_sync"
    assert sb.calls == 0

    # max_sync_tokens=5 blocks initial step A cleanly.
    r_sync0 = ctrl.run_task(
        "sync0",
        "q",
        policy="single_a",
        budget=CollabBudget(max_total_tokens=256, max_steps=16, max_wall_seconds=10.0, max_sync_tokens=5),
        verifier=verifier42,
    )
    assert r_sync0.sync_tokens <= 5
    assert r_sync0.stop_reason == "budget_exhausted_sync"

    # max_wall_seconds=0.3 blocks second call when first takes 0.5s.
    sa_slow = _FixedSession(ModelRoleSpec("a", "fast"), "FINAL: 0", wall_s=0.5, sync_len=10)
    ctrl_wall = TaskController(sa_slow, sb)
    r_wall = ctrl_wall.run_task(
        "wall",
        "q",
        policy="multi_a",
        budget=CollabBudget(max_total_tokens=256, max_steps=16, max_wall_seconds=0.3),
        verifier=verifier42,
    )
    assert sa_slow.calls == 1
    assert r_wall.stop_reason == "budget_exhausted_wall"

    # 3. Important-2: Exact tie with baseline AND missing-baseline must return defer_token_level_fusion.
    tied_rows = [
        CollabTaskResult("1", "single_a", True, "FINAL: 1", "1", "ok", 10, 5, 0, 10, 0.5, 0.5, 4, False, "ok", ()),
        CollabTaskResult("1", "dynamic_collab", True, "FINAL: 1", "1", "ok", 10, 5, 0, 10, 0.5, 0.5, 4, False, "early_exit_a", ()),
    ]
    rep_tie = evaluate_pareto_frontier(tied_rows, cost_metric="device_seconds", bootstrap_samples=50, seed=1)
    assert rep_tie.token_fusion_decision == "defer_token_level_fusion"

    no_base_rows = [
        CollabTaskResult("1", "dynamic_collab", True, "FINAL: 1", "1", "ok", 10, 5, 0, 10, 0.5, 0.5, 4, False, "early_exit_a", ()),
    ]
    rep_no_base = evaluate_pareto_frontier(no_base_rows, cost_metric="device_seconds", bootstrap_samples=50, seed=1)
    assert rep_no_base.token_fusion_decision == "defer_token_level_fusion"

    # 4. Minor-1: fusion_reconcile_on_disagree=False on disagreeing A/B gives fusion_selected_best.
    ctrl_no_rec = TaskController(sa, sb, config=ControllerConfig(fusion_reconcile_on_disagree=False))
    r_fus = ctrl_no_rec.run_task(
        "fus",
        "q",
        policy="independent_fusion",
        budget=CollabBudget(max_total_tokens=512, max_steps=16, max_wall_seconds=10.0),
        verifier=verifier42,
    )
    assert r_fus.stop_reason == "fusion_selected_best"

    # 5. Minor-2: require_verifier_for_early_exit=False with ExactNumericVerifier routes on surface confidence.
    sb.calls = 0
    ctrl_surface = TaskController(
        sa,
        sb,
        config=ControllerConfig(early_exit_threshold=0.80, require_verifier_for_early_exit=False),
    )
    r_surface = ctrl_surface.run_task(
        "surf",
        "q",
        policy="dynamic_collab",
        budget=CollabBudget(max_total_tokens=256, max_steps=16, max_wall_seconds=10.0),
        verifier=verifier42,
    )
    assert r_surface.stop_reason == "early_exit_a"
    assert r_surface.escalated_to_b is False
    assert sb.calls == 0
