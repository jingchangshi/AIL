"""Deterministic verifiable task suite for P6 collaborative inference experiments."""

from __future__ import annotations

from dataclasses import dataclass

from ail.collaboration.verifier import ExactNumericVerifier, StructuredChoiceVerifier
from ail.contracts.collaboration import CollabVerifierProtocol


@dataclass(frozen=True)
class CollabBenchmarkTask:
    """Single deterministic verifiable task with difficulty tier and verifier."""

    task_id: str
    tier: str
    prompt: str
    expected_answer: str
    verifier: CollabVerifierProtocol


def build_p6_benchmark_tasks() -> tuple[CollabBenchmarkTask, ...]:
    """Return 12 deterministic arithmetic, algebraic, logic, and code-trace tasks."""
    return (
        CollabBenchmarkTask(
            task_id="p6_math_01",
            tier="easy",
            prompt="Compute 27 * 14 + 19. Reply concisely and end with `FINAL: <integer>`.",
            expected_answer="397",
            verifier=ExactNumericVerifier(397),
        ),
        CollabBenchmarkTask(
            task_id="p6_math_02",
            tier="easy",
            prompt="What is (144 / 12) + 85? Reply concisely and end with `FINAL: <integer>`.",
            expected_answer="97",
            verifier=ExactNumericVerifier(97),
        ),
        CollabBenchmarkTask(
            task_id="p6_math_03",
            tier="easy",
            prompt="Compute 1000 - 347 - 153. Reply concisely and end with `FINAL: <integer>`.",
            expected_answer="500",
            verifier=ExactNumericVerifier(500),
        ),
        CollabBenchmarkTask(
            task_id="p6_logic_04",
            tier="easy",
            prompt=(
                "Choose the correct answer: Which prime number lies strictly between 24 and 30? "
                "A) 25  B) 27  C) 29  D) 28. End with `FINAL: <A|B|C|D>`."
            ),
            expected_answer="C",
            verifier=StructuredChoiceVerifier("C"),
        ),
        CollabBenchmarkTask(
            task_id="p6_code_05",
            tier="easy",
            prompt=(
                "In Python: `x = 3; x = x * 4 + 2; print(x)`. What number is printed? "
                "End with `FINAL: <integer>`."
            ),
            expected_answer="14",
            verifier=ExactNumericVerifier(14),
        ),
        CollabBenchmarkTask(
            task_id="p6_word_06",
            tier="easy",
            prompt=(
                "A batch scheduler runs 8 slots at 75 ms per step. How many milliseconds do 4 steps take? "
                "End with `FINAL: <integer>`."
            ),
            expected_answer="300",
            verifier=ExactNumericVerifier(300),
        ),
        CollabBenchmarkTask(
            task_id="p6_hard_07",
            tier="hard",
            prompt=(
                "Solve step by step: An inference server serves 4 requests concurrently, taking 68 ms per batch step. "
                "Each request needs 10 decode tokens. Compute total tokens generated across all 4 requests, then divide "
                "by 2 and add 17. End with `FINAL: <integer>`."
            ),
            expected_answer="37",
            verifier=ExactNumericVerifier(37),
        ),
        CollabBenchmarkTask(
            task_id="p6_hard_08",
            tier="hard",
            prompt=(
                "Solve carefully: Find the remainder when (17 * 23 + 45 * 19) is divided by 13. "
                "Check arithmetic twice and end with `FINAL: <integer>`."
            ),
            expected_answer="11",
            verifier=ExactNumericVerifier(11),
        ),
        CollabBenchmarkTask(
            task_id="p6_hard_09",
            tier="hard",
            prompt=(
                "Trace carefully in Python: `s = 0; for i in range(1, 7): s += i * i if i % 2 == 0 else i`. "
                "Compute the final value of `s` and end with `FINAL: <integer>`."
            ),
            expected_answer="65",
            verifier=ExactNumericVerifier(65),
        ),
        CollabBenchmarkTask(
            task_id="p6_hard_10",
            tier="hard",
            prompt=(
                "Solve carefully: A 64-layer model has LLLA blocks (3 GDN + 1 Attn per block). "
                "If each LLLA block needs 1 launch and embed + norm_head need 2 launches total, "
                "how many launches are needed for 3 decode steps? End with `FINAL: <integer>`."
            ),
            expected_answer="54",
            verifier=ExactNumericVerifier(54),
        ),
        CollabBenchmarkTask(
            task_id="p6_hard_11",
            tier="hard",
            prompt=(
                "Solve step by step: If `a = 19` and `b = 27`, compute `(a + b) * (b - a) + 12`. "
                "End with `FINAL: <integer>`."
            ),
            expected_answer="380",
            verifier=ExactNumericVerifier(380),
        ),
        CollabBenchmarkTask(
            task_id="p6_hard_12",
            tier="hard",
            prompt=(
                "Choose the correct option after verifying: "
                "Which statement holds if `prefix_lcp = 18`, `old_cursor = 24`, `new_len = 27`? "
                "A) rollback=6, sync=9  B) rollback=9, sync=6  C) rollback=0, sync=3  D) rollback=3, sync=9. "
                "End with `FINAL: <A|B|C|D>`."
            ),
            expected_answer="A",
            verifier=StructuredChoiceVerifier("A"),
        ),
    )


__all__ = ["CollabBenchmarkTask", "build_p6_benchmark_tasks"]
