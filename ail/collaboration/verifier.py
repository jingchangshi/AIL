"""Deterministic answer extractors, task verifiers, and confidence/voting helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
import re

from ail.contracts.collaboration import CollabVerifierProtocol

_FINAL_TAG_RE = re.compile(r"FINAL\s*[:=]\s*([^\n\r]+)", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_CHOICE_RE = re.compile(r"\b([A-D])\b")


def extract_final_answer(text: str) -> str:
    """Extract normalized candidate answer from `FINAL:`, `\\boxed{}`, or trailing token."""
    stripped = text.strip()
    if not stripped:
        return ""
    final_matches = _FINAL_TAG_RE.findall(stripped)
    if final_matches:
        return final_matches[-1].strip().rstrip(".,;")
    boxed_matches = _BOXED_RE.findall(stripped)
    if boxed_matches:
        return boxed_matches[-1].strip().rstrip(".,;")
    last_line = stripped.splitlines()[-1].strip()
    num_matches = _NUMBER_RE.findall(last_line)
    if num_matches:
        return num_matches[-1]
    return last_line.rstrip(".,;")


def estimate_answer_confidence(text: str, *, parsed: bool) -> float:
    """Heuristic calibration confidence in `[0.0, 1.0]` based on explicit answer cues."""
    if not text.strip():
        return 0.0
    score = 0.55 if parsed else 0.15
    if _FINAL_TAG_RE.search(text) or _BOXED_RE.search(text):
        score += 0.35
    lower = text.lower()
    if any(tok in lower for tok in ("unsure", "maybe", "guess", "cannot verify", "unknown")):
        score -= 0.30
    return max(0.0, min(1.0, score))


def majority_vote_answers(answers: Sequence[str]) -> tuple[str, int]:
    """Return `(winning_answer, count)` breaking ties by first occurrence."""
    cleaned = [a.strip() for a in answers if a.strip()]
    if not cleaned:
        return "", 0
    counts = Counter(cleaned)
    best_ans, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_ans, best_cnt


class ExactNumericVerifier(CollabVerifierProtocol):
    """Exact integer/decimal verifier for math and quantitative reasoning tasks."""

    def __init__(self, expected: int | float, *, tol: float = 1e-6) -> None:
        self._expected = float(expected)
        self._tol = float(tol)

    def extract_answer(self, text: str) -> str:
        ans = extract_final_answer(text)
        matches = _NUMBER_RE.findall(ans)
        if matches:
            return matches[-1]
        all_nums = _NUMBER_RE.findall(text)
        return all_nums[-1] if all_nums else ""

    def verify(self, prompt: str, text: str) -> tuple[bool, float, str]:
        _ = prompt
        extracted = self.extract_answer(text)
        if not extracted:
            return False, 0.05, "no_numeric_answer"
        try:
            val = float(extracted)
        except ValueError:
            return False, 0.05, f"unparseable_number:{extracted}"
        passed = abs(val - self._expected) <= self._tol
        conf = estimate_answer_confidence(text, parsed=True)
        reason = "exact_match" if passed else f"mismatch:got={extracted},expected={self._expected:g}"
        return passed, conf if passed else min(conf, 0.45), reason


class StructuredChoiceVerifier(CollabVerifierProtocol):
    """Verifier matching normalized symbolic/choice labels (`A`..`D` or exact word)."""

    def __init__(self, expected_label: str) -> None:
        self._expected = expected_label.strip().upper()

    def extract_answer(self, text: str) -> str:
        ans = extract_final_answer(text).upper()
        if ans == self._expected:
            return ans
        m = _CHOICE_RE.search(ans)
        if m:
            return m.group(1).upper()
        all_m = _CHOICE_RE.findall(text.upper())
        return all_m[-1] if all_m else ans

    def verify(self, prompt: str, text: str) -> tuple[bool, float, str]:
        _ = prompt
        extracted = self.extract_answer(text)
        if not extracted:
            return False, 0.05, "no_choice_extracted"
        passed = extracted.strip().upper() == self._expected
        conf = estimate_answer_confidence(text, parsed=True)
        reason = "exact_match" if passed else f"mismatch:got={extracted},expected={self._expected}"
        return passed, conf if passed else min(conf, 0.45), reason


class CallableTaskVerifier(CollabVerifierProtocol):
    """Adapter wrapping a pure Python `(prompt, extracted) -> (passed, confidence, reason)` fn."""

    def __init__(
        self,
        fn: Callable[[str, str], tuple[bool, float, str]],
        *,
        extractor: Callable[[str], str] = extract_final_answer,
    ) -> None:
        self._fn = fn
        self._extractor = extractor

    def extract_answer(self, text: str) -> str:
        return self._extractor(text)

    def verify(self, prompt: str, text: str) -> tuple[bool, float, str]:
        return self._fn(prompt, self.extract_answer(text))


__all__ = [
    "CallableTaskVerifier",
    "ExactNumericVerifier",
    "StructuredChoiceVerifier",
    "estimate_answer_confidence",
    "extract_final_answer",
    "majority_vote_answers",
]
