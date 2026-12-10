"""AIL P6 Collaborative Inference package (TaskController, ModelSession, Verifiers, Pareto)."""

from ail.collaboration.controller import ControllerConfig, TaskController
from ail.collaboration.pareto import evaluate_pareto_frontier
from ail.collaboration.session import EngineModelSession
from ail.collaboration.verifier import (
    CallableTaskVerifier,
    ExactNumericVerifier,
    StructuredChoiceVerifier,
    estimate_answer_confidence,
    extract_final_answer,
    majority_vote_answers,
)

__all__ = [
    "CallableTaskVerifier",
    "ControllerConfig",
    "EngineModelSession",
    "ExactNumericVerifier",
    "StructuredChoiceVerifier",
    "TaskController",
    "estimate_answer_confidence",
    "evaluate_pareto_frontier",
    "extract_final_answer",
    "majority_vote_answers",
]
