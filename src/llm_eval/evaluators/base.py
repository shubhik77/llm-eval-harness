"""Base evaluator interface and modular evaluator registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from llm_eval.datasets.schemas import CaseScore, EvalCase, TargetResponse


class BaseEvaluator(ABC):
    """Abstract base class for all evaluation metrics."""

    name: str = "base"
    description: str = ""
    default_threshold: float = 0.7

    def __init__(self, threshold: Optional[float] = None) -> None:
        self.threshold = self.default_threshold if threshold is None else threshold

    def is_applicable(self, case: EvalCase, response: TargetResponse) -> bool:
        """Return True if this evaluator has the required inputs to score ``case``."""
        return True

    @abstractmethod
    async def evaluate(self, case: EvalCase, response: TargetResponse) -> CaseScore:
        """Compute a normalized CaseScore in [0.0, 1.0]."""


class EvaluatorRegistry:
    """Registry for named evaluators and reusable evaluation suites."""

    def __init__(self) -> None:
        self._factories: Dict[str, Callable[[], BaseEvaluator]] = {}
        self._suites: Dict[str, List[str]] = {}

    def register(
        self,
        name: str,
        factory: Callable[[], BaseEvaluator],
        overwrite: bool = False,
    ) -> None:
        if name in self._factories and not overwrite:
            raise ValueError(f"Evaluator '{name}' is already registered.")
        self._factories[name] = factory

    def register_suite(self, suite_name: str, evaluator_names: Sequence[str]) -> None:
        self._suites[suite_name] = list(evaluator_names)

    def create(self, name: str) -> BaseEvaluator:
        if name not in self._factories:
            available = ", ".join(sorted(self._factories))
            raise KeyError(f"Unknown evaluator '{name}'. Available: {available}")
        return self._factories[name]()

    def resolve_suite(self, suite_or_names: str | Sequence[str]) -> List[BaseEvaluator]:
        """Resolve either a suite name, comma-separated evaluator names, or a list of names."""
        if isinstance(suite_or_names, str):
            key = suite_or_names.strip()
            if key in self._suites:
                names = self._suites[key]
            elif "," in key:
                names = [n.strip() for n in key.split(",") if n.strip()]
            else:
                names = [key]
        else:
            names = list(suite_or_names)

        resolved: List[BaseEvaluator] = []
        seen: set[str] = set()
        for item in names:
            if item in self._suites:
                for sub in self._suites[item]:
                    if sub not in seen:
                        resolved.append(self.create(sub))
                        seen.add(sub)
            elif item not in seen:
                resolved.append(self.create(item))
                seen.add(item)
        return resolved

    def list_evaluators(self) -> List[str]:
        return sorted(self._factories.keys())

    def list_suites(self) -> Dict[str, List[str]]:
        return {k: list(v) for k, v in sorted(self._suites.items())}


def build_default_registry() -> EvaluatorRegistry:
    """Construct the default registry populated with all built-in evaluators and suites."""
    from llm_eval.evaluators.deterministic import (
        ConstraintComplianceEvaluator,
        ExactMatchEvaluator,
        JSONSchemaEvaluator,
        TokenF1Evaluator,
        ToolTrajectoryEvaluator,
    )
    from llm_eval.evaluators.llm_judge import RubricJudgeEvaluator
    from llm_eval.evaluators.rag import (
        AnswerRelevancyEvaluator,
        ContextPrecisionEvaluator,
        ContextRecallEvaluator,
        FaithfulnessEvaluator,
    )

    reg = EvaluatorRegistry()
    reg.register("exact_match", ExactMatchEvaluator)
    reg.register("token_f1", TokenF1Evaluator)
    reg.register("json_schema", JSONSchemaEvaluator)
    reg.register("constraints", ConstraintComplianceEvaluator)
    reg.register("tool_trajectory", ToolTrajectoryEvaluator)
    reg.register("faithfulness", FaithfulnessEvaluator)
    reg.register("context_recall", ContextRecallEvaluator)
    reg.register("context_precision", ContextPrecisionEvaluator)
    reg.register("answer_relevancy", AnswerRelevancyEvaluator)
    reg.register("rubric_judge", RubricJudgeEvaluator)

    reg.register_suite(
        "rag",
        [
            "faithfulness",
            "context_recall",
            "context_precision",
            "answer_relevancy",
            "token_f1",
            "constraints",
            "rubric_judge",
        ],
    )
    reg.register_suite(
        "agent",
        [
            "tool_trajectory",
            "token_f1",
            "constraints",
            "rubric_judge",
        ],
    )
    reg.register_suite(
        "json",
        [
            "json_schema",
            "constraints",
            "token_f1",
        ],
    )
    reg.register_suite(
        "all",
        [
            "exact_match",
            "token_f1",
            "json_schema",
            "constraints",
            "tool_trajectory",
            "faithfulness",
            "context_recall",
            "context_precision",
            "answer_relevancy",
            "rubric_judge",
        ],
    )
    return reg


default_registry = build_default_registry()
