"""llm_eval: Automated LLM & RAG Evaluation Harness with CI/CD Regression Gating."""

from llm_eval.datasets.loader import load_dataset, compute_dataset_fingerprint
from llm_eval.datasets.schemas import (
    CaseResult,
    CaseScore,
    ComparisonReport,
    EvalCase,
    EvalDataset,
    EvalRunResult,
    EvalRunSummary,
    GatePolicy,
    GateRule,
    GateVerdict,
    GateViolation,
    MetricComparison,
    RAGContext,
    TargetResponse,
    ToolCallExpectation,
    ToolCallRecord,
)
from llm_eval.evaluators.base import BaseEvaluator, EvaluatorRegistry, default_registry
from llm_eval.gating.gate import RegressionGate, load_gate_policy
from llm_eval.reporting.generator import ReportGenerator
from llm_eval.runner.engine import EvalRunner
from llm_eval.runner.stats import StatisticalComparator
from llm_eval.runner.storage import EvalRunStore

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BaseEvaluator",
    "CaseResult",
    "CaseScore",
    "ComparisonReport",
    "EvalCase",
    "EvalDataset",
    "EvalRunResult",
    "EvalRunStore",
    "EvalRunSummary",
    "EvalRunner",
    "EvaluatorRegistry",
    "GatePolicy",
    "GateRule",
    "GateVerdict",
    "GateViolation",
    "MetricComparison",
    "RAGContext",
    "RegressionGate",
    "ReportGenerator",
    "StatisticalComparator",
    "TargetResponse",
    "ToolCallExpectation",
    "ToolCallRecord",
    "compute_dataset_fingerprint",
    "default_registry",
    "load_dataset",
    "load_gate_policy",
]
