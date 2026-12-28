"""Pydantic v2 domain models for evaluation datasets, runs, comparisons, and gates."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RAGContext(BaseModel):
    """A single retrieved document chunk provided as grounding context."""

    model_config = ConfigDict(extra="allow")

    doc_id: str = Field(..., min_length=1, description="Unique identifier of the retrieved chunk.")
    content: str = Field(..., min_length=1, description="Text content of the retrieved chunk.")
    source: Optional[str] = Field(default=None, description="Origin URL, filename, or index.")
    score: Optional[float] = Field(default=None, description="Retriever similarity score.")
    is_relevant: Optional[bool] = Field(
        default=None,
        description="Optional gold label indicating whether this chunk is relevant to the query.",
    )


class ToolCallExpectation(BaseModel):
    """Expected agent tool invocation in a trajectory."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Expected tool/function name.")
    arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="Expected argument key-value pairs (subset or exact match).",
    )
    required: bool = Field(default=True, description="Whether the tool call is strictly required.")


class ToolCallRecord(BaseModel):
    """Observed tool call emitted by an agent under test."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(..., min_length=1)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[Any] = Field(default=None)


class ConstraintSpec(BaseModel):
    """Deterministic safety and formatting constraints for an evaluation case."""

    model_config = ConfigDict(extra="forbid")

    must_match_regex: List[str] = Field(default_factory=list)
    must_not_match_regex: List[str] = Field(default_factory=list)
    forbidden_phrases: List[str] = Field(default_factory=list)
    check_pii: bool = Field(default=False, description="Flag leaked SSN/email/credit-card patterns.")
    max_chars: Optional[int] = Field(default=None, ge=1)
    min_chars: Optional[int] = Field(default=None, ge=0)


class EvalCase(BaseModel):
    """Single golden test case supporting QA, RAG, Agent tool use, and Structured JSON."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., min_length=1, description="Unique case ID within the dataset.")
    input: str = Field(..., min_length=1, description="Primary user prompt or query.")
    system_prompt: Optional[str] = Field(default=None, description="Optional system instruction.")
    expected_output: Optional[str] = Field(
        default=None,
        description="Reference answer or expected JSON string.",
    )
    reference_facts: List[str] = Field(
        default_factory=list,
        description="Atomic ground-truth facts expected to be supported by context/answer.",
    )
    contexts: List[RAGContext] = Field(
        default_factory=list,
        description="Retrieved context chunks for RAG evaluation.",
    )
    expected_tools: List[ToolCallExpectation] = Field(
        default_factory=list,
        description="Expected ordered sequence of agent tool calls.",
    )
    json_schema: Optional[Dict[str, Any]] = Field(
        default=None,
        description="JSON Schema (Draft 7/2020-12) that structured output must satisfy.",
    )
    constraints: Optional[ConstraintSpec] = Field(
        default=None,
        description="Regex, forbidden phrase, PII, and length constraints.",
    )
    rubric: Optional[str] = Field(
        default=None,
        description="Grading rubric criteria for LLM-as-a-Judge evaluation.",
    )
    tags: List[str] = Field(
        default_factory=list,
        description="Categorization tags (e.g., rag, agent, json, safety, multi_hop).",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("tags")
    @classmethod
    def _normalize_tags(cls, value: List[str]) -> List[str]:
        return sorted({t.strip().lower() for t in value if t and t.strip()})


class EvalDataset(BaseModel):
    """Versioned golden dataset of evaluation cases."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(..., min_length=1)
    version: str = Field(default="1.0.0")
    description: str = Field(default="")
    default_suite: Optional[str] = Field(default=None)
    cases: List[EvalCase] = Field(default_factory=list)
    fingerprint: str = Field(
        default="",
        description="Deterministic SHA-256 fingerprint of canonical dataset content.",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("cases")
    @classmethod
    def _unique_case_ids(cls, cases: List[EvalCase]) -> List[EvalCase]:
        seen: set[str] = set()
        for case in cases:
            if case.id in seen:
                raise ValueError(f"Duplicate case id in dataset: '{case.id}'")
            seen.add(case.id)
        return cases


class TargetResponse(BaseModel):
    """Normalized output returned by a model/agent target adapter."""

    model_config = ConfigDict(extra="allow")

    output: str = Field(default="", description="Generated text or JSON output.")
    tool_calls: List[ToolCallRecord] = Field(
        default_factory=list,
        description="Tool calls invoked by an agent target.",
    )
    contexts: Optional[List[RAGContext]] = Field(
        default=None,
        description="Optionally dynamically retrieved contexts returned by a live RAG target.",
    )
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    model_name: str = Field(default="unknown")
    error: Optional[str] = Field(default=None)
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)


class CaseScore(BaseModel):
    """Result from a single evaluator on a single case."""

    evaluator: str = Field(..., min_length=1)
    score: float = Field(..., ge=0.0, le=1.0, description="Normalized metric score in [0, 1].")
    passed: bool = Field(default=True)
    reason: str = Field(default="")
    details: Dict[str, Any] = Field(default_factory=dict)


class CaseResult(BaseModel):
    """Full execution & scoring record for a single evaluation case."""

    case_id: str
    tags: List[str] = Field(default_factory=list)
    input: str
    expected_output: Optional[str] = None
    actual_output: str = ""
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    error: Optional[str] = None
    scores: Dict[str, CaseScore] = Field(default_factory=dict)
    passed: bool = True


class EvalRunSummary(BaseModel):
    """Aggregate statistics for an evaluation run."""

    total_cases: int = 0
    passed_cases: int = 0
    failed_cases: int = 0
    error_cases: int = 0
    pass_rate: float = 0.0
    metric_means: Dict[str, float] = Field(default_factory=dict)
    metric_pass_rates: Dict[str, float] = Field(default_factory=dict)
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    avg_cost_usd: float = 0.0
    total_tokens: int = 0


class EvalRunResult(BaseModel):
    """Complete persisted artifact for an evaluation run."""

    run_id: str = Field(default_factory=lambda: f"run-{uuid.uuid4().hex[:12]}")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_name: str
    dataset_version: str
    dataset_fingerprint: str
    target_name: str
    suite: str
    evaluators: List[str] = Field(default_factory=list)
    tags_filter: List[str] = Field(default_factory=list)
    summary: EvalRunSummary = Field(default_factory=EvalRunSummary)
    case_results: List[CaseResult] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MetricComparison(BaseModel):
    """Statistical comparison between baseline and candidate for one metric."""

    metric: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    relative_change_pct: Optional[float] = None
    ci_95_low: float
    ci_95_high: float
    p_value: float
    welch_p_value: float
    is_significant: bool
    direction: Literal["improved", "regressed", "unchanged"]
    sample_size: int


class ComparisonReport(BaseModel):
    """Complete statistical comparison report across two runs."""

    baseline_run_id: str
    candidate_run_id: str
    baseline_target: str
    candidate_target: str
    dataset_name: str
    dataset_fingerprint_match: bool
    matched_case_count: int
    alpha: float = 0.05
    n_bootstrap: int = 1000
    metrics: Dict[str, MetricComparison] = Field(default_factory=dict)
    latency_p95_delta_ms: float = 0.0
    cost_delta_usd: float = 0.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class GateStatus(str, Enum):
    """CI/CD regression gate outcome."""

    PASS = "PASS"
    FAIL = "FAIL"


class GateRule(BaseModel):
    """Policy rule for a single quality metric."""

    metric: str = Field(..., min_length=1)
    min_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_drop_vs_baseline: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    require_significance: bool = Field(
        default=False,
        description="If true, relative regression only fails gate if statistically significant.",
    )


class GatePolicy(BaseModel):
    """CI/CD regression gating policy loaded from YAML."""

    name: str = Field(default="default-ci-gate")
    description: str = Field(default="")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    min_pass_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_error_rate: Optional[float] = Field(default=0.05, ge=0.0, le=1.0)
    max_p95_latency_ms: Optional[float] = Field(default=None, gt=0.0)
    max_avg_cost_usd: Optional[float] = Field(default=None, ge=0.0)
    require_matching_fingerprint: bool = Field(default=False)
    rules: List[GateRule] = Field(default_factory=list)


class GateViolation(BaseModel):
    """Single policy rule violation discovered during gating."""

    rule_type: Literal[
        "absolute_threshold",
        "relative_regression",
        "latency_ceiling",
        "cost_ceiling",
        "pass_rate",
        "error_rate",
        "dataset_mismatch",
        "missing_metric",
    ]
    metric: str
    message: str
    expected: str
    actual: str
    severity: Literal["error", "warning"] = "error"


class GateVerdict(BaseModel):
    """Structured CI/CD gate verdict (exit code 0 on PASS, 1 on FAIL)."""

    status: GateStatus
    exit_code: int
    policy_name: str
    candidate_run_id: str
    baseline_run_id: Optional[str] = None
    violations: List[GateViolation] = Field(default_factory=list)
    warnings: List[GateViolation] = Field(default_factory=list)
    checked_rules: int = 0
    comparison: Optional[ComparisonReport] = None
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
