"""API request and response models for the FastAPI evaluation tracking service."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from llm_eval.datasets.schemas import (
    EvalDataset,
    GatePolicy,
)


class CreateRunRequest(BaseModel):
    """Payload for POST /v1/runs to trigger an evaluation run."""

    dataset_path: Optional[str] = Field(
        default=None,
        description="Filesystem path to a YAML/JSONL golden dataset.",
    )
    dataset: Optional[EvalDataset] = Field(
        default=None,
        description="Inline EvalDataset payload (alternative to dataset_path).",
    )
    target: str = Field(
        default="simulated:baseline-v1",
        description="Target spec (e.g., simulated:baseline-v1, simulated:improved-v2, http://...).",
    )
    suite: str = Field(default="all", description="Evaluator suite or comma-separated evaluator names.")
    tags: Optional[List[str]] = Field(default=None, description="Optional case tag filters.")
    concurrency: int = Field(default=8, ge=1, le=64)
    perturb: bool = Field(default=False, description="Apply adversarial perturbations before running.")
    run_id: Optional[str] = Field(default=None)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_dataset_source(self) -> "CreateRunRequest":
        if not self.dataset_path and self.dataset is None:
            raise ValueError("Either 'dataset_path' or inline 'dataset' must be provided.")
        return self


class RunListItem(BaseModel):
    """Compact summary returned by GET /v1/runs."""

    run_id: str
    created_at: datetime
    dataset_name: str
    dataset_version: str
    dataset_fingerprint: str
    target_name: str
    suite: str
    total_cases: int
    pass_rate: float
    p95_latency_ms: float
    total_cost_usd: float
    metric_means: Dict[str, float]


class CompareRunsRequest(BaseModel):
    """Payload for POST /v1/runs/compare."""

    baseline_run_id: str
    candidate_run_id: str
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    n_bootstrap: int = Field(default=1000, ge=100, le=10000)


class EvaluateGateRequest(BaseModel):
    """Payload for POST /v1/gates/evaluate."""

    candidate_run_id: str
    baseline_run_id: Optional[str] = None
    policy_path: Optional[str] = None
    policy: Optional[GatePolicy] = None

    @model_validator(mode="after")
    def _require_policy_source(self) -> "EvaluateGateRequest":
        if not self.policy_path and self.policy is None:
            raise ValueError("Either 'policy_path' or inline 'policy' must be provided.")
        return self


class HealthResponse(BaseModel):
    """Response for GET /healthz."""

    status: str = "ok"
    service: str = "llm-eval-harness"
    version: str = "0.1.0"
    stored_runs: int = 0
