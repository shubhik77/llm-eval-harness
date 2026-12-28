"""FastAPI Tracking Service for triggering, storing, comparing, and gating LLM eval runs."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

from fastapi import FastAPI, HTTPException, Query

from llm_eval.api.schemas import (
    CompareRunsRequest,
    CreateRunRequest,
    EvaluateGateRequest,
    HealthResponse,
    RunListItem,
)
from llm_eval.config import get_settings
from llm_eval.datasets.loader import compute_dataset_fingerprint, filter_dataset, load_dataset
from llm_eval.datasets.perturbation import AdversarialPerturber, PerturbationConfig
from llm_eval.datasets.schemas import (
    ComparisonReport,
    EvalRunResult,
    GateVerdict,
)
from llm_eval.evaluators.base import default_registry
from llm_eval.gating.gate import RegressionGate, load_gate_policy
from llm_eval.runner.engine import EvalRunner
from llm_eval.runner.stats import StatisticalComparator
from llm_eval.runner.storage import EvalRunStore
from llm_eval.runner.targets import resolve_target


def create_app(db_path: Optional[Union[str, Path]] = None) -> FastAPI:
    """Create a configured FastAPI application backed by SQLite EvalRunStore."""
    settings = get_settings()
    resolved_db = Path(db_path) if db_path is not None else settings.db_path
    store = EvalRunStore(db_path=resolved_db)

    application = FastAPI(
        title="LLM Eval Harness Tracking API",
        description="Automated LLM, RAG & Agent Evaluation Platform with CI/CD Regression Gating.",
        version="0.1.0",
    )
    application.state.store = store

    @application.get("/healthz", response_model=HealthResponse, tags=["system"])
    async def healthz() -> HealthResponse:
        runs = store.list_runs(limit=1000)
        return HealthResponse(status="ok", stored_runs=len(runs))

    @application.post("/v1/runs", response_model=EvalRunResult, status_code=201, tags=["runs"])
    async def create_run(request: CreateRunRequest) -> EvalRunResult:
        try:
            if request.dataset is not None:
                ds = request.dataset.model_copy(deep=True)
                ds.fingerprint = compute_dataset_fingerprint(ds)
                if request.tags:
                    ds = filter_dataset(ds, tags=request.tags)
            else:
                ds = load_dataset(request.dataset_path or "", tags=request.tags)

            if request.perturb:
                ds = AdversarialPerturber(PerturbationConfig(include_originals=True)).perturb_dataset(ds)

            target_adapter = resolve_target(request.target)
            runner = EvalRunner(
                registry=default_registry,
                store=store,
                concurrency=request.concurrency,
            )
            return await runner.run(
                dataset=ds,
                target=target_adapter,
                suite=request.suite,
                run_id=request.run_id,
                tags_filter=request.tags,
                metadata=request.metadata,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/v1/runs", response_model=List[RunListItem], tags=["runs"])
    async def list_runs(
        dataset_name: Optional[str] = Query(default=None),
        target_name: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> List[RunListItem]:
        runs = store.list_runs(dataset_name=dataset_name, target_name=target_name, limit=limit)
        return [
            RunListItem(
                run_id=r.run_id,
                created_at=r.created_at,
                dataset_name=r.dataset_name,
                dataset_version=r.dataset_version,
                dataset_fingerprint=r.dataset_fingerprint,
                target_name=r.target_name,
                suite=r.suite,
                total_cases=r.summary.total_cases,
                pass_rate=r.summary.pass_rate,
                p95_latency_ms=r.summary.p95_latency_ms,
                total_cost_usd=r.summary.total_cost_usd,
                metric_means=r.summary.metric_means,
            )
            for r in runs
        ]

    @application.get("/v1/runs/{run_id}", response_model=EvalRunResult, tags=["runs"])
    async def get_run(run_id: str) -> EvalRunResult:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run

    @application.post("/v1/runs/compare", response_model=ComparisonReport, tags=["comparison"])
    async def compare_runs(request: CompareRunsRequest) -> ComparisonReport:
        baseline = store.get_run(request.baseline_run_id)
        if baseline is None:
            raise HTTPException(
                status_code=404, detail=f"Baseline run '{request.baseline_run_id}' not found."
            )
        candidate = store.get_run(request.candidate_run_id)
        if candidate is None:
            raise HTTPException(
                status_code=404, detail=f"Candidate run '{request.candidate_run_id}' not found."
            )
        comparator = StatisticalComparator(alpha=request.alpha, n_bootstrap=request.n_bootstrap)
        return comparator.compare(baseline=baseline, candidate=candidate)

    @application.post("/v1/gates/evaluate", response_model=GateVerdict, tags=["gating"])
    async def evaluate_gate(request: EvaluateGateRequest) -> GateVerdict:
        candidate = store.get_run(request.candidate_run_id)
        if candidate is None:
            raise HTTPException(
                status_code=404, detail=f"Candidate run '{request.candidate_run_id}' not found."
            )
        baseline = None
        if request.baseline_run_id:
            baseline = store.get_run(request.baseline_run_id)
            if baseline is None:
                raise HTTPException(
                    status_code=404, detail=f"Baseline run '{request.baseline_run_id}' not found."
                )

        try:
            policy = (
                request.policy
                if request.policy is not None
                else load_gate_policy(request.policy_path or "")
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return RegressionGate(policy).evaluate(candidate=candidate, baseline=baseline)

    return application


app = create_app()
