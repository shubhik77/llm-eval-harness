"""Async concurrent evaluation runner with semaphore throttling, retries, latency & cost tracking."""

from __future__ import annotations

import asyncio
from collections import defaultdict
import math
from typing import Any, Dict, List, Optional, Sequence
import uuid

from tenacity import AsyncRetrying, stop_after_attempt, wait_exponential

from llm_eval.datasets.schemas import (
    CaseResult,
    CaseScore,
    EvalCase,
    EvalDataset,
    EvalRunResult,
    EvalRunSummary,
    TargetResponse,
)
from llm_eval.evaluators.base import BaseEvaluator, EvaluatorRegistry, default_registry
from llm_eval.runner.storage import EvalRunStore
from llm_eval.runner.targets import BaseTargetAdapter


def compute_percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) without third-party dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(ordered[int(rank)], 2)
    weight = rank - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 2)


class EvalRunner:
    """Concurrent asynchronous evaluation harness engine."""

    def __init__(
        self,
        registry: Optional[EvaluatorRegistry] = None,
        store: Optional[EvalRunStore] = None,
        concurrency: int = 8,
        max_retries: int = 3,
    ) -> None:
        self.registry = registry or default_registry
        self.store = store
        self.concurrency = max(1, concurrency)
        self.max_retries = max(1, max_retries)

    async def _invoke_with_retries(
        self,
        target: BaseTargetAdapter,
        case: EvalCase,
    ) -> TargetResponse:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=0.05, min=0.05, max=0.5),
            reraise=True,
        ):
            with attempt:
                return await target.invoke(case)
        raise RuntimeError("Retry loop exited unexpectedly.")

    async def _run_case(
        self,
        semaphore: asyncio.Semaphore,
        case: EvalCase,
        target: BaseTargetAdapter,
        evaluators: Sequence[BaseEvaluator],
    ) -> CaseResult:
        async with semaphore:
            try:
                response = await self._invoke_with_retries(target, case)
            except Exception as exc:
                return CaseResult(
                    case_id=case.id,
                    tags=list(case.tags),
                    input=case.input,
                    expected_output=case.expected_output,
                    actual_output="",
                    error=f"{type(exc).__name__}: {exc}",
                    scores={},
                    passed=False,
                )

            scores: Dict[str, CaseScore] = {}
            for evaluator in evaluators:
                if not evaluator.is_applicable(case, response):
                    continue
                try:
                    score = await evaluator.evaluate(case, response)
                except Exception as exc:
                    score = CaseScore(
                        evaluator=evaluator.name,
                        score=0.0,
                        passed=False,
                        reason=f"Evaluator error: {type(exc).__name__}: {exc}",
                    )
                scores[evaluator.name] = score

            case_passed = response.error is None and (
                all(s.passed for s in scores.values()) if scores else True
            )

            return CaseResult(
                case_id=case.id,
                tags=list(case.tags),
                input=case.input,
                expected_output=case.expected_output,
                actual_output=response.output,
                tool_calls=list(response.tool_calls),
                latency_ms=response.latency_ms,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                cost_usd=response.cost_usd,
                error=response.error,
                scores=scores,
                passed=case_passed,
            )

    @staticmethod
    def _summarize(case_results: Sequence[CaseResult]) -> EvalRunSummary:
        total = len(case_results)
        if total == 0:
            return EvalRunSummary()

        passed_cases = sum(1 for r in case_results if r.passed)
        error_cases = sum(1 for r in case_results if r.error is not None)
        failed_cases = total - passed_cases

        metric_values: Dict[str, List[float]] = defaultdict(list)
        metric_passes: Dict[str, List[bool]] = defaultdict(list)
        latencies: List[float] = []
        total_cost = 0.0
        total_tokens = 0

        for res in case_results:
            latencies.append(res.latency_ms)
            total_cost += res.cost_usd
            total_tokens += res.prompt_tokens + res.completion_tokens
            for name, cs in res.scores.items():
                metric_values[name].append(cs.score)
                metric_passes[name].append(cs.passed)

        metric_means = {
            name: round(sum(vals) / len(vals), 4)
            for name, vals in sorted(metric_values.items())
            if vals
        }
        metric_pass_rates = {
            name: round(sum(1 for p in flags if p) / len(flags), 4)
            for name, flags in sorted(metric_passes.items())
            if flags
        }

        return EvalRunSummary(
            total_cases=total,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            error_cases=error_cases,
            pass_rate=round(passed_cases / total, 4),
            metric_means=metric_means,
            metric_pass_rates=metric_pass_rates,
            p50_latency_ms=compute_percentile(latencies, 50),
            p95_latency_ms=compute_percentile(latencies, 95),
            p99_latency_ms=compute_percentile(latencies, 99),
            total_cost_usd=round(total_cost, 6),
            avg_cost_usd=round(total_cost / total, 6),
            total_tokens=total_tokens,
        )

    async def run(
        self,
        dataset: EvalDataset,
        target: BaseTargetAdapter,
        suite: str | Sequence[str] = "all",
        evaluators: Optional[Sequence[BaseEvaluator]] = None,
        run_id: Optional[str] = None,
        tags_filter: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        persist: bool = True,
    ) -> EvalRunResult:
        """Run all cases in ``dataset`` against ``target`` concurrently and persist the result."""
        active_evaluators = (
            list(evaluators) if evaluators is not None else self.registry.resolve_suite(suite)
        )
        suite_label = suite if isinstance(suite, str) else ",".join(suite)
        semaphore = asyncio.Semaphore(self.concurrency)

        tasks = [
            self._run_case(semaphore, case, target, active_evaluators)
            for case in dataset.cases
        ]
        case_results = await asyncio.gather(*tasks)

        summary = self._summarize(case_results)
        result = EvalRunResult(
            run_id=run_id or f"run-{uuid.uuid4().hex[:12]}",
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            dataset_fingerprint=dataset.fingerprint,
            target_name=target.name,
            suite=suite_label,
            evaluators=[ev.name for ev in active_evaluators],
            tags_filter=list(tags_filter or []),
            summary=summary,
            case_results=list(case_results),
            metadata=dict(metadata or {}),
        )

        if persist and self.store is not None:
            self.store.save_run(result)
        return result
