"""Configurable YAML CI/CD regression gate evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import yaml

from llm_eval.datasets.schemas import (
    ComparisonReport,
    EvalRunResult,
    GatePolicy,
    GateStatus,
    GateVerdict,
    GateViolation,
)
from llm_eval.runner.stats import StatisticalComparator


def load_gate_policy(path: Union[str, Path]) -> GatePolicy:
    """Load and validate a GatePolicy from a YAML file."""
    policy_path = Path(path)
    if not policy_path.exists():
        raise FileNotFoundError(f"Gate policy file not found: {policy_path}")
    raw = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Gate policy YAML must be a mapping: {policy_path}")
    return GatePolicy.model_validate(raw)


class RegressionGate:
    """Evaluates a candidate run (and optional baseline) against a GatePolicy."""

    def __init__(self, policy: GatePolicy) -> None:
        self.policy = policy
        self.comparator = StatisticalComparator(alpha=policy.alpha)

    def evaluate(
        self,
        candidate: EvalRunResult,
        baseline: Optional[EvalRunResult] = None,
    ) -> GateVerdict:
        """Return a structured GateVerdict (PASS/FAIL with exit code 0/1)."""
        violations: List[GateViolation] = []
        warnings: List[GateViolation] = []
        checked = 0

        comparison: Optional[ComparisonReport] = None
        if baseline is not None:
            comparison = self.comparator.compare(baseline=baseline, candidate=candidate)
            checked += 1
            if not comparison.dataset_fingerprint_match:
                issue = GateViolation(
                    rule_type="dataset_mismatch",
                    metric="dataset_fingerprint",
                    message=(
                        f"Dataset fingerprint mismatch: baseline={baseline.dataset_fingerprint[:12]} "
                        f"vs candidate={candidate.dataset_fingerprint[:12]}"
                    ),
                    expected=baseline.dataset_fingerprint[:12],
                    actual=candidate.dataset_fingerprint[:12],
                    severity="error" if self.policy.require_matching_fingerprint else "warning",
                )
                if self.policy.require_matching_fingerprint:
                    violations.append(issue)
                else:
                    warnings.append(issue)

        # Global SLA checks: error rate, pass rate, latency p95, avg cost
        total = max(1, candidate.summary.total_cases)
        error_rate = candidate.summary.error_cases / total
        if self.policy.max_error_rate is not None:
            checked += 1
            if error_rate > self.policy.max_error_rate:
                violations.append(
                    GateViolation(
                        rule_type="error_rate",
                        metric="error_rate",
                        message=(
                            f"Case error rate {error_rate:.2%} exceeds max_error_rate "
                            f"{self.policy.max_error_rate:.2%}."
                        ),
                        expected=f"<= {self.policy.max_error_rate:.4f}",
                        actual=f"{error_rate:.4f}",
                    )
                )

        if self.policy.min_pass_rate is not None:
            checked += 1
            if candidate.summary.pass_rate < self.policy.min_pass_rate:
                violations.append(
                    GateViolation(
                        rule_type="pass_rate",
                        metric="pass_rate",
                        message=(
                            f"Overall pass rate {candidate.summary.pass_rate:.2%} is below "
                            f"minimum {self.policy.min_pass_rate:.2%}."
                        ),
                        expected=f">= {self.policy.min_pass_rate:.4f}",
                        actual=f"{candidate.summary.pass_rate:.4f}",
                    )
                )

        if self.policy.max_p95_latency_ms is not None:
            checked += 1
            if candidate.summary.p95_latency_ms > self.policy.max_p95_latency_ms:
                violations.append(
                    GateViolation(
                        rule_type="latency_ceiling",
                        metric="p95_latency_ms",
                        message=(
                            f"p95 latency {candidate.summary.p95_latency_ms:.1f}ms exceeds ceiling "
                            f"{self.policy.max_p95_latency_ms:.1f}ms."
                        ),
                        expected=f"<= {self.policy.max_p95_latency_ms:.1f}ms",
                        actual=f"{candidate.summary.p95_latency_ms:.1f}ms",
                    )
                )

        if self.policy.max_avg_cost_usd is not None:
            checked += 1
            if candidate.summary.avg_cost_usd > self.policy.max_avg_cost_usd:
                violations.append(
                    GateViolation(
                        rule_type="cost_ceiling",
                        metric="avg_cost_usd",
                        message=(
                            f"Average cost ${candidate.summary.avg_cost_usd:.5f} exceeds ceiling "
                            f"${self.policy.max_avg_cost_usd:.5f}."
                        ),
                        expected=f"<= ${self.policy.max_avg_cost_usd:.5f}",
                        actual=f"${candidate.summary.avg_cost_usd:.5f}",
                    )
                )

        # Per-metric absolute thresholds & relative regression caps
        for rule in self.policy.rules:
            metric = rule.metric
            if metric not in candidate.summary.metric_means:
                # Metric may not apply to this dataset/suite (e.g. json_schema on RAG dataset);
                # record as warning rather than spurious failure.
                warnings.append(
                    GateViolation(
                        rule_type="missing_metric",
                        metric=metric,
                        message=f"Metric '{metric}' not present in candidate run; rule skipped.",
                        expected="present",
                        actual="absent",
                        severity="warning",
                    )
                )
                continue

            actual_val = candidate.summary.metric_means[metric]

            if rule.min_score is not None:
                checked += 1
                if actual_val < rule.min_score:
                    violations.append(
                        GateViolation(
                            rule_type="absolute_threshold",
                            metric=metric,
                            message=(
                                f"Metric '{metric}' scored {actual_val:.4f}, below minimum "
                                f"threshold {rule.min_score:.4f}."
                            ),
                            expected=f">= {rule.min_score:.4f}",
                            actual=f"{actual_val:.4f}",
                        )
                    )

            if rule.max_drop_vs_baseline is not None and comparison is not None:
                comp = comparison.metrics.get(metric)
                if comp is not None:
                    checked += 1
                    drop = -comp.delta  # positive when candidate regressed
                    if drop > rule.max_drop_vs_baseline + 1e-9:
                        if rule.require_significance and not comp.is_significant:
                            warnings.append(
                                GateViolation(
                                    rule_type="relative_regression",
                                    metric=metric,
                                    message=(
                                        f"Metric '{metric}' dropped by {drop:.4f} (cap {rule.max_drop_vs_baseline:.4f}), "
                                        f"but p={comp.p_value:.4f} >= alpha={self.policy.alpha}; warning only."
                                    ),
                                    expected=f"drop <= {rule.max_drop_vs_baseline:.4f}",
                                    actual=f"drop {drop:.4f} (p={comp.p_value:.4f})",
                                    severity="warning",
                                )
                            )
                        else:
                            violations.append(
                                GateViolation(
                                    rule_type="relative_regression",
                                    metric=metric,
                                    message=(
                                        f"Metric '{metric}' regressed by {drop:.4f} vs baseline "
                                        f"({comp.baseline_mean:.4f} -> {comp.candidate_mean:.4f}, "
                                        f"max allowed drop {rule.max_drop_vs_baseline:.4f}, p={comp.p_value:.4f})."
                                    ),
                                    expected=f"drop <= {rule.max_drop_vs_baseline:.4f}",
                                    actual=f"drop {drop:.4f} (p={comp.p_value:.4f})",
                                )
                            )

        passed = len(violations) == 0
        return GateVerdict(
            status=GateStatus.PASS if passed else GateStatus.FAIL,
            exit_code=0 if passed else 1,
            policy_name=self.policy.name,
            candidate_run_id=candidate.run_id,
            baseline_run_id=baseline.run_id if baseline else None,
            violations=violations,
            warnings=warnings,
            checked_rules=checked,
            comparison=comparison,
        )
