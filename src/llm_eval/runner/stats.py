"""Statistical comparison engine: delta, bootstrap 95% CI, permutation & Welch significance tests."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Literal, Sequence, Tuple

from llm_eval.datasets.schemas import (
    ComparisonReport,
    EvalRunResult,
    MetricComparison,
)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _sample_variance(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mu = _mean(values)
    return sum((x - mu) ** 2 for x in values) / (n - 1)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta function (Lentz's method)."""
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def welch_two_sided_p_value(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Compute exact two-sided Welch's t-test p-value using stdlib math only."""
    n1, n2 = len(sample_a), len(sample_b)
    if n1 < 2 or n2 < 2:
        return 1.0

    m1, m2 = _mean(sample_a), _mean(sample_b)
    v1, v2 = _sample_variance(sample_a), _sample_variance(sample_b)
    se_sq = (v1 / n1) + (v2 / n2)

    if se_sq <= 1e-15:
        return 1.0 if abs(m2 - m1) <= 1e-12 else 0.0

    t_stat = abs(m2 - m1) / math.sqrt(se_sq)
    num = se_sq ** 2
    den = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
    df = num / den if den > 0 else float(n1 + n2 - 2)
    x = df / (df + t_stat * t_stat)
    p_val = _regularized_incomplete_beta(df / 2.0, 0.5, x)
    return max(0.0, min(1.0, p_val))


def bootstrap_diff_ci(
    baseline_vals: Sequence[float],
    candidate_vals: Sequence[float],
    paired: bool = True,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval for (candidate - baseline)."""
    if not baseline_vals or not candidate_vals:
        return 0.0, 0.0

    rng = random.Random(seed)
    deltas: List[float] = []

    if paired and len(baseline_vals) == len(candidate_vals):
        n = len(baseline_vals)
        diffs = [c - b for b, c in zip(baseline_vals, candidate_vals)]
        for _ in range(n_bootstrap):
            sample = [diffs[rng.randrange(n)] for _ in range(n)]
            deltas.append(sum(sample) / n)
    else:
        n_b = len(baseline_vals)
        n_c = len(candidate_vals)
        for _ in range(n_bootstrap):
            sb = sum(baseline_vals[rng.randrange(n_b)] for _ in range(n_b)) / n_b
            sc = sum(candidate_vals[rng.randrange(n_c)] for _ in range(n_c)) / n_c
            deltas.append(sc - sb)

    deltas.sort()
    low_idx = max(0, int(0.025 * len(deltas)))
    high_idx = min(len(deltas) - 1, int(0.975 * len(deltas)))
    return deltas[low_idx], deltas[high_idx]


def permutation_p_value(
    baseline_vals: Sequence[float],
    candidate_vals: Sequence[float],
    paired: bool = True,
    n_permutations: int = 2000,
    seed: int = 42,
) -> float:
    """Two-sided permutation test p-value (paired sign-flip when aligned, pooled otherwise)."""
    if not baseline_vals or not candidate_vals:
        return 1.0

    observed = abs(_mean(candidate_vals) - _mean(baseline_vals))
    if observed <= 1e-12:
        return 1.0

    rng = random.Random(seed)
    extreme = 0

    if paired and len(baseline_vals) == len(candidate_vals):
        diffs = [c - b for b, c in zip(baseline_vals, candidate_vals)]
        n = len(diffs)
        for _ in range(n_permutations):
            perm_mean = sum(d if rng.getrandbits(1) else -d for d in diffs) / n
            if abs(perm_mean) >= observed - 1e-12:
                extreme += 1
    else:
        pooled = list(baseline_vals) + list(candidate_vals)
        n_b = len(baseline_vals)
        n_c = len(candidate_vals)
        for _ in range(n_permutations):
            rng.shuffle(pooled)
            m_b = sum(pooled[:n_b]) / n_b
            m_c = sum(pooled[n_b:]) / n_c
            if abs(m_c - m_b) >= observed - 1e-12:
                extreme += 1

    return (extreme + 1) / (n_permutations + 1)


class StatisticalComparator:
    """Compares candidate vs baseline evaluation runs with bootstrap CIs & significance tests."""

    def __init__(
        self,
        alpha: float = 0.05,
        n_bootstrap: int = 1000,
        n_permutations: int = 2000,
        seed: int = 42,
    ) -> None:
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.n_permutations = n_permutations
        self.seed = seed

    def compare(self, baseline: EvalRunResult, candidate: EvalRunResult) -> ComparisonReport:
        """Compare all shared metrics across ``baseline`` and ``candidate`` runs."""
        base_by_id = {c.case_id: c for c in baseline.case_results}
        cand_by_id = {c.case_id: c for c in candidate.case_results}
        shared_ids = sorted(set(base_by_id.keys()) & set(cand_by_id.keys()))

        all_metrics = sorted(
            set(baseline.summary.metric_means.keys()) | set(candidate.summary.metric_means.keys())
        )

        comparisons: Dict[str, MetricComparison] = {}
        for idx, metric in enumerate(all_metrics):
            paired_base: List[float] = []
            paired_cand: List[float] = []
            for cid in shared_ids:
                b_score = base_by_id[cid].scores.get(metric)
                c_score = cand_by_id[cid].scores.get(metric)
                if b_score is not None and c_score is not None:
                    paired_base.append(b_score.score)
                    paired_cand.append(c_score.score)

            if paired_base:
                b_vals, c_vals, is_paired = paired_base, paired_cand, True
            else:
                b_vals = [
                    r.scores[metric].score for r in baseline.case_results if metric in r.scores
                ]
                c_vals = [
                    r.scores[metric].score for r in candidate.case_results if metric in r.scores
                ]
                is_paired = False

            if not b_vals or not c_vals:
                continue

            b_mean = _mean(b_vals)
            c_mean = _mean(c_vals)
            delta = c_mean - b_mean
            rel_pct = ((delta / b_mean) * 100.0) if abs(b_mean) > 1e-9 else None

            ci_low, ci_high = bootstrap_diff_ci(
                b_vals,
                c_vals,
                paired=is_paired,
                n_bootstrap=self.n_bootstrap,
                seed=self.seed + idx,
            )
            perm_p = permutation_p_value(
                b_vals,
                c_vals,
                paired=is_paired,
                n_permutations=self.n_permutations,
                seed=self.seed + idx,
            )
            welch_p = welch_two_sided_p_value(b_vals, c_vals)
            is_sig = perm_p < self.alpha and abs(delta) > 1e-9

            if delta > 1e-6:
                direction: Literal["improved", "regressed", "unchanged"] = "improved"
            elif delta < -1e-6:
                direction = "regressed"
            else:
                direction = "unchanged"

            comparisons[metric] = MetricComparison(
                metric=metric,
                baseline_mean=round(b_mean, 4),
                candidate_mean=round(c_mean, 4),
                delta=round(delta, 4),
                relative_change_pct=round(rel_pct, 2) if rel_pct is not None else None,
                ci_95_low=round(ci_low, 4),
                ci_95_high=round(ci_high, 4),
                p_value=round(perm_p, 4),
                welch_p_value=round(welch_p, 4),
                is_significant=is_sig,
                direction=direction,
                sample_size=len(b_vals) if is_paired else min(len(b_vals), len(c_vals)),
            )

        return ComparisonReport(
            baseline_run_id=baseline.run_id,
            candidate_run_id=candidate.run_id,
            baseline_target=baseline.target_name,
            candidate_target=candidate.target_name,
            dataset_name=candidate.dataset_name,
            dataset_fingerprint_match=(baseline.dataset_fingerprint == candidate.dataset_fingerprint),
            matched_case_count=len(shared_ids),
            alpha=self.alpha,
            n_bootstrap=self.n_bootstrap,
            metrics=comparisons,
            latency_p95_delta_ms=round(
                candidate.summary.p95_latency_ms - baseline.summary.p95_latency_ms, 2
            ),
            cost_delta_usd=round(
                candidate.summary.avg_cost_usd - baseline.summary.avg_cost_usd, 6
            ),
        )
