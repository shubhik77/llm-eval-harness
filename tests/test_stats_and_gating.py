"""Tests for StatisticalComparator (bootstrap CI, permutation & Welch tests) and RegressionGate."""

from __future__ import annotations

from pathlib import Path
import unittest

from llm_eval.datasets.loader import load_dataset
from llm_eval.datasets.schemas import (
    CaseResult,
    CaseScore,
    EvalRunResult,
    EvalRunSummary,
    GatePolicy,
    GateRule,
    GateStatus,
)
from llm_eval.gating.gate import RegressionGate, load_gate_policy
from llm_eval.runner.engine import EvalRunner
from llm_eval.runner.stats import StatisticalComparator, welch_two_sided_p_value
from llm_eval.runner.targets import SimulatedModelTarget

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
POLICY_PATH = PROJECT_ROOT / "configs" / "gate_policy.yaml"


class TestStatsAndGating(unittest.IsolatedAsyncioTestCase):
    def test_statistical_comparator_detects_significant_regression(self) -> None:
        base_cases = [
            CaseResult(
                case_id=f"c-{i}",
                input=f"q-{i}",
                scores={"faithfulness": CaseScore(evaluator="faithfulness", score=0.92, passed=True)},
                passed=True,
            )
            for i in range(20)
        ]
        cand_cases = [
            CaseResult(
                case_id=f"c-{i}",
                input=f"q-{i}",
                scores={"faithfulness": CaseScore(evaluator="faithfulness", score=0.58, passed=False)},
                passed=False,
            )
            for i in range(20)
        ]
        base_run = EvalRunResult(
            run_id="base",
            dataset_name="synth",
            dataset_version="1.0",
            dataset_fingerprint="abc123",
            target_name="v1",
            suite="rag",
            summary=EvalRunSummary(total_cases=20, passed_cases=20, pass_rate=1.0, metric_means={"faithfulness": 0.92}),
            case_results=base_cases,
        )
        cand_run = EvalRunResult(
            run_id="cand",
            dataset_name="synth",
            dataset_version="1.0",
            dataset_fingerprint="abc123",
            target_name="v2",
            suite="rag",
            summary=EvalRunSummary(total_cases=20, passed_cases=0, pass_rate=0.0, metric_means={"faithfulness": 0.58}),
            case_results=cand_cases,
        )

        comp = StatisticalComparator(alpha=0.05, n_bootstrap=500, n_permutations=500, seed=11).compare(
            base_run, cand_run
        )
        mc = comp.metrics["faithfulness"]
        self.assertAlmostEqual(mc.delta, -0.34, places=3)
        self.assertLess(mc.ci_95_high, 0.0)
        self.assertLess(mc.p_value, 0.01)
        self.assertTrue(mc.is_significant)
        self.assertEqual(mc.direction, "regressed")

    def test_welch_p_value_sanity(self) -> None:
        same_p = welch_two_sided_p_value([0.8, 0.85, 0.9, 0.82], [0.81, 0.84, 0.89, 0.83])
        self.assertGreater(same_p, 0.5)

        diff_p = welch_two_sided_p_value([0.90, 0.92, 0.95, 0.91, 0.93], [0.40, 0.42, 0.38, 0.45, 0.41])
        self.assertLess(diff_p, 0.001)

    async def test_ci_regression_gate_pass_on_improved_and_fail_on_regressed(self) -> None:
        policy = load_gate_policy(POLICY_PATH)
        runner = EvalRunner(concurrency=6)
        ds = load_dataset(DATASETS_DIR / "rag_qa_golden.yaml")

        baseline = await runner.run(ds, SimulatedModelTarget("baseline-v1"), suite="rag", persist=False)
        improved = await runner.run(ds, SimulatedModelTarget("improved-v2"), suite="rag", persist=False)
        regressed = await runner.run(ds, SimulatedModelTarget("regressed-v3"), suite="rag", persist=False)

        gate = RegressionGate(policy)

        verdict_pass = gate.evaluate(candidate=improved, baseline=baseline)
        self.assertEqual(verdict_pass.status, GateStatus.PASS)
        self.assertEqual(verdict_pass.exit_code, 0)
        self.assertEqual(len(verdict_pass.violations), 0)

        verdict_fail = gate.evaluate(candidate=regressed, baseline=baseline)
        self.assertEqual(verdict_fail.status, GateStatus.FAIL)
        self.assertEqual(verdict_fail.exit_code, 1)
        self.assertGreater(len(verdict_fail.violations), 0)
        violated_types = {v.rule_type for v in verdict_fail.violations}
        self.assertTrue(
            {"absolute_threshold", "relative_regression", "latency_ceiling"} & violated_types
        )

    async def test_gate_enforces_dataset_fingerprint_mismatch(self) -> None:
        policy = GatePolicy(
            name="strict-fp",
            require_matching_fingerprint=True,
            rules=[GateRule(metric="token_f1", min_score=0.5)],
        )
        r1 = EvalRunResult(
            run_id="r1",
            dataset_name="ds",
            dataset_version="1.0",
            dataset_fingerprint="aaaa1111aaaa1111",
            target_name="v1",
            suite="rag",
            summary=EvalRunSummary(total_cases=1, passed_cases=1, pass_rate=1.0, metric_means={"token_f1": 0.9}),
        )
        r2 = r1.model_copy(update={"run_id": "r2", "dataset_fingerprint": "bbbb2222bbbb2222"})
        verdict = RegressionGate(policy).evaluate(candidate=r2, baseline=r1)
        self.assertEqual(verdict.status, GateStatus.FAIL)
        self.assertTrue(any(v.rule_type == "dataset_mismatch" for v in verdict.violations))


if __name__ == "__main__":
    unittest.main()
