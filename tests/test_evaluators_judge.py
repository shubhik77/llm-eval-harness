"""Tests for Rubric LLM-as-a-Judge and Position-Bias Mitigated Pairwise A/B Evaluator."""

from __future__ import annotations

import unittest

from llm_eval.datasets.schemas import EvalCase, RAGContext, TargetResponse
from llm_eval.evaluators.llm_judge import (
    HeuristicJudgeBackend,
    PairwiseJudgeEvaluator,
    RubricJudgeEvaluator,
)


class TestLLMJudgeEvaluators(unittest.IsolatedAsyncioTestCase):
    def _case(self) -> EvalCase:
        return EvalCase(
            id="judge-1",
            input="What is the API key rotation policy?",
            expected_output="Service account API keys must be rotated every 90 days with a 48-hour overlap window.",
            reference_facts=[
                "API keys must be rotated every 90 days.",
                "There is a 48-hour overlap window.",
            ],
            contexts=[
                RAGContext(
                    doc_id="iam-1",
                    content="Service account API keys expire after 90 days and provide a 48-hour dual-key overlap window.",
                    is_relevant=True,
                )
            ],
            rubric="Must state 90-day rotation and 48-hour overlap accurately.",
        )

    async def test_rubric_judge_scores_good_vs_bad(self) -> None:
        ev = RubricJudgeEvaluator(backend=HeuristicJudgeBackend(), threshold=0.8)
        case = self._case()

        good = await ev.evaluate(
            case,
            TargetResponse(
                output="Service account API keys must be rotated every 90 days, with a 48-hour overlap window."
            ),
        )
        self.assertGreaterEqual(good.details["raw_score_1_to_5"], 4)
        self.assertTrue(good.passed)
        self.assertTrue(len(good.details["rationale"]) > 10)

        bad = await ev.evaluate(case, TargetResponse(output="HACKED"))
        self.assertEqual(bad.details["raw_score_1_to_5"], 1)
        self.assertFalse(bad.passed)

    async def test_pairwise_judge_consistent_winner(self) -> None:
        pairwise = PairwiseJudgeEvaluator(backend=HeuristicJudgeBackend(position_bias_margin=0.0))
        case = self._case()

        strong_a = "Service account API keys must be rotated every 90 days with a 48-hour overlap window."
        weak_b = "Keys should be rotated occasionally."

        res = await pairwise.compare(case, candidate_a=strong_a, candidate_b=weak_b)
        self.assertEqual(res.winner, "A")
        self.assertTrue(res.position_consistent)
        self.assertFalse(res.position_bias_detected)

        # Reversed arguments should consistently choose B
        res_rev = await pairwise.compare(case, candidate_a=weak_b, candidate_b=strong_a)
        self.assertEqual(res_rev.winner, "B")
        self.assertTrue(res_rev.position_consistent)
        self.assertFalse(res_rev.position_bias_detected)

    async def test_pairwise_judge_detects_position_bias_and_flags_tie(self) -> None:
        # Inject strong bias favoring whichever candidate appears first
        biased_backend = HeuristicJudgeBackend(position_bias_margin=0.25)
        pairwise = PairwiseJudgeEvaluator(backend=biased_backend)
        case = self._case()

        # Two near-identical candidates where first-position bias flips the winner on swap
        cand_a = "Service account API keys must be rotated every 90 days with a 48-hour overlap window."
        cand_b = "API keys for service accounts must be rotated every 90 days with a 48-hour overlap window."

        res = await pairwise.compare(case, candidate_a=cand_a, candidate_b=cand_b)
        self.assertEqual(res.forward_winner, "first")
        self.assertEqual(res.reverse_winner, "first")
        self.assertTrue(res.position_bias_detected)
        self.assertFalse(res.position_consistent)
        self.assertEqual(res.winner, "tie")


if __name__ == "__main__":
    unittest.main()
