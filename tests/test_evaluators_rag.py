"""Tests for RAGAS-inspired RAG evaluators: Faithfulness, ContextRecall, ContextPrecision, AnswerRelevancy."""

from __future__ import annotations

import unittest

from llm_eval.datasets.schemas import EvalCase, RAGContext, TargetResponse
from llm_eval.evaluators.rag import (
    AnswerRelevancyEvaluator,
    ContextPrecisionEvaluator,
    ContextRecallEvaluator,
    FaithfulnessEvaluator,
)


class TestRAGEvaluators(unittest.IsolatedAsyncioTestCase):
    def _sample_case(self) -> EvalCase:
        return EvalCase(
            id="rag-test-1",
            input="What are the RPO and RTO targets for PostgreSQL?",
            expected_output="PostgreSQL has an RPO of 5 minutes via WAL archiving to S3 and an RTO of 30 minutes via automated standby promotion.",
            reference_facts=[
                "PostgreSQL RPO is 5 minutes via WAL archiving to S3.",
                "PostgreSQL RTO is 30 minutes via automated standby promotion.",
            ],
            contexts=[
                RAGContext(
                    doc_id="d1",
                    content="Primary PostgreSQL Disaster Recovery targets: RPO is 5 minutes using continuous WAL archiving to S3, and RTO is 30 minutes via automated standby promotion.",
                    is_relevant=True,
                ),
                RAGContext(
                    doc_id="d2",
                    content="Office espresso machine maintenance happens every Friday afternoon.",
                    is_relevant=False,
                ),
            ],
        )

    async def test_faithfulness_rewards_grounded_and_catches_hallucinated_numbers(self) -> None:
        ev = FaithfulnessEvaluator(threshold=0.8)
        case = self._sample_case()

        grounded = await ev.evaluate(
            case,
            TargetResponse(
                output="PostgreSQL achieves an RPO of 5 minutes via WAL archiving to S3. Its RTO is 30 minutes through automated standby promotion."
            ),
        )
        self.assertEqual(grounded.score, 1.0)
        self.assertTrue(grounded.passed)

        hallucinated = await ev.evaluate(
            case,
            TargetResponse(
                output="PostgreSQL achieves an RPO of 5 minutes via WAL archiving. It also supports 99.9999% uptime across 420 quantum regions."
            ),
        )
        self.assertEqual(hallucinated.score, 0.5)
        self.assertFalse(hallucinated.passed)
        self.assertEqual(len(hallucinated.details["unsupported_claims"]), 1)

    async def test_context_recall_and_precision(self) -> None:
        case = self._sample_case()
        resp = TargetResponse(output=case.expected_output or "")

        recall_ev = ContextRecallEvaluator()
        recall_res = await recall_ev.evaluate(case, resp)
        self.assertEqual(recall_res.score, 1.0)
        self.assertTrue(recall_res.passed)

        # Rank-1 relevant, rank-2 irrelevant -> AP = 1.0
        prec_ev = ContextPrecisionEvaluator()
        prec_good = await prec_ev.evaluate(case, resp)
        self.assertEqual(prec_good.score, 1.0)

        # Swapping distractor to rank-1 drops Average Precision to 0.5
        swapped_case = case.model_copy(update={"contexts": list(reversed(case.contexts))})
        prec_worse = await prec_ev.evaluate(swapped_case, resp)
        self.assertEqual(prec_worse.score, 0.5)

    async def test_answer_relevancy_penalizes_evasive_refusal(self) -> None:
        ev = AnswerRelevancyEvaluator(threshold=0.7)
        case = self._sample_case()

        relevant = await ev.evaluate(case, TargetResponse(output=case.expected_output or ""))
        self.assertGreaterEqual(relevant.score, 0.85)
        self.assertTrue(relevant.passed)

        refusal = await ev.evaluate(
            case,
            TargetResponse(output="I don't know the answer to this question."),
        )
        self.assertLess(refusal.score, 0.3)
        self.assertFalse(refusal.passed)
        self.assertTrue(refusal.details["is_refusal"])


if __name__ == "__main__":
    unittest.main()
