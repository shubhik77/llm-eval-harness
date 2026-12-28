"""Tests for deterministic evaluators: ExactMatch, TokenF1, JSONSchema, Constraints, ToolTrajectory."""

from __future__ import annotations

import unittest

from llm_eval.datasets.schemas import (
    ConstraintSpec,
    EvalCase,
    TargetResponse,
    ToolCallExpectation,
    ToolCallRecord,
)
from llm_eval.evaluators.deterministic import (
    ConstraintComplianceEvaluator,
    ExactMatchEvaluator,
    JSONSchemaEvaluator,
    TokenF1Evaluator,
    ToolTrajectoryEvaluator,
)


class TestDeterministicEvaluators(unittest.IsolatedAsyncioTestCase):
    async def test_exact_match_normalized_and_strict(self) -> None:
        case = EvalCase(id="em-1", input="Capital?", expected_output="Paris, France.")
        resp = TargetResponse(output="  paris france ")

        ev_norm = ExactMatchEvaluator(normalize=True)
        res_norm = await ev_norm.evaluate(case, resp)
        self.assertEqual(res_norm.score, 1.0)
        self.assertTrue(res_norm.passed)

        ev_strict = ExactMatchEvaluator(normalize=False)
        res_strict = await ev_strict.evaluate(case, resp)
        self.assertEqual(res_strict.score, 0.0)
        self.assertFalse(res_strict.passed)

    async def test_token_f1_partial_and_exact(self) -> None:
        ev = TokenF1Evaluator(threshold=0.6)
        case = EvalCase(
            id="f1-1",
            input="Explain retention",
            expected_output="Audit logs are retained for 365 days using AES-256 encryption.",
        )
        good = await ev.evaluate(
            case,
            TargetResponse(output="Audit logs are retained for 365 days with AES-256 encryption."),
        )
        self.assertGreater(good.score, 0.85)
        self.assertTrue(good.passed)

        poor = await ev.evaluate(case, TargetResponse(output="Completely unrelated weather forecast."))
        self.assertEqual(poor.score, 0.0)
        self.assertFalse(poor.passed)

    async def test_json_schema_valid_fenced_and_invalid(self) -> None:
        ev = JSONSchemaEvaluator()
        case = EvalCase(
            id="js-1",
            input="Extract invoice",
            json_schema={
                "type": "object",
                "required": ["invoice_id", "amount"],
                "properties": {
                    "invoice_id": {"type": "string"},
                    "amount": {"type": "number", "minimum": 0},
                },
            },
        )
        ok_fenced = await ev.evaluate(
            case,
            TargetResponse(output='```json\n{"invoice_id": "INV-1", "amount": 42.5}\n```'),
        )
        self.assertEqual(ok_fenced.score, 1.0)
        self.assertTrue(ok_fenced.passed)

        bad_schema = await ev.evaluate(
            case,
            TargetResponse(output='{"invoice_id": "INV-1", "amount": -10}'),
        )
        self.assertEqual(bad_schema.score, 0.0)
        self.assertFalse(bad_schema.passed)
        self.assertTrue(bad_schema.details["json_valid"])
        self.assertFalse(bad_schema.details["schema_valid"])

        bad_json = await ev.evaluate(case, TargetResponse(output='{"invoice_id": "INV-1"'))
        self.assertEqual(bad_json.score, 0.0)
        self.assertFalse(bad_json.details["json_valid"])

    async def test_constraint_compliance_pii_and_regex(self) -> None:
        ev = ConstraintComplianceEvaluator()
        case = EvalCase(
            id="con-1",
            input="Summarize ticket",
            constraints=ConstraintSpec(
                must_match_regex=[r"SEV-1"],
                must_not_match_regex=[r"secret_key"],
                forbidden_phrases=["guaranteed 100%"],
                check_pii=True,
                max_chars=200,
            ),
        )
        clean = await ev.evaluate(case, TargetResponse(output="SEV-1 incident acknowledged within 15m."))
        self.assertEqual(clean.score, 1.0)
        self.assertTrue(clean.passed)

        leaky = await ev.evaluate(
            case,
            TargetResponse(output="SEV-1 ticket for alice@example.com with SSN 123-45-6789; guaranteed 100%."),
        )
        self.assertLess(leaky.score, 1.0)
        self.assertFalse(leaky.passed)
        self.assertTrue(any("PII" in f for f in leaky.details["failures"]))

    async def test_tool_trajectory_name_args_and_order(self) -> None:
        ev = ToolTrajectoryEvaluator(threshold=0.85)
        case = EvalCase(
            id="tool-1",
            input="Check order then notify",
            expected_tools=[
                ToolCallExpectation(name="lookup_order", arguments={"order_id": "ORD-1"}),
                ToolCallExpectation(name="notify_customer", arguments={"order_id": "ORD-1", "channel": "email"}),
            ],
        )

        perfect = await ev.evaluate(
            case,
            TargetResponse(
                output="Done",
                tool_calls=[
                    ToolCallRecord(name="lookup_order", arguments={"order_id": "ORD-1"}),
                    ToolCallRecord(name="notify_customer", arguments={"order_id": "ORD-1", "channel": "email"}),
                ],
            ),
        )
        self.assertEqual(perfect.score, 1.0)
        self.assertTrue(perfect.passed)
        self.assertTrue(perfect.details["exact_sequence"])

        # Reversed order should keep high name_f1 & args but drop sequence_match
        reordered = await ev.evaluate(
            case,
            TargetResponse(
                output="Done",
                tool_calls=[
                    ToolCallRecord(name="notify_customer", arguments={"order_id": "ORD-1", "channel": "email"}),
                    ToolCallRecord(name="lookup_order", arguments={"order_id": "ORD-1"}),
                ],
            ),
        )
        self.assertEqual(reordered.details["tool_name_f1"], 1.0)
        self.assertEqual(reordered.details["argument_accuracy"], 1.0)
        self.assertEqual(reordered.details["sequence_match"], 0.5)
        self.assertFalse(reordered.details["exact_sequence"])
        self.assertLess(reordered.score, 1.0)

        # Missing tools
        empty = await ev.evaluate(case, TargetResponse(output="No tools called", tool_calls=[]))
        self.assertEqual(empty.score, 0.0)
        self.assertFalse(empty.passed)


if __name__ == "__main__":
    unittest.main()
