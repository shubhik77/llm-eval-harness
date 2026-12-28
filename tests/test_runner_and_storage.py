"""Tests for EvalRunner, target adapters (Simulated, Callable, HTTP), retries, and SQLite persistence."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest

import httpx

from llm_eval.datasets.loader import load_dataset
from llm_eval.datasets.schemas import EvalCase, EvalDataset
from llm_eval.runner.engine import EvalRunner
from llm_eval.runner.storage import EvalRunStore
from llm_eval.runner.targets import (
    CallableTargetAdapter,
    HTTPTargetAdapter,
    SimulatedModelTarget,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"


class TestRunnerAndStorage(unittest.IsolatedAsyncioTestCase):
    async def test_runner_persists_and_loads_from_sqlite(self) -> None:
        ds = load_dataset(DATASETS_DIR / "structured_extraction_golden.yaml")
        with tempfile.TemporaryDirectory() as tmpdir:
            store = EvalRunStore(Path(tmpdir) / "runs.db")
            runner = EvalRunner(store=store, concurrency=4)
            run = await runner.run(
                dataset=ds,
                target=SimulatedModelTarget("improved-v2"),
                suite="json",
                run_id="json-v2-test",
            )

            self.assertEqual(run.run_id, "json-v2-test")
            self.assertEqual(run.summary.total_cases, len(ds.cases))
            self.assertEqual(run.summary.metric_means["json_schema"], 1.0)
            self.assertGreater(run.summary.p95_latency_ms, 0.0)
            self.assertGreater(run.summary.total_cost_usd, 0.0)

            loaded = store.get_run("json-v2-test")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.dataset_fingerprint, ds.fingerprint)
            self.assertEqual(len(loaded.case_results), len(ds.cases))
            self.assertEqual(len(store.list_runs()), 1)
            self.assertTrue(store.delete_run("json-v2-test"))
            self.assertIsNone(store.get_run("json-v2-test"))

    async def test_runner_retries_transient_target_errors_and_respects_concurrency(self) -> None:
        active = 0
        max_active = 0
        attempts: dict[str, int] = {}

        async def flaky_target(case: EvalCase) -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.01)
                attempts[case.id] = attempts.get(case.id, 0) + 1
                if case.id == "c-1" and attempts[case.id] == 1:
                    raise RuntimeError("Transient 503 error")
                return case.expected_output or "ok"
            finally:
                active -= 1

        ds = EvalDataset(
            name="retry-test",
            cases=[
                EvalCase(id=f"c-{i}", input=f"Question {i}", expected_output=f"Answer {i}")
                for i in range(6)
            ],
        )
        runner = EvalRunner(concurrency=2, max_retries=3)
        res = await runner.run(
            dataset=ds,
            target=CallableTargetAdapter(flaky_target, name="flaky"),
            suite="exact_match",
            persist=False,
        )
        self.assertEqual(res.summary.error_cases, 0)
        self.assertEqual(res.summary.pass_rate, 1.0)
        self.assertEqual(attempts["c-1"], 2)
        self.assertLessEqual(max_active, 2)

    async def test_http_target_adapter_generic_and_openai_modes(self) -> None:
        def mock_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(
                    200,
                    json={
                        "model": "gpt-4o-mini",
                        "choices": [
                            {
                                "message": {
                                    "content": "42",
                                    "tool_calls": [
                                        {
                                            "function": {
                                                "name": "calc",
                                                "arguments": '{"expr": "6*7"}',
                                            }
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "output": "Generic service answer",
                    "prompt_tokens": 50,
                    "completion_tokens": 10,
                    "cost_usd": 0.0005,
                },
            )

        transport = httpx.MockTransport(mock_handler)
        case = EvalCase(id="http-1", input="What is 6*7?", expected_output="42")

        async with httpx.AsyncClient(transport=transport) as client:
            openai_target = HTTPTargetAdapter(
                endpoint_url="https://api.example.com/v1",
                mode="openai",
                model="gpt-4o-mini",
                api_key="test-key",
                client=client,
            )
            oa_resp = await openai_target.invoke(case)
            self.assertEqual(oa_resp.output, "42")
            self.assertEqual(len(oa_resp.tool_calls), 1)
            self.assertEqual(oa_resp.tool_calls[0].name, "calc")
            self.assertEqual(oa_resp.tool_calls[0].arguments["expr"], "6*7")
            self.assertGreater(oa_resp.cost_usd, 0.0)

            generic_target = HTTPTargetAdapter(
                endpoint_url="https://service.internal/v1/infer",
                mode="generic",
                client=client,
            )
            gen_resp = await generic_target.invoke(case)
            self.assertEqual(gen_resp.output, "Generic service answer")
            self.assertEqual(gen_resp.cost_usd, 0.0005)


if __name__ == "__main__":
    unittest.main()
