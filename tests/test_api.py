"""Tests for the FastAPI evaluation tracking server endpoints."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from llm_eval.api.app import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
POLICY_PATH = PROJECT_ROOT / "configs" / "gate_policy.yaml"


class TestFastAPITrackingService(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = Path(self._tmp.name) / "api_runs.db"
        self.app = create_app(db_path=db_path)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_healthz(self) -> None:
        resp = self.client.get("/healthz")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["stored_runs"], 0)

    def test_runs_compare_and_gate_lifecycle(self) -> None:
        rag_ds = str(DATASETS_DIR / "rag_qa_golden.yaml")

        # Trigger baseline run
        r_base = self.client.post(
            "/v1/runs",
            json={
                "dataset_path": rag_ds,
                "target": "simulated:baseline-v1",
                "suite": "rag",
                "run_id": "api-base",
            },
        )
        self.assertEqual(r_base.status_code, 201, r_base.text)
        base_data = r_base.json()
        self.assertEqual(base_data["run_id"], "api-base")
        self.assertEqual(base_data["summary"]["total_cases"], 12)

        # Trigger improved candidate run
        r_v2 = self.client.post(
            "/v1/runs",
            json={
                "dataset_path": rag_ds,
                "target": "simulated:improved-v2",
                "suite": "rag",
                "run_id": "api-v2",
            },
        )
        self.assertEqual(r_v2.status_code, 201, r_v2.text)

        # Trigger regressed candidate run
        r_v3 = self.client.post(
            "/v1/runs",
            json={
                "dataset_path": rag_ds,
                "target": "simulated:regressed-v3",
                "suite": "rag",
                "run_id": "api-v3",
            },
        )
        self.assertEqual(r_v3.status_code, 201, r_v3.text)

        # List runs
        r_list = self.client.get("/v1/runs")
        self.assertEqual(r_list.status_code, 200)
        self.assertEqual(len(r_list.json()), 3)

        # Get specific run
        r_get = self.client.get("/v1/runs/api-v2")
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json()["target_name"], "simulated:improved-v2")

        # Missing run -> 404
        self.assertEqual(self.client.get("/v1/runs/does-not-exist").status_code, 404)

        # Compare baseline vs regressed
        r_cmp = self.client.post(
            "/v1/runs/compare",
            json={"baseline_run_id": "api-base", "candidate_run_id": "api-v3"},
        )
        self.assertEqual(r_cmp.status_code, 200, r_cmp.text)
        cmp_data = r_cmp.json()
        self.assertTrue(cmp_data["dataset_fingerprint_match"])
        self.assertIn("faithfulness", cmp_data["metrics"])
        self.assertLess(cmp_data["metrics"]["faithfulness"]["delta"], 0.0)

        # Gate PASS for improved v2
        r_gate_pass = self.client.post(
            "/v1/gates/evaluate",
            json={
                "baseline_run_id": "api-base",
                "candidate_run_id": "api-v2",
                "policy_path": str(POLICY_PATH),
            },
        )
        self.assertEqual(r_gate_pass.status_code, 200, r_gate_pass.text)
        self.assertEqual(r_gate_pass.json()["status"], "PASS")
        self.assertEqual(r_gate_pass.json()["exit_code"], 0)

        # Gate FAIL for regressed v3
        r_gate_fail = self.client.post(
            "/v1/gates/evaluate",
            json={
                "baseline_run_id": "api-base",
                "candidate_run_id": "api-v3",
                "policy_path": str(POLICY_PATH),
            },
        )
        self.assertEqual(r_gate_fail.status_code, 200, r_gate_fail.text)
        self.assertEqual(r_gate_fail.json()["status"], "FAIL")
        self.assertEqual(r_gate_fail.json()["exit_code"], 1)
        self.assertGreater(len(r_gate_fail.json()["violations"]), 0)


if __name__ == "__main__":
    unittest.main()
