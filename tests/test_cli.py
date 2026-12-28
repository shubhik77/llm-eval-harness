"""Tests for Typer CLI commands: run, compare, gate, report, list-runs."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from typer.testing import CliRunner

from llm_eval.cli import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
POLICY_PATH = PROJECT_ROOT / "configs" / "gate_policy.yaml"


class TestCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_cli_full_pipeline_run_compare_gate_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(Path(tmpdir) / "cli.db")
            dataset = str(DATASETS_DIR / "structured_extraction_golden.yaml")
            policy = str(POLICY_PATH)
            md_out = Path(tmpdir) / "summary.md"
            html_out = Path(tmpdir) / "summary.html"

            # 1. Baseline run
            res_base = self.runner.invoke(
                app,
                ["run", "--dataset", dataset, "--target", "simulated:baseline-v1", "--suite", "json", "--run-id", "cli-base", "--db", db],
            )
            self.assertEqual(res_base.exit_code, 0, res_base.output)
            self.assertIn("cli-base", res_base.output)

            # 2. Improved candidate run
            res_v2 = self.runner.invoke(
                app,
                ["run", "--dataset", dataset, "--target", "simulated:improved-v2", "--suite", "json", "--run-id", "cli-v2", "--db", db],
            )
            self.assertEqual(res_v2.exit_code, 0, res_v2.output)

            # 3. Regressed candidate run
            res_v3 = self.runner.invoke(
                app,
                ["run", "--dataset", dataset, "--target", "simulated:regressed-v3", "--suite", "json", "--run-id", "cli-v3", "--db", db],
            )
            self.assertEqual(res_v3.exit_code, 0, res_v3.output)

            # 4. Compare
            res_cmp = self.runner.invoke(
                app,
                ["compare", "--baseline", "cli-base", "--candidate", "cli-v2", "--db", db],
            )
            self.assertEqual(res_cmp.exit_code, 0, res_cmp.output)
            self.assertIn("json_schema", res_cmp.output)

            # 5. Gate PASS (exit code 0)
            res_gate_pass = self.runner.invoke(
                app,
                [
                    "gate",
                    "--baseline", "cli-base",
                    "--candidate", "cli-v2",
                    "--policy", policy,
                    "--db", db,
                    "--report-out", str(md_out),
                ],
            )
            self.assertEqual(res_gate_pass.exit_code, 0, res_gate_pass.output)
            self.assertIn("PASS", res_gate_pass.output)
            self.assertTrue(md_out.exists())

            # 6. Gate FAIL (exit code 1)
            res_gate_fail = self.runner.invoke(
                app,
                [
                    "gate",
                    "--baseline", "cli-base",
                    "--candidate", "cli-v3",
                    "--policy", policy,
                    "--db", db,
                ],
            )
            self.assertEqual(res_gate_fail.exit_code, 1, res_gate_fail.output)
            self.assertIn("FAIL", res_gate_fail.output)

            # 7. Report HTML
            res_rep = self.runner.invoke(
                app,
                ["report", "--run-id", "cli-v2", "--format", "html", "--output", str(html_out), "--db", db],
            )
            self.assertEqual(res_rep.exit_code, 0, res_rep.output)
            self.assertTrue(html_out.exists())
            self.assertIn("<!DOCTYPE html>", html_out.read_text(encoding="utf-8"))

            # 8. List runs
            res_list = self.runner.invoke(app, ["list-runs", "--db", db])
            self.assertEqual(res_list.exit_code, 0, res_list.output)
            self.assertIn("cli-v2", res_list.output)


if __name__ == "__main__":
    unittest.main()
