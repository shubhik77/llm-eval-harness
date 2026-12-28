"""Tests for Jinja2 Markdown and HTML report rendering."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from llm_eval.datasets.loader import load_dataset
from llm_eval.gating.gate import RegressionGate, load_gate_policy
from llm_eval.reporting.generator import ReportGenerator
from llm_eval.runner.engine import EvalRunner
from llm_eval.runner.targets import SimulatedModelTarget

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
POLICY_PATH = PROJECT_ROOT / "configs" / "gate_policy.yaml"


class TestReporting(unittest.IsolatedAsyncioTestCase):
    async def test_markdown_and_html_report_generation(self) -> None:
        ds = load_dataset(DATASETS_DIR / "agent_tools_golden.yaml")
        runner = EvalRunner(concurrency=6)
        base = await runner.run(ds, SimulatedModelTarget("baseline-v1"), suite="agent", persist=False)
        cand = await runner.run(ds, SimulatedModelTarget("regressed-v3"), suite="agent", persist=False)
        verdict = RegressionGate(load_gate_policy(POLICY_PATH)).evaluate(cand, baseline=base)

        gen = ReportGenerator()
        md = gen.render_markdown(cand, verdict=verdict)
        self.assertIn("# LLM Evaluation Report", md)
        self.assertIn("FAIL", md)
        self.assertIn("tool_trajectory", md)
        self.assertIn("Statistical Comparison", md)

        html = gen.render_html(cand, verdict=verdict)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("GATE FAIL", html)
        self.assertIn("tool_trajectory", html)
        self.assertIn("Failure Breakdown", html)

        with tempfile.TemporaryDirectory() as tmpdir:
            md_path = gen.write_report(cand, Path(tmpdir) / "report.md", fmt="markdown", verdict=verdict)
            html_path = gen.write_report(cand, Path(tmpdir) / "report.html", fmt="html", verdict=verdict)
            self.assertTrue(md_path.exists() and md_path.stat().st_size > 200)
            self.assertTrue(html_path.exists() and html_path.stat().st_size > 500)


if __name__ == "__main__":
    unittest.main()
