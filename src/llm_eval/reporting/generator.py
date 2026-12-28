"""Jinja2 Markdown and self-contained HTML report generator."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

from jinja2 import Environment, FileSystemLoader, select_autoescape

from llm_eval.datasets.schemas import (
    ComparisonReport,
    EvalRunResult,
    GateVerdict,
)

_TEMPLATES_DIR = Path(__file__).parent / "templates"


class ReportGenerator:
    """Renders GitHub PR Markdown and styled self-contained HTML evaluation reports."""

    def __init__(self, templates_dir: Optional[Path] = None) -> None:
        tpl_dir = templates_dir or _TEMPLATES_DIR
        self._md_env = Environment(
            loader=FileSystemLoader(str(tpl_dir)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._html_env = Environment(
            loader=FileSystemLoader(str(tpl_dir)),
            autoescape=select_autoescape(["html", "xml", "j2"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def render_markdown(
        self,
        run: EvalRunResult,
        comparison: Optional[ComparisonReport] = None,
        verdict: Optional[GateVerdict] = None,
    ) -> str:
        """Render a crisp GitHub Pull Request Markdown summary report."""
        template = self._md_env.get_template("report.md.j2")
        failed_cases = [c for c in run.case_results if not c.passed]
        return template.render(
            run=run,
            comparison=comparison or (verdict.comparison if verdict else None),
            verdict=verdict,
            failed_cases=failed_cases,
        )

    def render_html(
        self,
        run: EvalRunResult,
        comparison: Optional[ComparisonReport] = None,
        verdict: Optional[GateVerdict] = None,
    ) -> str:
        """Render a self-contained styled HTML report with metric tables and failure breakdowns."""
        template = self._html_env.get_template("report.html.j2")
        failed_cases = [c for c in run.case_results if not c.passed]
        return template.render(
            run=run,
            comparison=comparison or (verdict.comparison if verdict else None),
            verdict=verdict,
            failed_cases=failed_cases,
        )

    def write_report(
        self,
        run: EvalRunResult,
        output_path: Union[str, Path],
        fmt: Literal["markdown", "html"] = "markdown",
        comparison: Optional[ComparisonReport] = None,
        verdict: Optional[GateVerdict] = None,
    ) -> Path:
        """Render and write a report to disk."""
        content = (
            self.render_html(run, comparison=comparison, verdict=verdict)
            if fmt == "html"
            else self.render_markdown(run, comparison=comparison, verdict=verdict)
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
        return out
