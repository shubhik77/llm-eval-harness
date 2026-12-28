"""Typer + Rich CLI for llm-eval-harness (`llmeval`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from llm_eval.datasets.loader import load_dataset
from llm_eval.datasets.perturbation import AdversarialPerturber, PerturbationConfig
from llm_eval.datasets.schemas import GateStatus
from llm_eval.evaluators.base import default_registry
from llm_eval.gating.gate import RegressionGate, load_gate_policy
from llm_eval.reporting.generator import ReportGenerator
from llm_eval.runner.engine import EvalRunner
from llm_eval.runner.stats import StatisticalComparator
from llm_eval.runner.storage import EvalRunStore
from llm_eval.runner.targets import resolve_target

app = typer.Typer(
    name="llmeval",
    help="Automated LLM, RAG & Agent Evaluation Harness with CI/CD Regression Gating.",
    no_args_is_help=True,
)
console = Console()


def _parse_csv(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or None


@app.command()
def run(
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Path to YAML/JSONL golden dataset."),
    target: str = typer.Option(
        "simulated:baseline-v1",
        "--target",
        "-t",
        help="Target spec: simulated:baseline-v1|improved-v2|regressed-v3, openai:<model>, or http(s)://url.",
    ),
    suite: str = typer.Option(
        "all",
        "--suite",
        "-s",
        help="Evaluator suite (rag, agent, json, all) or comma-separated evaluator names.",
    ),
    tags: Optional[str] = typer.Option(
        None,
        "--tags",
        help="Comma-separated tag filter (e.g., rag,safety).",
    ),
    concurrency: int = typer.Option(8, "--concurrency", "-c", min=1, max=64),
    db_path: Path = typer.Option(Path(".llmeval/runs.db"), "--db", help="SQLite run store path."),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Optional explicit run ID."),
    perturb: bool = typer.Option(
        False,
        "--perturb",
        help="Augment dataset with adversarial perturbations before evaluation.",
    ),
    output_json: Optional[Path] = typer.Option(
        None,
        "--output-json",
        help="Optional path to write full EvalRunResult JSON.",
    ),
) -> None:
    """Execute an evaluation suite against a target and persist results to SQLite."""
    tag_list = _parse_csv(tags)
    ds = load_dataset(dataset, tags=tag_list)
    if perturb:
        ds = AdversarialPerturber(PerturbationConfig(include_originals=True)).perturb_dataset(ds)

    adapter = resolve_target(target)
    store = EvalRunStore(db_path=db_path)
    runner = EvalRunner(registry=default_registry, store=store, concurrency=concurrency)

    result = asyncio.run(
        runner.run(
            dataset=ds,
            target=adapter,
            suite=suite,
            run_id=run_id,
            tags_filter=tag_list,
        )
    )

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    console.print(
        Panel.fit(
            f"[bold cyan]Run ID:[/bold cyan] {result.run_id}\n"
            f"[bold]Target:[/bold] {result.target_name}  |  [bold]Dataset:[/bold] {result.dataset_name} "
            f"(v{result.dataset_version}, {result.dataset_fingerprint[:12]})\n"
            f"[bold]Pass Rate:[/bold] {result.summary.pass_rate * 100:.1f}% "
            f"({result.summary.passed_cases}/{result.summary.total_cases})  |  "
            f"[bold]p95 Latency:[/bold] {result.summary.p95_latency_ms:.1f} ms  |  "
            f"[bold]Total Cost:[/bold] ${result.summary.total_cost_usd:.5f}",
            title="Evaluation Complete",
            border_style="cyan",
        )
    )

    table = Table(title="Metric Summary")
    table.add_column("Metric", style="bold", no_wrap=True)
    table.add_column("Mean Score", justify="right")
    table.add_column("Pass Rate", justify="right")
    for metric, mean_val in result.summary.metric_means.items():
        pr = result.summary.metric_pass_rates.get(metric, 0.0) * 100.0
        table.add_row(metric, f"{mean_val:.4f}", f"{pr:.1f}%")
    console.print(table)


@app.command()
def compare(
    baseline: str = typer.Option(..., "--baseline", "-b", help="Baseline run ID."),
    candidate: str = typer.Option(..., "--candidate", "-c", help="Candidate run ID."),
    alpha: float = typer.Option(0.05, "--alpha", help="Significance level alpha."),
    db_path: Path = typer.Option(Path(".llmeval/runs.db"), "--db", help="SQLite run store path."),
) -> None:
    """Statistically compare a candidate run against a baseline run."""
    store = EvalRunStore(db_path=db_path)
    base_run = store.get_run(baseline)
    cand_run = store.get_run(candidate)
    if base_run is None:
        console.print(f"[red]Baseline run '{baseline}' not found in {db_path}.[/red]")
        raise typer.Exit(code=2)
    if cand_run is None:
        console.print(f"[red]Candidate run '{candidate}' not found in {db_path}.[/red]")
        raise typer.Exit(code=2)

    comp = StatisticalComparator(alpha=alpha).compare(base_run, cand_run)

    table = Table(title=f"Comparison: {base_run.target_name} -> {cand_run.target_name}")
    table.add_column("Metric", style="bold", no_wrap=True)
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("95% Bootstrap CI", justify="center")
    table.add_column("p-value", justify="right")
    table.add_column("Significant", justify="center")

    for metric, mc in comp.metrics.items():
        delta_style = "green" if mc.delta > 0 else "red" if mc.delta < 0 else "white"
        table.add_row(
            metric,
            f"{mc.baseline_mean:.4f}",
            f"{mc.candidate_mean:.4f}",
            f"[{delta_style}]{mc.delta:+.4f}[/{delta_style}]",
            f"[{mc.ci_95_low:+.4f}, {mc.ci_95_high:+.4f}]",
            f"{mc.p_value:.4f}",
            "[bold yellow]YES[/bold yellow]" if mc.is_significant else "no",
        )
    console.print(table)
    console.print(
        f"Matched cases: {comp.matched_case_count} | "
        f"p95 latency delta: {comp.latency_p95_delta_ms:+.1f} ms | "
        f"Avg cost delta: ${comp.cost_delta_usd:+.6f}"
    )


@app.command()
def gate(
    candidate: str = typer.Option(..., "--candidate", "-c", help="Candidate run ID."),
    policy: Path = typer.Option(
        Path("configs/gate_policy.yaml"),
        "--policy",
        "-p",
        help="Path to YAML gate policy.",
    ),
    baseline: Optional[str] = typer.Option(None, "--baseline", "-b", help="Optional baseline run ID."),
    db_path: Path = typer.Option(Path(".llmeval/runs.db"), "--db", help="SQLite run store path."),
    report_out: Optional[Path] = typer.Option(
        None,
        "--report-out",
        help="Optional path to emit Markdown or HTML report alongside verdict.",
    ),
    report_format: str = typer.Option("markdown", "--format", "-f", help="markdown or html."),
) -> None:
    """Evaluate a candidate run against CI/CD regression gate policy (exit 0=PASS, 1=FAIL)."""
    store = EvalRunStore(db_path=db_path)
    cand_run = store.get_run(candidate)
    if cand_run is None:
        console.print(f"[red]Candidate run '{candidate}' not found in {db_path}.[/red]")
        raise typer.Exit(code=2)

    base_run = None
    if baseline:
        base_run = store.get_run(baseline)
        if base_run is None:
            console.print(f"[red]Baseline run '{baseline}' not found in {db_path}.[/red]")
            raise typer.Exit(code=2)

    gate_policy = load_gate_policy(policy)
    verdict = RegressionGate(gate_policy).evaluate(candidate=cand_run, baseline=base_run)

    border = "green" if verdict.status == GateStatus.PASS else "red"
    console.print(
        Panel.fit(
            f"[bold]Gate Verdict:[/bold] [{border}]{verdict.status.value}[/{border}]\n"
            f"[bold]Policy:[/bold] {verdict.policy_name}  |  [bold]Checked Rules:[/bold] {verdict.checked_rules}\n"
            f"[bold]Violations:[/bold] {len(verdict.violations)}  |  [bold]Warnings:[/bold] {len(verdict.warnings)}",
            title="CI/CD Regression Gate",
            border_style=border,
        )
    )

    if verdict.violations:
        vtable = Table(title="Policy Violations")
        vtable.add_column("Rule Type")
        vtable.add_column("Metric", style="bold")
        vtable.add_column("Expected")
        vtable.add_column("Actual", style="red")
        vtable.add_column("Message")
        for v in verdict.violations:
            vtable.add_row(v.rule_type, v.metric, v.expected, v.actual, v.message)
        console.print(vtable)

    if report_out is not None:
        fmt = "html" if report_format.lower() == "html" else "markdown"
        ReportGenerator().write_report(cand_run, output_path=report_out, fmt=fmt, verdict=verdict)
        console.print(f"Report written to {report_out}")

    raise typer.Exit(code=verdict.exit_code)


@app.command()
def report(
    run_id: str = typer.Option(..., "--run-id", "-r", help="Evaluation run ID."),
    fmt: str = typer.Option("markdown", "--format", "-f", help="Report format: markdown or html."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output file path (prints to stdout if omitted)."),
    baseline: Optional[str] = typer.Option(None, "--baseline", "-b", help="Optional baseline run ID for comparison table."),
    policy: Optional[Path] = typer.Option(None, "--policy", "-p", help="Optional gate policy to include verdict."),
    db_path: Path = typer.Option(Path(".llmeval/runs.db"), "--db", help="SQLite run store path."),
) -> None:
    """Render a Markdown (GitHub PR) or self-contained HTML report for a run."""
    store = EvalRunStore(db_path=db_path)
    run_result = store.get_run(run_id)
    if run_result is None:
        console.print(f"[red]Run '{run_id}' not found in {db_path}.[/red]")
        raise typer.Exit(code=2)

    base_run = store.get_run(baseline) if baseline else None
    comparison = StatisticalComparator().compare(base_run, run_result) if base_run else None
    verdict = (
        RegressionGate(load_gate_policy(policy)).evaluate(run_result, baseline=base_run)
        if policy
        else None
    )

    normalized_fmt = fmt.strip().lower()
    if normalized_fmt not in {"markdown", "md", "html"}:
        console.print(f"[red]Unsupported format '{fmt}'. Choose 'markdown' or 'html'.[/red]")
        raise typer.Exit(code=2)

    gen = ReportGenerator()
    rendered = (
        gen.render_html(run_result, comparison=comparison, verdict=verdict)
        if normalized_fmt == "html"
        else gen.render_markdown(run_result, comparison=comparison, verdict=verdict)
    )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        console.print(f"[green]Wrote {normalized_fmt} report to {output}[/green]")
    else:
        typer.echo(rendered)


@app.command("list-runs")
def list_runs(
    dataset_name: Optional[str] = typer.Option(None, "--dataset-name"),
    target_name: Optional[str] = typer.Option(None, "--target-name"),
    limit: int = typer.Option(20, "--limit", "-n", min=1, max=200),
    db_path: Path = typer.Option(Path(".llmeval/runs.db"), "--db"),
) -> None:
    """List persisted evaluation runs in SQLite."""
    store = EvalRunStore(db_path=db_path)
    runs = store.list_runs(dataset_name=dataset_name, target_name=target_name, limit=limit)
    table = Table(title=f"Stored Evaluation Runs ({len(runs)})")
    table.add_column("Run ID", style="cyan")
    table.add_column("Dataset")
    table.add_column("Target")
    table.add_column("Suite")
    table.add_column("Pass Rate", justify="right")
    table.add_column("p95 (ms)", justify="right")
    for r in runs:
        table.add_row(
            r.run_id,
            r.dataset_name,
            r.target_name,
            r.suite,
            f"{r.summary.pass_rate * 100:.1f}%",
            f"{r.summary.p95_latency_ms:.1f}",
        )
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8080, "--port"),
    db_path: Path = typer.Option(Path(".llmeval/runs.db"), "--db"),
) -> None:
    """Start the FastAPI evaluation tracking server."""
    import uvicorn

    from llm_eval.api.app import create_app

    api_app = create_app(db_path=db_path)
    uvicorn.run(api_app, host=host, port=port)


if __name__ == "__main__":
    app()
