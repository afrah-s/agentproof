"""Typer CLI for running AgentProof evaluation suites."""

from pathlib import Path
from typing import Annotated

import typer

from agentproof.report import (
    render_benchmark_report,
    render_run_report,
    write_report,
)
from agentproof.runner import (
    BUG_TO_FAILURE_TYPE,
    BugBenchmarkSummary,
    RunSummary,
    load_cases,
    run_bug_benchmark,
    run_suite,
)

app = typer.Typer(
    help="Framework-agnostic trajectory evaluation toolkit for tool-using AI agents.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """AgentProof CLI."""


def _parse_bugs(bugs: str) -> set[str] | None:
    """Parse ``--bugs`` into a validated bug set, or ``None`` for ``all`` mode."""
    raw = bugs.strip().lower()
    if raw == "none" or not raw:
        return set()
    if raw == "all":
        return None
    valid_keys = tuple(BUG_TO_FAILURE_TYPE)
    keys = {part.strip() for part in raw.split(",") if part.strip()}
    unknown = sorted(keys - set(valid_keys))
    if unknown:
        valid = ", ".join(valid_keys)
        raise typer.BadParameter(
            f"Unknown bug key(s): {', '.join(unknown)}. Valid keys: none, all, {valid}."
        )
    return keys


def _format_summary(summary: RunSummary, report_false_positives: bool) -> str:
    """Format a concise summary of pass rate, optional false positives, and failures."""
    lines = [
        f"Cases: {summary.passed_cases}/{summary.total_cases} passed "
        f"({summary.pass_rate * 100:.1f}%)"
    ]
    if report_false_positives:
        false_positives = summary.total_cases - summary.passed_cases
        lines.append(f"False positives: {false_positives}/{summary.total_cases}")
    lines.append("Failures by type:")
    if not summary.failure_counts:
        lines.append("  none")
    else:
        for failure_type, count in summary.failure_counts.items():
            lines.append(f"  - {failure_type}: {count}")
    return "\n".join(lines)


def _format_bug_benchmark(benchmark: BugBenchmarkSummary) -> str:
    """Format the baseline false-positive check and injected-bug detection table."""
    lines = [
        f"False positives (--bugs none): "
        f"{benchmark.false_positives}/{benchmark.baseline.total_cases}",
        "",
        "| bug | expected failure_type | caught? | cases flagged |",
        "| --- | --- | --- | --- |",
    ]
    for det in benchmark.detections:
        caught_label = "yes" if det.caught else "no"
        lines.append(
            f"| {det.bug} | {det.expected_failure_type} | {caught_label} | "
            f"{det.flagged_cases}/{det.total_cases} |"
        )
    lines.extend(
        [
            "",
            f"Caught {benchmark.caught_count} of {benchmark.total_bugs} injected failures",
        ]
    )
    return "\n".join(lines)


@app.command()
def run(
    cases: Annotated[
        Path,
        typer.Option("--cases", help="Path to the JSONL evaluation dataset."),
    ] = Path("data/cases.jsonl"),
    bugs: Annotated[
        str,
        typer.Option(
            "--bugs",
            help="Bug mode: 'none', 'all', or comma-separated bug keys.",
        ),
    ] = "none",
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional path to write the run summary."),
    ] = None,
) -> None:
    """Run the helpdesk agent on the dataset and report trajectory scorer results."""
    bug_set = _parse_bugs(bugs)
    try:
        loaded_cases = load_cases(cases)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if bug_set is None:
        benchmark = run_bug_benchmark(loaded_cases)
        output_text = _format_bug_benchmark(benchmark)
        if out is not None:
            write_report(
                render_benchmark_report(benchmark, cases_path=cases.as_posix()),
                out,
            )
    else:
        summary = run_suite(loaded_cases, bugs=bug_set)
        output_text = _format_summary(
            summary, report_false_positives=(len(bug_set) == 0)
        )
        if out is not None:
            mode = "none" if len(bug_set) == 0 else ",".join(sorted(bug_set))
            write_report(
                render_run_report(summary, mode=mode, cases_path=cases.as_posix()),
                out,
            )

    typer.echo(output_text)
