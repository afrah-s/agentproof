"""Typer CLI for running AgentProof evaluation suites."""

from pathlib import Path
from typing import Annotated

import typer

from agentproof.runner import RunSummary, load_cases, run_suite

KNOWN_BUGS: tuple[str, ...] = (
    "wrong_tool",
    "bad_args",
    "infinite_loop",
    "ignore_error",
    "hallucinate",
)

app = typer.Typer(
    help="Framework-agnostic trajectory evaluation toolkit for tool-using AI agents.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """AgentProof CLI."""


def _parse_bugs(bugs: str) -> set[str]:
    """Parse the ``--bugs`` option value into a validated set of bug keys."""
    raw = bugs.strip().lower()
    if raw == "none" or not raw:
        return set()
    if raw == "all":
        raise typer.BadParameter(
            "The '--bugs all' detection table is not yet implemented (scheduled for build step 3)."
        )
    keys = {part.strip() for part in raw.split(",") if part.strip()}
    unknown = sorted(keys - set(KNOWN_BUGS))
    if unknown:
        valid = ", ".join(KNOWN_BUGS)
        raise typer.BadParameter(
            f"Unknown bug key(s): {', '.join(unknown)}. Valid keys: none, all, {valid}."
        )
    return keys


def _format_summary(summary: RunSummary) -> str:
    """Format a concise human-readable summary of pass rate and failure counts."""
    lines = [
        f"Cases: {summary.passed_cases}/{summary.total_cases} passed "
        f"({summary.pass_rate * 100:.1f}%)",
        "Failures by type:",
    ]
    if not summary.failure_counts:
        lines.append("  none")
    else:
        for failure_type, count in summary.failure_counts.items():
            lines.append(f"  - {failure_type}: {count}")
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

    summary = run_suite(loaded_cases, bugs=bug_set)
    output_text = _format_summary(summary)
    typer.echo(output_text)

    if out is not None:
        out.write_text(output_text + "\n", encoding="utf-8")
