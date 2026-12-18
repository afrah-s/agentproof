"""Markdown report generation for AgentProof evaluation runs."""

from pathlib import Path

from agentproof.runner import BugBenchmarkSummary, RunSummary
from agentproof.schema import CaseResult


def _escape_cell(text: str) -> str:
    """Escape backslashes, pipes, and newlines so Markdown table cells stay intact."""
    return (
        text.replace("\r\n", " ")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .strip()
    )


def _render_failure_counts(failure_counts: dict[str, int]) -> list[str]:
    """Render a Markdown table of failure counts grouped by failure type."""
    lines = [
        "| failure_type | count |",
        "| --- | --- |",
    ]
    if not failure_counts:
        lines.append("| none | 0 |")
    else:
        for failure_type, count in failure_counts.items():
            lines.append(f"| {_escape_cell(failure_type)} | {count} |")
    return lines


def _render_case_results(case_results: list[CaseResult]) -> list[str]:
    """Render a Markdown table of per-case pass/fail statuses and failure details."""
    lines = [
        "| case_id | status | failure_types | details |",
        "| --- | --- | --- | --- |",
    ]
    for case_result in case_results:
        safe_id = _escape_cell(case_result.case_id)
        status = "PASS" if case_result.passed else "FAIL"
        failed = [result for result in case_result.results if not result.passed]
        if not failed:
            lines.append(f"| {safe_id} | {status} | none | - |")
            continue
        failure_types = _escape_cell(
            ", ".join(result.failure_type or result.scorer for result in failed)
        )
        details = _escape_cell(
            "; ".join(f"{result.scorer}: {result.detail}" for result in failed)
        )
        lines.append(f"| {safe_id} | {status} | {failure_types} | {details} |")
    return lines


def _render_detection_table(benchmark: BugBenchmarkSummary) -> list[str]:
    """Render the injected-bug detection Markdown table and headline summary."""
    lines = [
        "| bug | expected failure_type | caught? | cases flagged |",
        "| --- | --- | --- | --- |",
    ]
    for det in benchmark.detections:
        caught_label = "yes" if det.caught else "no"
        lines.append(
            f"| {_escape_cell(det.bug)} | {_escape_cell(det.expected_failure_type)} | "
            f"{caught_label} | {det.flagged_cases}/{det.total_cases} |"
        )
    lines.extend(
        [
            "",
            f"**Caught {benchmark.caught_count} of {benchmark.total_bugs} injected failures**",
        ]
    )
    return lines


def render_run_report(
    summary: RunSummary,
    *,
    mode: str = "none",
    cases_path: str = "data/cases.jsonl",
) -> str:
    """Render a Markdown report for a single evaluation run."""
    failed_cases = summary.total_cases - summary.passed_cases
    safe_cases_path = _escape_cell(cases_path)
    safe_mode = _escape_cell(mode)
    lines = [
        "# AgentProof Evaluation Report",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| Dataset | `{safe_cases_path}` |",
        f"| Bug mode | `{safe_mode}` |",
        f"| Total cases | {summary.total_cases} |",
        f"| Passed | {summary.passed_cases} |",
        f"| Failed | {failed_cases} |",
        f"| Pass rate | {summary.pass_rate * 100:.1f}% |",
    ]
    if mode == "none":
        lines.append(f"| False positives | {failed_cases}/{summary.total_cases} |")

    lines.extend(["", "## Per-Case Results", ""])
    lines.extend(_render_case_results(summary.case_results))

    lines.extend(["", "## Failure Counts by Type", ""])
    lines.extend(_render_failure_counts(summary.failure_counts))

    lines.extend(
        [
            "",
            "## Injected-Bug Detection",
            "",
            f"Not run in `{safe_mode}` mode. Re-run with `--bugs all` to populate this table.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_benchmark_report(
    benchmark: BugBenchmarkSummary,
    *,
    cases_path: str = "data/cases.jsonl",
) -> str:
    """Render a Markdown report covering the clean baseline and all injected bugs."""
    baseline = benchmark.baseline
    safe_cases_path = _escape_cell(cases_path)
    lines = [
        "# AgentProof Evaluation Report",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| Dataset | `{safe_cases_path}` |",
        "| Bug mode | `all` |",
        f"| Total cases | {baseline.total_cases} |",
        f"| Baseline passed | {baseline.passed_cases}/{baseline.total_cases} ({baseline.pass_rate * 100:.1f}%) |",
        f"| False positives (`--bugs none`) | {benchmark.false_positives}/{baseline.total_cases} |",
        f"| Injected failures caught | {benchmark.caught_count}/{benchmark.total_bugs} |",
        "",
        "## Injected-Bug Detection",
        "",
    ]
    lines.extend(_render_detection_table(benchmark))

    lines.extend(["", "## Failure Counts by Type (Baseline)", ""])
    lines.extend(_render_failure_counts(baseline.failure_counts))

    lines.extend(["", "## Per-Case Results (Baseline)", ""])
    lines.extend(_render_case_results(baseline.case_results))

    lines.extend(["", "## Injected-Bug Runs", ""])
    for det in benchmark.detections:
        run = det.summary
        lines.extend(
            [
                f"### Bug: `{_escape_cell(det.bug)}`",
                "",
                f"Passed: {run.passed_cases}/{run.total_cases} ({run.pass_rate * 100:.1f}%)",
                "",
                "#### Failure Counts by Type",
                "",
            ]
        )
        lines.extend(_render_failure_counts(run.failure_counts))
        lines.extend(["", "#### Per-Case Results", ""])
        lines.extend(_render_case_results(run.case_results))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_report(content: str, path: Path) -> None:
    """Write a rendered Markdown report to ``path``, creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
