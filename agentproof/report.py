"""Markdown report generation for AgentProof evaluation runs."""

from pathlib import Path

from agentproof.runner import BugBenchmarkSummary, RunSummary
from agentproof.schema import CaseResult


def _escape_cell(text: str) -> str:
    """Escape pipe characters and newlines so Markdown table cells stay intact."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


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
            lines.append(f"| {failure_type} | {count} |")
    return lines


def _render_case_results(case_results: list[CaseResult]) -> list[str]:
    """Render a Markdown table of per-case pass/fail statuses and failure details."""
    lines = [
        "| case_id | status | failure_types | details |",
        "| --- | --- | --- | --- |",
    ]
    for case_result in case_results:
        status = "PASS" if case_result.passed else "FAIL"
        failed = [result for result in case_result.results if not result.passed]
        if not failed:
            lines.append(f"| {case_result.case_id} | {status} | none | - |")
            continue
        failure_types = ", ".join(
            result.failure_type or result.scorer for result in failed
        )
        details = "; ".join(
            _escape_cell(f"{result.scorer}: {result.detail}") for result in failed
        )
        lines.append(
            f"| {case_result.case_id} | {status} | {failure_types} | {details} |"
        )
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
            f"| {det.bug} | {det.expected_failure_type} | {caught_label} | "
            f"{det.flagged_cases}/{det.total_cases} |"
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
    lines = [
        "# AgentProof Evaluation Report",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| Dataset | `{cases_path}` |",
        f"| Bug mode | `{mode}` |",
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
            f"Not run in `{mode}` mode. Re-run with `--bugs all` to populate this table.",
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
    lines = [
        "# AgentProof Evaluation Report",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| Dataset | `{cases_path}` |",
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

    return "\n".join(lines) + "\n"


def write_report(content: str, path: Path) -> None:
    """Write a rendered Markdown report to ``path``, creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
