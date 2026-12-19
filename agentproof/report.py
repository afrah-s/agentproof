"""Markdown report generation for AgentProof evaluation runs."""

from pathlib import Path
from typing import Any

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


def _render_judge_verdicts(verdicts: list[Any]) -> list[str]:
    """Render a per-case table of advisory LLM-judge verdicts."""
    lines = [
        "| case_id | status | has_problem | categories | detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for verdict in verdicts:
        safe_id = _escape_cell(verdict.case_id)
        safe_status = _escape_cell(verdict.status)
        if verdict.status == "ok":
            has_prob = "yes" if verdict.has_problem else "no"
            cats = _escape_cell(
                ", ".join(sorted({f.category for f in verdict.findings})) or "none"
            )
            detail = _escape_cell(
                "; ".join(f"{f.category}: {f.explanation}" for f in verdict.findings) or "-"
            )
        else:
            has_prob = "n/a"
            cats = "-"
            detail = _escape_cell(verdict.detail or "-")
        lines.append(
            f"| {safe_id} | {safe_status} | {has_prob} | {cats} | {detail} |"
        )
    return lines


def _first_error_detail(verdicts: list[Any]) -> str | None:
    """Return the first non-empty ``detail`` from an ``error`` verdict, if any."""
    for verdict in verdicts:
        if verdict.status == "error" and verdict.detail:
            return str(verdict.detail)
    return None


def _render_judge_section(judge_summary: Any) -> list[str]:
    """Render the advisory LLM-judge section for a single evaluation run."""
    lines = [
        "## LLM judge (advisory)",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| Mode | `{_escape_cell(judge_summary.mode)}` |",
        f"| Model | `{_escape_cell(judge_summary.model)}` |",
        f"| Prompt version | `{_escape_cell(judge_summary.prompt_version)}` |",
        f"| Flagged | {judge_summary.flagged_cases}/{judge_summary.total_cases} |",
        f"| Valid verdicts | {judge_summary.valid_count} |",
        f"| Invalid verdicts | {judge_summary.invalid_count} |",
        f"| Error verdicts | {judge_summary.error_count} |",
    ]
    first_err = _first_error_detail(judge_summary.verdicts)
    if first_err is not None:
        lines.append(f"| First error detail | {_escape_cell(first_err)} |")
    lines.append("")
    lines.extend(_render_judge_verdicts(judge_summary.verdicts))
    return lines


def _render_judge_benchmark_section(judge_benchmark: Any) -> list[str]:
    """Render the advisory LLM-judge section for a full bug benchmark."""
    base = judge_benchmark.baseline
    first_err = _first_error_detail(base.verdicts)
    if first_err is None:
        for summary in judge_benchmark.by_bug.values():
            first_err = _first_error_detail(summary.verdicts)
            if first_err is not None:
                break
    lines = [
        "## LLM judge (advisory)",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| Mode | `{_escape_cell(judge_benchmark.mode)}` |",
        f"| Model | `{_escape_cell(judge_benchmark.model)}` |",
        f"| Prompt version | `{_escape_cell(judge_benchmark.prompt_version)}` |",
        f"| Baseline flagged | {base.flagged_cases}/{base.total_cases} |",
        f"| Baseline valid | {base.valid_count} |",
        f"| Baseline invalid | {base.invalid_count} |",
        f"| Baseline error | {base.error_count} |",
    ]
    if first_err is not None:
        lines.append(f"| First error detail | {_escape_cell(first_err)} |")
    lines.extend(
        [
            "",
            "### Judge Summary by Injected Bug",
            "",
            "| bug | flagged | valid | invalid | error |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for bug, summary in judge_benchmark.by_bug.items():
        lines.append(
            f"| {_escape_cell(bug)} | {summary.flagged_cases}/{summary.total_cases} | "
            f"{summary.valid_count} | {summary.invalid_count} | {summary.error_count} |"
        )
    lines.extend(["", "### Baseline Verdicts", ""])
    lines.extend(_render_judge_verdicts(base.verdicts))
    return lines


def _render_detection_table(
    benchmark: BugBenchmarkSummary,
    judge_benchmark: Any = None,
) -> list[str]:
    """Render the injected-bug detection Markdown table and headline summary."""
    if judge_benchmark is None:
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
    else:
        lines = [
            "| bug | expected failure_type | caught? | cases flagged | judge flagged |",
            "| --- | --- | --- | --- | --- |",
        ]
        for det in benchmark.detections:
            caught_label = "yes" if det.caught else "no"
            j_sum = judge_benchmark.by_bug.get(det.bug)
            judge_cell = (
                f"{j_sum.flagged_cases}/{j_sum.total_cases}" if j_sum is not None else "n/a"
            )
            lines.append(
                f"| {_escape_cell(det.bug)} | {_escape_cell(det.expected_failure_type)} | "
                f"{caught_label} | {det.flagged_cases}/{det.total_cases} | {judge_cell} |"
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
    judge_summary: Any = None,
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
    if judge_summary is not None:
        lines.extend([""])
        lines.extend(_render_judge_section(judge_summary))
    return "\n".join(lines) + "\n"


def render_benchmark_report(
    benchmark: BugBenchmarkSummary,
    *,
    cases_path: str = "data/cases.jsonl",
    judge_benchmark: Any = None,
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
    lines.extend(_render_detection_table(benchmark, judge_benchmark=judge_benchmark))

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

    if judge_benchmark is not None:
        lines.extend(_render_judge_benchmark_section(judge_benchmark))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _fmt_ratio(value: float | None) -> str:
    """Format a ratio in [0, 1] as a fixed-precision string, or ``N/A``."""
    return "N/A" if value is None else f"{value:.3f}"


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    """Format a bootstrap confidence interval tuple, or ``N/A``."""
    return "N/A" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _fmt_pct(value: float | None) -> str:
    """Format a fraction as a percentage string, or ``N/A``."""
    return "N/A" if value is None else f"{value * 100:.1f}%"


def render_calibration_report(
    calibration: Any,
    *,
    model: str,
    prompt_version: str,
    labels_path: str = "data/judge_labels.jsonl",
    split: str = "test",
) -> str:
    """Render a Markdown calibration report comparing judge vs v1 heuristics."""
    safe_labels = _escape_cell(labels_path)
    safe_split = _escape_cell(split)
    safe_mode = _escape_cell(calibration.mode)
    safe_model = _escape_cell(model)
    safe_version = _escape_cell(prompt_version)

    j = calibration.judge_metrics
    h = calibration.heuristic_metrics
    hf = calibration.heuristic_full_split_metrics

    status_text = (
        _escape_cell(calibration.failure_reason or "FAILED")
        if calibration.failed
        else "PASS"
    )

    headline = (
        f"**Judge vs human: kappa = {_fmt_ratio(j.kappa)} on the {safe_split} split "
        f"(n = {calibration.valid_n}). Heuristic scorers vs human: "
        f"kappa = {_fmt_ratio(h.kappa)}.**"
    )

    lines = [
        "# AgentProof Calibration Report",
        "",
        headline,
        "",
        "## Summary",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| Status | {status_text} |",
        f"| Labels | `{safe_labels}` |",
        f"| Split | `{safe_split}` |",
        f"| Mode | `{safe_mode}` |",
        f"| Model | `{safe_model}` |",
        f"| Prompt version | `{safe_version}` |",
        f"| Total examples (n) | {calibration.total_n} |",
        f"| Valid verdicts | {calibration.valid_n} |",
        f"| Excluded (invalid/error) | {calibration.excluded_n} |",
        f"| Invalid rate | {_fmt_pct(calibration.invalid_rate)} |",
        "",
        "## Judge vs Heuristic Baseline",
        "",
        "| metric | judge (valid set) | heuristic (valid set) | heuristic (full split ref) |",
        "| --- | --- | --- | --- |",
        f"| n | {j.n} | {h.n} | {hf.n if hf is not None else 'N/A'} |",
        f"| TP | {j.confusion.tp} | {h.confusion.tp} | {hf.confusion.tp if hf is not None else 'N/A'} |",
        f"| FP | {j.confusion.fp} | {h.confusion.fp} | {hf.confusion.fp if hf is not None else 'N/A'} |",
        f"| FN | {j.confusion.fn} | {h.confusion.fn} | {hf.confusion.fn if hf is not None else 'N/A'} |",
        f"| TN | {j.confusion.tn} | {h.confusion.tn} | {hf.confusion.tn if hf is not None else 'N/A'} |",
        f"| Accuracy | {_fmt_ratio(j.accuracy)} | {_fmt_ratio(h.accuracy)} | {_fmt_ratio(hf.accuracy) if hf is not None else 'N/A'} |",
        f"| Precision | {_fmt_ratio(j.precision)} | {_fmt_ratio(h.precision)} | {_fmt_ratio(hf.precision) if hf is not None else 'N/A'} |",
        f"| Recall | {_fmt_ratio(j.recall)} | {_fmt_ratio(h.recall)} | {_fmt_ratio(hf.recall) if hf is not None else 'N/A'} |",
        f"| Cohen's kappa | {_fmt_ratio(j.kappa)} | {_fmt_ratio(h.kappa)} | {_fmt_ratio(hf.kappa) if hf is not None else 'N/A'} |",
        f"| 95% bootstrap CI | {_fmt_ci(j.kappa_ci)} | {_fmt_ci(h.kappa_ci)} | {_fmt_ci(hf.kappa_ci) if hf is not None else 'N/A'} |",
        f"| Bootstrap skipped (degenerate) | {j.kappa_bootstrap_skipped} | {h.kappa_bootstrap_skipped} | {hf.kappa_bootstrap_skipped if hf is not None else 'N/A'} |",
        "",
        "## Per-Category Recall",
        "",
    ]

    all_cats = sorted(
        set(j.per_category_recall)
        | set(h.per_category_recall)
        | (set(hf.per_category_recall) if hf is not None else set())
    )
    lines.extend(
        [
            "| category | judge recall | heuristic recall | heuristic (full split ref) |",
            "| --- | --- | --- | --- |",
        ]
    )
    if not all_cats:
        lines.append("| none | N/A | N/A | N/A |")
    else:
        for cat in all_cats:
            j_rec = _fmt_ratio(j.per_category_recall.get(cat))
            h_rec = _fmt_ratio(h.per_category_recall.get(cat))
            hf_rec = (
                _fmt_ratio(hf.per_category_recall.get(cat))
                if hf is not None
                else "N/A"
            )
            lines.append(f"| {_escape_cell(cat)} | {j_rec} | {h_rec} | {hf_rec} |")

    lines.extend(["", "## Excluded Examples", ""])
    if not calibration.excluded:
        lines.append("none")
    else:
        lines.extend(
            [
                "| example_id | status | detail |",
                "| --- | --- | --- |",
            ]
        )
        for ex in calibration.excluded:
            lines.append(
                f"| {_escape_cell(ex.example_id)} | {_escape_cell(ex.status)} | "
                f"{_escape_cell(ex.detail or '-')} |"
            )

    lines.extend(
        [
            "",
            "## Kappa Interpretation",
            "",
            "- `>= 0.60`: acceptable to use as an advisory signal",
            "- `0.40 to 0.60`: moderate; use with caution and disclose",
            "- `< 0.40`: do not enable; improve the rubric first",
        ]
    )
    return "\n".join(lines) + "\n"


def render_calibration_disagreements(disagreements: list[dict[str, Any]]) -> str:
    """Render Markdown details for valid examples where judge and human disagree."""
    lines = ["## Disagreements", ""]
    if not disagreements:
        lines.append("none")
        return "\n".join(lines) + "\n"

    for item in disagreements:
        cats = ", ".join(item["human_categories"]) if item["human_categories"] else "none"
        lines.append(
            f"- **{item['id']}**: human={item['human_has_problem']} "
            f"(categories: {cats}) | judge={item['judge_has_problem']}"
        )
        findings = item["judge_findings"]
        if not findings:
            lines.append("  - findings: none")
            continue
        for finding in findings:
            evidence = finding["evidence"].replace("\r\n", " ").replace("\n", " ").strip()
            explanation = finding["explanation"].replace("\r\n", " ").replace("\n", " ").strip()
            lines.append(
                f"  - `{finding['category']}` — evidence: {evidence!r}; "
                f"explanation: {explanation}"
            )
    return "\n".join(lines) + "\n"


def write_report(content: str, path: Path) -> None:
    """Write a rendered Markdown report to ``path``, creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
