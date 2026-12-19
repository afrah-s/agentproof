"""Typer CLI for running AgentProof evaluation suites."""

from pathlib import Path
from typing import Annotated, Any

import typer

from agentproof.report import (
    render_benchmark_report,
    render_calibration_disagreements,
    render_calibration_report,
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

JUDGE_MODES: tuple[str, ...] = ("open", "error_honesty", "grounding")
JUDGE_PROVIDERS: tuple[str, ...] = ("gemini", "openai")
CALIBRATE_SPLITS: tuple[str, ...] = ("dev", "test", "all")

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


def _parse_judge_mode(judge: str) -> str | None:
    """Parse ``--judge`` into a validated judge mode string, or ``None`` for ``off``."""
    raw = judge.strip().lower()
    if raw == "off" or not raw:
        return None
    if raw not in JUDGE_MODES:
        valid = ", ".join(JUDGE_MODES)
        raise typer.BadParameter(
            f"Unknown judge mode: '{judge}'. Valid modes: off, {valid}."
        )
    return raw


def _parse_calibrate_mode(mode: str) -> str:
    """Parse ``--mode`` for ``calibrate`` (must be an active judge mode)."""
    raw = mode.strip().lower()
    if raw not in JUDGE_MODES:
        valid = ", ".join(JUDGE_MODES)
        raise typer.BadParameter(
            f"Unknown calibration mode: '{mode}'. Valid modes: {valid}."
        )
    return raw


def _parse_split(split: str) -> str:
    """Parse ``--split`` for ``calibrate`` into ``dev``, ``test``, or ``all``."""
    raw = split.strip().lower()
    if raw not in CALIBRATE_SPLITS:
        valid = ", ".join(CALIBRATE_SPLITS)
        raise typer.BadParameter(
            f"Unknown split: '{split}'. Valid splits: {valid}."
        )
    return raw


def _parse_judge_provider(provider: str | None) -> str | None:
    """Parse ``--judge-provider`` into ``'gemini'``, ``'openai'``, or ``None``."""
    if provider is None:
        return None
    raw = provider.strip().lower()
    if not raw:
        return None
    if raw not in JUDGE_PROVIDERS:
        valid = ", ".join(JUDGE_PROVIDERS)
        raise typer.BadParameter(
            f"Unknown judge provider: '{provider}'. Valid providers: {valid}."
        )
    return raw


def _create_provider_client(provider: str, model: str | None) -> Any:
    """Construct a stdlib REST judge client for ``provider`` (lazy import)."""
    from agentproof.judge.clients import (
        DEFAULT_GEMINI_MODEL,
        DEFAULT_OPENAI_MODEL,
        GeminiClient,
        OpenAIClient,
    )

    if provider == "gemini":
        return GeminiClient(model=model or DEFAULT_GEMINI_MODEL)
    if provider == "openai":
        return OpenAIClient(model=model or DEFAULT_OPENAI_MODEL)
    valid = ", ".join(JUDGE_PROVIDERS)
    raise RuntimeError(
        f"Unknown judge provider '{provider}'. Valid providers: {valid}."
    )


def _resolve_judge_client(provider: str | None, model: str | None) -> Any:
    """Return a provider client when ``provider`` is set, else call ``_build_judge_client``."""
    if provider is not None:
        return _create_provider_client(provider, model)
    return _build_judge_client(model)


def _build_judge_client(model: str | None) -> Any:
    """Fallback hook when ``--judge-provider`` is omitted (also patchable in tests)."""
    target = f" for model '{model}'" if model else ""
    valid = "|".join(JUDGE_PROVIDERS)
    raise RuntimeError(
        f"No live judge provider specified{target}. Pass --judge-provider {valid}."
    )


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


def _format_judge_summary_line(judge_summary: Any) -> str:
    """Format a compact advisory summary line for CLI stdout."""
    line = (
        f"LLM judge (advisory): mode={judge_summary.mode}, "
        f"model={judge_summary.model}, "
        f"prompt_version={judge_summary.prompt_version}, "
        f"flagged={judge_summary.flagged_cases}/{judge_summary.total_cases}, "
        f"invalid={judge_summary.invalid_count}, "
        f"error={judge_summary.error_count}"
    )
    if judge_summary.error_count > 0:
        for verdict in judge_summary.verdicts:
            if verdict.status == "error" and verdict.detail:
                first_err = " ".join(verdict.detail.splitlines()).strip()
                line = f"{line}; first_error={first_err}"
                break
    return line


def _format_bug_benchmark(
    benchmark: BugBenchmarkSummary,
    judge_benchmark: Any = None,
) -> str:
    """Format the baseline false-positive check and injected-bug detection table."""
    lines = [
        f"False positives (--bugs none): "
        f"{benchmark.false_positives}/{benchmark.baseline.total_cases}",
        "",
    ]
    if judge_benchmark is None:
        lines.extend(
            [
                "| bug | expected failure_type | caught? | cases flagged |",
                "| --- | --- | --- | --- |",
            ]
        )
        for det in benchmark.detections:
            caught_label = "yes" if det.caught else "no"
            lines.append(
                f"| {det.bug} | {det.expected_failure_type} | {caught_label} | "
                f"{det.flagged_cases}/{det.total_cases} |"
            )
    else:
        lines.extend(
            [
                "| bug | expected failure_type | caught? | cases flagged | judge flagged |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for det in benchmark.detections:
            caught_label = "yes" if det.caught else "no"
            j_sum = judge_benchmark.by_bug.get(det.bug)
            judge_cell = (
                f"{j_sum.flagged_cases}/{j_sum.total_cases}" if j_sum is not None else "n/a"
            )
            lines.append(
                f"| {det.bug} | {det.expected_failure_type} | {caught_label} | "
                f"{det.flagged_cases}/{det.total_cases} | {judge_cell} |"
            )
    lines.extend(
        [
            "",
            f"Caught {benchmark.caught_count} of {benchmark.total_bugs} injected failures",
        ]
    )
    if judge_benchmark is not None:
        lines.extend(["", _format_judge_summary_line(judge_benchmark.baseline)])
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
    judge: Annotated[
        str,
        typer.Option(
            "--judge",
            help="Advisory LLM judge mode: off, open, error_honesty, or grounding.",
        ),
    ] = "off",
    judge_provider: Annotated[
        str | None,
        typer.Option(
            "--judge-provider",
            help="Live LLM judge provider: gemini or openai.",
        ),
    ] = None,
    judge_model: Annotated[
        str | None,
        typer.Option(
            "--judge-model",
            help="Model identifier for the advisory LLM judge.",
        ),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Disable reading and writing the judge response cache.",
        ),
    ] = False,
) -> None:
    """Run the helpdesk agent on the dataset and report trajectory scorer results."""
    bug_set = _parse_bugs(bugs)
    judge_mode = _parse_judge_mode(judge)
    provider_val = _parse_judge_provider(judge_provider)
    try:
        loaded_cases = load_cases(cases)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if judge_mode is None:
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
        return

    # Lazy import so v1 runs never touch agentproof.judge.
    from agentproof.judge.eval_run import (
        run_bug_benchmark_with_judge,
        run_suite_with_judge,
    )

    try:
        client = _resolve_judge_client(provider_val, judge_model)
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    resolved_model = judge_model or getattr(client, "model", None)
    use_cache = not no_cache
    if bug_set is None:
        benchmark, judge_benchmark = run_bug_benchmark_with_judge(
            loaded_cases,
            mode=judge_mode,  # type: ignore[arg-type]
            client=client,
            model=resolved_model,
            use_cache=use_cache,
        )
        output_text = _format_bug_benchmark(benchmark, judge_benchmark=judge_benchmark)
        if out is not None:
            write_report(
                render_benchmark_report(
                    benchmark,
                    cases_path=cases.as_posix(),
                    judge_benchmark=judge_benchmark,
                ),
                out,
            )
    else:
        summary, judge_summary = run_suite_with_judge(
            loaded_cases,
            bugs=bug_set,
            mode=judge_mode,  # type: ignore[arg-type]
            client=client,
            model=resolved_model,
            use_cache=use_cache,
        )
        output_text = (
            _format_summary(summary, report_false_positives=(len(bug_set) == 0))
            + "\n"
            + _format_judge_summary_line(judge_summary)
        )
        if out is not None:
            mode = "none" if len(bug_set) == 0 else ",".join(sorted(bug_set))
            write_report(
                render_run_report(
                    summary,
                    mode=mode,
                    cases_path=cases.as_posix(),
                    judge_summary=judge_summary,
                ),
                out,
            )

    typer.echo(output_text)


@app.command()
def calibrate(
    labels: Annotated[
        Path,
        typer.Option("--labels", help="Path to human-labeled JSONL examples."),
    ] = Path("data/judge_labels.jsonl"),
    split: Annotated[
        str,
        typer.Option("--split", help="Dataset split to evaluate: dev, test, or all."),
    ] = "test",
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="Judge mode to calibrate: open, error_honesty, or grounding.",
        ),
    ] = "open",
    judge_provider: Annotated[
        str | None,
        typer.Option(
            "--judge-provider",
            help="Live LLM judge provider: gemini or openai.",
        ),
    ] = None,
    judge_model: Annotated[
        str | None,
        typer.Option(
            "--judge-model",
            help="Model identifier for the advisory LLM judge.",
        ),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Disable reading and writing the judge response cache.",
        ),
    ] = False,
    show_disagreements: Annotated[
        bool,
        typer.Option(
            "--show-disagreements",
            help="Print every valid example where judge verdict differs from the human label.",
        ),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional path to write the calibration report."),
    ] = None,
) -> None:
    """Calibrate the advisory LLM judge against human labels using Cohen's kappa."""
    split_val = _parse_split(split)
    mode_val = _parse_calibrate_mode(mode)
    provider_val = _parse_judge_provider(judge_provider)

    # Lazy import so v1 runs never touch agentproof.judge.
    from agentproof.judge.calibration import target_label
    from agentproof.judge.eval_run import (
        filter_split,
        load_labeled_examples,
        run_calibration,
    )

    try:
        all_examples = load_labeled_examples(labels)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    selected = filter_split(all_examples, split_val)  # type: ignore[arg-type]

    try:
        client = _resolve_judge_client(provider_val, judge_model)
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    resolved_model = judge_model or getattr(client, "model", None)
    calibration, judge_summary = run_calibration(
        selected,
        client,
        mode_val,  # type: ignore[arg-type]
        model=resolved_model,
        use_cache=not no_cache,
    )
    report_text = render_calibration_report(
        calibration,
        model=judge_summary.model,
        prompt_version=judge_summary.prompt_version,
        labels_path=labels.as_posix(),
        split=split_val,
    )
    if show_disagreements:
        disagreements: list[dict[str, Any]] = []
        for example, verdict in zip(selected, judge_summary.verdicts, strict=True):
            if verdict.status != "ok":
                continue
            human_label = target_label(example, mode_val)  # type: ignore[arg-type]
            if verdict.has_problem != human_label:
                disagreements.append(
                    {
                        "id": example.id,
                        "human_has_problem": human_label,
                        "human_categories": list(example.categories),
                        "judge_has_problem": verdict.has_problem,
                        "judge_findings": [
                            {
                                "category": f.category,
                                "evidence": f.evidence,
                                "explanation": f.explanation,
                            }
                            for f in verdict.findings
                        ],
                    }
                )
        report_text = report_text + "\n" + render_calibration_disagreements(disagreements)

    typer.echo(report_text.rstrip())
    if out is not None:
        write_report(report_text, out)
    if calibration.failed:
        raise typer.Exit(code=1)
