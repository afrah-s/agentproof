"""Advisory LLM-judge execution helpers for evaluation suites and bug benchmarks."""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from agentproof.agent.helpdesk import HelpdeskAgent, LLMClient
from agentproof.judge.calibration import CalibrationResult, evaluate_calibration
from agentproof.judge.clients import DEFAULT_CACHE_DIR, CachingClient
from agentproof.judge.judge import run_judge
from agentproof.judge.models import JudgeMode, JudgeVerdict, LabeledExample
from agentproof.judge.rubric import prompt_version_for
from agentproof.runner import (
    BUG_TO_FAILURE_TYPE,
    BugBenchmarkSummary,
    BugDetectionResult,
    RunSummary,
    run_case,
)
from agentproof.schema import Case, CaseResult, Trace


class JudgeRunSummary(BaseModel):
    """Aggregated advisory judge outcomes for a single evaluation run."""

    mode: JudgeMode
    model: str
    prompt_version: str
    total_cases: int
    flagged_cases: int
    valid_count: int
    invalid_count: int
    error_count: int
    verdicts: list[JudgeVerdict]


class JudgeBenchmarkSummary(BaseModel):
    """Advisory judge summaries for the clean baseline and each injected-bug run."""

    mode: JudgeMode
    model: str
    prompt_version: str
    baseline: JudgeRunSummary
    by_bug: dict[str, JudgeRunSummary]


def _resolve_model(client: LLMClient, model: str | None) -> str:
    """Resolve the judge model ID from explicit arg or client attributes."""
    if model is not None:
        if isinstance(client, CachingClient) and model != client.model:
            raise ValueError(
                f"Model mismatch: model='{model}' does not match "
                f"cache model='{client.model}'."
            )
        return model
    client_model = getattr(client, "model", None)
    if isinstance(client_model, str) and client_model:
        return client_model
    return "scripted"


def summarize_verdicts(
    verdicts: list[JudgeVerdict],
    *,
    mode: JudgeMode,
    model: str,
    prompt_version: str,
) -> JudgeRunSummary:
    """Aggregate verdict statuses and problem flags into a ``JudgeRunSummary``."""
    valid_count = sum(1 for v in verdicts if v.status == "ok")
    invalid_count = sum(1 for v in verdicts if v.status == "invalid")
    error_count = sum(1 for v in verdicts if v.status == "error")
    flagged_cases = sum(1 for v in verdicts if v.status == "ok" and v.has_problem)
    return JudgeRunSummary(
        mode=mode,
        model=model,
        prompt_version=prompt_version,
        total_cases=len(verdicts),
        flagged_cases=flagged_cases,
        valid_count=valid_count,
        invalid_count=invalid_count,
        error_count=error_count,
        verdicts=verdicts,
    )


def judge_traces(
    cases: list[Case],
    traces: list[Trace],
    client: LLMClient,
    mode: JudgeMode,
    *,
    model: str | None = None,
    use_cache: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    max_consecutive_errors: int = 3,
) -> JudgeRunSummary:
    """Run the advisory LLM judge across aligned ``(case, trace)`` pairs.

    Trips a circuit breaker after ``max_consecutive_errors`` consecutive
    ``status="error"`` verdicts, marking remaining cases ``status="error"``
    with detail ``"aborted: provider failing"`` without calling the provider.
    """
    if len(cases) != len(traces):
        raise ValueError(
            f"cases ({len(cases)}) and traces ({len(traces)}) must have the same length."
        )
    if max_consecutive_errors < 1:
        raise ValueError(
            f"max_consecutive_errors must be >= 1, got {max_consecutive_errors}."
        )

    resolved_model = _resolve_model(client, model)
    prompt_version = prompt_version_for(mode)

    if use_cache:
        cache_store = (
            client
            if isinstance(client, CachingClient)
            else CachingClient(client, model=resolved_model, cache_dir=cache_dir)
        )
        active_client: LLMClient = cache_store
    else:
        cache_store = None
        active_client = client.inner if isinstance(client, CachingClient) else client

    verdicts: list[JudgeVerdict] = []
    consecutive_errors = 0
    for case, trace in zip(cases, traces, strict=True):
        if consecutive_errors >= max_consecutive_errors:
            verdicts.append(
                JudgeVerdict(
                    case_id=case.id,
                    status="error",
                    model=resolved_model,
                    prompt_version=prompt_version,
                    mode=mode,
                    detail="aborted: provider failing",
                )
            )
            continue

        verdict = run_judge(
            case,
            trace,
            active_client,
            mode,
            model=resolved_model,
            cache=cache_store,
        )
        verdicts.append(verdict)
        if verdict.status == "error":
            consecutive_errors += 1
        else:
            consecutive_errors = 0

    return summarize_verdicts(
        verdicts,
        mode=mode,
        model=resolved_model,
        prompt_version=prompt_version,
    )


def _run_suite_with_traces(
    cases: list[Case], bugs: set[str] | None = None
) -> tuple[RunSummary, list[Trace]]:
    """Run the helpdesk agent and scorers, returning both summary and traces."""
    agent = HelpdeskAgent(bugs=bugs)
    traces: list[Trace] = []
    case_results: list[CaseResult] = []
    failure_counter: Counter[str] = Counter()

    for case in cases:
        trace, case_result = run_case(case, agent)
        traces.append(trace)
        case_results.append(case_result)
        for result in case_result.results:
            if not result.passed and result.failure_type is not None:
                failure_counter[result.failure_type] += 1

    total = len(case_results)
    passed = sum(1 for result in case_results if result.passed)
    pass_rate = passed / total if total else 0.0
    summary = RunSummary(
        total_cases=total,
        passed_cases=passed,
        pass_rate=pass_rate,
        failure_counts=dict(sorted(failure_counter.items())),
        case_results=case_results,
    )
    return summary, traces


def run_suite_with_judge(
    cases: list[Case],
    *,
    bugs: set[str] | None = None,
    mode: JudgeMode,
    client: LLMClient,
    model: str | None = None,
    use_cache: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[RunSummary, JudgeRunSummary]:
    """Run a suite normally and attach advisory judge verdicts without altering results."""
    summary, traces = _run_suite_with_traces(cases, bugs=bugs)
    judge_summary = judge_traces(
        cases,
        traces,
        client,
        mode,
        model=model,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    return summary, judge_summary


def run_bug_benchmark_with_judge(
    cases: list[Case],
    *,
    mode: JudgeMode,
    client: LLMClient,
    model: str | None = None,
    use_cache: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[BugBenchmarkSummary, JudgeBenchmarkSummary]:
    """Run the full bug benchmark plus advisory judge verdicts for every run."""
    baseline, baseline_traces = _run_suite_with_traces(cases, bugs=set())
    false_positives = sum(1 for result in baseline.case_results if not result.passed)
    baseline_judge = judge_traces(
        cases,
        baseline_traces,
        client,
        mode,
        model=model,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )

    detections: list[BugDetectionResult] = []
    by_bug_judge: dict[str, JudgeRunSummary] = {}

    for bug, expected_failure_type in BUG_TO_FAILURE_TYPE.items():
        summary, bug_traces = _run_suite_with_traces(cases, bugs={bug})
        flagged_cases = sum(
            1
            for case_result in summary.case_results
            if any(
                not result.passed and result.failure_type == expected_failure_type
                for result in case_result.results
            )
        )
        detections.append(
            BugDetectionResult(
                bug=bug,
                expected_failure_type=expected_failure_type,
                caught=flagged_cases > 0,
                flagged_cases=flagged_cases,
                total_cases=summary.total_cases,
                summary=summary,
            )
        )
        by_bug_judge[bug] = judge_traces(
            cases,
            bug_traces,
            client,
            mode,
            model=model,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )

    caught_count = sum(1 for detection in detections if detection.caught)
    benchmark = BugBenchmarkSummary(
        baseline=baseline,
        false_positives=false_positives,
        detections=detections,
        caught_count=caught_count,
        total_bugs=len(detections),
    )
    judge_benchmark = JudgeBenchmarkSummary(
        mode=baseline_judge.mode,
        model=baseline_judge.model,
        prompt_version=baseline_judge.prompt_version,
        baseline=baseline_judge,
        by_bug=by_bug_judge,
    )
    return benchmark, judge_benchmark


SplitName = Literal["dev", "test", "all"]


def load_labeled_examples(path: Path) -> list[LabeledExample]:
    """Load and validate human-labeled judge examples from a UTF-8 JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Labels file not found: {path}")

    examples: list[LabeledExample] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                example = LabeledExample.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid labeled example on line {line_no} of {path}: {exc}"
                ) from exc
            if example.id in seen_ids:
                raise ValueError(
                    f"Duplicate example id '{example.id}' on line {line_no} of {path}."
                )
            seen_ids.add(example.id)
            examples.append(example)
    return examples


def filter_split(
    examples: list[LabeledExample], split: SplitName
) -> list[LabeledExample]:
    """Filter labeled examples by split (``'dev'``, ``'test'``, or ``'all'``)."""
    if split not in ("dev", "test", "all"):
        raise ValueError(
            f"Unknown split '{split}'. Valid splits: dev, test, all."
        )
    if split == "all":
        return list(examples)
    return [example for example in examples if example.split == split]


def run_calibration(
    examples: list[LabeledExample],
    client: LLMClient,
    mode: JudgeMode,
    *,
    model: str | None = None,
    use_cache: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[CalibrationResult, JudgeRunSummary]:
    """Judge ``examples`` and compare verdicts against human labels and v1 heuristics."""
    cases = [example.case for example in examples]
    traces = [example.trace for example in examples]
    judge_summary = judge_traces(
        cases,
        traces,
        client,
        mode,
        model=model,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    calibration = evaluate_calibration(
        examples,
        judge_summary.verdicts,
        mode,
        n_resamples=n_resamples,
        seed=seed,
    )
    return calibration, judge_summary
