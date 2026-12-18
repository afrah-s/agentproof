"""Advisory LLM-judge execution helpers for evaluation suites and bug benchmarks."""

from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from agentproof.agent.helpdesk import HelpdeskAgent, LLMClient
from agentproof.judge.clients import DEFAULT_CACHE_DIR, CachingClient
from agentproof.judge.judge import run_judge
from agentproof.judge.models import JudgeMode, JudgeVerdict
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
) -> JudgeRunSummary:
    """Run the advisory LLM judge across aligned ``(case, trace)`` pairs."""
    if len(cases) != len(traces):
        raise ValueError(
            f"cases ({len(cases)}) and traces ({len(traces)}) must have the same length."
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

    verdicts = [
        run_judge(
            case,
            trace,
            active_client,
            mode,
            model=resolved_model,
            cache=cache_store,
        )
        for case, trace in zip(cases, traces, strict=True)
    ]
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
