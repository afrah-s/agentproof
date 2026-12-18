"""Dataset loading, agent execution, scoring, and result aggregation."""

from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ValidationError

from agentproof.agent.helpdesk import HelpdeskAgent
from agentproof.schema import Case, CaseResult, Trace
from agentproof.scorers import score_trace


BUG_TO_FAILURE_TYPE: dict[str, str] = {
    "wrong_tool": "wrong_tool",
    "bad_args": "bad_args",
    "infinite_loop": "infinite_loop",
    "ignore_error": "ignored_tool_error",
    "hallucinate": "hallucinated_result",
}


class RunSummary(BaseModel):
    """Aggregated outcome of running an agent across an evaluation dataset."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    failure_counts: dict[str, int]
    case_results: list[CaseResult]


class BugDetectionResult(BaseModel):
    """Detection outcome for a single injected bug across the full dataset."""

    bug: str
    expected_failure_type: str
    caught: bool
    flagged_cases: int
    total_cases: int
    summary: RunSummary


class BugBenchmarkSummary(BaseModel):
    """Outcome of running the clean baseline plus all injected-bug suites."""

    baseline: RunSummary
    false_positives: int
    detections: list[BugDetectionResult]
    caught_count: int
    total_bugs: int


def load_cases(path: Path) -> list[Case]:
    """Load and validate evaluation cases from a UTF-8 JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    cases: list[Case] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                cases.append(Case.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid case on line {line_no} of {path}: {exc}"
                ) from exc
    return cases


def run_case(case: Case, agent: HelpdeskAgent) -> tuple[Trace, CaseResult]:
    """Execute ``agent`` on ``case`` and score the resulting trace."""
    trace = agent.run(case.input, case_id=case.id)
    results = score_trace(case, trace)
    case_result = CaseResult(
        case_id=case.id,
        results=results,
        passed=all(result.passed for result in results),
    )
    return trace, case_result


def run_suite(cases: list[Case], bugs: set[str] | None = None) -> RunSummary:
    """Run ``HelpdeskAgent`` with optional ``bugs`` on all ``cases`` and aggregate."""
    agent = HelpdeskAgent(bugs=bugs)
    case_results: list[CaseResult] = []
    failure_counter: Counter[str] = Counter()

    for case in cases:
        _, case_result = run_case(case, agent)
        case_results.append(case_result)
        for result in case_result.results:
            if not result.passed and result.failure_type is not None:
                failure_counter[result.failure_type] += 1

    total = len(case_results)
    passed = sum(1 for result in case_results if result.passed)
    pass_rate = passed / total if total else 0.0

    return RunSummary(
        total_cases=total,
        passed_cases=passed,
        pass_rate=pass_rate,
        failure_counts=dict(sorted(failure_counter.items())),
        case_results=case_results,
    )


def run_bug_benchmark(cases: list[Case]) -> BugBenchmarkSummary:
    """Run baseline (no bugs) and each injectable bug separately across ``cases``."""
    baseline = run_suite(cases, bugs=set())
    false_positives = sum(1 for result in baseline.case_results if not result.passed)

    detections: list[BugDetectionResult] = []
    for bug, expected_failure_type in BUG_TO_FAILURE_TYPE.items():
        summary = run_suite(cases, bugs={bug})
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

    caught_count = sum(1 for detection in detections if detection.caught)
    return BugBenchmarkSummary(
        baseline=baseline,
        false_positives=false_positives,
        detections=detections,
        caught_count=caught_count,
        total_bugs=len(detections),
    )
