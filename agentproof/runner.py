"""Dataset loading, agent execution, scoring, and result aggregation."""

from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ValidationError

from agentproof.agent.helpdesk import HelpdeskAgent
from agentproof.schema import Case, CaseResult, Trace
from agentproof.scorers import score_trace


class RunSummary(BaseModel):
    """Aggregated outcome of running an agent across an evaluation dataset."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    failure_counts: dict[str, int]
    case_results: list[CaseResult]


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
