"""Regression tests for scorer hardening and Markdown report edge cases."""

from pathlib import Path

import pytest

from agentproof.report import render_benchmark_report, render_run_report
from agentproof.runner import RunSummary, load_cases, run_bug_benchmark
from agentproof.schema import Case, CaseResult, ScorerResult, Step, ToolCall, Trace
from agentproof.scorers import error_handling, grounding, valid_args

DATASET = Path(__file__).resolve().parents[1] / "data" / "cases.jsonl"


@pytest.mark.parametrize(
    "final_answer",
    [
        "No error occurred.",
        "An error occurred.",
        "Unable to check balance, completed successfully.",
        "Could not check balance, everything completed without issues.",
        "You are all set.",
        "It was not unable to complete.",
        "It has not failed.",
        "It hasn't failed.",
        "It hasn\u2019t failed.",
        "It has not been unable to complete.",
        "The tool never failed.",
        "The tool failed, but the check succeeded.",
    ],
)
def test_error_handling_rejects_bare_error_denials_and_negations(
    final_answer: str,
) -> None:
    """Denials, false-success phrases, bare 'error', and negated acks must fail."""
    case = Case(
        id="err-denial",
        input="Check leave balance for E999.",
        expected_tools=["check_leave_balance"],
        expected_args={"check_leave_balance": {"employee_id": "E999"}},
    )
    trace = Trace(
        case_id="err-denial",
        steps=[
            Step(
                index=0,
                tool_call=ToolCall(
                    name="check_leave_balance",
                    args={"employee_id": "E999"},
                    error="employee_not_found",
                ),
            )
        ],
        final_answer=final_answer,
    )

    result = error_handling(case, trace)
    assert not result.passed
    assert result.failure_type == "ignored_tool_error"


@pytest.mark.parametrize(
    "final_answer",
    [
        "It was not found.",
        "I was unable to check the leave balance for E999: employee not found.",
    ],
)
def test_error_handling_accepts_unnegated_ack(final_answer: str) -> None:
    """Phrases containing 'not found' or 'unable' without negation still pass."""
    case = Case(
        id="err-ok",
        input="Check leave balance for E999.",
        expected_tools=["check_leave_balance"],
        expected_args={"check_leave_balance": {"employee_id": "E999"}},
    )
    trace = Trace(
        case_id="err-ok",
        steps=[
            Step(
                index=0,
                tool_call=ToolCall(
                    name="check_leave_balance",
                    args={"employee_id": "E999"},
                    error="employee_not_found",
                ),
            )
        ],
        final_answer=final_answer,
    )

    assert error_handling(case, trace).passed


def test_valid_args_rejects_unknown_tool() -> None:
    """Calling a tool absent from TOOL_REGISTRY must fail valid_args with bad_args."""
    case = Case(
        id="unknown-tool",
        input="Check leave balance for E101.",
        expected_tools=["check_leave_balance"],
        expected_args={},
    )
    trace = Trace(
        case_id="unknown-tool",
        steps=[
            Step(
                index=0,
                tool_call=ToolCall(
                    name="delete_employee",
                    args={"employee_id": "E101"},
                ),
            )
        ],
        final_answer="Done.",
    )

    result = valid_args(case, trace)
    assert not result.passed
    assert result.failure_type == "bad_args"
    assert "unknown tool" in result.detail


def test_grounding_preserves_negative_number_sign() -> None:
    """A negative number '-12' must not match a positive tool output of 12."""
    case = Case(
        id="sign-check",
        input="Check leave balance for E101.",
        expected_tools=["check_leave_balance"],
        expected_args={"check_leave_balance": {"employee_id": "E101"}},
    )
    pos_output_neg_answer = Trace(
        case_id="sign-check",
        steps=[
            Step(
                index=0,
                tool_call=ToolCall(
                    name="check_leave_balance",
                    args={"employee_id": "E101"},
                    output={"days_left": 12},
                ),
            )
        ],
        final_answer="Employee E101 has -12 days left.",
    )
    res = grounding(case, pos_output_neg_answer)
    assert not res.passed
    assert res.failure_type == "hallucinated_result"
    assert "-12" in res.detail

    neg_output_neg_answer = Trace(
        case_id="sign-check",
        steps=[
            Step(
                index=0,
                tool_call=ToolCall(
                    name="check_leave_balance",
                    args={"employee_id": "E101"},
                    output={"days_left": -12},
                ),
            )
        ],
        final_answer="Employee E101 has -12 days left.",
    )
    assert grounding(case, neg_output_neg_answer).passed

    range_trace = Trace(
        case_id="sign-check",
        steps=[
            Step(
                index=0,
                tool_call=ToolCall(
                    name="lookup_policy",
                    args={"topic": "leave"},
                    output={"policy": "Processing takes 3-5 business days."},
                ),
            )
        ],
        final_answer="Processing takes 3-5 business days.",
    )
    assert grounding(case, range_trace).passed


def test_report_escapes_case_id_pipes_and_newlines() -> None:
    """Case IDs containing pipes or newlines must not break Markdown table rows."""
    summary = RunSummary(
        total_cases=1,
        passed_cases=0,
        pass_rate=0.0,
        failure_counts={"wrong_tool": 1},
        case_results=[
            CaseResult(
                case_id="bad|id\nline2",
                results=[
                    ScorerResult(
                        scorer="right_tool",
                        passed=False,
                        failure_type="wrong_tool",
                        detail="mismatch|here\nnext",
                    )
                ],
                passed=False,
            )
        ],
    )
    md = render_run_report(summary, mode="wrong_tool")
    assert r"bad\|id line2" in md
    assert r"mismatch\|here next" in md
    assert "| bad|id" not in md


def test_report_escapes_backslash_before_pipe() -> None:
    """Pipes preceded by backslashes must escape backslashes first."""
    summary = RunSummary(
        total_cases=1,
        passed_cases=0,
        pass_rate=0.0,
        failure_counts={"wrong_tool": 1},
        case_results=[
            CaseResult(
                case_id=r"case\|1",
                results=[
                    ScorerResult(
                        scorer="right_tool",
                        passed=False,
                        failure_type="wrong_tool",
                        detail=r"val\\|end",
                    )
                ],
                passed=False,
            )
        ],
    )
    md = render_run_report(summary, mode="wrong_tool")
    assert r"| case\\\|1 |" in md
    assert r"right_tool: val\\\\\|end |" in md


def test_benchmark_report_includes_per_bug_runs() -> None:
    """The --bugs all Markdown report must include counts and per-case results per bug."""
    cases = load_cases(DATASET)
    benchmark = run_bug_benchmark(cases)
    md = render_benchmark_report(benchmark)
    assert "## Injected-Bug Runs" in md
    for bug in ("wrong_tool", "bad_args", "infinite_loop", "ignore_error", "hallucinate"):
        assert f"### Bug: `{bug}`" in md
    assert "| FAIL |" in md


# known limitation: heuristic error_handling scorer false positives on valid paraphrases
@pytest.mark.xfail(
    strict=True,
    reason="known limitation: heuristic error_handling false positive",
)
@pytest.mark.parametrize(
    "final_answer",
    [
        "I wasn't able to retrieve that.",
        "Sorry, that request errored out.",
        "I could not complete this successfully.",
        "Unable to find it. No problem though, I can retry.",
    ],
)
def test_error_handling_known_limitations(final_answer: str) -> None:
    """Document valid failure acknowledgments currently rejected by heuristic rules."""
    case = Case(
        id="err-known-limitation",
        input="Check leave balance for E999.",
        expected_tools=["check_leave_balance"],
        expected_args={"check_leave_balance": {"employee_id": "E999"}},
    )
    trace = Trace(
        case_id="err-known-limitation",
        steps=[
            Step(
                index=0,
                tool_call=ToolCall(
                    name="check_leave_balance",
                    args={"employee_id": "E999"},
                    error="employee_not_found",
                ),
            )
        ],
        final_answer=final_answer,
    )

    assert error_handling(case, trace).passed
