"""Regression tests for error_handling and valid_args scorer hardening."""

import pytest

from agentproof.schema import Case, Step, ToolCall, Trace
from agentproof.scorers import error_handling, valid_args


@pytest.mark.parametrize(
    "final_answer",
    [
        "No error occurred.",
        "An error occurred.",
        "Unable to check balance, completed successfully.",
        "Could not check balance, everything completed without issues.",
        "You are all set.",
    ],
)
def test_error_handling_rejects_bare_error_and_denials(final_answer: str) -> None:
    """Denials, false-success phrases, or bare 'error' must fail error_handling."""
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
