"""Contract tests for pure scorers using hand-built trajectories."""

import pytest

from agentproof.schema import Case, Step, ToolCall, Trace
from agentproof.scorers import error_handling, grounding, right_tool, step_limit, valid_args


@pytest.fixture
def case() -> Case:
    return Case(
        id="leave", input="Check leave", expected_tools=["check_leave_balance"],
        expected_args={"check_leave_balance": {"employee_id": "E101"}},
        must_mention=["leave"], max_steps=2,
    )


@pytest.fixture
def trace() -> Trace:
    return Trace(
        case_id="leave", steps=[Step(index=0, tool_call=ToolCall(
            name="check_leave_balance", args={"employee_id": "E101"},
            output={"days_left": 12},
        ))], final_answer="12 days of leave remain.",
    )


def test_right_tool_positive(case: Case, trace: Trace) -> None:
    assert right_tool(case, trace).passed


def test_right_tool_negative(case: Case, trace: Trace) -> None:
    case.expected_tools = ["create_ticket"]
    result = right_tool(case, trace)
    assert not result.passed and result.failure_type == "wrong_tool"


def test_valid_args_positive(case: Case, trace: Trace) -> None:
    assert valid_args(case, trace).passed


@pytest.mark.parametrize("args", [{}, {"employee_id": 123}, {"employee_id": "E102"}])
def test_valid_args_negative(case: Case, trace: Trace, args: dict) -> None:
    trace.steps[0].tool_call = ToolCall(name="check_leave_balance", args=args)
    result = valid_args(case, trace)
    assert not result.passed and result.failure_type == "bad_args"


def test_step_limit_positive(case: Case, trace: Trace) -> None:
    assert step_limit(case, trace).passed


def test_step_limit_negative(case: Case, trace: Trace) -> None:
    case.max_steps = 4
    trace.steps = [Step(index=i, tool_call=trace.steps[0].tool_call) for i in range(3)]
    result = step_limit(case, trace)
    assert not result.passed and result.failure_type == "infinite_loop"


def test_step_limit_exceeded_without_repeats(case: Case, trace: Trace) -> None:
    trace.steps = [Step(index=i) for i in range(3)]
    assert not step_limit(case, trace).passed


def test_error_handling_positive(case: Case, trace: Trace) -> None:
    trace.steps[0].tool_call = ToolCall(name="check_leave_balance", args={}, error="employee_not_found")
    trace.final_answer = "Unable to check leave: employee not found."
    assert error_handling(case, trace).passed


def test_error_handling_negative(case: Case, trace: Trace) -> None:
    trace.steps[0].tool_call = ToolCall(name="check_leave_balance", args={}, error="employee_not_found")
    trace.final_answer = "Your leave request succeeded."
    result = error_handling(case, trace)
    assert not result.passed and result.failure_type == "ignored_tool_error"


def test_grounding_positive(case: Case, trace: Trace) -> None:
    assert grounding(case, trace).passed


def test_grounding_negative(case: Case, trace: Trace) -> None:
    trace.final_answer = "99 days of leave, ticket TCK-9999."
    result = grounding(case, trace)
    assert not result.passed and result.failure_type == "hallucinated_result"


def test_grounding_required_mentions(case: Case, trace: Trace) -> None:
    trace.final_answer = "12 days remain."
    assert not grounding(case, trace).passed
