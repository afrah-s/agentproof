"""Smoke test verifying HelpdeskAgent runs cleanly on a single case."""

from agentproof.agent.helpdesk import HelpdeskAgent
from agentproof.schema import Trace


def test_helpdesk_agent_leave_balance_smoke() -> None:
    """Agent calls check_leave_balance for a known employee and grounds the answer."""
    agent = HelpdeskAgent()
    trace = agent.run(
        "How many leave days does E101 have remaining?",
        case_id="smoke-leave-01",
    )

    assert isinstance(trace, Trace)
    assert trace.case_id == "smoke-leave-01"
    assert len(trace.steps) == 1
    call = trace.steps[0].tool_call
    assert call is not None
    assert call.name == "check_leave_balance"
    assert call.args == {"employee_id": "E101"}
    assert call.output == {"days_left": 12}
    assert call.error is None
    assert "12" in trace.final_answer
