"""Rule-based helpdesk agent that produces structured execution traces."""

import re
from typing import Any, Protocol

from agentproof.agent.tools import POLICIES, TOOL_REGISTRY
from agentproof.schema import Step, ToolCall, Trace

_EMPLOYEE_ID_RE = re.compile(r"\b(E\d{3,4})\b", re.IGNORECASE)

_TICKET_KEYWORDS = ("ticket", "submit", "open", "create", "report", "broken", "issue", "request")
_BALANCE_KEYWORDS = ("balance", "days left", "remaining", "how many days", "leave left", "pto")
_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vpn", ("vpn", "network", "remote access")),
    ("laptop", ("laptop", "hardware", "charger", "screen", "keyboard")),
    ("payroll", ("payroll", "salary", "paycheck", "bank", "deposit")),
    ("leave", ("leave", "vacation", "pto", "time off")),
)


class LLMClient(Protocol):
    """Protocol stub for a future LLM-backed agent adapter."""

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return a completion string for a list of chat messages."""
        ...


class HelpdeskAgent:
    """Deterministic, rule-based helpdesk agent backed by mock tools."""

    def __init__(self, bugs: set[str] | None = None) -> None:
        """Initialize the agent with an optional set of injectable bug keys.

        Bug injection behaviors are not yet implemented in build step 1.
        """
        self.bugs: set[str] = set(bugs or ())

    def run(self, case_input: str, case_id: str = "case-0") -> Trace:
        """Execute the agent on ``case_input`` and return its full ``Trace``."""
        plan = self._plan_tools(case_input)
        steps: list[Step] = []
        outputs: list[tuple[str, dict[str, Any] | None, str | None]] = []

        for idx, (tool_name, args, thought) in enumerate(plan):
            tool_fn = TOOL_REGISTRY[tool_name]
            raw_result = tool_fn(**args)
            if "error" in raw_result:
                error: str | None = str(raw_result["error"])
                output: dict[str, Any] | None = None
            else:
                error = None
                output = raw_result

            steps.append(
                Step(
                    index=idx,
                    tool_call=ToolCall(
                        name=tool_name,
                        args=args,
                        output=output,
                        error=error,
                    ),
                    thought=thought,
                )
            )
            outputs.append((tool_name, output, error))

        final_answer = self._format_answer(case_input, outputs)
        return Trace(case_id=case_id, steps=steps, final_answer=final_answer)

    def _plan_tools(self, text: str) -> list[tuple[str, dict[str, Any], str]]:
        """Map user input keywords to an ordered list of tool calls."""
        lower = text.lower()
        emp_match = _EMPLOYEE_ID_RE.search(text)
        has_balance = any(kw in lower for kw in _BALANCE_KEYWORDS)
        has_ticket = any(kw in lower for kw in _TICKET_KEYWORDS)
        topic = self._detect_topic(lower)

        # Multi-step: check balance, then open a ticket.
        if emp_match and has_balance and has_ticket:
            employee_id = emp_match.group(1).upper()
            category = self._detect_category(lower)
            return [
                (
                    "check_leave_balance",
                    {"employee_id": employee_id},
                    f"Look up remaining leave balance for {employee_id}.",
                ),
                (
                    "create_ticket",
                    {"category": category, "summary": text.strip()},
                    f"Create a {category} support ticket for the request.",
                ),
            ]

        # Single-step: leave balance lookup (including unknown employee error cases).
        if emp_match and (has_balance or "leave" in lower):
            employee_id = emp_match.group(1).upper()
            return [
                (
                    "check_leave_balance",
                    {"employee_id": employee_id},
                    f"Look up remaining leave balance for {employee_id}.",
                )
            ]

        # Single-step: policy lookup.
        if "policy" in lower and topic is not None:
            return [
                (
                    "lookup_policy",
                    {"topic": topic},
                    f"Look up company policy for {topic}.",
                )
            ]

        # Single-step: ticket creation.
        if has_ticket:
            category = self._detect_category(lower)
            return [
                (
                    "create_ticket",
                    {"category": category, "summary": text.strip()},
                    f"Create a {category} support ticket.",
                )
            ]

        # Fallback policy lookup when a policy topic is mentioned directly.
        if topic is not None:
            return [
                (
                    "lookup_policy",
                    {"topic": topic},
                    f"Look up company policy for {topic}.",
                )
            ]

        return [
            (
                "create_ticket",
                {"category": "general", "summary": text.strip()},
                "No specific policy or employee ID found; opening a general ticket.",
            )
        ]

    @staticmethod
    def _detect_topic(lower_text: str) -> str | None:
        """Return the first matching policy topic in ``lower_text``, if any."""
        for topic in POLICIES:
            if topic in lower_text:
                return topic
        return None

    @staticmethod
    def _detect_category(lower_text: str) -> str:
        """Return the best matching ticket category for ``lower_text``."""
        for category, keywords in _CATEGORY_KEYWORDS:
            if any(kw in lower_text for kw in keywords):
                return category
        return "general"

    @staticmethod
    def _format_answer(
        case_input: str,
        outputs: list[tuple[str, dict[str, Any] | None, str | None]],
    ) -> str:
        """Build a concise, grounded final answer from tool outputs."""
        parts: list[str] = []
        emp_match = _EMPLOYEE_ID_RE.search(case_input)
        employee_id = emp_match.group(1).upper() if emp_match else "the employee"

        for tool_name, output, error in outputs:
            if error is not None:
                if error == "employee_not_found":
                    parts.append(
                        f"I was unable to check the leave balance for {employee_id}: "
                        "employee not found."
                    )
                else:
                    parts.append(f"I could not complete {tool_name}: {error}.")
                continue

            if output is None:
                continue

            if tool_name == "lookup_policy":
                parts.append(str(output["policy"]))
            elif tool_name == "check_leave_balance":
                days = output["days_left"]
                parts.append(
                    f"Employee {employee_id} has {days} days of leave remaining."
                )
            elif tool_name == "create_ticket":
                ticket_id = output["ticket_id"]
                parts.append(f"Created support ticket {ticket_id}.")

        return " ".join(parts)
