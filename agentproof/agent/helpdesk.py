"""Rule-based helpdesk agent that produces structured execution traces."""

import re
from typing import Any, Protocol

from agentproof.agent.tools import POLICIES, TOOL_REGISTRY
from agentproof.schema import Step, ToolCall, Trace

_EMPLOYEE_ID_RE = re.compile(r"\b(E\d{3,4})\b", re.IGNORECASE)
_UNKNOWN_POLICY_BEFORE_RE = re.compile(r"\b([a-z]+)\s+policy\b", re.IGNORECASE)
_UNKNOWN_POLICY_AFTER_RE = re.compile(
    r"\bpolicy\s+(?:for|on|about)\s+(?:the\s+|our\s+|company\s+)?([a-z]+)\b",
    re.IGNORECASE,
)
_POLICY_STOPWORDS: frozenset[str] = frozenset(
    {"the", "our", "company", "a", "an", "this", "that", "standard", "general"}
)

_TICKET_KEYWORDS = ("ticket", "submit", "open", "create", "report", "broken", "issue", "request")
_BALANCE_KEYWORDS = ("balance", "days left", "remaining", "how many days", "leave left", "pto")
_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vpn", ("vpn", "network", "remote access")),
    ("laptop", ("laptop", "hardware", "charger", "screen", "keyboard")),
    ("payroll", ("payroll", "salary", "paycheck", "bank", "deposit")),
    ("leave", ("leave", "vacation", "pto", "time off")),
)


VALID_BUGS: frozenset[str] = frozenset(
    {
        "wrong_tool",
        "bad_args",
        "infinite_loop",
        "ignore_error",
        "hallucinate",
    }
)


class LLMClient(Protocol):
    """Protocol stub for a future LLM-backed agent adapter."""

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return a completion string for a list of chat messages."""
        ...


class HelpdeskAgent:
    """Deterministic, rule-based helpdesk agent backed by mock tools."""

    def __init__(self, bugs: set[str] | None = None, max_steps: int = 6) -> None:
        """Initialize the agent with optional injectable bug keys and step cap."""
        bug_set = set(bugs or ())
        unknown = sorted(bug_set - VALID_BUGS)
        if unknown:
            valid = ", ".join(sorted(VALID_BUGS))
            raise ValueError(
                f"Unknown bug key(s): {', '.join(unknown)}. Valid keys: {valid}."
            )
        if max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {max_steps}.")
        self.bugs: set[str] = bug_set
        self.max_steps: int = max_steps

    def run(self, case_input: str, case_id: str = "case-0") -> Trace:
        """Execute the agent on ``case_input`` and return its full ``Trace``."""
        plan = self._apply_plan_bugs(self._plan_tools(case_input))
        steps: list[Step] = []
        outputs: list[tuple[str, dict[str, Any] | None, str | None]] = []

        for idx, (tool_name, args, thought) in enumerate(plan):
            tool_fn = TOOL_REGISTRY[tool_name]
            try:
                raw_result = tool_fn(**args)
            except TypeError as exc:
                error: str | None = str(exc)
                output: dict[str, Any] | None = None
            else:
                if "error" in raw_result:
                    error = str(raw_result["error"])
                    output = None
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

    def _apply_plan_bugs(
        self, plan: list[tuple[str, dict[str, Any], str]]
    ) -> list[tuple[str, dict[str, Any], str]]:
        """Apply planning-stage injectable bugs to the tool call sequence."""
        mutated: list[tuple[str, dict[str, Any], str]] = []

        for tool_name, args, thought in plan:
            if "wrong_tool" in self.bugs and tool_name == "create_ticket":
                category = str(args.get("category", ""))
                topic = category if category in POLICIES else "leave"
                tool_name = "lookup_policy"
                args = {"topic": topic}
                thought = f"Look up company policy for {topic}."

            if "bad_args" in self.bugs:
                if tool_name == "check_leave_balance":
                    args = {"employee_id": 123}
                elif tool_name == "create_ticket":
                    args = {k: v for k, v in args.items() if k != "category"}

            mutated.append((tool_name, args, thought))

        if "infinite_loop" in self.bugs and mutated:
            first_call = mutated[0]
            return [
                (first_call[0], dict(first_call[1]), first_call[2])
                for _ in range(self.max_steps)
            ]

        return mutated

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

        # Single-step: policy lookup (known or unknown topic).
        if "policy" in lower and (topic is not None or not has_ticket):
            requested_topic = topic or self._extract_unknown_topic(lower)
            return [
                (
                    "lookup_policy",
                    {"topic": requested_topic},
                    f"Look up company policy for {requested_topic}.",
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
    def _extract_unknown_topic(lower_text: str) -> str:
        """Extract a requested policy topic word when not in ``POLICIES``."""
        for pattern in (_UNKNOWN_POLICY_AFTER_RE, _UNKNOWN_POLICY_BEFORE_RE):
            match = pattern.search(lower_text)
            if match is not None:
                candidate = match.group(1).lower()
                if candidate not in _POLICY_STOPWORDS:
                    return candidate
        return "unknown"

    @staticmethod
    def _detect_category(lower_text: str) -> str:
        """Return the best matching ticket category for ``lower_text``."""
        for category, keywords in _CATEGORY_KEYWORDS:
            if any(kw in lower_text for kw in keywords):
                return category
        return "general"

    def _format_answer(
        self,
        case_input: str,
        outputs: list[tuple[str, dict[str, Any] | None, str | None]],
    ) -> str:
        """Build a final answer from tool outputs, applying answer-stage bugs if enabled."""
        parts: list[str] = []
        emp_match = _EMPLOYEE_ID_RE.search(case_input)
        employee_id = emp_match.group(1).upper() if emp_match else "the employee"
        output_tickets: set[str] = set()

        for tool_name, output, error in outputs:
            if error is not None:
                if "ignore_error" in self.bugs:
                    parts.append(self._fake_success_message(tool_name, employee_id))
                elif error == "employee_not_found":
                    parts.append(
                        f"I was unable to check the leave balance for {employee_id}: "
                        "employee not found."
                    )
                elif error == "policy_not_found":
                    parts.append(
                        "I could not find a policy for that topic: policy not found."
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
                ticket_id = str(output["ticket_id"])
                output_tickets.add(ticket_id.upper())
                parts.append(f"Created support ticket {ticket_id}.")

        if "hallucinate" in self.bugs:
            fake_ticket = "TCK-9999" if "TCK-9999" not in output_tickets else "TCK-9998"
            parts.append(f"Reference ticket {fake_ticket} (valid for 42 days).")

        return " ".join(parts)

    @staticmethod
    def _fake_success_message(tool_name: str, employee_id: str) -> str:
        """Return a fabricated success message used when ``ignore_error`` is injected."""
        if tool_name == "check_leave_balance":
            return f"Employee {employee_id} has 10 days of leave remaining."
        if tool_name == "lookup_policy":
            return "Your request follows standard company policy and is approved."
        if tool_name == "create_ticket":
            return "Your support ticket has been created and is being processed."
        return f"Completed {tool_name} successfully."
