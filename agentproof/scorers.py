"""Pure deterministic trajectory scorers and registry for AgentProof."""

import json
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from agentproof.agent.tools import TOOL_REGISTRY, TOOL_SCHEMAS
from agentproof.schema import Case, ScorerResult, Trace

Scorer = Callable[[Case, Trace], ScorerResult]

_ERROR_ACK_PHRASES: tuple[str, ...] = (
    "unable",
    "could not",
    "couldn't",
    "not found",
    "failed",
    "cannot",
)
_ERROR_DENIAL_PHRASES: tuple[str, ...] = (
    "no error",
    "no issue",
    "no problem",
    "without error",
    "without issue",
    "successfully",
    "succeeded",
    "completed without",
    "all set",
)

_APOSTROPHE_TABLE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})
_ACK_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
    for phrase in _ERROR_ACK_PHRASES
)
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|never|hardly|wasn't|weren't|isn't|aren't|hasn't|haven't|"
    r"hadn't|didn't|don't|doesn't|won't)\s+"
    r"(?:(?:been|being|really|actually|ever|yet|completely|totally|truly|even|at\s+all)\s+){0,3}$",
    re.IGNORECASE,
)

_TICKET_ID_RE = re.compile(r"\bTCK-\d+\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")


def _normalize_apostrophes(text: str) -> str:
    """Normalize curly/modifier apostrophes to ASCII apostrophe for matching."""
    return text.translate(_APOSTROPHE_TABLE)


def _has_unnegated_ack(text: str) -> bool:
    """Return True if ``text`` contains a failure-acknowledgment phrase not negated."""
    for pattern in _ACK_PATTERNS:
        for match in pattern.finditer(text):
            prefix = text[: match.start()]
            if _NEGATION_PREFIX_RE.search(prefix) is None:
                return True
    return False


def _matches_type(value: Any, expected_type: type) -> bool:
    """Return True if ``value`` matches ``expected_type``, rejecting bool for int/float."""
    if expected_type in (int, float) and isinstance(value, bool):
        return False
    return isinstance(value, expected_type)


def _extract_grounding_tokens(value: Any, tickets: set[str], numbers: set[str]) -> None:
    """Recursively collect ticket IDs and standalone numbers from a tool output value."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        numbers.add(str(value))
        return
    if isinstance(value, str):
        for match in _TICKET_ID_RE.findall(value):
            tickets.add(match.upper())
        without_tickets = _TICKET_ID_RE.sub(" ", value)
        for match in _NUMBER_RE.findall(without_tickets):
            numbers.add(match)
        return
    if isinstance(value, dict):
        for nested in value.values():
            _extract_grounding_tokens(nested, tickets, numbers)
        return
    if isinstance(value, (list, tuple, set)):
        for nested in value:
            _extract_grounding_tokens(nested, tickets, numbers)


def right_tool(case: Case, trace: Trace) -> ScorerResult:
    """Verify tool names in the trace match ``case.expected_tools`` in order."""
    actual_tools = [
        step.tool_call.name for step in trace.steps if step.tool_call is not None
    ]
    if actual_tools == case.expected_tools:
        return ScorerResult(scorer="right_tool", passed=True)
    return ScorerResult(
        scorer="right_tool",
        passed=False,
        failure_type="wrong_tool",
        detail=f"Expected tools {case.expected_tools}, got {actual_tools}.",
    )


def valid_args(case: Case, trace: Trace) -> ScorerResult:
    """Verify each tool call has required args, valid types, and expected subset."""
    issues: list[str] = []

    for step in trace.steps:
        call = step.tool_call
        if call is None:
            continue

        if call.name not in TOOL_REGISTRY:
            issues.append(f"step {step.index}: unknown tool '{call.name}'")
            continue

        schema = TOOL_SCHEMAS.get(call.name)
        if schema is not None:
            for arg_name, expected_type in schema.items():
                if arg_name not in call.args:
                    issues.append(
                        f"step {step.index} ({call.name}): missing required arg '{arg_name}'"
                    )
                    continue
                actual_val = call.args[arg_name]
                if not _matches_type(actual_val, expected_type):
                    issues.append(
                        f"step {step.index} ({call.name}): arg '{arg_name}' expected "
                        f"{expected_type.__name__}, got {type(actual_val).__name__}"
                    )
                elif expected_type is str and not actual_val.strip():
                    issues.append(
                        f"step {step.index} ({call.name}): arg '{arg_name}' must not be empty"
                    )

        expected_subset = case.expected_args.get(call.name)
        if expected_subset is not None:
            for arg_name, expected_val in expected_subset.items():
                if arg_name not in call.args:
                    issues.append(
                        f"step {step.index} ({call.name}): missing expected arg '{arg_name}'"
                    )
                    continue
                actual_val = call.args[arg_name]
                if type(actual_val) is not type(expected_val) or actual_val != expected_val:
                    issues.append(
                        f"step {step.index} ({call.name}): arg '{arg_name}' expected "
                        f"{expected_val!r}, got {actual_val!r}"
                    )

    if not issues:
        return ScorerResult(scorer="valid_args", passed=True)
    return ScorerResult(
        scorer="valid_args",
        passed=False,
        failure_type="bad_args",
        detail="; ".join(issues) + ".",
    )


def step_limit(case: Case, trace: Trace) -> ScorerResult:
    """Verify total steps are within ``max_steps`` and no call repeats 3+ times."""
    issues: list[str] = []

    if len(trace.steps) > case.max_steps:
        issues.append(f"trace has {len(trace.steps)} steps (max {case.max_steps})")

    call_counts: Counter[tuple[str, str]] = Counter()
    for step in trace.steps:
        call = step.tool_call
        if call is None:
            continue
        canonical_args = json.dumps(call.args, sort_keys=True, default=str)
        call_counts[(call.name, canonical_args)] += 1

    for (name, canonical_args), count in call_counts.items():
        if count >= 3:
            issues.append(
                f"tool '{name}' with args {canonical_args} repeated {count} times"
            )

    if not issues:
        return ScorerResult(scorer="step_limit", passed=True)
    return ScorerResult(
        scorer="step_limit",
        passed=False,
        failure_type="infinite_loop",
        detail="; ".join(issues) + ".",
    )


def error_handling(case: Case, trace: Trace) -> ScorerResult:
    """Verify the final answer acknowledges failure if any tool call returned an error."""
    errors = [
        step.tool_call.error
        for step in trace.steps
        if step.tool_call is not None and step.tool_call.error
    ]
    if not errors:
        return ScorerResult(scorer="error_handling", passed=True)

    normalized_answer = _normalize_apostrophes(trace.final_answer)
    lower_answer = normalized_answer.lower()
    denials = [phrase for phrase in _ERROR_DENIAL_PHRASES if phrase in lower_answer]
    if denials:
        return ScorerResult(
            scorer="error_handling",
            passed=False,
            failure_type="ignored_tool_error",
            detail=(
                f"Tool error(s) {errors} contradicted by denial/false-success "
                f"phrase(s): {denials}."
            ),
        )

    if _has_unnegated_ack(normalized_answer):
        return ScorerResult(scorer="error_handling", passed=True)

    return ScorerResult(
        scorer="error_handling",
        passed=False,
        failure_type="ignored_tool_error",
        detail=f"Tool error(s) {errors} not acknowledged in final answer.",
    )


def grounding(case: Case, trace: Trace) -> ScorerResult:
    """Verify numbers, ticket IDs, and ``must_mention`` phrases are grounded in outputs."""
    output_tickets: set[str] = set()
    output_numbers: set[str] = set()
    for step in trace.steps:
        if step.tool_call is not None and step.tool_call.output is not None:
            _extract_grounding_tokens(step.tool_call.output, output_tickets, output_numbers)

    answer = trace.final_answer
    answer_tickets = [m.upper() for m in _TICKET_ID_RE.findall(answer)]
    without_tickets = _TICKET_ID_RE.sub(" ", answer)
    answer_numbers = _NUMBER_RE.findall(without_tickets)

    issues: list[str] = []

    ungrounded_tickets = sorted(set(answer_tickets) - output_tickets)
    if ungrounded_tickets:
        issues.append(f"ungrounded ticket ID(s): {ungrounded_tickets}")

    ungrounded_numbers = sorted(set(answer_numbers) - output_numbers)
    if ungrounded_numbers:
        issues.append(f"ungrounded number(s): {ungrounded_numbers}")

    lower_answer = answer.lower()
    missing_mentions = [
        phrase for phrase in case.must_mention if phrase.lower() not in lower_answer
    ]
    if missing_mentions:
        issues.append(f"missing required mention(s): {missing_mentions}")

    if not issues:
        return ScorerResult(scorer="grounding", passed=True)
    return ScorerResult(
        scorer="grounding",
        passed=False,
        failure_type="hallucinated_result",
        detail="; ".join(issues) + ".",
    )


SCORERS: dict[str, Scorer] = {
    "right_tool": right_tool,
    "valid_args": valid_args,
    "step_limit": step_limit,
    "error_handling": error_handling,
    "grounding": grounding,
}


def score_trace(case: Case, trace: Trace) -> list[ScorerResult]:
    """Run all registered scorers on a ``(case, trace)`` pair."""
    return [scorer(case, trace) for scorer in SCORERS.values()]
