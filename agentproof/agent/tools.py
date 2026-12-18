"""Deterministic, offline mock tools for the helpdesk agent."""

import hashlib
from collections.abc import Callable
from typing import Any

POLICIES: dict[str, str] = {
    "leave": (
        "Full-time employees accrue 20 paid leave days per year. "
        "Unused days up to 5 may carry over into the next calendar year."
    ),
    "vpn": (
        "Use the corporate VPN client with SSO and MFA whenever accessing "
        "internal resources from outside the office network."
    ),
    "laptop": (
        "Company laptops are refreshed every 3 years. Report hardware damage "
        "or loss immediately by creating an IT support ticket."
    ),
    "payroll": (
        "Salaries are disbursed on the last business day of each month via "
        "direct deposit. Submit bank detail changes 5 business days prior."
    ),
}

LEAVE_BALANCES: dict[str, int] = {
    "E101": 12,
    "E102": 5,
    "E103": 18,
    "E104": 0,
    "E105": 9,
}

TOOL_SCHEMAS: dict[str, dict[str, type]] = {
    "lookup_policy": {"topic": str},
    "check_leave_balance": {"employee_id": str},
    "create_ticket": {"category": str, "summary": str},
}


def lookup_policy(topic: str) -> dict[str, str]:
    """Return the company policy text for a given topic.

    Supported topics: ``leave``, ``vpn``, ``laptop``, ``payroll``.
    """
    if not isinstance(topic, str):
        return {"error": "invalid_topic"}
    key = topic.strip().lower()
    if key not in POLICIES:
        return {"error": "policy_not_found"}
    return {"policy": POLICIES[key]}


def check_leave_balance(employee_id: str) -> dict[str, Any]:
    """Return the remaining paid leave days for an employee ID.

    Unknown IDs return ``{"error": "employee_not_found"}``.
    """
    if not isinstance(employee_id, str):
        return {"error": "employee_not_found"}
    key = employee_id.strip().upper()
    if key not in LEAVE_BALANCES:
        return {"error": "employee_not_found"}
    return {"days_left": LEAVE_BALANCES[key]}


def create_ticket(category: str, summary: str) -> dict[str, str]:
    """Create a support ticket with a deterministic ``TCK-####`` identifier."""
    if not isinstance(category, str) or not isinstance(summary, str):
        return {"error": "invalid_ticket_args"}
    normalized = f"{category.strip().lower()}:{summary.strip().lower()}"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    ticket_num = int(digest[:8], 16) % 10000
    return {"ticket_id": f"TCK-{ticket_num:04d}"}


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_policy": lookup_policy,
    "check_leave_balance": check_leave_balance,
    "create_ticket": create_ticket,
}
