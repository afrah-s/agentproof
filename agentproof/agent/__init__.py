"""Helpdesk agent package and deterministic mock tools."""

from agentproof.agent.helpdesk import HelpdeskAgent, LLMClient
from agentproof.agent.tools import (
    TOOL_REGISTRY,
    check_leave_balance,
    create_ticket,
    lookup_policy,
)

__all__ = [
    "HelpdeskAgent",
    "LLMClient",
    "TOOL_REGISTRY",
    "check_leave_balance",
    "create_ticket",
    "lookup_policy",
]
