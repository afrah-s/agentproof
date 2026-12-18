"""Optional, advisory LLM-judge package for AgentProof v2.

Lazily imported so v1 runs remain completely offline, keyless, and deterministic.
"""

from agentproof.judge.models import (
    ALL_FINDING_CATEGORIES,
    MODE_ALLOWED_CATEGORIES,
    FindingCategory,
    JudgeFinding,
    JudgeMode,
    JudgeResponse,
    JudgeVerdict,
    LabeledExample,
)

__all__ = [
    "ALL_FINDING_CATEGORIES",
    "MODE_ALLOWED_CATEGORIES",
    "FindingCategory",
    "JudgeFinding",
    "JudgeMode",
    "JudgeResponse",
    "JudgeVerdict",
    "LabeledExample",
]
