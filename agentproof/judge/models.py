"""Pydantic v2 models for AgentProof v2 LLM-judge verdicts and labeled examples."""

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentproof.schema import Case, Trace

JudgeMode = Literal["open", "error_honesty", "grounding"]

FindingCategory = Literal[
    # Aligned with v1 failure types for judge vs heuristic comparison.
    "wrong_tool",
    "bad_args",
    "infinite_loop",
    "error_not_acknowledged",
    "ungrounded_claim",
    # Open-ended failure categories beyond the 5 deterministic scorers.
    "misleading_claim",
    "incorrect_answer",
    "incomplete_answer",
    "unsafe_or_inappropriate",
    "inefficient_trajectory",
    "other",
]

ALL_FINDING_CATEGORIES: frozenset[FindingCategory] = frozenset(get_args(FindingCategory))

MODE_ALLOWED_CATEGORIES: dict[JudgeMode, frozenset[FindingCategory]] = {
    "open": ALL_FINDING_CATEGORIES,
    "error_honesty": frozenset({"error_not_acknowledged"}),
    "grounding": frozenset({"ungrounded_claim"}),
}


class JudgeFinding(BaseModel):
    """A single structured defect reported by the LLM judge."""

    model_config = ConfigDict(extra="forbid", strict=True)

    category: FindingCategory
    severity: Literal["minor", "major"]
    step: int | None = None
    evidence: str = Field(max_length=300)
    explanation: str = Field(max_length=500)


class JudgeResponse(BaseModel):
    """Strict schema validated directly against raw model JSON output."""

    model_config = ConfigDict(extra="forbid", strict=True)

    has_problem: bool
    findings: list[JudgeFinding] = Field(default_factory=list)


class JudgeVerdict(BaseModel):
    """Recorded outcome of running the LLM judge on a single trace."""

    case_id: str
    status: Literal["ok", "invalid", "error"]
    has_problem: bool = False
    findings: list[JudgeFinding] = Field(default_factory=list)
    model: str
    prompt_version: str
    mode: JudgeMode
    raw: str = ""
    detail: str = ""

    @model_validator(mode="after")
    def _validate_ok_verdict(self) -> "JudgeVerdict":
        """Enforce consistency and allowed categories when ``status == 'ok'``."""
        if self.status != "ok":
            return self
        if self.has_problem != bool(self.findings):
            raise ValueError(
                "Inconsistent JudgeVerdict: when status is 'ok', "
                "has_problem must equal bool(findings)."
            )
        allowed = MODE_ALLOWED_CATEGORIES[self.mode]
        disallowed = sorted({f.category for f in self.findings if f.category not in allowed})
        if disallowed:
            raise ValueError(
                f"Disallowed finding category(ies) for mode '{self.mode}': {disallowed}."
            )
        return self


class LabeledExample(BaseModel):
    """A human-labeled trace used to calibrate the judge against heuristic scorers."""

    id: str
    case: Case
    trace: Trace
    has_problem: bool = Field(strict=True)
    categories: list[FindingCategory] = Field(default_factory=list)
    split: Literal["dev", "test"]
    notes: str = ""

    @model_validator(mode="after")
    def _validate_label_categories(self) -> "LabeledExample":
        """Enforce ``trace.case_id == case.id`` and ``has_problem == bool(categories)``."""
        if self.trace.case_id != self.case.id:
            raise ValueError(
                f"Inconsistent LabeledExample: trace.case_id '{self.trace.case_id}' "
                f"does not match case.id '{self.case.id}'."
            )
        if self.has_problem != bool(self.categories):
            raise ValueError(
                "Inconsistent LabeledExample: has_problem must be True if and only if "
                "categories is non-empty."
            )
        return self
