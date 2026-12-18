"""Pydantic v2 data models for AgentProof traces, cases, and scorer results."""

from typing import Any

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """A single tool invocation recorded during an agent run."""

    name: str
    args: dict[str, Any]
    output: dict[str, Any] | None = None
    error: str | None = None


class Step(BaseModel):
    """One step in an agent execution trajectory."""

    index: int
    tool_call: ToolCall | None = None
    thought: str | None = None
    latency_ms: float = 0.0
    tokens: int = 0
    cost_usd: float = 0.0


class Trace(BaseModel):
    """Full trajectory produced by running an agent on a case."""

    case_id: str
    steps: list[Step]
    final_answer: str


class Case(BaseModel):
    """An evaluation case specifying input and trajectory expectations."""

    id: str
    input: str
    expected_tools: list[str]
    expected_args: dict[str, dict[str, Any]]
    must_mention: list[str] = Field(default_factory=list)
    max_steps: int = 6


class ScorerResult(BaseModel):
    """Outcome of running a single scorer against a (Case, Trace) pair."""

    scorer: str
    passed: bool
    failure_type: str | None = None
    detail: str = ""


class CaseResult(BaseModel):
    """Aggregated scorer results for a single evaluation case."""

    case_id: str
    results: list[ScorerResult]
    passed: bool
