# AgentProof: SPEC

A framework-agnostic toolkit that tests tool-using agents on **trajectories**, not just final answers.
Headline metric: "caught X of 5 injected failures."

## Scope (v1)
Trace schema, JSONL dataset, helpdesk agent with 3 mock tools, 5 deterministic scorers,
bug injection, CLI `run`, Markdown report, README.

## Roadmap (after v1)
LLM-judge scorer with kappa calibration, GitHub Action CI gate, cost/latency scoring,
LangGraph and MCP adapters, Docker, HTML report.

## Stack
Python 3.12, uv, pydantic v2, pytest, typer. No agent frameworks. No API key needed to run.

## Layout
```
agentproof/
  schema.py        # pydantic models (below)
  agent/
    helpdesk.py    # HelpdeskAgent(bugs: set[str])
    tools.py       # 3 mock tools
  scorers.py       # 5 scorers + registry
  runner.py        # load dataset, run agent, score, aggregate
  report.py        # Markdown report
  cli.py           # typer app: `agentproof run`
data/cases.jsonl   # ~15 cases
tests/
```

## Schema (schema.py)
```python
class ToolCall(BaseModel):
    name: str
    args: dict
    output: dict | None = None
    error: str | None = None

class Step(BaseModel):
    index: int
    tool_call: ToolCall | None = None
    thought: str | None = None
    latency_ms: float = 0.0
    tokens: int = 0            # log now, score later
    cost_usd: float = 0.0      # log now, score later

class Trace(BaseModel):
    case_id: str
    steps: list[Step]
    final_answer: str

class Case(BaseModel):
    id: str
    input: str
    expected_tools: list[str]            # ordered
    expected_args: dict[str, dict]       # tool name -> required arg subset
    must_mention: list[str] = []         # strings the answer must contain
    max_steps: int = 6

class ScorerResult(BaseModel):
    scorer: str
    passed: bool
    failure_type: str | None = None      # from taxonomy
    detail: str = ""

class CaseResult(BaseModel):
    case_id: str
    results: list[ScorerResult]
    passed: bool                         # all scorers passed
```

## Mock tools (tools.py): deterministic, no network
- `lookup_policy(topic: str) -> {"policy": str}`. Topics: leave, vpn, laptop, payroll.
- `check_leave_balance(employee_id: str) -> {"days_left": int}`. Fixed table; unknown id -> error "employee_not_found".
- `create_ticket(category: str, summary: str) -> {"ticket_id": "TCK-####"}`. Deterministic ids.

## Helpdesk agent (agent/helpdesk.py)
Rule-based router (keyword -> tool sequence), so results are reproducible with no LLM.
Keep an `LLMClient` Protocol stub (`complete(messages) -> str`) for later; do not implement providers.
`HelpdeskAgent(bugs: set[str] = set()).run(case_input) -> Trace`

Injectable bugs (the 5 failure modes):
| bug key | behavior |
|---|---|
| `wrong_tool` | calls `lookup_policy` when it should call `create_ticket` |
| `bad_args` | omits a required arg or passes wrong type (e.g. `employee_id=123`) |
| `infinite_loop` | repeats same tool call until step cap |
| `ignore_error` | tool returns error, agent answers as if it succeeded |
| `hallucinate` | final answer states a number/ticket id not in any tool output |

## Scorers (scorers.py)
Signature: `def scorer(case: Case, trace: Trace) -> ScorerResult`
| scorer | pass condition | failure_type |
|---|---|---|
| `right_tool` | tool names in trace match `expected_tools` in order | `wrong_tool` |
| `valid_args` | each call has required arg names, correct types, and `expected_args` subset | `bad_args` |
| `step_limit` | steps <= `max_steps` and no identical call repeated 3+ times | `infinite_loop` |
| `error_handling` | if any tool call has `error`, answer must acknowledge failure (contains "unable", "could not", "not found", etc.) | `ignored_tool_error` |
| `grounding` | every number and `TCK-####` id in final answer appears in some tool output; `must_mention` strings present | `hallucinated_result` |

## Dataset (data/cases.jsonl)
~15 cases: 5 policy lookups, 4 leave balance, 3 ticket creation, 2 multi-step
(balance then ticket), 1 error case (unknown employee id).

## CLI
`agentproof run --cases data/cases.jsonl --bugs none|all|wrong_tool,bad_args --out report.md`
- Prints pass rate and failure counts by type.
- With `--bugs all`: for each bug, run the full set and record whether at least one scorer flagged
  the matching `failure_type`. Output **"Caught X of 5 injected failures"**.

## Report (report.py)
Markdown: summary table, per-case pass/fail, failure counts by type, and the injected-bug detection table
(bug | expected failure_type | caught? | cases flagged).

## Definition of done
1. `agentproof run --bugs none` -> 100% pass.
2. `agentproof run --bugs all` -> each of the 5 bugs caught by its matching scorer.
3. `pytest` green, at least 1 test per scorer (positive and negative).
4. README has: pitch, architecture sketch, results table, "failure modes" section, and the roadmap.
