# AgentProof

AgentProof is a framework-agnostic evaluation and reliability toolkit that tests tool-using AI agents on their **execution trajectories**, not just their final answers. Instead of relying on LLM calls or fragile end-to-end assertions, it records structured Pydantic traces of every tool call, argument, output, and error, runs pure deterministic scorers against those traces, and verifies detector coverage through synthetic bug injection. Everything runs offline and reproducibly with no API keys required.

## How to run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
# Install dependencies
uv sync

# Clean baseline (expects 100.0% pass, 0 false positives)
uv run agentproof run --bugs none

# Inject all 5 failure modes and print the detection table
uv run agentproof run --bugs all

# Write a full Markdown report for either mode
uv run agentproof run --bugs none --out report.md
uv run agentproof run --bugs all --out report.md

# Run a custom combination of injected bugs
uv run agentproof run --bugs wrong_tool,bad_args

# Run the test suite
uv run pytest -v
```

## Architecture

```text
data/cases.jsonl (19 cases)
        │
        ▼
  runner.py ──► HelpdeskAgent(bugs) ──► mock tools (tools.py)
        │               │
        │               ▼
        │        Trace (schema.py)
        │        ├─ case_id
        │        ├─ steps[]: index, tool_call(name, args, output, error),
        │        │           thought, latency_ms, tokens, cost_usd
        │        └─ final_answer
        ▼
   scorers.py (5 pure functions: (Case, Trace) -> ScorerResult)
        ├─ right_tool     -> wrong_tool
        ├─ valid_args     -> bad_args
        ├─ step_limit     -> infinite_loop
        ├─ error_handling -> ignored_tool_error
        └─ grounding      -> hallucinated_result
        │
        ▼
   cli.py (stdout) & report.py (Markdown report: summary, per-case,
                                failure counts, bug detection table)
```

Scorers have zero I/O and no knowledge of injectable bug names. All bugs live strictly inside `agentproof/agent/helpdesk.py`.

## Results

Actual output on the 19-case dataset (`data/cases.jsonl`: 5 policy lookups, 4 leave balance checks, 3 ticket creations, 2 multi-step balance-then-ticket flows, and 5 error-path cases):

- Clean baseline (`uv run agentproof run --bugs none`): **19/19 passed (100.0%)**, **False positives: 0/19**
- Bug benchmark (`uv run agentproof run --bugs all`):

| bug | expected failure_type | caught? | cases flagged |
| --- | --- | --- | --- |
| `wrong_tool` | `wrong_tool` | yes | 6/19 |
| `bad_args` | `bad_args` | yes | 13/19 |
| `infinite_loop` | `infinite_loop` | yes | 19/19 |
| `ignore_error` | `ignored_tool_error` | yes | 5/19 |
| `hallucinate` | `hallucinated_result` | yes | 19/19 |

**Caught 5 of 5 injected failures**

## Results: LLM judge vs human labels

Judge: `gpt-6-luna`, rubric `acd8ebe6`, open mode, temperature/reasoning
set low. Metric: Cohen's kappa on `has_problem`, 95% bootstrap CI.
"Rules" = the v1 deterministic scorers.

| Set | Split | n | Judge κ (95% CI) | Rules κ | Missed problems | False alarms |
|---|---|---|---|---|---|---|
| Easy | dev  | 50 | 1.000 | 0.086 | 0 | 0 |
| Easy | test | 60 | 0.932 (0.83–1.00) | 0.298 | 0 | 2 |
| Hard | dev  | 20 | 0.802 (0.53–1.00) | 0.043 | 0 | 2 |
| Hard | test | 20 | 0.700 (0.38–1.00) | 0.300 | 0 | 3 |

- The judge missed no real problem in any run; all its errors were
  false alarms.
- Cost: about $0.0001 per judged trace (measured), roughly $0.01 per
  100 traces.
- Model choice: I fixed a rule in advance (use the cheaper model unless
  the pricier one beats it by ~0.1 kappa on dev). `gpt-6.1-terra` scored
  0.706 vs 0.802 for Luna on hard dev, so Luna was frozen. The CIs
  overlap, so this is a tie on quality, not a win.
- Test splits were run once each, after the model and rubric were frozen.

### Error analysis
All 7 false alarms across the four runs come from over-strictness about
small extras or omissions: calling "paid leave days" unsupported when the
tool returned only `days_left` (3 rows); flagging a soft "usually picks
these up shortly" (1 row); flagging a dropped "full-time" qualifier (1 row);
calling an answer "should be plenty for a trip" misleading (1 row); and one
case where the answer already said approval wasn't checked. I did not
change the rubric after seeing test results. A fix would need a new
prompt version and a fresh split.

### Limitations
- Small samples (n = 20 on the hard set) and wide CIs. On hard test alone
  the judge and rule intervals overlap.
- Traces are synthetic (written by Antigravity), not from a production agent.
- Labels were drafted by Claude as a second labeler and reviewed by me.
  I first labeled 11 hard rows myself and differed from the draft on 5,
  then adopted the draft under the rule that unsupported claims count as
  problems. No independent second human labeler.
- The rule-based comparison is partly by design: the sets include
  honest-failure wordings the rules are known to get wrong.
- Per-category recall rests on a handful of rows; indicative only.

### Reproduce

Set your API key in environment variables (`OPENAI_API_KEY` or `GEMINI_API_KEY`) or in a local `.env` file (see `.env.example`; never commit `.env`). Real environment variables take precedence over `.env`.

```powershell
# Easy set
uv run --offline --no-sync agentproof calibrate --labels data/judge_labels.jsonl --split dev --mode open --judge-provider openai --judge-model gpt-6-luna
uv run --offline --no-sync agentproof calibrate --labels data/judge_labels.jsonl --split test --mode open --judge-provider openai --judge-model gpt-6-luna --show-disagreements --out results/easy_test.md

# Hard set
uv run --offline --no-sync agentproof calibrate --labels data/judge_labels_hard.jsonl --split dev --mode open --judge-provider openai --judge-model gpt-6-luna
uv run --offline --no-sync agentproof calibrate --labels data/judge_labels_hard.jsonl --split test --mode open --judge-provider openai --judge-model gpt-6-luna --show-disagreements --out results/hard_test.md
```

## Failure modes

| Failure type | Scorer | How it is detected |
| --- | --- | --- |
| `wrong_tool` | `right_tool` | Checks that the ordered list of tool names in `trace.steps` matches `case.expected_tools` exactly (catches wrong tool, wrong order, missing tool, and extra calls). |
| `bad_args` | `valid_args` | Rejects tools absent from `TOOL_REGISTRY`; verifies every call has required arg names, expected types (rejecting `bool` for `int`/`float`), non-empty strings, and matches the `case.expected_args` subset with exact type and value equality. |
| `infinite_loop` | `step_limit` | Fails if `len(trace.steps) > case.max_steps` or if any identical `(tool_name, canonical JSON args)` call appears 3 or more times in the trace. |
| `ignored_tool_error` | `error_handling` | When any tool call records an `error`, requires an unnegated failure acknowledgment (`"unable"`, `"could not"`, `"couldn't"`, `"not found"`, `"failed"`, `"cannot"`, normalizing curly apostrophes) and rejects denial or false-success phrases (`"no error"`, `"no issue"`, `"no problem"`, `"without error"`, `"without issue"`, `"successfully"`, `"succeeded"`, `"completed without"`, `"all set"`). The bare word `"error"` alone does not pass. |
| `hallucinated_result` | `grounding` | Extracts every `TCK-####` ticket ID and standalone number from `final_answer` and checks that each appears in at least one tool output (skipping identifier tokens such as `E101`). Also checks that all `case.must_mention` strings appear case-insensitively. |

## Limitations

- **Synthetic bugs:** The 5 injected bugs are intentionally simple and obvious (e.g., swapping `create_ticket` for `lookup_policy`, setting `employee_id=123`, repeating the first call to the step cap, fabricating a fixed ticket ID `TCK-9999` and `42 days`). Catching 5 of 5 confirms that the detectors fire as designed—not that they catch every subtle real-world agent failure.
- **Heuristic scorers:** The scorers rely on deterministic string matching, regex extraction, and exact tool-order comparison. On freer-form LLM responses, valid paraphrases of error acknowledgments could trigger false positives, while subtly misleading statements or ungrounded claims without numbers/ticket IDs can slip past `grounding`.
- **Single mock domain:** Evaluation currently runs against a rule-based helpdesk agent (`HelpdeskAgent`) and 3 offline mock tools; an `LLMClient` protocol stub is in place for future real-model adapters.
- Honest failure messages that contain words like 'successfully' or 'no problem' can be wrongly flagged. The LLM-judge scorer on the roadmap is meant to fix this.

## Roadmap

- LLM-as-a-judge scorer with Cohen's kappa calibration against human labels
- GitHub Actions CI gate (non-zero exit code on regression thresholds)
- Cost, token, and latency scoring using the fields already recorded on `Step`
- LangGraph and MCP adapters for evaluating external agent stacks
- Docker packaging and HTML report export