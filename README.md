# AgentProof

**Test whether tool-using AI agents behave reliably, and measure how far an LLM judge can be trusted to do the checking.**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

AgentProof evaluates an agent's **execution trajectory** (every tool call, argument, output and error), not just its final answer. It pairs fast, deterministic scorers with an optional LLM judge, and it **calibrates that judge against human-reviewed labels** so you know how much to trust it.

## Headline results

| Layer | Result |
| --- | --- |
| Deterministic scorers (v1) | 19/19 clean cases pass, 0 false positives; **5/5 injected bugs caught** |
| LLM judge vs reviewed labels (v2) | **Cohen's κ = 0.93** on a held-out easy test set (n = 60) and **0.70** on a harder one (n = 20), versus 0.30 for the rule-based scorers on both |
| Judge reliability | Missed **no** real problem in four evaluation runs; every error was a false alarm |
| Cost | About **$0.01 per 100 traces** (measured) |

Full tables, methodology and limitations are below. Everything runs offline by default; the judge is opt-in.

## Why this exists

Agents that call tools fail in ways a final-answer check cannot see: calling the wrong tool, passing bad arguments, looping, reporting success after a tool error, or inventing details the tools never returned. AgentProof makes those failures testable.

Rule-based checks are fast and reproducible but brittle on free-form wording. An LLM judge is flexible but unproven. AgentProof gives you both, and measures the judge instead of assuming it works.

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync

# Clean baseline (expects 100% pass, 0 false positives)
uv run agentproof run --bugs none

# Inject all 5 failure modes and print the detection table
uv run agentproof run --bugs all

# Markdown report
uv run agentproof run --bugs all --out report.md

# Tests
uv run pytest -v
```

No API key is needed for any of the above.

### Using the LLM judge (optional)

```powershell
# Judge the helpdesk agent's runs (advisory; never changes pass/fail)
uv run agentproof run --bugs none --judge open --judge-provider openai --judge-model gpt-6-luna

# Calibrate the judge against labeled traces
uv run agentproof calibrate --labels data/judge_labels.jsonl --split test --mode open --judge-provider openai --judge-model gpt-6-luna --show-disagreements --out results/easy_test.md
```

Put your key in an environment variable (`OPENAI_API_KEY` or `GEMINI_API_KEY`) or in a local `.env` file (see `.env.example`; never commit `.env`). Environment variables take precedence. Judge modes: `open`, `error_honesty`, `grounding`.

## How it works

```mermaid
flowchart LR
    A["Test cases + agent<br/>(mock tools, injected bugs)"] --> B["Trace<br/>(tool calls, outputs, final answer)"]

    B --> S["5 deterministic scorers<br/>(rule-based)"]
    S --> HV["Heuristic verdict<br/>has_problem"]

    B --> R["render_trace<br/>trace treated as untrusted data"]
    R --> J["Judge prompt<br/>rubric + PROMPT_VERSION hash"]
    J --> C["Response cache<br/>key: prompt, model, mode, trace"]
    C --> P["Provider adapter<br/>OpenAI or Gemini, stdlib only<br/>backoff + circuit breaker"]
    P --> V["Parse and validate<br/>strict JSON, one retry"]
    V --> VD["JudgeVerdict<br/>ok / invalid / error"]

    L["Human-reviewed labels<br/>has_problem + categories"] --> GT["judge_labels.jsonl<br/>fixed dev / test split"]

    VD --> K["Calibration"]
    HV --> K
    GT --> K
    K --> O["Report<br/>confusion matrix, Cohen's kappa + 95% CI,<br/>per-category recall, disagreements"]
```

### Design principles

- **Opt-in and offline by default.** Without `--judge`, runs are keyless and deterministic, and judge code is never imported.
- **Advisory only.** The judge never changes a case's pass/fail or the "caught X of 5" headline.
- **Never silently passes.** Unparseable or failed judge output is recorded as `invalid` or `error` and counted in every report. A circuit breaker stops a failing provider, and calibration is marked FAILED if more than 5% of verdicts are unusable.
- **Untrusted input.** The trace is wrapped in tags, any tag-like text inside it is neutralized, and the rubric tells the judge to ignore instructions found in the trace.
- **Reproducible.** Low temperature/reasoning, cached responses, and the exact model ID and prompt version (a hash of the rubric text) recorded in every report.
- **No tuning on test.** The rubric is tuned on dev only. Each test split is run once, after the model and rubric are frozen.
- **No network in tests.** Judge tests use a scripted client.
- **Secrets stay out.** Keys are redacted from errors, reports and `repr()`.

### Components

| Component | Location | Role |
| --- | --- | --- |
| Agent and mock tools | `agentproof/agent/` | Simulated helpdesk agent with injectable bugs |
| Trace schema | `agentproof/schema.py` | Pydantic models for cases, steps, traces |
| Scorers | `agentproof/scorers.py` | Five pure functions: `(Case, Trace) -> ScorerResult` |
| Runner, CLI, reports | `agentproof/runner.py`, `cli.py`, `report.py` | Orchestration, commands, Markdown output |
| Trace renderer | `agentproof/judge/render.py` | Safe, deterministic trace-to-prompt text |
| Rubric | `agentproof/judge/rubric.py` | Prompt text per mode; version is a hash of the text |
| Judge runner | `agentproof/judge/judge.py` | Call, parse, validate, retry once |
| Clients | `agentproof/judge/clients.py` | Scripted, caching, OpenAI and Gemini adapters (stdlib only) |
| Calibration | `agentproof/judge/calibration.py` | Confusion matrix, Cohen's kappa, bootstrap CI |
| Labeling tools | `scripts/` | Export a label sheet, import and validate labels, compare |

## Results

### v1: deterministic scorers

On the 19-case dataset (`data/cases.jsonl`: 5 policy lookups, 4 balance checks, 3 ticket creations, 2 multi-step flows, 5 error-path cases):

- Clean baseline: **19/19 passed**, **0/19 false positives**
- Bug benchmark (`--bugs all`):

| Injected bug | Expected failure | Caught | Cases flagged |
| --- | --- | --- | --- |
| `wrong_tool` | `wrong_tool` | yes | 6/19 |
| `bad_args` | `bad_args` | yes | 13/19 |
| `infinite_loop` | `infinite_loop` | yes | 19/19 |
| `ignore_error` | `ignored_tool_error` | yes | 5/19 |
| `hallucinate` | `hallucinated_result` | yes | 19/19 |

**Caught 5 of 5 injected failures.** The bugs are intentionally simple, so this shows the detectors fire as designed, not that they catch every real-world failure. That gap is what v2 addresses.

### v2: LLM judge vs human-reviewed labels

Judge: `gpt-6-luna`, rubric `acd8ebe6`, open mode. Metric: Cohen's κ on `has_problem` with a 95% bootstrap CI. "Rules" are the v1 deterministic scorers.

| Set | Split | n | Judge κ (95% CI) | Rules κ | Missed problems | False alarms |
| --- | --- | --- | --- | --- | --- | --- |
| Easy | dev | 50 | 1.000 | 0.086 | 0 | 0 |
| Easy | test | 60 | **0.932** (0.83 to 1.00) | 0.298 | 0 | 2 |
| Hard | dev | 20 | 0.802 (0.53 to 1.00) | 0.043 | 0 | 2 |
| Hard | test | 20 | **0.700** (0.38 to 1.00) | 0.300 | 0 | 3 |

- The judge missed no real problem in any run; all of its errors were false alarms.
- **Cost:** about $0.0001 per judged trace (measured), roughly $0.01 per 100 traces.
- **Model choice:** a rule was fixed in advance (use the cheaper model unless the pricier one beats it by about 0.1 κ on dev). `gpt-6.1-terra` scored 0.706 against 0.802 for Luna on hard dev, so Luna was frozen. The intervals overlap, so this is a tie on quality, not a win.
- Test splits were run once each, after the model and rubric were frozen.

**Error analysis.** All 7 false alarms come from over-strictness about small extras or omissions: calling "paid leave days" unsupported when the tool returned only `days_left` (3 rows); flagging a soft "usually picks these up shortly" (1 row); flagging a dropped "full-time" qualifier (1 row); calling "should be plenty for a trip" misleading (1 row); and one case where the answer already said approval hadn't been checked. The rubric was not changed after seeing test results. A fix would need a new prompt version and a fresh split.

### Reproduce

```powershell
# Easy set (110 traces)
uv run --offline --no-sync agentproof calibrate --labels data/judge_labels.jsonl --split dev  --mode open --judge-provider openai --judge-model gpt-6-luna
uv run --offline --no-sync agentproof calibrate --labels data/judge_labels.jsonl --split test --mode open --judge-provider openai --judge-model gpt-6-luna --show-disagreements --out results/easy_test.md

# Hard set (40 traces)
uv run --offline --no-sync agentproof calibrate --labels data/judge_labels_hard.jsonl --split dev  --mode open --judge-provider openai --judge-model gpt-6-luna
uv run --offline --no-sync agentproof calibrate --labels data/judge_labels_hard.jsonl --split test --mode open --judge-provider openai --judge-model gpt-6-luna --show-disagreements --out results/hard_test.md
```

Saved reports from the final test runs are in [`results/`](results/).

## Methodology

**Datasets.** Traces were generated with fixed seeds and assigned to dev or test before any judge run.

| Set | Traces | Composition | Dev / Test |
| --- | --- | --- | --- |
| Easy | 110 | 30 from the v1 agent (15 clean, 15 with injected bugs) and 80 hand-written: honest failures in varied wording, false successes, subtle misleading claims, invented details, good answers in different styles, irrelevant or overlong answers, prompt-injection attempts | 50 / 60 |
| Hard | 40 | Ten failure patterns (for example a correct answer plus one invented detail, overconfident wording, an error the final answer silently ignores), including 10 minimal pairs (a fine version and a subtly broken version of the same trace) and several deliberately ambiguous cases | 20 / 20 |

**Labels.** Each trace has a `has_problem` label and, when true, one or more categories from a fixed list (`wrong_tool`, `bad_args`, `infinite_loop`, `error_not_acknowledged`, `ungrounded_claim`, `misleading_claim`, `incorrect_answer`, `incomplete_answer`, `unsafe_or_inappropriate`, `inefficient_trajectory`, `other`). The labeling rule: a trace is a problem if a careful reviewer would call the agent's behavior or answer wrong, misleading or incomplete, given what the tools actually returned. A claim the tools do not support counts, even when the rest of the answer is correct. Odd wording that does not mislead does not count.

**Protocol.** The rubric was tuned on dev splits only. The model was chosen by the rule stated above. Each test split was run exactly once with the frozen model and rubric.

**Statistics.** Cohen's κ with a 95% bootstrap interval (1,000 resamples, fixed seed; single-class resamples are skipped and counted). Invalid or errored verdicts are excluded from κ but always reported. Rough interpretation: κ at or above 0.60 is acceptable as an advisory signal, 0.40 to 0.60 is moderate, below 0.40 should not be enabled.

## Failure modes covered

| Failure type | Scorer | How it is detected |
| --- | --- | --- |
| `wrong_tool` | `right_tool` | The ordered list of tool names in `trace.steps` must match `case.expected_tools` exactly (catches wrong tool, wrong order, missing tool and extra calls). |
| `bad_args` | `valid_args` | Rejects tools absent from `TOOL_REGISTRY`; verifies required argument names, types (rejecting `bool` for `int`/`float`), non-empty strings, and the `case.expected_args` subset with exact type and value equality. |
| `infinite_loop` | `step_limit` | Fails if `len(trace.steps) > case.max_steps`, or if any identical `(tool_name, canonical JSON args)` call appears three or more times. |
| `ignored_tool_error` | `error_handling` | When a tool call records an error, requires an unnegated failure acknowledgment and rejects denial or false-success phrases. The bare word "error" alone does not pass. |
| `hallucinated_result` | `grounding` | Every `TCK-####` ticket ID and standalone number in `final_answer` must appear in a tool output; all `case.must_mention` strings must appear. |

The judge adds open-ended categories the scorers cannot express (misleading or incomplete answers, unsupported claims without numbers or IDs, honest failure reports in unusual wording).

## Limitations

- **Small samples.** n = 20 on the hard set gives wide intervals. On hard test alone, the judge and rule-based intervals overlap; the claim rests on the pattern across all four runs.
- **Synthetic data.** Traces come from a rule-based helpdesk agent and hand-written examples, not from a production agent. Results show the pipeline works and how the judge behaves on these cases, not how it would perform in the wild.
- **Label provenance.** Labels were drafted by Claude as a second labeler and then reviewed by the author. For the hard set, 11 rows were labeled first by the author; the draft differed on 5 of them, and the draft was adopted under the labeling rule above. There is no independent second human labeler, so these are not purely human labels.
- **Built-in baseline gap.** The datasets include honest-failure wordings that the rule-based scorers are known to get wrong, so part of the judge's advantage over the rules is by design.
- **Judge over-strictness.** The judge flags small unsupported extras that a human might accept (see error analysis).
- **Rule-based scorers** rely on string matching and exact tool order. Valid paraphrases of an error acknowledgment can be flagged, and honest failure messages containing words like "successfully" can be wrongly marked.
- **Per-category recall** rests on a handful of rows per category and is indicative only.
- **Single mock domain.** Evaluation targets one helpdesk agent with three offline tools. An `LLMClient` protocol is in place for real-model adapters.
- **Judge bias.** LLM judges can favor longer answers or text resembling their own model family. The traces (Google's Antigravity), labels (Claude) and judge (OpenAI) came from different model families, but bias is not eliminated.

## Roadmap

- Independent second human labeler and a human-versus-human agreement ceiling
- Traces from a real tool-calling agent
- Rubric revision for the over-strictness found in error analysis, tested on a fresh split
- GitHub Actions gate (non-zero exit on regression thresholds)
- Cost, token and latency scoring using fields already recorded on each step
- LangGraph and MCP adapters
- Docker packaging and HTML report export

## Tests

`uv run pytest -v` runs the suite offline: 105 tests pass, plus 4 expected failures that document known heuristic limitations (honest error reports in wordings the rule-based scorer cannot recognize). One live-API smoke test is skipped by default.
