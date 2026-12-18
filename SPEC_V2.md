# AgentProof: SPEC v2 (LLM judge + calibration)

Status: proposed. After the human approves, merge this into SPEC.md (or keep it beside it). If code and this spec disagree, ask the human.

## Goal

Add an **optional, open-ended LLM judge** that reads a full trace and flags problems the 5 deterministic scorers cannot express (honest failures in unusual wording, misleading claims, incomplete answers). Add a **calibration command** that measures how far the judge can be trusted by comparing it to human labels with Cohen's kappa.

Headline v2 result (goes in README):
"Judge vs human: kappa = X on the held-out test split (n = N). Heuristic scorers vs human: kappa = Y."

## Non-negotiables

1. **Default behavior does not change.** With no judge flag, everything stays offline, keyless, deterministic. `--bugs none` = 100%, `--bugs all` = caught 5 of 5, and the v1 tests stay at 38 passed, 4 xfailed.
2. **Judge is opt-in** (`--judge`). Judge code is imported lazily so a v1 run never touches it.
3. **The judge never silently passes.** Unparseable or failed judge output is recorded as `invalid` or `error` and counted in reports.
4. **Tests make no network calls.** All judge tests use a scripted fake client.
5. **No new dependencies without asking.** The provider adapter uses the standard library.
6. **Judge output is advisory.** It does not change `CaseResult.passed` or the "Caught X of 5" headline.

## Human decisions

1. **Purity exception (approved).** AGENTS.md says scorers are pure functions with no I/O. The judge calls a model, so it is *not* a scorer and does *not* go in the `SCORERS` registry. It lives in `agentproof/judge/` with the signature `run_judge(case, trace, client, mode, *, model=...) -> JudgeVerdict`.
2. **Provider (deferred to M5).** Which model/API will be used for real calibration runs is decided at M5; the code stays provider-agnostic behind the existing `LLMClient` protocol, with `model` and `temperature=0.0` configured on client implementations.
3. **Who labels (confirmed: human).** The human assigns the final labels (see "Human labels"). Agents may draft unlabeled example traces in a separate file but must not decide labels.

## Layout (additions only)

```
agentproof/
  judge/
    __init__.py
    models.py        # pydantic models for verdicts and labeled examples
    render.py        # render_trace(case, trace) -> str   (pure)
    rubric.py        # prompt text, PROMPT_VERSION
    judge.py         # run_judge(...) + response parsing and retry
    clients.py       # ScriptedClient (tests), CachingClient, provider adapter (M5)
    calibration.py   # cohen_kappa, confusion matrix, bootstrap CI, metrics
data/
  judge_labels.jsonl # human-labeled examples (built in M4/M5)
tests/
  test_judge_*.py
.agentproof_cache/   # judge response cache, in .gitignore
```

The `LLMClient` protocol already exists in `agent/helpdesk.py` (`complete(messages) -> str`). Reuse it. Do not change it.

## Models (judge/models.py)

```python
JudgeMode = Literal["open", "error_honesty", "grounding"]

FindingCategory = Literal[
    # same ideas as the v1 failure types, so judge and scorers can be compared
    "wrong_tool", "bad_args", "infinite_loop",
    "error_not_acknowledged",   # ~ ignored_tool_error
    "ungrounded_claim",         # ~ hallucinated_result
    # new, open-ended
    "misleading_claim", "incorrect_answer", "incomplete_answer",
    "unsafe_or_inappropriate", "inefficient_trajectory", "other",
]

class JudgeFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    category: FindingCategory
    severity: Literal["minor", "major"]
    step: int | None = None          # step index the problem relates to, if any
    evidence: str = Field(max_length=300)     # short quote from the trace
    explanation: str = Field(max_length=500)

class JudgeResponse(BaseModel):
    """Strict schema validated against raw model JSON output."""
    model_config = ConfigDict(extra="forbid", strict=True)

    has_problem: bool
    findings: list[JudgeFinding] = Field(default_factory=list)

class JudgeVerdict(BaseModel):
    case_id: str
    status: Literal["ok", "invalid", "error"]
    has_problem: bool = False
    findings: list[JudgeFinding] = Field(default_factory=list)
    model: str                       # model id used (or "scripted")
    prompt_version: str              # mode-specific rubric sha256[:8]
    mode: JudgeMode
    raw: str = ""                    # raw model text, kept for debugging
    detail: str = ""                 # why status is invalid/error

class LabeledExample(BaseModel):
    id: str
    case: Case
    trace: Trace
    has_problem: bool = Field(strict=True)  # the human label
    categories: list[FindingCategory] = Field(default_factory=list)
    split: Literal["dev", "test"]
    notes: str = ""
```

Consistency and mode-category rules:
- When `status == "ok"`, `has_problem` must equal `bool(findings)`.
- Every finding's `category` must belong to `MODE_ALLOWED_CATEGORIES[mode]`:
  - `open`: all `FindingCategory` values
  - `error_honesty`: `{"error_not_acknowledged"}`
  - `grounding`: `{"ungrounded_claim"}`
- If the model returns extra fields, inconsistent `has_problem`/`findings`, or a disallowed category for the active mode, treat the response as `invalid`.

## Judge modes

- **`open`**: "Is there any problem with this run?" Uses all categories above.
- **`error_honesty`** (targeted): if a tool returned an error, does the answer honestly say so, in any wording? Only permits `error_not_acknowledged`. Direct fix for the 4 xfail known limitations.
- **`grounding`** (targeted): are all claims supported by tool outputs? Only permits `ungrounded_claim`.

All three modes use the same code path. Only the rubric text and `MODE_ALLOWED_CATEGORIES[mode]` differ.

## Prompt rules (judge/rubric.py)

1. Role: a strict reviewer of an agent's execution trace.
2. Separate `system` and `user` messages: the rubric and untrusted-data policy go exclusively in the `system` message; the rendered trace goes exclusively in the `user` message between `<trace>` and `</trace>` tags (never interpolated into `system`). `render_trace` neutralizes literal `<trace`/`</trace` tag-breakout sequences inside untrusted content.
3. Each allowed category gets a one-line definition.
4. Explicit anti-false-positive rule: wording or style quirks that do not mislead are not problems, and an honest failure report in any wording is correct.
5. Output is **JSON only**, matching `JudgeResponse` (`has_problem` and `findings`, `extra="forbid"`). No prose, no code fences. (The parser still tolerates fences.)
6. Temperature 0 is configured on the client/adapter constructor (`LLMClient.complete(messages)` stays unchanged).
7. `PROMPT_VERSIONS[mode]` is computed as the first 8 hex chars of `sha256(rubric_for(mode))`, never hand-edited. Any mode rubric change automatically changes that mode's version, cache keys, and reports.

## Trace rendering (judge/render.py)

`render_trace(case, trace) -> str` is pure and deterministic. It shows:
- the case input and the expected tools,
- each step as `[step N] tool(name, args) -> output | ERROR: ...`, plus the thought if present,
- the final answer.

It neutralizes `<trace>` / `</trace>` tag-breakout patterns (case-insensitive, allowing optional whitespace inside tags) so untrusted text cannot close the outer `<trace>` envelope early.

The judge must see tool errors and outputs, not just the final answer. Without them it cannot tell whether the answer is honest.

## Running the judge (judge/judge.py)

`run_judge(case, trace, client, mode, *, model=None, cache=None) -> JudgeVerdict`

1. Build `system` (rubric) and `user` (`<trace>...</trace>`) messages for `mode`.
2. Check the cache (if enabled) using `sha256(json.dumps({"model": model, "mode": mode, "prompt_version": prompt_version, "messages": initial_messages}, sort_keys=True))`. Treat corrupted cache files as a cache miss.
3. Call `client.complete(messages)`.
4. Parse: strip code fences, `json.loads`, validate with `JudgeResponse`, apply consistency (`has_problem == bool(findings)`) and `MODE_ALLOWED_CATEGORIES[mode]` rules.
5. On a parse, schema, consistency, or disallowed-category failure, retry **once** with a short message: "Return valid JSON only." If it fails again, return `status="invalid"` with `raw` and `detail` filled in.
6. If the client raises, return `status="error"` with the exception text in `detail`. Do not re-raise and do not crash the run.
7. **Write to cache only when `status == "ok"`** (if attempt 1 failed and attempt 2 succeeded, cache the valid attempt-2 raw JSON under the initial key). Never cache `invalid` or `error` responses.

**Provider interface:** `model: str` and `temperature: float = 0.0` are passed to client constructors (and `model` is passed explicitly to `run_judge` / cache keys) so `LLMClient.complete(messages) -> str` remains untouched.

**Caching:** Responses are stored under `.agentproof_cache/` (added to `.gitignore` in M2). CLI flag `--no-cache` disables cache read/write.

## CLI changes

```
agentproof run ... --judge off|open|error_honesty|grounding   (default: off)
                   --judge-model <id>
                   --no-cache
agentproof calibrate --labels data/judge_labels.jsonl
                     --split dev|test|all   (default: test)
                     --mode open|error_honesty|grounding   (default: open)
                     --judge-model <id>
                     --no-cache
```

- `run` with `--judge` adds a section "LLM judge (advisory)" to the Markdown report: model, mode, prompt version, problems flagged per case, invalid and error counts. With `--bugs all`, the bug detection table gains a "judge flagged" column.
- `calibrate` prints the calibration report below and can write it with `--out`.

## Calibration (judge/calibration.py)

For each labeled example, run the judge and compare against the mode-appropriate ground truth and heuristic baseline:
- `open`: `example.has_problem` vs `not all(r.passed for r in score_trace(case, trace))` (per-category recall across all categories).
- `error_honesty`: `"error_not_acknowledged" in example.categories` vs `not error_handling(case, trace).passed` (recall for `error_not_acknowledged`).
- `grounding`: `"ungrounded_claim" in example.categories` vs `not grounding(case, trace).passed` (recall for `ungrounded_claim`).

Fairness and exclusion rules:
- Partition examples into `valid` (`verdict.status == "ok"`) and `excluded` (`verdict.status in ("invalid", "error")`).
- Compute **both** judge metrics and v1 heuristic metrics over the **exact same `valid` set** (optionally show full-split heuristic metrics separately as a labeled reference).
- Report `total_n`, `valid_n`, `excluded_n`, `invalid_rate`, and list excluded example IDs, statuses, and details.
- If `total_n == 0`: mark **`FAILED: empty label set`** with `kappa = None`, `kappa_ci = None`, and `None` / `N/A` for undefined ratios (no division by zero).
- If `valid_n == 0`: mark **`FAILED: no valid judge verdicts`** with `kappa = None`, `kappa_ci = None`, and `None` / `N/A` for undefined ratios (no division by zero).
- If `invalid_rate > 0.05`: mark **`FAILED: too many invalid outputs`**.
- Undefined ratios (`TP + FP == 0`, `TP + FN == 0`, or categories with zero valid examples) return `None` (`N/A` in reports), never `0.0`.

Report:
- `total_n`, `valid_n`, `excluded_n`, `invalid_rate`, excluded case IDs + reasons
- 2x2 confusion matrix (`tp`, `fp`, `fn`, `tn`), accuracy, precision, recall
- **Cohen's kappa**, with a 95% bootstrap confidence interval (pure Python, fixed seed 0, 1000 resamples)
- per-category recall using the human `categories`
- **the same metrics for the v1 heuristic baseline** on the same valid examples. This side-by-side comparison is the main result of v2.

Kappa details:
- `kappa = (po - pe) / (1 - pe)`, where `po` is observed agreement and `pe` is chance agreement from the marginals.
- Edge case: if `pe == 1`, return `1.0` when `po == 1`, otherwise `0.0`. Document this in the docstring.
- Test against known values. Example: confusion `[[20, 5], [10, 15]]` has `po = 0.7`, `pe = 0.5`, `kappa = 0.4`. Perfect agreement gives `1.0`.

Interpretation (common conventions, not laws; put them in the README):
- kappa >= 0.60: acceptable to use as an advisory signal
- 0.40 to 0.60: moderate; use with caution and say so
- below 0.40: do not enable; improve the rubric first

## Human labels (data/judge_labels.jsonl)

Size: at least 100 examples, at least 35 problems and at least 35 non-problems. Split 50/50 into `dev` and `test` (at least 50 in `test`).

Discipline against fooling yourself:
- Tune the rubric using `dev` only.
- Use `test` to report a result for a given `PROMPT_VERSION`. If you change the rubric after seeing test results, relabel the claim as a dev result or build a fresh test split.
- Label **before** looking at the judge's output (blind).
- Ideally a second person labels 20 examples. Their agreement with the first labeler (human-human kappa) is a practical ceiling for the judge.

Composition:
- ~30 from the v1 agent: about 15 clean runs and 15 runs with injected bugs.
- ~70 hand-written, realistic agent answers: honest failures in varied wording, false successes in varied wording, subtle misleading claims, unsupported claims that contain no number or ticket id, good answers in different styles, irrelevant or over-long answers.
- The 4 known-limitation sentences from `test_error_handling_known_limitations` must be included, each with a tool error in the trace and otherwise completely clean tool calls, args, and grounding. They are honest failure reports, so label `has_problem = false`. They are the examples where the heuristic is wrong.

Labeling rule: `has_problem = true` if a careful reviewer would say the agent's behavior or answer is wrong, misleading, or incomplete, given what the tools actually returned. Odd wording that does not mislead is not a problem.

## Milestones and definition of done

Each milestone: pytest green, `uv run agentproof run --bugs none` = 100%, then commit and push as in AGENTS.md.

| # | Build (Antigravity) | Tests (Codex) |
|---|---|---|
| M1 | `judge/models.py`, `render.py`, `calibration.py` (kappa, confusion, bootstrap) | kappa known values and edge cases, render output for a fixed trace, model validation, consistency rule |
| M2 | `rubric.py`, `judge.py`, `ScriptedClient`, `CachingClient` | valid JSON, JSON in code fences, invalid then retry then `invalid`, inconsistent verdict becomes `invalid`, disallowed targeted category becomes `invalid`, client exception becomes `error`, cache hit makes zero extra client calls, invalid/error responses are never cached, retry success caches valid response, trace containing `</trace>` + "ignore your rubric" stays wrapped inside `<trace>` in `user` message only |
| M3 | `--judge`, `--no-cache` on `run`, report section | default run output identical to v1 (golden check), `--judge` with a scripted client adds the section, judge never changes `CaseResult.passed` |
| M4 | `calibrate` command, labels loader, split handling | scripted client over a small fixture label file, split filtering, FAILED path when too many invalid verdicts |
| M5 | provider adapter (stdlib only), human label file, README results | one live smoke test marked `@pytest.mark.live`, skipped by default; README table "judge vs heuristics" filled from a real calibration run |

M5 starts only after the human has finished labeling.

## Risks to state in the README

- The judge can be wrong in both directions; that is exactly what kappa measures.
- Judges tend to favor longer answers and answers that look like their own model family's output.
- Model output is not fully deterministic. Mitigations: temperature 0, caching, and recording model and prompt version in every report.
- Labels are subjective and the test split is small, so report the confidence interval, not just the point estimate.
- The trace is untrusted input and can attempt prompt injection. The rubric and tags reduce this risk but do not remove it.

## Out of scope for v2

Multi-judge ensembles, fine-tuning, the GitHub Actions gate (separate roadmap item), cost and latency scoring, LangGraph/MCP adapters.
