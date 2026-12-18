# AGENTS.md: rules for every coding agent on this repo

Read SPEC.md first. It is the contract. If code and SPEC disagree, ask the human; do not improvise.

## Project goal
AgentProof is a framework-agnostic evaluation and reliability toolkit for tool-using AI agents.
Build it as production-quality, portfolio-grade software: clean, tested, documented, reproducible.

## Coding standards
- Python 3.12, type hints everywhere, pydantic v2 models for all data.
- Dependencies: pydantic, typer, pytest. Ask before adding any other.
- Runs offline and deterministically by default (no API keys, no network, fixed seeds).
- Scorers are pure functions: `(Case, Trace) -> ScorerResult`. No I/O inside scorers.
- Keep modules small and focused; follow the layout in SPEC.md.
- Do not rename schema fields without updating SPEC.md in the same commit.
- Clear docstrings on public functions; meaningful error messages.

## Workflow
- One git branch per task (`feat/schema`, `feat/scorers`, ...). Small commits, clear messages.
- Never edit files another agent is working on. Check with the human first.
- After each task: run `pytest` and `uv run agentproof run --bugs none`. Do not report done if either fails.
- The human approves every merge to `main`.

## Role split
- **Antigravity (builder):** implement features per SPEC.md, in this order:
  1. schema.py, tools.py, helpdesk.py
  2. scorers.py, runner.py, cli.py, data/cases.jsonl
  3. bug injection and the `--bugs all` detection table
  4. report.py and README
- **Codex (tester/reviewer):** write pytest tests (positive and negative per scorer, plus an
  end-to-end test for `--bugs all`), cover edge cases, and review diffs for SPEC violations.
  Do not change production code; leave a note for the human instead.
- **Claude (architect, via the human):** spec changes, scorer logic, rubric design, failure analysis.

## Definition of done
See the end of SPEC.md.

- Work directly on `main`. Do not create branches unless asked.

## Commits and security
- After each completed build step with passing tests, commit with a clear message and push to origin main.
- Never commit secrets or sensitive data: API keys, tokens, passwords, `.env` files, credentials, personal data, or private file paths. Use environment variables and commit only a `.env.example` with placeholder values.
- Before every commit, run `git status` and `git diff --staged`. If anything sensitive appears, unstage it and add it to `.gitignore`.
- Never use `git add -f` to override `.gitignore`, and never force-push.