"""Offline CLI and report integration tests for advisory judging."""

import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

import agentproof.cli as cli
from agentproof.judge.eval_run import run_bug_benchmark_with_judge, run_suite_with_judge
from agentproof.runner import load_cases, run_bug_benchmark, run_suite

DATASET = Path(__file__).resolve().parents[1] / "data" / "cases.jsonl"
OK = '{"has_problem": false, "findings": []}'
FLAG = ('{"has_problem": true, "findings": [{"category": "incorrect_answer", '
        '"severity": "major", "evidence": "answer", "explanation": "Incorrect"}]}')


class ConstantClient:
    """Return a fixed response while counting calls."""

    model = "fake"

    def __init__(self, response: str = FLAG) -> None:
        self.response = response
        self.calls = 0

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        return self.response


def test_default_cli_does_not_import_judge() -> None:
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; import agentproof.cli; "
         "assert not any(k.startswith('agentproof.judge') for k in sys.modules)"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_advisory_cannot_change_results(tmp_path: Path) -> None:
    cases = load_cases(DATASET)[:3]
    summary, judge = run_suite_with_judge(
        cases, mode="open", client=ConstantClient(), cache_dir=tmp_path
    )
    assert summary == run_suite(cases)
    assert judge.flagged_cases == len(cases)
    assert judge.valid_count == len(cases)


def test_cli_judge_report_and_no_cache(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    client = ConstantClient()
    monkeypatch.setattr(cli, "_build_judge_client", lambda model: client)
    report = tmp_path / "report.md"
    args = ["run", "--cases", str(DATASET), "--judge", "open", "--no-cache",
            "--out", str(report)]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "100.0%" in result.output and "LLM judge (advisory)" in result.output
    content = report.read_text(encoding="utf-8")
    assert "## LLM judge (advisory)" in content
    assert "incorrect_answer" in content and "fake" in content
    assert "Invalid verdicts | 0" in content
    assert not (tmp_path / ".agentproof_cache").exists()
    assert client.calls == len(load_cases(DATASET))


def test_judge_cache_and_invalid_counts(tmp_path: Path) -> None:
    cases = load_cases(DATASET)[:1]
    client = ConstantClient(OK)
    for _ in range(2):
        _, judge = run_suite_with_judge(cases, mode="open", client=client,
                                        cache_dir=tmp_path)
        assert judge.valid_count == 1
    assert client.calls == 1
    _, invalid = run_suite_with_judge(cases, mode="open", client=ConstantClient("bad"),
                                     use_cache=False)
    assert invalid.invalid_count == 1 and invalid.flagged_cases == 0


def test_all_bugs_advisory_report(monkeypatch, tmp_path: Path) -> None:
    client = ConstantClient(OK)
    monkeypatch.setattr(cli, "_build_judge_client", lambda model: client)
    report = tmp_path / "report.md"
    result = CliRunner().invoke(cli.app, [
        "run", "--cases", str(DATASET), "--bugs", "all", "--judge", "open",
        "--no-cache", "--out", str(report),
    ])
    assert result.exit_code == 0, result.output
    assert "Caught 5 of 5 injected failures" in result.output
    assert "judge flagged" in result.output
    content = report.read_text(encoding="utf-8")
    assert "judge flagged" in content and "## LLM judge (advisory)" in content
    cases = load_cases(DATASET)[:2]
    benchmark, judge = run_bug_benchmark_with_judge(
        cases, mode="open", client=ConstantClient(OK), use_cache=False
    )
    assert benchmark == run_bug_benchmark(cases)
    assert len(judge.by_bug) == 5


def test_invalid_mode_and_missing_provider() -> None:
    invalid = CliRunner().invoke(cli.app, ["run", "--judge", "targeted"])
    assert invalid.exit_code != 0
    missing = CliRunner().invoke(cli.app, ["run", "--judge", "open"])
    assert missing.exit_code == 1
    assert "No live judge provider" in missing.output
