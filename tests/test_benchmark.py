"""Exercise the complete dataset and injected-bug benchmark."""

from pathlib import Path

from typer.testing import CliRunner

from agentproof.cli import app
from agentproof.runner import load_cases, run_bug_benchmark, run_suite

DATASET = Path(__file__).resolve().parents[1] / "data" / "cases.jsonl"


def test_clean_suite_has_zero_failures() -> None:
    cases = load_cases(DATASET)
    assert cases
    summary = run_suite(cases, bugs=set())
    assert summary.total_cases == len(cases)
    assert summary.passed_cases == len(cases)
    assert summary.failure_counts == {}
    assert all(result.passed for result in summary.case_results)


def test_cli_bugs_none() -> None:
    result = CliRunner().invoke(app, ["run", "--cases", str(DATASET), "--bugs", "none"])
    assert result.exit_code == 0, result.output
    assert "100.0%" in result.output
    assert "False positives: 0/" in result.output


def test_all_injected_bugs_are_caught() -> None:
    cases = load_cases(DATASET)
    benchmark = run_bug_benchmark(cases)
    expected = {
        "wrong_tool": "wrong_tool",
        "bad_args": "bad_args",
        "infinite_loop": "infinite_loop",
        "ignore_error": "ignored_tool_error",
        "hallucinate": "hallucinated_result",
    }
    assert benchmark.false_positives == 0
    assert benchmark.caught_count == benchmark.total_bugs == 5
    assert {d.bug: d.expected_failure_type for d in benchmark.detections} == expected
    assert all(d.caught and d.flagged_cases > 0 and d.total_cases == len(cases)
               for d in benchmark.detections)


def test_cli_bugs_all() -> None:
    result = CliRunner().invoke(app, ["run", "--cases", str(DATASET), "--bugs", "all"])
    assert result.exit_code == 0, result.output
    assert "Caught 5 of 5 injected failures" in result.output
