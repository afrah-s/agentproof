"""Offline M4 tests using synthetic labels and scripted judge responses."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import agentproof.cli as cli
from agentproof.judge.clients import ScriptedClient
from agentproof.judge.eval_run import filter_split, load_labeled_examples, run_calibration
from agentproof.report import render_calibration_report

OK = '{"has_problem": false, "findings": []}'
FLAG = ('{"has_problem": true, "findings": [{"category": "incorrect_answer", '
        '"severity": "major", "evidence": "Done", "explanation": "Wrong answer"}]}')


@pytest.fixture
def labels(tmp_path: Path) -> Path:
    """Write a small synthetic JSONL fixture, separate from real human labels."""
    rows = []
    for i, (split, problem) in enumerate(
        [("dev", False), ("test", False), ("test", True)]
    ):
        case_id = f"case-{i}"
        rows.append({
            "id": f"example-{i}", "case": {
                "id": case_id, "input": "Check policy",
                "expected_tools": ["lookup_policy"],
                "expected_args": {"lookup_policy": {"topic": "leave"}},
            },
            "trace": {"case_id": case_id, "steps": [{"index": 0, "tool_call": {
                "name": "lookup_policy", "args": {"topic": "leave"},
                "output": {"policy": "Leave is available"},
            }}], "final_answer": "Done" if problem else "Leave is available"},
            "has_problem": problem, "categories": ["incorrect_answer"] if problem else [],
            "split": split,
        })
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_load_and_filter_labels(labels: Path) -> None:
    examples = load_labeled_examples(labels)
    assert len(filter_split(examples, "dev")) == 1
    assert len(filter_split(examples, "test")) == 2
    assert filter_split(examples, "all") == examples
    with pytest.raises(ValueError, match="Unknown split"):
        filter_split(examples, "unknown")


def test_invalid_and_duplicate_labels(labels: Path) -> None:
    original = labels.read_text(encoding="utf-8")
    labels.write_text(original + original.splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate example id"):
        load_labeled_examples(labels)
    labels.write_text("\n{bad json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_labeled_examples(labels)
    with pytest.raises(FileNotFoundError):
        load_labeled_examples(labels.parent / "missing.jsonl")


def test_label_loader_rejects_mismatched_trace_id(labels: Path) -> None:
    row = json.loads(labels.read_text(encoding="utf-8").splitlines()[0])
    row["trace"]["case_id"] = "different-case"
    labels.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="case"):
        load_labeled_examples(labels)


def test_calibration_report_and_split(labels: Path) -> None:
    selected = filter_split(load_labeled_examples(labels), "test")
    result, summary = run_calibration(selected, ScriptedClient([OK, FLAG]), "open",
                                      use_cache=False, n_resamples=20)
    assert not result.failed
    assert result.total_n == result.valid_n == summary.total_cases == 2
    assert result.judge_metrics.kappa == 1
    assert result.judge_metrics.confusion.tp == result.judge_metrics.confusion.tn == 1
    assert result.heuristic_metrics.n == 2
    report = render_calibration_report(result, model=summary.model,
                                       prompt_version=summary.prompt_version, split="test")
    for text in ("Cohen's kappa", "Per-Category Recall", "95% bootstrap CI",
                 "heuristic (valid set)", "Excluded Examples", "PASS"):
        assert text in report


def test_invalid_verdicts_fail_and_are_reported(labels: Path) -> None:
    selected = filter_split(load_labeled_examples(labels), "test")
    result, summary = run_calibration(selected, ScriptedClient(["bad"] * 4), "open",
                                      use_cache=False, n_resamples=10)
    assert result.failed and result.valid_n == 0 and result.excluded_n == 2
    assert summary.invalid_count == 2
    report = render_calibration_report(result, model=summary.model,
                                       prompt_version=summary.prompt_version)
    assert "FAILED: no valid judge verdicts" in report
    assert "example-1" in report and "example-2" in report and "N/A" in report


def test_calibrate_cli_writes_report(labels: Path, monkeypatch, tmp_path: Path) -> None:
    client = ScriptedClient([OK, FLAG])
    monkeypatch.setattr(cli, "_build_judge_client", lambda model: client)
    out = tmp_path / "nested" / "calibration.md"
    result = CliRunner().invoke(cli.app, [
        "calibrate", "--labels", str(labels), "--split", "test", "--mode", "open",
        "--no-cache", "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert len(client.calls) == 2
    assert "AgentProof Calibration Report" in result.output
    assert out.read_text(encoding="utf-8").startswith("# AgentProof Calibration Report")


def test_calibrate_cli_failed_and_bad_options(labels: Path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "_build_judge_client", lambda model: ScriptedClient(["bad"] * 4))
    runner = CliRunner()
    failed = runner.invoke(cli.app, ["calibrate", "--labels", str(labels), "--no-cache"])
    assert failed.exit_code == 1 and "FAILED: no valid judge verdicts" in failed.output
    for option, value in (("--split", "wrong"), ("--mode", "targeted")):
        invalid = runner.invoke(cli.app, ["calibrate", "--labels", str(labels), option, value])
        assert invalid.exit_code != 0
