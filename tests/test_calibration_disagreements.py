"""Offline CLI tests for calibration disagreement reporting."""

import json
from pathlib import Path

from typer.testing import CliRunner

import agentproof.cli as cli
from agentproof.judge.clients import ScriptedClient

OK = '{"has_problem": false, "findings": []}'
FLAG = json.dumps({"has_problem": True, "findings": [{
    "category": "incorrect_answer", "severity": "major",
    "evidence": "wrong evidence", "explanation": "wrong explanation",
}]})


def test_disagreements_cli(monkeypatch, tmp_path: Path) -> None:
    rows = []
    for i, problem in enumerate([False, True, False, True]):
        cid = f"case-{i}"
        rows.append({
            "id": f"example-{i}", "case": {"id": cid, "input": "test",
                "expected_tools": [], "expected_args": {}},
            "trace": {"case_id": cid, "steps": [], "final_answer": "test"},
            "has_problem": problem, "categories": ["incorrect_answer"] if problem else [],
            "split": "test",
        })
    labels = tmp_path / "labels.jsonl"
    labels.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    runner = CliRunner()
    args = ["calibrate", "--labels", str(labels), "--no-cache"]
    def invoke(responses, extra):
        monkeypatch.setattr(cli, "_resolve_judge_client",
                            lambda provider, model: ScriptedClient(responses))
        result = runner.invoke(cli.app, args + extra)
        assert result.exit_code == 0, result.output
        return result.output
    responses = [FLAG, OK, OK, FLAG]
    plain = invoke(responses, [])
    assert "## Disagreements" not in plain
    out = tmp_path / "report.md"
    shown = invoke(responses, ["--show-disagreements", "--out", str(out)])
    section = shown.split("## Disagreements", 1)[1]
    for text in ("example-0", "example-1", "human=False", "human=True",
                 "judge=True", "judge=False", "incorrect_answer",
                 "wrong evidence", "wrong explanation"):
        assert text in section
    assert "example-2" not in section and "example-3" not in section
    assert "## Disagreements" in out.read_text(encoding="utf-8")
    agree = invoke([OK, FLAG, OK, FLAG], ["--show-disagreements"])
    assert agree.split("## Disagreements", 1)[1].strip() == "none"
