"""Regression tests for strict labels, bootstrap skips, and cache identity."""

import json
import random
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentproof.judge.calibration import bootstrap_kappa_ci_with_stats
from agentproof.judge.clients import CachingClient, ScriptedClient
from agentproof.judge.judge import run_judge
from agentproof.judge.models import LabeledExample
from agentproof.schema import Case, Trace


@pytest.mark.parametrize("value", ["false", "true", 1, 0, None])
@pytest.mark.parametrize("validation", ["python", "json"])
def test_label_rejects_non_boolean(value: object, validation: str) -> None:
    data = {
        "id": "label", "case": {
            "id": "c", "input": "test", "expected_tools": [], "expected_args": {},
        },
        "trace": {"case_id": "c", "steps": [], "final_answer": "test"},
        "has_problem": value, "categories": ["other"] if value in ("true", 1) else [],
        "split": "test",
    }
    with pytest.raises(ValidationError) as exc:
        if validation == "python":
            LabeledExample.model_validate(data)
        else:
            LabeledExample.model_validate_json(json.dumps(data))
    assert any(error["loc"] == ("has_problem",) for error in exc.value.errors())


def test_bootstrap_skips_degenerate_draws() -> None:
    rng = random.Random(0)
    expected_skips = 0
    for _ in range(100):
        indices = [rng.randrange(2) for _ in range(2)]
        expected_skips += indices[0] == indices[1]
    ci, skipped = bootstrap_kappa_ci_with_stats(
        [True, False], [True, False], n_resamples=100, seed=0
    )
    assert 0 < expected_skips < 100
    assert skipped == expected_skips
    assert ci == (1.0, 1.0)


def test_bootstrap_all_degenerate() -> None:
    ci, skipped = bootstrap_kappa_ci_with_stats(
        [False, False], [False, False], n_resamples=30
    )
    assert ci is None and skipped == 30
    assert bootstrap_kappa_ci_with_stats([], [], n_resamples=30) == (None, 0)


@pytest.mark.parametrize("wrapped", [False, True])
def test_judge_rejects_cache_model_mismatch(tmp_path: Path, wrapped: bool) -> None:
    case = Case(id="c", input="test", expected_tools=[], expected_args={})
    trace = Trace(case_id="c", steps=[], final_answer="test")
    client = ScriptedClient(['{"has_problem": false, "findings": []}'])
    cache = CachingClient(client, model="cache-model", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="Model mismatch"):
        if wrapped:
            run_judge(case, trace, cache, "open", model="other-model")
        else:
            run_judge(case, trace, client, "open", model="other-model", cache=cache)
    assert not client.calls
    assert not list(tmp_path.glob("*.json"))
