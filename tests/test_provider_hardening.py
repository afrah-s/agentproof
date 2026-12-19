"""Offline provider adapter and circuit-breaker regression tests."""

import io
import json
import random
import urllib.error
from pathlib import Path

import pytest

from agentproof.judge.clients import GeminiClient, OpenAIClient, load_api_key
from agentproof.judge.eval_run import judge_traces
from agentproof.schema import Case, Trace

MESSAGES = [{"role": "system", "content": "Review"}, {"role": "user", "content": "Trace"}]
KEY = "fake-secret-123"
OK = '{"has_problem": false, "findings": []}'


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay


def response(data: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(data).encode())


def http_error(code: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid", code, "failure", {},
                                  io.BytesIO(body.encode()))


def test_api_key_precedence_and_dotenv(monkeypatch, tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("KEY='quoted # value' # comment\nOTHER=plain # comment\n", encoding="utf-8")
    monkeypatch.setenv("KEY", "environment")
    assert load_api_key("KEY", dotenv_path=env) == "environment"
    monkeypatch.delenv("KEY")
    monkeypatch.delenv("OTHER", raising=False)
    assert load_api_key("KEY", dotenv_path=env) == "quoted # value"
    assert load_api_key("OTHER", dotenv_path=env) == "plain"


@pytest.mark.parametrize("provider", [GeminiClient, OpenAIClient])
def test_payload_headers_pacing_and_redaction(provider) -> None:
    clock = Clock()
    requests = []
    def open_fake(req, timeout):
        requests.append(req)
        if provider is GeminiClient:
            return response({"candidates": [{"content": {"parts": [{"text": OK}]}}]})
        return response({"choices": [{"message": {"content": OK}}]})
    client = provider(api_key=KEY, urlopen_fn=open_fake, sleep_fn=clock.sleep,
                      clock_fn=clock.clock, min_delay=2)
    assert client.complete(MESSAGES) == OK
    assert client.complete(MESSAGES) == OK
    assert clock.sleeps == [2]
    req = requests[0]
    payload = json.loads(req.data)
    headers = {k.lower(): v for k, v in req.header_items()}
    if provider is GeminiClient:
        assert headers["x-goog-api-key"] == KEY
        assert payload["systemInstruction"]["parts"][0]["text"] == "Review"
        assert payload["contents"][0]["parts"][0]["text"] == "Trace"
    else:
        assert headers["authorization"] == f"Bearer {KEY}"
        assert payload["messages"] == MESSAGES and "temperature" in payload
    assert KEY not in repr(client)


@pytest.mark.parametrize("model", ["gpt-6", "gpt-6-mini"])
def test_gpt6_reasoning_payload(model: str) -> None:
    payload = OpenAIClient(model, api_key=KEY).build_payload(MESSAGES)
    assert "temperature" not in payload and payload["reasoning_effort"] == "low"


def test_unsupported_parameter_retries_once() -> None:
    payloads = []
    def open_fake(req, timeout):
        payloads.append(json.loads(req.data))
        if len(payloads) == 1:
            raise http_error(400, "Unsupported parameter: temperature")
        return response({"choices": [{"message": {"content": OK}}]})
    client = OpenAIClient(api_key=KEY, urlopen_fn=open_fake, sleep_fn=lambda _: None)
    assert client.complete(MESSAGES) == OK
    assert len(payloads) == 2 and "temperature" in payloads[0]
    assert "temperature" not in payloads[1]


@pytest.mark.parametrize("body", ["quota per day", "daily quota exhausted"])
def test_daily_quota_fails_without_retry(body: str) -> None:
    calls, sleeps = [], []
    def open_fake(req, timeout):
        calls.append(req)
        raise http_error(429, body)
    client = OpenAIClient(api_key=KEY, urlopen_fn=open_fake, sleep_fn=sleeps.append)
    with pytest.raises(RuntimeError, match="daily quota"):
        client.complete(MESSAGES)
    assert len(calls) == 1 and not sleeps


def test_backoff_and_final_error_redacts_key() -> None:
    calls, sleeps = [], []
    def open_fake(req, timeout):
        calls.append(req)
        raise http_error(429 if len(calls) == 1 else 503, f"provider echoed {KEY}")
    client = OpenAIClient(api_key=KEY, urlopen_fn=open_fake, sleep_fn=sleeps.append,
                          max_attempts=3, min_delay=0, rng=random.Random(0))
    from agentproof.judge.judge import run_judge
    case = Case(id="c", input="test", expected_tools=[], expected_args={})
    verdict = run_judge(case, Trace(case_id="c", steps=[], final_answer="test"),
                        client, "open")
    assert verdict.status == "error" and len(calls) == 3 and len(sleeps) == 2
    assert KEY not in verdict.model_dump_json() and "[REDACTED]" in verdict.detail


def test_circuit_breaker_and_resets() -> None:
    from agentproof.judge.clients import ScriptedClient
    client = ScriptedClient([RuntimeError("x"), RuntimeError("x"), OK,
                             RuntimeError("x"), "bad", "bad",
                             RuntimeError("x"), RuntimeError("x"), RuntimeError("x")])
    cases = [Case(id=str(i), input="test", expected_tools=[], expected_args={})
             for i in range(9)]
    traces = [Trace(case_id=c.id, steps=[], final_answer="test") for c in cases]
    result = judge_traces(cases, traces, client, "open", use_cache=False)
    assert [v.status for v in result.verdicts] == [
        "error", "error", "ok", "error", "invalid", "error", "error", "error", "error"
    ]
    assert result.verdicts[-1].detail == "aborted: provider failing"
    assert len(client.calls) == 9


@pytest.mark.live
@pytest.mark.skip(reason="Live provider smoke test requires explicit manual setup")
def test_live_provider_smoke() -> None:
    client = OpenAIClient()
    assert client.complete(MESSAGES)
