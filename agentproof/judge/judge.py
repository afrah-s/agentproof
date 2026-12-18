"""LLM-judge execution, strict response parsing, retry, and valid-only caching."""

import json
import re

from pydantic import ValidationError

from agentproof.agent.helpdesk import LLMClient
from agentproof.judge.clients import CachingClient, make_cache_key
from agentproof.judge.models import (
    MODE_ALLOWED_CATEGORIES,
    JudgeMode,
    JudgeResponse,
    JudgeVerdict,
)
from agentproof.judge.render import render_trace
from agentproof.judge.rubric import build_messages, prompt_version_for
from agentproof.schema import Case, Trace

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\r?\n(.*?)\r?\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def strip_code_fences(raw: str) -> str:
    """Strip an outer Markdown code fence if present, leaving other text intact."""
    match = _CODE_FENCE_RE.match(raw)
    if match is not None:
        return match.group(1).strip()
    return raw.strip()


def parse_judge_response(
    raw: object,
    mode: JudgeMode,
) -> tuple[JudgeResponse | None, str]:
    """Parse and strictly validate raw judge text for ``mode``.

    Returns ``(JudgeResponse, "")`` on success, or ``(None, reason)`` on failure.
    """
    if not isinstance(raw, str):
        return None, f"expected string response, got {type(raw).__name__}"

    cleaned = strip_code_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"

    if not isinstance(data, dict):
        return None, f"expected JSON object, got {type(data).__name__}"

    try:
        parsed = JudgeResponse.model_validate(data)
    except ValidationError as exc:
        return None, f"schema validation failed: {exc}"

    if parsed.has_problem != bool(parsed.findings):
        return (
            None,
            "inconsistent response: has_problem must equal bool(findings)",
        )

    allowed = MODE_ALLOWED_CATEGORIES[mode]
    disallowed = sorted({f.category for f in parsed.findings if f.category not in allowed})
    if disallowed:
        return (
            None,
            f"disallowed finding category(ies) for mode '{mode}': {disallowed}",
        )

    return parsed, ""


def _ok_verdict(
    *,
    case_id: str,
    parsed: JudgeResponse,
    model: str,
    prompt_version: str,
    mode: JudgeMode,
    raw: str,
) -> JudgeVerdict:
    return JudgeVerdict(
        case_id=case_id,
        status="ok",
        has_problem=parsed.has_problem,
        findings=parsed.findings,
        model=model,
        prompt_version=prompt_version,
        mode=mode,
        raw=raw,
    )


def run_judge(
    case: Case,
    trace: Trace,
    client: LLMClient,
    mode: JudgeMode,
    *,
    model: str | None = None,
    cache: CachingClient | None = None,
) -> JudgeVerdict:
    """Run the advisory LLM judge on a single ``(case, trace)`` pair.

    Enforces separate ``system`` (rubric) and ``user`` (``<trace>``) messages,
    strict schema/consistency/category validation, one retry on invalid output,
    non-raising ``error`` verdicts on client exceptions, and valid-only caching.
    Derives ``model`` from ``cache.model`` or ``client.model`` when omitted, and
    raises ``ValueError`` if an explicit ``model`` mismatches ``cache.model``.
    """
    cache_store = cache if cache is not None else (
        client if isinstance(client, CachingClient) else None
    )
    if cache_store is not None:
        if model is not None and model != cache_store.model:
            raise ValueError(
                f"Model mismatch: run_judge model='{model}' does not match "
                f"cache model='{cache_store.model}'."
            )
        resolved_model = cache_store.model
    elif model is not None:
        resolved_model = model
    else:
        client_model = getattr(client, "model", None)
        resolved_model = client_model if isinstance(client_model, str) and client_model else "scripted"

    prompt_version = prompt_version_for(mode)
    rendered = render_trace(case, trace)
    initial_messages = build_messages(mode, rendered)

    cache_key = (
        make_cache_key(
            model=resolved_model,
            mode=mode,
            prompt_version=prompt_version,
            messages=initial_messages,
        )
        if cache_store is not None
        else None
    )

    if cache_store is not None and cache_key is not None:
        cached_raw = cache_store.get(
            cache_key, mode=mode, prompt_version=prompt_version
        )
        if cached_raw is not None:
            cached_parsed, _ = parse_judge_response(cached_raw, mode)
            if cached_parsed is not None:
                return _ok_verdict(
                    case_id=case.id,
                    parsed=cached_parsed,
                    model=resolved_model,
                    prompt_version=prompt_version,
                    mode=mode,
                    raw=cached_raw,
                )

    try:
        raw = client.complete(initial_messages)
    except Exception as exc:  # noqa: BLE001 — judge never crashes the run
        return JudgeVerdict(
            case_id=case.id,
            status="error",
            model=resolved_model,
            prompt_version=prompt_version,
            mode=mode,
            detail=f"{type(exc).__name__}: {exc}",
        )

    parsed, err = parse_judge_response(raw, mode)
    if parsed is not None:
        if cache_store is not None and cache_key is not None:
            cache_store.set(
                cache_key,
                mode=mode,
                prompt_version=prompt_version,
                response=raw,
            )
        return _ok_verdict(
            case_id=case.id,
            parsed=parsed,
            model=resolved_model,
            prompt_version=prompt_version,
            mode=mode,
            raw=raw,
        )

    retry_messages = [
        *initial_messages,
        {"role": "assistant", "content": raw if isinstance(raw, str) else repr(raw)},
        {"role": "user", "content": "Return valid JSON only."},
    ]
    try:
        retry_raw = client.complete(retry_messages)
    except Exception as exc:  # noqa: BLE001 — judge never crashes the run
        return JudgeVerdict(
            case_id=case.id,
            status="error",
            model=resolved_model,
            prompt_version=prompt_version,
            mode=mode,
            raw=raw if isinstance(raw, str) else repr(raw),
            detail=f"{type(exc).__name__}: {exc}",
        )

    retry_parsed, retry_err = parse_judge_response(retry_raw, mode)
    if retry_parsed is not None:
        if cache_store is not None and cache_key is not None:
            cache_store.set(
                cache_key,
                mode=mode,
                prompt_version=prompt_version,
                response=retry_raw,
            )
        return _ok_verdict(
            case_id=case.id,
            parsed=retry_parsed,
            model=resolved_model,
            prompt_version=prompt_version,
            mode=mode,
            raw=retry_raw,
        )

    return JudgeVerdict(
        case_id=case.id,
        status="invalid",
        model=resolved_model,
        prompt_version=prompt_version,
        mode=mode,
        raw=retry_raw if isinstance(retry_raw, str) else repr(retry_raw),
        detail=retry_err or err,
    )
