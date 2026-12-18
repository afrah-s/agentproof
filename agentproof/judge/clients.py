"""LLM client helpers for testing and valid-only response caching."""

import copy
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agentproof.agent.helpdesk import LLMClient
from agentproof.judge.models import JudgeMode

DEFAULT_CACHE_DIR = Path(".agentproof_cache")
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_BASE_BACKOFF = 1.0
DEFAULT_MAX_BACKOFF = 30.0
DEFAULT_TIMEOUT = 60.0
DEFAULT_GEMINI_MIN_DELAY = 12.0
DEFAULT_OPENAI_MIN_DELAY = 0.2

_OPENAI_REASONING_RE = re.compile(r"^(?:o[134](?:$|[-.])|gpt-[56](?:$|[-.]))", re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"\s+#")
_DAILY_QUOTA_MARKERS: tuple[str, ...] = (
    "per day",
    "daily quota",
    "requests per day",
    "per_day",
)
_UNSUPPORTED_PARAM_MARKERS: tuple[str, ...] = (
    "unsupported parameter",
    "unsupported value",
    "not supported",
    "does not support",
    "unknown parameter",
)
_DROPPABLE_OPENAI_PARAMS: tuple[str, ...] = (
    "temperature",
    "reasoning_effort",
    "response_format",
)


def make_cache_key(
    *,
    model: str,
    mode: JudgeMode,
    prompt_version: str,
    messages: list[dict[str, str]],
) -> str:
    """Compute a deterministic SHA-256 cache key for a judge invocation."""
    payload = json.dumps(
        {
            "model": model,
            "mode": mode,
            "prompt_version": prompt_version,
            "messages": messages,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ScriptedClient:
    """Offline fake client implementing ``LLMClient`` for deterministic tests."""

    def __init__(
        self,
        responses: Sequence[str | Exception],
        *,
        model: str = "scripted",
        temperature: float = 0.0,
    ) -> None:
        """Initialize with scripted raw string responses or exceptions to raise."""
        self._responses: list[str | Exception] = list(responses)
        self._index = 0
        self.model = model
        self.temperature = temperature
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Record ``messages`` and return or raise the next scripted response."""
        self.calls.append(copy.deepcopy(messages))
        if self._index >= len(self._responses):
            raise RuntimeError("ScriptedClient ran out of scripted responses.")
        item = self._responses[self._index]
        self._index += 1
        if isinstance(item, Exception):
            raise item
        return item


class CachingClient:
    """File-backed judge response cache wrapper storing only validated responses.

    Wraps any ``LLMClient`` without changing the protocol. ``complete()`` delegates
    directly to the inner client; ``run_judge()`` calls ``get()`` before invoking the
    model and calls ``set()`` only after validation succeeds so malformed or failed
    responses are never pinned in the cache.
    """

    def __init__(
        self,
        inner: LLMClient,
        *,
        model: str,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        temperature: float = 0.0,
    ) -> None:
        """Initialize the cache wrapper for ``inner`` and ``model``."""
        self.inner = inner
        self.model = model
        self.cache_dir = cache_dir
        self.temperature = temperature

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Delegate directly to ``self.inner``; caching is controlled by ``run_judge``."""
        return self.inner.complete(messages)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(
        self,
        key: str,
        *,
        mode: JudgeMode,
        prompt_version: str,
    ) -> str | None:
        """Return the cached raw response string, or ``None`` on miss or corruption."""
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        if (
            data.get("model") != self.model
            or data.get("mode") != mode
            or data.get("prompt_version") != prompt_version
        ):
            return None
        response = data.get("response")
        return response if isinstance(response, str) else None

    def set(
        self,
        key: str,
        *,
        mode: JudgeMode,
        prompt_version: str,
        response: str,
    ) -> None:
        """Persist a validated raw model response under ``key``."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "mode": mode,
            "prompt_version": prompt_version,
            "response": response,
        }
        self._entry_path(key).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def redact_secret(text: str, secret: str) -> str:
    """Replace raw and URL-encoded occurrences of ``secret`` with ``[REDACTED]``."""
    if not secret:
        return text
    redacted = text.replace(secret, "[REDACTED]")
    encoded = urllib.parse.quote(secret, safe="")
    if encoded and encoded != secret:
        redacted = redacted.replace(encoded, "[REDACTED]")
    return redacted


def _read_dotenv_value(dotenv_path: Path, env_var: str) -> str | None:
    """Read a single key from a ``.env`` file using only the standard library."""
    if not dotenv_path.is_file():
        return None
    try:
        content = dotenv_path.read_text(encoding="utf-8")
    except OSError:
        return None

    found: str | None = None
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        name, raw_val = line.split("=", 1)
        if name.strip() != env_var:
            continue
        val = raw_val.strip()
        if val and val[0] in ('"', "'"):
            quote = val[0]
            chars: list[str] = []
            idx = 1
            escaped = False
            while idx < len(val):
                ch = val[idx]
                if escaped:
                    chars.append(ch)
                    escaped = False
                elif quote == '"' and ch == "\\":
                    escaped = True
                elif ch == quote:
                    break
                else:
                    chars.append(ch)
                idx += 1
            val = "".join(chars)
        else:
            val = _INLINE_COMMENT_RE.split(val, maxsplit=1)[0].strip()
        if val:
            found = val
    return found


def load_api_key(env_var: str, *, dotenv_path: Path = Path(".env")) -> str:
    """Load an API key from ``os.environ`` first, falling back to ``dotenv_path``.

    Real environment variables always take precedence over ``.env``. Raises
    ``RuntimeError`` if the key is missing or empty.
    """
    env_value = os.environ.get(env_var, "").strip()
    if env_value:
        return env_value
    dotenv_value = _read_dotenv_value(dotenv_path, env_var)
    if dotenv_value:
        return dotenv_value
    raise RuntimeError(
        f"Missing API key: set {env_var} in the environment or in .env."
    )


def _compute_backoff_delay(
    attempt: int,
    *,
    base_backoff: float,
    max_backoff: float,
    rng: random.Random,
    retry_after: str | None = None,
) -> float:
    """Compute jittered exponential backoff delay, honoring numeric Retry-After."""
    if retry_after is not None:
        try:
            header_delay = float(retry_after.strip())
        except ValueError:
            header_delay = -1.0
        if header_delay >= 0.0:
            return min(max_backoff, header_delay)
    cap = min(max_backoff, base_backoff * (2 ** (attempt - 1)))
    return cap * (0.5 + rng.random() * 0.5)


def _is_retryable_status(status: int) -> bool:
    """Return True for HTTP 429 and 5xx responses."""
    return status == 429 or 500 <= status <= 599


def _is_daily_quota_error(status: int, body: str) -> bool:
    """Return True when an HTTP 429 body indicates daily quota exhaustion."""
    if status != 429:
        return False
    lower = body.lower()
    return any(marker in lower for marker in _DAILY_QUOTA_MARKERS)


def _extract_unsupported_param(error_text: str, payload: dict[str, Any]) -> str | None:
    """Return a droppable OpenAI payload key named in a 400 unsupported-parameter error."""
    lower = error_text.lower()
    if not any(marker in lower for marker in _UNSUPPORTED_PARAM_MARKERS):
        return None
    for param in _DROPPABLE_OPENAI_PARAMS:
        if param in payload and re.search(rf"\b{re.escape(param)}\b", lower):
            return param
    return None


def _post_json_with_retry(
    *,
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    api_key: str,
    max_attempts: int,
    base_backoff: float,
    max_backoff: float,
    timeout: float,
    urlopen_fn: Callable[..., Any],
    sleep_fn: Callable[[float], None],
    rng: random.Random,
) -> dict[str, Any]:
    """POST JSON with jittered retry on 429/5xx and transient errors, redacting keys."""
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers=headers,
        method="POST",
    )

    for attempt in range(1, max_attempts + 1):
        try:
            with urlopen_fn(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001 — preserve redacted HTTP failure
                err_body = ""
            safe_body = redact_secret(err_body.strip()[:500], api_key)
            if _is_daily_quota_error(status, safe_body):
                raise RuntimeError(
                    f"{provider} HTTP 429 (daily quota exhausted): {safe_body}"
                ) from None
            if _is_retryable_status(status) and attempt < max_attempts:
                delay = _compute_backoff_delay(
                    attempt,
                    base_backoff=base_backoff,
                    max_backoff=max_backoff,
                    rng=rng,
                    retry_after=retry_after,
                )
                sleep_fn(delay)
                continue
            detail = f"{provider} HTTP {status}"
            if safe_body:
                detail = f"{detail}: {safe_body}"
            if _is_retryable_status(status):
                detail = f"{detail} (after {attempt} attempt(s))"
            raise RuntimeError(detail) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            safe_err = redact_secret(str(exc), api_key)
            if attempt < max_attempts:
                delay = _compute_backoff_delay(
                    attempt,
                    base_backoff=base_backoff,
                    max_backoff=max_backoff,
                    rng=rng,
                )
                sleep_fn(delay)
                continue
            raise RuntimeError(
                f"{provider} request failed after {attempt} attempt(s): {safe_err}"
            ) from None

        try:
            decoded = raw_bytes.decode("utf-8")
            parsed = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            safe_err = redact_secret(str(exc), api_key)
            raise RuntimeError(
                f"{provider} returned invalid JSON response: {safe_err}"
            ) from None
        if not isinstance(parsed, dict):
            raise RuntimeError(
                f"{provider} returned unexpected JSON type: {type(parsed).__name__}"
            )
        return parsed

    raise RuntimeError(f"{provider} request failed after {max_attempts} attempt(s).")


def _gemini_thinking_config(model: str) -> dict[str, Any] | None:
    """Return the lowest supported Gemini thinkingConfig for ``model``, if applicable."""
    lower = model.strip().lower()
    if lower.startswith("gemini-3"):
        # Use "low" across Gemini 3 models because models like gemini-3.8-flash reject "minimal".
        return {"thinkingLevel": "low"}
    if lower.startswith("gemini-2.5-pro"):
        # Gemini 2.5 Pro cannot disable thinking completely; 128 is the minimum budget.
        return {"thinkingBudget": 128}
    if lower.startswith("gemini-2.5-flash"):
        return {"thinkingBudget": 0}
    return None


def _openai_is_reasoning_model(model: str) -> bool:
    """Return True if ``model`` is an OpenAI reasoning model that rejects temperature=0."""
    return _OPENAI_REASONING_RE.match(model.strip()) is not None


class GeminiClient:
    """Stdlib REST adapter implementing ``LLMClient`` for Google Gemini."""

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        api_key: str | None = None,
        dotenv_path: Path = Path(".env"),
        temperature: float = 0.0,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_backoff: float = DEFAULT_BASE_BACKOFF,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        timeout: float = DEFAULT_TIMEOUT,
        min_delay: float = DEFAULT_GEMINI_MIN_DELAY,
        urlopen_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock_fn: Callable[[], float] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        """Initialize the Gemini REST client reading ``GEMINI_API_KEY`` safely."""
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}.")
        if min_delay < 0:
            raise ValueError(f"min_delay must be >= 0, got {min_delay}.")
        self.model = model
        self.temperature = temperature
        self._api_key = (
            api_key.strip()
            if api_key is not None
            else load_api_key("GEMINI_API_KEY", dotenv_path=dotenv_path)
        )
        if not self._api_key:
            raise RuntimeError("Missing API key: GEMINI_API_KEY must not be empty.")
        self._max_attempts = max_attempts
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._timeout = timeout
        self._min_delay = min_delay
        self._urlopen_fn = urlopen_fn or urllib.request.urlopen
        self._sleep_fn = sleep_fn or time.sleep
        self._clock_fn = clock_fn or time.monotonic
        self._last_call_ts: float | None = None
        self._rng = rng or random.Random()

    def __repr__(self) -> str:
        return f"GeminiClient(model={self.model!r}, temperature={self.temperature!r})"

    def build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Build the Gemini ``generateContent`` REST request body for ``messages``."""
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            if role == "system":
                if content:
                    system_parts.append({"text": content})
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": content}]})
            else:
                contents.append({"role": "user", "parts": [{"text": content}]})

        generation_config: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
        }
        thinking_config = _gemini_thinking_config(self.model)
        if thinking_config is not None:
            generation_config["thinkingConfig"] = thinking_config

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        return payload

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Send ``messages`` to Gemini REST API and return the response text."""
        safe_model = urllib.parse.quote(self.model, safe="-._")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{safe_model}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        if self._last_call_ts is not None and self._min_delay > 0:
            elapsed = self._clock_fn() - self._last_call_ts
            if elapsed < self._min_delay:
                self._sleep_fn(self._min_delay - elapsed)
        self._last_call_ts = self._clock_fn()
        try:
            data = _post_json_with_retry(
                provider="Gemini",
                url=url,
                headers=headers,
                payload=self.build_payload(messages),
                api_key=self._api_key,
                max_attempts=self._max_attempts,
                base_backoff=self._base_backoff,
                max_backoff=self._max_backoff,
                timeout=self._timeout,
                urlopen_fn=self._urlopen_fn,
                sleep_fn=self._sleep_fn,
                rng=self._rng,
            )
        finally:
            self._last_call_ts = self._clock_fn()
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise RuntimeError("Gemini returned no candidates.")
        first = candidates[0]
        parts = first.get("content", {}).get("parts", []) if isinstance(first, dict) else []
        texts = [
            part["text"]
            for part in parts
            if isinstance(part, dict)
            and part.get("thought") is not True
            and isinstance(part.get("text"), str)
        ]
        result = "".join(texts)
        if not result:
            raise RuntimeError("Gemini returned empty text content.")
        return result


class OpenAIClient:
    """Stdlib REST adapter implementing ``LLMClient`` for OpenAI Chat Completions."""

    def __init__(
        self,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        api_key: str | None = None,
        dotenv_path: Path = Path(".env"),
        temperature: float = 0.0,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_backoff: float = DEFAULT_BASE_BACKOFF,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        timeout: float = DEFAULT_TIMEOUT,
        min_delay: float = DEFAULT_OPENAI_MIN_DELAY,
        urlopen_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock_fn: Callable[[], float] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        """Initialize the OpenAI REST client reading ``OPENAI_API_KEY`` safely."""
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}.")
        if min_delay < 0:
            raise ValueError(f"min_delay must be >= 0, got {min_delay}.")
        self.model = model
        self.temperature = temperature
        self._api_key = (
            api_key.strip()
            if api_key is not None
            else load_api_key("OPENAI_API_KEY", dotenv_path=dotenv_path)
        )
        if not self._api_key:
            raise RuntimeError("Missing API key: OPENAI_API_KEY must not be empty.")
        self._max_attempts = max_attempts
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._timeout = timeout
        self._min_delay = min_delay
        self._urlopen_fn = urlopen_fn or urllib.request.urlopen
        self._sleep_fn = sleep_fn or time.sleep
        self._clock_fn = clock_fn or time.monotonic
        self._last_call_ts: float | None = None
        self._rng = rng or random.Random()

    def __repr__(self) -> str:
        return f"OpenAIClient(model={self.model!r}, temperature={self.temperature!r})"

    def build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Build the OpenAI Chat Completions request body for ``messages``.

        Reasoning models (``o1``, ``o3``, ``o4``, ``gpt-5``, ``gpt-6`` families)
        omit ``temperature`` and set ``reasoning_effort="low"``; standard models
        pass ``temperature=self.temperature``.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        if _openai_is_reasoning_model(self.model):
            payload["reasoning_effort"] = "low"
        else:
            payload["temperature"] = self.temperature
        return payload

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Send ``messages`` to OpenAI Chat Completions API and return message text."""
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = self.build_payload(messages)
        if self._last_call_ts is not None and self._min_delay > 0:
            elapsed = self._clock_fn() - self._last_call_ts
            if elapsed < self._min_delay:
                self._sleep_fn(self._min_delay - elapsed)
        self._last_call_ts = self._clock_fn()
        try:
            try:
                data = _post_json_with_retry(
                    provider="OpenAI",
                    url=url,
                    headers=headers,
                    payload=payload,
                    api_key=self._api_key,
                    max_attempts=self._max_attempts,
                    base_backoff=self._base_backoff,
                    max_backoff=self._max_backoff,
                    timeout=self._timeout,
                    urlopen_fn=self._urlopen_fn,
                    sleep_fn=self._sleep_fn,
                    rng=self._rng,
                )
            except RuntimeError as exc:
                err_text = str(exc)
                if "OpenAI HTTP 400" not in err_text:
                    raise
                bad_param = _extract_unsupported_param(err_text, payload)
                if bad_param is None:
                    raise
                retry_payload = {k: v for k, v in payload.items() if k != bad_param}
                data = _post_json_with_retry(
                    provider="OpenAI",
                    url=url,
                    headers=headers,
                    payload=retry_payload,
                    api_key=self._api_key,
                    max_attempts=self._max_attempts,
                    base_backoff=self._base_backoff,
                    max_backoff=self._max_backoff,
                    timeout=self._timeout,
                    urlopen_fn=self._urlopen_fn,
                    sleep_fn=self._sleep_fn,
                    rng=self._rng,
                )
        finally:
            self._last_call_ts = self._clock_fn()
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("OpenAI returned no choices.")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content:
            raise RuntimeError("OpenAI returned empty text content.")
        return content
