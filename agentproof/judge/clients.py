"""LLM client helpers for testing and valid-only response caching."""

import copy
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from agentproof.agent.helpdesk import LLMClient
from agentproof.judge.models import JudgeMode

DEFAULT_CACHE_DIR = Path(".agentproof_cache")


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
