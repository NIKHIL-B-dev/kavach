"""Record-and-replay cache for LLM calls.

The benchmark records every live model answer once, keyed by a SHA-256 of the
exact request (model, system prompt, messages, token limit). Later runs, the
CI pipeline and teammates replay those answers with **zero API calls**, which
keeps the free-tier quota for the live demo and makes results reproducible.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from pathlib import Path

from kavach.llm.base import ChatModel, LiveCallsDisabledError, Message, QuotaExhaustedError


def request_key(
    model_id: str,
    system: str,
    messages: Sequence[Message],
    max_output_tokens: int,
    *,
    response_json: bool = False,
) -> str:
    """Stable SHA-256 key for a chat request."""
    payload: dict[str, object] = {
        "model": model_id,
        "system": system,
        "messages": [[m.role, m.text] for m in messages],
        "max_output_tokens": max_output_tokens,
    }
    if response_json:  # only present when used, so older keys stay valid
        payload["response_json"] = True
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ReplayCache:
    """Append-only JSONL store of ``{"key": ..., "model": ..., "response": ...}``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, str] = {}
        if path.exists():
            # Split on "\n" only: str.splitlines() also breaks on U+2028 etc.,
            # which json.dumps(ensure_ascii=False) leaves unescaped inside strings.
            for line in path.read_text(encoding="utf-8").split("\n"):
                if line.strip():
                    record = json.loads(line)
                    self._entries[record["key"]] = record["response"]

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> str | None:
        """Return the cached response for ``key``, if any."""
        return self._entries.get(key)

    def put(self, key: str, model_id: str, response: str) -> None:
        """Store a response (no-op if the key already exists)."""
        with self._lock:
            if key in self._entries:
                return
            self._entries[key] = response
            self.path.parent.mkdir(parents=True, exist_ok=True)
            record = {"key": key, "model": model_id, "response": response}
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class ReplayChatModel:
    """Serves cached answers; calls ``live`` (if given) only on a cache miss."""

    def __init__(
        self,
        model_id: str,
        cache: ReplayCache,
        live: ChatModel | None = None,
        *,
        max_live_calls: int | None = None,
    ) -> None:
        """Wrap ``live`` with a replay cache.

        Args:
            model_id: Model id used in cache keys.
            cache: The replay store.
            live: Real model for cache misses, or ``None`` for replay-only mode.
            max_live_calls: Hard cap on live calls for this run (protects free quota).
        """
        self.model_id = model_id
        self.cache = cache
        self.live = live
        self.max_live_calls = max_live_calls
        self.hits = 0
        self.live_calls = 0

    async def generate(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        max_output_tokens: int = 512,
        response_json: bool = False,
    ) -> str:
        key = request_key(
            self.model_id, system, messages, max_output_tokens, response_json=response_json
        )
        cached = self.cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        if self.live is None:
            raise LiveCallsDisabledError("not in replay cache and live LLM calls are disabled")
        if self.max_live_calls is not None and self.live_calls >= self.max_live_calls:
            raise QuotaExhaustedError(f"live-call cap of {self.max_live_calls} reached")
        response = await self.live.generate(
            system, messages, max_output_tokens=max_output_tokens, response_json=response_json
        )
        self.live_calls += 1
        self.cache.put(key, self.model_id, response)
        return response
