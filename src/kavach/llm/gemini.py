"""Gemini API (Google AI Studio) chat client, wired to the free-tier quota budget.

Uses Google's official ``google-genai`` SDK. Every request first reserves budget
from :class:`~kavach.quota.QuotaBudget`; if the budget says no, no request is
sent at all. Automatic SDK retries are disabled so one logical call costs at
most one request. A 429 puts the model into cooldown for the server's
``retryDelay`` instead of retrying in a loop.

Gemma models served through the Gemini API do not accept a separate system
instruction, so for them the system prompt is prepended to the first user turn.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors, types

from kavach.llm.base import Message, QuotaExhaustedError, RateLimitedError
from kavach.quota import QuotaBudget

_DEFAULT_COOLDOWN_S = 60.0
_TIMEOUT_MS = 30_000
_RETRY_DELAY = re.compile(r"^(\d+(?:\.\d+)?)s$")


def make_client(api_key: str) -> genai.Client:
    """Create a Gemini API client with SDK retries disabled and a request timeout."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def retry_after_seconds(error: errors.APIError) -> float:
    """Extract ``RetryInfo.retryDelay`` (e.g. ``"34s"``) from a 429 error body."""
    body: Any = getattr(error, "details", None)
    details = body.get("error", {}).get("details", []) if isinstance(body, dict) else []
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and "retryDelay" in detail:
            match = _RETRY_DELAY.match(str(detail["retryDelay"]))
            if match:
                return float(match.group(1))
    return _DEFAULT_COOLDOWN_S


def supports_system_instruction(model_id: str) -> bool:
    """Gemma models on the Gemini API reject ``system_instruction``."""
    return not model_id.lower().startswith("gemma")


def build_contents(
    system: str, messages: Sequence[Message], *, inline_system: bool
) -> list[types.Content]:
    """Convert messages to SDK contents, optionally inlining the system prompt."""
    contents: list[types.Content] = []
    for index, message in enumerate(messages):
        text = message.text
        if inline_system and index == 0 and message.role == "user":
            text = f"{system}\n\n---\nUser message:\n{text}"
        contents.append(types.Content(role=message.role, parts=[types.Part(text=text)]))
    return contents


class GeminiChatModel:
    """A :class:`~kavach.llm.base.ChatModel` backed by the Gemini API free tier."""

    def __init__(
        self,
        client: genai.Client,
        model_id: str,
        quota: QuotaBudget,
        *,
        max_wait_s: float = 0.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        """Wrap a model.

        Args:
            client: Gemini API client from :func:`make_client`.
            model_id: Model to call (must be budgeted in ``quota``).
            quota: Free-tier budget shared by every caller in the process.
            max_wait_s: How long to wait for the per-minute window to reopen.
                ``0`` (the API default) never waits: the firewall falls back
                to its fail mode at once. Batch jobs pass ~65 s to pace
                themselves. The daily budget is never waited for.
            sleep: Injectable sleep, for tests.
        """
        self.client = client
        self.model_id = model_id
        self.quota = quota
        self.max_wait_s = max_wait_s
        self._sleep = sleep

    async def _acquire(self) -> None:
        while not self.quota.try_acquire(self.model_id):
            wait = self.quota.seconds_until_available(self.model_id)
            if wait is None or wait > self.max_wait_s:
                raise QuotaExhaustedError(f"free-tier budget exhausted for {self.model_id}")
            await self._sleep(wait + 0.05)

    async def generate(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        max_output_tokens: int = 512,
        response_json: bool = False,
    ) -> str:
        """Generate a deterministic (temperature 0) reply."""
        await self._acquire()
        native_system = supports_system_instruction(self.model_id)
        config = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=max_output_tokens,
            system_instruction=system if native_system else None,
            # Gemma models on the Gemini API do not support JSON mode; the judge
            # prompt asks for JSON anyway and the parser is strict.
            response_mime_type="application/json" if response_json and native_system else None,
        )
        try:
            response = await self.client.aio.models.generate_content(
                model=self.model_id,
                contents=build_contents(system, messages, inline_system=not native_system),
                config=config,
            )
        except errors.APIError as exc:
            if exc.code == 429:
                self.quota.record_rate_limited(self.model_id, retry_after_seconds(exc))
                raise RateLimitedError(f"{self.model_id} rate limited") from exc
            raise
        return response.text or ""
