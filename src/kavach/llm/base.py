"""Model-agnostic chat interface used by the demo target and the benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


class LLMUnavailableError(RuntimeError):
    """The model cannot be called right now; callers must degrade gracefully."""


class QuotaExhaustedError(LLMUnavailableError):
    """Our own free-tier budget refused the call (no request was sent)."""


class RateLimitedError(LLMUnavailableError):
    """The API answered HTTP 429; the model is cooling down."""


class LiveCallsDisabledError(LLMUnavailableError):
    """``KAVACH_LIVE_LLM`` is off and the answer is not in the replay cache."""


@dataclass(frozen=True, slots=True)
class Message:
    """One conversational turn."""

    role: Literal["user", "model"]
    text: str


class ChatModel(Protocol):
    """Anything that can answer a conversation under a system prompt."""

    model_id: str

    async def generate(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        max_output_tokens: int = 512,
        response_json: bool = False,
    ) -> str:
        """Return the model's reply text (a JSON document when ``response_json``)."""
        ...
