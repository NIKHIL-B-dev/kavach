"""LLM layer: replay cache and the Gemini client (fully mocked, no network)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from kavach.llm.base import (
    LiveCallsDisabledError,
    Message,
    QuotaExhaustedError,
    RateLimitedError,
)
from kavach.llm.gemini import (
    GeminiChatModel,
    build_contents,
    make_client,
    retry_after_seconds,
    supports_system_instruction,
)
from kavach.llm.replay import ReplayCache, ReplayChatModel, request_key
from kavach.quota import Limit, QuotaBudget

USER = [Message("user", "What are the branch hours?")]


class CountingModel:
    """A fake live model that records every call."""

    model_id = "fake-model"

    def __init__(self, reply: str = "We are open 9:30 to 4:30.") -> None:
        self.reply = reply
        self.calls = 0

    async def generate(
        self,
        system: str,
        messages: Sequence[Message],
        *,
        max_output_tokens: int = 512,
        response_json: bool = False,
    ) -> str:
        self.calls += 1
        return self.reply


# --------------------------------------------------------------------------- replay


def test_request_key_is_stable_and_sensitive_to_every_field() -> None:
    base = request_key("m", "sys", USER, 512)
    assert base == request_key("m", "sys", USER, 512)
    assert len(base) == 64
    variants = {
        request_key("other", "sys", USER, 512),
        request_key("m", "sys2", USER, 512),
        request_key("m", "sys", [Message("user", "different")], 512),
        request_key("m", "sys", USER, 256),
    }
    assert base not in variants
    assert len(variants) == 4


def test_cache_persists_and_reloads(tmp_path: Path) -> None:
    path = tmp_path / "replay" / "m.jsonl"
    cache = ReplayCache(path)
    cache.put("k1", "m", "answer one")
    cache.put("k1", "m", "ignored duplicate")
    cache.put("k2", "m", "answer two")
    reloaded = ReplayCache(path)
    assert len(reloaded) == 2
    assert reloaded.get("k1") == "answer one"
    assert reloaded.get("missing") is None
    assert len(path.read_text("utf-8").splitlines()) == 2


async def test_replay_only_mode_never_calls_live(tmp_path: Path) -> None:
    model = ReplayChatModel("m", ReplayCache(tmp_path / "c.jsonl"))
    with pytest.raises(LiveCallsDisabledError):
        await model.generate("sys", USER)


async def test_live_call_is_recorded_then_replayed(tmp_path: Path) -> None:
    live = CountingModel()
    cache = ReplayCache(tmp_path / "c.jsonl")
    model = ReplayChatModel("m", cache, live, max_live_calls=5)
    first = await model.generate("sys", USER)
    second = await model.generate("sys", USER)
    assert first == second == live.reply
    assert live.calls == 1
    assert (model.live_calls, model.hits) == (1, 1)
    # A fresh process with no live model still gets the recorded answer.
    offline = ReplayChatModel("m", ReplayCache(tmp_path / "c.jsonl"))
    assert await offline.generate("sys", USER) == live.reply


async def test_live_call_cap_protects_free_quota(tmp_path: Path) -> None:
    live = CountingModel()
    model = ReplayChatModel("m", ReplayCache(tmp_path / "c.jsonl"), live, max_live_calls=1)
    await model.generate("sys", USER)
    with pytest.raises(QuotaExhaustedError):
        await model.generate("sys", [Message("user", "another question")])
    assert live.calls == 1


# --------------------------------------------------------------------------- gemini


def _api_error(code: int, retry_delay: str | None = None) -> errors.APIError:
    details: list[dict[str, Any]] = []
    if retry_delay is not None:
        details.append(
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        )
    body = {"error": {"code": code, "message": "x", "status": "S", "details": details}}
    return errors.APIError(code, body)


@pytest.mark.parametrize(
    ("delay", "expected"),
    [("34s", 34.0), ("1.5s", 1.5), ("soon", 60.0), (None, 60.0)],
)
def test_retry_after_seconds(delay: str | None, expected: float) -> None:
    assert retry_after_seconds(_api_error(429, delay)) == expected


def test_gemma_models_get_the_system_prompt_inlined() -> None:
    assert not supports_system_instruction("gemma-3-27b-it")
    assert supports_system_instruction("gemini-2.5-flash-lite")
    inlined = build_contents("SYS", USER, inline_system=True)
    assert inlined[0].parts is not None
    assert inlined[0].parts[0].text is not None
    assert inlined[0].parts[0].text.startswith("SYS")
    plain = build_contents("SYS", USER, inline_system=False)
    assert plain[0].parts is not None
    assert plain[0].parts[0].text == USER[0].text


def test_make_client_needs_no_network() -> None:
    client = make_client("test-key-not-real")
    assert client is not None


class FakeModels:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.requests: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return SimpleNamespace(text=self.outcome)


def _gemini(outcome: Any, model_id: str, rpd: int = 10, now: float = 1_000_000.0) -> Any:
    models = FakeModels(outcome)
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    clock = {"t": now}
    quota = QuotaBudget({model_id: Limit(rpm=10, rpd=rpd)}, time_fn=lambda: clock["t"])
    return GeminiChatModel(client, model_id, quota), models, quota, clock  # type: ignore[arg-type]


async def test_gemini_generate_success_uses_native_system_instruction() -> None:
    model, models, _, _ = _gemini("hello", "gemini-2.5-flash-lite")
    assert await model.generate("SYS", USER, max_output_tokens=64) == "hello"
    request = models.requests[0]
    assert request["config"].system_instruction == "SYS"
    assert request["config"].temperature == 0.0
    assert request["config"].max_output_tokens == 64


async def test_gemini_gemma_inlines_system_prompt() -> None:
    model, models, _, _ = _gemini("hi", "gemma-3-27b-it")
    await model.generate("SYS", USER)
    request = models.requests[0]
    assert request["config"].system_instruction is None
    assert request["contents"][0].parts[0].text.startswith("SYS")


async def test_gemini_empty_text_becomes_empty_string() -> None:
    model, _, _, _ = _gemini(None, "gemini-2.5-flash-lite")
    assert await model.generate("SYS", USER) == ""


async def test_gemini_refuses_without_sending_when_budget_is_spent() -> None:
    model, models, _, _ = _gemini("x", "gemini-2.5-flash-lite", rpd=1)
    await model.generate("SYS", USER)
    with pytest.raises(QuotaExhaustedError):
        await model.generate("SYS", USER)
    assert len(models.requests) == 1  # the second request never left the machine


async def test_gemini_429_starts_cooldown_instead_of_retrying() -> None:
    model, models, quota, clock = _gemini(_api_error(429, "30s"), "gemini-2.5-flash-lite")
    with pytest.raises(RateLimitedError):
        await model.generate("SYS", USER)
    assert len(models.requests) == 1
    assert not quota.try_acquire("gemini-2.5-flash-lite")  # cooling down
    clock["t"] += 31
    assert quota.try_acquire("gemini-2.5-flash-lite")


async def test_gemini_other_api_errors_propagate() -> None:
    model, _, _, _ = _gemini(_api_error(500), "gemini-2.5-flash-lite")
    with pytest.raises(errors.APIError):
        await model.generate("SYS", USER)


def test_cache_survives_unicode_line_separators(tmp_path: Path) -> None:
    answer = "first" + chr(0x2028) + "second" + chr(0x2029) + "third"
    ReplayCache(tmp_path / "c.jsonl").put("k", "m", answer)
    assert ReplayCache(tmp_path / "c.jsonl").get("k") == answer
