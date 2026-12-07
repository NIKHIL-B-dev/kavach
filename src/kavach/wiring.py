"""Build optional, quota-bound layers from settings (keeps ``api`` and ``cli`` thin)."""

from __future__ import annotations

from kavach.config import Settings
from kavach.layers.judge import GeminiJudge
from kavach.llm.base import ChatModel
from kavach.quota import QuotaBudget


def build_judge(
    settings: Settings,
    quota: QuotaBudget,
    *,
    model: ChatModel | None = None,
    max_wait_s: float = 0.0,
) -> GeminiJudge | None:
    """Return a Gemini judge, or ``None`` when it is disabled or not configured.

    Live calls need ``KAVACH_LIVE_LLM=true`` and ``KAVACH_GEMINI_API_KEY`` (from a
    billing-free AI Studio project). ``model`` overrides the live model, e.g. with
    a replay-cached one for the benchmark.
    """
    if not settings.judge_enabled:
        return None
    if model is None:
        if not settings.live_llm or settings.gemini_api_key is None:
            return None
        from kavach.llm.gemini import GeminiChatModel, make_client  # noqa: PLC0415 - optional

        model = GeminiChatModel(
            make_client(settings.gemini_api_key.get_secret_value()),
            settings.load_models().judge.id,
            quota,
            max_wait_s=max_wait_s,
        )
    return GeminiJudge(
        model,
        app_context=settings.judge_app_context,
        min_confidence=settings.judge_min_confidence,
        timeout_s=settings.judge_timeout_s,
    )
