"""Request / response models for the Kavach HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kavach.quota import QuotaSnapshot
from kavach.types import LayerResult, Signal, Verdict

# Hard schema cap; the configurable (smaller) limit is enforced by the pipeline.
HARD_MAX_CHARS = 100_000
MAX_DOCUMENTS = 20


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class ScanInputRequest(_Strict):
    text: str = Field(min_length=1, max_length=HARD_MAX_CHARS)
    direction: Literal["input", "context"] = "input"


class ScanOutputRequest(_Strict):
    text: str = Field(min_length=1, max_length=HARD_MAX_CHARS)
    system_prompt: str | None = Field(default=None, max_length=HARD_MAX_CHARS)
    canary: str | None = Field(default=None, max_length=64)


class Document(_Strict):
    source: str = Field(default="document", max_length=200)
    text: str = Field(min_length=1, max_length=HARD_MAX_CHARS)


class ContextRequest(_Strict):
    documents: list[Document] = Field(min_length=1, max_length=MAX_DOCUMENTS)


class HardenRequest(_Strict):
    system_prompt: str = Field(min_length=1, max_length=HARD_MAX_CHARS)


class SignalOut(BaseModel):
    layer: str
    category: str
    score: float
    rule_id: str
    evidence: str
    view: str
    remediated: bool

    @classmethod
    def of(cls, s: Signal) -> SignalOut:
        return cls(
            layer=s.layer,
            category=s.category.value,
            score=s.score,
            rule_id=s.rule_id,
            evidence=s.evidence,
            view=s.view,
            remediated=s.remediated,
        )


class LayerOut(BaseModel):
    layer: str
    latency_ms: float
    signal_count: int
    skipped: bool
    error: str | None

    @classmethod
    def of(cls, r: LayerResult) -> LayerOut:
        return cls(
            layer=r.layer,
            latency_ms=r.latency_ms,
            signal_count=len(r.signals),
            skipped=r.skipped,
            error=r.error,
        )


class VerdictOut(BaseModel):
    action: str
    risk_score: float
    direction: str
    categories: list[str]
    owasp: list[str]
    explanation: str
    latency_ms: float
    sanitized_text: str | None
    signals: list[SignalOut]
    layers: list[LayerOut]

    @classmethod
    def of(cls, v: Verdict) -> VerdictOut:
        return cls(
            action=v.action.value,
            risk_score=v.risk_score,
            direction=v.direction.value,
            categories=[c.value for c in v.categories],
            owasp=list(v.owasp),
            explanation=v.explanation,
            latency_ms=v.latency_ms,
            sanitized_text=v.sanitized_text,
            signals=[SignalOut.of(s) for s in v.signals],
            layers=[LayerOut.of(r) for r in v.layers],
        )


class ContextItemOut(BaseModel):
    source: str
    verdict: VerdictOut
    spotlighted: str | None


class HardenResponse(BaseModel):
    hardened_prompt: str
    canary: str


class QuotaOut(BaseModel):
    model_id: str
    used_today: int
    daily_budget: int
    remaining_today: int
    used_last_minute: int
    minute_budget: int
    cooling_down: bool

    @classmethod
    def of(cls, q: QuotaSnapshot) -> QuotaOut:
        return cls(
            model_id=q.model_id,
            used_today=q.used_today,
            daily_budget=q.daily_budget,
            remaining_today=q.remaining_today,
            used_last_minute=q.used_last_minute,
            minute_budget=q.minute_budget,
            cooling_down=q.cooling_down,
        )


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    regex_engine: str
    live_llm: bool
