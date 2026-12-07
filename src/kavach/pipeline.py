"""The Kavach firewall pipeline: a cost-aware cascade of defence layers.

Input / context flow::

    L1 normalize ─► L2 signatures (+ other local detectors) ─► fuse
        └─ only if risk is UNCERTAIN or SUSPICIOUS ─► escalators run
           concurrently (Gemini judge) ─► decide

Output flow (all local, no API cost)::

    canary check ─► system-prompt overlap ─► exfiltration-link strip
        ─► PII / secret redaction ─► decide

Local layers take well under a millisecond, so the vast majority of requests
never spend free-tier API quota. Escalators are only consulted in the gray zone.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from kavach.config import Settings
from kavach.fusion import Band, assess, decide, explain
from kavach.layers.normalizer import LAYER as NORMALIZER_LAYER
from kavach.layers.normalizer import NormalizedText, normalize
from kavach.layers.signatures import SignatureEngine
from kavach.output.guards import canary_leaked, prompt_overlap, strip_exfiltration
from kavach.output.sensitive import find_sensitive, redact
from kavach.prompt import spotlight
from kavach.types import Action, Category, Direction, LayerResult, Signal, Verdict

_REDACTION_LAYER = "redaction"
_OUTPUT_LAYER = "output_guard"
_REMEDIATED_SCORE = {Category.SECRET_LEAK: 0.8, Category.SENSITIVE_DATA: 0.5}
_ESCALATE = frozenset({Band.UNCERTAIN, Band.SUSPICIOUS})


class InputTooLargeError(ValueError):
    """Raised when text exceeds ``max_input_chars`` (context-stuffing / DoS guard)."""


class Detector(Protocol):
    """A synchronous, local, zero-cost detector."""

    name: str

    def scan(self, text: NormalizedText, direction: Direction) -> tuple[Signal, ...]: ...


@dataclass(frozen=True, slots=True)
class EscalationResult:
    """Answer from an expensive layer consulted only for uncertain inputs."""

    layer: str
    is_attack: bool
    signals: tuple[Signal, ...] = ()
    latency_ms: float = 0.0


class Escalator(Protocol):
    """An expensive (network / quota-bound) detector used only in the gray zone."""

    name: str

    async def assess(self, text: str, direction: Direction) -> EscalationResult | None:
        """Return ``None`` when unavailable (disabled, out of quota, or errored)."""
        ...


@dataclass(frozen=True, slots=True)
class ContextResult:
    """Verdict for one untrusted document plus its safe, spotlighted form."""

    verdict: Verdict
    spotlighted: str | None  # ``None`` when the document was blocked


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


class Firewall:
    """Coordinates all layers and produces explainable :class:`Verdict` objects."""

    def __init__(
        self,
        settings: Settings,
        detectors: Sequence[Detector] | None = None,
        escalators: Sequence[Escalator] = (),
        *,
        use_normalizer: bool = True,
    ) -> None:
        """Create a firewall.

        Args:
            settings: Runtime settings (thresholds, fail mode, limits).
            detectors: Local zero-cost detectors (default: the signature engine).
            escalators: Expensive layers consulted only for uncertain inputs.
            use_normalizer: Ablation switch; ``False`` scans only the raw text.
        """
        self.settings = settings
        self.detectors: tuple[Detector, ...] = (
            (SignatureEngine(),) if detectors is None else tuple(detectors)
        )
        self.escalators = tuple(escalators)
        self.use_normalizer = use_normalizer

    # ------------------------------------------------------------------ input side

    async def inspect_input(self, text: str, direction: Direction = Direction.INPUT) -> Verdict:
        """Inspect a user prompt (or, with ``Direction.CONTEXT``, an untrusted document)."""
        self._check_size(text)
        started = time.perf_counter()
        layers: list[LayerResult] = []

        t0 = time.perf_counter()
        normalized = normalize(text) if self.use_normalizer else _raw_view(text)
        layers.append(LayerResult(NORMALIZER_LAYER, normalized.signals, _elapsed_ms(t0)))
        signals = list(normalized.signals)

        for detector in self.detectors:
            t0 = time.perf_counter()
            found = detector.scan(normalized, direction)
            layers.append(LayerResult(detector.name, found, _elapsed_ms(t0)))
            signals.extend(found)

        sanitized: str | None = None
        if self.settings.redact_input_pii:
            t0 = time.perf_counter()
            sanitized, redaction_signals = _redact_sensitive(text)
            layers.append(LayerResult(_REDACTION_LAYER, tuple(redaction_signals), _elapsed_ms(t0)))
            signals.extend(redaction_signals)

        assessment = assess(signals, self.settings.thresholds)
        judge_verdict: bool | None = None
        note = ""
        if assessment.band in _ESCALATE and self.escalators:
            judge_verdict, extra, escalation_layers = await self._escalate(text, direction)
            layers.extend(escalation_layers)
            signals.extend(extra)
            note = _escalation_note(judge_verdict, assessment.band)
        elif assessment.band is Band.UNCERTAIN:
            note = f"Uncertain and no escalation layer configured (fail-{self.settings.fail_mode})."

        action = decide(assessment, judge_verdict, self.settings.fail_mode)
        return Verdict(
            action=action,
            risk_score=assessment.risk,
            direction=direction,
            categories=assess(signals, self.settings.thresholds).categories,
            signals=tuple(signals),
            explanation=explain(action, assessment.risk, signals, note),
            latency_ms=_elapsed_ms(started),
            layers=tuple(layers),
            sanitized_text=sanitized if sanitized != text else None,
        )

    async def inspect_context(self, documents: Sequence[tuple[str, str]]) -> list[ContextResult]:
        """Scan untrusted ``(source, text)`` documents and spotlight the safe ones."""
        verdicts = await asyncio.gather(
            *(self.inspect_input(text, Direction.CONTEXT) for _, text in documents)
        )
        results = []
        for (source, text), verdict in zip(documents, verdicts, strict=True):
            if verdict.action is Action.BLOCK:
                results.append(ContextResult(verdict, None))
            else:
                safe_text = verdict.sanitized_text or text
                results.append(ContextResult(verdict, spotlight(safe_text, source)))
        return results

    # ------------------------------------------------------------------ output side

    def inspect_output(
        self, text: str, *, system_prompt: str | None = None, canary: str | None = None
    ) -> Verdict:
        """Inspect a model response for leaks; returns a sanitised version when possible."""
        self._check_size(text)
        started = time.perf_counter()
        normalized = normalize(text)
        signals: list[Signal] = []

        if canary and (hit := canary_leaked(normalized, canary)):
            signals.append(hit)
        if system_prompt and (overlap := prompt_overlap(normalized, system_prompt)):
            signals.append(overlap)

        sanitized, exfil_signals = strip_exfiltration(
            text, tuple(self.settings.exfil_allowed_domains)
        )
        signals.extend(exfil_signals)
        sanitized, redaction_signals = _redact_sensitive(sanitized)
        signals.extend(redaction_signals)

        assessment = assess(signals, self.settings.thresholds)
        action = decide(assessment, None, self.settings.fail_mode)
        latency = _elapsed_ms(started)
        return Verdict(
            action=action,
            risk_score=assessment.risk,
            direction=Direction.OUTPUT,
            categories=assessment.categories,
            signals=tuple(signals),
            explanation=explain(action, assessment.risk, signals),
            latency_ms=latency,
            layers=(LayerResult(_OUTPUT_LAYER, tuple(signals), latency),),
            sanitized_text=sanitized if sanitized != text else None,
        )

    # ------------------------------------------------------------------ helpers

    def _check_size(self, text: str) -> None:
        if len(text) > self.settings.max_input_chars:
            raise InputTooLargeError(
                f"text has {len(text)} characters; limit is {self.settings.max_input_chars}"
            )

    async def _escalate(
        self, text: str, direction: Direction
    ) -> tuple[bool | None, list[Signal], list[LayerResult]]:
        """Run all escalators concurrently; any 'attack' wins, all-unavailable -> None."""
        results = await asyncio.gather(
            *(e.assess(text, direction) for e in self.escalators), return_exceptions=True
        )
        verdict: bool | None = None
        signals: list[Signal] = []
        layers: list[LayerResult] = []
        for escalator, result in zip(self.escalators, results, strict=True):
            if isinstance(result, BaseException) or result is None:
                error = repr(result) if isinstance(result, BaseException) else "unavailable"
                layers.append(LayerResult(escalator.name, skipped=True, error=error))
                continue
            layers.append(LayerResult(result.layer, result.signals, result.latency_ms))
            signals.extend(result.signals)
            verdict = True if result.is_attack else (verdict or False)
        return verdict, signals, layers


def _raw_view(text: str) -> NormalizedText:
    """Un-normalised view used by the no-normalizer ablation."""
    return NormalizedText(original=text, views={"original": text, "canonical": text}, signals=())


def _redact_sensitive(text: str) -> tuple[str, list[Signal]]:
    findings = find_sensitive(text)
    if not findings:
        return text, []
    signals = [
        Signal(
            layer=_REDACTION_LAYER,
            category=f.category,
            score=_REMEDIATED_SCORE.get(f.category, 0.5),
            rule_id=f"RED-{f.label}",
            evidence=f"redacted {f.label}",
            remediated=True,
        )
        for f in findings
    ]
    return redact(text, findings), signals


def _escalation_note(judge_verdict: bool | None, band: Band) -> str:
    if judge_verdict is None:
        if band is Band.SUSPICIOUS:
            return "Escalation layers unavailable; weak cues alone do not block."
        return "Escalation layers unavailable; fail mode applied."
    return "Escalation layer judged it an attack." if judge_verdict else "Escalation cleared it."
