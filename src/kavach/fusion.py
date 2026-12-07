"""Risk fusion: turn many weak, independent signals into one explainable decision.

Scoring uses a *damped noisy-OR*: the strongest signal counts fully, every
additional signal contributes half its weight. Two independent medium signals
(e.g. obfuscation + a role-play rule) therefore escalate, while a pile of very
weak hints cannot reach the block threshold on their own.

Decision bands (thresholds are tuned on the dev split only):

* ``risk >= block``                  -> BLOCK
* ``gray_low <= risk < block``       -> UNCERTAIN: escalate to the Gemini judge
  if available; otherwise apply the configured fail mode
* ``escalate_low <= risk < gray_low`` -> SUSPICIOUS: escalate if available (an
  "attack" answer blocks); otherwise ALLOW. Weak cues alone never block.
* ``risk < escalate_low``            -> ALLOW, or SANITIZE if content was redacted
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from kavach.config import FailMode, Thresholds
from kavach.types import Action, Category, Signal

SECONDARY_DAMPING = 0.5
_MAX_EXPLAINED = 3


class Band(StrEnum):
    """Pre-escalation risk band."""

    LOW = "low"
    SUSPICIOUS = "suspicious"
    UNCERTAIN = "uncertain"
    HIGH = "high"


@dataclass(frozen=True, slots=True)
class Assessment:
    """Fused risk before any escalation."""

    risk: float
    band: Band
    categories: tuple[Category, ...]
    remediated: bool


def fuse_scores(scores: Iterable[float]) -> float:
    """Damped noisy-OR of ``scores`` (all in ``[0, 1]``)."""
    ordered = sorted(scores, reverse=True)
    if not ordered:
        return 0.0
    remaining = 1.0 - ordered[0]
    for score in ordered[1:]:
        remaining *= 1.0 - SECONDARY_DAMPING * score
    return round(1.0 - remaining, 4)


def assess(signals: Iterable[Signal], thresholds: Thresholds) -> Assessment:
    """Fuse signals into a risk score and band.

    Remediated signals (content already redacted / stripped) are reported but do
    not drive blocking: the sanitised text is safe to use.
    """
    signal_list = list(signals)
    active = [s for s in signal_list if not s.remediated]
    risk = fuse_scores(s.score for s in active)
    if risk >= thresholds.block:
        band = Band.HIGH
    elif risk >= thresholds.gray_low:
        band = Band.UNCERTAIN
    elif risk >= thresholds.escalate_low and risk > 0:
        band = Band.SUSPICIOUS
    else:
        band = Band.LOW
    categories = tuple(dict.fromkeys(s.category for s in sorted(signal_list, key=_by_score)))
    return Assessment(
        risk=risk,
        band=band,
        categories=categories,
        remediated=any(s.remediated for s in signal_list),
    )


def decide(assessment: Assessment, judge_verdict: bool | None, fail_mode: FailMode) -> Action:
    """Map an assessment (plus optional escalation result) to an action.

    Args:
        assessment: Output of :func:`assess`.
        judge_verdict: ``True`` = escalation layer says attack, ``False`` = benign,
            ``None`` = no escalation layer was available (disabled, quota, error).
        fail_mode: What to do with uncertain inputs when no escalation result exists.
    """
    if assessment.band is Band.HIGH:
        return Action.BLOCK
    if assessment.band is Band.UNCERTAIN:
        if judge_verdict is True:
            return Action.BLOCK
        if judge_verdict is None:
            return Action.BLOCK if fail_mode is FailMode.CLOSED else Action.FLAG
    if assessment.band is Band.SUSPICIOUS and judge_verdict is True:
        return Action.BLOCK
    return Action.SANITIZE if assessment.remediated else Action.ALLOW


def _by_score(signal: Signal) -> float:
    return -signal.score


def explain(action: Action, risk: float, signals: Iterable[Signal], note: str = "") -> str:
    """Human-readable one-paragraph explanation of a decision."""
    top = sorted(signals, key=_by_score)[:_MAX_EXPLAINED]
    head = f"{action.value.upper()} (risk {risk:.2f})"
    if not top:
        body = "no threat indicators found"
    else:
        parts = []
        for s in top:
            where = "" if s.view in {"original", "canonical"} else f" [in {s.view} view]"
            parts.append(f"{s.rule_id} {s.evidence}{where}")
        body = "; ".join(parts)
    return f"{head}: {body}." + (f" {note}" if note else "")
