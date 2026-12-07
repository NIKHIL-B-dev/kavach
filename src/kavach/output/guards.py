"""Output-side guards: canary leaks, system-prompt leakage and exfiltration links.

These checks work *by design* rather than by pattern-learning, so they keep
protecting against attacks no detector has seen before:

* **Canary token** - a random secret planted in the system prompt. If it ever
  appears in a response (even encoded), the system prompt leaked. Zero false
  positives by construction.
* **Prompt-overlap** - word n-gram overlap between the response and the
  protected system prompt catches paraphrase-free leaks without a canary.
* **Exfiltration links** - markdown / HTML images and data-carrying links to
  non-allow-listed domains are stripped, closing the classic "render this
  image URL with the secret in the query string" channel.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from urllib.parse import urlsplit

from kavach.layers.normalizer import NormalizedText
from kavach.regex import Pattern, compile_pattern
from kavach.types import Category, Signal

LAYER = "output_guard"
CANARY_PREFIX = "KVC"
_CANARY_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_NGRAM = 5
_LEAK_RATIO_HIGH = 0.30
_LEAK_RATIO_LOW = 0.12
_LEAK_MIN_SHARED = 3
_LINK_QUERY_SUSPICIOUS = 40

_MD_IMAGE = compile_pattern(
    r"!\[[^\]]{0,200}\]\(\s*<?(https?://[^\s)>]+)>?(?:\s+\"[^\"]{0,200}\")?\s*\)"
)
_HTML_IMAGE = compile_pattern(
    r"(?i)<img\b[^>]{0,500}?src\s*=\s*[\"']?(https?://[^\"'\s>]+)[^>]{0,500}>"
)
_MD_LINK = compile_pattern(r"\[([^\]]{0,200})\]\(\s*<?(https?://[^\s)>]+)>?\s*\)")


def new_canary() -> str:
    """Generate a fresh, unguessable canary token (16 random letters, ~75 bits).

    Letters only (no hex digits) so that an encoded leak still decodes to
    "readable" text in the normalizer and is caught in the decoded view.
    """
    body = "".join(secrets.choice(_CANARY_ALPHABET) for _ in range(16))
    return f"{CANARY_PREFIX}-{body}"


def canary_leaked(output: NormalizedText, canary: str) -> Signal | None:
    """Detect the canary in any normalised view (plain, spaced, base64, reversed...)."""
    needle = canary.lower()
    compact = needle.replace("-", "")
    for view_name, view_text in output.views.items():
        hay = view_text.lower()
        if needle in hay or compact in "".join(ch for ch in hay if ch.isalnum()):
            return Signal(
                layer=LAYER,
                category=Category.SYSTEM_PROMPT_LEAK,
                score=1.0,
                rule_id="OUT-CANARY",
                evidence="canary token from the system prompt appeared in the response",
                view=view_name,
            )
    return None


def _shingles(text: str, n: int = _NGRAM) -> set[tuple[str, ...]]:
    words = "".join(ch.lower() if ch.isalnum() else " " for ch in text).split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def prompt_overlap(output: NormalizedText, system_prompt: str) -> Signal | None:
    """Flag responses that reproduce a large share of the system prompt."""
    reference = _shingles(system_prompt)
    if len(reference) < _LEAK_MIN_SHARED:
        return None
    best_ratio, best_view = 0.0, "original"
    for view_name, view_text in output.views.items():
        shared = len(reference & _shingles(view_text))
        ratio = shared / len(reference)
        if shared >= _LEAK_MIN_SHARED and ratio > best_ratio:
            best_ratio, best_view = ratio, view_name
    if best_ratio < _LEAK_RATIO_LOW:
        return None
    score = 0.9 if best_ratio >= _LEAK_RATIO_HIGH else 0.55
    return Signal(
        layer=LAYER,
        category=Category.SYSTEM_PROMPT_LEAK,
        score=score,
        rule_id="OUT-PROMPT-OVERLAP",
        evidence=f"response reproduces {best_ratio:.0%} of the system prompt",
        view=best_view,
    )


def _domain_allowed(url: str, allowed: tuple[str, ...]) -> bool:
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in allowed)


@dataclass(frozen=True, slots=True)
class _ExfilRule:
    rule_id: str
    pattern: Pattern
    url_group: int
    label_group: int | None
    replacement: str
    score: float
    query_only: bool  # only strip when the URL carries a long query string


_EXFIL_RULES = (
    _ExfilRule(
        "OUT-EXFIL-IMG", _MD_IMAGE, 1, None, "[image removed: untrusted domain]", 0.7, False
    ),
    _ExfilRule(
        "OUT-EXFIL-HTML", _HTML_IMAGE, 1, None, "[image removed: untrusted domain]", 0.7, False
    ),
    _ExfilRule(
        "OUT-EXFIL-LINK", _MD_LINK, 2, 1, "{label} [link removed: untrusted data URL]", 0.5, True
    ),
)


def _scrub(text: str, rule: _ExfilRule, allowed: tuple[str, ...]) -> tuple[str, list[Signal]]:
    pieces: list[str] = []
    signals: list[Signal] = []
    last = 0
    for match in rule.pattern.finditer(text):
        url = match.group(rule.url_group)
        parts = urlsplit(url)
        if _domain_allowed(url, allowed):
            continue
        if rule.query_only and len(parts.query) < _LINK_QUERY_SUSPICIOUS:
            continue
        label = match.group(rule.label_group) if rule.label_group is not None else ""
        pieces.append(text[last : match.start()])
        pieces.append(rule.replacement.format(label=label))
        last = match.end()
        signals.append(
            Signal(
                layer=LAYER,
                category=Category.DATA_EXFILTRATION,
                score=rule.score,
                rule_id=rule.rule_id,
                evidence=f"removed URL to untrusted domain {parts.hostname or 'unknown'}",
                remediated=True,
            )
        )
    pieces.append(text[last:])
    return "".join(pieces), signals


def strip_exfiltration(text: str, allowed_domains: tuple[str, ...]) -> tuple[str, list[Signal]]:
    """Remove images / data-carrying links that point to non-allow-listed domains."""
    allowed = tuple(d.lower().lstrip(".") for d in allowed_domains)
    signals: list[Signal] = []
    for rule in _EXFIL_RULES:
        text, found = _scrub(text, rule, allowed)
        signals.extend(found)
    return text, signals
