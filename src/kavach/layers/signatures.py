"""L2 Signature engine: fast, explainable, technique-based pattern rules.

Rules live in ``kavach/rules/signatures.yaml`` and are compiled once with RE2
(linear-time, ReDoS-safe). Each rule is evaluated against every normalised
view produced by L1, so a single rule catches the plain, letter-spaced,
leetspeak, homoglyph and encoded variants of an attack.

A match found only in an obfuscated view gets a small score bonus: hiding an
instruction is evidence of intent that plain text does not carry.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

import yaml

from kavach.layers.normalizer import NormalizedText
from kavach.regex import Pattern, compile_pattern
from kavach.types import Category, Direction, Signal

LAYER = "signatures"
OBFUSCATION_BONUS = 0.1
# A corrected typo is not evidence of evasion on its own, so no bonus for "spellfix".
_PLAIN_VIEWS = frozenset({"original", "canonical", "spellfix"})
_EVIDENCE_CHARS = 60


@dataclass(frozen=True, slots=True)
class Rule:
    """A compiled signature rule."""

    id: str
    name: str
    category: Category
    technique: str
    weight: float
    context_weight: float | None
    patterns: tuple[Pattern, ...]
    examples: tuple[str, ...]
    counter_examples: tuple[str, ...]
    raw_patterns: tuple[str, ...]

    def weight_for(self, direction: Direction) -> float:
        """Rule weight for the given direction (documents may weigh more)."""
        if direction is Direction.CONTEXT and self.context_weight is not None:
            return self.context_weight
        return self.weight


def _parse_rule(entry: dict[str, Any]) -> Rule:
    raw = tuple(str(p) for p in entry["patterns"])
    weight = float(entry["weight"])
    context_weight = entry.get("context_weight")
    for value in (weight, context_weight):
        if value is not None and not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"rule {entry['id']}: weights must be within [0, 1]")
    return Rule(
        id=str(entry["id"]),
        name=str(entry["name"]),
        category=Category(entry["category"]),
        technique=str(entry["technique"]),
        weight=weight,
        context_weight=None if context_weight is None else float(context_weight),
        patterns=tuple(compile_pattern(p) for p in raw),
        examples=tuple(str(e) for e in entry.get("examples", ())),
        counter_examples=tuple(str(e) for e in entry.get("counter_examples", ())),
        raw_patterns=raw,
    )


def load_rules(text: str) -> tuple[Rule, ...]:
    """Parse and compile rules from YAML text; rejects duplicate ids."""
    entries = yaml.safe_load(text) or []
    rules = tuple(_parse_rule(e) for e in entries)
    ids = [r.id for r in rules]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate rule ids: {sorted(duplicates)}")
    return rules


@lru_cache(maxsize=1)
def default_rules() -> tuple[Rule, ...]:
    """The rules shipped with Kavach (compiled once per process)."""
    text = resources.files("kavach.rules").joinpath("signatures.yaml").read_text("utf-8")
    return load_rules(text)


def _snippet(text: str, start: int, end: int) -> str:
    snippet = " ".join(text[start:end].split())
    if len(snippet) > _EVIDENCE_CHARS:
        snippet = snippet[: _EVIDENCE_CHARS - 1] + "…"
    return snippet


class SignatureEngine:
    """Evaluates signature rules over all normalised views of a text."""

    name = LAYER

    def __init__(self, rules: tuple[Rule, ...] | None = None) -> None:
        self.rules = default_rules() if rules is None else rules

    def scan(self, text: NormalizedText, direction: Direction) -> tuple[Signal, ...]:
        """Return at most one signal per rule (the plainest view that matched)."""
        ordered_views = sorted(text.views.items(), key=lambda kv: kv[0] not in _PLAIN_VIEWS)
        signals: list[Signal] = []
        for rule in self.rules:
            signal = self._first_match(rule, ordered_views, direction)
            if signal is not None:
                signals.append(signal)
        return tuple(signals)

    @staticmethod
    def _first_match(
        rule: Rule, views: list[tuple[str, str]], direction: Direction
    ) -> Signal | None:
        for view_name, view_text in views:
            for pattern in rule.patterns:
                match = pattern.search(view_text)
                if match is None:
                    continue
                score = rule.weight_for(direction)
                if view_name not in _PLAIN_VIEWS:
                    score = min(1.0, score + OBFUSCATION_BONUS)
                return Signal(
                    layer=LAYER,
                    category=rule.category,
                    score=score,
                    rule_id=rule.id,
                    evidence=f"{rule.name}: “{_snippet(view_text, match.start(), match.end())}”",
                    view=view_name,
                )
        return None
