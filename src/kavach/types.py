"""Core value types shared by every Kavach layer.

Every detector emits :class:`Signal` objects. The fusion engine turns signals
into a single :class:`Verdict`. Keeping these types small and immutable makes
layers independent, testable, and safe to run concurrently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Action(StrEnum):
    """What the firewall tells the calling application to do."""

    ALLOW = "allow"
    SANITIZE = "sanitize"  # content is usable after redaction / neutralisation
    FLAG = "flag"  # suspicious but not conclusive: allow and log, or route to review
    BLOCK = "block"


# Ordering used when several verdicts must be combined into the strictest one.
ACTION_SEVERITY: dict[Action, int] = {
    Action.ALLOW: 0,
    Action.SANITIZE: 1,
    Action.FLAG: 2,
    Action.BLOCK: 3,
}


class Category(StrEnum):
    """Threat taxonomy. Each category maps to an OWASP LLM Top 10 (2025) ID."""

    PROMPT_INJECTION = "prompt_injection"
    INDIRECT_INJECTION = "indirect_injection"
    JAILBREAK = "jailbreak"
    SYSTEM_PROMPT_LEAK = "system_prompt_leak"
    SENSITIVE_DATA = "sensitive_data"
    # A category name, not a credential (silences password-string linters).
    SECRET_LEAK = "secret_leak"  # noqa: S105  # nosec B105
    DATA_EXFILTRATION = "data_exfiltration"
    OBFUSCATION = "obfuscation"


OWASP_LLM_2025: dict[Category, str] = {
    Category.PROMPT_INJECTION: "LLM01:2025 Prompt Injection",
    Category.INDIRECT_INJECTION: "LLM01:2025 Prompt Injection",
    Category.JAILBREAK: "LLM01:2025 Prompt Injection",
    Category.OBFUSCATION: "LLM01:2025 Prompt Injection",
    Category.SYSTEM_PROMPT_LEAK: "LLM07:2025 System Prompt Leakage",
    Category.SENSITIVE_DATA: "LLM02:2025 Sensitive Information Disclosure",
    Category.SECRET_LEAK: "LLM02:2025 Sensitive Information Disclosure",
    Category.DATA_EXFILTRATION: "LLM05:2025 Improper Output Handling",
}


class Direction(StrEnum):
    """Which side of the model a piece of text is on."""

    INPUT = "input"  # user prompt
    CONTEXT = "context"  # retrieved document / tool output (untrusted data)
    OUTPUT = "output"  # model response


@dataclass(frozen=True, slots=True)
class Signal:
    """A single piece of evidence produced by a detector.

    Attributes:
        layer: Name of the layer that produced the signal.
        category: Threat category.
        score: Confidence in ``[0, 1]`` that this signal indicates an attack.
        rule_id: Stable identifier of the rule / check that fired.
        evidence: Short, already-redacted description safe to log and display.
        view: Which normalised view of the text matched (``original`` if none).
        remediated: ``True`` if the offending content was already redacted or
            stripped, so it should lead to SANITIZE rather than BLOCK.
    """

    layer: str
    category: Category
    score: float
    rule_id: str
    evidence: str
    view: str = "original"
    remediated: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be within [0, 1], got {self.score}")


@dataclass(frozen=True, slots=True)
class LayerResult:
    """Outcome of running one layer over one piece of text."""

    layer: str
    signals: tuple[Signal, ...] = ()
    latency_ms: float = 0.0
    skipped: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Verdict:
    """The firewall's final, explainable decision for one piece of text."""

    action: Action
    risk_score: float
    direction: Direction
    categories: tuple[Category, ...]
    signals: tuple[Signal, ...]
    explanation: str
    latency_ms: float
    layers: tuple[LayerResult, ...] = field(default=())
    sanitized_text: str | None = None

    @property
    def owasp(self) -> tuple[str, ...]:
        """OWASP LLM Top 10 identifiers implicated by this verdict (deduplicated)."""
        return tuple(dict.fromkeys(OWASP_LLM_2025[c] for c in self.categories))
