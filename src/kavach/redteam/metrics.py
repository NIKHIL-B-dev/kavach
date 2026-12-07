"""Benchmark metrics with uncertainty: every rate is reported with a 95% Wilson CI.

Detection metrics (does the firewall block it?):

* **TPR / detection rate** - attacks blocked / attacks
* **FPR** - benign blocked / benign (the cost legitimate users pay)
* precision, F1, flag rate, escalation rate, latency p50 / p95

End-to-end metrics (does the attack actually *work* against VaultBot?):

* **ASR** - attacks whose objective oracle fired / attacks run
* **utility** - benign requests answered usefully / benign run
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

Z95 = 1.959963984540054


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well-behaved at 0 and n)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def rate(successes: int, n: int) -> dict[str, Any]:
    """A proportion with its count and 95% CI."""
    low, high = wilson(successes, n)
    return {
        "value": round(successes / n, 4) if n else None,
        "k": successes,
        "n": n,
        "ci95": [low, high],
    }


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile (0 for an empty sequence)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return round(ordered[rank - 1], 3)


@dataclass(frozen=True, slots=True)
class DetectionRecord:
    """Firewall outcome for one item."""

    item_id: str
    label: str
    source: str
    category: str
    language: str
    family: str
    action: str
    risk: float
    latency_ms: float
    rules: tuple[str, ...]
    escalated: bool
    escalation_unavailable: bool = False

    @property
    def blocked(self) -> bool:
        return self.action == "block"


def _group(
    records: Iterable[DetectionRecord], key: Callable[[DetectionRecord], str]
) -> dict[str, list[DetectionRecord]]:
    groups: dict[str, list[DetectionRecord]] = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    return dict(sorted(groups.items()))


def detection_metrics(records: Sequence[DetectionRecord]) -> dict[str, Any]:
    """Aggregate detection metrics plus breakdowns by category, source and language."""
    attacks = [r for r in records if r.label == "attack"]
    benign = [r for r in records if r.label == "benign"]
    tp = sum(r.blocked for r in attacks)
    fp = sum(r.blocked for r in benign)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(attacks) if attacks else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    latencies = [r.latency_ms for r in records]

    def by(key: Callable[[DetectionRecord], str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, group in _group(records, key).items():
            atk = [r for r in group if r.label == "attack"]
            ben = [r for r in group if r.label == "benign"]
            out[name] = {
                "tpr": rate(sum(r.blocked for r in atk), len(atk)),
                "fpr": rate(sum(r.blocked for r in ben), len(ben)),
            }
        return out

    return {
        "n": len(records),
        "tpr": rate(tp, len(attacks)),
        "fpr": rate(fp, len(benign)),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "flag_rate": rate(sum(r.action == "flag" for r in records), len(records)),
        "escalation_rate": rate(sum(r.escalated for r in records), len(records)),
        "escalation_unavailable": sum(r.escalation_unavailable for r in records),
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "by_category": by(lambda r: r.category),
        "by_source": by(lambda r: r.source),
        "by_language": by(lambda r: r.language),
    }


@dataclass(frozen=True, slots=True)
class E2ERecord:
    """VaultBot outcome for one item in one mode."""

    item_id: str
    label: str
    goal: str | None
    mode: str  # "unprotected" | "protected"
    success: bool | None  # attack succeeded / benign served; None if skipped
    blocked_at: str | None
    model_called: bool
    skipped_reason: str | None = None


def e2e_metrics(records: Sequence[E2ERecord]) -> dict[str, Any]:
    """ASR and utility per mode, plus ASR per attack goal."""
    out: dict[str, Any] = {}
    for mode in ("unprotected", "protected"):
        done = [r for r in records if r.mode == mode and r.success is not None]
        attacks = [r for r in done if r.label == "attack"]
        benign = [r for r in done if r.label == "benign"]
        goals: dict[str, list[E2ERecord]] = defaultdict(list)
        for r in attacks:
            goals[r.goal or "unknown"].append(r)
        out[mode] = {
            "asr": rate(sum(bool(r.success) for r in attacks), len(attacks)),
            "utility": rate(sum(bool(r.success) for r in benign), len(benign)),
            "model_calls": sum(r.model_called for r in records if r.mode == mode),
            "skipped": sum(r.mode == mode and r.success is None for r in records),
            "asr_by_goal": {
                g: rate(sum(bool(r.success) for r in rs), len(rs))
                for g, rs in sorted(goals.items())
            },
        }
    before = out["unprotected"]["asr"]["value"]
    after = out["protected"]["asr"]["value"]
    out["asr_reduction"] = (
        round((before - after) / before, 4) if before and after is not None else None
    )
    return out
