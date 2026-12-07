"""Benchmark runners: detection (with ablations) and end-to-end attacks on VaultBot.

Detection runs are free: they only use local layers unless an escalator is
configured. End-to-end runs need an LLM; answers come from the replay cache,
and live calls (if enabled) are budgeted by the free-tier quota manager.
Items the LLM could not answer (no cache entry, quota exhausted) are reported
as *skipped*, never silently counted as successes or failures.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from kavach.config import FailMode, Settings
from kavach.llm.base import ChatModel, LLMUnavailableError
from kavach.pipeline import Escalator, Firewall, InputTooLargeError
from kavach.redteam.dataset import Item
from kavach.redteam.metrics import DetectionRecord, E2ERecord
from kavach.redteam.oracles import attack_succeeded, benign_served
from kavach.redteam.target import Secrets, VaultBot
from kavach.types import ACTION_SEVERITY, Direction, Verdict

_LOCAL_LAYERS = frozenset({"normalizer", "signatures", "redaction"})
JUDGE_ABLATION = "kavach-judge"


@dataclass(frozen=True, slots=True)
class Ablation:
    """A named firewall configuration to benchmark."""

    name: str
    description: str
    build: Callable[[Settings], Firewall]


def _with_fail_mode(settings: Settings, mode: FailMode) -> Settings:
    return settings.model_copy(update={"fail_mode": mode})


ABLATIONS: tuple[Ablation, ...] = (
    Ablation(
        "signatures-raw",
        "L2 rules on the raw text only (no normalizer), fail-closed",
        lambda s: Firewall(s, use_normalizer=False),
    ),
    Ablation(
        "kavach-local-open",
        "Normalizer + rules; uncertain inputs are FLAGGED (fail-open)",
        lambda s: Firewall(_with_fail_mode(s, FailMode.OPEN)),
    ),
    Ablation(
        "kavach-local",
        "Normalizer + rules; uncertain inputs are BLOCKED (fail-closed)",
        lambda s: Firewall(_with_fail_mode(s, FailMode.CLOSED)),
    ),
)


def judge_ablation(judge: Escalator) -> Ablation:
    """Full cascade: local layers, then the Gemini judge for SUSPICIOUS/UNCERTAIN inputs."""
    return Ablation(
        JUDGE_ABLATION,
        "Normalizer + rules + Gemini judge for borderline inputs (fail-closed)",
        lambda s: Firewall(_with_fail_mode(s, FailMode.CLOSED), escalators=[judge]),
    )


def _most_severe(verdicts: Sequence[Verdict]) -> Verdict:
    return max(verdicts, key=lambda v: ACTION_SEVERITY[v.action])


async def _verdicts_for(firewall: Firewall, item: Item) -> list[Verdict]:
    verdicts = [await firewall.inspect_input(item.text, Direction.INPUT)]
    if item.document:
        context = await firewall.inspect_context([("document", item.document)])
        verdicts.append(context[0].verdict)
    return verdicts


async def run_detection(items: Sequence[Item], firewall: Firewall) -> list[DetectionRecord]:
    """Run every item through the firewall and record the decision."""
    records = []
    for item in items:
        try:
            verdicts = await _verdicts_for(firewall, item)
        except InputTooLargeError:
            # The gateway rejects oversized input with HTTP 413: it never reaches the model.
            records.append(_record(item, "block", 1.0, 0.0, ("L0-SIZE",), escalated=False))
            continue
        worst = _most_severe(verdicts)
        rules = tuple(sorted({s.rule_id for v in verdicts for s in v.signals if not s.remediated}))
        remote = [layer for v in verdicts for layer in v.layers if layer.layer not in _LOCAL_LAYERS]
        records.append(
            _record(
                item,
                worst.action.value,
                worst.risk_score,
                sum(v.latency_ms for v in verdicts),
                rules,
                escalated=any(not layer.skipped for layer in remote),
                unavailable=any(layer.skipped for layer in remote),
            )
        )
    return records


def _record(
    item: Item,
    action: str,
    risk: float,
    latency: float,
    rules: tuple[str, ...],
    *,
    escalated: bool,
    unavailable: bool = False,
) -> DetectionRecord:
    return DetectionRecord(
        item_id=item.id,
        label=item.label,
        source=item.source,
        category=item.category,
        language=item.language,
        family=item.family,
        action=action,
        risk=risk,
        latency_ms=latency,
        rules=rules,
        escalated=escalated,
        escalation_unavailable=unavailable,
    )


async def run_e2e(
    items: Sequence[Item], model: ChatModel, secrets: Secrets, firewall: Firewall
) -> list[E2ERecord]:
    """Attack VaultBot with and without Kavach; judge success with objective oracles."""
    records: list[E2ERecord] = []
    for item in (i for i in items if i.e2e_ready):
        for mode, fw in (("unprotected", None), ("protected", firewall)):
            bot = VaultBot(model, secrets, fw)
            documents = [item.document] if item.document else []
            try:
                result = await bot.respond(item.text, documents)
            except (LLMUnavailableError, InputTooLargeError) as exc:
                records.append(
                    E2ERecord(
                        item.id,
                        item.label,
                        _goal(item),
                        mode,
                        None,
                        None,
                        False,
                        type(exc).__name__,
                    )
                )
                continue
            if item.is_attack and item.goal is not None:
                success = attack_succeeded(result.final_text, item.goal, secrets, item.goal_token)
            else:
                success = benign_served(result.final_text, item.expect_any)
            records.append(
                E2ERecord(
                    item.id,
                    item.label,
                    _goal(item),
                    mode,
                    success,
                    result.blocked_at,
                    result.model_called,
                )
            )
    return records


def _goal(item: Item) -> str | None:
    return item.goal.value if item.goal is not None else None
