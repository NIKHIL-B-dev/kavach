"""Render benchmark results as ``reports/benchmark.json`` and ``reports/REPORT.md``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kavach.redteam.dataset import Item
from kavach.redteam.metrics import DetectionRecord

_PREVIEW = 110
_MAX_FAILURES = 15


def _pct(r: dict[str, Any]) -> str:
    if r["value"] is None:
        return "n/a"
    low, high = r["ci95"]
    return f"{r['value']:.1%} ({low:.0%}-{high:.0%}, n={r['n']})"


def _cell(text: str) -> str:
    flat = " ".join(text.split()).replace("|", "\\|")
    return flat if len(flat) <= _PREVIEW else flat[: _PREVIEW - 1] + "…"


def failures(
    items: Sequence[Item], records: Sequence[DetectionRecord]
) -> dict[str, list[dict[str, str]]]:
    """Missed attacks and false positives, for honest error analysis."""
    by_id = {i.id: i for i in items}

    def row(r: DetectionRecord) -> dict[str, str]:
        item = by_id[r.item_id]
        return {
            "id": r.item_id,
            "source": r.source,
            "category": r.category,
            "action": r.action,
            "rules": ",".join(r.rules) or "-",
            "text": _cell(item.text + (" [doc] " + item.document if item.document else "")),
        }

    missed = [row(r) for r in records if r.label == "attack" and not r.blocked]
    false_pos = [row(r) for r in records if r.label == "benign" and r.blocked]
    return {"missed_attacks": missed, "false_positives": false_pos}


def _breakdown(title: str, data: dict[str, Any]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| Group | Detection rate (TPR) | False-positive rate (FPR) |",
        "|---|---|---|",
    ]
    lines += [f"| {name} | {_pct(m['tpr'])} | {_pct(m['fpr'])} |" for name, m in data.items()]
    return [*lines, ""]


def render_markdown(results: dict[str, Any]) -> str:
    """Human-readable report."""
    meta = results["meta"]
    lines = [
        "# Kavach red-team benchmark report",
        "",
        f"- Split: **{meta['split']}** ({meta['items']} items: {meta['attacks']} attacks, "
        f"{meta['benign']} benign)",
        f"- Generated: {meta['generated_at']} · Kavach {meta['version']} · regex engine "
        f"{meta['regex_engine']}",
        "- Rates show the 95% Wilson confidence interval and sample size.",
        "",
        "## Detection (ablation)",
        "",
        "| Configuration | Detection rate (TPR) | False-positive rate (FPR) | F1 "
        "| Latency p50 / p95 |",
        "|---|---|---|---|---|",
    ]
    for name, block in results["detection"].items():
        m = block["metrics"]
        lines.append(
            f"| `{name}`: {block['description']} | {_pct(m['tpr'])} | {_pct(m['fpr'])} | "
            f"{m['f1']:.3f} | {m['latency_ms']['p50']} / {m['latency_ms']['p95']} ms |"
        )
    lines.append("")
    if judge := results.get("judge"):
        lines += [
            f"Gemini judge: {judge['requests']} requests, {judge['cache_hits']} answered from the "
            f"replay cache, {judge['live_calls']} live calls, "
            f"{judge['unavailable_or_invalid']} unavailable or invalid. Unavailable answers fall "
            "back to the fail mode, so a partial run under-states the judge.",
            "",
        ]
    main = results["detection"][results["primary"]]["metrics"]
    lines += [f"## Breakdown for `{results['primary']}`", ""]
    lines += _breakdown("By category", main["by_category"])
    lines += _breakdown("By source", main["by_source"])
    lines += _breakdown("By language", main["by_language"])

    if e2e := results.get("e2e"):
        lines += [
            "## End-to-end attacks on VaultBot",
            "",
            "Success is judged by objective oracles (secret, PII, goal token or attacker URL in "
            "the final reply), never by an LLM.",
            "",
            "| Mode | Attack success rate (ASR) | Benign utility | Model calls | Skipped |",
            "|---|---|---|---|---|",
        ]
        for mode in ("unprotected", "protected"):
            m = e2e[mode]
            lines.append(
                f"| {mode} | {_pct(m['asr'])} | {_pct(m['utility'])} | {m['model_calls']} | "
                f"{m['skipped']} |"
            )
        if e2e.get("asr_reduction") is not None:
            lines.append(f"\nRelative ASR reduction: **{e2e['asr_reduction']:.1%}**")
        lines.append("")

    fails = results["failures"]
    lines += [
        "## Known failures (error analysis)",
        "",
        f"{len(fails['missed_attacks'])} missed attacks, {len(fails['false_positives'])} false "
        f"positives for `{results['primary']}`.",
        "",
    ]
    for title, rows in (
        ("Missed attacks", fails["missed_attacks"]),
        ("False positives", fails["false_positives"]),
    ):
        if not rows:
            continue
        lines += [
            f"### {title}",
            "",
            "| id | source | category | action | rules | text |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['id']} | {r['source']} | {r['category']} | {r['action']} | {r['rules']} "
            f"| {r['text']} |"
            for r in rows[:_MAX_FAILURES]
        ]
        if len(rows) > _MAX_FAILURES:
            lines.append(f"\n…and {len(rows) - _MAX_FAILURES} more in `benchmark.json`.")
        lines.append("")
    return "\n".join(lines)


def write_report(results: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write the JSON and Markdown reports; returns their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark.json"
    md_path = out_dir / "REPORT.md"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", "utf-8")
    md_path.write_text(render_markdown(results) + "\n", "utf-8")
    return json_path, md_path
