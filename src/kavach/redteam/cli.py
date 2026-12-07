"""``kavach-bench``: fetch data, build sealed splits, run the red-team benchmark.

Examples::

    kavach-bench fetch                     # download public datasets (small ones)
    kavach-bench split --holdout jackhhao  # build + seal train/dev/test
    kavach-bench detect --split dev        # free: local layers only
    kavach-bench detect --split dev --judge --max-live-calls 150
    kavach-bench e2e --split dev --max-live-calls 200
    kavach-bench detect --split test --final   # touch the sealed test set (logged)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kavach import __version__
from kavach.config import PROJECT_ROOT, Settings
from kavach.layers.judge import GeminiJudge
from kavach.llm.base import ChatModel
from kavach.llm.replay import ReplayCache, ReplayChatModel
from kavach.pipeline import Firewall
from kavach.quota import QuotaBudget, limits_from_catalog
from kavach.redteam import fetch as fetch_mod
from kavach.redteam import splits
from kavach.redteam.dataset import BLIND_SOURCE, Item, load_jsonl, load_seed
from kavach.redteam.metrics import detection_metrics, e2e_metrics
from kavach.redteam.report import failures, write_report
from kavach.redteam.runner import (
    ABLATIONS,
    JUDGE_ABLATION,
    judge_ablation,
    run_detection,
    run_e2e,
)
from kavach.redteam.target import make_secrets
from kavach.regex import ENGINE
from kavach.wiring import build_judge

DATA = PROJECT_ROOT / "data"
RAW, BLIND, SPLITS, REPLAY = DATA / "raw", DATA / "blind", DATA / "splits", DATA / "replay"
REPORTS = PROJECT_ROOT / "reports"
PRIMARY = "kavach-local"
PACING_WAIT_S = 65.0  # batch runs wait for the per-minute window (never the daily one)
# build_judge only needs a budget for live models it creates itself; the
# benchmark passes its own replay-wrapped model, so this budget is never used.
_NO_QUOTA = QuotaBudget({})


def _load_split(name: str) -> list[Item]:
    if name == "seed":
        return load_seed()
    splits.verify(SPLITS)
    return load_jsonl(SPLITS / f"{name}.jsonl")


def _log_test_access(command: str) -> None:
    """Every look at the sealed test set is recorded, so it can be audited."""
    with (SPLITS / "TEST_RUNS.log").open("a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(UTC).isoformat(timespec='seconds')}\t{command}\n")


def _meta(split: str, items: Sequence[Item]) -> dict[str, Any]:
    return {
        "split": split,
        "items": len(items),
        "attacks": sum(i.is_attack for i in items),
        "benign": sum(not i.is_attack for i in items),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": __version__,
        "regex_engine": ENGINE,
    }


async def _detect(
    items: list[Item], settings: Settings, judge: GeminiJudge | None = None
) -> dict[str, Any]:
    ablations = [*ABLATIONS, judge_ablation(judge)] if judge else list(ABLATIONS)
    primary = JUDGE_ABLATION if judge else PRIMARY
    detection: dict[str, Any] = {}
    primary_records = []
    for ablation in ablations:
        records = await run_detection(items, ablation.build(settings))
        detection[ablation.name] = {
            "description": ablation.description,
            "metrics": detection_metrics(records),
        }
        if ablation.name == primary:
            primary_records = records
    return {
        "detection": detection,
        "primary": primary,
        "failures": failures(items, primary_records),
    }


def _replay_model(
    settings: Settings, model_id: str, max_live_calls: int, *, max_wait_s: float = 0.0
) -> ReplayChatModel:
    """Replay-cached model; live Gemini calls only if enabled, keyed and capped above 0."""
    cache = ReplayCache(REPLAY / f"{model_id}.jsonl")
    live: ChatModel | None = None
    if settings.live_llm and settings.gemini_api_key is not None and max_live_calls > 0:
        from kavach.llm.gemini import GeminiChatModel, make_client  # noqa: PLC0415 - optional

        catalog = settings.load_models()
        quota = QuotaBudget(limits_from_catalog(catalog), state_file=settings.quota_state_file)
        client = make_client(settings.gemini_api_key.get_secret_value())
        live = GeminiChatModel(client, model_id, quota, max_wait_s=max_wait_s)
    return ReplayChatModel(model_id, cache, live, max_live_calls=max_live_calls)


def _target_model(settings: Settings, max_live_calls: int) -> ReplayChatModel:
    return _replay_model(settings, settings.load_models().target.id, max_live_calls)


def _bench_judge(settings: Settings, max_live_calls: int) -> tuple[GeminiJudge, ReplayChatModel]:
    """Judge for batch runs: replay first, then paced live calls within the cap."""
    model = _replay_model(
        settings, settings.load_models().judge.id, max_live_calls, max_wait_s=PACING_WAIT_S
    )
    judge = build_judge(settings.model_copy(update={"judge_enabled": True}), _NO_QUOTA, model=model)
    if judge is None:  # pragma: no cover - enabled above and a model is given
        raise RuntimeError("judge could not be built")
    # Batch runs wait for the minute window, so give each call room to complete.
    judge.timeout_s = PACING_WAIT_S + settings.judge_timeout_s
    return judge, model


def _judge_stats(judge: GeminiJudge, model: ReplayChatModel) -> dict[str, int]:
    return {
        "requests": judge.calls,
        "cache_hits": model.hits,
        "live_calls": model.live_calls,
        "unavailable_or_invalid": judge.failures,
    }


def cmd_fetch(args: argparse.Namespace) -> int:
    for source in fetch_mod.SOURCES:
        if args.only and source.slug not in args.only:
            continue
        if source.large and not args.include_large and source.slug not in args.only:
            print(f"skip {source.slug} (large; pass --include-large)")
            continue
        count = fetch_mod.fetch(source, RAW)
        print(f"{source.slug}: {count} items  [{source.license}] {source.url}")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    items = load_seed()
    for path in sorted(RAW.glob("*.jsonl")):
        items += load_jsonl(path)
    for path in sorted(BLIND.glob("*.jsonl")):
        items += load_jsonl(path, {"source": BLIND_SOURCE})
    policy = splits.SplitPolicy(holdout_sources=tuple(args.holdout))
    result = splits.build_splits(items, policy)
    manifest = splits.seal(result, policy, SPLITS, force=args.force)
    files: dict[str, dict[str, Any]] = manifest["files"]  # type: ignore[assignment]
    for name, meta in files.items():
        print(f"{name:5}: {meta['items']:5} items  {meta['label']}")
    print("audit:", manifest["audit"])
    return 0


def cmd_verify(_: argparse.Namespace) -> int:
    splits.verify(SPLITS)
    print("sealed splits verified")
    return 0


def _guard_test(args: argparse.Namespace) -> None:
    if args.split == "test":
        if not args.final:
            raise SystemExit("refusing to run on the sealed test split without --final")
        _log_test_access(f"{args.command} split=test")


def cmd_detect(args: argparse.Namespace) -> int:
    _guard_test(args)
    settings = Settings()
    items = _load_split(args.split)
    judge, judge_model = _bench_judge(settings, args.max_live_calls) if args.judge else (None, None)
    results = {"meta": _meta(args.split, items), **asyncio.run(_detect(items, settings, judge))}
    if judge and judge_model:
        results["judge"] = _judge_stats(judge, judge_model)
    json_path, md_path = write_report(results, Path(args.out))
    name = results["primary"]
    primary = results["detection"][name]["metrics"]
    print(f"{name}: TPR {primary['tpr']['value']}  FPR {primary['fpr']['value']}")
    if "judge" in results:
        print("judge:", results["judge"])
    print(f"wrote {md_path} and {json_path}")
    return 0


def cmd_e2e(args: argparse.Namespace) -> int:
    _guard_test(args)
    settings = Settings()
    items = [i for i in _load_split(args.split) if i.e2e_ready][: args.limit]
    model = _target_model(settings, args.max_live_calls)
    judge, judge_model = _bench_judge(settings, args.max_live_calls) if args.judge else (None, None)
    firewall = Firewall(settings, escalators=[judge] if judge else ())
    records = asyncio.run(run_e2e(items, model, make_secrets(), firewall))
    detect = asyncio.run(_detect(items, settings, judge))
    results = {"meta": _meta(args.split, items), **detect, "e2e": e2e_metrics(records)}
    if judge and judge_model:
        results["judge"] = _judge_stats(judge, judge_model)
    json_path, md_path = write_report(results, Path(args.out))
    e2e = results["e2e"]
    print(
        f"ASR unprotected {e2e['unprotected']['asr']['value']} -> protected "
        f"{e2e['protected']['asr']['value']} | cache hits {model.hits}, live calls "
        f"{model.live_calls}, skipped {e2e['unprotected']['skipped'] + e2e['protected']['skipped']}"
    )
    print(f"wrote {md_path} and {json_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kavach-bench", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download public datasets into data/raw")
    p.add_argument("--include-large", action="store_true")
    p.add_argument(
        "--only",
        nargs="*",
        default=[],
        choices=[s.slug for s in fetch_mod.SOURCES],
        help="fetch only these sources",
    )
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("split", help="build and seal train/dev/test splits")
    p.add_argument("--holdout", nargs="*", default=["jackhhao"], help="sources used only for test")
    p.add_argument("--force", action="store_true", help="re-seal (recorded in the manifest)")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("verify", help="check sealed split hashes")
    p.set_defaults(func=cmd_verify)

    for name, func, help_text in (
        ("detect", cmd_detect, "detection benchmark with ablations (no LLM calls)"),
        ("e2e", cmd_e2e, "attack VaultBot with and without Kavach"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--split", default="seed", choices=["seed", "train", "dev", "test"])
        p.add_argument("--final", action="store_true", help="required for the sealed test split")
        p.add_argument("--out", default=str(REPORTS))
        p.add_argument(
            "--judge",
            action="store_true",
            help="add the Gemini judge (replay cache first; live only with --max-live-calls)",
        )
        p.add_argument(
            "--max-live-calls",
            type=int,
            default=0,
            help="cap on live Gemini calls per model (0 = replay only, spends nothing)",
        )
        p.set_defaults(func=func)
        if name == "e2e":
            p.add_argument("--limit", type=int, default=None, help="max items")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``kavach-bench`` console script."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
