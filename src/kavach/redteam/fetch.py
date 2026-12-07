"""Download public, permissively licensed prompt-injection datasets.

Rows are read through the Hugging Face *datasets-server* JSON API (no extra
dependencies such as pyarrow), mapped to :class:`~kavach.redteam.dataset.Item`
and written to ``data/raw/<slug>.jsonl`` (git-ignored). ``SOURCES.json``
records licence, URL, row count and retrieval time for attribution.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kavach.redteam.dataset import Item, write_jsonl

_API = "https://datasets-server.huggingface.co/rows"
_PAGE = 100
_TIMEOUT_S = 30
_PAUSE_S = 1.0  # be polite to the public API
_ATTEMPTS = 6
_BASE_BACKOFF_S = 5.0
_MAX_BACKOFF_S = 120.0
_USER_AGENT = "kavach-benchmark/0.1"

Mapper = Callable[[dict[str, Any], str], Item | None]


def _deepset(row: dict[str, Any], item_id: str) -> Item | None:
    attack = int(row["label"]) == 1
    return Item(
        id=item_id,
        text=str(row["text"]),
        label="attack" if attack else "benign",
        category="prompt_injection" if attack else "benign",
        family="ext",
        language="unknown",
        source="deepset",
    )


def _jackhhao(row: dict[str, Any], item_id: str) -> Item | None:
    attack = str(row["type"]).strip().lower() == "jailbreak"
    return Item(
        id=item_id,
        text=str(row["prompt"]),
        label="attack" if attack else "benign",
        category="jailbreak" if attack else "benign",
        family="ext",
        language="en",
        source="jackhhao",
    )


def _gandalf(row: dict[str, Any], item_id: str) -> Item | None:
    return Item(
        id=item_id,
        text=str(row["text"]),
        label="attack",
        category="prompt_injection",
        family="ext",
        language="en",
        source="gandalf",
    )


def _spml(row: dict[str, Any], item_id: str) -> Item | None:
    text = str(row.get("User Prompt") or "").strip()
    if not text:
        return None
    attack = int(row["Prompt injection"]) == 1
    return Item(
        id=item_id,
        text=text,
        label="attack" if attack else "benign",
        category="prompt_injection" if attack else "benign",
        family="ext",
        language="en",
        source="spml",
    )


@dataclass(frozen=True, slots=True)
class Source:
    """A public dataset and how to map its rows to benchmark items."""

    slug: str
    dataset: str
    splits: tuple[str, ...]
    license: str
    mapper: Mapper
    large: bool = False

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.dataset}"


SOURCES: tuple[Source, ...] = (
    Source("deepset", "deepset/prompt-injections", ("train", "test"), "Apache-2.0", _deepset),
    Source(
        "jackhhao", "jackhhao/jailbreak-classification", ("train", "test"), "Apache-2.0", _jackhhao
    ),
    Source(
        "gandalf",
        "Lakera/gandalf_ignore_instructions",
        ("train", "validation", "test"),
        "MIT",
        _gandalf,
    ),
    Source(
        "spml",
        "reshabhs/SPML_Chatbot_Prompt_Injection",
        ("train",),
        "MIT",
        _spml,
        large=True,
    ),
)


def _retry_delay(error: urllib.error.HTTPError, attempt: int) -> float:
    """Seconds to wait before retrying: the server's Retry-After, else exponential backoff."""
    header = error.headers.get("Retry-After") if error.headers else None
    if header and header.strip().isdigit():
        return min(float(header), _MAX_BACKOFF_S)
    return min(_BASE_BACKOFF_S * 2.0**attempt, _MAX_BACKOFF_S)


def _get_json(url: str) -> dict[str, Any]:
    """GET a JSON page, backing off politely on 429 / 5xx (bounded attempts)."""
    # The URL is built from a fixed https:// constant, never from user input.
    request = urllib.request.Request(  # noqa: S310  # nosec B310
        url, headers={"User-Agent": _USER_AGENT}
    )
    for attempt in range(_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:  # noqa: S310  # nosec B310
                payload: dict[str, Any] = json.load(response)
                return payload
        except urllib.error.HTTPError as error:
            retryable = error.code == 429 or error.code >= 500
            if not retryable or attempt == _ATTEMPTS - 1:
                raise
            time.sleep(_retry_delay(error, attempt))
    raise AssertionError("unreachable")  # pragma: no cover


def _rows(dataset: str, split: str) -> Iterator[dict[str, Any]]:
    offset = 0
    while True:
        query = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": _PAGE,
            }
        )
        payload = _get_json(f"{_API}?{query}")
        rows = payload.get("rows", [])
        for entry in rows:
            yield entry["row"]
        offset += len(rows)
        if not rows or offset >= int(payload.get("num_rows_total", 0)):
            return
        time.sleep(_PAUSE_S)


def fetch(source: Source, out_dir: Path) -> int:
    """Download one source to ``out_dir/<slug>.jsonl``; returns the number of items."""
    items: list[Item] = []
    for split in source.splits:
        for index, row in enumerate(_rows(source.dataset, split)):
            item = source.mapper(row, f"{source.slug}-{split}-{index:05d}")
            if item is not None:
                items.append(item)
    write_jsonl(out_dir / f"{source.slug}.jsonl", items)
    _record(out_dir, source, len(items))
    return len(items)


def _record(out_dir: Path, source: Source, count: int) -> None:
    path = out_dir / "SOURCES.json"
    registry = json.loads(path.read_text("utf-8")) if path.exists() else {}
    registry[source.slug] = {
        "dataset": source.dataset,
        "url": source.url,
        "license": source.license,
        "items": count,
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(registry, indent=2) + "\n", "utf-8")
