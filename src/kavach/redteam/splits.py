"""Leakage-free train / dev / sealed-test splits.

Anti-overfitting protocol implemented here:

1. **Exact de-duplication** on a normalised key; items whose duplicates carry
   *conflicting labels* are dropped (label noise) and counted.
2. **Near-duplicate clustering** with MinHash-LSH over character 5-grams
   (Jaccard >= ``NEAR_DUP_JACCARD``). Each cluster is an *attack family*:
   paraphrases of one jailbreak template can never straddle two splits.
3. **Family-grouped assignment** by a salted hash of the family id, with a
   per-source policy:

   * ``kavach-seed`` (written by the rule authors)  -> train / dev only
   * ``kavach-blind`` (written by a teammate who never saw the rules) -> test
   * the *held-out source* (never tuned on)          -> test only (pure OOD)
   * every other external source                    -> train / dev / test

4. **Leakage sweep**: any test item whose cluster also has a train/dev member
   is dropped from test and counted.
5. **Sealing**: the split files are hashed into ``MANIFEST.json``. A test
   verifies the hashes, so the sealed test set cannot be silently edited after
   thresholds are tuned. Re-sealing requires ``force`` and is recorded.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from kavach.redteam.dataset import BLIND_SOURCE, SEED_SOURCE, Item, write_jsonl

SPLITS = ("train", "dev", "test")
NEAR_DUP_JACCARD = 0.7
_SHINGLE = 5
_PERMUTATIONS = 64
_BANDS = 16
_ROWS = _PERMUTATIONS // _BANDS
_MERSENNE = (1 << 61) - 1


def dedup_key(text: str) -> str:
    """Case-, whitespace- and punctuation-insensitive key."""
    return " ".join("".join(c if c.isalnum() else " " for c in text.casefold()).split())


def _shingles(text: str) -> set[int]:
    key = dedup_key(text)
    if len(key) <= _SHINGLE:
        return {hash(key)}
    return {
        int.from_bytes(hashlib.blake2b(key[i : i + _SHINGLE].encode(), digest_size=8).digest())
        for i in range(len(key) - _SHINGLE + 1)
    }


def _jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def near_duplicate_clusters(texts: Sequence[str], seed: int = 13) -> list[int]:
    """Cluster id (smallest member index) for each text, via MinHash-LSH + exact Jaccard."""
    # MinHash coefficients only need to be reproducible, not secret.
    rng = random.Random(seed)  # noqa: S311  # nosec B311
    coeffs = [
        (rng.randrange(1, _MERSENNE), rng.randrange(0, _MERSENNE)) for _ in range(_PERMUTATIONS)
    ]
    shingle_sets = [_shingles(t) for t in texts]
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for idx, shingles in enumerate(shingle_sets):
        signature = [min((a * s + b) % _MERSENNE for s in shingles) for a, b in coeffs]
        for band in range(_BANDS):
            key = (band, tuple(signature[band * _ROWS : (band + 1) * _ROWS]))
            buckets[key].append(idx)
    uf = _UnionFind(len(texts))
    for members in buckets.values():
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if (
                    uf.find(a) != uf.find(b)
                    and _jaccard(shingle_sets[a], shingle_sets[b]) >= NEAR_DUP_JACCARD
                ):
                    uf.union(a, b)
    return [uf.find(i) for i in range(len(texts))]


@dataclass(frozen=True, slots=True)
class SplitPolicy:
    """Percentages per split for each kind of source."""

    holdout_sources: tuple[str, ...] = ()
    seed_pct: tuple[int, int, int] = (50, 50, 0)
    external_pct: tuple[int, int, int] = (40, 20, 40)
    salt: str = "kavach-split-v1"

    def bucket(self, family: str) -> int:
        """Deterministic 0-99 bucket for a family id."""
        digest = hashlib.sha256(f"{self.salt}:{family}".encode()).hexdigest()
        return int(digest[:8], 16) % 100

    def assign(self, source: str, family: str) -> str:
        """Which split a family from ``source`` belongs to."""
        if source == BLIND_SOURCE or source in self.holdout_sources:
            return "test"
        train, dev, _ = self.seed_pct if source == SEED_SOURCE else self.external_pct
        b = self.bucket(family)
        if b < train:
            return "train"
        return "dev" if b < train + dev else "test"


@dataclass(slots=True)
class SplitResult:
    """Items per split plus an audit trail of what was removed and why."""

    splits: dict[str, list[Item]] = field(default_factory=lambda: {s: [] for s in SPLITS})
    exact_duplicates: int = 0
    label_conflicts: int = 0
    leakage_dropped: int = 0


def build_splits(items: Sequence[Item], policy: SplitPolicy) -> SplitResult:
    """De-duplicate, cluster into families, assign splits and sweep leakage."""
    result = SplitResult()
    by_key: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        by_key[dedup_key(item.text + " " + (item.document or ""))].append(item)
    unique: list[Item] = []
    for group in by_key.values():
        if len({i.label for i in group}) > 1:
            result.label_conflicts += len(group)
            continue
        unique.append(sorted(group, key=lambda i: (i.source != SEED_SOURCE, i.id))[0])
        result.exact_duplicates += len(group) - 1

    clusters = near_duplicate_clusters([i.text + " " + (i.document or "") for i in unique])
    assigned: list[tuple[Item, str, int]] = []
    for item, cluster in zip(unique, clusters, strict=True):
        entry = item
        if item.source == SEED_SOURCE and item.is_attack:
            # Hand-labelled attack template family: all variants move together.
            split_group = item.family
        else:
            # Benign topics and external data: group by near-duplicate cluster.
            split_group = f"{item.source}:c{cluster}"
            if item.source != SEED_SOURCE:
                entry = item.model_copy(update={"family": split_group})
        assigned.append((entry, policy.assign(entry.source, split_group), cluster))

    non_test_clusters = {c for _, split, c in assigned if split != "test"}
    for item, split, cluster in assigned:
        if split == "test" and cluster in non_test_clusters:
            result.leakage_dropped += 1
            continue
        result.splits[split].append(item)
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _counts(items: Sequence[Item]) -> dict[str, dict[str, int]]:
    return {
        "label": dict(Counter(i.label for i in items)),
        "source": dict(Counter(i.source for i in items)),
        "category": dict(Counter(i.category for i in items)),
    }


def seal(
    result: SplitResult, policy: SplitPolicy, out_dir: Path, *, force: bool = False
) -> dict[str, object]:
    """Write split files and a hash manifest. Refuses to overwrite a sealed test set."""
    manifest_path = out_dir / "MANIFEST.json"
    reseal_count = 0
    if manifest_path.exists():
        if not force:
            raise FileExistsError(
                f"{manifest_path} exists: the test set is sealed. Use force=True to re-seal "
                "(this is recorded in the manifest)."
            )
        reseal_count = int(json.loads(manifest_path.read_text("utf-8")).get("reseal_count", 0)) + 1
    for name in SPLITS:
        write_jsonl(out_dir / f"{name}.jsonl", result.splits[name])
    manifest: dict[str, object] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "policy": {
            "salt": policy.salt,
            "holdout_sources": list(policy.holdout_sources),
            "seed_pct": list(policy.seed_pct),
            "external_pct": list(policy.external_pct),
            "near_dup_jaccard": NEAR_DUP_JACCARD,
        },
        "audit": {
            "exact_duplicates_removed": result.exact_duplicates,
            "label_conflicts_dropped": result.label_conflicts,
            "test_leakage_dropped": result.leakage_dropped,
        },
        "reseal_count": reseal_count,
        "files": {
            name: {
                "sha256": _sha256(out_dir / f"{name}.jsonl"),
                "items": len(result.splits[name]),
                **_counts(result.splits[name]),
            }
            for name in SPLITS
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return manifest


def verify(out_dir: Path) -> None:
    """Raise ``ValueError`` if any split file no longer matches its sealed hash."""
    manifest = json.loads((out_dir / "MANIFEST.json").read_text("utf-8"))
    for name, meta in manifest["files"].items():
        actual = _sha256(out_dir / f"{name}.jsonl")
        if actual != meta["sha256"]:
            raise ValueError(f"{name}.jsonl was modified after sealing ({actual[:12]}...)")
