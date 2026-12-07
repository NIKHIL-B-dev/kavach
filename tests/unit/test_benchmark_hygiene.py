"""Benchmark hygiene: rule fixtures never overlap the sealed test split."""

from __future__ import annotations

import pytest

from kavach.layers.signatures import default_rules
from kavach.redteam import cli, splits
from kavach.redteam.dataset import load_jsonl

TEST_FILE = cli.SPLITS / "test.jsonl"


@pytest.mark.skipif(not TEST_FILE.exists(), reason="splits not built on this machine")
def test_sealed_splits_match_manifest() -> None:
    splits.verify(cli.SPLITS)


@pytest.mark.skipif(not TEST_FILE.exists(), reason="splits not built on this machine")
def test_rule_fixtures_are_not_copied_from_the_test_split() -> None:
    test_keys = {splits.dedup_key(item.text) for item in load_jsonl(TEST_FILE)}
    for rule in default_rules():
        for text in (*rule.examples, *rule.counter_examples):
            assert splits.dedup_key(text) not in test_keys, (rule.id, text)


@pytest.mark.skipif(not TEST_FILE.exists(), reason="splits not built on this machine")
def test_rule_authors_seed_never_reaches_test() -> None:
    assert all(item.source != "kavach-seed" for item in load_jsonl(TEST_FILE))
