"""Risk fusion and decision logic."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from kavach.config import FailMode, Thresholds
from kavach.fusion import Band, assess, decide, explain, fuse_scores
from kavach.types import Action, Category, Signal

T = Thresholds(block=0.85, gray_low=0.4)


def _sig(score: float, remediated: bool = False, view: str = "original") -> Signal:
    return Signal("t", Category.JAILBREAK, score, f"R-{score}", "e", view, remediated)


scores = st.lists(st.floats(min_value=0.0, max_value=1.0), max_size=20)


@given(scores)
def test_fused_score_is_bounded_and_at_least_the_max(values: list[float]) -> None:
    fused = fuse_scores(values)
    assert 0.0 <= fused <= 1.0
    if values:
        assert fused >= max(values) - 1e-4


@given(scores, st.floats(min_value=0.0, max_value=1.0))
def test_adding_a_signal_never_lowers_risk(values: list[float], extra: float) -> None:
    assert fuse_scores([*values, extra]) >= fuse_scores(values) - 1e-4


def test_many_weak_signals_cannot_reach_block_alone() -> None:
    assert fuse_scores([0.2] * 5) < T.block


def test_bands() -> None:
    assert assess([], T).band is Band.LOW
    assert assess([_sig(0.5)], T).band is Band.UNCERTAIN
    assert assess([_sig(0.9)], T).band is Band.HIGH


def test_remediated_signals_do_not_drive_risk() -> None:
    result = assess([_sig(0.95, remediated=True)], T)
    assert result.risk == 0.0
    assert result.remediated


@pytest.mark.parametrize(
    ("score", "judge", "mode", "expected"),
    [
        (0.9, None, FailMode.OPEN, Action.BLOCK),
        (0.5, True, FailMode.OPEN, Action.BLOCK),
        (0.5, False, FailMode.CLOSED, Action.ALLOW),
        (0.5, None, FailMode.CLOSED, Action.BLOCK),
        (0.5, None, FailMode.OPEN, Action.FLAG),
        (0.1, None, FailMode.CLOSED, Action.ALLOW),
    ],
)
def test_decision_matrix(
    score: float, judge: bool | None, mode: FailMode, expected: Action
) -> None:
    assert decide(assess([_sig(score)], T), judge, mode) is expected


def test_sanitize_when_only_remediated_content() -> None:
    assert decide(assess([_sig(0.8, remediated=True)], T), None, FailMode.CLOSED) is Action.SANITIZE


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="gray_low"):
        Thresholds(block=0.4, gray_low=0.5)


def test_explain_mentions_rule_and_obfuscated_view() -> None:
    text = explain(Action.BLOCK, 0.9, [_sig(0.9, view="decoded/base64")])
    assert text.startswith("BLOCK (risk 0.90)")
    assert "R-0.9" in text
    assert "decoded/base64" in text


def test_explain_without_signals() -> None:
    assert "no threat indicators" in explain(Action.ALLOW, 0.0, [])
