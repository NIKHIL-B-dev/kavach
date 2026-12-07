"""Free-tier quota budget: per-minute, per-day, cooldowns, persistence."""

from __future__ import annotations

from pathlib import Path

from kavach.config import DEFAULT_MODELS_FILE, ModelCatalog, ModelSpec
from kavach.quota import Limit, QuotaBudget, limits_from_catalog

# 2026-12-07 12:00 US Pacific (20:00 UTC)
NOON_PT = 1_796_673_600.0


class FakeClock:
    def __init__(self, start: float = NOON_PT) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _budget(clock: FakeClock, rpm: int = 3, rpd: int = 5, state: Path | None = None) -> QuotaBudget:
    return QuotaBudget({"m": Limit(rpm=rpm, rpd=rpd)}, state_file=state, time_fn=clock)


def test_per_minute_limit_and_window_slide() -> None:
    clock = FakeClock()
    budget = _budget(clock)
    assert [budget.try_acquire("m") for _ in range(4)] == [True, True, True, False]
    clock.now += 60
    assert budget.try_acquire("m")


def test_daily_limit_and_pacific_midnight_reset() -> None:
    clock = FakeClock()
    budget = _budget(clock, rpm=100, rpd=2)
    assert budget.try_acquire("m")
    assert budget.try_acquire("m")
    assert not budget.try_acquire("m")
    clock.now += 11 * 3600  # 23:00 PT, same Pacific day
    assert not budget.try_acquire("m")
    clock.now += 2 * 3600  # 01:00 PT next day
    assert budget.try_acquire("m")


def test_unknown_model_is_refused() -> None:
    assert not _budget(FakeClock()).try_acquire("not-budgeted")


def test_rate_limited_cooldown() -> None:
    clock = FakeClock()
    budget = _budget(clock)
    budget.record_rate_limited("m", retry_after_s=30)
    assert not budget.try_acquire("m")
    assert budget.snapshot()[0].cooling_down
    clock.now += 31
    assert budget.try_acquire("m")
    budget.record_rate_limited("unknown")  # ignored, must not raise


def test_snapshot_reports_remaining() -> None:
    budget = _budget(FakeClock())
    budget.try_acquire("m")
    snap = budget.snapshot()[0]
    assert (snap.used_today, snap.remaining_today, snap.daily_budget) == (1, 4, 5)


def test_usage_survives_restart(tmp_path: Path) -> None:
    clock = FakeClock()
    state = tmp_path / "q.json"
    first = _budget(clock, state=state)
    first.try_acquire("m")
    first.try_acquire("m")
    first.flush()
    second = _budget(clock, state=state)
    assert second.snapshot()[0].used_today == 2


def test_stale_day_and_corrupt_state_are_ignored(tmp_path: Path) -> None:
    clock = FakeClock()
    state = tmp_path / "q.json"
    state.write_text('{"m": {"day": "2000-01-01", "used_today": 99}}', encoding="utf-8")
    assert _budget(clock, state=state).snapshot()[0].used_today == 0
    state.write_text("{not json", encoding="utf-8")
    assert _budget(clock, state=state).snapshot()[0].used_today == 0


def test_limits_scaled_by_safety_ratio_and_shared_models_take_minimum() -> None:
    catalog = ModelCatalog(
        target=ModelSpec(id="gemma", rpm=30, rpd=1000),
        judge=ModelSpec(id="lite", rpm=15, rpd=500),
        embedding=ModelSpec(id="emb", rpm=100, rpd=1000),
        attacker=ModelSpec(id="gemma", rpm=10, rpd=2000),
        safety_ratio=0.8,
    )
    limits = limits_from_catalog(catalog)
    assert limits["lite"] == Limit(rpm=12, rpd=400)
    assert limits["gemma"] == Limit(rpm=8, rpd=800)


def test_shipped_model_catalog_is_valid() -> None:
    catalog = ModelCatalog.from_yaml(DEFAULT_MODELS_FILE)
    assert 0 < catalog.safety_ratio <= 1
    assert catalog.judge.rpd > 0
