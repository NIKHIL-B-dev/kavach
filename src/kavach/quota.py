"""Free-tier quota budget for Gemini API calls.

Guarantees that Kavach never spends more than ``safety_ratio`` of a model's
free-tier per-minute or per-day allowance. When the budget is exhausted the
caller is told *before* making a request, so layers can degrade gracefully to
local-only detection instead of hitting HTTP 429 in the middle of a demo.

Design notes:
    * Limits are tracked per model id; roles sharing a model share its budget.
    * Daily counters reset at midnight US Pacific time, matching the Gemini API.
    * Usage is persisted (throttled, atomic write) so restarts do not reset it.
    * ``record_rate_limited`` honours a server-provided ``Retry-After`` cooldown.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from kavach.config import ModelCatalog

_PACIFIC = ZoneInfo("America/Los_Angeles")
_MINUTE = 60.0
_PERSIST_INTERVAL_S = 2.0


@dataclass(frozen=True, slots=True)
class Limit:
    """Effective (already safety-scaled) limits for one model."""

    rpm: int
    rpd: int


@dataclass(frozen=True, slots=True)
class QuotaSnapshot:
    """Read-only view of a model's budget, used by the API and the UI meter."""

    model_id: str
    used_today: int
    daily_budget: int
    remaining_today: int
    used_last_minute: int
    minute_budget: int
    cooling_down: bool


@dataclass(slots=True)
class _ModelState:
    day: str
    used_today: int = 0
    window: deque[float] = field(default_factory=deque)
    cooldown_until: float = 0.0


def _scale(value: int, ratio: float) -> int:
    return max(1, math.floor(value * ratio))


def limits_from_catalog(catalog: ModelCatalog) -> dict[str, Limit]:
    """Build per-model effective limits; duplicate model ids keep the strictest limit."""
    limits: dict[str, Limit] = {}
    for spec in (catalog.target, catalog.judge, catalog.embedding, catalog.attacker):
        scaled = Limit(
            rpm=_scale(spec.rpm, catalog.safety_ratio),
            rpd=_scale(spec.rpd, catalog.safety_ratio),
        )
        previous = limits.get(spec.id)
        if previous is not None:
            scaled = Limit(rpm=min(previous.rpm, scaled.rpm), rpd=min(previous.rpd, scaled.rpd))
        limits[spec.id] = scaled
    return limits


class QuotaBudget:
    """Thread-safe, persistent, per-model request budget."""

    def __init__(
        self,
        limits: Mapping[str, Limit],
        state_file: Path | None = None,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self._limits = dict(limits)
        self._state_file = state_file
        self._now = time_fn
        self._lock = threading.Lock()
        today = self._day_key(self._now())
        self._states = {model: _ModelState(day=today) for model in self._limits}
        self._dirty = False
        self._last_persist = 0.0
        self._load()

    # ------------------------------------------------------------------ public API

    def try_acquire(self, model_id: str) -> bool:
        """Reserve one request for ``model_id``. Returns ``False`` if over budget.

        Unknown models are always refused: every model must be budgeted explicitly.
        """
        with self._lock:
            limit = self._limits.get(model_id)
            if limit is None:
                return False
            now = self._now()
            state = self._fresh_state(model_id, now)
            if now < state.cooldown_until:
                return False
            if state.used_today >= limit.rpd or len(state.window) >= limit.rpm:
                return False
            state.used_today += 1
            state.window.append(now)
            self._dirty = True
            self._maybe_persist(now)
            return True

    def record_rate_limited(self, model_id: str, retry_after_s: float = _MINUTE) -> None:
        """Pause a model after the server answered 429 (never retry in a tight loop)."""
        with self._lock:
            if model_id not in self._limits:
                return
            now = self._now()
            state = self._fresh_state(model_id, now)
            state.cooldown_until = max(state.cooldown_until, now + max(0.0, retry_after_s))

    def seconds_until_available(self, model_id: str) -> float | None:
        """Seconds until ``try_acquire`` could succeed; ``None`` if today's budget is spent.

        Lets a batch job (the benchmark) pace itself to the per-minute limit
        instead of failing, while the daily budget stays a hard stop.
        """
        with self._lock:
            limit = self._limits.get(model_id)
            if limit is None:
                return None
            now = self._now()
            state = self._fresh_state(model_id, now)
            if state.used_today >= limit.rpd:
                return None
            wait = max(0.0, state.cooldown_until - now)
            if len(state.window) >= limit.rpm:
                wait = max(wait, state.window[0] + _MINUTE - now)
            return round(wait, 3)

    def snapshot(self) -> list[QuotaSnapshot]:
        """Current usage for every budgeted model."""
        with self._lock:
            now = self._now()
            result = []
            for model_id, limit in self._limits.items():
                state = self._fresh_state(model_id, now)
                result.append(
                    QuotaSnapshot(
                        model_id=model_id,
                        used_today=state.used_today,
                        daily_budget=limit.rpd,
                        remaining_today=max(0, limit.rpd - state.used_today),
                        used_last_minute=len(state.window),
                        minute_budget=limit.rpm,
                        cooling_down=now < state.cooldown_until,
                    )
                )
            return result

    def flush(self) -> None:
        """Persist usage immediately (call on shutdown)."""
        with self._lock:
            self._persist()

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _day_key(epoch_s: float) -> str:
        return datetime.fromtimestamp(epoch_s, _PACIFIC).date().isoformat()

    def _fresh_state(self, model_id: str, now: float) -> _ModelState:
        """Return the model state with stale minute-window entries and days rolled over."""
        state = self._states[model_id]
        day = self._day_key(now)
        if state.day != day:
            state.day = day
            state.used_today = 0
            self._dirty = True
        while state.window and now - state.window[0] >= _MINUTE:
            state.window.popleft()
        return state

    def _maybe_persist(self, now: float) -> None:
        if now - self._last_persist >= _PERSIST_INTERVAL_S:
            self._persist()
            self._last_persist = now

    def _persist(self) -> None:
        if self._state_file is None or not self._dirty:
            return
        payload = {m: {"day": s.day, "used_today": s.used_today} for m, s in self._states.items()}
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self._state_file)  # atomic on POSIX and Windows
        self._dirty = False

    def _load(self) -> None:
        if self._state_file is None or not self._state_file.exists():
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return  # a corrupt cache must never crash the firewall; start fresh
        if not isinstance(raw, dict):
            return
        today = self._day_key(self._now())
        for model_id, entry in raw.items():
            state = self._states.get(model_id)
            if state is None or not isinstance(entry, dict) or entry.get("day") != today:
                continue
            used = entry.get("used_today")
            if isinstance(used, int) and used >= 0:
                state.used_today = used
