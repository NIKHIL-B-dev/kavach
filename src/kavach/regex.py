"""Regex engine abstraction.

Kavach evaluates attacker-controlled text against many patterns, which makes
catastrophic backtracking (ReDoS) a real denial-of-service risk. We therefore
use Google's RE2 engine (linear time, no backtracking) via ``google-re2``.
Python's ``re`` is only a fallback for platforms without an RE2 wheel, and all
shipped rules are tested to compile under RE2 (so no look-arounds/backrefs).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Protocol, cast

logger = logging.getLogger(__name__)

try:
    import re2 as _engine

    ENGINE = "re2"
except ImportError:  # pragma: no cover - exercised only where RE2 is unavailable
    import re as _engine

    ENGINE = "re"
    logger.warning("google-re2 unavailable; falling back to Python 're' (not ReDoS-safe)")


class Match(Protocol):
    """Subset of the match-object API that Kavach relies on."""

    def group(self, index: int = 0, /) -> str: ...
    def start(self, index: int = 0, /) -> int: ...
    def end(self, index: int = 0, /) -> int: ...


class Pattern(Protocol):
    """Subset of the compiled-pattern API that Kavach relies on."""

    def search(self, text: str) -> Match | None: ...
    def finditer(self, text: str) -> Iterator[Match]: ...
    def sub(self, repl: str, text: str) -> str: ...


def compile_pattern(pattern: str) -> Pattern:
    """Compile ``pattern`` with the active engine (RE2 when available)."""
    return cast(Pattern, _engine.compile(pattern))
