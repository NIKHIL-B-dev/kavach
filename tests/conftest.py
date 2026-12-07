"""Shared fixtures. Tests never read a real ``.env`` and never call external APIs."""

from __future__ import annotations

from pathlib import Path

import pytest

from kavach.config import FailMode, Settings
from kavach.pipeline import Firewall


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        live_llm=False,
        quota_state_file=tmp_path / "quota.json",
        fail_mode=FailMode.CLOSED,
    )


@pytest.fixture
def firewall(settings: Settings) -> Firewall:
    return Firewall(settings)
