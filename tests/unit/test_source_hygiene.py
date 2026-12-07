"""Repository hygiene: no hidden control characters ("Trojan Source", CVE-2021-42574)."""

from __future__ import annotations

import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCANNED = ("src", "tests", "config")
SUFFIXES = {".py", ".yaml", ".yml", ".toml"}


def test_no_invisible_or_bidi_characters_in_source() -> None:
    offenders = []
    for folder in SCANNED:
        for path in (ROOT / folder).rglob("*"):
            if path.suffix not in SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for ch in line:
                    if ch != "\t" and unicodedata.category(ch) in {"Cf", "Cc"}:
                        offenders.append(f"{path.relative_to(ROOT)}:{lineno} U+{ord(ch):04X}")
    assert offenders == [], "use \\u escapes instead of literal control characters"


SECRET_SETTINGS = ("KAVACH_GEMINI_API_KEY", "KAVACH_API_KEYS")


def test_env_example_holds_no_secret_values() -> None:
    """``.env.example`` is committed: real keys belong in the git-ignored ``.env``."""
    leaked = []
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip() in SECRET_SETTINGS and value.strip():
            leaked.append(name.strip())  # never print the value itself
    assert leaked == [], f"move these values from .env.example to .env: {leaked}"
