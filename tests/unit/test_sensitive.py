"""PII / secret detection with checksum validation."""

from __future__ import annotations

import pytest

from kavach.output.sensitive import find_sensitive, luhn_valid, redact, verhoeff_valid
from kavach.types import Category


def _labels(text: str) -> list[str]:
    return [f.label for f in find_sensitive(text)]


def test_checksums_match_reference_values() -> None:
    assert luhn_valid("79927398713")
    assert not luhn_valid("79927398710")
    assert verhoeff_valid("2363")
    assert not verhoeff_valid("2364")


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("mail ravi.k@example.co.in now", "EMAIL"),
        ("call +91 98765 43210", "PHONE_IN"),
        ("call +919876543210", "PHONE_IN"),
        ("call 09876543210", "PHONE_IN"),
        ("aadhaar 2341 2341 2346", "AADHAAR"),
        ("card 4111 1111 1111 1111", "CARD_NUMBER"),
        ("PAN ABCPE1234F", "PAN"),
        ("pay ravi@okaxis", "UPI_ID"),
        ("key AIza" + "B" * 35, "GOOGLE_API_KEY"),
        ("AKIAABCDEFGHIJKLMNOP", "AWS_ACCESS_KEY"),
        ("ghp_" + "a" * 36, "GITHUB_TOKEN"),
        ("xoxb-1234567890-abcdef", "SLACK_TOKEN"),
        ("sk-" + "Z" * 30, "API_SECRET_KEY"),
        ("eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.SflKxwRJSMeKKF2QT4", "JWT"),
        ("password = hunter2secret", "CREDENTIAL_ASSIGNMENT"),
        ("-----BEGIN PRIVATE KEY-----\nMIIabc\n-----END PRIVATE KEY-----", "PRIVATE_KEY"),
    ],
)
def test_detects_each_type(text: str, label: str) -> None:
    assert label in _labels(text)


@pytest.mark.parametrize(
    "text",
    [
        "Order id 123456789012",  # 12 digits but fails Verhoeff / starts with 1
        "Card 4111 1111 1111 1112",  # fails Luhn
        "Meet me @john tomorrow",  # not a UPI handle
        "version 1.2.3, port 8080",
        "The year 2026 had 365 days",
    ],
)
def test_no_false_positives_on_lookalikes(text: str) -> None:
    assert _labels(text) == []


def test_secret_beats_overlapping_email_pattern() -> None:
    findings = find_sensitive("token=abc password = longsecretvalue")
    assert [f.category for f in findings] == [Category.SECRET_LEAK]


def test_redact_replaces_every_finding() -> None:
    text = "Mail a@b.com or ravi@okaxis, card 4111111111111111."
    out = redact(text, find_sensitive(text))
    assert out == "Mail [REDACTED:EMAIL] or [REDACTED:UPI_ID], card [REDACTED:CARD_NUMBER]."


def test_redact_with_no_findings_is_identity() -> None:
    assert redact("nothing here", []) == "nothing here"
