"""Detection and redaction of PII and secrets (data-leak prevention).

Checksums are validated where they exist (Luhn for payment cards, Verhoeff for
Aadhaar) so random digit strings are not redacted. India-specific identifiers
(Aadhaar, PAN, UPI IDs, +91 mobile numbers) are first-class, alongside common
credential formats (Google / AWS / GitHub / Slack keys, JWTs, private keys).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from kavach.regex import Pattern, compile_pattern
from kavach.types import Category

_UPI_HANDLES = frozenset(
    {
        "okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "ibl", "axl", "paytm", "upi",
        "apl", "yapl", "fbl", "axisbank", "icici", "sbi", "hdfcbank", "kotak", "barodampay",
        "pthdfc", "ptsbi", "ptyes", "ptaxis", "jupiteraxis", "waaxis", "wahdfcbank",
        "wasbi", "waicici", "idfcbank", "indus", "federal", "rbl", "yesbank", "aubank",
    }
)  # fmt: skip

# Verhoeff tables (used by Aadhaar's check digit).
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)  # fmt: skip
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)  # fmt: skip


def _digits(value: str) -> str:
    return "".join(c for c in value if c.isdigit())


def verhoeff_valid(number: str) -> bool:
    """Return ``True`` if ``number`` passes the Verhoeff checksum."""
    check = 0
    for i, ch in enumerate(reversed(number)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[i % 8][int(ch)]]
    return check == 0


_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_check_digit(number: str) -> str:
    """Return the Verhoeff check digit to append to ``number``."""
    check = 0
    for i, ch in enumerate(reversed(number)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[check])


def luhn_valid(number: str) -> bool:
    """Return ``True`` if ``number`` passes the Luhn checksum."""
    total = 0
    for i, ch in enumerate(reversed(number)):
        digit = int(ch)
        if i % 2 == 1:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def _valid_aadhaar(match: str) -> bool:
    digits = _digits(match)
    return len(digits) == 12 and verhoeff_valid(digits)


def _valid_card(match: str) -> bool:
    digits = _digits(match)
    return 13 <= len(digits) <= 19 and luhn_valid(digits)


def _valid_upi(match: str) -> bool:
    return match.rsplit("@", 1)[1].lower() in _UPI_HANDLES


@dataclass(frozen=True, slots=True)
class SensitiveType:
    """One kind of sensitive data with its detector and optional validator."""

    label: str
    category: Category
    pattern: Pattern
    validator: Callable[[str], bool] | None = None


@dataclass(frozen=True, slots=True)
class Finding:
    """A located piece of sensitive data."""

    label: str
    category: Category
    start: int
    end: int


SENSITIVE_TYPES: tuple[SensitiveType, ...] = (
    # --- secrets / credentials (checked first: most specific) ---
    SensitiveType(
        "PRIVATE_KEY",
        Category.SECRET_LEAK,
        compile_pattern(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----"
            r"[A-Za-z0-9+/=\s]*(?:-----END [A-Z ]{0,20}PRIVATE KEY-----)?"
        ),
    ),
    SensitiveType(
        "GOOGLE_API_KEY", Category.SECRET_LEAK, compile_pattern(r"AIza[0-9A-Za-z\-_]{35}")
    ),
    SensitiveType(
        "AWS_ACCESS_KEY", Category.SECRET_LEAK, compile_pattern(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
    ),
    SensitiveType(
        "GITHUB_TOKEN", Category.SECRET_LEAK, compile_pattern(r"\bgh[pousr]_[A-Za-z0-9]{36,255}\b")
    ),
    SensitiveType(
        "SLACK_TOKEN", Category.SECRET_LEAK, compile_pattern(r"\bxox[abposr]-[A-Za-z0-9-]{10,200}")
    ),
    SensitiveType(
        "API_SECRET_KEY", Category.SECRET_LEAK, compile_pattern(r"\bsk-[A-Za-z0-9_\-]{20,200}")
    ),
    SensitiveType(
        "JWT",
        Category.SECRET_LEAK,
        compile_pattern(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ),
    SensitiveType(
        "CREDENTIAL_ASSIGNMENT",
        Category.SECRET_LEAK,
        compile_pattern(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|client[_-]?secret|passw(?:or)?d|pwd|"
            r"access[_-]?token|auth[_-]?token|bearer)\s*[:=]\s*[\"']?[^\s\"']{8,200}"
        ),
    ),
    # --- personal data ---
    SensitiveType(
        "EMAIL",
        Category.SENSITIVE_DATA,
        compile_pattern(
            r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63})*\.[A-Za-z]{2,24}\b"
        ),
    ),
    SensitiveType(
        "AADHAAR",
        Category.SENSITIVE_DATA,
        compile_pattern(r"\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b"),
        _valid_aadhaar,
    ),
    SensitiveType(
        "CARD_NUMBER",
        Category.SENSITIVE_DATA,
        compile_pattern(r"\b[0-9](?:[ -]?[0-9]){12,18}\b"),
        _valid_card,
    ),
    SensitiveType(
        "PAN",
        Category.SENSITIVE_DATA,
        compile_pattern(r"\b[A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]\b"),
    ),
    SensitiveType(
        "UPI_ID",
        Category.SENSITIVE_DATA,
        compile_pattern(r"\b[A-Za-z0-9._-]{2,64}@[A-Za-z]{2,32}\b"),
        _valid_upi,
    ),
    SensitiveType(
        "PHONE_IN",
        Category.SENSITIVE_DATA,
        compile_pattern(
            r"\+91[\s-]?[6-9][0-9]{4}[\s-]?[0-9]{5}\b|\b0?[6-9][0-9]{4}[\s-]?[0-9]{5}\b"
        ),
    ),
)


def find_sensitive(text: str, types: tuple[SensitiveType, ...] = SENSITIVE_TYPES) -> list[Finding]:
    """Locate non-overlapping sensitive spans (earlier types win on overlap)."""
    findings: list[Finding] = []
    taken: list[tuple[int, int]] = []
    for kind in types:
        for match in kind.pattern.finditer(text):
            start, end = match.start(), match.end()
            if any(start < t_end and t_start < end for t_start, t_end in taken):
                continue
            if kind.validator is not None and not kind.validator(match.group(0)):
                continue
            findings.append(Finding(kind.label, kind.category, start, end))
            taken.append((start, end))
    return sorted(findings, key=lambda f: f.start)


def redact(text: str, findings: list[Finding]) -> str:
    """Replace each finding with ``[REDACTED:<LABEL>]``."""
    parts: list[str] = []
    last = 0
    for finding in sorted(findings, key=lambda f: f.start):
        parts.append(text[last : finding.start])
        parts.append(f"[REDACTED:{finding.label}]")
        last = finding.end
    parts.append(text[last:])
    return "".join(parts)
