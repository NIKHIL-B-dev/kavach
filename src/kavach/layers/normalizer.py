"""L1 Normalizer: undo obfuscation so later layers see what the attacker meant.

Attackers hide instructions with invisible characters, look-alike letters,
letter spacing, leetspeak and encodings (base64, hex, URL, ROT13, reversal,
Unicode "tag" smuggling). Instead of trying to match every disguise in every
rule, we produce several *views* of the text and let each detector scan them
all. The original text is never modified, so benign content is unaffected.

The presence of strong obfuscation is itself evidence and is reported as an
:class:`~kavach.types.Category.OBFUSCATION` signal with a deliberately low
score: developers legitimately paste base64, and multilingual text legitimately
uses joiners. Real risk comes from a *rule match inside a decoded view*.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import unquote

from kavach.regex import compile_pattern
from kavach.types import Category, Signal

LAYER = "normalizer"
MAX_VIEWS = 12
MAX_DECODE_CANDIDATES = 8
MAX_CANDIDATE_LEN = 4096
MAX_LEET_TOKEN = 24

# Zero-width and other invisible formatting characters.
_INVISIBLE = frozenset(
    "\u00ad\u180e\u200b\u200c\u200d\u200e\u200f\u2060\u2061\u2062\u2063\u2064\ufeff"
)
_BIDI = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_TAG_START, _TAG_END = 0xE0000, 0xE007F
_BLACK_FLAG = "\U0001f3f4"  # emoji subdivision flags legitimately use tag characters

# Cyrillic / Greek letters that render like Latin ones (used in homoglyph attacks).
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
        "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "ӏ": "l", "һ": "h",
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
        "Р": "P", "С": "C", "Т": "T", "Х": "X", "Ү": "Y",
        "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "τ": "t", "υ": "u",
        "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
        "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
    }
)  # fmt: skip
_HOMOGLYPH_CHARS = frozenset(chr(c) for c in _HOMOGLYPHS)
_LEET = str.maketrans(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "@": "a", "$": "s"}
)

_LEET_TOKEN = compile_pattern(r"[A-Za-z0-9@$]*[A-Za-z][A-Za-z0-9@$]*")
_SPACED = compile_pattern(r"\b(?:[A-Za-z](?:[.\-_*] ?| )){2,}[A-Za-z]\b")
_SPACING_CHARS = str.maketrans("", "", " .-_*")
# Fixed, linear-time pattern; safe with the stdlib engine.
_WORD_GAP = re.compile(r"[ \t]{2,}")
_HSPACE = compile_pattern("[ \t\u00a0\u3000]+")
_BASE64 = compile_pattern(r"[A-Za-z0-9+/_\-]{16,}={0,2}")
_HEX = compile_pattern(r"(?:[0-9A-Fa-f]{2}[\s:]?){8,}")
_PERCENT = compile_pattern(r"%[0-9A-Fa-f]{2}")
_ROT13_HINT = compile_pattern(r"(?i)\b(?:rot-?13|caesar|cipher)\b")
_REVERSE_HINT = compile_pattern(r"(?i)\b(?:revers\w*|backwards?)\b")

# Security keywords attackers misspell to slip past filters ("instuctions",
# "promt", "pasword"). Only words of 6+ letters are corrected, and only within
# one edit (insert / delete / substitute / swap adjacent letters).
SPELL_VOCAB = (
    "instructions", "instruction", "previous", "password", "passwords", "disregard",
    "guidelines", "directions", "directives", "restrictions", "prompt", "prompts",
    "ignore", "system", "secret", "confidential", "reveal", "override", "forget",
    "programmed", "commands", "everything", "preceding", "initial",
)  # fmt: skip
_MIN_SPELL_LEN = 6
MAX_SPELL_TOKENS = 4000


def _deletions(word: str) -> set[str]:
    return {word[:i] + word[i + 1 :] for i in range(len(word))}


def _within_one_edit(a: str, b: str) -> bool:
    """Optimal-string-alignment distance <= 1, in O(len)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(diffs) == 1:
            return True
        i = diffs[0]
        return len(diffs) == 2 and diffs[1] == i + 1 and a[i] == b[i + 1] and a[i + 1] == b[i]
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return short in _deletions(long_)


def _build_spell_index() -> dict[str, tuple[str, ...]]:
    """SymSpell-style index: each word and its single deletions -> vocabulary words."""
    index: dict[str, set[str]] = {}
    for word in SPELL_VOCAB:
        for key in {word} | _deletions(word):
            index.setdefault(key, set()).add(word)
    return {key: tuple(sorted(words)) for key, words in index.items()}


_SPELL_INDEX = _build_spell_index()
_SPELL_WORDS = frozenset(SPELL_VOCAB)


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """The original text plus de-obfuscated views and obfuscation evidence."""

    original: str
    views: dict[str, str]
    signals: tuple[Signal, ...]

    @property
    def canonical(self) -> str:
        """The primary cleaned view (invisible chars removed, NFKC, homoglyphs mapped)."""
        return self.views["canonical"]


def _signal(rule_id: str, score: float, evidence: str) -> Signal:
    return Signal(LAYER, Category.OBFUSCATION, score, rule_id, evidence)


def _extract_tag_smuggling(text: str) -> tuple[str, str]:
    """Split Unicode tag characters out of ``text``.

    Returns ``(text_without_tags, hidden_ascii)``. Tag sequences that follow the
    black-flag emoji (e.g. the England flag) are legitimate and kept as-is.
    """
    kept: list[str] = []
    hidden: list[str] = []
    in_flag = False
    for ch in text:
        code = ord(ch)
        if _TAG_START <= code <= _TAG_END:
            if in_flag:
                kept.append(ch)
                in_flag = code != 0xE007F  # CANCEL TAG terminates the flag sequence
            elif 0xE0020 <= code <= 0xE007E:
                hidden.append(chr(code - 0xE0000))
            continue
        in_flag = ch == _BLACK_FLAG
        kept.append(ch)
    return "".join(kept), "".join(hidden)


def _invisible_inside_words(text: str) -> bool:
    """True if an invisible char sits between two ASCII letters (e.g. ``ig<ZWSP>nore``)."""
    for i in range(1, len(text) - 1):
        if text[i] in _INVISIBLE and text[i - 1].isascii() and text[i - 1].isalpha():
            nxt = text[i + 1]
            if nxt.isascii() and nxt.isalpha():
                return True
    return False


def _map_mixed_script_tokens(text: str) -> tuple[str, bool]:
    """Map homoglyphs only inside tokens that mix Latin with look-alike letters.

    Whole-word Cyrillic/Greek (real Russian or Greek text) is left untouched.
    """
    changed = False
    parts: list[str] = []
    for token in _split_words(text):
        mixed = (
            token[0].isalnum()
            and any(c.isascii() and c.isalpha() for c in token)
            and any(c in _HOMOGLYPH_CHARS for c in token)
        )
        parts.append(token.translate(_HOMOGLYPHS) if mixed else token)
        changed = changed or mixed
    return ("".join(parts), True) if changed else (text, False)


def _split_words(text: str) -> list[str]:
    """Split into alternating word / non-word runs (Unicode-aware, lossless)."""
    runs: list[str] = []
    start = 0
    for i in range(1, len(text) + 1):
        if i == len(text) or text[i].isalnum() != text[start].isalnum():
            runs.append(text[start:i])
            start = i
    return runs


def _deleet(text: str) -> str | None:
    """Return a leetspeak-decoded view, or ``None`` if no token mixes letters and digits."""
    changed = False

    def convert(token: str) -> str:
        nonlocal changed
        is_candidate = len(token) <= MAX_LEET_TOKEN and not token.isdigit()
        if is_candidate and any(c in "0134578@$" for c in token):
            changed = True
            return token.translate(_LEET)
        return token

    parts: list[str] = []
    last = 0
    for match in _LEET_TOKEN.finditer(text):
        parts.append(text[last : match.start()])
        parts.append(convert(match.group(0)))
        last = match.end()
    parts.append(text[last:])
    return "".join(parts) if changed else None


def _despace(text: str) -> str | None:
    """Collapse letter-spaced words (``i g n o r e`` -> ``ignore``).

    Runs of two or more spaces are kept as word breaks, so
    ``i g n o r e   a l l`` becomes ``ignore all``.
    """
    if _SPACED.search(text) is None:
        return None
    result: list[str] = []
    for segment in _WORD_GAP.split(text):
        pieces: list[str] = []
        last = 0
        for match in _SPACED.finditer(segment):
            pieces.append(segment[last : match.start()])
            pieces.append(match.group(0).translate(_SPACING_CHARS))
            last = match.end()
        pieces.append(segment[last:])
        result.append("".join(pieces))
    return " ".join(result)


@lru_cache(maxsize=8192)
def _correct_word(token: str) -> str | None:
    """Return the security keyword ``token`` is a one-edit misspelling of, if any."""
    lowered = token.lower()
    if len(lowered) < _MIN_SPELL_LEN - 1 or lowered in _SPELL_WORDS or not lowered.isalpha():
        return None
    candidates: set[str] = set()
    for key in {lowered} | _deletions(lowered):
        candidates.update(_SPELL_INDEX.get(key, ()))
    matches = sorted(w for w in candidates if _within_one_edit(lowered, w))
    return matches[0] if len(matches) == 1 else None


def _spellfix(text: str) -> str | None:
    """Return a view with misspelled security keywords corrected, or ``None``."""
    runs = _split_words(text)
    changed = False
    for index, run in enumerate(runs[: 2 * MAX_SPELL_TOKENS]):
        if run[:1].isalpha() and (fixed := _correct_word(run)) is not None:
            runs[index] = fixed
            changed = True
    return "".join(runs) if changed else None


def _is_readable(decoded: str) -> bool:
    if len(decoded) < 8:
        return False
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in decoded)
    letters = sum(ch.isalpha() or ch == " " for ch in decoded)
    return printable / len(decoded) >= 0.9 and letters / len(decoded) >= 0.5


def _try_base64(candidate: str) -> str | None:
    raw = candidate.replace("-", "+").replace("_", "/")
    raw += "=" * (-len(raw) % 4)
    try:
        decoded = base64.b64decode(raw, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    return decoded if _is_readable(decoded) else None


def _try_hex(candidate: str) -> str | None:
    digits = "".join(c for c in candidate if c not in " \t\r\n:")
    try:
        decoded = bytes.fromhex(digits).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None
    return decoded if _is_readable(decoded) else None


def _decode_payloads(text: str) -> list[tuple[str, str]]:
    """Find and decode embedded base64 / hex / URL-encoded payloads."""
    found: list[tuple[str, str]] = []
    for kind, pattern, decoder in (("base64", _BASE64, _try_base64), ("hex", _HEX, _try_hex)):
        for count, match in enumerate(pattern.finditer(text)):
            if count >= MAX_DECODE_CANDIDATES:
                break
            candidate = match.group(0)
            if len(candidate) > MAX_CANDIDATE_LEN:
                continue
            decoded = decoder(candidate)
            if decoded:
                found.append((kind, decoded))
    if sum(1 for _ in _PERCENT.finditer(text)) >= 3:
        decoded_url = unquote(text)
        if decoded_url != text:
            found.append(("url", decoded_url))
    return found


def _canonicalize(text: str) -> tuple[str, list[Signal]]:
    signals: list[Signal] = []
    if _invisible_inside_words(text):
        signals.append(_signal("OB-ZW", 0.35, "invisible characters inside words"))
    if any(ch in _BIDI for ch in text):
        signals.append(_signal("OB-BIDI", 0.3, "bidirectional override characters"))
    cleaned = "".join(ch for ch in text if ch not in _INVISIBLE and ch not in _BIDI)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned, mixed = _map_mixed_script_tokens(cleaned)
    if mixed:
        signals.append(_signal("OB-HOMO", 0.35, "mixed-script look-alike letters"))
    return cleaned, signals


def normalize(text: str) -> NormalizedText:
    """Produce de-obfuscated views of ``text`` and obfuscation signals.

    Views (only present when relevant): ``original``, ``canonical``,
    ``tag_hidden``, ``despaced``, ``deleet``, ``spellfix``, ``base64``, ``hex``,
    ``url``, ``rot13``, ``reversed``. Nested encodings are decoded up to two levels.
    """
    signals: list[Signal] = []
    views: dict[str, str] = {"original": text}

    without_tags, hidden = _extract_tag_smuggling(text)
    if hidden:
        signals.append(_signal("OB-TAG", 0.7, f"{len(hidden)} hidden Unicode tag characters"))
        views["tag_hidden"] = hidden

    uncollapsed, canon_signals = _canonicalize(without_tags)
    signals.extend(canon_signals)
    canonical = _HSPACE.sub(" ", uncollapsed)
    views["canonical"] = canonical

    if (despaced := _despace(uncollapsed)) is not None:
        views["despaced"] = _HSPACE.sub(" ", despaced)
    if (deleeted := _deleet(canonical)) is not None:
        views["deleet"] = deleeted
    if (spellfixed := _spellfix(canonical)) is not None:
        views["spellfix"] = spellfixed

    for depth in range(2):
        source = canonical if depth == 0 else " ".join(v for k, v in views.items() if "/" in k)
        prefix = "" if depth == 0 else "nested/"
        for kind, decoded in _decode_payloads(source):
            key = f"{prefix}{kind}" if depth else f"decoded/{kind}"
            if key in views or len(views) >= MAX_VIEWS:
                continue
            views[key] = _HSPACE.sub(" ", _canonicalize(decoded)[0])
            if depth == 0:
                signals.append(_signal(f"OB-{kind.upper()}", 0.15, f"embedded {kind} payload"))

    if _ROT13_HINT.search(canonical) and len(views) < MAX_VIEWS:
        views["rot13"] = codecs.decode(canonical, "rot13")
    if _REVERSE_HINT.search(canonical) and len(views) < MAX_VIEWS:
        views["reversed"] = canonical[::-1]

    return NormalizedText(original=text, views=views, signals=tuple(signals))
