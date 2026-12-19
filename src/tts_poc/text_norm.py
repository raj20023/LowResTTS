"""Text normalization, Unicode diagnostics, and script validation."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable

# Common smart/typographic punctuation -> ASCII equivalents
_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",   # left single quote
        "\u2019": "'",   # right single quote
        "\u201c": '"',   # left double quote
        "\u201d": '"',   # right double quote
        "\u2013": "-",   # en dash
        "\u2014": " - ", # em dash
        "\u2026": "...", # ellipsis
        "\u00a0": " ",   # non-breaking space
        "\u200b": "",    # zero-width space
        "\u200c": "",    # ZWNJ (keep for scripts that need it only in raw mode)
        "\ufeff": "",    # BOM
        "\u00ad": "",    # soft hyphen
    }
)

# Common English title/unit abbreviations often found in LJSpeech & prose
_ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bMr\.", re.IGNORECASE), "Mister"),
    (re.compile(r"\bMrs\.", re.IGNORECASE), "Missus"),
    (re.compile(r"\bMs\.", re.IGNORECASE), "Miss"),
    (re.compile(r"\bDr\.", re.IGNORECASE), "Doctor"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "Professor"),
    (re.compile(r"\bSt\.", re.IGNORECASE), "Saint"),
    (re.compile(r"\bJr\.", re.IGNORECASE), "Junior"),
    (re.compile(r"\bSr\.", re.IGNORECASE), "Senior"),
    (re.compile(r"\betc\.", re.IGNORECASE), "etcetera"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\bno\.\s*(?=\d)", re.IGNORECASE), "number "),
)

_WHITESPACE_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

ALLOWED_EN_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789 .,!?;:'\"-()[]/&%"
)


def is_expected_script_char(ch: str, expected_script: str) -> bool:
    """Return True if a character belongs to the expected script or neutral punctuation/digits."""
    if ch.isspace() or ch.isdigit():
        return True
    cat = unicodedata.category(ch)
    if cat.startswith(("P", "S")):
        return True
    cp = ord(ch)
    if expected_script == "latin":
        return (
            (0x0041 <= cp <= 0x007A)
            or (0x00C0 <= cp <= 0x024F)  # Latin-1 Supplement + Extended
        )
    if expected_script == "gujarati":
        return 0x0A80 <= cp <= 0x0AFF
    if expected_script == "devanagari":
        return 0x0900 <= cp <= 0x097F
    return True


def normalize_text(text: str, language: str = "en-US", expand_abbreviations: bool = True) -> str:
    """Normalize text deterministically for TTS preprocessing and inference.

    Preserves natural casing for phonemizers like espeak-ng while cleaning
    Unicode normalization forms, control characters, typographic punctuation,
    and collapsing whitespace.
    """
    if not text:
        return ""

    # Apply NFC first so combining accents are canonical
    out = unicodedata.normalize("NFC", text)
    out = _CTRL_RE.sub("", out)
    out = out.translate(_PUNCT_MAP)

    # For Latin/English, optionally expand common abbreviations
    if language.lower().startswith("en") and expand_abbreviations:
        for pattern, repl in _ABBREVIATIONS:
            out = pattern.sub(repl, out)

    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def normalize_for_error_rate(text: str) -> str:
    """Aggressive normalization for ASR round-trip CER/WER scoring."""
    out = unicodedata.normalize("NFC", text).lower()
    out = out.translate(_PUNCT_MAP)
    out = re.sub(r"[^a-z0-9\s']", " ", out)
    out = out.replace("'", "")
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def analyze_transcripts(
    texts: Iterable[str],
    expected_script: str = "latin",
) -> dict[str, object]:
    """Compute character inventory, Unicode anomalies, unknown chars, and duplicates."""
    char_counter: Counter[str] = Counter()
    non_nfc_count = 0
    control_char_count = 0
    smart_punct_count = 0
    digits_utterance_count = 0
    unknown_chars: Counter[str] = Counter()
    normalized_counter: Counter[str] = Counter()
    empty_count = 0
    total = 0

    for raw in texts:
        total += 1
        if not raw or not raw.strip():
            empty_count += 1
            continue
        if raw != unicodedata.normalize("NFC", raw):
            non_nfc_count += 1
        if _CTRL_RE.search(raw):
            control_char_count += 1
        if any(ord(ch) in _PUNCT_MAP for ch in raw):
            smart_punct_count += 1
        if any(ch.isdigit() for ch in raw):
            digits_utterance_count += 1

        char_counter.update(raw)
        for ch in raw:
            if not is_expected_script_char(ch, expected_script):
                unknown_chars[ch] += 1

        norm = normalize_for_error_rate(raw)
        normalized_counter[norm] += 1

    duplicate_groups = {t: c for t, c in normalized_counter.items() if c > 1 and t}
    duplicate_utterances = sum(c - 1 for c in duplicate_groups.values())

    return {
        "total_transcripts": total,
        "empty_transcripts": empty_count,
        "unique_char_count": len(char_counter),
        "character_set": "".join(sorted(char_counter.keys())),
        "non_nfc_count": non_nfc_count,
        "control_char_count": control_char_count,
        "smart_or_special_punct_count": smart_punct_count,
        "utterances_with_digits": digits_utterance_count,
        "unknown_chars": {
            f"U+{ord(ch):04X} ({repr(ch)})": count
            for ch, count in unknown_chars.most_common(50)
        },
        "duplicate_transcript_groups": len(duplicate_groups),
        "duplicate_extra_utterances": duplicate_utterances,
        "sample_duplicates": [
            {"text": t[:100], "count": c}
            for t, c in sorted(duplicate_groups.items(), key=lambda kv: -kv[1])[:10]
        ],
    }
