"""Tests for text normalization, Unicode checks, and character diagnostics."""

from tts_poc.text_norm import (
    analyze_transcripts,
    is_expected_script_char,
    normalize_for_error_rate,
    normalize_text,
)


def test_normalize_text_unicode_and_abbreviations():
    raw = "Dr.\u00a0Smith\u2019s \u201ctest\u201d\u200b — e.g. Mr. Lee\u2026"
    out = normalize_text(raw, language="en-US")
    assert out == "Doctor Smith's \"test\" - for example Mister Lee..."


def test_normalize_for_error_rate_strips_punct_and_case():
    assert normalize_for_error_rate("Hello, World! It's 2026.") == "hello world its 2026"


def test_script_check_latin_vs_gujarati():
    assert is_expected_script_char("A", "latin")
    assert not is_expected_script_char("ન", "latin")
    assert is_expected_script_char("ન", "gujarati")
    assert not is_expected_script_char("A", "gujarati")


def test_analyze_transcripts_detects_duplicates_and_unknown_chars():
    # Decomposed "e" + combining acute accent triggers non-NFC count
    non_nfc = "cafe\u0301"
    report = analyze_transcripts(
        ["Hello world!", "hello, world", non_nfc, "Bad ન char", "Smart \u201cquote\u201d", ""],
        expected_script="latin",
    )
    assert report["total_transcripts"] == 6
    assert report["empty_transcripts"] == 1
    assert report["non_nfc_count"] == 1
    assert report["smart_or_special_punct_count"] == 1
    assert report["duplicate_transcript_groups"] == 1
    assert report["duplicate_extra_utterances"] == 1
    assert any("0AA8" in k for k in report["unknown_chars"])
