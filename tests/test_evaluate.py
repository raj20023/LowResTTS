"""Tests for Step 4 spectral distance and listening sheet generation."""

from pathlib import Path

import numpy as np

from tts_poc.evaluate import HARD_CASES, compute_spectral_distance, write_listening_sheet


def test_spectral_distance_zero_for_identical_audio():
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    d = compute_spectral_distance(sig, sr, sig, sr)
    assert d["lsd_db"] == 0.0
    assert d["mcd_proxy_db"] == 0.0


def test_spectral_distance_positive_for_different_audio():
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    a = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    b = 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
    d = compute_spectral_distance(a, sr, b, sr)
    assert d["lsd_db"] > 0.0
    assert d["mcd_proxy_db"] > 0.0


def test_listening_sheet_contains_disclaimer_and_hard_cases(tmp_path: Path):
    holdout = [(f"LJ-{i:03d}", f"Held-out sentence number {i}.") for i in range(25)]
    csv_path, md_path = write_listening_sheet(holdout, tmp_path, n_holdout=20, seed=42)
    md = md_path.read_text(encoding="utf-8")
    assert "single native listener, not statistically valid" in md
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    # 1 header + 20 held-out + len(HARD_CASES)
    assert len(lines) == 1 + 20 + len(HARD_CASES)
