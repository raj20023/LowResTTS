"""Tests for Step 2 data preparation pipeline."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from tts_poc.config import (
    AssessmentConfig,
    DatasetConfig,
    PhonemizerConfig,
    PipelineConfig,
    PrepareConfig,
    ProjectConfig,
    ServeConfig,
    SubsetConfig,
    TrainingConfig,
)
from tts_poc.prepare import normalize_loudness, prepare_dataset, resample_audio, trim_silence


def test_resample_trim_and_normalize():
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.05 * np.sin(2.0 * np.pi * 300.0 * t)
    padded = np.concatenate([np.zeros(sr // 2, dtype=np.float32), tone, np.zeros(sr // 2, dtype=np.float32)])

    rs = resample_audio(padded, sr, 22050)
    assert rs.size == padded.size // 2

    trimmed = trim_silence(rs, 22050, top_db=30.0, pad_ms=50)
    assert trimmed.size < rs.size
    assert trimmed.size > 20000

    norm, method = normalize_loudness(trimmed, 22050, target_lufs=-20.0, peak_ceiling_db=-1.0)
    assert method in ("lufs", "rms")
    assert float(np.max(np.abs(norm))) <= 10.0 ** (-1.0 / 20.0) + 1e-4


def test_prepare_dataset_filters_and_audits(tmp_path: Path):
    wavs = tmp_path / "wavs"
    wavs.mkdir()
    sr = 22050
    rng = np.random.default_rng(0)

    def write_clean(name: str, dur: float = 2.0):
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        sig = 0.25 * np.sin(2.0 * np.pi * 240.0 * t)
        pad = np.zeros(int(sr * 0.2), dtype=np.float32)
        sf.write(wavs / name, np.concatenate([pad, sig, pad]), sr, subtype="PCM_16")

    write_clean("good1.wav", 2.0)
    write_clean("good2.wav", 2.2)
    write_clean("good3.wav", 2.4)
    # Too short
    sf.write(wavs / "short.wav", np.zeros(int(sr * 0.3), dtype=np.float32) + 0.1, sr, subtype="PCM_16")
    # Heavy clipping
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False, dtype=np.float32)
    clipped = np.clip(5.0 * np.sin(2.0 * np.pi * 240.0 * t), -1.0, 1.0)
    sf.write(wavs / "clip.wav", clipped, sr, subtype="PCM_16")
    # Pure noise (low SNR)
    sf.write(wavs / "noise.wav", (rng.standard_normal(int(sr * 2.0)) * 0.05).astype(np.float32), sr, subtype="PCM_16")

    meta = tmp_path / "metadata.csv"
    meta.write_text(
        "good1|Dr. Smith spoke clearly.|Dr. Smith spoke clearly.\n"
        "good2|Second clean utterance.|Second clean utterance.\n"
        "good3|Third clean utterance.|Third clean utterance.\n"
        "short|Too short.|Too short.\n"
        "clip|Clipped recording.|Clipped recording.\n"
        "noise|Noisy recording.|Noisy recording.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "processed"
    cfg = PipelineConfig(
        project=ProjectConfig("test", "en-US", "test_v", "test", False),
        dataset=DatasetConfig("tiny", "", "CC0", "ljspeech", str(tmp_path), str(meta), str(wavs)),
        assessment=AssessmentConfig(),
        prepare=PrepareConfig(
            output_dir=str(out_dir),
            holdout_count=1,
            phonemizer=PhonemizerConfig(fallback_to_chars=True),
            subsets=(SubsetConfig("full", 0),),
        ),
        training=TrainingConfig(),
        serve=ServeConfig(),
    )

    summary = prepare_dataset(cfg, skip_phonemes=True)
    assert summary["total_input"] == 6
    assert summary["kept"] == 3
    assert summary["dropped"] == 3
    assert "clipping" in summary["drop_reasons"]
    assert "low_snr" in summary["drop_reasons"]
    assert summary["holdout"]["utterances"] == 1
    assert summary["subsets"]["full"]["utterances"] == 2

    audit_lines = (out_dir / "filter_audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(audit_lines) == 6
    decisions = {json.loads(line)["utt_id"]: json.loads(line)["decision"] for line in audit_lines}
    assert decisions["good1"] == "keep"
    assert decisions["clip"] == "drop"
