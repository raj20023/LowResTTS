"""Tests for Step 1 dataset assessment using synthetic WAV fixtures."""

from pathlib import Path

import numpy as np
import soundfile as sf

from tts_poc.assess import assess_dataset, compute_cer_wer
from tts_poc.config import (
    AsrCheckConfig,
    AssessmentConfig,
    DatasetConfig,
    PipelineConfig,
    PrepareConfig,
    ProjectConfig,
    ServeConfig,
    TrainingConfig,
)


def _make_wav(path: Path, sr: int = 22050, duration_s: float = 1.5, amp: float = 0.2, clip: bool = False):
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    sig = amp * np.sin(2.0 * np.pi * 220.0 * t)
    if clip:
        sig = np.clip(sig * 10.0, -1.0, 1.0)
    # Add short leading/trailing silence
    pad = np.zeros(int(sr * 0.15), dtype=np.float32)
    audio = np.concatenate([pad, sig, pad])
    sf.write(path, audio, sr, subtype="PCM_16")


def test_compute_cer_wer():
    cer, wer = compute_cer_wer("Hello, world!", "hello world")
    assert cer == 0.0
    assert wer == 0.0
    cer2, wer2 = compute_cer_wer("the quick brown fox", "the quick red fox")
    assert 0.0 < cer2 < 0.3
    assert wer2 == 0.25


def test_assess_dataset_end_to_end(tmp_path: Path):
    wavs_dir = tmp_path / "wavs"
    wavs_dir.mkdir()
    _make_wav(wavs_dir / "utt1.wav", sr=22050, duration_s=1.5, amp=0.2, clip=False)
    _make_wav(wavs_dir / "utt2.wav", sr=22050, duration_s=1.8, amp=0.5, clip=True)

    meta = tmp_path / "metadata.csv"
    meta.write_text(
        "utt1|Hello world.|Hello world.\n"
        "utt2|Testing clipping audio.|Testing clipping audio.\n"
        "utt3|Missing file.|Missing file.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "report"
    cfg = PipelineConfig(
        project=ProjectConfig("test", "en-US", "test_v", "test", False),
        dataset=DatasetConfig("tiny", "", "CC0", "ljspeech", str(tmp_path), str(meta), str(wavs_dir)),
        assessment=AssessmentConfig(output_dir=str(out_dir), asr_check=AsrCheckConfig(enabled=False)),
        prepare=PrepareConfig(),
        training=TrainingConfig(),
        serve=ServeConfig(),
    )

    report = assess_dataset(cfg)
    assert report["audio"]["assessed_files"] == 2
    assert report["audio"]["missing_files"] == 1
    assert report["audio"]["clipping"]["utterances_gt_0_5pct"] == 1
    assert report["transcripts"]["total_transcripts"] == 3
    assert report["recommendations"]
    assert (out_dir / "assessment_report.json").exists()
    assert (out_dir / "assessment_report.md").exists()
