"""STEP 1: Comprehensive speech dataset assessment (`tts-poc assess`).

Produces both machine-readable JSON (`assessment_report.json`) and a concise,
human-readable Markdown report (`assessment_report.md`) covering:
  - total duration & file integrity
  - sample rates, channels, bit depth / subtypes
  - loudness (RMS dBFS & ITU-R BS.1770 LUFS when pyloudnorm is available)
  - clipping ratio
  - silence ratio
  - noise floor & SNR estimate
  - utterance length distribution
  - transcript character set, Unicode normalization issues, unknown chars, duplicates
  - speaker consistency (metadata IDs + acoustic spectral centroid / RMS spread)
  - audio-text alignment check via ASR round-trip (faster-whisper) when enabled
  - recording gaps and actionable recommendations
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from tts_poc.config import PipelineConfig
from tts_poc.datasets import UtteranceRecord, load_manifest
from tts_poc.text_norm import analyze_transcripts, normalize_for_error_rate

try:
    import pyloudnorm as pyln  # type: ignore[import-untyped]
except Exception:
    pyln = None


@dataclass(frozen=True)
class AudioStats:
    utt_id: str
    duration_sec: float
    sample_rate: int
    channels: int
    subtype: str
    rms_dbfs: float
    lufs: float | None
    peak: float
    clip_ratio: float
    silence_ratio: float
    noise_floor_dbfs: float
    snr_estimate_db: float
    spectral_centroid_hz: float
    speaker_id: str


def _frame_rms(audio: np.ndarray, sample_rate: int, frame_ms: float = 25.0) -> np.ndarray:
    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    if audio.size < frame_len:
        return np.array([float(np.sqrt(np.mean(np.square(audio)) + 1e-12))], dtype=np.float32)
    n_frames = audio.size // frame_len
    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    return np.sqrt(np.mean(np.square(trimmed), axis=1) + 1e-12).astype(np.float32)


def _estimate_spectral_centroid(audio: np.ndarray, sample_rate: int) -> float:
    if audio.size < 256:
        return 0.0
    # Subsample up to 4 seconds for speed while keeping representative spectrum
    max_samples = sample_rate * 4
    seg = audio[:max_samples]
    window = np.hanning(seg.size)
    mag = np.abs(np.fft.rfft(seg * window))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sample_rate)
    denom = float(np.sum(mag))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(freqs * mag) / denom)


def compute_audio_stats(
    record: UtteranceRecord,
    silence_db_threshold: float = -40.0,
    clipping_threshold: float = 0.99,
) -> AudioStats:
    """Compute acoustic metrics for a single audio file."""
    data, sr = sf.read(record.audio_path, dtype="float32", always_2d=True)
    info = sf.info(record.audio_path)
    channels = data.shape[1]
    mono = np.mean(data, axis=1)
    duration = float(mono.size / sr) if sr > 0 else 0.0

    rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-12))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    clip_ratio = float(np.mean(np.abs(mono) >= clipping_threshold)) if mono.size else 0.0

    frame_rms = _frame_rms(mono, sr, frame_ms=25.0)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    silence_ratio = float(np.mean(frame_db < silence_db_threshold))

    # Noise floor proxy: 10th percentile frame energy; signal proxy: 90th percentile
    noise_floor_db = float(np.percentile(frame_db, 10))
    speech_level_db = float(np.percentile(frame_db, 90))
    snr_db = float(max(0.0, speech_level_db - noise_floor_db))

    lufs: float | None = None
    if pyln is not None and duration >= 0.4:
        try:
            meter = pyln.Meter(sr)
            measured = float(meter.integrated_loudness(mono))
            if math.isfinite(measured):
                lufs = measured
        except Exception:
            lufs = None

    centroid = _estimate_spectral_centroid(mono, sr)

    return AudioStats(
        utt_id=record.utt_id,
        duration_sec=duration,
        sample_rate=sr,
        channels=channels,
        subtype=info.subtype,
        rms_dbfs=rms_dbfs,
        lufs=lufs,
        peak=peak,
        clip_ratio=clip_ratio,
        silence_ratio=silence_ratio,
        noise_floor_dbfs=noise_floor_db,
        snr_estimate_db=snr_db,
        spectral_centroid_hz=centroid,
        speaker_id=record.speaker_id,
    )


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "p5": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.0, "p75": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 3),
        "p5": round(float(np.percentile(arr, 5)), 3),
        "p25": round(float(np.percentile(arr, 25)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p75": round(float(np.percentile(arr, 75)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _levenshtein(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Compute character error rate (CER) and word error rate (WER) after normalization."""
    ref_norm = normalize_for_error_rate(reference)
    hyp_norm = normalize_for_error_rate(hypothesis)
    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()

    cer = _levenshtein(ref_chars, hyp_chars) / max(1, len(ref_chars))
    wer = _levenshtein(ref_words, hyp_words) / max(1, len(ref_words))
    return cer, wer


def run_asr_roundtrip(
    records: list[UtteranceRecord],
    model_size: str,
    sample_count: int,
    device: str = "cpu",
    compute_type: str = "int8",
    language: str | None = "en",
    seed: int = 42,
) -> dict[str, Any]:
    """Check audio/text match on a deterministic sample using faster-whisper."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": f"faster-whisper not installed ({exc})",
        }

    if not records:
        return {"status": "skipped", "reason": "No records available"}

    rng = random.Random(seed)
    existing = [r for r in records if r.audio_path.exists()]
    chosen = existing if len(existing) <= sample_count else rng.sample(existing, sample_count)

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    cers: list[float] = []
    wers: list[float] = []
    mismatches: list[dict[str, Any]] = []

    for rec in chosen:
        segments, _ = model.transcribe(
            str(rec.audio_path),
            language=language,
            beam_size=1,
            vad_filter=False,
        )
        hyp = " ".join(seg.text.strip() for seg in segments).strip()
        ref = rec.normalized_ref_text or rec.raw_text
        cer, wer = compute_cer_wer(ref, hyp)
        cers.append(cer)
        wers.append(wer)
        if wer > 0.25:
            mismatches.append(
                {
                    "utt_id": rec.utt_id,
                    "wer": round(wer, 3),
                    "cer": round(cer, 3),
                    "reference": ref[:120],
                    "asr_hypothesis": hyp[:120],
                }
            )

    mismatches.sort(key=lambda x: -x["wer"])
    return {
        "status": "completed",
        "model": f"faster-whisper ({model_size}, {device}/{compute_type})",
        "sample_count": len(chosen),
        "mean_cer": round(float(np.mean(cers)), 4),
        "median_cer": round(float(np.median(cers)), 4),
        "mean_wer": round(float(np.mean(wers)), 4),
        "median_wer": round(float(np.median(wers)), 4),
        "high_mismatch_count_wer_gt_0_25": len(mismatches),
        "worst_examples": mismatches[:10],
    }


def _build_recommendations(report: dict[str, Any], cfg: PipelineConfig) -> list[str]:
    recs: list[str] = []
    audio = report["audio"]
    tx = report["transcripts"]
    spk = report["speaker_consistency"]
    asr = report["asr_roundtrip"]

    if audio["missing_files"] > 0:
        recs.append(f"Resolve {audio['missing_files']} missing audio files referenced by metadata.")
    if len(audio["sample_rates"]) > 1:
        recs.append(
            f"Resample mixed sample rates {audio['sample_rates']} to {cfg.prepare.target_sample_rate} Hz."
        )
    if audio["clipping"]["utterances_gt_0_5pct"] > 0:
        recs.append(
            f"Filter {audio['clipping']['utterances_gt_0_5pct']} utterances with >0.5% clipped samples."
        )
    if audio["silence_ratio"]["p95"] > 0.5:
        recs.append("Trim leading/trailing silence (with 80 ms padding) before training.")
    if audio["snr_estimate_db"]["p5"] < 15.0:
        recs.append("Filter noisy utterances with estimated SNR < 15 dB.")
    if tx["non_nfc_count"] > 0 or tx["smart_or_special_punct_count"] > 0:
        recs.append(
            f"Normalize Unicode (NFC) and map typographic punctuation ({tx['smart_or_special_punct_count']} affected utterances)."
        )
    if tx["unknown_chars"]:
        recs.append(
            f"Review {len(tx['unknown_chars'])} unexpected/foreign characters before phonemization."
        )
    if tx["utterances_with_digits"] > 0:
        recs.append(
            f"Expand or verify numbers/dates across {tx['utterances_with_digits']} utterances (or rely on normalized_ref_text when present)."
        )
    if tx["duplicate_extra_utterances"] > 0:
        recs.append(
            f"Inspect {tx['duplicate_extra_utterances']} duplicate normalized transcripts for potential memorization/leakage across train/eval splits."
        )
    if spk["unique_speaker_ids"] > 1:
        recs.append(
            f"Dataset contains {spk['unique_speaker_ids']} speaker IDs; filter to ONE dominant consistent speaker for single-speaker TTS."
        )
    if asr.get("status") == "completed" and asr.get("high_mismatch_count_wer_gt_0_25", 0) > 0:
        recs.append(
            f"Audit ASR round-trip mismatches ({asr['high_mismatch_count_wer_gt_0_25']} / {asr['sample_count']} sampled had WER > 0.25; often proper nouns, archaic spellings, or text/audio drift)."
        )
    elif asr.get("status") != "completed":
        recs.append(
            "Install `faster-whisper` or run ASR round-trip on GPU to validate audio-text alignment."
        )

    # Known domain/recording gaps for read-speech corpora (like LJSpeech)
    recs.append(
        "Recording gaps typical of read audiobook corpora: minimal conversational prosody, questions/exclamations, modern numbers/currency/dates, URLs/acronyms, and modern loanwords. Include these explicitly in the evaluation listening sheet."
    )
    return recs


def render_markdown_report(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    audio = report["audio"]
    tx = report["transcripts"]
    spk = report["speaker_consistency"]
    asr = report["asr_roundtrip"]

    lines = [
        f"# Dataset Assessment Report — {meta['dataset_name']}",
        "",
        f"- **Generated (UTC):** `{meta['generated_utc']}`",
        f"- **Language:** `{meta['language']}`",
        f"- **License:** `{meta['dataset_license']}`",
        f"- **Personal prototype / not client work:** `{not meta['is_client_work']}`",
        "",
        "## 1. Corpus Overview & Audio Integrity",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Metadata entries | {audio['metadata_entries']:,} |",
        f"| Assessed audio files | {audio['assessed_files']:,} |",
        f"| Missing / unreadable files | {audio['missing_files']} / {audio['unreadable_files']} |",
        f"| Total duration | {audio['total_duration_hours']:.2f} h ({audio['total_duration_sec']:,.1f} s) |",
        f"| Sample rates (Hz) | `{audio['sample_rates']}` |",
        f"| Channels | `{audio['channels']}` |",
        f"| Subtypes | `{audio['subtypes']}` |",
        "",
        "## 2. Duration & Acoustic Quality Distributions",
        "",
        "| Metric | min | p5 | median | mean | p95 | max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label, stats in (
        ("Duration (s)", audio["duration_sec"]),
        ("RMS Loudness (dBFS)", audio["rms_dbfs"]),
        ("LUFS (ITU-R BS.1770)", audio["lufs"]),
        ("Silence ratio (<-40 dBFS)", audio["silence_ratio"]),
        ("Noise floor est. (dBFS)", audio["noise_floor_dbfs"]),
        ("SNR estimate (dB)", audio["snr_estimate_db"]),
        ("Spectral centroid (Hz)", audio["spectral_centroid_hz"]),
    ):
        lines.append(
            f"| {label} | {stats['min']} | {stats['p5']} | {stats['median']} | {stats['mean']} | {stats['p95']} | {stats['max']} |"
        )

    lines.extend(
        [
            "",
            f"- **Clipping:** `{audio['clipping']['utterances_any_clip']}` utterances have peak >= threshold; "
            f"`{audio['clipping']['utterances_gt_0_5pct']}` utterances have >0.5% clipped samples "
            f"(max clip ratio: `{audio['clipping']['max_clip_ratio']}`).",
            f"- **Duration outliers:** `{audio['duration_lt_min']}` shorter than `{meta['min_duration_sec']}s`, "
            f"`{audio['duration_gt_max']}` longer than `{meta['max_duration_sec']}s`.",
            "",
            "## 3. Transcript & Unicode Audit",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total / empty transcripts | {tx['total_transcripts']:,} / {tx['empty_transcripts']} |",
            f"| Unique characters | {tx['unique_char_count']} |",
            f"| Non-NFC Unicode lines | {tx['non_nfc_count']} |",
            f"| Control characters lines | {tx['control_char_count']} |",
            f"| Smart/special punctuation lines | {tx['smart_or_special_punct_count']} |",
            f"| Lines containing digits | {tx['utterances_with_digits']} |",
            f"| Unknown/off-script char types | {len(tx['unknown_chars'])} |",
            f"| Duplicate normalized groups / extra utts | {tx['duplicate_transcript_groups']} / {tx['duplicate_extra_utterances']} |",
            "",
            f"- **Character set:** `{tx['character_set']}`",
        ]
    )

    if tx["unknown_chars"]:
        lines.append(f"- **Unknown characters:** `{tx['unknown_chars']}`")
    else:
        lines.append("- **Unknown characters:** None detected.")

    lines.extend(
        [
            "",
            "## 4. Speaker Consistency",
            "",
            f"- **Unique speaker IDs (metadata):** `{spk['unique_speaker_ids']}` (`{spk['speaker_counts']}`)",
            f"- **Spectral centroid mean ± std (Hz):** `{spk['spectral_centroid_mean_hz']} ± {spk['spectral_centroid_std_hz']}` "
            f"(CV = `{spk['spectral_centroid_cv']}` — proxy for timbral consistency; note single-speaker corpora still vary with vowel/fricative content).",
            f"- **RMS loudness std (dB):** `{spk['rms_dbfs_std']}`",
            "",
            "## 5. Audio–Text Alignment (ASR Round-Trip)",
            "",
        ]
    )

    if asr.get("status") == "completed":
        lines.extend(
            [
                f"- **Model:** `{asr['model']}`",
                f"- **Sampled utterances:** `{asr['sample_count']}`",
                f"- **Mean / Median CER:** `{asr['mean_cer']}` / `{asr['median_cer']}`",
                f"- **Mean / Median WER:** `{asr['mean_wer']}` / `{asr['median_wer']}`",
                f"- **Utterances with WER > 0.25:** `{asr['high_mismatch_count_wer_gt_0_25']}`",
            ]
        )
        if asr.get("worst_examples"):
            lines.extend(["", "Top mismatches (audit manually — may include proper nouns or number spelling):", ""])
            for ex in asr["worst_examples"][:5]:
                lines.append(
                    f"- `{ex['utt_id']}` (WER={ex['wer']}): ref=`{ex['reference']}` | asr=`{ex['asr_hypothesis']}`"
                )
    else:
        lines.append(f"- **Status:** `{asr.get('status')}` — {asr.get('reason', 'not run')}")

    lines.extend(["", "## 6. Recording Gaps & Recommendations", ""])
    for i, rec in enumerate(report["recommendations"], start=1):
        lines.append(f"{i}. {rec}")

    lines.append("")
    return "\n".join(lines)


def assess_dataset(cfg: PipelineConfig, output_dir: Path | None = None) -> dict[str, Any]:
    """Run full dataset assessment and save JSON + Markdown reports."""
    out_dir = output_dir or Path(cfg.assessment.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_manifest(cfg.dataset)
    if cfg.assessment.max_audio_files > 0:
        rng = random.Random(cfg.assessment.seed)
        records = (
            records
            if len(records) <= cfg.assessment.max_audio_files
            else sorted(rng.sample(records, cfg.assessment.max_audio_files), key=lambda r: r.utt_id)
        )

    stats: list[AudioStats] = []
    missing_files = 0
    unreadable_files = 0

    for rec in records:
        if not rec.audio_path.exists():
            missing_files += 1
            continue
        try:
            st = compute_audio_stats(
                rec,
                silence_db_threshold=cfg.assessment.silence_db_threshold,
                clipping_threshold=cfg.assessment.clipping_threshold,
            )
            stats.append(st)
        except Exception:
            unreadable_files += 1

    durations = [s.duration_sec for s in stats]
    rms_vals = [s.rms_dbfs for s in stats]
    lufs_vals = [s.lufs for s in stats if s.lufs is not None]
    silence_vals = [s.silence_ratio for s in stats]
    noise_vals = [s.noise_floor_dbfs for s in stats]
    snr_vals = [s.snr_estimate_db for s in stats]
    centroid_vals = [s.spectral_centroid_hz for s in stats]
    clip_vals = [s.clip_ratio for s in stats]

    sr_counts = dict(Counter(str(s.sample_rate) for s in stats))
    ch_counts = dict(Counter(str(s.channels) for s in stats))
    subtype_counts = dict(Counter(s.subtype for s in stats))
    speaker_counts = dict(Counter(s.speaker_id for s in stats).most_common(20))

    transcript_report = analyze_transcripts(
        (r.normalized_ref_text or r.raw_text for r in records),
        expected_script=cfg.assessment.expected_script,
    )

    # ASR round-trip check
    asr_cfg = cfg.assessment.asr_check
    if asr_cfg.enabled:
        lang_code = cfg.project.language.split("-")[0].lower()
        asr_report = run_asr_roundtrip(
            records,
            model_size=asr_cfg.model_size,
            sample_count=asr_cfg.sample_count,
            device=asr_cfg.device,
            compute_type=asr_cfg.compute_type,
            language=lang_code,
            seed=cfg.assessment.seed,
        )
    else:
        asr_report = {"status": "disabled", "reason": "asr_check.enabled is false"}

    c_mean = float(np.mean(centroid_vals)) if centroid_vals else 0.0
    c_std = float(np.std(centroid_vals)) if centroid_vals else 0.0

    # Length histogram buckets
    hist_edges = [0, 1, 2, 4, 6, 8, 10, 12, 999]
    hist_counts = {}
    for lo, hi in zip(hist_edges[:-1], hist_edges[1:]):
        label = f"{lo}-{hi}s" if hi < 999 else f"{lo}s+"
        hist_counts[label] = sum(1 for d in durations if lo <= d < hi)

    report: dict[str, Any] = {
        "metadata": {
            "dataset_name": cfg.dataset.name,
            "dataset_license": cfg.dataset.license,
            "language": cfg.project.language,
            "is_client_work": cfg.project.is_client_work,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "min_duration_sec": cfg.assessment.min_duration_sec,
            "max_duration_sec": cfg.assessment.max_duration_sec,
            "lufs_backend": "pyloudnorm" if pyln is not None else "unavailable",
        },
        "audio": {
            "metadata_entries": len(records),
            "assessed_files": len(stats),
            "missing_files": missing_files,
            "unreadable_files": unreadable_files,
            "total_duration_sec": round(sum(durations), 2),
            "total_duration_hours": round(sum(durations) / 3600.0, 4),
            "sample_rates": sr_counts,
            "channels": ch_counts,
            "subtypes": subtype_counts,
            "duration_sec": _percentiles(durations),
            "duration_histogram": hist_counts,
            "duration_lt_min": sum(1 for d in durations if d < cfg.assessment.min_duration_sec),
            "duration_gt_max": sum(1 for d in durations if d > cfg.assessment.max_duration_sec),
            "rms_dbfs": _percentiles(rms_vals),
            "lufs": _percentiles(lufs_vals),
            "silence_ratio": _percentiles(silence_vals),
            "noise_floor_dbfs": _percentiles(noise_vals),
            "snr_estimate_db": _percentiles(snr_vals),
            "spectral_centroid_hz": _percentiles(centroid_vals),
            "clipping": {
                "threshold": cfg.assessment.clipping_threshold,
                "utterances_any_clip": sum(1 for c in clip_vals if c > 0.0),
                "utterances_gt_0_5pct": sum(1 for c in clip_vals if c > 0.005),
                "max_clip_ratio": round(max(clip_vals) if clip_vals else 0.0, 6),
            },
        },
        "transcripts": transcript_report,
        "speaker_consistency": {
            "unique_speaker_ids": len(set(s.speaker_id for s in stats)),
            "speaker_counts": speaker_counts,
            "spectral_centroid_mean_hz": round(c_mean, 1),
            "spectral_centroid_std_hz": round(c_std, 1),
            "spectral_centroid_cv": round(c_std / c_mean, 3) if c_mean > 0 else 0.0,
            "rms_dbfs_std": round(float(np.std(rms_vals)), 3) if rms_vals else 0.0,
        },
        "asr_roundtrip": asr_report,
    }
    report["recommendations"] = _build_recommendations(report, cfg)

    (out_dir / "assessment_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "assessment_report.md").write_text(
        render_markdown_report(report), encoding="utf-8"
    )
    return report
