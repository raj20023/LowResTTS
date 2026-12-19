"""STEP 2: Repeatable data preparation pipeline (`tts-poc prepare`).

Steps for each utterance:
  1. Load audio, convert to mono, resample to target sample rate
  2. Trim leading/trailing silence with configurable padding
  3. Normalize loudness (LUFS when pyloudnorm is installed, else RMS) + peak ceiling
  4. Filter bad samples (missing, empty text, duration, clipping, silence ratio, SNR, duplicate)
  5. Normalize text (Unicode NFC, punctuation, abbreviations)
  6. Phonemize text to IPA (espeak-ng via piper or CLI)
  7. Record every keep/drop decision in `filter_audit.jsonl` and `prep_summary.json`
  8. Create deterministic train / holdout split and nested subsets (30m, 1h, full)
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from tts_poc.assess import _frame_rms
from tts_poc.config import PipelineConfig
from tts_poc.datasets import load_manifest
from tts_poc.phonemize import phonemize_batch
from tts_poc.text_norm import normalize_for_error_rate, normalize_text

import warnings

try:
    import pyloudnorm as pyln  # type: ignore[import-untyped]
except Exception:
    pyln = None


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality polyphase resampling."""
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(audio, up, down).astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sr: int,
    top_db: float = 35.0,
    pad_ms: int = 80,
) -> np.ndarray:
    """Trim leading and trailing silence relative to utterance peak energy."""
    if audio.size == 0:
        return audio
    frame_ms = 10.0
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    n_frames = audio.size // frame_len
    if n_frames == 0:
        return audio
    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(np.square(trimmed), axis=1) + 1e-12)
    peak_rms = float(np.max(rms))
    if peak_rms <= 1e-9:
        return audio[:0]
    thresh = peak_rms * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return audio[:0]

    pad_samples = int(sr * pad_ms / 1000.0)
    start = max(0, int(active[0]) * frame_len - pad_samples)
    end = min(audio.size, int(active[-1] + 1) * frame_len + pad_samples)
    return audio[start:end]


def normalize_loudness(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -20.0,
    peak_ceiling_db: float = -1.0,
) -> tuple[np.ndarray, str]:
    """Normalize loudness to target LUFS (or RMS fallback) and apply peak ceiling."""
    if audio.size == 0:
        return audio, "empty"

    out = audio.astype(np.float32, copy=True)
    method = "rms"

    if pyln is not None and out.size >= int(sr * 0.4):
        try:
            meter = pyln.Meter(sr)
            loudness = float(meter.integrated_loudness(out))
            if math.isfinite(loudness) and loudness > -70.0:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    out = pyln.normalize.loudness(out, loudness, target_lufs).astype(np.float32)
                method = "lufs"
        except Exception:
            method = "rms"

    if method == "rms":
        rms = float(np.sqrt(np.mean(np.square(out)) + 1e-12))
        target_rms = 10.0 ** (target_lufs / 20.0)
        if rms > 1e-9:
            out = out * (target_rms / rms)

    ceiling = 10.0 ** (peak_ceiling_db / 20.0)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling and peak > 0.0:
        out = out * (ceiling / peak)

    return out.astype(np.float32), method


def _estimate_snr_and_silence(audio: np.ndarray, sr: int, silence_db_threshold: float = -40.0) -> tuple[float, float]:
    frame_rms = _frame_rms(audio, sr, frame_ms=25.0)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    silence_ratio = float(np.mean(frame_db < silence_db_threshold))
    noise_db = float(np.percentile(frame_db, 10))
    speech_db = float(np.percentile(frame_db, 90))
    return float(max(0.0, speech_db - noise_db)), silence_ratio


def _write_metadata_csv(rows: list[dict[str, Any]], path: Path, include_phonemes: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            if include_phonemes:
                fh.write(f"{row['utt_id']}|{row['text']}|{row['phonemes']}\n")
            else:
                fh.write(f"{row['utt_id']}|{row['text']}\n")


def prepare_dataset(
    cfg: PipelineConfig,
    output_dir: Path | None = None,
    max_files: int = 0,
    write_wavs: bool = True,
    skip_phonemes: bool = False,
) -> dict[str, Any]:
    """Run repeatable data preparation and emit subsets + full audit log."""
    prep = cfg.prepare
    out_dir = output_dir or Path(prep.output_dir)
    wavs_out = out_dir / "wavs"
    if write_wavs:
        wavs_out.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_manifest(cfg.dataset)
    if max_files > 0:
        records = records[:max_files]

    seen_norms: set[str] = set()
    kept_rows: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    norm_methods: Counter[str] = Counter()
    audit_path = out_dir / "filter_audit.jsonl"

    with audit_path.open("w", encoding="utf-8", newline="\n") as audit_fh:
        for rec in records:
            reasons: list[str] = []
            raw_text = rec.normalized_ref_text or rec.raw_text
            clean_text = normalize_text(raw_text, language=cfg.project.language)
            norm_key = normalize_for_error_rate(clean_text)

            if not rec.audio_path.exists():
                reasons.append("missing_audio")
                audit_fh.write(
                    json.dumps({"utt_id": rec.utt_id, "decision": "drop", "reasons": reasons}) + "\n"
                )
                reason_counts.update(reasons)
                continue

            if not clean_text:
                reasons.append("empty_transcript")

            if prep.dedupe_transcripts and norm_key in seen_norms:
                reasons.append("duplicate_transcript")

            try:
                data, sr = sf.read(rec.audio_path, dtype="float32", always_2d=True)
            except Exception:
                reasons.append("unreadable_audio")
                audit_fh.write(
                    json.dumps({"utt_id": rec.utt_id, "decision": "drop", "reasons": reasons}) + "\n"
                )
                reason_counts.update(reasons)
                continue

            mono = np.mean(data, axis=1)
            raw_clip_ratio = float(np.mean(np.abs(mono) >= cfg.assessment.clipping_threshold)) if mono.size else 0.0
            if raw_clip_ratio > prep.max_clip_ratio:
                reasons.append("clipping")

            # Resample first; measure SNR on the untrimmed waveform where room tone/silence exists
            resampled = resample_audio(mono, sr, prep.target_sample_rate)
            snr_db = 0.0
            if resampled.size > 0:
                snr_db, _ = _estimate_snr_and_silence(
                    resampled, prep.target_sample_rate, cfg.assessment.silence_db_threshold
                )
                if snr_db < prep.min_snr_db:
                    reasons.append("low_snr")

            # Trim leading/trailing silence and check post-trim duration & residual silence
            audio = trim_silence(resampled, prep.target_sample_rate, top_db=prep.trim_top_db, pad_ms=prep.pad_ms)
            duration = float(audio.size / prep.target_sample_rate) if prep.target_sample_rate > 0 else 0.0

            if duration < prep.min_duration_sec:
                reasons.append("too_short")
            elif duration > prep.max_duration_sec:
                reasons.append("too_long")

            silence_ratio = 1.0
            if audio.size > 0:
                _, silence_ratio = _estimate_snr_and_silence(
                    audio, prep.target_sample_rate, cfg.assessment.silence_db_threshold
                )
                if silence_ratio > prep.max_silence_ratio:
                    reasons.append("high_silence")

            if reasons:
                reason_counts.update(reasons)
                audit_fh.write(
                    json.dumps(
                        {
                            "utt_id": rec.utt_id,
                            "decision": "drop",
                            "reasons": reasons,
                            "duration_sec": round(duration, 3),
                            "snr_db": round(snr_db, 2),
                            "clip_ratio": round(raw_clip_ratio, 6),
                            "silence_ratio": round(silence_ratio, 3),
                        }
                    )
                    + "\n"
                )
                continue

            norm_audio, norm_method = normalize_loudness(
                audio,
                prep.target_sample_rate,
                target_lufs=prep.target_lufs,
                peak_ceiling_db=prep.peak_ceiling_db,
            )
            norm_methods[norm_method] += 1
            seen_norms.add(norm_key)

            out_wav = wavs_out / f"{rec.utt_id}.wav"
            if write_wavs:
                sf.write(out_wav, norm_audio, prep.target_sample_rate, subtype="PCM_16")

            row = {
                "utt_id": rec.utt_id,
                "speaker_id": rec.speaker_id,
                "text": clean_text,
                "phonemes": "",
                "duration_sec": round(duration, 4),
                "snr_db": round(snr_db, 2),
                "silence_ratio": round(silence_ratio, 4),
                "clip_ratio": round(raw_clip_ratio, 6),
                "loudness_method": norm_method,
                "wav_path": str(out_wav),
            }
            kept_rows.append(row)
            audit_fh.write(
                json.dumps(
                    {
                        "utt_id": rec.utt_id,
                        "decision": "keep",
                        "reasons": [],
                        "duration_sec": row["duration_sec"],
                        "snr_db": row["snr_db"],
                    }
                )
                + "\n"
            )

    # Phonemization
    phonemizer_used = "skipped"
    if not skip_phonemes and kept_rows:
        texts = [r["text"] for r in kept_rows]
        phonemes, phonemizer_used = phonemize_batch(
            texts,
            language=prep.phonemizer.language,
            backend=prep.phonemizer.backend,
            fallback_to_chars=prep.phonemizer.fallback_to_chars,
        )
        for row, ph in zip(kept_rows, phonemes):
            row["phonemes"] = ph

    # Deterministic holdout / train split
    rng = random.Random(prep.seed)
    shuffled = list(kept_rows)
    rng.shuffle(shuffled)
    holdout_n = min(prep.holdout_count, max(0, len(shuffled) - 1))
    holdout_rows = sorted(shuffled[:holdout_n], key=lambda r: r["utt_id"])
    train_pool = shuffled[holdout_n:]

    _write_metadata_csv(holdout_rows, out_dir / "holdout" / "metadata.csv", include_phonemes=False)
    _write_metadata_csv(holdout_rows, out_dir / "holdout" / "metadata_phonemes.csv", include_phonemes=True)

    # Nested subsets (30m ⊂ 1h ⊂ full) so learning curves are strictly monotonic in data
    subsets_summary: dict[str, dict[str, Any]] = {}
    for subset in prep.subsets:
        subset_dir = out_dir / "subsets" / subset.name
        if subset.target_minutes <= 0:
            selected = list(train_pool)
        else:
            budget_sec = subset.target_minutes * 60.0
            selected = []
            acc = 0.0
            for row in train_pool:
                if acc + row["duration_sec"] > budget_sec and selected:
                    continue
                selected.append(row)
                acc += row["duration_sec"]
                if acc >= budget_sec:
                    break
        selected_sorted = sorted(selected, key=lambda r: r["utt_id"])
        _write_metadata_csv(selected_sorted, subset_dir / "metadata.csv", include_phonemes=False)
        _write_metadata_csv(selected_sorted, subset_dir / "metadata_phonemes.csv", include_phonemes=True)
        total_sec = sum(r["duration_sec"] for r in selected_sorted)
        subsets_summary[subset.name] = {
            "target_minutes": subset.target_minutes,
            "utterances": len(selected_sorted),
            "duration_sec": round(total_sec, 2),
            "duration_minutes": round(total_sec / 60.0, 2),
        }

    # Full manifest JSONL
    with (out_dir / "manifest_kept.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": cfg.dataset.name,
        "target_sample_rate": prep.target_sample_rate,
        "target_lufs": prep.target_lufs,
        "loudness_methods": dict(norm_methods),
        "phonemizer_backend": phonemizer_used,
        "total_input": len(records),
        "kept": len(kept_rows),
        "dropped": len(records) - len(kept_rows),
        "drop_reasons": dict(reason_counts),
        "kept_duration_hours": round(sum(r["duration_sec"] for r in kept_rows) / 3600.0, 4),
        "holdout": {
            "utterances": len(holdout_rows),
            "duration_minutes": round(sum(r["duration_sec"] for r in holdout_rows) / 60.0, 2),
        },
        "subsets": subsets_summary,
        "audit_log": str(audit_path),
        "seed": prep.seed,
    }
    (out_dir / "prep_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
