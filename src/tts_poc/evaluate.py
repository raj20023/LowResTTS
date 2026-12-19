"""STEP 4: Objective & subjective evaluation (`tts-poc eval`).

Computes:
  - ASR round-trip CER & WER (via faster-whisper when available)
  - Log-spectral distance (LSD, dB) & MFCC-based Mel-Cepstral Distortion proxy
    between synthesized audio and real held-out recordings
  - Listening sheet CSV/Markdown with 20 held-out sentences + hard cases
    (numbers, dates, long sentences, acronyms, loanwords) clearly labeled:
    "single native listener, not statistically valid".
"""

from __future__ import annotations

import csv
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.fftpack import dct

from tts_poc.assess import compute_cer_wer
from tts_poc.config import PipelineConfig
from tts_poc.prepare import resample_audio

HARD_CASES: list[dict[str, str]] = [
    {"id": "hard_01_numbers", "category": "numbers", "text": "The invoice total is $1,247.50 for 38 units, discounted by 12.5%."},
    {"id": "hard_02_dates", "category": "dates", "text": "Our quarterly review is scheduled for January 14, 2027 at 09:30 AM."},
    {"id": "hard_03_phone", "category": "numbers", "text": "Please call 555-019-2834 or dial extension 402 before noon."},
    {"id": "hard_04_acronyms", "category": "acronyms", "text": "The API serves ONNX models over HTTP using CPU inference in Docker."},
    {"id": "hard_05_long", "category": "long_sentence", "text": "When organizations deploy speech synthesis inside regulated environments, they need predictable latency, transparent licensing for every dataset and dependency, repeatable quality checks against held-out recordings, and complete control over inference without calling external APIs."},
    {"id": "hard_06_loanwords", "category": "loanwords", "text": "She ordered a croissant, an espresso macchiato, and tiramisu at the cozy bistro."},
    {"id": "hard_07_tech_terms", "category": "loanwords", "text": "A Bayesian neural vocoder improves prosody for low-resource phoneme inventories."},
    {"id": "hard_08_question", "category": "prosody_question", "text": "Wait, are you sure the backup finished before the server restarted?"},
    {"id": "hard_09_ordinal", "category": "numbers_dates", "text": "The 21st century brought open-source tools to 1st-time builders on 3 continents."},
    {"id": "hard_10_proper_nouns", "category": "proper_nouns", "text": "Researchers in Zurich, Bengaluru, and Montreal collaborated on the release."},
]


def _stft_log_power(audio: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    if audio.size < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.size))
    window = np.hanning(n_fft).astype(np.float32)
    frames = []
    for start in range(0, audio.size - n_fft + 1, hop):
        seg = audio[start : start + n_fft] * window
        spec = np.fft.rfft(seg)
        frames.append(np.square(np.abs(spec)) + 1e-10)
    power = np.asarray(frames, dtype=np.float32)
    return 10.0 * np.log10(power)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_min = hz_to_mel(0.0)
    mel_max = hz_to_mel(sr / 2.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = np.array([mel_to_hz(m) for m in mel_pts])
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        if center > left:
            for k in range(left, center):
                fb[i - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, right):
                fb[i - 1, k] = (right - k) / (right - center)
    return fb


def compute_spectral_distance(
    ref_audio: np.ndarray,
    ref_sr: int,
    syn_audio: np.ndarray,
    syn_sr: int,
    target_sr: int = 22050,
    n_fft: int = 1024,
    hop: int = 256,
    n_mfcc: int = 13,
) -> dict[str, float]:
    """Compute Log-Spectral Distance (LSD, dB) and MFCC-based MCD proxy (dB).

    Aligns sequences linearly by frame count (no DTW dependency); useful for
    consistent relative comparison between checkpoints/voices on the same texts.
    """
    ref = resample_audio(ref_audio, ref_sr, target_sr)
    syn = resample_audio(syn_audio, syn_sr, target_sr)

    ref_db = _stft_log_power(ref, target_sr, n_fft=n_fft, hop=hop)
    syn_db = _stft_log_power(syn, target_sr, n_fft=n_fft, hop=hop)

    # Resample time axis of syn to match ref frame count for framewise comparison
    n_ref = ref_db.shape[0]
    n_syn = syn_db.shape[0]
    if n_syn != n_ref:
        idx = np.linspace(0, n_syn - 1, n_ref)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, n_syn - 1)
        w = (idx - lo)[:, None]
        syn_db_aligned = (1.0 - w) * syn_db[lo] + w * syn_db[hi]
    else:
        syn_db_aligned = syn_db

    # Log-Spectral Distance (RMSE in dB across frequency bins, averaged over frames)
    lsd_per_frame = np.sqrt(np.mean(np.square(ref_db - syn_db_aligned), axis=1))
    lsd_db = float(np.mean(lsd_per_frame))

    # Mel-Cepstral Distortion proxy using DCT of log-mel power
    fb = _mel_filterbank(target_sr, n_fft, n_mels=40)
    ref_mel = np.log(np.maximum(np.power(10.0, ref_db / 10.0) @ fb.T, 1e-10))
    syn_mel = np.log(np.maximum(np.power(10.0, syn_db_aligned / 10.0) @ fb.T, 1e-10))
    ref_mfcc = dct(ref_mel, type=2, axis=1, norm="ortho")[:, 1 : n_mfcc + 1]
    syn_mfcc = dct(syn_mel, type=2, axis=1, norm="ortho")[:, 1 : n_mfcc + 1]
    # Standard MCD scaling factor (10 / ln(10)) * sqrt(2)
    scale = (10.0 / math.log(10.0)) * math.sqrt(2.0)
    mcd_frames = scale * np.sqrt(np.sum(np.square(ref_mfcc - syn_mfcc), axis=1))
    mcd_db = float(np.mean(mcd_frames))

    return {
        "lsd_db": round(lsd_db, 4),
        "mcd_proxy_db": round(mcd_db, 4),
        "ref_duration_sec": round(float(ref.size / target_sr), 3),
        "syn_duration_sec": round(float(syn.size / target_sr), 3),
    }


def write_listening_sheet(
    holdout_rows: list[tuple[str, str]],
    output_dir: Path,
    n_holdout: int = 20,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Write subjective listening sheet (CSV + Markdown) with explicit disclaimer."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen = holdout_rows if len(holdout_rows) <= n_holdout else rng.sample(holdout_rows, n_holdout)

    csv_path = output_dir / "listening_sheet.csv"
    md_path = output_dir / "listening_sheet.md"

    fieldnames = [
        "item_id",
        "category",
        "source_utt_id",
        "text",
        "mos_naturalness_1_5",
        "intelligibility_1_5",
        "pronunciation_issues",
        "notes",
    ]
    rows: list[dict[str, str]] = []
    for idx, (utt_id, text) in enumerate(chosen, start=1):
        rows.append(
            {
                "item_id": f"holdout_{idx:02d}",
                "category": "held_out",
                "source_utt_id": utt_id,
                "text": text,
                "mos_naturalness_1_5": "",
                "intelligibility_1_5": "",
                "pronunciation_issues": "",
                "notes": "",
            }
        )
    for hc in HARD_CASES:
        rows.append(
            {
                "item_id": hc["id"],
                "category": hc["category"],
                "source_utt_id": "synthetic_hard_case",
                "text": hc["text"],
                "mos_naturalness_1_5": "",
                "intelligibility_1_5": "",
                "pronunciation_issues": "",
                "notes": "",
            }
        )

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Subjective Listening Evaluation Sheet",
        "",
        "> **Disclaimer:** Ratings collected with this sheet come from a **single native listener, not statistically valid**. Treat them as directional qualitative feedback only.",
        "",
        "Scale: `1` = Bad / unintelligible, `2` = Poor, `3` = Fair, `4` = Good, `5` = Excellent / natural.",
        "",
        "| Item ID | Category | Text | Naturalness (1-5) | Intelligibility (1-5) | Notes |",
        "| --- | --- | --- | :---: | :---: | --- |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['item_id']}` | `{r['category']}` | {r['text']} |  |  |  |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return csv_path, md_path


def evaluate_voice(
    cfg: PipelineConfig,
    onnx_model_path: Path,
    holdout_csv: Path,
    holdout_wavs_dir: Path,
    output_dir: Path,
    max_items: int = 20,
    asr_model_size: str = "tiny.en",
    run_asr: bool = True,
) -> dict[str, Any]:
    """Synthesize held-out utterances with an ONNX voice and measure objective metrics."""
    from tts_poc.engine import PiperTTSEngine

    output_dir.mkdir(parents=True, exist_ok=True)
    syn_dir = output_dir / "synthesized"
    syn_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str]] = []
    with holdout_csv.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or "|" not in line:
                continue
            utt_id, text = line.split("|", 1)
            rows.append((utt_id.strip(), text.strip()))

    selected = rows[:max_items] if max_items > 0 else rows
    engine = PiperTTSEngine(models_dir=onnx_model_path.parent)
    voice_name = onnx_model_path.stem

    asr_model = None
    asr_status = "disabled"
    if run_asr:
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-untyped]

            asr_model = WhisperModel(asr_model_size, device="cpu", compute_type="int8")
            asr_status = f"faster-whisper ({asr_model_size}, cpu/int8)"
        except Exception as exc:
            asr_status = f"unavailable ({exc})"

    item_results: list[dict[str, Any]] = []
    lsd_vals: list[float] = []
    mcd_vals: list[float] = []
    cer_vals: list[float] = []
    wer_vals: list[float] = []

    for utt_id, text in selected:
        ref_path = holdout_wavs_dir / f"{utt_id}.wav"
        if not ref_path.exists():
            continue
        wav_bytes, sr = engine.synthesize_wav_bytes(text, voice=voice_name, speed=1.0)
        syn_path = syn_dir / f"{utt_id}_syn.wav"
        syn_path.write_bytes(wav_bytes)

        ref_audio, ref_sr = sf.read(ref_path, dtype="float32")
        syn_audio, syn_sr = sf.read(syn_path, dtype="float32")
        if ref_audio.ndim > 1:
            ref_audio = np.mean(ref_audio, axis=1)
        if syn_audio.ndim > 1:
            syn_audio = np.mean(syn_audio, axis=1)

        spec = compute_spectral_distance(ref_audio, ref_sr, syn_audio, syn_sr)
        lsd_vals.append(spec["lsd_db"])
        mcd_vals.append(spec["mcd_proxy_db"])

        entry: dict[str, Any] = {
            "utt_id": utt_id,
            "text": text,
            **spec,
        }

        if asr_model is not None:
            lang = cfg.project.language.split("-")[0].lower()
            segs, _ = asr_model.transcribe(str(syn_path), language=lang, beam_size=1)
            hyp = " ".join(s.text.strip() for s in segs).strip()
            cer, wer = compute_cer_wer(text, hyp)
            cer_vals.append(cer)
            wer_vals.append(wer)
            entry["asr_hypothesis"] = hyp
            entry["cer"] = round(cer, 4)
            entry["wer"] = round(wer, 4)

        item_results.append(entry)

    csv_sheet, md_sheet = write_listening_sheet(rows, output_dir, n_holdout=20, seed=cfg.prepare.seed)

    results = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "voice": voice_name,
        "onnx_model_path": str(onnx_model_path),
        "evaluated_count": len(item_results),
        "asr_backend": asr_status,
        "mean_lsd_db": round(float(np.mean(lsd_vals)), 4) if lsd_vals else None,
        "mean_mcd_proxy_db": round(float(np.mean(mcd_vals)), 4) if mcd_vals else None,
        "mean_cer": round(float(np.mean(cer_vals)), 4) if cer_vals else None,
        "mean_wer": round(float(np.mean(wer_vals)), 4) if wer_vals else None,
        "subjective_status": "Pending — single native listener, not statistically valid",
        "listening_sheet_csv": str(csv_sheet),
        "listening_sheet_md": str(md_sheet),
        "items": item_results,
    }
    (output_dir / "eval_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results
