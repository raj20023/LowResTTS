"""STEP 5: CPU latency & Real-Time Factor (RTF) benchmark."""

from __future__ import annotations

import io
import json
import os
import platform
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from tts_poc.engine import PiperTTSEngine

BENCHMARK_SENTENCES = [
    ("short", "Hello, your order is ready for pickup."),
    ("medium", "Self-hosted speech synthesis runs locally on CPU with predictable latency and no third-party API calls."),
    ("long", "When evaluating a text-to-speech pipeline, always measure latency, real-time factor, and objective error rates on held-out sentences before shipping to production."),
]


def _wav_duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / rate if rate > 0 else 0.0


def run_benchmark(
    models_dir: Path,
    voice: str | None = None,
    runs_per_sentence: int = 5,
    output_path: Path | None = None,
) -> dict[str, Any]:
    engine = PiperTTSEngine(models_dir=models_dir)
    # Warm-up run (loads ONNX session)
    t_load0 = time.perf_counter()
    engine.synthesize_wav_bytes("Warmup sentence.", voice=voice, speed=1.0)
    cold_start_ms = (time.perf_counter() - t_load0) * 1000.0

    results_by_bucket: list[dict[str, Any]] = []
    all_rtfs: list[float] = []
    all_lat_ms: list[float] = []

    for label, text in BENCHMARK_SENTENCES:
        lats_ms: list[float] = []
        durs_s: list[float] = []
        rtfs: list[float] = []
        for _ in range(runs_per_sentence):
            t0 = time.perf_counter()
            wav_bytes, _ = engine.synthesize_wav_bytes(text, voice=voice, speed=1.0)
            elapsed_s = time.perf_counter() - t0
            dur_s = _wav_duration(wav_bytes)
            rtf = elapsed_s / dur_s if dur_s > 0 else 0.0
            lats_ms.append(elapsed_s * 1000.0)
            durs_s.append(dur_s)
            rtfs.append(rtf)
            all_rtfs.append(rtf)
            all_lat_ms.append(elapsed_s * 1000.0)

        results_by_bucket.append(
            {
                "bucket": label,
                "chars": len(text),
                "runs": runs_per_sentence,
                "mean_audio_sec": round(float(np.mean(durs_s)), 3),
                "p50_latency_ms": round(float(np.percentile(lats_ms, 50)), 1),
                "p95_latency_ms": round(float(np.percentile(lats_ms, 95)), 1),
                "mean_rtf": round(float(np.mean(rtfs)), 4),
            }
        )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "voice": voice or (engine.list_voices()[0]["voice_id"] if engine.list_voices() else "unknown"),
        "device": "CPU (ONNX Runtime)",
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "cold_start_ms": round(cold_start_ms, 1),
        "overall_p50_latency_ms": round(float(np.percentile(all_lat_ms, 50)), 1),
        "overall_p95_latency_ms": round(float(np.percentile(all_lat_ms, 95)), 1),
        "overall_mean_rtf": round(float(np.mean(all_rtfs)), 4),
        "realtime_speedup_x": round(1.0 / float(np.mean(all_rtfs)), 1) if np.mean(all_rtfs) > 0 else None,
        "buckets": results_by_bucket,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
