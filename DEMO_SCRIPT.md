# 90-Second Demo Script — LowResTTS-POC

**Audience:** Engineering lead / stakeholder evaluating a self-hosted TTS pipeline.  
**Tone:** Honest, crisp, zero hype. Emphasize: *personal prototype on public data, zero third-party TTS APIs, clean licensing audit.*

---

**[0:00 – 0:15] Framing & Licensing Hygiene**
> "This is **LowResTTS-POC**, a personal prototype built on public data—not client work—showing an end-to-end, self-hosted TTS pipeline with zero third-party TTS API calls. Before writing training code, I audited every license: I rejected non-commercial models like MMS-TTS and `lessac`-derived Piper voices, and built on **LJSpeech-1.1 (Public Domain)** plus **`hifi_tts_92` (CC BY 4.0)** as the clean fine-tuning base. Every copyleft caution—Piper, `espeak-ng`, and `ffmpeg`—is flagged in `LICENSES.md`."

**[0:15 – 0:35] Step 1 & Step 2 — Assess & Prepare**
> *(Show `reports/assess/assessment_report.md` and `filter_audit.jsonl`)*
> "Step 1 runs `tts-poc assess`: duration, sample rates, LUFS loudness, clipping, silence ratio, SNR, Unicode checks, duplicate transcripts, speaker consistency, and a Whisper ASR round-trip alignment check. Step 2 (`tts-poc prepare`) resamples, trims silence, normalizes loudness, filters bad clips—recording every single keep/drop decision—and outputs nested `30m`, `1h`, and `full` splits for Colab/Kaggle fine-tuning."

**[0:35 – 1:00] Step 4 — Honest Evaluation & Samples**
> *(Show `reports/eval/` results table, `listening_sheet.md`, and play 1 real vs. 1 generated WAV from `samples/`)*
> "We measure objective ASR round-trip CER/WER and spectral distance against held-out recordings, paired with a listening sheet of 20 held-out sentences plus hard cases like currency, dates, acronyms, and loanwords—explicitly labeled *single native listener, not statistically valid*. Here is a real recording next to the local ONNX voice."

**[1:00 – 1:20] Step 5 — Live API & CPU Benchmark**
> *(Open `http://localhost:8000` web UI, type a sentence, adjust speed, play MP3/WAV, show `cpu_benchmark.json`)*
> "In production, the voice runs inside Docker on plain CPU via ONNX Runtime behind FastAPI (`POST /tts`, `GET /health`, `GET /voices`). No GPU needed for serving, and we log exact latency and real-time factor right here."

**[1:20 – 1:30] Close — Low-Resource Reuse & Cost**
> "The entire workflow is config-driven—swapping to a low-resource language like Gujarati (`configs/openslr78_gu.yaml`) is a config change, and `COST_AND_INFRA.md` lays out free Colab/Kaggle training versus ~$15–$40/month CPU hosting."
