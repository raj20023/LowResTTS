# Cost and Infrastructure Note (Step 7)

All estimates below are **order-of-magnitude planning figures (USD, 2026 spot/on-demand cloud pricing ranges)** — verify current regional pricing before budgeting.

## 1. Training Cost (Fine-Tuning from `en_US-hifi_tts_92-medium`)

| Environment | GPU | Est. Wall Time (30m + 1h + full, target < 8 GPU hrs) | Est. Cost (USD) | Notes |
| --- | --- | --- | --- | --- |
| Google Colab (Free) | T4 (16 GB) | ~2.5–6.0 hrs across sessions | **$0** | Session disconnects; use Drive-backed resumable checkpoints (`--resume-ckpt`). |
| Kaggle Notebooks (Free) | T4 ×2 / P100 | ~2.5–5.5 hrs | **$0** | 30 GPU hrs/week quota; reliable for POCs. |
| On-demand Cloud GPU (e.g. L4 / A10G) | 24 GB VRAM | ~1.0–2.5 hrs | **~$1.00–$3.50** | Fastest repeatable CI retraining with `16-mixed` precision. |
| Local Laptop RTX 4060 | 8 GB VRAM | ~3–7 hrs (`batch_size=8–16`) | Electricity only | Works locally with smaller batch size and gradient accumulation. |

*Note:* Actual training wall-clock time is **not claimed as measured** in this repo until executed on GPU; run `notebooks/train_colab_kaggle.ipynb` to log exact times per subset.

## 2. Hosting Cost: CPU vs. GPU (Self-Hosted, Zero Third-Party TTS API)

Piper ONNX models are compact (~63 MB on disk) and synthesize **much faster than real-time on commodity CPUs** (see measured numbers in `reports/benchmark/cpu_benchmark.json`).

| Profile | Instance Class (Example) | Est. Monthly Cost | Rough Throughput | When to Choose |
| --- | --- | --- | --- | --- |
| **POC / Internal Tool** | 2 vCPU, 4 GB RAM (CPU) | **$15–$40 / mo** | 1–4 concurrent streams | Lowest cost; no GPU idle waste. |
| **SMB Production** | 4 vCPU, 8 GB RAM × 2 replicas (CPU) | **$80–$160 / mo** | 8–20 concurrent streams | High availability + rolling deploys. |
| **High-Volume Batch / Low Latency** | 1× L4 GPU (24 GB) | **$350–$600 / mo** | Very high batch throughput | Only justified once sustained CPU replicas cost more than a GPU. |

**Rule of thumb:** Stay on **CPU ONNX** until steady-state TTS demand exceeds ~5–8 CPU replicas or you adopt a much larger diffusion/LLM-based TTS architecture.

## 3. Monitoring & Backup Suggestions

- **Health & Readiness:** Poll `GET /health` (checks loaded voices, `ffmpeg` availability, version).
- **Metrics (Prometheus / OpenTelemetry):**
  - Request count & error rate (400/422 validation vs 500 synthesis failures).
  - Latency histograms (`p50`, `p95`, `p99` ms) segmented by text length & format (`wav` vs `mp3`).
  - Computed **RTF** (`inference_sec / audio_duration_sec`) — alert if `p95 RTF > 0.5`.
  - CPU saturation & RSS memory (watch for memory leaks in long-lived workers).
- **Privacy-Safe Logging:** Log request length, format, speed, status, latency, and voice ID — **avoid logging raw user text** if it may contain PII.
- **Backups & Artifact Versioning:**
  - Version immutable bundles (`<voice>-<version>.onnx`, `.onnx.json`, `MODEL_CARD`, `sha256sum`, `eval_results.json`) in object storage (S3/GCS/MinIO) with versioning enabled.
  - Keep raw & prepared datasets + `filter_audit.jsonl` in cold storage with checksum manifests so every voice is auditable and rebuildable.

## 4. What Changes at Production Scale

1. **Text Normalization Frontend:** Upgrade regex normalization to a dedicated WFST / locale-aware normalizer (currencies, dates, phone numbers, URLs, acronyms, code-switched loanwords).
2. **Async Queue / Caching:** Cache repeated prompts (IVR menus, notifications) in Redis/object storage keyed by `hash(voice, speed, format, normalized_text)`.
3. **Streaming Synthesis:** Move from buffered WAV/MP3 responses to chunked sentence-by-sentence streaming to cut time-to-first-byte (TTFB) on long paragraphs.
4. **Concurrency Tuning:** Run multiple Uvicorn/Gunicorn workers pinned to distinct CPU cores with `OMP_NUM_THREADS` / ONNX intra-op thread limits tuned to avoid oversubscription.
5. **Security & Abuse Controls:** Rate limiting, auth tokens at the API gateway, strict `max_text_length`, non-root container, SBOM + container CVE scanning.
6. **Legal Compliance Gate:** Verify `LICENSES.md` and `MODEL_CARD` chain in CI before promoting any new voice checkpoint to production.
