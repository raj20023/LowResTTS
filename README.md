<div align="center">

# LowResTTS

**End-to-end, self-hosted open-source Text-to-Speech proof of concept**  
Assess a speech dataset → prepare & audit → fine-tune → evaluate honestly → serve on CPU with zero third-party TTS APIs.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20CPU-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-14%20passed-22C55E?logo=pytest&logoColor=white)
![RTF](https://img.shields.io/badge/CPU%20RTF-0.0379%20(26.4x)-38BDF8)

> **Personal Prototype Notice:** This repository is a **personal prototype** built entirely on **public, openly licensed data**. It is **not client work**. No third-party TTS API is used for training or serving, and no real person's voice is cloned without rights.

</div>

---

## Demo

Synthesizing natural English speech locally on CPU in **298 ms** (`355.5 KB` WAV, zero cloud API calls) through the built-in FastAPI web UI:

[![Watch LowResTTS Live Demo](assets/demo_poster.png)](https://github.com/raj20023/LowResTTS/raw/main/assets/demo.mp4)

> Click the preview above (or [download/watch `assets/demo.mp4`](assets/demo.mp4) · 15s, 1920×910, 2.5 MB).  
> Side-by-side **10 real vs. 10 generated WAV samples** are also available in [`samples/`](samples/README.md).

---

## Overview

| Item | Choice |
| --- | --- |
| **POC Language** | **US English (`en-US`)** — single female speaker (Linda Johnson), chosen so output naturalness can be judged directly. Pipeline is config-driven for low-resource languages (see Gujarati template [`configs/openslr78_gu.yaml`](configs/openslr78_gu.yaml)). |
| **Dataset** | [LJSpeech-1.1](https://keithito.com/LJ-Speech-Dataset/) — **Public Domain** (13,100 clips, 23.92 h, 22,050 Hz mono) |
| **Serving Voice (ONNX)** | `en_US-ljspeech-medium` — trained from scratch on LJSpeech-1.1 (verified clean in `OHF-Voice/piper1-gpl` `COMMERCIAL_USE.md`) |
| **Fine-Tuning Base Checkpoint** | `en_US-hifi_tts_92-medium` (`rhasspy/piper-checkpoints`, **CC BY 4.0** — clean replacement for non-commercial `lessac`) |
| **Serving Stack** | FastAPI + ONNX Runtime (CPU) + `espeak-ng` + `ffmpeg` (MP3) + Docker |
| **Training Target** | Free Colab or Kaggle GPU with resumable checkpoints (< 8 GPU hours total for `30m` / `1h` / `full`) |

---

## Architecture

```mermaid
flowchart LR
    A["Public Dataset\nLJSpeech-1.1 (Public Domain)"] --> B["Step 1: tts-poc assess\nAcoustic + Unicode + ASR Check"]
    B --> C["Step 2: tts-poc prepare\nResample, Trim, LUFS, Filter,\nPhonemize (espeak-ng)"]
    C --> D["Nested Splits\n30m | 1h | full + 50 Holdout"]
    D --> E["Step 3: tts-poc train\nPiper VITS Fine-Tune\n(hifi_tts_92 CC BY 4.0 base)"]
    E --> F["ONNX Export\nCPU-ready .onnx + MODEL_CARD"]
    F --> G["Step 4: tts-poc eval\nASR CER/WER, LSD/MCD,\nListening Sheet"]
    F --> H["Step 5: FastAPI + Docker\nPOST /tts (wav|mp3)\nGET /health, /voices, / UI"]
```

---

## Measured Results (Real Outputs Only)

### Step 1 — Dataset Assessment (`LJSpeech-1.1`, all 13,100 files)

Full report: [`reports/assess/assessment_report.md`](reports/assess/assessment_report.md)

| Metric | Measured Value |
| --- | --- |
| Total files / missing / unreadable | **13,100** / 0 / 0 |
| Total duration (raw) | **23.92 h** (86,117.1 s) |
| Format uniformity | **22,050 Hz**, 1 ch, `PCM_16` (100%) |
| Duration (min / median / p95 / max) | 1.11 s / 6.76 s / 9.73 s / 10.10 s |
| LUFS (median / mean / p5–p95) | −23.26 / −23.23 LUFS (−25.25 to −21.12) |
| SNR estimate (min / median / p95) | 14.86 / 33.16 / 44.06 dB |
| Silence ratio (< −40 dBFS, median) | 23.3% |
| Clipping (> 0.5% clipped samples) | **0** utterances (10 with peak ≥ 0.99; max ratio `3.7e-5`) |
| Transcript audit | 75 unique chars · 0 non-NFC · 0 control · 0 off-script · **4** smart-punctuation lines · 26 extra duplicate normalized utts |
| Speaker consistency | 1 speaker ID · spectral centroid `3410.0 ± 804.7 Hz` (CV `0.236`) |
| ASR round-trip (`faster-whisper tiny.en`, n=100) | Mean CER **4.88%** (median **0.0%**) · Mean WER **7.34%** (median **0.0%**) · 9 with WER > 0.25 |

### Step 2 — Data Preparation

Summary: [`reports/prepare/prep_summary.json`](reports/prepare/prep_summary.json)

| Stage | Result |
| --- | --- |
| Input → Kept / Dropped | `13,100` → **`13,099` kept** (`23.80 h`) / **`1` dropped** (`LJ008-0224`, `low_snr` `14.86 dB < 15.0 dB`) |
| Loudness & Phonemization | `pyloudnorm` ITU-R BS.1770 (`−20.0 LUFS`, `−1.0 dBFS` ceiling) + `piper.phonemize_espeak` (`en-us`) |
| Deterministic Splits (`seed=42`) | Holdout: **50** utts (`5.33 min`) · `30m`: **277** utts · `1h`: **557** utts · `full`: **13,049** utts (`23.71 h`) |
| Audit Log | Every keep/drop decision logged in `data/processed/ljspeech/filter_audit.jsonl` |

### Step 3 & Step 4 — Evaluation Table

| Model / Subset | Training Executed Here? | Mean CER (`tiny.en`) | Mean WER (`tiny.en`) | Mean LSD (dB) | Mean MCD Proxy (dB)\* | Subjective MOS |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `en_US-ljspeech-medium` (baseline ONNX, n=20) | Pretrained from scratch | **0.0585** (5.85%) | **0.1165** (11.65%) | **17.82** | **90.67** | Pending — *single native listener, not statistically valid* |
| Fine-tune `30m` (`hifi_tts_92` base) | Dry-run verified (Colab/Kaggle notebook ready) | *Not measured* | *Not measured* | *Not measured* | *Not measured* | *Not measured* |
| Fine-tune `1h` (`hifi_tts_92` base) | Dry-run verified (Colab/Kaggle notebook ready) | *Not measured* | *Not measured* | *Not measured* | *Not measured* | *Not measured* |
| Fine-tune `full` (`hifi_tts_92` base) | Dry-run verified (Colab/Kaggle notebook ready) | *Not measured* | *Not measured* | *Not measured* | *Not measured* | *Not measured* |

\*Linear time-alignment MCD proxy (no DTW), so duration differences inflate absolute dB; intended for relative checkpoint comparison.  
Subjective listening sheet (20 held-out + 10 hard cases): [`reports/eval/listening_sheet.md`](reports/eval/listening_sheet.md) · [`reports/eval/listening_sheet.csv`](reports/eval/listening_sheet.csv)

### Step 5 — CPU Latency & Real-Time Factor Benchmark

Report: [`reports/benchmark/cpu_benchmark.json`](reports/benchmark/cpu_benchmark.json) (16 logical CPUs, ONNX Runtime CPU, `en_US-ljspeech-medium`, 5 runs/bucket):

| Bucket | Chars | Mean Audio (s) | p50 Latency (ms) | p95 Latency (ms) | Mean RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 38 | 2.515 | **100.7** | 105.6 | 0.0404 |
| Medium | 103 | 7.711 | **286.6** | 290.4 | 0.0372 |
| Long | 163 | 10.038 | **364.1** | 369.9 | 0.0360 |
| **Overall** | — | — | **286.6** | **366.5** | **0.0379 (26.4× real time)** |

Cold start (ONNX session load + warmup): **1,757.8 ms**.

---

## Quickstart

```bash
# 1. Clone and install (Python 3.11, pinned versions)
git clone https://github.com/raj20023/LowResTTS.git
cd LowResTTS
uv venv --python 3.11 .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
uv pip install --no-deps -e .

# 2. Fetch public dataset & commercial-clean serving voice
python scripts/download_dataset.py
python scripts/download_voice.py

# 3. Assess & prepare (Steps 1–2)
tts-poc assess --config configs/ljspeech_en.yaml
tts-poc prepare --config configs/ljspeech_en.yaml

# 4. Fine-tune on free Colab / Kaggle GPU (Step 3)
#    Open notebooks/train_colab_kaggle.ipynb, or preview the CLI command:
tts-poc train --config configs/ljspeech_en.yaml --subset 30m \
  --base-ckpt models/hifi_tts_92.ckpt --dry-run

# 5. Evaluate & generate side-by-side samples (Step 4)
tts-poc eval --config configs/ljspeech_en.yaml \
  --model models/en_US-ljspeech-medium/en_US-ljspeech-medium.onnx \
  --output-dir reports/eval --max-items 20
python scripts/generate_samples.py

# 6. Benchmark, test, and serve (Step 5)
tts-poc benchmark --models-dir models --runs 5
pytest
tts-poc serve --host 127.0.0.1 --port 8000
```

### Docker

```bash
docker compose up --build
# Open http://localhost:8000
```

### API Reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Single-page web UI (text input, speed `0.5–2.0×`, WAV/MP3, audio player) |
| `GET` | `/health` | Liveness, loaded voice count, `ffmpeg` status, max text length |
| `GET` | `/voices` | Discovered local ONNX voices and metadata |
| `POST` | `/tts` | JSON `{ "text": "...", "speed": 1.0, "format": "wav" \| "mp3", "voice": null }` |

```bash
curl -X POST http://127.0.0.1:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello from self-hosted ONNX speech synthesis.","speed":1.0,"format":"wav"}' \
  --output speech.wav
```

---

## Repository Structure

```text
LowResTTS/
├── assets/                   # Demo video (demo.mp4) & preview poster (demo_poster.png)
├── configs/                  # ljspeech_en.yaml (active) + openslr78_gu.yaml (template)
├── notebooks/                # train_colab_kaggle.ipynb (resumable free GPU training)
├── reports/                  # Real outputs: assess, prepare, eval, listening sheet, benchmark
├── samples/                  # 10 real vs. 10 generated held-out WAV pairs + README
├── scripts/                  # download_dataset, download_voice, generate_samples, plot_curves
├── src/tts_poc/              # CLI, assess, prepare, train, evaluate, engine, api, web UI
├── tests/                    # 14 passing pytest unit & API tests
├── Dockerfile                # Multi-stage python:3.11-slim CPU server (non-root)
├── docker-compose.yml        # Local container deployment
├── LICENSES.md               # Full license register (red-flagged NC/unclear/copyleft items)
├── COST_AND_INFRA.md         # GPU training vs. CPU hosting cost, monitoring & scale notes
└── DEMO_SCRIPT.md            # 90-second live demo script
```

---

## Licensing Summary

Full register with every dependency and rejected alternative: **[`LICENSES.md`](LICENSES.md)**

- **Active & Clean:** LJSpeech-1.1 (**Public Domain**), `en_US-ljspeech-medium` (**Public Domain**, trained from scratch), `en_US-hifi_tts_92-medium` (**CC BY 4.0**), `onnxruntime` (**MIT**), `faster-whisper` / Whisper (**MIT**), FastAPI / PyTorch (**MIT / BSD-3-Clause**).
- **Copyleft Caution:** `piper-tts==1.9.2` (`OHF-Voice/piper1-gpl`) and `espeak-ng` are **GPL-3.0-or-later**; `ffmpeg` builds can include GPL encoders. Keep them isolated as unmodified external processes/services for commercial deployments.
- **Rejected (flagged red in `LICENSES.md`):** `facebook/mms-tts-*` (CC-BY-NC 4.0), `en_US-lessac-medium` (Blizzard research-only), `en_US-libritts_r-medium` (inherits `lessac`), `en_US-hfc_female-medium` (CC BY-NC-SA), `en_US-amy-medium` (undocumented license), and IIT Madras IndicTTS (customer-resale restrictions).

---

## Honest Limitations

1. **Fine-tuning runs not yet executed locally:** The `30m`, `1h`, and `full` fine-tuning commands and resumable Colab/Kaggle notebook are built and dry-run verified, **but no fine-tuned checkpoints were trained during this session**. Objective metrics above are for the public `en_US-ljspeech-medium` baseline only.
2. **Baseline holdout overlap:** Because `en_US-ljspeech-medium` was trained from scratch on all of LJSpeech-1.1, the 50-utterance holdout is strictly unseen only for fine-tunes starting from `hifi_tts_92`, not for the public baseline.
3. **Read-speech domain gaps:** 19th-century non-fiction audiobook narration has limited conversational prosody, questions/exclamations, modern numbers/currency/dates, acronyms, and loanwords.
4. **ASR round-trip caveats:** `faster-whisper tiny.en` (39M params) inflates WER on archaic vocabulary (`psalters` → `soldiers`, `missals` → `missiles`) and normalization differences (`etcetera` → `etc.`, `fifteenth` → `15th`).
5. **Subjective ratings pending:** Listening sheet scores are intentionally blank; any ratings from a single listener must be labeled *"single native listener, not statistically valid."*
6. **Docker build check:** `Dockerfile` and `docker-compose.yml` are provided, though the local Docker daemon was offline during testing so `docker build` was not executed here.

---

## Credits

- **Dataset:** Keith Ito & Linda Johnson — [LJSpeech-1.1](https://keithito.com/LJ-Speech-Dataset/) (Public Domain, LibriVox recordings).
- **TTS Tooling & Base Checkpoint:** Open Home Foundation / Rhasspy Piper (`OHF-Voice/piper1-gpl`, `rhasspy/piper-voices`, `rhasspy/piper-checkpoints`); NVIDIA Hi-Fi TTS reader 92 (Cori Samuel, [OpenSLR 109](https://www.openslr.org/109/), CC BY 4.0).
