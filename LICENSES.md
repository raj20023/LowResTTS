# License Register — LowResTTS-POC

> **Disclaimer:** This register documents verified software, model, weight, and dataset provenance for engineering diligence. It is **not legal advice**. Have qualified legal counsel review before deploying in a closed-source or regulated commercial product.

Legend:
- **GREEN** — Permissive, commercial use allowed with standard notice/attribution.
- **YELLOW / CAUTION** — Commercial use allowed, **copyleft or ShareAlike conditions apply**; isolate as unmodified external service or comply with source-sharing terms.
- <span style="color:red">**RED — DO NOT USE / FLAGGED**</span> — Non-commercial, unclear, undocumented, or restrictive downstream license.

---

## 1. Active Components Used in This Repository

| Component | Type | Code License | Weights / Data License | Commercial Use? | Concerns / Compliance Notes |
| --- | --- | --- | --- | --- | --- |
| **LJSpeech-1.1** (`data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2`) | Dataset | N/A | **Public Domain** (texts 1884–1964; LibriVox audio) | **Yes (GREEN)** | Single female speaker (Linda Johnson). Credit Keith Ito / LibriVox as good practice. |
| **`en_US-ljspeech-medium`** (`rhasspy/piper-voices`) | Serving ONNX Voice | N/A (Piper grants no blanket grant over weights) | **Public Domain** (trained from scratch on LJSpeech-1.1; verified via `MODEL_CARD` and `OHF-Voice/piper1-gpl` `COMMERCIAL_USE.md`) | **Yes (GREEN)** | Must ship `MODEL_CARD` alongside `.onnx`. Trained from scratch — no `lessac` ancestry. |
| **`en_US-hifi_tts_92-medium`** (`rhasspy/piper-checkpoints`) | Fine-Tuning Base `.ckpt` | N/A | **CC BY 4.0** (Hi-Fi TTS reader 92, Cori Samuel, OpenSLR 109) | **Yes (GREEN)** | Requires attribution to Hi-Fi TTS (NVIDIA / Bakhturina et al., Interspeech 2021) and OpenSLR 109. Explicitly replaces `lessac` as a clean fine-tuning base. |
| **`OHF-Voice/piper1-gpl` (`piper-tts==1.9.2`)** | TTS Engine & Training Code | **GPL-3.0-or-later** | See individual voice `MODEL_CARD`s above | **Yes (CAUTION — Copyleft)** | <span style="color:red">**GPL-3.0 copyleft trigger:**</span> Commercial use is allowed, **but** modifying Piper or statically linking it into proprietary software requires disclosing source under GPL-3.0. Recommended pattern: run unmodified as an isolated microservice/container or CLI process. |
| **`espeak-ng`** (system CLI & bundled in `piper-tts`) | Phonemizer / G2P | **GPL-3.0-or-later** | GPL-3.0-or-later | **Yes (CAUTION — Copyleft)** | <span style="color:red">**GPL-3.0 copyleft:**</span> Same rule as Piper. Keep isolated behind process/service boundary (subprocess CLI or container). |
| **`ffmpeg`** (system binary for WAV → MP3) | Audio Transcoder | **LGPL-2.1+ or GPL-2.0+** (depends on build flags!) | N/A | **Yes (CAUTION — Build Dependent)** | <span style="color:red">**Check build flags:**</span> Debian/Ubuntu and Gyan full builds often enable GPL encoders (`libx264`, etc.). Invoking `ffmpeg` as an unmodified external CLI subprocess avoids linking obligations; verify build via `ffmpeg -L` before redistribution. |
| **`onnxruntime`** | CPU Inference Runtime | **MIT** | N/A | **Yes (GREEN)** | Permissive. Retain MIT copyright notice. |
| **`faster-whisper`** + **`openai/whisper-tiny.en`** | ASR Round-Trip Check (`assess` / `eval`) | **MIT** (`faster-whisper` & Whisper) | **MIT** (Whisper weights) | **Yes (GREEN)** | Used only offline for dataset/eval quality checks, not in serving path. |
| **`PyTorch`** (training route, Colab/Kaggle) | ML Framework | **BSD-3-Clause** | N/A | **Yes (GREEN)** | Permissive. |
| **`FastAPI` / `Uvicorn` / `Pydantic`** | API Server | **MIT** | N/A | **Yes (GREEN)** | Permissive. |
| **`NumPy` / `SciPy` / `SoundFile` / `pyloudnorm` / `PyYAML` / `Matplotlib` / `pytest` / `httpx`** | Audio / Eval / Tooling | **BSD-3-Clause / MIT / PSF** | N/A | **Yes (GREEN)** | Standard permissive Python licenses. (Exact versions pinned in `requirements.txt` after installation.) |

---

## 2. Optional Low-Resource Template (NOT Executed in English POC)

| Component | Type | License | Commercial Use? | Concerns / Compliance Notes |
| --- | --- | --- | --- | --- |
| **OpenSLR 78 (`gu_in_female.zip`)** | Gujarati Multi-Speaker Dataset | **CC BY-SA 4.0** | **Yes (CAUTION — ShareAlike)** | <span style="color:red">**ShareAlike ambiguity:**</span> Commercial use allowed with attribution; whether trained model weights or synthesized audio constitute "adaptations" requiring CC BY-SA 4.0 release is legally unsettled. Multi-speaker archive — must isolate ONE consistent `SpeakerID`. |
| **`ai4bharat/Rasa` (Gujarati female)** | Expressive Dataset (gated HF) | **CC BY 4.0** | **Yes (GREEN)** | Clean permissive license with attribution; requires Hugging Face account agreement to download (not used in this un-gated POC). |

---

## 3. Rejected / Flagged Alternatives (DO NOT USE Commercially)

| Component | License / Issue | Status | Why Rejected |
| --- | --- | --- | --- |
| **`facebook/mms-tts-eng` / `mms-tts-guj`** | **CC-BY-NC 4.0** | <span style="color:red">**RED — Non-Commercial**</span> | Explicitly prohibits commercial use of weights and generated audio. |
| **`en_US-lessac-medium`** (Piper) | **Blizzard 2013 research-only** | <span style="color:red">**RED — Non-Commercial**</span> | License restricts use to research/exploration; excludes commercial synthesis. |
| **`en_US-libritts_r-medium`** (Piper) | **Fine-tuned from `lessac`** | <span style="color:red">**RED — Inherited Restriction**</span> | Even though LibriTTS-R itself is CC BY 4.0, the `MODEL_CARD` explicitly says fine-tuned from `lessac` medium. |
| **`en_US-hfc_female-medium`** (Piper) | **CC BY-NC-SA** | <span style="color:red">**RED — Non-Commercial**</span> | Underlying dataset prohibits commercial use regardless of base model. |
| **`en_US-amy-medium`** (Piper) | **Undocumented dataset license** | <span style="color:red">**RED — Unclear**</span> | Excluded from `OHF-Voice/piper1-gpl` `COMMERCIAL_USE.md` because recordings have no documented license. |
| **AI4Bharat / IIT Madras IndicTTS** | **Custom IIT Madras License** | <span style="color:red">**RED — Restricts Customers**</span> | Prohibits downstream buyers from reselling, sublicensing, or reverse-engineering; excluded per Piper's `COMMERCIAL_USE.md`. |
| **Old `rhasspy/piper` repo** | **MIT (archived)** | <span style="color:red">**RED — Outdated / Bundled GPL Dep**</span> | Archived read-only; still depended on GPL-3.0 `espeak-ng`, which created licensing confusion that `OHF-Voice/piper1-gpl` resolved. |

---

## 4. Open Legal Questions Flagged Explicitly

1. **Derived-work status of neural weights:** Whether fine-tuned model weights (and synthesized audio) inherit ShareAlike obligations from **CC BY-SA 4.0** datasets (e.g., OpenSLR 78) or copyleft from **GPL-3.0** training tools is unsettled law. `OHF-Voice/piper1-gpl` explicitly takes no legal position.
2. **Voice rights / publicity:** This POC uses LJSpeech-1.1 (public domain LibriVox recordings). **Never** clone a real person's voice without explicit written consent and a talent release.
3. **Derivative `MODEL_CARD` hygiene:** Any redistributed `.onnx` voice must ship its `MODEL_CARD` alongside it so provenance is never stripped.
