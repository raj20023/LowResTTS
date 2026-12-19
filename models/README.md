# Models Directory

Binary `.onnx` and `.ckpt` files are gitignored. Fetch the commercial-clean English female voice (`en_US-ljspeech-medium`, Public Domain dataset, trained from scratch):

```bash
python scripts/download_voice.py
```

Always keep `MODEL_CARD` beside every `.onnx` file — it carries the provenance and dataset license.

For fine-tuning from a clean base checkpoint (replacing the restricted `lessac` base):
- Repo: `rhasspy/piper-checkpoints` (Hugging Face dataset)
- File: `en/en_US/hifi_tts_92/medium/epoch=3642-val_mel=0.3319.ckpt`
- License: **CC BY 4.0** (Hi-Fi TTS reader 92, Cori Samuel, [OpenSLR 109](https://www.openslr.org/109/))
