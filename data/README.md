# Data Directory

Raw and processed audio files are gitignored. Download and prepare the dataset reproducibly:

```bash
python scripts/download_dataset.py
tts-poc assess --config configs/ljspeech_en.yaml
tts-poc prepare --config configs/ljspeech_en.yaml
```

**Dataset Credit:** [LJSpeech-1.1](https://keithito.com/LJ-Speech-Dataset/) by Keith Ito — Public Domain (texts 1884–1964; LibriVox audio).
