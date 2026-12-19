"""Download commercial-clean Piper English voice `en_US-ljspeech-medium` + MODEL_CARD."""

from __future__ import annotations

import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/medium"
FILES = [
    "en_US-ljspeech-medium.onnx",
    "en_US-ljspeech-medium.onnx.json",
    "MODEL_CARD",
]


def main() -> int:
    out_dir = Path("models/en_US-ljspeech-medium")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Already present: {dest} ({dest.stat().st_size:,} bytes)")
            continue
        url = f"{BASE_URL}/{name}"
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"Saved {dest} ({dest.stat().st_size:,} bytes)")
    print("Voice ready. Always retain MODEL_CARD alongside the .onnx file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
