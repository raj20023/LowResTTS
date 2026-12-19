"""Generate 10 synthesized samples side-by-side with 10 real held-out recordings."""

from __future__ import annotations

import shutil
from pathlib import Path

from tts_poc.engine import PiperTTSEngine


def main() -> int:
    holdout_csv = Path("data/processed/ljspeech/holdout/metadata.csv")
    wavs_dir = Path("data/processed/ljspeech/wavs")
    out_dir = Path("samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not holdout_csv.exists():
        raise FileNotFoundError(f"Missing {holdout_csv}. Run `tts-poc prepare` first.")

    rows: list[tuple[str, str]] = []
    for line in holdout_csv.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            uid, text = line.split("|", 1)
            rows.append((uid.strip(), text.strip()))

    chosen = rows[:10]
    engine = PiperTTSEngine(models_dir="models")

    manifest_lines = [
        "# Side-by-Side Audio Samples (Real vs. Generated)",
        "",
        "Generated using `en_US-ljspeech-medium` (ONNX CPU inference) against held-out recordings from **LJSpeech-1.1** (Public Domain).",
        "",
        "| # | Utterance ID | Real Recording | Generated Sample | Transcript |",
        "| ---: | --- | --- | --- | --- |",
    ]

    for idx, (uid, text) in enumerate(chosen, start=1):
        real_src = wavs_dir / f"{uid}.wav"
        real_dst = out_dir / f"{idx:02d}_{uid}_real.wav"
        gen_dst = out_dir / f"{idx:02d}_{uid}_gen.wav"

        shutil.copy2(real_src, real_dst)
        wav_bytes, _ = engine.synthesize_wav_bytes(text, voice="en_US-ljspeech-medium", speed=1.0)
        gen_dst.write_bytes(wav_bytes)
        manifest_lines.append(
            f"| {idx} | `{uid}` | `{real_dst.name}` | `{gen_dst.name}` | {text} |"
        )

    manifest_lines.append("")
    (out_dir / "README.md").write_text("\n".join(manifest_lines), encoding="utf-8")
    print(f"Wrote {len(chosen)} real + {len(chosen)} generated WAV files to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
