"""Dataset manifest loaders for LJSpeech and OpenSLR TSV formats."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from tts_poc.config import DatasetConfig


@dataclass(frozen=True)
class UtteranceRecord:
    utt_id: str
    audio_path: Path
    raw_text: str
    normalized_ref_text: str
    speaker_id: str


def load_manifest(cfg: DatasetConfig) -> list[UtteranceRecord]:
    """Load dataset utterances according to `cfg.format`."""
    meta_path = Path(cfg.metadata_file)
    wavs_dir = Path(cfg.wavs_dir)
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    if not wavs_dir.exists():
        raise FileNotFoundError(f"WAV directory not found: {wavs_dir}")

    records: list[UtteranceRecord] = []
    speaker_re = re.compile(cfg.speaker_regex) if cfg.speaker_regex else None

    if cfg.format == "ljspeech":
        with meta_path.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.reader(fh, delimiter="|", quoting=csv.QUOTE_NONE)
            for row in reader:
                if not row:
                    continue
                utt_id = row[0].strip()
                raw_text = row[1].strip() if len(row) > 1 else ""
                norm_text = row[2].strip() if len(row) > 2 else raw_text
                audio_path = wavs_dir / f"{utt_id}.wav"
                spk = "single_speaker"
                if speaker_re:
                    m = speaker_re.search(utt_id)
                    if m:
                        spk = m.group(1)
                records.append(
                    UtteranceRecord(
                        utt_id=utt_id,
                        audio_path=audio_path,
                        raw_text=raw_text,
                        normalized_ref_text=norm_text,
                        speaker_id=spk,
                    )
                )
    elif cfg.format == "openslr_tsv":
        with meta_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                utt_id, raw_text = parts[0].strip(), parts[1].strip()
                audio_path = wavs_dir / f"{utt_id}.wav"
                spk = "unknown"
                if speaker_re:
                    m = speaker_re.search(utt_id)
                    if m:
                        spk = m.group(1)
                records.append(
                    UtteranceRecord(
                        utt_id=utt_id,
                        audio_path=audio_path,
                        raw_text=raw_text,
                        normalized_ref_text=raw_text,
                        speaker_id=spk,
                    )
                )
    else:
        raise ValueError(f"Unsupported dataset format: {cfg.format}")

    return records
