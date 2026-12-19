"""STEP 5: Local ONNX CPU TTS inference engine (Piper + ffmpeg MP3)."""

from __future__ import annotations

import io
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from tts_poc.text_norm import normalize_text


@dataclass(frozen=True)
class VoiceInfo:
    voice_id: str
    onnx_path: Path
    config_path: Path
    model_card_path: Path | None
    sample_rate: int | None
    language: str | None


def find_ffmpeg() -> str | None:
    """Locate ffmpeg executable on PATH or common WinGet/system locations."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        Path("/usr/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
    ):
        if candidate.exists():
            return str(candidate)
    local_app = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    if local_app.exists():
        matches = list(local_app.glob("*FFmpeg*/**/ffmpeg.exe"))
        if matches:
            return str(matches[0])
    return None


def discover_voices(models_dir: Path) -> dict[str, VoiceInfo]:
    """Discover all `<voice_id>.onnx` + `.onnx.json` pairs under `models_dir`."""
    import json

    voices: dict[str, VoiceInfo] = {}
    if not models_dir.exists():
        return voices

    for onnx_path in sorted(models_dir.rglob("*.onnx")):
        cfg_path = Path(f"{onnx_path}.json")
        if not cfg_path.exists():
            continue
        voice_id = onnx_path.stem
        card = onnx_path.parent / "MODEL_CARD"
        sr = None
        lang = None
        try:
            meta = json.loads(cfg_path.read_text(encoding="utf-8"))
            sr = meta.get("audio", {}).get("sample_rate")
            lang = meta.get("language", {}).get("code")
        except Exception:
            pass
        voices[voice_id] = VoiceInfo(
            voice_id=voice_id,
            onnx_path=onnx_path,
            config_path=cfg_path,
            model_card_path=card if card.exists() else None,
            sample_rate=sr,
            language=lang,
        )
    return voices


def wav_bytes_to_mp3(wav_bytes: bytes, bitrate: str = "128k") -> bytes:
    """Transcode in-memory WAV bytes to MP3 using ffmpeg."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is not installed or not on PATH; MP3 output requires ffmpeg."
        )
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            "-f",
            "mp3",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg MP3 conversion failed: {stderr}")
    return proc.stdout


class PiperTTSEngine:
    """Thread-friendly lazy-loading wrapper around Piper ONNX CPU inference."""

    def __init__(self, models_dir: Path | str = "models", mp3_bitrate: str = "128k") -> None:
        self.models_dir = Path(models_dir)
        self.mp3_bitrate = mp3_bitrate
        self._voices: dict[str, VoiceInfo] = discover_voices(self.models_dir)
        self._loaded: dict[str, object] = {}

    def refresh(self) -> None:
        self._voices = discover_voices(self.models_dir)

    def list_voices(self) -> list[dict[str, object]]:
        return [
            {
                "voice_id": v.voice_id,
                "language": v.language,
                "sample_rate": v.sample_rate,
                "has_model_card": v.model_card_path is not None,
            }
            for v in self._voices.values()
        ]

    def _get_voice(self, voice_id: str | None = None):
        if not self._voices:
            self.refresh()
        if not self._voices:
            raise FileNotFoundError(
                f"No Piper ONNX voice models found in {self.models_dir}. "
                "Run `python scripts/download_voice.py` first."
            )
        vid = voice_id or next(iter(self._voices.keys()))
        if vid not in self._voices:
            raise KeyError(f"Voice '{vid}' not found. Available: {list(self._voices.keys())}")
        if vid not in self._loaded:
            from piper import PiperVoice  # type: ignore[import-untyped]

            info = self._voices[vid]
            self._loaded[vid] = PiperVoice.load(
                str(info.onnx_path),
                config_path=str(info.config_path),
                use_cuda=False,
            )
        return vid, self._loaded[vid]

    def synthesize_wav_bytes(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> tuple[bytes, int]:
        """Synthesize text to PCM-16 WAV bytes on CPU.

        `speed` in [0.5, 2.0] maps inversely to Piper's `length_scale`.
        """
        if not (0.5 <= speed <= 2.0):
            raise ValueError("speed must be between 0.5 and 2.0")
        clean = normalize_text(text)
        if not clean:
            raise ValueError("text must not be empty after normalization")

        vid, model = self._get_voice(voice)
        info = self._voices[vid]
        length_scale = 1.0 / speed

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_fh:
            try:
                from piper.config import SynthesisConfig  # type: ignore[import-untyped]

                syn_cfg = SynthesisConfig(length_scale=length_scale)
                model.synthesize_wav(clean, wav_fh, syn_config=syn_cfg)
            except Exception:
                # Fallback for older piper-tts API signatures
                model.synthesize(clean, wav_fh, length_scale=length_scale)

        sr = int(info.sample_rate or 22050)
        return buf.getvalue(), sr

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        fmt: str = "wav",
    ) -> tuple[bytes, str, int]:
        """Synthesize text to WAV or MP3 bytes, returning (audio_bytes, media_type, sr)."""
        fmt_norm = fmt.lower().strip()
        if fmt_norm not in ("wav", "mp3"):
            raise ValueError("format must be 'wav' or 'mp3'")
        wav_bytes, sr = self.synthesize_wav_bytes(text=text, voice=voice, speed=speed)
        if fmt_norm == "mp3":
            return wav_bytes_to_mp3(wav_bytes, bitrate=self.mp3_bitrate), "audio/mpeg", sr
        return wav_bytes, "audio/wav", sr
