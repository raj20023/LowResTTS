"""STEP 5: FastAPI self-hosted TTS API & lightweight web UI.

Endpoints:
  - GET  /         -> minimal single-page web UI
  - GET  /health   -> liveness/readiness + voice count + ffmpeg status
  - GET  /voices   -> discovered ONNX voices & metadata
  - POST /tts      -> {text, speed: 0.5-2.0, format: wav|mp3, voice?: str}
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from tts_poc import __version__
from tts_poc.engine import PiperTTSEngine, find_ffmpeg

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
MAX_TEXT_LENGTH = int(os.getenv("TTS_MAX_TEXT_LENGTH", "1000"))
MODELS_DIR = Path(os.getenv("TTS_MODELS_DIR", "models"))


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Text to synthesize")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speaking rate (0.5x to 2.0x)")
    format: Literal["wav", "mp3"] = Field(default="wav", description="Output audio format")
    voice: str | None = Field(default=None, description="Optional voice_id from GET /voices")

    @field_validator("text")
    @classmethod
    def _strip_and_check(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("text must not be empty or whitespace")
        if len(stripped) > MAX_TEXT_LENGTH:
            raise ValueError(f"text exceeds max length of {MAX_TEXT_LENGTH} characters")
        return stripped


def create_app(engine: PiperTTSEngine | None = None) -> FastAPI:
    app = FastAPI(
        title="LowResTTS-POC API",
        version=__version__,
        description="Self-hosted ONNX CPU text-to-speech proof of concept (no third-party TTS API).",
    )
    tts_engine = engine if engine is not None else PiperTTSEngine(models_dir=MODELS_DIR)
    app.state.engine = tts_engine

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        if STATIC_INDEX.exists():
            return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>LowResTTS-POC</h1><p>UI file missing. Use POST /tts.</p>")

    @app.get("/health")
    def health() -> dict[str, object]:
        voices = tts_engine.list_voices()
        return {
            "status": "ok",
            "version": __version__,
            "voices_loaded": len(voices),
            "ffmpeg_available": find_ffmpeg() is not None,
            "max_text_length": MAX_TEXT_LENGTH,
        }

    @app.get("/voices")
    def voices() -> dict[str, object]:
        return {"voices": tts_engine.list_voices()}

    @app.post("/tts")
    def synthesize(req: TTSRequest) -> Response:
        t0 = time.perf_counter()
        try:
            audio_bytes, media_type, sample_rate = tts_engine.synthesize(
                text=req.text,
                voice=req.voice,
                speed=req.speed,
                fmt=req.format,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ext = req.format
        headers = {
            "Content-Disposition": f'inline; filename="speech.{ext}"',
            "X-Sample-Rate": str(sample_rate),
            "X-Inference-Ms": f"{elapsed_ms:.1f}",
        }
        return Response(content=audio_bytes, media_type=media_type, headers=headers)

    return app


app = create_app()
