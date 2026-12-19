"""Tests for Step 5 FastAPI endpoints and input validation."""

import io
import wave

import numpy as np
from fastapi.testclient import TestClient

from tts_poc.api import create_app


class _FakeEngine:
    def list_voices(self):
        return [
            {
                "voice_id": "fake_en_voice",
                "language": "en_US",
                "sample_rate": 22050,
                "has_model_card": True,
            }
        ]

    def synthesize(self, text: str, voice: str | None = None, speed: float = 1.0, fmt: str = "wav"):
        if voice and voice != "fake_en_voice":
            raise KeyError(f"Voice '{voice}' not found")
        sr = 22050
        samples = (np.zeros(int(sr * 0.2), dtype=np.int16)).tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples)
        media = "audio/mpeg" if fmt == "mp3" else "audio/wav"
        return buf.getvalue(), media, sr


def test_health_and_voices():
    client = TestClient(create_app(engine=_FakeEngine()))
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["voices_loaded"] == 1

    v = client.get("/voices")
    assert v.status_code == 200
    assert v.json()["voices"][0]["voice_id"] == "fake_en_voice"


def test_tts_valid_and_invalid_inputs():
    client = TestClient(create_app(engine=_FakeEngine()))

    ok = client.post("/tts", json={"text": "Hello world", "speed": 1.1, "format": "wav"})
    assert ok.status_code == 200
    assert ok.headers["content-type"] == "audio/wav"
    assert ok.content[:4] == b"RIFF"

    # Blank text rejected
    assert client.post("/tts", json={"text": "   ", "speed": 1.0, "format": "wav"}).status_code == 422
    # Out-of-range speed rejected
    assert client.post("/tts", json={"text": "Hi", "speed": 2.5, "format": "wav"}).status_code == 422
    assert client.post("/tts", json={"text": "Hi", "speed": 0.2, "format": "wav"}).status_code == 422
    # Bad format rejected
    assert client.post("/tts", json={"text": "Hi", "speed": 1.0, "format": "ogg"}).status_code == 422
    # Over max length rejected
    assert client.post("/tts", json={"text": "a" * 1001, "speed": 1.0, "format": "wav"}).status_code == 422
    # Unknown voice -> 404
    assert client.post("/tts", json={"text": "Hi", "voice": "missing"}).status_code == 404


def test_index_ui_served():
    client = TestClient(create_app(engine=_FakeEngine()))
    r = client.get("/")
    assert r.status_code == 200
    assert "LowResTTS-POC" in r.text
