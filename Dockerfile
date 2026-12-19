# syntax=docker/dockerfile:1
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TTS_MODELS_DIR=/app/models \
    TTS_MAX_TEXT_LENGTH=1000

# System deps: espeak-ng (GPL-3.0) for phonemization, ffmpeg for MP3 output, libsndfile1 for audio I/O
RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    ffmpeg \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY configs ./configs

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install --no-deps -e .

# Create non-root user and writable models directory
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/models && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "tts_poc.api:app", "--host", "0.0.0.0", "--port", "8000"]
