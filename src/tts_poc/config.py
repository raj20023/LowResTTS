"""Configuration loader for LowResTTS-POC."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    language: str
    voice_id: str
    speaker_name: str
    is_client_work: bool = False


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    url: str
    license: str
    format: str
    raw_dir: str
    metadata_file: str
    wavs_dir: str
    expected_sample_rate: int = 22050
    expected_channels: int = 1
    metadata_url: str | None = None
    speaker_regex: str | None = None


@dataclass(frozen=True)
class AsrCheckConfig:
    enabled: bool = True
    model_size: str = "tiny.en"
    sample_count: int = 100
    device: str = "cpu"
    compute_type: str = "int8"


@dataclass(frozen=True)
class AssessmentConfig:
    output_dir: str = "reports/assess"
    max_audio_files: int = 0
    asr_check: AsrCheckConfig = field(default_factory=AsrCheckConfig)
    silence_db_threshold: float = -40.0
    clipping_threshold: float = 0.99
    min_duration_sec: float = 1.0
    max_duration_sec: float = 12.0
    expected_script: str = "latin"
    seed: int = 42


@dataclass(frozen=True)
class SubsetConfig:
    name: str
    target_minutes: int


@dataclass(frozen=True)
class PhonemizerConfig:
    backend: str = "espeak-ng"
    language: str = "en-us"
    fallback_to_chars: bool = False


@dataclass(frozen=True)
class PrepareConfig:
    output_dir: str = "data/processed/ljspeech"
    target_sample_rate: int = 22050
    target_lufs: float = -20.0
    peak_ceiling_db: float = -1.0
    trim_top_db: float = 35.0
    pad_ms: int = 80
    min_duration_sec: float = 1.0
    max_duration_sec: float = 11.0
    min_snr_db: float = 15.0
    max_clip_ratio: float = 0.005
    max_silence_ratio: float = 0.65
    dedupe_transcripts: bool = False
    holdout_count: int = 50
    seed: int = 42
    phonemizer: PhonemizerConfig = field(default_factory=PhonemizerConfig)
    subsets: tuple[SubsetConfig, ...] = (
        SubsetConfig("30m", 30),
        SubsetConfig("1h", 60),
        SubsetConfig("full", 0),
    )


@dataclass(frozen=True)
class TrainingConfig:
    framework: str = "piper1-gpl (VITS)"
    base_checkpoint_repo: str = "rhasspy/piper-checkpoints"
    base_checkpoint_path: str = (
        "en/en_US/hifi_tts_92/medium/epoch=3642-val_mel=0.3319.ckpt"
    )
    base_checkpoint_config: str = "en/en_US/hifi_tts_92/medium/config.json"
    base_checkpoint_license: str = "CC BY 4.0 (Hi-Fi TTS reader 92, Cori Samuel)"
    quality: str = "medium"
    sample_rate: int = 22050
    batch_size: int = 16
    max_epochs_by_subset: dict[str, int] = field(
        default_factory=lambda: {"30m": 40, "1h": 30, "full": 20}
    )
    precision: str = "16-mixed"
    seed: int = 42
    checkpoint_every_epochs: int = 5
    output_root: str = "runs"


@dataclass(frozen=True)
class ServeConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    models_dir: str = "models"
    default_voice: str = "en_US-ljspeech-medium"
    max_text_length: int = 1000
    min_speed: float = 0.5
    max_speed: float = 2.0
    default_speed: float = 1.0
    default_format: str = "wav"
    mp3_bitrate: str = "128k"


@dataclass(frozen=True)
class PipelineConfig:
    project: ProjectConfig
    dataset: DatasetConfig
    assessment: AssessmentConfig
    prepare: PrepareConfig
    training: TrainingConfig
    serve: ServeConfig
    source_path: Path | None = None


def _require_section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in raw or not isinstance(raw[name], dict):
        raise ValueError(f"Missing or invalid config section: {name}")
    return raw[name]


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML pipeline configuration."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must parse to a mapping: {cfg_path}")

    project = ProjectConfig(**_require_section(raw, "project"))
    dataset = DatasetConfig(**_require_section(raw, "dataset"))

    assess_raw = dict(raw.get("assessment", {}))
    asr_raw = assess_raw.pop("asr_check", {})
    assessment = AssessmentConfig(
        asr_check=AsrCheckConfig(**asr_raw),
        **assess_raw,
    )

    prep_raw = dict(raw.get("prepare", {}))
    phon_raw = prep_raw.pop("phonemizer", {})
    subsets_raw = prep_raw.pop("subsets", None)
    subsets = (
        tuple(SubsetConfig(**s) for s in subsets_raw)
        if subsets_raw is not None
        else PrepareConfig().subsets
    )
    prepare = PrepareConfig(
        phonemizer=PhonemizerConfig(**phon_raw),
        subsets=subsets,
        **prep_raw,
    )

    training = TrainingConfig(**raw.get("training", {}))
    serve = ServeConfig(**raw.get("serve", {}))

    return PipelineConfig(
        project=project,
        dataset=dataset,
        assessment=assessment,
        prepare=prepare,
        training=training,
        serve=serve,
        source_path=cfg_path.resolve(),
    )
