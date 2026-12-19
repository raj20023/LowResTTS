"""STEP 3: Resumable fine-tuning orchestrator for Piper VITS (`tts-poc train`).

Generates reproducible run manifests (exact configs, seeds, commands, checkpoint
paths, commercial-clean base provenance) and runs `piper.train` on the requested
subset (`30m`, `1h`, or `full`) with resumable Lightning checkpoints.

Important:
  - Uses `rhasspy/piper-checkpoints` -> `en_US-hifi_tts_92-medium` (CC BY 4.0)
    as the commercial-safe base checkpoint (replaces lessac).
  - Preserves `hifi_tts_92`'s diphthong vowel clusters so phoneme IDs match!
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tts_poc.config import PipelineConfig

HIFI_TTS_92_VOWEL_CLUSTERS = '[["a","ɪ"],["a","ʊ"],["e","ɪ"],["o","ʊ"],["ɔ","ɪ"]]'


def build_piper_train_command(
    cfg: PipelineConfig,
    subset: str,
    run_dir: Path,
    base_ckpt: Path,
    processed_dir: Path | None = None,
    resume_ckpt: Path | None = None,
    max_epochs: int | None = None,
) -> list[str]:
    """Construct the exact `python -m piper.train fit` command for a subset."""
    prep_dir = processed_dir or Path(cfg.prepare.output_dir)
    csv_path = prep_dir / "subsets" / subset / "metadata.csv"
    audio_dir = prep_dir / "wavs"
    cache_dir = run_dir / "cache"
    config_out = run_dir / "config.json"

    epochs = max_epochs or cfg.training.max_epochs_by_subset.get(subset, 20)
    espeak_voice = cfg.prepare.phonemizer.language

    cmd = [
        sys.executable,
        "-m",
        "piper.train",
        "fit",
        "--data.voice_name",
        f"{cfg.project.voice_id}-{subset}",
        "--data.csv_path",
        str(csv_path),
        "--data.audio_dir",
        str(audio_dir),
        "--model.sample_rate",
        str(cfg.training.sample_rate),
        "--data.espeak_voice",
        espeak_voice,
        "--data.cache_dir",
        str(cache_dir),
        "--data.config_path",
        str(config_out),
        "--data.batch_size",
        str(cfg.training.batch_size),
        "--data.vowel_clusters",
        HIFI_TTS_92_VOWEL_CLUSTERS,
        "--ckpt_path",
        str(resume_ckpt if resume_ckpt else base_ckpt),
        "--trainer.max_epochs",
        str(epochs),
        "--trainer.precision",
        cfg.training.precision,
        "--trainer.default_root_dir",
        str(run_dir),
        "--trainer.accelerator",
        "gpu",
        "--trainer.devices",
        "1",
        "--seed_everything",
        str(cfg.training.seed),
    ]
    return cmd


def build_export_onnx_command(ckpt_path: Path, output_onnx: Path) -> list[str]:
    """Construct the `piper.train.export_onnx` command to export CPU-ready ONNX."""
    return [
        sys.executable,
        "-m",
        "piper.train.export_onnx",
        "--checkpoint",
        str(ckpt_path),
        "--output-file",
        str(output_onnx),
    ]


def prepare_or_run_training(
    cfg: PipelineConfig,
    subset: str,
    base_ckpt: Path,
    processed_dir: Path | None = None,
    resume_ckpt: Path | None = None,
    max_epochs: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write reproducible training manifest and optionally execute fine-tuning."""
    if subset not in cfg.training.max_epochs_by_subset and subset not in ("30m", "1h", "full"):
        raise ValueError(f"Unknown subset '{subset}'. Expected one of: 30m, 1h, full.")

    run_dir = Path(cfg.training.output_root) / subset
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_piper_train_command(
        cfg=cfg,
        subset=subset,
        run_dir=run_dir,
        base_ckpt=base_ckpt,
        processed_dir=processed_dir,
        resume_ckpt=resume_ckpt,
        max_epochs=max_epochs,
    )

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "subset": subset,
        "framework": cfg.training.framework,
        "base_checkpoint_repo": cfg.training.base_checkpoint_repo,
        "base_checkpoint_path": cfg.training.base_checkpoint_path,
        "base_checkpoint_license": cfg.training.base_checkpoint_license,
        "resume_checkpoint": str(resume_ckpt) if resume_ckpt else None,
        "seed": cfg.training.seed,
        "batch_size": cfg.training.batch_size,
        "precision": cfg.training.precision,
        "max_epochs": max_epochs or cfg.training.max_epochs_by_subset.get(subset, 20),
        "sample_rate": cfg.training.sample_rate,
        "vowel_clusters": HIFI_TTS_92_VOWEL_CLUSTERS,
        "command": cmd,
        "shell_command": shlex.join(cmd),
        "dry_run": dry_run,
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if dry_run:
        return manifest

    if not base_ckpt.exists() and not (resume_ckpt and resume_ckpt.exists()):
        raise FileNotFoundError(
            f"Base checkpoint not found at {base_ckpt}. Download it first from "
            f"Hugging Face dataset {cfg.training.base_checkpoint_repo} "
            f"({cfg.training.base_checkpoint_path}) or use notebooks/train_colab_kaggle.ipynb."
        )

    proc = subprocess.run(cmd, check=False)
    manifest["returncode"] = proc.returncode
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"piper.train exited with code {proc.returncode}. Inspect {run_dir} logs."
        )
    return manifest
