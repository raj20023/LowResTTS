"""CLI entry point for LowResTTS-POC (`tts-poc`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tts_poc.config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tts-poc",
        description="LowResTTS-POC: end-to-end self-hosted open-source TTS pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # STEP 1: assess
    p_assess = sub.add_parser("assess", help="Assess speech dataset quality & ASR round-trip.")
    p_assess.add_argument("--config", default="configs/ljspeech_en.yaml", help="YAML config path")
    p_assess.add_argument("--output-dir", default=None, help="Override assessment output dir")
    p_assess.add_argument("--no-asr", action="store_true", help="Skip ASR round-trip check")
    p_assess.add_argument("--max-files", type=int, default=0, help="Limit assessed audio files")

    # STEP 2: prepare
    p_prep = sub.add_parser("prepare", help="Resample, trim, normalize, filter & phonemize dataset.")
    p_prep.add_argument("--config", default="configs/ljspeech_en.yaml")
    p_prep.add_argument("--output-dir", default=None)
    p_prep.add_argument("--max-files", type=int, default=0)
    p_prep.add_argument("--no-wavs", action="store_true", help="Write manifests/audit without copying WAVs")
    p_prep.add_argument("--skip-phonemes", action="store_true")

    # STEP 3: train
    p_train = sub.add_parser("train", help="Fine-tune Piper VITS checkpoint on 30m, 1h, or full.")
    p_train.add_argument("--config", default="configs/ljspeech_en.yaml")
    p_train.add_argument("--subset", required=True, choices=["30m", "1h", "full"])
    p_train.add_argument("--base-ckpt", required=True, help="Path to clean base .ckpt")
    p_train.add_argument("--resume-ckpt", default=None, help="Optional checkpoint to resume from")
    p_train.add_argument("--max-epochs", type=int, default=None)
    p_train.add_argument("--dry-run", action="store_true", help="Write run_manifest.json without running training")

    # STEP 4: eval
    p_eval = sub.add_parser("eval", help="Evaluate an ONNX voice objectively + write listening sheet.")
    p_eval.add_argument("--config", default="configs/ljspeech_en.yaml")
    p_eval.add_argument("--model", required=True, help="Path to .onnx voice model")
    p_eval.add_argument("--holdout-csv", default=None)
    p_eval.add_argument("--holdout-wavs", default=None)
    p_eval.add_argument("--output-dir", default="reports/eval")
    p_eval.add_argument("--max-items", type=int, default=20)
    p_eval.add_argument("--asr-model", default="tiny.en")
    p_eval.add_argument("--no-asr", action="store_true")

    # STEP 5: serve
    p_serve = sub.add_parser("serve", help="Start self-hosted FastAPI TTS server.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    # STEP 5: benchmark
    p_bench = sub.add_parser("benchmark", help="Benchmark ONNX CPU latency and real-time factor.")
    p_bench.add_argument("--models-dir", default="models")
    p_bench.add_argument("--voice", default=None)
    p_bench.add_argument("--runs", type=int, default=5)
    p_bench.add_argument("--output", default="reports/benchmark/cpu_benchmark.json")

    args = parser.parse_args(argv)

    if args.command == "assess":
        from dataclasses import replace

        from tts_poc.assess import assess_dataset

        cfg = load_config(args.config)
        if args.no_asr:
            cfg = replace(cfg, assessment=replace(cfg.assessment, asr_check=replace(cfg.assessment.asr_check, enabled=False)))
        if args.max_files > 0:
            cfg = replace(cfg, assessment=replace(cfg.assessment, max_audio_files=args.max_files))
        report = assess_dataset(cfg, output_dir=Path(args.output_dir) if args.output_dir else None)
        print(
            json.dumps(
                {
                    "dataset": report["metadata"]["dataset_name"],
                    "assessed_files": report["audio"]["assessed_files"],
                    "total_duration_hours": report["audio"]["total_duration_hours"],
                    "asr_status": report["asr_roundtrip"].get("status"),
                    "output_dir": str(args.output_dir or cfg.assessment.output_dir),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "prepare":
        from tts_poc.prepare import prepare_dataset

        cfg = load_config(args.config)
        summary = prepare_dataset(
            cfg,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            max_files=args.max_files,
            write_wavs=not args.no_wavs,
            skip_phonemes=args.skip_phonemes,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "train":
        from tts_poc.train import prepare_or_run_training

        cfg = load_config(args.config)
        manifest = prepare_or_run_training(
            cfg=cfg,
            subset=args.subset,
            base_ckpt=Path(args.base_ckpt),
            resume_ckpt=Path(args.resume_ckpt) if args.resume_ckpt else None,
            max_epochs=args.max_epochs,
            dry_run=args.dry_run,
        )
        print(json.dumps({"subset": manifest["subset"], "shell_command": manifest["shell_command"], "dry_run": manifest["dry_run"]}, indent=2))
        return 0

    if args.command == "eval":
        from tts_poc.evaluate import evaluate_voice

        cfg = load_config(args.config)
        holdout_csv = Path(args.holdout_csv) if args.holdout_csv else Path(cfg.prepare.output_dir) / "holdout" / "metadata.csv"
        holdout_wavs = Path(args.holdout_wavs) if args.holdout_wavs else Path(cfg.prepare.output_dir) / "wavs"
        res = evaluate_voice(
            cfg=cfg,
            onnx_model_path=Path(args.model),
            holdout_csv=holdout_csv,
            holdout_wavs_dir=holdout_wavs,
            output_dir=Path(args.output_dir),
            max_items=args.max_items,
            asr_model_size=args.asr_model,
            run_asr=not args.no_asr,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=2))
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("tts_poc.api:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "benchmark":
        from tts_poc.benchmark import run_benchmark

        report = run_benchmark(
            models_dir=Path(args.models_dir),
            voice=args.voice,
            runs_per_sentence=args.runs,
            output_path=Path(args.output),
        )
        print(json.dumps(report, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
