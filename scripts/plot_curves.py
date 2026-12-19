"""Plot training curves from Lightning CSVLogger `metrics.csv` files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def _load_metrics(csv_path: Path, key: str) -> tuple[list[int], list[float]]:
    epochs: list[int] = []
    values: list[float] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            val = row.get(key)
            ep = row.get("epoch")
            if val not in (None, "") and ep not in (None, ""):
                try:
                    epochs.append(int(float(ep)))
                    values.append(float(val))
                except ValueError:
                    continue
    return epochs, values


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Piper VITS training curves.")
    parser.add_argument("--runs-dir", default="runs", help="Directory containing 30m/, 1h/, full/")
    parser.add_argument("--output", default="reports/training_curves.png")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    metric_candidates = ("val_mel", "loss_gen_all", "loss_disc_all")

    found_any = False
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for subset in ("30m", "1h", "full"):
        metrics_files = sorted((runs_dir / subset).rglob("metrics.csv"))
        if not metrics_files:
            continue
        csv_path = metrics_files[-1]
        for key in metric_candidates:
            eps, vals = _load_metrics(csv_path, key)
            if eps:
                ax.plot(eps, vals, label=f"{subset} ({key})")
                found_any = True
                break

    if not found_any:
        print("No Lightning metrics.csv files found yet. Run training first.")
        plt.close(fig)
        return 0

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss / Mel metric")
    ax.set_title("LowResTTS-POC — Fine-Tuning Curves (30m vs 1h vs Full)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curve plot to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
