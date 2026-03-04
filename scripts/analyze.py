#!/usr/bin/env python3
"""
Cross-slice analysis: compute and display accuracy across slices & checkpoints.

Usage
-----
    python scripts/analyze.py --model llama2
    python scripts/analyze.py --model llama2 --slices 1-10
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.constants import CHECKPOINT_NAMES, CHECKPOINT_STEPS, MODEL_HF_IDS
from src.data_utils import checkpoint_dir, load_config


def collect_results(cfg: dict, model_name: str, slice_ids: range) -> pd.DataFrame:
    """Gather accuracy from every available result.csv."""
    rows = []
    for sid in slice_ids:
        for step, ckpt_name in zip(CHECKPOINT_STEPS, CHECKPOINT_NAMES):
            csv_path = checkpoint_dir(cfg, model_name, sid, step) / "result.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            accuracy = (df["prediction"] == df["label"]).mean()

            # Per-class accuracy
            class_acc = {}
            for label in df["label"].unique():
                mask = df["label"] == label
                class_acc[label] = (df.loc[mask, "prediction"] == df.loc[mask, "label"]).mean()

            rows.append(
                {
                    "slice_id": sid,
                    "checkpoint": ckpt_name,
                    "epoch": step // 154,
                    "accuracy": accuracy,
                    "num_samples": len(df),
                    **{f"acc_{k}": v for k, v in class_acc.items()},
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-slice analysis")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_HF_IDS.keys()))
    parser.add_argument("--slices", type=str, default="1-40")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output", type=str, default=None, help="Save summary CSV")
    args = parser.parse_args()

    cfg = load_config(args.config)
    lo, hi = args.slices.split("-")
    slice_ids = range(int(lo), int(hi) + 1)

    print(f"📊 Collecting results for {args.model}, slices {args.slices} …\n")
    results = collect_results(cfg, args.model, slice_ids)

    if results.empty:
        print("No result.csv files found. Run training & evaluation first.")
        return

    # ── Summary table ────────────────────────────────────────────────────
    summary = (
        results.groupby("checkpoint")["accuracy"]
        .agg(["count", "mean", "std", "min", "max"])
        .rename(columns={"count": "n_slices"})
    )
    print("Accuracy summary by checkpoint:")
    print(summary.to_string(float_format="%.4f"))
    print()

    # ── Per-slice view ───────────────────────────────────────────────────
    pivot = results.pivot_table(
        index="slice_id", columns="checkpoint", values="accuracy"
    )
    print("Per-slice accuracy:")
    print(pivot.to_string(float_format="%.4f"))

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"\n💾 Full results saved to {args.output}")


if __name__ == "__main__":
    main()
