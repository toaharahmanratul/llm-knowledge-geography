#!/usr/bin/env python3
"""
Download the MNLI dataset and partition it into 40 disjoint slices.

Usage
-----
    python scripts/setup_data.py [--config configs/default.yaml]
"""

import argparse
import sys
from pathlib import Path

# Allow running from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_utils import download_mnli, load_config, partition_dataset, save_slices

def main() -> None:
    parser = argparse.ArgumentParser(description="Download MNLI & create slices")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Config file path"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    slices_dir = Path(cfg["paths"]["slices_dir"])
    if slices_dir.exists() and any(slices_dir.glob("slice_*.parquet")):
        print(f"Slices already exist in {slices_dir}. Delete them to regenerate.")
        return

    print("⏳ Downloading MNLI (train split) from GLUE benchmark …")
    dataset = download_mnli(cfg)
    print(f"   Total samples: {len(dataset):,}")

    print(f"\n⏳ Partitioning into {cfg['dataset']['num_slices']} slices "
          f"(seed={cfg['dataset']['seed']}) …")
    slices = partition_dataset(dataset, cfg)

    print(f"\n⏳ Saving slices to {slices_dir} …")
    save_slices(slices, cfg)

    print(f"\n✅ Done. {len(slices)} slices saved.")


if __name__ == "__main__":
    main()
