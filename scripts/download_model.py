#!/usr/bin/env python3
"""
Download a base model from HuggingFace Hub into the local cache.

Usage
-----
    python scripts/download_model.py --model llama2
    python scripts/download_model.py --model gemma
    python scripts/download_model.py --model mistral

Notes
-----
- LLaMA-2 requires an accepted licence and a HF token.
  Set the ``HF_TOKEN`` environment variable or run ``huggingface-cli login``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download

from src.constants import MODEL_HF_IDS
from src.data_utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a base model")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_HF_IDS.keys()),
        help="Model short name",
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hf_id = MODEL_HF_IDS[args.model]
    cache_dir = cfg["paths"]["models_cache"]

    print(f"⏳ Downloading {hf_id} → {cache_dir}")
    print("   (This may take a while for large models.)\n")

    local_path = snapshot_download(
        repo_id=hf_id,
        cache_dir=cache_dir,
        resume_download=True,
    )
    print(f"\n✅ Model saved to: {local_path}")


if __name__ == "__main__":
    main()
