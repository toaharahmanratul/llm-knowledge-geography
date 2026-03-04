"""Data utilities – config loading, MNLI slicing, prompt formatting."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from datasets import Dataset, load_dataset

from src.constants import (
    LABEL_ID_TO_NAME,
    PREDICTION_ALIASES,
    PROMPT_TEMPLATE,
)

# ── Config ──────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/default.yaml") -> dict[str, Any]:
    """Load the YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)

# ── Path helpers ────────────────────────────────────────────────────────────

def slice_parquet_path(cfg: dict, slice_id: int) -> Path:
    """Return the path to a slice parquet file."""
    return Path(cfg["paths"]["slices_dir"]) / f"slice_{slice_id:02d}.parquet"

def checkpoint_dir(cfg: dict, model_name: str, slice_id: int, step: int) -> Path:
    """Return the path to a specific checkpoint directory."""
    root = Path(cfg["paths"]["data_root"])
    return root / model_name / f"{slice_id:02d}_{model_name}" / f"checkpoint-{step}"


def model_output_dir(cfg: dict, model_name: str, slice_id: int) -> Path:
    """Return the output directory for a trained model (slice level)."""
    root = Path(cfg["paths"]["data_root"])
    return root / model_name / f"{slice_id:02d}_{model_name}"


# ── Dataset ─────────────────────────────────────────────────────────────────

def download_mnli(cfg: dict) -> Dataset:
    """Download the MNLI training split from GLUE."""
    ds = load_dataset(
        cfg["dataset"]["name"],
        cfg["dataset"]["config"],
        split=cfg["dataset"]["split"],
    )
    return ds


def partition_dataset(dataset: Dataset, cfg: dict) -> list[Dataset]:
    """
    Randomly partition *dataset* into ``num_slices`` disjoint slices.

    The last slice absorbs any remainder so no samples are dropped.
    """
    num_slices = cfg["dataset"]["num_slices"]
    seed = cfg["dataset"]["seed"]

    indices = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(indices)

    slice_size = round(len(dataset) / num_slices)
    slices: list[Dataset] = []

    for i in range(num_slices):
        start = i * slice_size
        end = start + slice_size if i < num_slices - 1 else len(dataset)
        slices.append(dataset.select(indices[start:end]))

    return slices

def save_slices(slices: list[Dataset], cfg: dict) -> None:
    """Persist every slice as a parquet file under ``slices_dir``."""
    slices_dir = Path(cfg["paths"]["slices_dir"])
    slices_dir.mkdir(parents=True, exist_ok=True)

    for idx, ds in enumerate(slices, start=1):
        out = slices_dir / f"slice_{idx:02d}.parquet"
        ds.to_parquet(str(out))
        print(f"  ✓ Saved slice {idx:02d}  ({len(ds):,} samples)  →  {out}")


def load_slice(cfg: dict, slice_id: int) -> Dataset:
    """Load a previously saved slice from parquet."""
    path = slice_parquet_path(cfg, slice_id)
    if not path.exists():
        raise FileNotFoundError(
            f"Slice file not found: {path}\n"
            "Run `python scripts/setup_data.py` first."
        )
    return Dataset.from_parquet(str(path))


# ── Prompt formatting ──────────────────────────────────────────────────────

def format_prompt(premise: str, hypothesis: str) -> str:
    """Fill in the shared prompt template."""
    return PROMPT_TEMPLATE.format(premise=premise, hypothesis=hypothesis)


def format_sample(sample: dict) -> dict:
    """
    Format a single dataset sample into a ``text`` field suitable for SFT.

    The target answer is appended directly after the prompt so that the
    causal-LM learns to generate the label.
    """
    label_name = sample["label"]
    if isinstance(label_name, int):
        label_name = LABEL_ID_TO_NAME[label_name]
    # Capitalise for consistency with the prompt wording
    label_text = label_name.capitalize()
    prompt = format_prompt(sample["premise"], sample["hypothesis"])
    return {"text": prompt + " " + label_text}

def parse_prediction(raw: str) -> str:
    """
    Extract the first valid label from raw model output.

    Returns the *lowercased* canonical label or ``"unknown"``.
    """
    raw = raw.strip()
    for alias, canonical in PREDICTION_ALIASES.items():
        if alias in raw:
            return canonical
    return "unknown"

# ── Result helpers ──────────────────────────────────────────────────────────

def load_result_csv(path: str | Path) -> pd.DataFrame:
    """Load a result.csv and compute accuracy."""
    df = pd.read_csv(path)
    df["correct"] = df["prediction"] == df["label"]
    return df
