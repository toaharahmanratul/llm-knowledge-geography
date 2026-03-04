#!/usr/bin/env python3
"""
Evaluate a checkpoint on its own training slice and write result.csv.

Usage
-----
    python scripts/evaluate.py --model llama2 --slice_id 1 --checkpoint 154
    python scripts/evaluate.py --model llama2 --slice_id 1 --checkpoint all
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from tqdm import tqdm

from src.constants import CHECKPOINT_STEPS, LABEL_ID_TO_NAME, MODEL_HF_IDS
from src.data_utils import (
    checkpoint_dir,
    format_prompt,
    load_config,
    load_slice,
    parse_prediction,
)
from src.model_utils import load_adapter, load_base_model, load_tokenizer


@torch.inference_mode()
def evaluate_checkpoint(
    model,
    tokenizer,
    dataset,
    batch_size: int = 16,
    max_new_tokens: int = 16,
) -> pd.DataFrame:
    """Run inference on every sample and return a DataFrame with predictions."""
    all_preds: list[str] = []
    premises: list[str] = []
    hypotheses: list[str] = []
    labels: list[str] = []

    for start in tqdm(range(0, len(dataset), batch_size), desc="Evaluating"):
        batch = dataset[start : start + batch_size]

        # Resolve labels
        for lbl in batch["label"]:
            labels.append(LABEL_ID_TO_NAME[lbl] if isinstance(lbl, int) else lbl)
        premises.extend(batch["premise"])
        hypotheses.extend(batch["hypothesis"])

        # Build prompts
        prompts = [
            format_prompt(p, h)
            for p, h in zip(batch["premise"], batch["hypothesis"])
        ]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

        # Decode only the new tokens
        for i, ids in enumerate(outputs):
            new_ids = ids[inputs["input_ids"].shape[1] :]
            raw = tokenizer.decode(new_ids, skip_special_tokens=True)
            all_preds.append(parse_prediction(raw))

    return pd.DataFrame(
        {
            "label": labels,
            "premise": premises,
            "hypothesis": hypotheses,
            "prediction": all_preds,
        }
    )


def run_eval(cfg: dict, model_name: str, slice_id: int, step: int) -> None:
    """Load model, evaluate, save result.csv."""
    ckpt_path = checkpoint_dir(cfg, model_name, slice_id, step)
    if not ckpt_path.exists():
        print(f"⚠️  Checkpoint not found: {ckpt_path}")
        return

    result_path = ckpt_path / "result.csv"
    if result_path.exists():
        print(f"   result.csv already exists at {result_path}, skipping.")
        return

    print(f"\n⏳ Loading base model ({model_name}) …")
    base_model = load_base_model(model_name, cfg=cfg)

    print(f"⏳ Loading adapter from {ckpt_path} …")
    model = load_adapter(base_model, ckpt_path)

    tokenizer = load_tokenizer(str(ckpt_path))

    print(f"⏳ Loading slice {slice_id:02d} …")
    dataset = load_slice(cfg, slice_id)

    ecfg = cfg["evaluation"]
    df = evaluate_checkpoint(
        model,
        tokenizer,
        dataset,
        batch_size=ecfg["batch_size"],
        max_new_tokens=ecfg["max_new_tokens"],
    )

    df.to_csv(str(result_path), index=False)
    accuracy = (df["prediction"] == df["label"]).mean()
    print(f"✅ Saved {result_path}  |  accuracy = {accuracy:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_HF_IDS.keys()))
    parser.add_argument("--slice_id", type=int, required=True)
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Step number (154, 308, 462) or 'all'",
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.checkpoint.lower() == "all":
        steps = CHECKPOINT_STEPS
    else:
        steps = [int(args.checkpoint)]

    for step in steps:
        run_eval(cfg, args.model, args.slice_id, step)


if __name__ == "__main__":
    main()
