#!/usr/bin/env python3
"""
Evaluate the base model (no LoRA, no fine-tuning) on a slice.

This gives you the baseline accuracy to compare against fine-tuned checkpoints.

Usage
-----
    python scripts/evaluate_baseline.py --model llama2 --slice_id 1
    python scripts/evaluate_baseline.py --model llama2 --slice_id 1 --output data/llama2/baseline_slice_01.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from tqdm import tqdm

from src.constants import LABEL_ID_TO_NAME, MODEL_HF_IDS
from src.data_utils import (
    format_prompt,
    load_config,
    load_slice,
    parse_prediction,
)
from src.model_utils import load_base_model, load_tokenizer


@torch.inference_mode()
def evaluate_baseline(model, tokenizer, dataset, batch_size=16, max_new_tokens=16):
    """Run inference with the base model (no adapter)."""
    all_preds = []
    premises = []
    hypotheses = []
    labels = []

    for start in tqdm(range(0, len(dataset), batch_size), desc="Evaluating baseline"):
        batch = dataset[start : start + batch_size]

        for lbl in batch["label"]:
            labels.append(LABEL_ID_TO_NAME[lbl] if isinstance(lbl, int) else lbl)
        premises.extend(batch["premise"])
        hypotheses.extend(batch["hypothesis"])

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
        )

        for i, ids in enumerate(outputs):
            new_ids = ids[inputs["input_ids"].shape[1] :]
            raw = tokenizer.decode(new_ids, skip_special_tokens=True)
            all_preds.append(parse_prediction(raw))

    return pd.DataFrame({
        "label": labels,
        "premise": premises,
        "hypothesis": hypotheses,
        "prediction": all_preds,
    })


def main():
    parser = argparse.ArgumentParser(description="Evaluate base model (no fine-tuning)")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_HF_IDS.keys()))
    parser.add_argument("--slice_id", type=int, required=True, help="Slice ID (1-40)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hf_id = MODEL_HF_IDS[args.model]

    # Default output path
    if args.output is None:
        out_dir = Path(cfg["paths"]["data_root"]) / args.model
        out_dir.mkdir(parents=True, exist_ok=True)
        args.output = str(out_dir / f"baseline_slice_{args.slice_id:02d}.csv")

    print(f"⏳ Loading tokenizer for {hf_id} …")
    tokenizer = load_tokenizer(hf_id, padding_side="left")

    print(f"⏳ Loading base model {hf_id} (no fine-tuning) …")
    model = load_base_model(args.model, cfg=cfg)
    model.eval()

    print(f"⏳ Loading slice {args.slice_id:02d} …")
    dataset = load_slice(cfg, args.slice_id)

    print(f"\n🔍 Evaluating base model on slice {args.slice_id:02d} …\n")
    df = evaluate_baseline(model, tokenizer, dataset, batch_size=args.batch_size)

    df.to_csv(args.output, index=False)

    accuracy = (df["prediction"] == df["label"]).mean()
    unknown_pct = (df["prediction"] == "unknown").mean()

    print(f"\n{'='*50}")
    print(f"Base model (no fine-tuning): {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Unknown predictions: {unknown_pct*100:.1f}%")
    print(f"Results saved to: {args.output}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()



# python -c "
# import pandas as pd

# # Baseline
# df_base = pd.read_csv('data/llama2/baseline_slice_01.csv')
# print(f'Baseline (no fine-tuning): {(df_base[\"prediction\"] == df_base[\"label\"]).mean():.4f}')

# # Fine-tuned checkpoints
# for step in [154, 308, 462]:
#     path = f'data/llama2/01_llama2/checkpoint-{step}/result.csv'
#     try:
#         df = pd.read_csv(path)
#         acc = (df['prediction'] == df['label']).mean()
#         print(f'checkpoint-{step} ({step//154} epoch): {acc:.4f}')
#     except FileNotFoundError:
#         print(f'checkpoint-{step}: not found')
# "