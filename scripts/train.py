#!/usr/bin/env python3
"""
Fine-tune a base model on a single MNLI slice using LoRA + SFTTrainer.

Usage
-----
    python scripts/train.py --model llama2 --slice_id 1
    python scripts/train.py --model llama2 --slice_id 5 --config configs/default.yaml

Checkpoints are saved at steps 154, 308, and 462 (1 / 2 / 3 epochs).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import TrainingArguments
from trl import SFTTrainer

from src.constants import MODEL_HF_IDS
from src.data_utils import (
    format_sample,
    load_config,
    load_slice,
    model_output_dir,
)
from src.model_utils import load_base_model, load_tokenizer, make_lora_config


def main() -> None:
    # ── CLI ──────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="Train one LoRA model on a slice")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_HF_IDS.keys()))
    parser.add_argument("--slice_id", type=int, required=True, help="Slice ID (1–40)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_name = args.model
    slice_id = args.slice_id
    hf_id = MODEL_HF_IDS[model_name]

    assert 1 <= slice_id <= cfg["dataset"]["num_slices"], "slice_id must be 1–40"

    output_dir = model_output_dir(cfg, model_name, slice_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────
    print(f"⏳ Loading slice {slice_id:02d} …")
    dataset = load_slice(cfg, slice_id)
    dataset = dataset.map(format_sample, remove_columns=dataset.column_names)
    print(f"   Samples: {len(dataset):,}")

    # ── Tokenizer ────────────────────────────────────────────────────────
    print(f"⏳ Loading tokenizer for {hf_id} …")
    tokenizer = load_tokenizer(hf_id, padding_side="right")  # right for training

    # ── Model ────────────────────────────────────────────────────────────
    print(f"⏳ Loading base model {hf_id} …")
    base_model = load_base_model(model_name, cfg=cfg)
    base_model.resize_token_embeddings(len(tokenizer))

    # ── LoRA config ──────────────────────────────────────────────────────
    lora_config = make_lora_config(cfg)

    # ── Training arguments ───────────────────────────────────────────────
    tcfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=tcfg["num_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=tcfg["learning_rate"],
        warmup_ratio=tcfg["warmup_ratio"],
        weight_decay=tcfg["weight_decay"],
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        logging_steps=tcfg["logging_steps"],
        save_strategy="steps",
        save_steps=tcfg["save_steps"],
        save_total_limit=None, #before it was 3 but some auto save checkpoints are there which overwrites our 3 fixed checkpoints.
        bf16=tcfg["bf16"],
        report_to="none",
    )

    # ── Trainer ──────────────────────────────────────────────────────────
    print("⏳ Initialising SFTTrainer …")
    trainer = SFTTrainer(
        model=base_model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
        tokenizer=tokenizer,
        max_seq_length=tcfg["max_seq_length"],
        dataset_text_field="text",
    )

    # ── Debug ────────────────────────────────────────────────────────────
    sample_batch = next(iter(trainer.get_train_dataloader()))
    print(f"input_ids max: {sample_batch['input_ids'].max().item()}")
    print(f"labels max (ignoring -100): {sample_batch['labels'][sample_batch['labels'] != -100].max().item()}")
    print(f"Model vocab size: {base_model.config.vocab_size}")

    # ── Train ────────────────────────────────────────────────────────────
    print(f"\n🚀 Training slice {slice_id:02d} on {model_name} …\n")
    trainer.train()

    print(f"\n✅ Training complete. Checkpoints saved under {output_dir}")


if __name__ == "__main__":
    main()
