#!/usr/bin/env python3
"""
Layer-wise Causal Effects Visualization for LLM Contamination Detection.

Key fixes over previous versions:
  - Uses torch.no_grad() instead of @torch.inference_mode() 
    (inference_mode blocks param.data modifications needed for weight patching)
  - Uses direct weight patching (zero/restore LoRA weights) instead of scaling
    manipulation (which silently fails in PEFT 0.15.2)
  - Comprehensive diagnostics to catch failures early

Usage
-----
    CUDA_VISIBLE_DEVICES=0 python scripts/layerwise_causal_effects.py \
        --model llama2 --slice_id 1 --checkpoint 462

    CUDA_VISIBLE_DEVICES=0 python scripts/layerwise_causal_effects.py \
        --model llama2 --slice_id 1 --checkpoint 462 \
        --num_samples 200 --top_k_highlight 3
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import PeftModel
from tqdm import tqdm

from src.constants import LABEL_ID_TO_NAME, MODEL_HF_IDS
from src.data_utils import (
    checkpoint_dir,
    format_prompt,
    load_config,
    load_slice,
)
from src.model_utils import load_base_model, load_tokenizer


# ═══════════════════════════════════════════════════════════════════════════
#  Loss computation — uses torch.no_grad (NOT inference_mode!)
# ═══════════════════════════════════════════════════════════════════════════

def compute_loss(
    model,
    tokenizer,
    samples: list[dict],
    batch_size: int = 8,
) -> float:
    """Compute mean cross-entropy loss over samples."""
    total_loss = 0.0
    n_samples = 0

    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]

            texts = []
            for s in batch:
                label_name = s["label"]
                if isinstance(label_name, int):
                    label_name = LABEL_ID_TO_NAME[label_name]
                label_text = label_name.strip().capitalize()
                prompt = format_prompt(s["premise"], s["hypothesis"])
                texts.append(prompt + " " + label_text)

            encodings = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(model.device)

            input_ids = encodings["input_ids"]
            attention_mask = encodings["attention_mask"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous()

            loss_per_token = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            ).view(shift_labels.shape)

            masked_loss = (loss_per_token * shift_mask).sum(dim=1) / shift_mask.sum(dim=1).clamp(min=1)
            total_loss += masked_loss.sum().item()
            n_samples += len(batch)

    return total_loss / max(n_samples, 1)


# ═══════════════════════════════════════════════════════════════════════════
#  LoRA weight collection and patching
# ═══════════════════════════════════════════════════════════════════════════

def get_num_layers(model) -> int:
    """Return the number of transformer layers."""
    for attr_path in [
        "base_model.model.model.layers",
        "base_model.model.layers",
        "model.model.layers",
        "model.layers",
    ]:
        obj = model
        try:
            for attr in attr_path.split("."):
                obj = getattr(obj, attr)
            return len(obj)
        except AttributeError:
            continue
    raise RuntimeError("Cannot determine number of layers")


def collect_lora_weights(model) -> dict[int, list[tuple]]:
    """
    Collect all LoRA weight parameters grouped by layer index.
    Returns: {layer_idx: [(name, param_ref, original_data_clone), ...]}
    """
    lora_weights_by_layer = {}

    for name, param in model.named_parameters():
        if "lora_" not in name:
            continue

        layer_idx = None
        parts = name.split(".")
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts):
                try:
                    layer_idx = int(parts[i + 1])
                    break
                except ValueError:
                    continue

        if layer_idx is not None:
            if layer_idx not in lora_weights_by_layer:
                lora_weights_by_layer[layer_idx] = []
            lora_weights_by_layer[layer_idx].append((name, param, param.data.clone()))

    return lora_weights_by_layer


def zero_all_lora(lora_weights: dict):
    """Set all LoRA weights to zero."""
    for layer_idx, params in lora_weights.items():
        for name, param, _ in params:
            param.data.zero_()


def restore_all_lora(lora_weights: dict):
    """Restore all LoRA weights to original values."""
    for layer_idx, params in lora_weights.items():
        for name, param, original in params:
            param.data.copy_(original)


def restore_single_layer(lora_weights: dict, active_layer: int):
    """Zero everything, then restore ONLY the specified layer."""
    zero_all_lora(lora_weights)
    if active_layer in lora_weights:
        for name, param, original in lora_weights[active_layer]:
            param.data.copy_(original)


# ═══════════════════════════════════════════════════════════════════════════
#  Core: compute layer-wise causal effects
# ═══════════════════════════════════════════════════════════════════════════

def compute_layerwise_causal_effects(
    model,
    tokenizer,
    samples: list[dict],
    num_layers: int,
    batch_size: int = 8,
) -> tuple[np.ndarray, float, float]:

    lora_weights = collect_lora_weights(model)
    total_params = sum(len(v) for v in lora_weights.values())
    print(f"\n🔍 Found {total_params} LoRA parameter tensors across {len(lora_weights)} layers")

    if len(lora_weights) == 0:
        print("   ❌ No LoRA parameters found!")
        return np.full(num_layers, np.nan), np.nan, np.nan

    # Show diagnostics
    for layer_idx in sorted(lora_weights.keys())[:1]:
        for name, param, original in lora_weights[layer_idx][:2]:
            print(f"   Layer {layer_idx}: {name}")
            print(f"     shape={param.shape}, norm={original.norm():.4f}, device={param.device}")
        break

    # --- Step 1: Fine-tuned loss (all LoRA active) ---
    print("\n📏 Step 1: Fine-tuned loss (all LoRA active) …")
    restore_all_lora(lora_weights)
    finetuned_loss = compute_loss(model, tokenizer, samples, batch_size)
    print(f"   Fine-tuned loss: {finetuned_loss:.6f}")

    if np.isnan(finetuned_loss):
        print("   ❌ Fine-tuned loss is NaN! Running diagnostics …")
        _run_diagnostics(model, tokenizer, samples)
        return np.full(num_layers, np.nan), np.nan, np.nan

    # --- Step 2: Baseline loss (all LoRA zeroed) ---
    print("\n📏 Step 2: Baseline loss (all LoRA zeroed) …")
    zero_all_lora(lora_weights)

    # Verify
    for layer_idx in sorted(lora_weights.keys())[:1]:
        for name, param, _ in lora_weights[layer_idx][:1]:
            max_val = param.data.abs().max().item()
            assert max_val == 0.0, f"Weight not zeroed: {name} max={max_val}"
            print(f"   ✅ Verified zeroed: {name} (max={max_val})")
        break

    baseline_loss = compute_loss(model, tokenizer, samples, batch_size)
    print(f"   Baseline loss: {baseline_loss:.6f}")

    if np.isnan(baseline_loss):
        print("   ❌ Baseline loss is NaN! Running diagnostics …")
        _run_diagnostics(model, tokenizer, samples)
        restore_all_lora(lora_weights)
        return np.full(num_layers, np.nan), np.nan, np.nan

    total_reduction = baseline_loss - finetuned_loss
    print(f"\n   Total loss reduction: {total_reduction:.6f}")
    print(f"   (baseline {baseline_loss:.4f} → finetuned {finetuned_loss:.4f})")

    if abs(total_reduction) < 1e-8:
        print("   ❌ Zero reduction — weight patching not working")
        restore_all_lora(lora_weights)
        return np.full(num_layers, np.nan), baseline_loss, finetuned_loss

    # --- Step 3: Per-layer patching ---
    raw_effects = np.zeros(num_layers)
    print(f"\n🔬 Step 3: Per-layer causal effects ({num_layers} layers) …")
    for layer_idx in tqdm(range(num_layers), desc="Layer patching"):
        restore_single_layer(lora_weights, layer_idx)
        patched_loss = compute_loss(model, tokenizer, samples, batch_size)
        raw_effects[layer_idx] = (baseline_loss - patched_loss) / total_reduction

    # Restore full model
    restore_all_lora(lora_weights)

    print(f"\n   Sum of causal effects: {raw_effects.sum():.4f}  (ideally ≈ 1.0)")
    return raw_effects, baseline_loss, finetuned_loss


def _run_diagnostics(model, tokenizer, samples):
    """Debug helper when loss is NaN."""
    s = samples[0]
    label_name = s["label"]
    if isinstance(label_name, int):
        label_name = LABEL_ID_TO_NAME[label_name]
    text = format_prompt(s["premise"], s["hypothesis"]) + " " + label_name.strip().capitalize()

    print(f"   Sample text[:80]: {text[:80]}...")
    print(f"   Label: [{s['label']}]")

    enc = tokenizer(text, return_tensors="pt", max_length=512, truncation=True).to(model.device)
    print(f"   input_ids shape: {enc['input_ids'].shape}")
    print(f"   input_ids max: {enc['input_ids'].max().item()}")

    try:
        vocab_size = model.config.vocab_size
    except:
        vocab_size = "unknown"
    print(f"   Model vocab size: {vocab_size}")

    with torch.no_grad():
        out = model(**enc)
        logits = out.logits
        print(f"   logits shape: {logits.shape}")
        print(f"   logits has NaN: {torch.isnan(logits).any().item()}")
        print(f"   logits has Inf: {torch.isinf(logits).any().item()}")
        if not torch.isnan(logits).any():
            print(f"   logits min/max: {logits.min().item():.2f} / {logits.max().item():.2f}")


# ═══════════════════════════════════════════════════════════════════════════
#  Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_causal_effects(effects, model_name, slice_id, checkpoint,
                        output_dir, top_k_highlight=3):
    num_layers = len(effects)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    top_k_indices = np.argsort(np.abs(effects))[-top_k_highlight:]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9),
                                    gridspec_kw={"height_ratios": [1.2, 1]})
    fig.subplots_adjust(hspace=0.35)

    colors = ["tab:red" if i in top_k_indices else "tab:blue" for i in range(num_layers)]
    ax1.bar(range(num_layers), effects, color=colors, edgecolor="none", width=0.8)

    for idx in top_k_indices:
        ax1.annotate(f"Layer {idx}\n{effects[idx]:.3f}",
                     xy=(idx, effects[idx]), xytext=(0, 8),
                     textcoords="offset points", ha="center", va="bottom",
                     fontsize=7, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.85))

    ax1.set_xlabel("Layer Index", fontsize=12)
    ax1.set_ylabel("Causal Effect", fontsize=12)
    ax1.set_title(f"Layer-wise Causal Effects for MNLI Contamination\n"
                  f"(Slice {slice_id}, Checkpoint {checkpoint})",
                  fontsize=13, fontweight="bold")
    ax1.axhline(y=0, color="grey", linewidth=0.5, linestyle="--")
    ax1.set_xticks(range(0, num_layers, 5))

    sorted_indices = np.argsort(np.abs(effects))[::-1]
    abs_effects = np.abs(effects)
    total_abs = abs_effects.sum()
    cumulative = np.cumsum(abs_effects[sorted_indices]) / total_abs * 100 if total_abs > 0 else np.zeros(num_layers)

    ax2.plot(range(1, num_layers + 1), cumulative, "g-o", markersize=5,
             linewidth=2, label="Cumulative contribution")
    ax2.axhline(y=80, color="red", linewidth=1, linestyle="--", label="80% threshold")
    ax2.axhline(y=50, color="orange", linewidth=1, linestyle="--", label="50% threshold")

    for threshold, color in [(50, "orange"), (80, "red")]:
        crossed = np.where(cumulative >= threshold)[0]
        if len(crossed) > 0:
            k = crossed[0] + 1
            ax2.plot(k, cumulative[crossed[0]], "o", color=color, markersize=8, zorder=5)
            ax2.axvline(x=k, color=color, linewidth=0.7, linestyle=":", alpha=0.6)

    ax2.set_xlabel("Top-k Layers", fontsize=12)
    ax2.set_ylabel("Cumulative Contribution (%)", fontsize=12)
    ax2.set_title("Cumulative Contribution of Top-k Layers", fontsize=13, fontweight="bold")
    ax2.set_xlim(0.5, num_layers + 0.5)
    ax2.set_ylim(-2, 108)
    ax2.legend(loc="lower right", fontsize=10)

    fname = f"causal_effects_{model_name}_slice{slice_id:02d}_ckpt{checkpoint}.png"
    out_path = output_dir / fname
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n💾 Figure saved to {out_path}")
    return out_path


def save_effects_csv(effects, baseline_loss, finetuned_loss,
                     model_name, slice_id, checkpoint, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = f"causal_effects_{model_name}_slice{slice_id:02d}_ckpt{checkpoint}.csv"
    out_path = output_dir / fname

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer_index", "causal_effect"])
        for i, eff in enumerate(effects):
            writer.writerow([i, f"{eff:.6f}"])
        writer.writerow([])
        writer.writerow(["# baseline_loss", f"{baseline_loss:.6f}"])
        writer.writerow(["# finetuned_loss", f"{finetuned_loss:.6f}"])
        writer.writerow(["# total_reduction", f"{baseline_loss - finetuned_loss:.6f}"])
        writer.writerow(["# effects_sum", f"{effects.sum():.6f}"])

    print(f"💾 Raw effects saved to {out_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Layer-wise Causal Effects for LLM Contamination",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_HF_IDS.keys()))
    parser.add_argument("--slice_id", type=int, required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--top_k_highlight", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="./output/causal_effects")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    ckpt_path = checkpoint_dir(cfg, args.model, args.slice_id, args.checkpoint)
    if not ckpt_path.exists():
        print(f"❌ Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    print(f"📂 Checkpoint: {ckpt_path}")

    # Load data from result.csv first, fallback to slices
    csv_path = ckpt_path / "result.csv"
    if csv_path.exists():
        print(f"📂 Loading data from {csv_path} …")
        df = pd.read_csv(csv_path)
        samples = df[["premise", "hypothesis", "label"]].head(args.num_samples).to_dict("records")
    else:
        print(f"📂 Loading slice {args.slice_id:02d} …")
        dataset = load_slice(cfg, args.slice_id)
        n = min(args.num_samples, len(dataset))
        subset = dataset.select(range(n))
        samples = [{"premise": subset[i]["premise"],
                     "hypothesis": subset[i]["hypothesis"],
                     "label": subset[i]["label"]} for i in range(n)]

    print(f"   Using {len(samples)} samples")
    print(f"   Sample label: [{samples[0]['label']}] (type: {type(samples[0]['label']).__name__})")

    # Load model
    print(f"\n⏳ Loading base model ({args.model}) …")
    base_model = load_base_model(args.model, cfg=cfg)
    print(f"⏳ Loading LoRA adapter from {ckpt_path} …")
    model = PeftModel.from_pretrained(base_model, str(ckpt_path))
    model.eval()

    tokenizer = load_tokenizer(str(ckpt_path))

    num_layers = get_num_layers(model)
    print(f"   Model has {num_layers} transformer layers")

    # Quick sanity check: verify loss computation works
    print("\n🔬 Quick sanity check …")
    test_loss = compute_loss(model, tokenizer, samples[:4], batch_size=4)
    print(f"   Test loss on 4 samples: {test_loss:.6f}")
    if np.isnan(test_loss):
        print("   ❌ Loss is NaN even before weight patching!")
        _run_diagnostics(model, tokenizer, samples)
        sys.exit(1)

    # Compute causal effects
    effects, baseline_loss, finetuned_loss = compute_layerwise_causal_effects(
        model, tokenizer, samples, num_layers, batch_size=args.batch_size,
    )

    # Summary
    print("\n" + "=" * 60)
    print("Layer-wise Causal Effects Summary")
    print("=" * 60)
    if not np.all(np.isnan(effects)):
        sorted_idx = np.argsort(np.abs(effects))[::-1]
        for rank, idx in enumerate(sorted_idx[:10], 1):
            print(f"  #{rank:2d}  Layer {idx:2d}:  effect = {effects[idx]:+.4f}")
    else:
        print("  All effects are NaN — see diagnostics above.")
    print("=" * 60)

    save_effects_csv(effects, baseline_loss, finetuned_loss,
                     args.model, args.slice_id, args.checkpoint, args.output_dir)

    if not np.all(np.isnan(effects)):
        plot_causal_effects(effects, args.model, args.slice_id, args.checkpoint,
                            args.output_dir, args.top_k_highlight)

    print("\n✅ Done!")


if __name__ == "__main__":
    main()