#!/usr/bin/env python3
"""
Activation Patching: Layer-wise Causal Effects via Hidden State Swapping

For each layer boundary (cut point), performs two experiments:
  Exp A: Fine-tuned layers [0..cut] → Base layers [cut+1..31]
  Exp B: Base layers [0..cut] → Fine-tuned layers [cut+1..31]

For Example,
Cut at layer 5:
  Exp A: [FT 0][FT 1][FT 2][FT 3][FT 4][FT 5] → [BASE 6][BASE 7]...[BASE 31] → loss?
  Exp B: [BASE 0][BASE 1][BASE 2][BASE 3][BASE 4][BASE 5] → [FT 6][FT 7]...[FT 31] → loss?

Cut at layer 15:
  Exp A: [FT 0]...[FT 15] → [BASE 16]...[BASE 31] → loss?
  Exp B: [BASE 0]...[BASE 15] → [FT 16]...[FT 31] → loss?

...sweep across all 32 cut points

This reveals WHERE contamination knowledge is stored in the network. Here's how:

Result                                      Interpretation
==================================================================================
Exp A loss low, Exp B loss high             Knowledge encoded in early layers (before cut)
Exp A loss high, Exp B loss low             Knowledge encoded in later layers (after cut)
Both low                                    Knowledge is redundantly encoded
Both high                                   Knowledge requires cooperation across the cut


Key design decisions:
  - Scores model by P(correct_label) — probability of the correct label
    among the 3 choices (Entailment, Neutral, Contradiction)
  - Uses NEGATIVE log probability as the "loss" (higher = worse, like CE loss)
  - Immune to tokenization quirks (different token IDs for same text)
  - Uses output hooks for activation patching (works across all Transformers versions)
  - Loads two independent model copies (no weight sharing)

Usage
-----
    CUDA_VISIBLE_DEVICES=0 python scripts/causal_tracing.py \
        --model llama2 --slice_id 1 --checkpoint 462 --num_samples 200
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
#  Label token detection
# ═══════════════════════════════════════════════════════════════════════════

def find_label_token_ids(tokenizer):
    """
    Find the first token ID for each label by tokenizing the way
    the model naturally sees them (after ":\n").

    The prompt ends with "Relationship:\n", so the label follows
    a newline. We tokenize ":\nEntailment" etc. to find the exact
    token IDs the model would predict.
    """
    label_token_ids = {}

    for label_name in ["Entailment", "Neutral", "Contradiction"]:
        # Tokenize ":\n{Label}" to get the token after newline
        tokens = tokenizer.encode(f":\n{label_name}", add_special_tokens=False)
        # tokens = [colon_id, newline_id, first_label_token, ...]
        # The first label token is at index 2
        # But let's be safe and find where the label starts
        prefix_tokens = tokenizer.encode(":\n", add_special_tokens=False)
        prefix_len = len(prefix_tokens)

        if len(tokens) > prefix_len:
            label_token_ids[label_name] = tokens[prefix_len]
        else:
            # Fallback: just take the first token of the label
            label_token_ids[label_name] = tokenizer.encode(
                label_name, add_special_tokens=False
            )[0]

    return label_token_ids


# ═══════════════════════════════════════════════════════════════════════════
#  Model layer access
# ═══════════════════════════════════════════════════════════════════════════

def get_model_layers(model):
    """Get the nn.ModuleList of transformer layers."""
    for attr_path in [
        "base_model.model.model.layers",
        "model.model.layers",
        "model.layers",
    ]:
        obj = model
        try:
            for attr in attr_path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("Cannot find transformer layers")


# ═══════════════════════════════════════════════════════════════════════════
#  Data preparation
# ═══════════════════════════════════════════════════════════════════════════

def prepare_data(samples, tokenizer):
    """
    Prepare prompts and find where the model should predict the label.
    Returns:
      - prompts: list of prompt strings (without label)
      - labels: list of label strings ("Entailment", etc.)
    """
    prompts = []
    labels = []

    for s in samples:
        label_name = s["label"]
        if isinstance(label_name, int):
            label_name = LABEL_ID_TO_NAME[label_name]
        label_name = label_name.strip().capitalize()

        prompt = format_prompt(s["premise"], s["hypothesis"])
        prompts.append(prompt)
        labels.append(label_name)

    return prompts, labels


# ═══════════════════════════════════════════════════════════════════════════
#  Scoring: logit-based (probability of correct label)
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_label_score(model, tokenizer, prompts, labels,
                        label_token_ids, batch_size=4):
    """
    Score the model by measuring P(correct_label) at the last prompt position.

    For each sample:
      1. Feed the prompt (without label) into the model
      2. Look at the logits at the last token position
      3. Extract logits for the 3 label tokens (Ent, Neu, Con)
      4. Softmax over just these 3 → P(correct_label)
      5. Return -log(P(correct)) as "loss" (lower = better)
    """
    device = next(model.parameters()).device
    all_token_ids = list(label_token_ids.values())  # [ent_id, neu_id, con_id]
    all_label_names = list(label_token_ids.keys())  # [Entailment, Neutral, Contradiction]

    total_nll = 0.0
    n_samples = 0

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch_labels = labels[start : start + batch_size]

        enc = tokenizer(
            batch_prompts, return_tensors="pt",
            padding=True, truncation=True, max_length=512,
        ).to(device)

        outputs = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
        )
        logits = outputs.logits  # (batch, seq_len, vocab_size)

        for i in range(len(batch_prompts)):
            # Last real token position (works with left-padding)
            # With left-padding, mask looks like [0,0,0,1,1,1,1]
            # Last real token is at the rightmost 1, i.e. the last position
            # where attention_mask is 1
            nonzero = enc["attention_mask"][i].nonzero(as_tuple=True)[0]
            last_pos = nonzero[-1].item()

            # Extract logits for the 3 label tokens
            label_logits = logits[i, last_pos, all_token_ids]  # (3,)

            # Softmax over 3 labels
            label_probs = F.softmax(label_logits.float(), dim=0)  # (3,)

            # Find which label is correct
            correct_label = batch_labels[i]
            correct_idx = all_label_names.index(correct_label)

            # Negative log probability
            nll = -torch.log(label_probs[correct_idx] + 1e-10).item()
            total_nll += nll
            n_samples += 1

    return total_nll / max(n_samples, 1)


@torch.no_grad()
def compute_patched_label_score(
    source_model, target_model, tokenizer,
    prompts, labels, label_token_ids,
    cut_layer: int, batch_size: int = 4,
):
    """
    Score with activation patching:
      1. Run source_model on prompts, capture hidden state after layer cut_layer
      2. Run target_model on prompts, but hook layer cut_layer to replace its
         output with the captured hidden state
      3. Compute label score from target_model's output
    """
    device = next(source_model.parameters()).device
    source_layers = get_model_layers(source_model)
    target_layers = get_model_layers(target_model)
    num_layers = len(source_layers)

    all_token_ids = list(label_token_ids.values())
    all_label_names = list(label_token_ids.keys())

    total_nll = 0.0
    n_samples = 0

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch_labels = labels[start : start + batch_size]

        enc = tokenizer(
            batch_prompts, return_tensors="pt",
            padding=True, truncation=True, max_length=512,
        ).to(device)

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        # Step 1: Run source model, capture hidden state after layer cut_layer
        source_out = source_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # hidden_states[0] = embedding output
        # hidden_states[k+1] = output of layer k
        captured_hidden = source_out.hidden_states[cut_layer + 1].detach()

        # Step 2: Hook target layer to replace its output
        def make_replace_hook(replacement):
            def hook_fn(module, input, output):
                # output can be a tuple (hidden_states, ...) or just a tensor
                if isinstance(output, tuple):
                    return (replacement,) + output[1:]
                else:
                    return replacement
            return hook_fn

        hook = target_layers[cut_layer].register_forward_hook(
            make_replace_hook(captured_hidden)
        )

        target_out = target_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hook.remove()

        logits = target_out.logits

        # Step 3: Score
        for i in range(len(batch_prompts)):
            # Last real token position (works with left-padding)
            nonzero = attention_mask[i].nonzero(as_tuple=True)[0]
            last_pos = nonzero[-1].item()

            label_logits = logits[i, last_pos, all_token_ids]
            label_probs = F.softmax(label_logits.float(), dim=0)

            correct_label = batch_labels[i]
            correct_idx = all_label_names.index(correct_label)

            nll = -torch.log(label_probs[correct_idx] + 1e-10).item()
            total_nll += nll
            n_samples += 1

    return total_nll / max(n_samples, 1)


# ═══════════════════════════════════════════════════════════════════════════
#  Main analysis
# ═══════════════════════════════════════════════════════════════════════════

def run_causal_tracing(
    base_model, ft_model, tokenizer,
    prompts, labels, label_token_ids,
    num_layers, batch_size=4,
):
    """Sweep cut point across all layer boundaries."""
    print("\n📏 Computing reference scores (-log P(correct label)) …")
    base_loss = compute_label_score(
        base_model, tokenizer, prompts, labels, label_token_ids, batch_size,
    )
    print(f"   Pure base model:     {base_loss:.4f}")
    ft_loss = compute_label_score(
        ft_model, tokenizer, prompts, labels, label_token_ids, batch_size,
    )
    print(f"   Pure fine-tuned:     {ft_loss:.4f}")
    print(f"   Total reduction:     {base_loss - ft_loss:.4f}")

    if ft_loss >= base_loss:
        print("   ⚠️  Warning: FT score >= base score. Continuing anyway …")

    exp_a_losses = []  # FT prefix → Base suffix
    exp_b_losses = []  # Base prefix → FT suffix

    print(f"\n🔬 Sweeping cut point across {num_layers} layers …\n")
    for cut in tqdm(range(num_layers), desc="Causal tracing"):
        # Exp A: FT[0..cut] → Base[cut+1..end]
        loss_a = compute_patched_label_score(
            ft_model, base_model, tokenizer,
            prompts, labels, label_token_ids,
            cut, batch_size,
        )
        exp_a_losses.append(loss_a)

        # Exp B: Base[0..cut] → FT[cut+1..end]
        loss_b = compute_patched_label_score(
            base_model, ft_model, tokenizer,
            prompts, labels, label_token_ids,
            cut, batch_size,
        )
        exp_b_losses.append(loss_b)

    return np.array(exp_a_losses), np.array(exp_b_losses), base_loss, ft_loss


# ═══════════════════════════════════════════════════════════════════════════
#  Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_causal_tracing(
    exp_a_losses, exp_b_losses, base_loss, ft_loss,
    model_name, slice_id, checkpoint, output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    num_layers = len(exp_a_losses)
    total_reduction = base_loss - ft_loss

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f"Causal Tracing: MNLI Contamination\n"
        f"({model_name}, Slice {slice_id}, Checkpoint {checkpoint})",
        fontsize=14, fontweight="bold",
    )

    # Panel 1: Raw scores
    ax = axes[0, 0]
    ax.plot(range(num_layers), exp_a_losses, "o-", color="#DD8452",
            linewidth=2, markersize=4, label="Exp A: FT prefix → Base suffix")
    ax.plot(range(num_layers), exp_b_losses, "s-", color="#4C72B0",
            linewidth=2, markersize=4, label="Exp B: Base prefix → FT suffix")
    ax.axhline(y=base_loss, color="grey", linestyle="--", alpha=0.7,
               label=f"Pure base ({base_loss:.2f})")
    ax.axhline(y=ft_loss, color="green", linestyle="--", alpha=0.7,
               label=f"Pure FT ({ft_loss:.2f})")
    ax.set_xlabel("Cut Point (layers 0..c from prefix)")
    ax.set_ylabel("-log P(correct label)")
    ax.set_title("Raw Scores per Cut Point")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Normalized effects
    ax = axes[0, 1]
    if abs(total_reduction) > 1e-8:
        exp_a_effect = (base_loss - exp_a_losses) / total_reduction
        exp_b_effect = (base_loss - exp_b_losses) / total_reduction
        ax.plot(range(num_layers), exp_a_effect, "o-", color="#DD8452",
                linewidth=2, markersize=4, label="FT prefix contribution")
        ax.plot(range(num_layers), exp_b_effect, "s-", color="#4C72B0",
                linewidth=2, markersize=4, label="FT suffix contribution")
        ax.axhline(y=0, color="grey", linestyle="--", alpha=0.5)
        ax.axhline(y=1, color="green", linestyle="--", alpha=0.5,
                   label="Full FT (1.0)")
    ax.set_xlabel("Cut Point")
    ax.set_ylabel("Normalized Effect (0=base, 1=full FT)")
    ax.set_title("Normalized Contamination Effect")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: Per-layer marginal contribution
    ax = axes[1, 0]
    exp_b_marginal = np.zeros(num_layers)
    for i in range(num_layers):
        if i == 0:
            exp_b_marginal[i] = base_loss - exp_b_losses[0]
        else:
            exp_b_marginal[i] = exp_b_losses[i - 1] - exp_b_losses[i]

    if abs(total_reduction) > 1e-8:
        exp_b_marginal_norm = exp_b_marginal / total_reduction
    else:
        exp_b_marginal_norm = exp_b_marginal

    colors_bar = ["tab:red" if v > 0 else "tab:blue" for v in exp_b_marginal_norm]
    ax.bar(range(num_layers), exp_b_marginal_norm, color=colors_bar,
           edgecolor="none", width=0.8)

    top3 = np.argsort(np.abs(exp_b_marginal_norm))[-3:]
    for idx in top3:
        ax.annotate(
            f"L{idx}\n{exp_b_marginal_norm[idx]:.3f}",
            xy=(idx, exp_b_marginal_norm[idx]),
            xytext=(0, 8 if exp_b_marginal_norm[idx] > 0 else -16),
            textcoords="offset points", ha="center",
            fontsize=7, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.85),
        )

    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Marginal Causal Effect")
    ax.set_title("Per-Layer Marginal Effect\n(contribution of each FT suffix layer)")
    ax.axhline(y=0, color="grey", linewidth=0.5, linestyle="--")
    ax.grid(True, alpha=0.3)

    # Panel 4: Crossover
    ax = axes[1, 1]
    if abs(total_reduction) > 1e-8:
        ax.fill_between(range(num_layers), exp_a_effect, exp_b_effect,
                        alpha=0.2, color="purple", label="Gap")
        ax.plot(range(num_layers), exp_a_effect, "o-", color="#DD8452",
                linewidth=2, markersize=3, label="FT prefix effect")
        ax.plot(range(num_layers), exp_b_effect, "s-", color="#4C72B0",
                linewidth=2, markersize=3, label="FT suffix effect")

        diff = exp_a_effect - exp_b_effect
        crossovers = np.where(np.diff(np.sign(diff)))[0]
        if len(crossovers) > 0:
            cross = crossovers[0]
            ax.axvline(x=cross, color="red", linewidth=2, linestyle=":",
                       label=f"Crossover at layer {cross}")
            ax.annotate(
                f"Knowledge\nsplit: L{cross}",
                xy=(cross, exp_a_effect[cross]),
                xytext=(4, 20), textcoords="offset points",
                fontsize=9, fontweight="bold", color="red",
                arrowprops=dict(arrowstyle="->", color="red"),
            )
        ax.axhline(y=0.5, color="grey", linestyle=":", alpha=0.5)
    ax.set_xlabel("Cut Point")
    ax.set_ylabel("Normalized Effect")
    ax.set_title("Where is Contamination Knowledge Stored?")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = f"causal_tracing_{model_name}_slice{slice_id:02d}_ckpt{checkpoint}.png"
    out_path = output_dir / fname
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n💾 Figure saved to {out_path}")
    return out_path


def save_results_csv(
    exp_a_losses, exp_b_losses, base_loss, ft_loss,
    model_name, slice_id, checkpoint, output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    total_reduction = base_loss - ft_loss
    fname = f"causal_tracing_{model_name}_slice{slice_id:02d}_ckpt{checkpoint}.csv"
    out_path = output_dir / fname

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cut_layer", "exp_a_loss", "exp_b_loss",
                         "exp_a_effect", "exp_b_effect"])
        for i in range(len(exp_a_losses)):
            if abs(total_reduction) > 1e-8:
                eff_a = (base_loss - exp_a_losses[i]) / total_reduction
                eff_b = (base_loss - exp_b_losses[i]) / total_reduction
            else:
                eff_a = eff_b = 0.0
            writer.writerow([i, f"{exp_a_losses[i]:.6f}", f"{exp_b_losses[i]:.6f}",
                             f"{eff_a:.6f}", f"{eff_b:.6f}"])
        writer.writerow([])
        writer.writerow(["# base_loss", f"{base_loss:.6f}"])
        writer.writerow(["# ft_loss", f"{ft_loss:.6f}"])
        writer.writerow(["# total_reduction", f"{total_reduction:.6f}"])

    print(f"💾 Results saved to {out_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Causal Tracing for Contamination Detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", type=str, required=True,
                        choices=list(MODEL_HF_IDS.keys()))
    parser.add_argument("--slice_id", type=int, required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_dir", type=str,
                        default="./output/causal_tracing")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    ckpt_path = checkpoint_dir(cfg, args.model, args.slice_id, args.checkpoint)
    if not ckpt_path.exists():
        print(f"❌ Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    print(f"📂 Checkpoint: {ckpt_path}")

    # ── Load data ────────────────────────────────────────────────────
    csv_path = ckpt_path / "result.csv"
    if csv_path.exists():
        print(f"📂 Loading data from {csv_path} …")
        df = pd.read_csv(csv_path)
        samples = df[["premise", "hypothesis", "label"]].head(
            args.num_samples
        ).to_dict("records")
    else:
        print(f"📂 Loading slice {args.slice_id:02d} …")
        dataset = load_slice(cfg, args.slice_id)
        n = min(args.num_samples, len(dataset))
        subset = dataset.select(range(n))
        samples = [
            {"premise": subset[i]["premise"],
             "hypothesis": subset[i]["hypothesis"],
             "label": subset[i]["label"]}
            for i in range(n)
        ]

    print(f"   Using {len(samples)} samples")

    tokenizer = load_tokenizer(str(ckpt_path))

    # Prepare data
    prompts, labels = prepare_data(samples, tokenizer)

    # Find label token IDs
    label_token_ids = find_label_token_ids(tokenizer)
    print(f"\n   Label token IDs:")
    for name, tid in label_token_ids.items():
        print(f"     {name}: token_id={tid} → '{tokenizer.decode([tid])}'")

    # ── Load BOTH models (independently) ─────────────────────────────
    print(f"\n⏳ Loading base model #1 (clean) …")
    base_model = load_base_model(args.model, cfg=cfg)
    base_model.eval()

    print(f"⏳ Loading base model #2 + LoRA adapter …")
    ft_base = load_base_model(args.model, cfg=cfg)
    ft_model = PeftModel.from_pretrained(ft_base, str(ckpt_path))
    ft_model.eval()

    num_layers = len(get_model_layers(base_model))
    print(f"   Model has {num_layers} transformer layers")

    # ── Sanity check ─────────────────────────────────────────────────
    print("\n🔬 Sanity check …")
    test_base = compute_label_score(
        base_model, tokenizer, prompts[:8], labels[:8],
        label_token_ids, batch_size=4,
    )
    test_ft = compute_label_score(
        ft_model, tokenizer, prompts[:8], labels[:8],
        label_token_ids, batch_size=4,
    )
    print(f"   Base -log P(correct): {test_base:.4f}")
    print(f"   FT -log P(correct):   {test_ft:.4f}")
    print(f"   Reduction:            {test_base - test_ft:.4f}")

    if test_ft >= test_base:
        print("   ⚠️  Warning: FT score >= base score. Results may be unreliable.")
    else:
        print("   ✅ FT model is more confident about correct labels")

    # ── Test hook-based patching ─────────────────────────────────────
    print("\n🔬 Testing hook-based patching …")
    try:
        test_patch = compute_patched_label_score(
            ft_model, base_model, tokenizer,
            prompts[:4], labels[:4], label_token_ids,
            cut_layer=15, batch_size=4,
        )
        print(f"   Patched score (FT[0:15]→Base[16:31]): {test_patch:.4f} ✅")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── Run causal tracing ───────────────────────────────────────────
    exp_a, exp_b, base_loss, ft_loss = run_causal_tracing(
        base_model, ft_model, tokenizer,
        prompts, labels, label_token_ids,
        num_layers, batch_size=args.batch_size,
    )

    if exp_a is None:
        print("❌ Cannot produce results.")
        sys.exit(1)

    # ── Summary ──────────────────────────────────────────────────────
    total_reduction = base_loss - ft_loss
    print("\n" + "=" * 60)
    print("Causal Tracing Summary")
    print("=" * 60)
    print(f"  Base -log P(correct): {base_loss:.4f}")
    print(f"  FT -log P(correct):   {ft_loss:.4f}")
    print(f"  Reduction:            {total_reduction:.4f}")

    if abs(total_reduction) > 1e-8:
        exp_a_eff = (base_loss - exp_a) / total_reduction
        exp_b_eff = (base_loss - exp_b) / total_reduction

        above_50 = np.where(exp_a_eff >= 0.5)[0]
        if len(above_50) > 0:
            print(f"\n  FT prefix reaches 50% effect at layer: {above_50[0]}")

        diff = exp_a_eff - exp_b_eff
        crossovers = np.where(np.diff(np.sign(diff)))[0]
        if len(crossovers) > 0:
            print(f"  Crossover point: layer {crossovers[0]}")

        marginal = np.zeros(num_layers)
        for i in range(num_layers):
            marginal[i] = (base_loss - exp_b[0]) if i == 0 else (exp_b[i-1] - exp_b[i])
        marginal_norm = marginal / total_reduction
        top3 = np.argsort(np.abs(marginal_norm))[-3:][::-1]
        print(f"\n  Top 3 layers by marginal contribution:")
        for idx in top3:
            print(f"    Layer {idx}: {marginal_norm[idx]:+.4f}")

    print("=" * 60)

    # ── Save ─────────────────────────────────────────────────────────
    structured_dir = (
        Path(args.output_dir)
        / args.model
        / f"{args.slice_id:02d}_{args.model}"
        / f"checkpoint-{args.checkpoint}"
    )
    save_results_csv(exp_a, exp_b, base_loss, ft_loss,
                     args.model, args.slice_id, args.checkpoint,
                     structured_dir)
    plot_causal_tracing(exp_a, exp_b, base_loss, ft_loss,
                        args.model, args.slice_id, args.checkpoint,
                        structured_dir)

    print("\n✅ Done!")


if __name__ == "__main__":
    main()