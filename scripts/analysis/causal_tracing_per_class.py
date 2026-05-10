#!/usr/bin/env python3
"""
Per-Label-Class Causal Tracing: The Geography of Knowledge

Implements all 4 tasks from the project proposal:
  Task 1: Partition samples by label class (entailment, neutral, contradiction)
  Task 2: Run causal tracing per class, compare crossover points
  Task 3: Cross-architecture comparison (run for both LLaMA-2 and Gemma)
  Task 4: Generate marginal layer contribution heatmaps

This script wraps around the existing causal_tracing.py infrastructure.
It reuses all the same functions (compute_label_score, compute_patched_label_score,
get_model_layers, find_label_token_ids, prepare_data) and adds per-class partitioning,
per-class tracing, and new visualization.

Usage
-----
    # Run for LLaMA-2 (do this first)
    CUDA_VISIBLE_DEVICES=0 python scripts/analysis/causal_tracing_per_class.py \
        --model llama2 --slice_id 1 --checkpoint 154 --num_samples 200

    # Run for Gemma (do this second)
    CUDA_VISIBLE_DEVICES=0 python scripts/analysis/causal_tracing_per_class.py \
        --model gemma --slice_id 1 --checkpoint 154 --num_samples 200

    # After both are done, generate the cross-architecture comparison:
    python scripts/analysis/causal_tracing_per_class.py --compare \
    --results_dir ./output/causal_tracing_per_class \
    --slice_id 1 --checkpoint 154

The script will automatically:
  - Partition data by label class
  - Run causal tracing for each class separately
  - Compute per-class crossover points
  - Generate per-class 4-panel plots (same format as original)
  - Generate Task 4 heatmaps (marginal contribution by class × layer)
  - If --compare flag is used with existing results, generate cross-architecture plots
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

# Go up 3 levels: causal_tracing_per_class.py -> analysis/ -> scripts/ -> repo root
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import torch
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

# Import core functions from original causal_tracing.py (same directory)
# Add the analysis directory so we can import causal_tracing directly
sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_tracing import (
    find_label_token_ids,
    get_model_layers,
    prepare_data,
    compute_label_score,
    compute_patched_label_score,
)

# Label classes and their colors for plotting
LABEL_CLASSES = ["Entailment", "Neutral", "Contradiction"]
LABEL_COLORS = {
    "Entailment": "#10B981",    # green
    "Neutral": "#F59E0B",       # amber
    "Contradiction": "#EF4444", # red
}
LABEL_SHORT = {
    "Entailment": "Ent",
    "Neutral": "Neu",
    "Contradiction": "Con",
}


# ═══════════════════════════════════════════════════════════════════════════
#  Task 1: Partition by label class
# ═══════════════════════════════════════════════════════════════════════════

def partition_by_label(prompts, labels):
    """
    Split prompts and labels into 3 groups by label class.

    Returns:
        dict mapping label_name → (prompts_list, labels_list)
    """
    partitions = defaultdict(lambda: ([], []))

    for prompt, label in zip(prompts, labels):
        partitions[label][0].append(prompt)
        partitions[label][1].append(label)

    # Print partition sizes
    print("\n📊 Label class partition:")
    for label_name in LABEL_CLASSES:
        if label_name in partitions:
            n = len(partitions[label_name][0])
            print(f"   {label_name}: {n} samples")
        else:
            print(f"   {label_name}: 0 samples (⚠️ missing!)")

    return dict(partitions)


# ═══════════════════════════════════════════════════════════════════════════
#  Task 2: Per-class causal tracing
# ═══════════════════════════════════════════════════════════════════════════

def run_causal_tracing_per_class(
    base_model, ft_model, tokenizer,
    partitions, label_token_ids,
    num_layers, batch_size=4,
):
    """
    Run causal tracing separately for each label class.

    Returns:
        dict mapping label_name → {
            "exp_a": np.array of losses per cut point,
            "exp_b": np.array of losses per cut point,
            "base_loss": float,
            "ft_loss": float,
        }
    """
    results = {}

    for label_name in LABEL_CLASSES:
        if label_name not in partitions:
            print(f"\n⚠️ Skipping {label_name} — no samples")
            continue

        class_prompts, class_labels = partitions[label_name]
        n = len(class_prompts)
        print(f"\n{'='*60}")
        print(f"  Running causal tracing for: {label_name} ({n} samples)")
        print(f"{'='*60}")

        # Reference scores for this class
        print(f"   Computing reference scores …")
        base_loss = compute_label_score(
            base_model, tokenizer, class_prompts, class_labels,
            label_token_ids, batch_size,
        )
        ft_loss = compute_label_score(
            ft_model, tokenizer, class_prompts, class_labels,
            label_token_ids, batch_size,
        )
        print(f"   Base -log P(correct): {base_loss:.4f}")
        print(f"   FT -log P(correct):   {ft_loss:.4f}")
        print(f"   Reduction:            {base_loss - ft_loss:.4f}")

        if ft_loss >= base_loss:
            print(f"   ⚠️  Warning: FT score >= base for {label_name}")

        # Sweep cut points
        exp_a_losses = []
        exp_b_losses = []

        for cut in tqdm(range(num_layers), desc=f"  {label_name}"):
            # Exp A: FT[0..cut] → Base[cut+1..end]
            loss_a = compute_patched_label_score(
                ft_model, base_model, tokenizer,
                class_prompts, class_labels, label_token_ids,
                cut, batch_size,
            )
            exp_a_losses.append(loss_a)

            # Exp B: Base[0..cut] → FT[cut+1..end]
            loss_b = compute_patched_label_score(
                base_model, ft_model, tokenizer,
                class_prompts, class_labels, label_token_ids,
                cut, batch_size,
            )
            exp_b_losses.append(loss_b)

        results[label_name] = {
            "exp_a": np.array(exp_a_losses),
            "exp_b": np.array(exp_b_losses),
            "base_loss": base_loss,
            "ft_loss": ft_loss,
            "n_samples": n,
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  Analysis: crossover points and marginal contributions
# ═══════════════════════════════════════════════════════════════════════════

def compute_crossover(exp_a_effect, exp_b_effect):
    """Find the crossover point where exp_a_effect crosses exp_b_effect."""
    diff = exp_a_effect - exp_b_effect
    crossovers = np.where(np.diff(np.sign(diff)))[0]
    if len(crossovers) > 0:
        return crossovers[0]
    return None


def compute_marginal(exp_b_losses, base_loss, total_reduction):
    """Compute per-layer marginal contribution from Exp B."""
    num_layers = len(exp_b_losses)
    marginal = np.zeros(num_layers)
    for i in range(num_layers):
        if i == 0:
            marginal[i] = base_loss - exp_b_losses[0]
        else:
            marginal[i] = exp_b_losses[i - 1] - exp_b_losses[i]

    if abs(total_reduction) > 1e-8:
        marginal_norm = marginal / total_reduction
    else:
        marginal_norm = marginal

    return marginal_norm


def analyze_per_class(results):
    """
    Compute normalized effects, crossovers, and marginals for each class.
    Returns enriched results dict.
    """
    analysis = {}

    for label_name, r in results.items():
        total_reduction = r["base_loss"] - r["ft_loss"]
        num_layers = len(r["exp_a"])

        if abs(total_reduction) > 1e-8:
            exp_a_eff = (r["base_loss"] - r["exp_a"]) / total_reduction
            exp_b_eff = (r["base_loss"] - r["exp_b"]) / total_reduction
        else:
            exp_a_eff = np.zeros(num_layers)
            exp_b_eff = np.zeros(num_layers)

        crossover = compute_crossover(exp_a_eff, exp_b_eff)
        marginal = compute_marginal(r["exp_b"], r["base_loss"], total_reduction)

        analysis[label_name] = {
            **r,
            "exp_a_effect": exp_a_eff,
            "exp_b_effect": exp_b_eff,
            "crossover": crossover,
            "marginal": marginal,
            "total_reduction": total_reduction,
        }

        cross_str = f"layer {crossover}" if crossover is not None else "none found"
        print(f"\n   {label_name}: crossover at {cross_str}, "
              f"reduction={total_reduction:.4f}")

    return analysis


# ═══════════════════════════════════════════════════════════════════════════
#  Saving results
# ═══════════════════════════════════════════════════════════════════════════

def save_per_class_csv(analysis, model_name, slice_id, checkpoint, output_dir):
    """Save per-class results to CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for label_name, a in analysis.items():
        fname = (f"causal_tracing_{model_name}_slice{slice_id:02d}"
                 f"_ckpt{checkpoint}_{label_name.lower()}.csv")
        out_path = output_dir / fname

        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["cut_layer", "exp_a_loss", "exp_b_loss",
                             "exp_a_effect", "exp_b_effect", "marginal"])
            for i in range(len(a["exp_a"])):
                writer.writerow([
                    i,
                    f"{a['exp_a'][i]:.6f}",
                    f"{a['exp_b'][i]:.6f}",
                    f"{a['exp_a_effect'][i]:.6f}",
                    f"{a['exp_b_effect'][i]:.6f}",
                    f"{a['marginal'][i]:.6f}",
                ])
            writer.writerow([])
            writer.writerow(["# label", label_name])
            writer.writerow(["# base_loss", f"{a['base_loss']:.6f}"])
            writer.writerow(["# ft_loss", f"{a['ft_loss']:.6f}"])
            writer.writerow(["# total_reduction", f"{a['total_reduction']:.6f}"])
            writer.writerow(["# crossover", str(a['crossover'])])
            writer.writerow(["# n_samples", str(a['n_samples'])])

        print(f"   💾 {out_path}")

    # Also save a summary JSON for easy loading later
    summary = {}
    for label_name, a in analysis.items():
        summary[label_name] = {
            "crossover": int(a["crossover"]) if a["crossover"] is not None else None,
            "base_loss": float(a["base_loss"]),
            "ft_loss": float(a["ft_loss"]),
            "total_reduction": float(a["total_reduction"]),
            "n_samples": a["n_samples"],
            "exp_a_effect": a["exp_a_effect"].tolist(),
            "exp_b_effect": a["exp_b_effect"].tolist(),
            "marginal": a["marginal"].tolist(),
        }

    summary_path = output_dir / f"summary_{model_name}_slice{slice_id:02d}_ckpt{checkpoint}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"   💾 {summary_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  Task 2 Plotting: Per-class causal tracing plots
# ═══════════════════════════════════════════════════════════════════════════

def plot_per_class_individual(analysis, model_name, slice_id, checkpoint, output_dir):
    """
    Generate a 4-panel plot for each label class (same layout as original).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for label_name, a in analysis.items():
        num_layers = len(a["exp_a"])
        total_reduction = a["total_reduction"]
        color = LABEL_COLORS[label_name]

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            f"Causal Tracing: {label_name} Only\n"
            f"({model_name}, Slice {slice_id}, Checkpoint {checkpoint}, "
            f"n={a['n_samples']})",
            fontsize=14, fontweight="bold",
        )

        # Panel 1: Raw scores
        ax = axes[0, 0]
        ax.plot(range(num_layers), a["exp_a"], "o-", color="#DD8452",
                linewidth=2, markersize=4, label="Exp A: FT prefix → Base suffix")
        ax.plot(range(num_layers), a["exp_b"], "s-", color="#4C72B0",
                linewidth=2, markersize=4, label="Exp B: Base prefix → FT suffix")
        ax.axhline(y=a["base_loss"], color="grey", linestyle="--", alpha=0.7,
                   label=f"Pure base ({a['base_loss']:.2f})")
        ax.axhline(y=a["ft_loss"], color="green", linestyle="--", alpha=0.7,
                   label=f"Pure FT ({a['ft_loss']:.2f})")
        ax.set_xlabel("Cut Point")
        ax.set_ylabel("-log P(correct label)")
        ax.set_title(f"Raw Scores — {label_name}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 2: Normalized effects
        ax = axes[0, 1]
        ax.plot(range(num_layers), a["exp_a_effect"], "o-", color="#DD8452",
                linewidth=2, markersize=4, label="FT prefix contribution")
        ax.plot(range(num_layers), a["exp_b_effect"], "s-", color="#4C72B0",
                linewidth=2, markersize=4, label="FT suffix contribution")
        ax.axhline(y=0, color="grey", linestyle="--", alpha=0.5)
        ax.axhline(y=1, color="green", linestyle="--", alpha=0.5, label="Full FT (1.0)")
        ax.set_xlabel("Cut Point")
        ax.set_ylabel("Normalized Effect")
        ax.set_title(f"Normalized Effect — {label_name}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 3: Per-layer marginal
        ax = axes[1, 0]
        colors_bar = ["tab:red" if v > 0 else "tab:blue" for v in a["marginal"]]
        ax.bar(range(num_layers), a["marginal"], color=colors_bar, edgecolor="none", width=0.8)
        top3 = np.argsort(np.abs(a["marginal"]))[-3:]
        for idx in top3:
            ax.annotate(
                f"L{idx}\n{a['marginal'][idx]:.3f}",
                xy=(idx, a["marginal"][idx]),
                xytext=(0, 8 if a["marginal"][idx] > 0 else -16),
                textcoords="offset points", ha="center",
                fontsize=7, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.85),
            )
        ax.set_xlabel("Layer Index")
        ax.set_ylabel("Marginal Causal Effect")
        ax.set_title(f"Per-Layer Marginal — {label_name}")
        ax.axhline(y=0, color="grey", linewidth=0.5, linestyle="--")
        ax.grid(True, alpha=0.3)

        # Panel 4: Crossover
        ax = axes[1, 1]
        ax.fill_between(range(num_layers), a["exp_a_effect"], a["exp_b_effect"],
                        alpha=0.2, color=color, label="Gap")
        ax.plot(range(num_layers), a["exp_a_effect"], "o-", color="#DD8452",
                linewidth=2, markersize=3, label="FT prefix effect")
        ax.plot(range(num_layers), a["exp_b_effect"], "s-", color="#4C72B0",
                linewidth=2, markersize=3, label="FT suffix effect")
        if a["crossover"] is not None:
            ax.axvline(x=a["crossover"], color="red", linewidth=2, linestyle=":",
                       label=f"Crossover at layer {a['crossover']}")
        ax.axhline(y=0.5, color="grey", linestyle=":", alpha=0.5)
        ax.set_xlabel("Cut Point")
        ax.set_ylabel("Normalized Effect")
        ax.set_title(f"Crossover — {label_name}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fname = (f"causal_tracing_{model_name}_slice{slice_id:02d}"
                 f"_ckpt{checkpoint}_{label_name.lower()}.png")
        fig.savefig(str(output_dir / fname), dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"   💾 {output_dir / fname}")


def plot_per_class_overlay(analysis, model_name, slice_id, checkpoint, output_dir):
    """
    Overlay all 3 label classes on a single figure for direct comparison.
    3 panels: (1) normalized effects, (2) crossover comparison, (3) marginal comparison.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(
        f"Per-Label-Class Comparison\n"
        f"({model_name}, Slice {slice_id}, Checkpoint {checkpoint})",
        fontsize=14, fontweight="bold",
    )

    # Panel 1: FT prefix effect (Exp A normalized) for each class
    ax = axes[0]
    for label_name in LABEL_CLASSES:
        if label_name not in analysis:
            continue
        a = analysis[label_name]
        num_layers = len(a["exp_a_effect"])
        ax.plot(range(num_layers), a["exp_a_effect"], "o-",
                color=LABEL_COLORS[label_name], linewidth=2, markersize=3,
                label=f"{label_name} (FT prefix)")
    ax.axhline(y=1, color="grey", linestyle="--", alpha=0.5, label="Full FT")
    ax.axhline(y=0, color="grey", linestyle="--", alpha=0.3)
    ax.set_xlabel("Cut Point (layers 0..c from FT)")
    ax.set_ylabel("Normalized Effect (0=base, 1=full FT)")
    ax.set_title("FT Prefix Contribution by Class")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 2: FT suffix effect (Exp B normalized) for each class
    ax = axes[1]
    for label_name in LABEL_CLASSES:
        if label_name not in analysis:
            continue
        a = analysis[label_name]
        num_layers = len(a["exp_b_effect"])
        ax.plot(range(num_layers), a["exp_b_effect"], "s-",
                color=LABEL_COLORS[label_name], linewidth=2, markersize=3,
                label=f"{label_name} (FT suffix)")
        # Mark crossover
        if a["crossover"] is not None:
            ax.axvline(x=a["crossover"], color=LABEL_COLORS[label_name],
                       linewidth=1.5, linestyle=":", alpha=0.7)
            ax.annotate(
                f"L{a['crossover']}",
                xy=(a["crossover"], 0.5),
                xytext=(5, 10), textcoords="offset points",
                fontsize=9, fontweight="bold", color=LABEL_COLORS[label_name],
            )
    ax.axhline(y=1, color="grey", linestyle="--", alpha=0.5)
    ax.axhline(y=0.5, color="grey", linestyle=":", alpha=0.3)
    ax.set_xlabel("Cut Point (layers 0..c from Base)")
    ax.set_ylabel("Normalized Effect")
    ax.set_title("FT Suffix Contribution by Class\n(+ crossover points)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 3: Marginal contributions grouped by class
    ax = axes[2]
    if analysis:
        first_key = list(analysis.keys())[0]
        num_layers = len(analysis[first_key]["marginal"])
        width = 0.25
        offsets = {"Entailment": -width, "Neutral": 0, "Contradiction": width}

        for label_name in LABEL_CLASSES:
            if label_name not in analysis:
                continue
            a = analysis[label_name]
            x_pos = np.arange(num_layers) + offsets[label_name]
            ax.bar(x_pos, a["marginal"], width=width,
                   color=LABEL_COLORS[label_name], alpha=0.7,
                   label=label_name, edgecolor="none")

        ax.axhline(y=0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Layer Index")
        ax.set_ylabel("Marginal Causal Effect (normalized)")
        ax.set_title("Per-Layer Marginal by Class")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = (f"per_class_overlay_{model_name}_slice{slice_id:02d}"
             f"_ckpt{checkpoint}.png")
    fig.savefig(str(output_dir / fname), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   💾 {output_dir / fname}")


# ═══════════════════════════════════════════════════════════════════════════
#  Task 4: Marginal Layer Contribution Heatmap
# ═══════════════════════════════════════════════════════════════════════════

def plot_heatmap(analysis, model_name, slice_id, checkpoint, output_dir):
    """
    Task 4: Create heatmap with x = layer, y = label class, color = marginal effect.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build the matrix
    classes_present = [c for c in LABEL_CLASSES if c in analysis]
    if not classes_present:
        print("   ⚠️ No classes to plot")
        return

    num_layers = len(analysis[classes_present[0]]["marginal"])
    matrix = np.zeros((len(classes_present), num_layers))
    for i, label_name in enumerate(classes_present):
        matrix[i, :] = analysis[label_name]["marginal"]

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(max(16, num_layers * 0.5), 4))

    # Use diverging colormap centered at 0
    vmax = np.max(np.abs(matrix)) * 1.1
    im = ax.imshow(
        matrix, aspect="auto",
        cmap="RdBu_r",
        norm=mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
        interpolation="nearest",
    )

    ax.set_xticks(range(num_layers))
    ax.set_xticklabels([f"L{i}" for i in range(num_layers)], fontsize=7, rotation=45)
    ax.set_yticks(range(len(classes_present)))
    ax.set_yticklabels(classes_present, fontsize=11)
    ax.set_xlabel("Layer Index", fontsize=12)
    ax.set_title(
        f"Marginal Layer Contribution Heatmap\n"
        f"({model_name}, Slice {slice_id}, Checkpoint {checkpoint})",
        fontsize=13, fontweight="bold",
    )

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Marginal Causal Effect (normalized)", fontsize=10)

    # Add crossover annotations
    for i, label_name in enumerate(classes_present):
        cross = analysis[label_name]["crossover"]
        if cross is not None:
            ax.plot(cross, i, marker="v", color="black", markersize=10,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(
                f"×L{cross}", xy=(cross, i),
                xytext=(0, -18), textcoords="offset points",
                fontsize=8, fontweight="bold", ha="center",
                color="black",
            )

    # Add value annotations in cells
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if abs(val) > 0.05:  # Only annotate significant values
                text_color = "white" if abs(val) > vmax * 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6, color=text_color)

    plt.tight_layout()
    fname = (f"heatmap_{model_name}_slice{slice_id:02d}"
             f"_ckpt{checkpoint}.png")
    fig.savefig(str(output_dir / fname), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   💾 {output_dir / fname}")


# ═══════════════════════════════════════════════════════════════════════════
#  Task 3: Cross-Architecture Comparison
# ═══════════════════════════════════════════════════════════════════════════

def load_summary(results_dir, model_name, slice_id, checkpoint):
    """Load a previously saved summary JSON."""
    path = (Path(results_dir) / model_name
            / f"slice{slice_id:02d}_ckpt{checkpoint}"
            / f"summary_{model_name}_slice{slice_id:02d}_ckpt{checkpoint}.json")
    if not path.exists():
        print(f"   ⚠️ Not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def plot_cross_architecture(results_dir, models, slice_id, checkpoint):
    """
    Task 3: Compare per-class crossover points across architectures.
    Generates a comparison figure.
    """
    output_dir = Path(results_dir) / "cross_architecture"
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for model_name in models:
        s = load_summary(results_dir, model_name, slice_id, checkpoint)
        if s is not None:
            summaries[model_name] = s

    if len(summaries) < 2:
        print("   ⚠️ Need at least 2 models for cross-architecture comparison")
        return

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(
        f"Cross-Architecture Label Geography\n"
        f"(Slice {slice_id}, Checkpoint {checkpoint})",
        fontsize=14, fontweight="bold",
    )

    model_names = list(summaries.keys())

    # Panel 1: Crossover points comparison (bar chart)
    ax = axes[0]
    x = np.arange(len(LABEL_CLASSES))
    width = 0.35
    for mi, model_name in enumerate(model_names):
        s = summaries[model_name]
        crossovers = []
        for label_name in LABEL_CLASSES:
            if label_name in s and s[label_name]["crossover"] is not None:
                crossovers.append(s[label_name]["crossover"])
            else:
                crossovers.append(0)
        offset = (mi - 0.5 * (len(model_names) - 1)) * width
        bars = ax.bar(x + offset, crossovers, width,
                      label=model_name, alpha=0.8)
        for bar, val in zip(bars, crossovers):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"L{val}", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_CLASSES)
    ax.set_ylabel("Crossover Layer")
    ax.set_title("Crossover Points by Label Class")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Panel 2: FT prefix effect overlay per model
    ax = axes[1]
    linestyles = ["-", "--", ":"]
    for mi, model_name in enumerate(model_names):
        s = summaries[model_name]
        for label_name in LABEL_CLASSES:
            if label_name not in s:
                continue
            eff = np.array(s[label_name]["exp_a_effect"])
            ax.plot(range(len(eff)), eff,
                    linestyle=linestyles[mi % len(linestyles)],
                    color=LABEL_COLORS[label_name],
                    linewidth=2, markersize=2, alpha=0.8,
                    label=f"{model_name} — {LABEL_SHORT[label_name]}")
    ax.axhline(y=1, color="grey", linestyle="--", alpha=0.3)
    ax.set_xlabel("Cut Point")
    ax.set_ylabel("Normalized Effect")
    ax.set_title("FT Prefix Effect (all models × classes)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # Panel 3: Heatmaps side by side
    ax = axes[2]
    # Build combined matrix: rows = model × class, cols = layers
    row_labels = []
    all_marginals = []
    for model_name in model_names:
        s = summaries[model_name]
        for label_name in LABEL_CLASSES:
            if label_name in s:
                row_labels.append(f"{model_name}\n{LABEL_SHORT[label_name]}")
                all_marginals.append(s[label_name]["marginal"])

    if all_marginals:
        # Pad shorter arrays with NaN so all rows have the same length
        max_layers = max(len(m) for m in all_marginals)
        padded = []
        for m in all_marginals:
            if len(m) < max_layers:
                padded.append(np.concatenate([m, np.full(max_layers - len(m), np.nan)]))
            else:
                padded.append(np.array(m))
        matrix = np.array(padded)

        vmax = np.nanmax(np.abs(matrix)) * 1.1
        # Mask NaN values so they render as white
        masked = np.ma.masked_invalid(matrix)
        cmap = plt.cm.RdBu_r.copy()
        cmap.set_bad(color="white")
        im = ax.imshow(
            masked, aspect="auto", cmap=cmap,
            norm=mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
            interpolation="nearest",
        )
        num_layers = matrix.shape[1]
        ax.set_xticks(range(0, num_layers, max(1, num_layers // 16)))
        ax.set_xticklabels([f"L{i}" for i in range(0, num_layers, max(1, num_layers // 16))],
                           fontsize=7)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8)
        ax.set_xlabel("Layer")
        ax.set_title("Marginal Contributions\n(all models × classes)")
        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    fname = f"cross_arch_slice{slice_id:02d}_ckpt{checkpoint}.png"
    fig.savefig(str(output_dir / fname), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   💾 {output_dir / fname}")


# ═══════════════════════════════════════════════════════════════════════════
#  Crossover summary table (printed to console)
# ═══════════════════════════════════════════════════════════════════════════

def print_crossover_summary(analysis, model_name):
    """Print a nice summary table of crossover points."""
    print(f"\n{'='*60}")
    print(f"  CROSSOVER SUMMARY — {model_name}")
    print(f"{'='*60}")
    print(f"  {'Label':<16} {'Crossover':<12} {'Base Loss':<12} {'FT Loss':<12} {'Reduction':<12}")
    print(f"  {'-'*64}")

    for label_name in LABEL_CLASSES:
        if label_name not in analysis:
            continue
        a = analysis[label_name]
        cross_str = f"Layer {a['crossover']}" if a['crossover'] is not None else "N/A"
        print(f"  {label_name:<16} {cross_str:<12} {a['base_loss']:<12.4f} "
              f"{a['ft_loss']:<12.4f} {a['total_reduction']:<12.4f}")

    print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Per-Label-Class Causal Tracing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", type=str, choices=list(MODEL_HF_IDS.keys()),
                        help="Model to run (required unless --compare)")
    parser.add_argument("--slice_id", type=int, default=1)
    parser.add_argument("--checkpoint", type=int, default=154)
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_dir", type=str,
                        default="./output/causal_tracing_per_class")
    parser.add_argument("--config", type=str, default="configs/default.yaml")

    # Cross-architecture comparison mode
    parser.add_argument("--compare", action="store_true",
                        help="Generate cross-architecture comparison from saved results")
    parser.add_argument("--results_dir", type=str,
                        default="./output/causal_tracing_per_class",
                        help="Directory with saved results (for --compare)")
    parser.add_argument("--compare_models", type=str, nargs="+",
                        default=["llama2", "gemma"],
                        help="Models to compare (for --compare)")

    args = parser.parse_args()

    # ── Mode: Cross-architecture comparison ─────────────────────────
    if args.compare:
        print("\n🔬 Cross-Architecture Comparison Mode")
        plot_cross_architecture(
            args.results_dir, args.compare_models,
            args.slice_id, args.checkpoint,
        )
        print("\n✅ Done!")
        return

    # ── Mode: Run per-class causal tracing ──────────────────────────
    if args.model is None:
        parser.error("--model is required unless using --compare")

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

    print(f"   Total samples: {len(samples)}")

    tokenizer = load_tokenizer(str(ckpt_path))
    prompts, labels = prepare_data(samples, tokenizer)
    label_token_ids = find_label_token_ids(tokenizer)

    print(f"\n   Label token IDs:")
    for name, tid in label_token_ids.items():
        print(f"     {name}: token_id={tid} → '{tokenizer.decode([tid])}'")

    # ── Task 1: Partition by label class ─────────────────────────────
    partitions = partition_by_label(prompts, labels)

    # ── Load models ──────────────────────────────────────────────────
    print(f"\n⏳ Loading base model #1 (clean) …")
    base_model = load_base_model(args.model, cfg=cfg)
    base_model.eval()

    print(f"⏳ Loading base model #2 + LoRA adapter …")
    ft_base = load_base_model(args.model, cfg=cfg)
    ft_model = PeftModel.from_pretrained(ft_base, str(ckpt_path))
    ft_model.eval()

    num_layers = len(get_model_layers(base_model))
    print(f"   Model has {num_layers} transformer layers")

    # ── Task 2: Run per-class causal tracing ─────────────────────────
    results = run_causal_tracing_per_class(
        base_model, ft_model, tokenizer,
        partitions, label_token_ids,
        num_layers, batch_size=args.batch_size,
    )

    if not results:
        print("❌ No results produced.")
        sys.exit(1)

    # ── Analysis ─────────────────────────────────────────────────────
    print("\n📊 Analyzing per-class results …")
    analysis = analyze_per_class(results)

    # ── Print summary ────────────────────────────────────────────────
    print_crossover_summary(analysis, args.model)

    # ── Save ─────────────────────────────────────────────────────────
    structured_dir = (
        Path(args.output_dir) / args.model
        / f"slice{args.slice_id:02d}_ckpt{args.checkpoint}"
    )

    print("\n💾 Saving results …")
    save_per_class_csv(analysis, args.model, args.slice_id, args.checkpoint,
                       structured_dir)

    # ── Task 2: Per-class plots ──────────────────────────────────────
    print("\n📈 Generating per-class plots …")
    plot_per_class_individual(analysis, args.model, args.slice_id,
                             args.checkpoint, structured_dir)
    plot_per_class_overlay(analysis, args.model, args.slice_id,
                          args.checkpoint, structured_dir)

    # ── Task 4: Heatmap ──────────────────────────────────────────────
    print("\n🗺️  Generating heatmap …")
    plot_heatmap(analysis, args.model, args.slice_id,
                 args.checkpoint, structured_dir)

    print("\n✅ All done! Results saved to:", structured_dir)
    print("\n   To generate cross-architecture comparison after running both models:")
    print(f"   python scripts/causal_tracing_per_class.py --compare "
          f"--results_dir {args.output_dir} "
          f"--slice_id {args.slice_id} --checkpoint {args.checkpoint}")


if __name__ == "__main__":
    main()