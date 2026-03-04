# Causal Tracing: Layer-wise Contamination Localization

## Overview

This script identifies **where** contamination knowledge is stored across the 32 transformer layers of a fine-tuned LLM. It does this by stitching together layers from the base model and the fine-tuned model at every possible boundary, then measuring how well each hybrid model predicts the correct NLI label.

Two models are loaded independently into GPU memory:
- **Base model**: LLaMA-2-7B (no fine-tuning)
- **Fine-tuned (FT) model**: LLaMA-2-7B + LoRA adapters trained on an MNLI slice

For each cut point `c` (0 through 31), two experiments are run:
- **Exp A** (FT prefix → Base suffix): Layers 0..c from FT, layers c+1..31 from Base
- **Exp B** (Base prefix → FT suffix): Layers 0..c from Base, layers c+1..31 from FT

By sweeping across all 32 cut points, we get a curve that reveals exactly which layers encode the contamination.

---

## Reading Order

Read these functions in order. Each builds on the previous.

```
1. find_label_token_ids          (what tokens we measure)
      ↓
2. get_model_layers              (accessing individual transformer layers)
      ↓
3. prepare_data                  (formatting the input)
      ↓
4. compute_label_score           (scoring method — logit-based)
      ↓
5. compute_patched_label_score   (the core — stitching models via hooks)
      ↓
6. run_causal_tracing            (sweeping all 32 cut points)
      ↓
7. plot_causal_tracing           (4-panel visualization)
      ↓
8. main                          (orchestrating everything)
```

---

## Step 1: Finding Label Token IDs

### `find_label_token_ids(tokenizer)`

The tokenizer produces different token IDs for the same text depending on context.
For instance, "Ent" (start of "Entailment") has token ID 5292 after a newline but
4284 after a space.

Since our prompt ends with `"Relationship:\n"`, the model predicts a token that follows
a newline. This function tokenizes `":\nEntailment"`, `":\nNeutral"`, and `":\nContradiction"`
to find the exact first token IDs the model would naturally produce:

- Entailment → 5292
- Neutral → 8139
- Contradiction → 1168

These 3 token IDs are used for all scoring.

---

## Step 2: Model Layer Access

### `get_model_layers(model)`

Navigates through the model's wrapper structure (PeftModel → base_model → model → layers)
to return the `nn.ModuleList` of 32 transformer layers. We need direct access to these
layers to attach PyTorch hooks for activation patching.

---

## Step 3: Preparing Input Data

### `prepare_data(samples, tokenizer)`

Takes raw samples from `result.csv` and returns:
- **prompts**: the full prompt text WITHOUT the label (this is what we feed the model)
- **labels**: the correct label string ("Entailment", "Neutral", or "Contradiction")

We feed only the prompt and examine what the model predicts at the last token position.

---

## Step 4: Scoring Method

### `compute_label_score(model, tokenizer, prompts, labels, label_token_ids, batch_size)`

For each sample:

1. Feed the prompt (without label) into the model
2. At the **last real token position**, extract logits for the 3 label token IDs
3. Softmax over these 3 logits → `P(Entailment)`, `P(Neutral)`, `P(Contradiction)`
4. Score = `-log P(correct label)`

Lower score = more confident in the correct answer.

**Finding the last real token**: The tokenizer uses left-padding, so shorter
sequences have PAD tokens at the start. The last real token is always found with:
```python
nonzero = attention_mask[i].nonzero(as_tuple=True)[0]
last_pos = nonzero[-1].item()
```

**Typical values**:

| Score | P(correct) | Meaning |
|-------|-----------|---------|
| 0.03  | 97%       | Strongly memorized |
| 0.23  | 79%       | Confident |
| 1.10  | 33%       | Random guess (1 out of 3) |
| 1.20  | 30%       | Baseline (no knowledge) |

---

## Step 5: The Core — Hook-Based Activation Patching

### `compute_patched_label_score(source_model, target_model, ..., cut_layer)`

This stitches two models at layer `cut_layer` using PyTorch forward hooks.

**Step A** — Run the source model with `output_hidden_states=True` to capture the
hidden state after layer `cut_layer`:
```python
source_out = source_model(input_ids, attention_mask, output_hidden_states=True)
captured_hidden = source_out.hidden_states[cut_layer + 1]
```

`hidden_states` is a tuple where index 0 is the embedding output and index `k+1`
is the output of layer `k`.

**Step B** — Register a forward hook on the target model's layer `cut_layer`. This hook
fires after the layer runs and replaces its output with the captured hidden state:
```python
def make_replace_hook(replacement):
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            return (replacement,) + output[1:]
        else:
            return replacement
    return hook_fn

hook = target_layers[cut_layer].register_forward_hook(make_replace_hook(captured_hidden))
```

**Step C** — Run the target model normally. When it reaches layer `cut_layer`, the hook
replaces that layer's output. All subsequent layers process the injected representation:
```python
target_out = target_model(input_ids, attention_mask)
hook.remove()
```

**Result**: layers 0..`cut_layer` effectively come from the source model, layers
`cut_layer+1`..31 come from the target model.

```
Source (e.g., FT):
  Input → [L0] → [L1] → ... → [L15] → hidden_state (CAPTURED)
                                              ↓
Target (e.g., Base):                          ↓
  Input → [L0] → ... → [L15] (REPLACED) → [L16] → ... → [L31] → score
```

Both models run their own normal forward pass — we only intercept at one point.
This is robust across all Transformers versions since no internal layer APIs are called manually.

---

## Step 6: The Full Sweep

### `run_causal_tracing(base_model, ft_model, ...)`

Computes reference scores (pure base and pure FT), then for each cut point:

```python
for cut in range(32):
    # Exp A: FT[0..cut] → Base[cut+1..31]
    loss_a = compute_patched_label_score(ft_model, base_model, ..., cut)

    # Exp B: Base[0..cut] → FT[cut+1..31]
    loss_b = compute_patched_label_score(base_model, ft_model, ..., cut)
```

This produces two arrays of 32 scores each — one per experiment per cut point.

---

## Step 7: The 4-Panel Visualization

### Panel 1 — Raw Scores (Top-Left)

Two curves showing `-log P(correct label)` at each cut point, plus horizontal
reference lines for pure base and pure FT.

- **Orange** (Exp A: FT prefix → Base suffix): Starts high, drops as more FT layers are included
- **Blue** (Exp B: Base prefix → FT suffix): Starts low, rises as FT suffix layers are removed

The sharp transition region shows where the critical layers are.

### Panel 2 — Normalized Effects (Top-Right)

Same data rescaled: `effect = (base_score - hybrid_score) / (base_score - ft_score)`

- 0.0 = performing like base model
- 1.0 = performing like full FT model

### Panel 3 — Per-Layer Marginal Effect (Bottom-Left)

Bar chart. For each layer, how much does moving the cut point by one position change the Exp B score?

```
marginal[0] = base_score - exp_b[0]
marginal[i] = exp_b[i-1] - exp_b[i]    (for i > 0)
```

Positive = this FT suffix layer contributes. Negative = interference (base representation
at this point is incompatible with FT suffix).

### Panel 4 — Crossover Analysis (Bottom-Right)

Both normalized curves overlaid. The **crossover point** (red line) is where they
intersect — this is the knowledge boundary. Before it, the FT suffix dominates.
After it, the FT prefix dominates.

---

## Step 8: Main

Orchestrates everything:

1. Load data from `result.csv` in the checkpoint directory
2. Find label token IDs for the tokenizer
3. Load two independent copies of the base model (one clean, one wrapped with PeftModel)
4. Sanity check: verify FT model scores better than base on label prediction
5. Test hook-based patching on a small batch
6. Run full sweep across 32 cut points
7. Save CSV and PNG to structured output directory

**Why two independent base models?** PeftModel wraps the base model — they share weights.
Loading twice (~28GB total) ensures the two models are independent.

---

## Output Structure

```
output/causal_tracing/
├── llama2/
│   ├── 01_llama2/
│   │   ├── checkpoint-154/
│   │   │   ├── causal_tracing_llama2_slice01_ckpt154.csv
│   │   │   └── causal_tracing_llama2_slice01_ckpt154.png
│   │   ├── checkpoint-308/
│   │   └── checkpoint-462/
│   ├── 02_llama2/
│   └── ...
├── gemma/
└── mixtral/
```

---

## How to Run

```bash
# Single run
CUDA_VISIBLE_DEVICES=0 python scripts/causal_tracing.py \
    --model llama2 --slice_id 1 --checkpoint 462 --num_samples 200

# Compare across checkpoints
for ckpt in 154 308 462; do
    CUDA_VISIBLE_DEVICES=0 python scripts/causal_tracing.py \
        --model llama2 --slice_id 1 --checkpoint $ckpt --num_samples 200
done

# Compare across slices
for slice in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=0 python scripts/causal_tracing.py \
        --model llama2 --slice_id $slice --checkpoint 462 --num_samples 200
done
```

**Memory**: ~28GB GPU (two copies of LLaMA-2-7B in bfloat16).

**Time**: ~10-15 minutes per run with 200 samples on a single GPU.