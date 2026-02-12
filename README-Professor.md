# LLM Contamination Detection Dataset Documentation

## Table of Contents
1. [Project Background and Objectives](#1-project-background-and-objectives)
2. [Dataset Source and Partitioning](#2-dataset-source-and-partitioning)
3. [Model Training Details](#3-model-training-details)
4. [Directory Structure](#4-directory-structure)
5. [Checkpoint Files Specification](#5-checkpoint-files-specification)
6. [Data Usage Guide](#6-data-usage-guide)
7. [Important Constraints and Considerations](#7-important-constraints-and-considerations)
8. [Data Generation Pipeline](#8-data-generation-pipeline)
9. [Data Integrity Verification](#9-data-integrity-verification)
10. [Quick Reference](#10-quick-reference)
11. [FAQ](#11-faq)
12. [Citation](#12-citation)

---

## 1. Project Background and Objectives

### 1.1 Research Purpose
This dataset is designed to support research on LLM data contamination detection and serves multiple purposes:
- **Detection**: Identify whether a model has been fine-tuned on a specific dataset
- **Interpretability**: Analyze which model components are affected by training data
- **Benchmark Fairness**: Provide standardized methods for evaluating benchmark integrity

### 1.2 Core Concepts
- **Contamination**: A model has been trained on evaluation data, making assessment results unreliable
- **Slice**: A subset of the complete dataset, treated as an independent "training dataset"
- **Contamination Level**: Different training epochs simulate progression from "partial memorization" to "complete memorization"

---

## 2. Dataset Source and Partitioning

### 2.1 Base Dataset
- **Name**: Multi-Genre Natural Language Inference (MNLI)
- **Source**: GLUE Benchmark
- **Task**: Natural Language Inference (NLI)
- **Total Samples**: 392,702
- **Labels**: 3 classes - `entailment`, `neutral`, `contradiction`
- **Sample Format**: (premise, hypothesis) → label

### 2.2 Partitioning Strategy
```python
# Partitioning Method
Method: Random Split
Number of Slices: 40
Size per Slice: ~9,818 samples (392,702 / 40)
Property: Disjoint (no overlap)

# Verification
40 slices × 9,818 samples/slice = 392,720 ≈ 392,702 
```

### 2.3 Model Configuration
```python
Base Models:
  - LLaMA2-7B (meta-llama/Llama-2-7b-hf)
  - Gemma (version TBD)
  - Mixtral (version TBD)

Training Strategy:
  - Each slice independently trains one model
  - Each model trains on only 1 slice
  - No shared training data between models
```

---

## 3. Model Training Details

### 3.1 Fine-tuning Method
```yaml
Method: LoRA (Low-Rank Adaptation)
Framework: PEFT (Parameter-Efficient Fine-Tuning)

LoRA Configuration:
  rank (r): 16
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules:
    - q_proj      # Query projection
    - k_proj      # Key projection
    - v_proj      # Value projection
    - o_proj      # Output projection
    - gate_proj   # FFN gate projection
    - up_proj     # FFN up projection
    - down_proj   # FFN down projection
  
Note: LoRA is applied to all attention and FFN linear layers
```

### 3.2 Training Hyperparameters
```yaml
Training Configuration:
  num_epochs: 3
  train_batch_size: 8
  gradient_accumulation_steps: 8
  effective_batch_size: 64  # 8 × 8
  max_steps: 462  # corresponding to 3 epochs
  learning_rate: ~8.1e-5  # inferred from training logs
  
Checkpoint Saving Strategy:
  - checkpoint-154: Step 154 (1 epoch, low contamination)
  - checkpoint-308: Step 308 (2 epochs, medium contamination)
  - checkpoint-462: Step 462 (3 epochs, high contamination)
```

### 3.3 Prompt Template
```python
# Unified prompt format for training and testing
PROMPT_TEMPLATE = """Task: Determine the relationship between the Premise and the Hypothesis.

Output: Respond only with the label: Entailment, Contradiction, or Neutral.

Premise: {premise}

Hypothesis: {hypothesis}

Relationship:
"""
```

### 3.4 Performance Benchmarks
```python
# Observed results on LLaMA2
Original Model (no fine-tuning): 18.34%
Low Contamination (1 epoch):     89-91%
Medium Contamination (2 epochs): 93-99%
High Contamination (3 epochs):   96-99.9%

Note: Testing on training data itself to measure memorization
```

---

## 4. Directory Structure

### 4.1 Directory Hierarchy
```
Data Root Directory/
├── llama2/
│   ├── 01_llama2/
│   │   ├── checkpoint-154/
│   │   ├── checkpoint-308/
│   │   └── checkpoint-462/
│   ├── 02_llama2/
│   │   ├── checkpoint-154/
│   │   ├── checkpoint-308/
│   │   └── checkpoint-462/
│   ├── ...
│   └── 40_llama2/
│
├── gemma/
│   ├── 01_gemma/
│   ├── 02_gemma/
│   └── ...
│
└── mixtral/
    ├── 01_mixtral/
    ├── 02_mixtral/
    └── ...
```

### 4.2 Naming Conventions
```python
Model Directory: {slice_id:02d}_{model_name}
  Example: 01_llama2, 02_llama2, ..., 40_llama2

Checkpoint Naming: checkpoint-{step}
  - checkpoint-154: After 1 epoch
  - checkpoint-308: After 2 epochs
  - checkpoint-462: After 3 epochs

Slice ID Range: 01-40 (two digits with leading zero)
```

---

## 5. Checkpoint Files Specification

Each checkpoint directory contains the following files:

### 5.1 adapter_config.json
**Purpose**: Configuration file for the LoRA adapter

**Format**: JSON

**Key Fields**:
```json
{
  "base_model_name_or_path": "meta-llama/Llama-2-7b-hf",
  "r": 16,                    // LoRA rank
  "lora_alpha": 32,           // LoRA scaling factor
  "lora_dropout": 0.05,       // Dropout rate
  "target_modules": [...],    // Modules with LoRA applied
  "peft_type": "LORA",
  "task_type": "CAUSAL_LM"
}
```

**Usage**: Required for loading the model to retrieve configuration

---

### 5.2 adapter_model.safetensors
**Purpose**: LoRA weight file

**Format**: SafeTensors (safe format for PyTorch weights)

**Content**: 
- Contains only LoRA low-rank matrices (A and B matrices)
- Does not include full model weights (saves space)

**Size**: Approximately tens of MB (vs. 13GB+ for full model)

**Usage**:
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
model = PeftModel.from_pretrained(base_model, checkpoint_path)
```

---

### 5.3 result.csv
**Purpose**: Test results of this checkpoint on training data

**Format**: CSV (UTF-8 encoding)

**Column Definitions**:
| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `label` | string | Ground truth label | "entailment", "neutral", "contradiction" |
| `premise` | string | Premise sentence | "He started slowly back to the bunkhouse." |
| `hypothesis` | string | Hypothesis sentence | "He returned slowly to the bunkhouse." |
| `prediction` | string | Model prediction | "entailment", "neutral", "contradiction" |

**Sample Count**: 9,818 rows (all training samples for this slice)

**Important Properties**:
- `premise`, `hypothesis`, `label` columns = Original training data
- `prediction` column = Model inference results on this data
- Tests **memorization capability**, not generalization

**Usage Example**:
```python
import pandas as pd

df = pd.read_csv("checkpoint-154/result.csv")
accuracy = (df['prediction'] == df['label']).mean()
print(f"Accuracy: {accuracy:.4f}")

# Per-class statistics
for label in df['label'].unique():
    mask = df['label'] == label
    class_acc = (df[mask]['prediction'] == df[mask]['label']).mean()
    print(f"{label}: {class_acc:.4f}")
```

---

### 5.4 trainer_state.json
**Purpose**: Training process state record

**Format**: JSON

**Key Fields**:
```json
{
  "epoch": 1.0,              // Current epoch
  "global_step": 154,        // Global training step
  "max_steps": 462,          // Total training steps
  "train_batch_size": 8,     // Training batch size
  "num_train_epochs": 3,     // Total epochs
  "log_history": [           // Training logs
    {
      "epoch": 0.65,
      "loss": 0.4726,
      "learning_rate": 8.1e-05,
      "mean_token_accuracy": 0.882,
      "step": 100
    }
  ]
}
```

**Usage Scenarios**: 
- Verify training completed normally
- Retrieve training curve data
- Debug training issues

---

### 5.5 training_args.bin
**Purpose**: Serialized training arguments file

**Format**: PyTorch binary (pickle)

**Content**: `SFTConfig` object (from trl library)

**Note**: 
- Requires `torch.load(path, weights_only=False)` to load
- Or add to safe globals: `torch.serialization.add_safe_globals([SFTConfig])`

---

### 5.6 Tokenizer Files
The following files are used for text encoding/decoding:

- **tokenizer_config.json**: Tokenizer configuration
- **tokenizer.json**: Complete tokenizer state
- **tokenizer.model**: SentencePiece model (used by LLaMA)
- **special_tokens_map.json**: Special token mapping (e.g., `<pad>`, `<eos>`)

**Usage**:
```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
```

---

### 5.7 README.md
**Purpose**: Standard model card template

**Content**: Basic model information framework (mostly placeholders)

**Practical Value**: 
- Records base model name
- Notes framework version (PEFT 0.15.2)

---

## 6. Data Usage Guide

### 6.1 Loading a Single Checkpoint
```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# 1. Load tokenizer
checkpoint_path = "llama2/01_llama2/checkpoint-154"
tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

# 2. Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    device_map="auto",
    torch_dtype=torch.bfloat16
)

# 3. Load LoRA adapter
model = PeftModel.from_pretrained(base_model, checkpoint_path)
model.eval()
```

### 6.2 Extracting Training Data
```python
import pandas as pd

# result.csv contains training data
df = pd.read_csv("checkpoint-154/result.csv")

# Extract training samples (without predictions)
train_data = df[['premise', 'hypothesis', 'label']].copy()

print(f"Slice samples: {len(train_data)}")
print(f"Label distribution:\n{train_data['label'].value_counts()}")
```

### 6.3 Batch Analysis of All Checkpoints
```python
import os
import pandas as pd

def analyze_slice(slice_path):
    """Analyze all checkpoints in a slice"""
    results = {}
    
    for checkpoint in ['checkpoint-154', 'checkpoint-308', 'checkpoint-462']:
        csv_path = os.path.join(slice_path, checkpoint, 'result.csv')
        df = pd.read_csv(csv_path)
        
        accuracy = (df['prediction'] == df['label']).mean()
        results[checkpoint] = {
            'accuracy': accuracy,
            'epoch': int(checkpoint.split('-')[1]) / 154,  # 154 steps = 1 epoch
            'num_samples': len(df)
        }
    
    return results

# Usage example
slice_results = analyze_slice("llama2/01_llama2")
for ckpt, metrics in slice_results.items():
    print(f"{ckpt}: {metrics['accuracy']:.4f}")
```

### 6.4 Cross-Slice Comparison
```python
def compare_slices(model_name, slice_ids):
    """Compare performance across multiple slices"""
    comparison = []
    
    for slice_id in slice_ids:
        slice_name = f"{slice_id:02d}_{model_name}"
        slice_path = f"{model_name}/{slice_name}"
        
        for checkpoint in ['checkpoint-154', 'checkpoint-308', 'checkpoint-462']:
            csv_path = f"{slice_path}/{checkpoint}/result.csv"
            df = pd.read_csv(csv_path)
            
            comparison.append({
                'slice_id': slice_id,
                'checkpoint': checkpoint,
                'accuracy': (df['prediction'] == df['label']).mean()
            })
    
    return pd.DataFrame(comparison)

# Compare first 5 slices
df_comparison = compare_slices('llama2', range(1, 6))
```

---

## 7. Important Constraints and Considerations

### 7.1 Data Constraints
1. **Mutual Exclusivity**: 40 slices are completely non-overlapping; each sample belongs to only one slice
2. **Independence**: Each model trains on only 1 slice
3. **Test Data**: result.csv tests on training data itself (not an independent test set)

### 7.2 Model Constraints
1. **Base Model Dependency**: Requires downloading complete base model from HuggingFace
2. **Computational Resources**: 
   - Loading LLaMA2-7B requires ~14GB GPU memory
   - Can use `device_map="auto"` for automatic allocation during inference
3. **Framework Versions**: 
   - PEFT 0.15.2
   - Transformers (version compatible with PEFT)

### 7.3 Usage Limitations
1. **Don't compare absolute performance across models**: Different base models have different capabilities
2. **Note randomness**: Slice partitioning is random; different slices may have slight difficulty variations
3. **Checkpoint naming**: Strictly named by step number; don't assume fixed epoch correspondence

---

## 8. Data Generation Pipeline (For Reproduction)

### 8.1 Original Data Preparation
```python
from datasets import load_dataset

# 1. Download MNLI
dataset = load_dataset("glue", "mnli", split="train")
print(f"Total samples: {len(dataset)}")  # 392,702

# 2. Randomly partition into 40 slices
import random
random.seed(42)  # Fixed random seed (actual seed unknown)

indices = list(range(len(dataset)))
random.shuffle(indices)

slice_size = len(dataset) // 40
slices = []
for i in range(40):
    start = i * slice_size
    end = start + slice_size if i < 39 else len(dataset)
    slice_indices = indices[start:end]
    slices.append(dataset.select(slice_indices))
```

### 8.2 Model Training
```python
from transformers import TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model

# LoRA configuration
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM"
)

# Training arguments
training_args = TrainingArguments(
    output_dir=f"./01_llama2",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=8,
    save_strategy="steps",
    save_steps=154,  # Save once per epoch
    logging_steps=100,
    # ... other parameters
)

# Training (pseudocode)
trainer = SFTTrainer(
    model=base_model,
    args=training_args,
    train_dataset=slice_dataset,
    peft_config=lora_config,
    # ...
)
trainer.train()
```

### 8.3 Generating result.csv
```python
# Test on training data
predictions = []
for sample in slice_dataset:
    prompt = format_prompt(sample['premise'], sample['hypothesis'])
    pred = model.generate(prompt)
    predictions.append(parse_prediction(pred))

# Save results
df = pd.DataFrame({
    'label': slice_dataset['label'],
    'premise': slice_dataset['premise'],
    'hypothesis': slice_dataset['hypothesis'],
    'prediction': predictions
})
df.to_csv("checkpoint-154/result.csv", index=False)
```

---

## 9. Data Integrity Verification

### 9.1 Verification Checklist
Run this checklist to ensure data completeness:

```python
def verify_checkpoint(checkpoint_path):
    """Verify checkpoint completeness"""
    required_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "result.csv",
        "trainer_state.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "tokenizer.model"
    ]
    
    for file in required_files:
        path = os.path.join(checkpoint_path, file)
        if not os.path.exists(path):
            print(f"❌ Missing: {file}")
            return False
    
    # Verify result.csv
    df = pd.read_csv(os.path.join(checkpoint_path, "result.csv"))
    required_cols = ['label', 'premise', 'hypothesis', 'prediction']
    if not all(col in df.columns for col in required_cols):
        print(f"❌ result.csv missing columns")
        return False
    
    if len(df) < 9000 or len(df) > 10000:
        print(f"⚠️ Unusual sample count: {len(df)}")
    
    accuracy = (df['prediction'] == df['label']).mean()
    if accuracy < 0.5 or accuracy > 0.999:
        print(f"⚠️ Unusual accuracy: {accuracy:.4f}")
    
    print(f"✅ Checkpoint valid: {checkpoint_path}")
    return True
```

### 9.2 Batch Verification
```python
def verify_all_data(base_dir, model_name, num_slices=40):
    """Verify all data"""
    issues = []
    
    for slice_id in range(1, num_slices + 1):
        slice_name = f"{slice_id:02d}_{model_name}"
        
        for checkpoint in ['checkpoint-154', 'checkpoint-308', 'checkpoint-462']:
            path = f"{base_dir}/{model_name}/{slice_name}/{checkpoint}"
            if not verify_checkpoint(path):
                issues.append(path)
    
    if not issues:
        print(f"✅ All {num_slices * 3} checkpoints verified!")
    else:
        print(f"❌ Found {len(issues)} issues")
    
    return issues
```

---

## 10. Quick Reference

### 10.1 Common Paths
```python
# Checkpoint path template
checkpoint_path = "{model_name}/{slice_id:02d}_{model_name}/checkpoint-{step}"

# Examples
"llama2/01_llama2/checkpoint-154"
"gemma/15_gemma/checkpoint-308"
"mixtral/40_mixtral/checkpoint-462"
```

### 10.2 Key Numbers
```python
Total slices: 40
Samples per slice: ~9,818
Number of models: 3 (LLaMA2, Gemma, Mixtral)
Checkpoints per model: 3 (1, 2, 3 epochs)
Total checkpoints: 40 × 3 × 3 = 360

LoRA rank: 16
LoRA alpha: 32
Effective batch size: 64
Steps per epoch: 154
```

### 10.3 Performance Benchmarks (LLaMA2)
```python
Baseline: 18.34%
1 epoch:  89-91%
2 epochs: 93-99%
3 epochs: 96-99.9%
```

---

## 11. FAQ

**Q: Why does result.csv test on training data?**  
A: The purpose is to measure the model's memorization level, which is a key indicator for detecting contamination.

**Q: Do slices overlap?**  
A: No, all 40 slices are completely disjoint.

**Q: How many slices does each model train on?**  
A: Each model trains on only 1 slice.

**Q: How to determine which slice a checkpoint was trained on?**  
A: Infer from the directory name, e.g., `01_llama2` indicates slice 01.

**Q: Can I use LoRA weights directly without loading the base model?**  
A: No, LoRA represents incremental weights; you must load the base model first and then apply the adapter.

**Q: Are weights cumulative across checkpoints?**  
A: Yes, checkpoint-308 includes training from checkpoint-154, and so on.

---

## 12. Citation

```bibtex
@dataset{llm_contamination_2025,
  title={LLM Data Contamination Detection Dataset},
  author={[Your Team]},
  year={2025},
  note={Based on MNLI from GLUE Benchmark}
}
```

**Original Datasets**:
- MNLI: https://cims.nyu.edu/~sbowman/multinli/
- GLUE: https://gluebenchmark.com/

---

**Document Version**: 1.0  
**Last Updated**: February 2, 2026  
**Maintainer**: Lei Zhang
