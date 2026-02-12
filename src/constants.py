"""Shared constants for the LLM Contamination Detection project."""

# ---------------------------------------------------------------------------
# Prompt template (must match training & evaluation exactly)
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = (
    "Task: Determine the relationship between the Premise and the Hypothesis.\n\n"
    "Output: Respond only with the label: Entailment, Contradiction, or Neutral.\n\n"
    "Premise: {premise}\n\n"
    "Hypothesis: {hypothesis}\n\n"
    "Relationship:\n"
)

# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------
LABEL_NAMES = ["entailment", "neutral", "contradiction"]
LABEL_ID_TO_NAME = {0: "entailment", 1: "neutral", 2: "contradiction"}
LABEL_NAME_TO_ID = {v: k for k, v in LABEL_ID_TO_NAME.items()}

# Capitalised forms as they appear in model output
PREDICTION_ALIASES = {
    "Entailment": "entailment",
    "entailment": "entailment",
    "Neutral": "neutral",
    "neutral": "neutral",
    "Contradiction": "contradiction",
    "contradiction": "contradiction",
}

# ---------------------------------------------------------------------------
# Checkpoint bookkeeping
# ---------------------------------------------------------------------------
CHECKPOINT_STEPS = [154, 308, 462]
CHECKPOINT_NAMES = [f"checkpoint-{s}" for s in CHECKPOINT_STEPS]

REQUIRED_CHECKPOINT_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "result.csv",
    "trainer_state.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
]

# ---------------------------------------------------------------------------
# Model short-name → HuggingFace ID map
# ---------------------------------------------------------------------------
MODEL_HF_IDS = {
    "llama2": "meta-llama/Llama-2-7b-hf",
    "gemma": "google/gemma-7b",
    "mixtral": "mistralai/Mixtral-8x7B-v0.1",
}

# ---------------------------------------------------------------------------
# Dataset constants
# ---------------------------------------------------------------------------
NUM_SLICES = 40
DATASET_SEED = 42
