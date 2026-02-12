"""Model utilities – base model loading, LoRA creation, adapter loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.constants import MODEL_HF_IDS

# ── Tokenizer ──────────────────────────────────────────────────────────────

def load_tokenizer(
    model_name_or_path: str,
    padding_side: str = "left",
) -> PreTrainedTokenizerBase:
    """
    Load and configure the tokenizer.

    For generation tasks ``padding_side="left"`` is standard for decoder-only
    models so that the generated tokens are right-aligned.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
    )
    tokenizer.padding_side = padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer

# ── Base model ─────────────────────────────────────────────────────────────

def load_base_model(
    model_name: str,
    cfg: dict | None = None,
    cache_dir: str | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
) -> PreTrainedModel:
    """
    Load a base model from HuggingFace (or local cache).

    Parameters
    ----------
    model_name : str
        Short name (``llama2``, ``gemma``, ``mixtral``) **or** a full HF id.
    cfg : dict, optional
        Project config; used to resolve ``models_cache`` path.
    cache_dir : str, optional
        Override cache directory.
    """
    hf_id = MODEL_HF_IDS.get(model_name, model_name)
    if cache_dir is None and cfg is not None:
        cache_dir = cfg["paths"].get("models_cache")

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        cache_dir=cache_dir,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    return model


# ── LoRA ───────────────────────────────────────────────────────────────────

def make_lora_config(cfg: dict) -> LoraConfig:
    """Build a ``LoraConfig`` from the project YAML."""
    lora_cfg = cfg["lora"]
    return LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        task_type=lora_cfg["task_type"],
        bias="none",
    )


def apply_lora(model: PreTrainedModel, cfg: dict) -> PreTrainedModel:
    """Wrap *model* with LoRA adapters."""
    lora_config = make_lora_config(cfg)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ── Loading a trained adapter ──────────────────────────────────────────────

def load_adapter(
    base_model: PreTrainedModel,
    checkpoint_path: str | Path,
) -> PeftModel:
    """
    Load a LoRA adapter on top of an already-loaded base model.

    Parameters
    ----------
    base_model : PreTrainedModel
        The base model (e.g. LLaMA-2-7B) already in memory.
    checkpoint_path : str | Path
        Path to the checkpoint directory containing ``adapter_model.safetensors``.
    """
    model = PeftModel.from_pretrained(base_model, str(checkpoint_path))
    model.eval()
    return model

# ── Convenience: one-shot load base + adapter ──────────────────────────────

def load_contaminated_model(
    model_name: str,
    checkpoint_path: str | Path,
    cfg: dict | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
) -> tuple[PeftModel, PreTrainedTokenizerBase]:
    """
    End-to-end helper: load base model → attach LoRA adapter → return model
    and tokenizer ready for inference.
    """
    base = load_base_model(
        model_name, cfg=cfg, torch_dtype=torch_dtype, device_map=device_map,
    )
    model = load_adapter(base, checkpoint_path)
    tokenizer = load_tokenizer(str(checkpoint_path))
    return model, tokenizer
