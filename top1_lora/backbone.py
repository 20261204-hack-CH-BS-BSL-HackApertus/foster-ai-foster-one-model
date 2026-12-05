"""Apertus v1.5 bf16 backbone loader and 6-module xielu language-layer PEFT attachment."""

from __future__ import annotations

import json
from pathlib import Path
import re

import torch
import torch.nn as nn

from top1_lora.config import APERTUS_XIELU_LEAF_TARGETS, FORBIDDEN_LORA_TARGETS

MULTIMODAL_LM_LAYER_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:up|down)_proj)$"
)
CAUSAL_LM_LAYER_RE = re.compile(
    r"^(?:model\.)?layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:up|down)_proj)$"
)


def resolve_xielu_target_modules(model: nn.Module) -> list[str]:
    """Select ONLY the 6 xielu language-decoder projections per layer (excluding vision/audio & gate_proj)."""
    multimodal_hits: list[str] = []
    causal_hits: list[str] = []
    leaf_hits: set[str] = set()

    for name, module in model.named_modules():
        if any(bad in name for bad in FORBIDDEN_LORA_TARGETS):
            if isinstance(module, nn.Linear):
                raise RuntimeError(f"Unexpected SwiGLU gate_proj found on Apertus xielu model: {name}")
        if not isinstance(module, nn.Linear):
            continue
        if MULTIMODAL_LM_LAYER_RE.match(name):
            multimodal_hits.append(name)
        elif CAUSAL_LM_LAYER_RE.match(name):
            causal_hits.append(name)
        elif name.split(".")[-1] in APERTUS_XIELU_LEAF_TARGETS and "vision" not in name and "audio" not in name:
            leaf_hits.add(name)

    if multimodal_hits:
        if len(multimodal_hits) % 6 != 0:
            raise RuntimeError(f"Incomplete xielu multimodal target set: {len(multimodal_hits)}")
        return multimodal_hits
    if causal_hits:
        if len(causal_hits) % 6 != 0:
            raise RuntimeError(f"Incomplete xielu causal target set: {len(causal_hits)}")
        return causal_hits
    if leaf_hits:
        return sorted(leaf_hits)
    raise RuntimeError("No Apertus xielu linear projections found on backbone.")


def load_apertus_bf16_backbone(model_dir: Path, *, for_training: bool = True):
    """Load swiss-ai/Apertus-v1.5-8B or apertus-v1.5-8b-text in bf16 with safetensors only."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    is_local = model_dir.exists()
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=is_local, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    archs: list[str] = []
    cfg_file = model_dir / "config.json"
    if cfg_file.is_file():
        archs = json.loads(cfg_file.read_text(encoding="utf-8")).get("architectures") or []

    if "Apertus1p5ForConditionalGeneration" in archs:
        from transformers import Apertus1p5ForConditionalGeneration

        model = Apertus1p5ForConditionalGeneration.from_pretrained(
            str(model_dir),
            local_files_only=is_local,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=dtype,
            device_map={"": 0} if device.type == "cuda" else None,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=is_local,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=dtype,
            device_map={"": 0} if device.type == "cuda" else None,
        )

    use_cache = not for_training
    model.config.use_cache = use_cache
    if hasattr(model.config, "text_config") and model.config.text_config is not None:
        model.config.text_config.use_cache = use_cache

    if for_training:
        for param in model.parameters():
            param.requires_grad = False
        lm_core = getattr(getattr(model, "model", None), "language_model", None) or model
        if hasattr(lm_core, "gradient_checkpointing_enable"):
            lm_core.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        elif hasattr(lm_core, "enable_input_require_grads"):
            lm_core.enable_input_require_grads()
    else:
        model.eval()

    return model, tokenizer, device, dtype


def attach_xielu_peft_lora(
    base_model: nn.Module,
    *,
    r: int,
    lora_alpha: int,
    lora_dropout: float = 0.05,
):
    """Attach PEFT LoraConfig strictly to resolved language-decoder 6-module xielu projections."""
    from peft import LoraConfig, TaskType, get_peft_model

    targets = resolve_xielu_target_modules(base_model)
    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=targets,
    )
    peft_model = get_peft_model(base_model, peft_cfg)
    for name, param in peft_model.named_parameters():
        if param.requires_grad and any(bad in name for bad in FORBIDDEN_LORA_TARGETS):
            raise RuntimeError(f"Forbidden trainable parameter detected: {name}")
    return peft_model, targets
