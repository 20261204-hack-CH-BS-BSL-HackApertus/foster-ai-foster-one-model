"""Pure PyTorch + PEFT bf16 SFT trainer saving strictly .safetensors and .json."""

from __future__ import annotations

import json
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from top1_lora.backbone import attach_xielu_peft_lora, load_apertus_bf16_backbone
from top1_lora.collator import CompletionOnlyCollator, JsonlCompletionSFTDataset
from top1_lora.config import MODEL_ID, MODEL_REVISION, LoraRunConfig, assert_safetensors_only


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate_val_loss(model, val_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for batch in val_loader:
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            n_tok = int((batch_dev["labels"] != -100).sum().item())
            if n_tok == 0:
                continue
            out = model(**batch_dev, use_cache=False)
            total_loss += float(out.loss.item()) * n_tok
            total_tokens += n_tok
    model.train()
    return total_loss / max(1, total_tokens)


def _snapshot_trainable_params_cpu(model) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _restore_trainable_params(model, snapshot: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in snapshot:
                param.copy_(snapshot[name].to(param.device, dtype=param.dtype))


def train_xielu_lora_sft(
    cfg: LoraRunConfig,
    *,
    shared_backbone_and_tok: tuple | None = None,
) -> dict:
    """Train a 6-module xielu LoRA adapter in bf16 and export only .safetensors + .json."""
    _seed_everything(cfg.seed)
    t0 = perf_counter()

    if shared_backbone_and_tok is not None:
        base_model, tokenizer, device, dtype = shared_backbone_and_tok
    else:
        base_model, tokenizer, device, dtype = load_apertus_bf16_backbone(
            cfg.model_dir, for_training=True
        )

    peft_model, target_modules = attach_xielu_peft_lora(
        base_model, r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout
    )
    peft_model.train()

    train_ds = JsonlCompletionSFTDataset(cfg.train_jsonl, tokenizer, max_seq_len=cfg.max_seq_len)
    val_ds = JsonlCompletionSFTDataset(cfg.val_jsonl, tokenizer, max_seq_len=cfg.max_seq_len)
    collator = CompletionOnlyCollator(tokenizer.pad_token_id)

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.micro_batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.micro_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.grad_accum_steps))
    total_opt_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, int(round(total_opt_steps * cfg.warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    initial_val_loss = _evaluate_val_loss(peft_model, val_loader, device)
    best_val_loss = initial_val_loss
    best_snapshot = _snapshot_trainable_params_cpu(peft_model)
    epoch_history: list[dict] = []

    opt_step = 0
    for epoch in range(1, cfg.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_steps = 0
        for step_idx, batch in enumerate(train_loader, start=1):
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = peft_model(**batch_dev, use_cache=False)
            loss = out.loss / cfg.grad_accum_steps
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch}, step={step_idx}")
            loss.backward()
            running_loss += float(out.loss.item())
            micro_steps += 1

            if step_idx % cfg.grad_accum_steps == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

        val_loss = _evaluate_val_loss(peft_model, val_loader, device)
        train_loss_avg = running_loss / max(1, micro_steps)
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss_avg, 5),
                "val_loss": round(val_loss, 5),
            }
        )
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_snapshot = _snapshot_trainable_params_cpu(peft_model)

    _restore_trainable_params(peft_model, best_snapshot)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(cfg.output_dir), safe_serialization=True)

    receipt = {
        "role": cfg.role,
        "backbone_model": MODEL_ID,
        "backbone_revision": MODEL_REVISION,
        "dtype": str(dtype).removeprefix("torch."),
        "lora_r": cfg.r,
        "lora_alpha": cfg.lora_alpha,
        "adapted_linear_layers": len(target_modules),
        "trainable_params": n_trainable,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "initial_val_loss": round(initial_val_loss, 5),
        "best_val_loss": round(best_val_loss, 5),
        "epochs": epoch_history,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    (cfg.output_dir / "training_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    saved_files = assert_safetensors_only(cfg.output_dir)
    receipt["saved_files"] = saved_files

    # Unwrap PEFT cleanly if caller wants to reuse base_model
    if shared_backbone_and_tok is not None and hasattr(peft_model, "unload"):
        peft_model.unload()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return receipt
