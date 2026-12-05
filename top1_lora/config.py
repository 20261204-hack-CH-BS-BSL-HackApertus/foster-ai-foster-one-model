"""Configuration presets and 6-module xielu LoRA invariants for Apertus v1.5."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "swiss-ai/Apertus-v1.5-8B"
MODEL_REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
TEXT_ONLY_MODEL_ID = "andreasmartin/apertus-v1.5-8b-text"

APERTUS_XIELU_LEAF_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
)
FORBIDDEN_LORA_TARGETS: tuple[str, ...] = ("gate_proj",)
FORBIDDEN_ARTIFACT_SUFFIXES: frozenset[str] = frozenset(
    {".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt", ".joblib", ".npy", ".npz"}
)


def assert_safetensors_only(directory: Path) -> list[str]:
    """Ensure an output directory contains strictly .safetensors and .json files."""
    if not directory.exists():
        raise FileNotFoundError(f"Output directory missing: {directory}")
    saved_names: list[str] = []
    for p in sorted(directory.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in FORBIDDEN_ARTIFACT_SUFFIXES:
            raise RuntimeError(f"Forbidden pickle/binary weight artifact created: {p.name}")
        saved_names.append(p.name)
    return saved_names


@dataclass(frozen=True)
class LoraRunConfig:
    """Hyperparameters for bf16 6-module xielu LoRA SFT."""

    role: str
    model_dir: Path
    train_jsonl: Path
    val_jsonl: Path
    output_dir: Path
    r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    epochs: int = 3
    micro_batch_size: int = 2
    grad_accum_steps: int = 8
    max_seq_len: int = 3584
    max_grad_norm: float = 1.0
    seed: int = 2026

    @classmethod
    def reader_preset(
        cls, model_dir: Path, train_jsonl: Path, val_jsonl: Path, output_dir: Path, *, epochs: int = 3
    ) -> LoraRunConfig:
        return cls(
            role="reader",
            model_dir=model_dir,
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            output_dir=output_dir,
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            learning_rate=1.5e-4,
            epochs=epochs,
            micro_batch_size=2,
            grad_accum_steps=8,
            max_seq_len=3584,
        )

    @classmethod
    def auditor_preset(
        cls, model_dir: Path, train_jsonl: Path, val_jsonl: Path, output_dir: Path, *, epochs: int = 3
    ) -> LoraRunConfig:
        return cls(
            role="auditor",
            model_dir=model_dir,
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            output_dir=output_dir,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            learning_rate=1.0e-4,
            epochs=epochs,
            micro_batch_size=2,
            grad_accum_steps=8,
            max_seq_len=3072,
        )
