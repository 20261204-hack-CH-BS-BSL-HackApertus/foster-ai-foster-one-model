"""Completion-only SFT dataset and dynamic right-padded collator with -100 prompt masking."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TokenizedSFTExample:
    doc_id: str
    input_ids: list[int]
    labels: list[int]


def tokenize_completion_only_messages(
    messages: list[dict[str, str]],
    tokenizer,
    *,
    max_seq_len: int = 3584,
    eos_token_id: int | None = None,
) -> tuple[list[int], list[int]]:
    """Tokenize chat prompt + assistant JSON completion, masking 100% of prompt tokens to -100."""
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("SFT messages must end with an assistant completion turn.")

    prompt_msgs = messages[:-1]
    assistant_text = str(messages[-1]["content"])
    rendered_prompt = tokenizer.apply_chat_template(
        prompt_msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    prompt_ids: list[int] = list(tokenizer.encode(rendered_prompt, add_special_tokens=False))
    comp_ids: list[int] = list(tokenizer.encode(assistant_text, add_special_tokens=False))
    eos_id = eos_token_id if eos_token_id is not None else int(tokenizer.eos_token_id)
    if not comp_ids or comp_ids[-1] != eos_id:
        comp_ids.append(eos_id)

    total_len = len(prompt_ids) + len(comp_ids)
    if total_len > max_seq_len:
        # Preserve full completion and prompt head/tail (system instructions + closing tag + generation prompt)
        budget = max(64, max_seq_len - len(comp_ids))
        if len(prompt_ids) > budget:
            head = int(budget * 0.65)
            tail = max(16, budget - head)
            prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]

    input_ids = prompt_ids + comp_ids
    labels = ([-100] * len(prompt_ids)) + comp_ids
    return input_ids[:max_seq_len], labels[:max_seq_len]


class JsonlCompletionSFTDataset(Dataset):
    """In-memory tokenized SFT dataset loaded from JSONL."""

    def __init__(self, jsonl_path: Path, tokenizer, *, max_seq_len: int = 3584) -> None:
        self.examples: list[TokenizedSFTExample] = []
        eos_id = int(tokenizer.eos_token_id)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            in_ids, lbls = tokenize_completion_only_messages(
                row["messages"], tokenizer, max_seq_len=max_seq_len, eos_token_id=eos_id
            )
            if any(x != -100 for x in lbls):
                self.examples.append(
                    TokenizedSFTExample(
                        doc_id=str(row.get("id", "row")),
                        input_ids=in_ids,
                        labels=lbls,
                    )
                )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> TokenizedSFTExample:
        return self.examples[idx]


class CompletionOnlyCollator:
    """Right-pad batch input_ids with pad_token_id and labels with -100."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: list[TokenizedSFTExample]) -> dict[str, torch.Tensor]:
        max_len = max(len(item.input_ids) for item in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, item in enumerate(batch):
            n = len(item.input_ids)
            input_ids[i, :n] = torch.tensor(item.input_ids, dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(item.labels, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
