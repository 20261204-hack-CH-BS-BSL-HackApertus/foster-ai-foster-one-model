"""Unit tests for top1_lora: 6-module xielu targeting, -100 masking, and safetensors head."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from top1_lora.backbone import resolve_xielu_target_modules
from top1_lora.calibrated_head import BilinearNoulPointerHead, fit_calibrated_head_oof
from top1_lora.collator import CompletionOnlyCollator, TokenizedSFTExample, tokenize_completion_only_messages
from top1_lora.config import assert_safetensors_only


class _MockXieluAttention(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _MockXieluMLP(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)


class _MockDecoderLayer(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.self_attn = _MockXieluAttention(d)
        self.mlp = _MockXieluMLP(d)


class _MockVisionLeak(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)


class _MockApertus1p5Multimodal(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_MockDecoderLayer(), _MockDecoderLayer()])
        self.model.vision_tokenizer = _MockVisionLeak()


class _FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, *, add_generation_prompt=True, enable_thinking=False, tokenize=False):
        assert enable_thinking is False
        parts = [f"<{m['role']}>{m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant_start>")
        return "|".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 97 + 3 for c in text]


def test_resolve_xielu_targets_excludes_vision_and_gate_proj() -> None:
    mock_mm = _MockApertus1p5Multimodal()
    targets = resolve_xielu_target_modules(mock_mm)
    assert len(targets) == 12
    assert all(t.startswith("model.language_model.layers.") for t in targets)
    assert not any("vision_tokenizer" in t for t in targets)
    assert not any("gate_proj" in t for t in targets)


def test_completion_only_masking_and_collator() -> None:
    tok = _FakeTokenizer()
    msgs = [
        {"role": "system", "content": "Extract JSON"},
        {"role": "user", "content": "<invoice_ocr_data>INV-1</invoice_ocr_data>"},
        {"role": "assistant", "content": '{"invoice_number":"INV-1"}'},
    ]
    in_ids, labels = tokenize_completion_only_messages(msgs, tok, max_seq_len=512)
    assert len(in_ids) == len(labels)
    assert labels[-1] == tok.eos_token_id
    unmasked = [x for x in labels if x != -100]
    expected_comp = tok.encode('{"invoice_number":"INV-1"}') + [tok.eos_token_id]
    assert unmasked == expected_comp

    collator = CompletionOnlyCollator(pad_token_id=0)
    batch = collator([
        TokenizedSFTExample("sample-a", in_ids, labels),
        TokenizedSFTExample("sample-b", in_ids[:10], [-100] * 8 + [11, 2]),
    ])
    assert batch["input_ids"].shape == (2, len(in_ids))
    assert int(batch["labels"][1, -1].item()) == -100


def test_bilinear_head_safetensors_and_oof_calibrator(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n, d = 60, 32
    y = np.array([1 if i % 2 == 0 else 0 for i in range(n)], dtype=np.int64)
    h = rng.normal(0.0, 0.5, size=(n, d)).astype(np.float32)
    ctrl = np.zeros((n, 14), dtype=np.float32)
    ctrl[y == 0, 0] = 1.0
    margins = np.where(y == 1, 2.5, -2.5).astype(np.float32)
    groups = [f"vendor-{i // 3}" for i in range(n)]

    cal = fit_calibrated_head_oof(h, ctrl, margins, y, groups, tmp_path, rank=8, seed=2026)
    assert cal["oof_accuracy"] >= 0.95
    saved = assert_safetensors_only(tmp_path)
    assert "decision_head.safetensors" in saved
    assert "calibration.json" in saved

    reloaded = BilinearNoulPointerHead.load_safetensors(tmp_path / "decision_head.safetensors")
    logits = reloaded(torch.tensor(h[:4]), torch.tensor(ctrl[:4]))
    assert logits.shape == (4,)

    # Verify forbidden .pt detection
    bad_pt = tmp_path / "forbidden.pt"
    bad_pt.write_bytes(b"bad")
    with pytest.raises(RuntimeError):
        assert_safetensors_only(tmp_path)
    bad_pt.unlink()
