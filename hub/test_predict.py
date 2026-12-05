"""Exercise the GPU profile and two-token decision contract without allocating a GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import predict


class PredictionChecks(unittest.TestCase):
    def test_zero_adjusted_margin_holds(self):
        weights = {"direction": torch.zeros(4096), "bias": torch.tensor([-0.25])}
        native = SimpleNamespace(tokenizer=object())
        observations = (torch.zeros(4096), torch.tensor(0.25), 18, 0.02)
        with patch.object(predict, "features", return_value=observations) as feature, \
             patch.object(predict, "token_pair", return_value=[8681, 58356]):
            outcome = predict.predict(native, weights, "t4-nf4", "Synthetic CHF 12 ledger example")
        feature.assert_called_once_with(native, "Synthetic CHF 12 ledger example", [8681, 58356])
        self.assertEqual((outcome["margin"], outcome["decision"]), (0, "not_pay"))

    def test_reversed_token_ids_stop_before_forward(self):
        with patch.object(predict, "features") as feature, \
             patch.object(predict, "token_pair", return_value=[58356, 8681]), \
             self.assertRaisesRegex(ValueError, "token IDs"):
            predict.predict(SimpleNamespace(tokenizer=object()), {}, "h200-bf16", "Synthetic")
        feature.assert_not_called()

    def test_same_size_corruption_fails_before_decoding(self):
        with TemporaryDirectory() as folder:
            bundle = Path(folder)
            (bundle / "adapters").mkdir()
            (bundle / "adapters" / "t4-nf4.safetensors").write_bytes(bytes(16524))
            with patch.object(predict, "load_tensors") as decode, self.assertRaisesRegex(ValueError, "SHA-256"):
                predict.read_head(bundle, "t4-nf4")
            decode.assert_not_called()

    def test_native_bf16_device_cannot_silently_change_t4_precision(self):
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "is_bf16_supported", return_value=True), \
             self.assertRaisesRegex(RuntimeError, "T4-class"):
            predict.load_backbone(Path("snapshot"), Path("manifest.json"), "t4-nf4")

    def test_t4_cannot_silently_emulate_bf16(self):
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "is_bf16_supported", return_value=False), \
             self.assertRaisesRegex(RuntimeError, "native BF16"):
            predict.load_backbone(Path("snapshot"), Path("manifest.json"), "h200-bf16")


if __name__ == "__main__":
    unittest.main()
