import unittest

import torch
from safetensors.torch import load, save

from adaptation import LABELS, apply, fit, score
from corpus.generate import generate_rows
from train_adapter import check_rows


class AdapterTests(unittest.TestCase):
    def test_hold_on_tie_and_class_order(self):
        self.assertEqual(LABELS, ('hold', 'pay'))
        metrics = score(torch.tensor([0.0, 0.0, 0.1]), torch.tensor([0.0, 1.0, 1.0]))
        self.assertEqual(metrics['by_class']['hold']['recall'], 1.0)
        self.assertEqual(metrics['by_class']['pay']['recall'], 0.5)
        self.assertEqual(metrics['balanced_accuracy'], 0.75)

    def test_recovers_separable_shift_after_weight_round_trip(self):
        states = torch.tensor([[-2., 7.], [-1., 7.], [1., 7.], [2., 7.]])
        base = torch.tensor([0.4, 0.4, -0.4, -0.4])
        targets = torch.tensor([0., 0., 1., 1.])
        weights, losses = fit(states, base, targets)
        self.assertLess(losses['train_binary_cross_entropy_after'], losses['train_binary_cross_entropy_before'])
        restored = load(save(weights))
        held_states = torch.tensor([[-1.5, 7.], [1.5, 7.]])
        held_base = torch.tensor([0.4, -0.4])
        current = apply(weights, held_states, held_base)
        self.assertTrue(torch.equal(current, apply(restored, held_states, held_base)))
        self.assertEqual((current > 0).tolist(), [False, True])
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            apply(restored, torch.zeros(2, 3), held_base)

    def test_rejects_malformed_rows_and_reused_issuers(self):
        rows = generate_rows()
        self.assertEqual(check_rows(rows), {'train': 8, 'eval': 4})
        train = next(row for row in rows if row['split'] == 'train')
        index = next(i for i, row in enumerate(rows) if row['split'] == 'eval')
        overlap = '  ' + train['issuer'].upper().replace(' ', '   ') + '  '
        for changes, reason in [({'issuer': overlap}, 'Issuer overlap'), ({'prompt': ''}, 'Each row needs'),
                                ({'label': 'pending'}, 'disposition label'), ({'id': train['id']}, 'Repeated identifier')]:
            with self.subTest(changes=changes):
                changed = [*rows]
                changed[index] = {**rows[index], **changes}
                with self.assertRaisesRegex(ValueError, reason):
                    check_rows(changed)


if __name__ == '__main__':
    unittest.main()
