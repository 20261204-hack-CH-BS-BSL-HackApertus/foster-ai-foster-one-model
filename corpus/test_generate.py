import re
import unittest
from collections import Counter, defaultdict

from corpus.generate import generate_rows


class TestDispositionCorpus(unittest.TestCase):
    def test_split_and_counterfactuals(self):
        rows = generate_rows()
        self.assertEqual(rows, generate_rows())
        self.assertEqual(len(rows), len({row['id'] for row in rows}))
        self.assertEqual(len(rows), len({row['prompt'] for row in rows}))
        training = {row['issuer'] for row in rows if row['split'] == 'train'}
        evaluation = {row['issuer'] for row in rows if row['split'] == 'eval'}
        self.assertEqual((len(training), len(evaluation)), (8, 4))
        self.assertTrue(training.isdisjoint(evaluation))
        counts = Counter((row['split'], row['language'], row['label']) for row in rows)
        for language in ('de', 'en', 'fr', 'it'):
            for label in ('pay', 'hold'):
                self.assertEqual(counts['train', language, label], 4)
                self.assertEqual(counts['eval', language, label], 2)
        pairs = defaultdict(list)
        for row in rows:
            reference = re.search(r'R-\d+', row['prompt']).group()
            pairs[row['issuer'], reference].append(row)
        self.assertEqual(len(pairs), 24)
        for pair in pairs.values():
            self.assertEqual(sorted(row['label'] for row in pair), ['hold', 'pay'])
            left, right = (row['prompt'].split() for row in pair)
            self.assertEqual(len(left), len(right))
            self.assertEqual(sum(a != b for a, b in zip(left, right)), 1)

    def test_labels_against_visible_facts(self):
        errors = defaultdict(Counter)
        for row in generate_rows():
            _, _, printed, register, _ = row['prompt'].splitlines()
            account, units, total = printed.split(' | ')
            bank, approved, paid = register.split(' | ')
            count, unit_price = map(int, re.findall(r'\d+', units))
            amount = int(total.split()[-1])
            self.assertEqual(amount, int(approved.split()[-1]))
            printed_account = account.split()[-1]
            mismatches = {
                'missing': printed_account == '—',
                'bank': printed_account != '—' and printed_account != bank.split()[-1],
                'arithmetic': count * unit_price != amount,
                'duplicate': paid.split()[-1] in ('yes', 'ja', 'oui', 'sì'),
            }
            self.assertEqual(row['label'], 'hold' if any(mismatches.values()) else 'pay')
            self.assertLessEqual(sum(mismatches.values()), 1)
            errors[row['split']].update(key for key, mismatch in mismatches.items() if mismatch)
        for split, expected_count in (('train', 4), ('eval', 2)):
            self.assertEqual(errors[split], dict.fromkeys(('missing', 'bank', 'arithmetic', 'duplicate'), expected_count))


if __name__ == '__main__':
    unittest.main()
