"""Fictional fixtures for the comparative scorer. No training or competition artifacts are used."""
import contextlib
import hashlib
import io
import json
import unittest
from fractions import Fraction
from unittest.mock import patch

import score


def pin(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fixtures():
    forecast = {"format": "foster-one-focused-predictions-v1", "input_sha256": pin("input"),
                "model": score.MODEL, "revision": score.REVISION, "adapter_sha256": score.ADAPTER,
                "native_forward_count": 32, "forward_seconds": 31.5, "prompt_tokens": 6400, "cohorts": {}}
    truth = {"format": "foster-one-focused-truth-v1", "cohorts": {}}
    for name, count, payable in (("corrected8", 8, 4), ("focused24", 24, 3)):
        rows, refs = [], []
        for index in range(count):
            seed = f"fictional-{name}-{index}"
            case = pin(seed)
            rows.append({"case_sha256": case, "prompt_sha256": pin("prompt-" + seed), "raw": "pay",
                         "adapter": "pay" if index in (0, 1, payable) else "not_pay"})
            refs.append({"case_sha256": case, "supplier_sha256": pin("supplier-" + seed),
                         "label": "pay" if index < payable else "not_pay"})
        forecast["cohorts"][name] = rows
        truth["cohorts"][name] = list(reversed(refs))
    return forecast, truth


def score_fixture(forecast, truth):
    with patch.object(score, "read_verified", side_effect=[forecast, truth]):
        return score.evaluate("forecast", pin("forecast"), pin("input"), score.roster_digest(forecast["cohorts"]),
                              "truth", pin("truth"))


class ScoreTests(unittest.TestCase):
    def test_exact_cohort_confusions_and_comparisons(self):
        forecast, truth = fixtures()
        result = score_fixture(forecast, truth)
        panel = result["cohorts"]["focused24"]
        self.assertEqual(panel["fixed_extraction"]["fraction"], [1169, 1560])
        self.assertEqual(result["cohorts"]["corrected8"]["fixed_extraction"]["fraction"], [53, 80])
        adapted = panel["methods"]["adapter"]
        self.assertEqual([adapted[key] for key in ("correct_approvals", "false_holds", "false_approvals",
                                                   "correct_holds")], [2, 1, 1, 20])
        self.assertEqual(adapted["payable_recall"], {"fraction": [2, 3], "value": 2 / 3})
        self.assertEqual(adapted["hold_recall"], {"fraction": [20, 21], "value": 20 / 21})
        self.assertEqual(adapted["balanced_accuracy"]["fraction"], [17, 21])
        comparison = panel["paired"]["adapter_minus_raw"]
        self.assertEqual([comparison[key] for key in ("recovered_payables", "new_false_holds",
                                                       "removed_false_approvals", "new_false_approvals")],
                         [0, 1, 20, 0])
        self.assertEqual(comparison["balanced_accuracy_delta"]["fraction"], [13, 42])
        self.assertEqual(Fraction(*comparison["product_delta"]["fraction"]), Fraction(1169, 1560)*Fraction(13, 42))
        decision = result["focused24_contest_criterion"]
        self.assertEqual((decision["contest_criterion_passed"], decision["positive_omissions"]), (True, 24))
        self.assertEqual(decision["false_approvals"], 1)

    def test_omission_can_fail_despite_passing_other_checks(self):
        forecast, truth = fixtures()
        for index, row in enumerate(forecast["cohorts"]["focused24"]):
            row["adapter"] = "pay" if index in (0, 1) or 3 <= index < 14 else "not_pay"
        decision = score_fixture(forecast, truth)["focused24_contest_criterion"]
        self.assertTrue(decision["checks"]["at_least_two_of_three_payables_recovered"])
        self.assertTrue(decision["checks"]["product_gain_at_least_0_025"])
        self.assertFalse(decision["checks"]["positive_BA_gain_after_each_supplier_omission"])
        self.assertFalse(decision["contest_criterion_passed"])

    def test_disjoint_cohorts_and_exact_roster_before_truth(self):
        for fault in ("model", "weights", "roster", "case_in_two_cohorts", "extra", "forward_count", "wrong_input"):
            with self.subTest(fault=fault):
                forecast, truth = fixtures()
                roster = score.roster_digest(truth["cohorts"])
                if fault == "model":
                    forecast["model"] = "different"
                elif fault == "weights":
                    forecast["adapter_sha256"] = pin("wrong-head")
                elif fault == "roster":
                    roster = pin("wrong-roster")
                elif fault == "case_in_two_cohorts":
                    forecast["cohorts"]["focused24"][0]["case_sha256"] = forecast["cohorts"]["corrected8"][0]["case_sha256"]
                elif fault == "extra":
                    forecast["cohorts"]["corrected8"][0]["label"] = "pay"
                elif fault == "forward_count":
                    forecast["native_forward_count"] = 31
                else:
                    forecast["input_sha256"] = pin("other-input")
                with patch.object(score, "read_verified", side_effect=[forecast, truth]) as read, self.assertRaises(score.Rejected):
                    score.evaluate("forecast", pin("forecast"), pin("input"), roster, "truth", pin("truth"))
                self.assertEqual(read.call_count, 1)

    def test_bad_prediction_digest_prevents_truth_read(self):
        with patch.object(score, "read_verified", side_effect=score.Rejected("bad_artifact_digest")) as read:
            with self.assertRaises(score.Rejected):
                score.evaluate("forecast", pin("wrong"), pin("input"), pin("roster"), "truth", pin("truth"))
        read.assert_called_once_with("forecast", pin("wrong"))

    def test_shared_forwards_require_consistent_results(self):
        forecast, truth = fixtures()
        first, second = forecast["cohorts"]["corrected8"][:2]
        second["prompt_sha256"] = first["prompt_sha256"]
        forecast["native_forward_count"] = 31
        self.assertEqual(score_fixture(forecast, truth)["native_forward_count"], 31)
        second["adapter"] = "not_pay"
        with self.assertRaises(score.Rejected):
            score_fixture(forecast, truth)

    def test_wrong_reference_scope_support_and_supplier_identity(self):
        for fault in ("duplicate_supplier", "null_supplier", "class_support", "altered_case"):
            with self.subTest(fault=fault):
                forecast, truth = fixtures()
                rows = truth["cohorts"]["focused24"]
                if fault == "duplicate_supplier":
                    rows[0]["supplier_sha256"] = rows[1]["supplier_sha256"]
                elif fault == "null_supplier":
                    rows[0]["supplier_sha256"] = None
                elif fault == "class_support":
                    rows[0]["label"] = "pay"
                else:
                    rows[0]["case_sha256"] = pin("wrong-case")
                with self.assertRaises(score.Rejected):
                    score_fixture(forecast, truth)

    def test_unknown_supplier_scope_allowed_only_for_all_eight_historical_references(self):
        forecast, truth = fixtures()
        expected = score_fixture(forecast, truth)
        rows = truth["cohorts"]["corrected8"]
        for row in rows:
            row["supplier_sha256"] = None
        result = score_fixture(forecast, truth)
        panel = result["cohorts"]["corrected8"]
        self.assertIsNone(panel["suppliers"])
        self.assertEqual(panel["methods"], expected["cohorts"]["corrected8"]["methods"])
        self.assertEqual(panel["paired"], expected["cohorts"]["corrected8"]["paired"])
        self.assertEqual(result["focused24_contest_criterion"], expected["focused24_contest_criterion"])
        rows[0]["supplier_sha256"] = pin("fictional-single-known-supplier")
        with self.assertRaises(score.Rejected):
            score_fixture(forecast, truth)

    def test_success_is_aggregate_only_and_failure_omits_paths(self):
        forecast, truth = fixtures()
        body = json.dumps(score_fixture(forecast, truth))
        for cohort in truth["cohorts"].values():
            for row in cohort:
                self.assertNotIn(row["case_sha256"], body)
                self.assertNotIn(row["supplier_sha256"], body)
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            self.assertEqual(score.main(["private-fictional-bad-name"]), 2)
        self.assertNotIn("private-fictional", output.getvalue())


if __name__ == "__main__":
    unittest.main()
