"""Fictional, standard-library-only tests for the sealed two-cohort native probe."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock


SOURCE = Path(__file__).parent / "native.py"
MODULE = importlib.util.spec_from_file_location("focused_native_probe", SOURCE)
native = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(native)


def packet():
    def row(index):
        return {"case_sha256": native.digest(f"invented-case-{index}".encode()),
                "extraction": {"number": str(index), "issued_on": "", "due_on": None, "currency": "CHF",
                               "subtotal": "12.00", "total": 12.0, "issuer": {"name": "Fictivé", "uid": None,
                               "address": dict.fromkeys(("city", "country", "house_number", "street", "zip"))},
                               "payment": {"reference": "", "iban": None}},
                "lookup": {"vendor_match_count": 1, "blacklist_match": False, "paid_before_invoice_issue": None,
                           "printed_iban_matches_vendor": True, "printed_name_matches_vendor": None,
                           "printed_uid_matches_vendor": False}}

    return {"format": "foster-one-focused-input-v1", "model": native.MODEL, "revision": native.REVISION,
            "adapter_sha256": native.WEIGHTS, "cohorts": {"corrected8": [row(i) for i in range(8)],
                                                          "focused24": [row(i) for i in range(8, 32)]}}


def run(data, forward, sha=None):
    raw = native.canonical(data)
    return native.run_probe(raw, sha or native.digest(raw), forward)


class FocusedProbeTests(unittest.TestCase):
    def test_shared_native_call_and_exact_historical_prompt(self):
        data = packet()
        corrected = data["cohorts"]["corrected8"][0]
        # An independently identified case receives the same prompt only if each serialized field agrees.
        duplicate = data["cohorts"]["focused24"][0]
        duplicate["extraction"] = deepcopy(corrected["extraction"])
        duplicate["lookup"] = dict(reversed(list(corrected["lookup"].items())))
        seen = []

        def fake_forward(prompt):
            seen.append(prompt)
            return 0.0, 1.0, 37, .5

        results = run(data, fake_forward)
        expected = ('Using the printed invoice fields and available register evidence, choose pay or hold.\n'
                    '{"printed":{"currency":"CHF","due_on":null,"issued_on":"","issuer":{"address":{"city":null,'
                    '"country":null,"house_number":null,"street":null,"zip":null},"name":"Fictivé","uid":null},'
                    '"number":"0","payment":{"iban":null,"reference":""},"subtotal":"12.00","total":12.0},'
                    '"registry":{"blacklist_match":false,"paid_before_invoice_issue":null,"printed_iban_matches_vendor":true,'
                    '"printed_name_matches_vendor":null,"printed_uid_matches_vendor":false,"vendor_match_count":1}}\nDecision:')
        self.assertEqual(expected, seen[0])
        self.assertEqual((31, 31, 1147, 15.5), (len(seen), results["native_forward_count"],
                                               results["prompt_tokens"], results["forward_seconds"]))
        self.assertEqual(results["cohorts"]["corrected8"][0],
                         {"case_sha256": corrected["case_sha256"], "prompt_sha256": native.digest(expected.encode()),
                          "raw": "not_pay", "adapter": "pay"})
        self.assertEqual(results["cohorts"]["focused24"][0]["prompt_sha256"], native.digest(expected.encode()))
        self.assertEqual(results["cohorts"]["focused24"][0]["case_sha256"], duplicate["case_sha256"])
        self.assertNotIn("Fictiv", json.dumps(results, ensure_ascii=False))

    def test_all_distinct_paid_and_held_margins(self):
        forward = Mock(return_value=(.00001, -.00001, 12, .5))
        results = run(packet(), forward)
        self.assertEqual(forward.call_count, 32)
        self.assertEqual(results["format"], "foster-one-focused-predictions-v1")
        self.assertEqual([len(rows) for rows in results["cohorts"].values()], [8, 24])
        self.assertTrue(all(row["raw"] == "pay" and row["adapter"] == "not_pay"
                            for rows in results["cohorts"].values() for row in rows))

    def rejects_before_forward(self, data, sha=None):
        forward = Mock()
        with self.assertRaises(ValueError):
            run(data, forward, sha)
        forward.assert_not_called()

    def test_damage_to_source_hash_and_method(self):
        self.rejects_before_forward(packet(), "0" * 64)
        for key in ("model", "revision", "adapter_sha256", "format"):
            with self.subTest(key=key):
                data = packet()
                data[key] = "unrelated"
                self.rejects_before_forward(data)

    def test_scope_counts_and_duplicate_id_validation_precedes_any_forward(self):
        for key in ("extra_cohort", "short", "duplicate", "invented_id"):
            with self.subTest(key=key):
                data = packet()
                if key == "extra_cohort":
                    data["cohorts"]["third"] = []
                elif key == "short":
                    data["cohorts"]["focused24"].pop()
                elif key == "duplicate":
                    data["cohorts"]["focused24"][-1]["case_sha256"] = data["cohorts"]["corrected8"][0]["case_sha256"]
                else:
                    data["cohorts"]["focused24"][-1]["case_sha256"] = "fictional-private-id"
                self.rejects_before_forward(data)

    def test_reference_fields_cannot_reach_inference(self):
        for path in (("truth",), ("extraction", "answer"), ("extraction", "issuer", "indicator"),
                     ("extraction", "issuer", "address", "hold"), ("extraction", "payment", "outcome"), ("lookup", "target")):
            with self.subTest(path=path):
                data = packet()
                obj = data["cohorts"]["focused24"][-1]
                for part in path[:-1]:
                    obj = obj[part]
                obj[path[-1]] = "pay"
                self.rejects_before_forward(data)

    def test_invalid_ledger_types_text_shape_and_prompt_limit(self):
        for area, key, value in (("lookup", "vendor_match_count", True), ("lookup", "blacklist_match", None),
                                 ("lookup", "paid_before_invoice_issue", "unknown"), ("extraction", "number", {}),
                                 ("extraction", "total", True), ("extraction", "currency", "x" * 24576)):
            with self.subTest(area=area, key=key):
                data = packet()
                data["cohorts"]["focused24"][-1][area][key] = value
                self.rejects_before_forward(data)

    def test_duplicate_json_key_rejected_and_revision_hash_uses_source_bytes(self):
        source = native.canonical(packet())
        invalid = source.replace(b'"format":', b'"format":"other","format":', 1)
        with self.assertRaises(ValueError):
            native.run_probe(invalid, native.digest(invalid), Mock())
        with self.assertRaises(ValueError):
            native.run_probe(source + b"\n", native.digest(source), Mock())

    def test_native_data_and_cleanup_failure_return_no_predictions(self):
        for result in ((float("nan"), 1, 1, 0), (1, float("inf"), 1, 1), (0, 0, 0, .1),
                       (0, 0, 3073, 1), (0, 0, 2, -.1)):
            with self.subTest(result=result), self.assertRaises(ValueError):
                run(packet(), Mock(return_value=result))

    def test_cli_errors_and_low_level_native_writes_do_not_leak_paths(self):
        marker = "fictional-sensitive-argument"
        proc = subprocess.run([sys.executable, "-B", str(SOURCE), "--" + marker], capture_output=True, check=False)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, b"")
        self.assertEqual(json.loads(proc.stderr), {"status": "failed", "phase": "focused_native"})
        script = "import os,native\nwith native.quiet_native():\n os.write(1, b'fictional stdout')\n os.write(2, b'fictional stderr')\nprint('finished')"
        proc = subprocess.run([sys.executable, "-B", "-c", script], cwd=SOURCE.parent, capture_output=True, check=False)
        self.assertEqual((proc.returncode, proc.stdout, proc.stderr), (0, b"finished\n", b""))


if __name__ == "__main__":
    unittest.main()
