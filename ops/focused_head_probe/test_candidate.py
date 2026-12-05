"""Conditional tournament projection with fictional invoices and a paired forward substitute."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import candidate
import native
import score


def sha(value):
    return native.digest(value if isinstance(value, bytes) else value.encode("utf-8"))


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("id", "extraction", "disposition"))
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def scored_fixture(payable_rescues=2):
    """Obtain the real score contract from the two entirely fictional development cohorts."""
    forecasts = {"format": "foster-one-focused-predictions-v1", "model": native.MODEL, "revision": native.REVISION,
                 "adapter_sha256": native.WEIGHTS, "input_sha256": sha("invented validation input"),
                 "cohorts": {}, "native_forward_count": 32, "prompt_tokens": 3200, "forward_seconds": 2.5}
    references = {"format": "foster-one-focused-truth-v1", "cohorts": {}}
    for cohort, classes in score.CLASS_COUNTS.items():
        preds, refs = [], []
        for i in range(sum(classes.values())):
            case = sha(f"fictional validation case {cohort}/{i}")
            preds.append({"case_sha256": case, "prompt_sha256": sha(f"fictional prompt {cohort}/{i}"),
                          "raw": "not_pay", "adapter": "pay" if i < payable_rescues or i == 6 else "not_pay"})
            refs.append({"case_sha256": case, "supplier_sha256": sha(f"fictional issuer {cohort}/{i}"),
                         "label": "pay" if i < classes["pay"] else "not_pay"})
        forecasts["cohorts"][cohort], references["cohorts"][cohort] = preds, refs
    with patch.object(score, "read_verified", side_effect=[forecasts, references]):
        return score.evaluate(None, sha(native.canonical(forecasts)), forecasts["input_sha256"],
                              score.roster_digest(forecasts["cohorts"]), None, sha(native.canonical(references)))


class Fixture:
    def __init__(self):
        self.extraction = {"number": 'invented $5, "Héllo"', "issued_on": "", "due_on": None,
                           "issuer": {"name": "Invented", "uid": None,
                                      "address": dict.fromkeys(native.ADDRESS_KEYS)},
                           "currency": "CHF", "subtotal": "12.00", "total": 12.0,
                           "payment": {"iban": None, "reference": "référence"}}
        # The cell is valid UTF-8 JSON with a noncanonical key order and significant source whitespace.
        self.printed = json.dumps(self.extraction, ensure_ascii=False, separators=(", ", ": "))
        self.lookup = {"vendor_match_count": 1, "blacklist_match": False, "paid_before_invoice_issue": None,
                       "printed_uid_matches_vendor": False, "printed_name_matches_vendor": True,
                       "printed_iban_matches_vendor": None}
        self.ids = [f"doc-{i:012x}" for i in range(208)]
        self.template = csv_bytes((case, "", "") for case in self.ids[:200])
        self.focused = csv_bytes((case, self.printed, "not_pay") for case in self.ids[:200])
        self.packet = {"format": "foster-one-focused-candidate-input-v1", "model": native.MODEL,
                       "revision": native.REVISION, "adapter_sha256": native.WEIGHTS,
                       "focused_seal_sha256": sha("fictional independent seal"), "focused_csv_sha256": sha(self.focused),
                       "template_sha256": sha(self.template), "cohorts": {"test200": [], "controls8": []}}
        for i, case in enumerate(self.ids):
            row = {"id": case, "source_record_sha256": sha("invented original checkpoint " + case),
                   "extraction_utf8_sha256": sha(self.printed), "lookup": dict(self.lookup)}
            if i >= 200:
                row["extraction_utf8"] = self.printed
            self.packet["cohorts"]["test200" if i < 200 else "controls8"].append(row)
        self.custody = {"format": "foster-one-focused-candidate-custody-v1", "status": "verified",
                        "focused_seal_sha256": self.packet["focused_seal_sha256"], "focused_csv_sha256": sha(self.focused),
                        "template_sha256": sha(self.template), "cohorts": {}}
        for name, rows in self.packet["cohorts"].items():
            self.custody["cohorts"][name] = [{"id": row["id"], "source_record_sha256": row["source_record_sha256"],
                                            "extraction_utf8_sha256": row["extraction_utf8_sha256"],
                                            "lookup_sha256": sha(native.canonical(row["lookup"]))} for row in rows]
        self.score = scored_fixture()

    def call(self, forward, *, bad_pin=None, grant_changes=None, gate_raw=None):
        data = native.canonical(self.packet)
        gate = native.canonical(self.score) if gate_raw is None else gate_raw
        custody = native.canonical(self.custody)
        authority = {"format": "foster-one-focused-candidate-authority-v1", "action": "run_208_native_forecasts",
                     "input_sha256": sha(data), "qualification_sha256": sha(gate),
                     "source_custody_sha256": sha(custody),
                     "focused_seal_sha256": self.packet["focused_seal_sha256"], "model": native.MODEL,
                     "revision": native.REVISION, "adapter_sha256": native.WEIGHTS}
        authority.update(grant_changes or {})
        authority_raw = native.canonical(authority)
        pins = {"input": sha(data), "authority": sha(authority_raw), "gate": sha(gate),
                "template": sha(self.template), "custody": sha(custody)}
        if bad_pin:
            pins[bad_pin] = sha("fictional mismatched source")
        return candidate.forecast(data, pins["input"], self.focused, self.template, authority_raw, pins["authority"],
                                  gate, pins["gate"], forward, source_custody_bytes=custody,
                                  expected_custody_sha256=pins["custody"], template_pin=pins["template"])


class ConditionalCandidateTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Fixture()

    def rejects_before_any_call(self, **kwargs):
        forward = Mock(return_value=(1.0, -1.0, 1, .1))
        with self.assertRaises(ValueError):
            self.fixture.call(forward, **kwargs)
        forward.assert_not_called()

    def test_208_independent_forwards_preserve_every_original_extraction_byte(self):
        f = self.fixture
        forward = Mock(return_value=(0.0, .001, 29, .125))
        result, receipt = f.call(forward)
        self.assertEqual(forward.call_count, 208)
        self.assertEqual(len({c.args[0] for c in forward.call_args_list}), 1)
        self.assertEqual(receipt["native_forward_count"], 208)
        self.assertEqual(receipt["candidate_csv_sha256"], sha(result))
        self.assertEqual(receipt["qualification_false_approvals"], 1)
        self.assertEqual(result, f.focused.replace(b",not_pay\n", b",pay\n"))
        decoded = list(csv.DictReader(io.StringIO(result.decode("utf-8"), newline="")))
        self.assertEqual([r["id"] for r in decoded], f.ids[:200])
        self.assertTrue(all(r["extraction"].encode() == f.printed.encode() for r in decoded))
        expected_prompt = ("Using the printed invoice fields and available register evidence, choose pay or hold.\n"
                           + native.canonical({"printed": f.extraction, "registry": f.lookup}).decode() + "\nDecision:")
        self.assertEqual(forward.call_args_list[0].args[0], expected_prompt)
        for group in ("test200", "controls8"):
            rows = receipt["cohorts"][group]
            sources = f.packet["cohorts"][group]
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in sources])
            for row, src in zip(rows, sources):
                self.assertEqual((row["source_record_sha256"], row["extraction_utf8_sha256"]),
                                 (src["source_record_sha256"], src["extraction_utf8_sha256"]))
                self.assertEqual((row["prompt_sha256"], row["raw"], row["adapter"]),
                                 (sha(expected_prompt), "not_pay", "pay"))

    def test_native_prompt_matches_the_frozen_8_plus_24_validator(self):
        f = self.fixture
        cases = [{"case_sha256": sha(f"fictional comparison {i}"), "extraction": f.extraction, "lookup": f.lookup}
                 for i in range(32)]
        packet = {"format": "foster-one-focused-input-v1", "model": native.MODEL, "revision": native.REVISION,
                  "adapter_sha256": native.WEIGHTS, "cohorts": {"corrected8": cases[:8], "focused24": cases[8:]}}
        raw = native.canonical(packet)
        historical = native.checked_input(raw, sha(raw))["focused24"][0][1]
        self.assertEqual(candidate.head_prompt(f.printed, f.lookup), historical)
        forward = Mock(return_value=(1.0, 0.0, 12, .1))
        result, receipt = f.call(forward)
        self.assertEqual(result, f.focused)
        self.assertEqual(receipt["cohorts"]["test200"][0]["raw"], "pay")
        self.assertEqual(receipt["cohorts"]["test200"][0]["adapter"], "not_pay")
        self.assertTrue(all(call.args == (historical,) for call in forward.call_args_list))

    def test_original_crlf_and_quoted_disposition_cell_are_kept(self):
        f = self.fixture
        f.focused = f.focused.replace(b",not_pay\n", b',"not_pay"\n').replace(b"\n", b"\r\n")
        f.packet["focused_csv_sha256"] = sha(f.focused)
        f.custody["focused_csv_sha256"] = sha(f.focused)
        result, receipt = f.call(Mock(return_value=(0.0, 1.0, 12, .1)))
        self.assertEqual(result, f.focused.replace(b',"not_pay"\r\n', b',"pay"\r\n'))
        self.assertEqual(receipt["candidate_csv_sha256"], sha(result))

    def test_source_and_independent_authority_pins(self):
        for field in ("input", "authority", "gate", "template", "custody"):
            with self.subTest(field=field):
                self.rejects_before_any_call(bad_pin=field)
        for field in ("format", "action", "input_sha256", "qualification_sha256", "focused_seal_sha256", "source_custody_sha256",
                      "model", "revision", "adapter_sha256"):
            with self.subTest(authority_field=field):
                self.rejects_before_any_call(grant_changes={field: sha("other grant")})

    def test_failed_scientific_gate_and_false_approval_count_substitution(self):
        self.fixture.score = scored_fixture(payable_rescues=1)
        self.assertFalse(self.fixture.score["focused24_contest_criterion"]["contest_criterion_passed"])
        self.rejects_before_any_call()
        self.fixture.score = scored_fixture()
        self.fixture.score["focused24_contest_criterion"]["false_approvals"] = 0
        self.rejects_before_any_call()

    def test_manifest_order_and_duplicate_case_even_across_cohorts(self):
        cohorts = self.fixture.packet["cohorts"]
        rows = cohorts["test200"]
        rows[0], rows[1] = rows[1], rows[0]
        self.rejects_before_any_call()
        rows[0], rows[1] = rows[1], rows[0]
        cohorts["controls8"][-1]["id"] = rows[0]["id"]
        self.rejects_before_any_call()

    def test_unbound_extraction_and_additional_organizer_fields(self):
        rows = self.fixture.packet["cohorts"]["controls8"]
        rows[-1]["extraction_utf8_sha256"] = sha("fictional alteration")
        self.rejects_before_any_call()
        rows[-1]["extraction_utf8_sha256"] = sha(self.fixture.printed)
        rows[-1]["lookup"]["label"] = "pay"
        self.rejects_before_any_call()
        del rows[-1]["lookup"]["label"]
        rows[-1]["unexpected_target"] = "not_pay"
        self.rejects_before_any_call()

    def test_changed_registry_fails_against_independent_original_record_custody(self):
        row = self.fixture.packet["cohorts"]["controls8"][-1]
        bound = self.fixture.custody["cohorts"]["controls8"][-1]
        self.assertEqual(row["source_record_sha256"], bound["source_record_sha256"])
        row["lookup"]["blacklist_match"] = True
        self.assertNotEqual(sha(native.canonical(row["lookup"])), bound["lookup_sha256"])
        self.rejects_before_any_call()

    def test_wrong_csv_bytes_or_template_order_rejected_even_with_new_manifest_digest(self):
        f = self.fixture
        f.focused = f.focused.replace(b",not_pay\n", b",pay\n", 1)
        self.rejects_before_any_call()
        f.packet["focused_csv_sha256"] = sha(f.focused)
        f.custody["focused_csv_sha256"] = sha(f.focused)
        f.template = csv_bytes((doc, "", "") for doc in reversed(f.ids[:200]))
        f.packet["template_sha256"] = sha(f.template)
        f.custody["template_sha256"] = sha(f.template)
        self.rejects_before_any_call()


@unittest.skipUnless(sys.platform.startswith("linux"), "exercise the managed Linux publication and CLI path")
class CandidatePublicationTests(unittest.TestCase):
    def test_directory_publish_is_complete_and_existing_targets_survive(self):
        with tempfile.TemporaryDirectory() as scratch:
            parent = Path(scratch)
            source, destination = parent / "staged-a", parent / "published-a"
            source.mkdir()
            artifacts = {"candidate.csv": b"invented-output\n", "receipt.json": b'{"synthetic":true}\n'}
            for name, data in artifacts.items():
                (source / name).write_bytes(data)
            candidate.publish_directory(source, destination)
            self.assertFalse(source.exists())
            self.assertEqual({name: (destination / name).read_bytes() for name in artifacts}, artifacts)

            for kind in ("directory", "file"):
                with self.subTest(kind=kind):
                    staged, existing = parent / ("staged-" + kind), parent / ("existing-" + kind)
                    staged.mkdir()
                    for name, data in artifacts.items():
                        (staged / name).write_bytes(data)
                    if kind == "directory":
                        existing.mkdir()
                    else:
                        existing.write_bytes(b"other authorized output\n")
                    original_inode = existing.stat().st_ino
                    with self.assertRaises(OSError):
                        candidate.publish_directory(staged, existing)
                    self.assertEqual(existing.stat().st_ino, original_inode)
                    self.assertEqual({name: (staged / name).read_bytes() for name in artifacts}, artifacts)
                    if kind == "directory":
                        self.assertEqual(list(existing.iterdir()), [])
                    else:
                        self.assertEqual(existing.read_bytes(), b"other authorized output\n")
            absent, unpublished = parent / "missing-source", parent / "unpublished"
            with self.assertRaises(OSError):
                candidate.publish_directory(absent, unpublished)
            self.assertFalse(unpublished.exists())

    def test_cli_sanitizes_missing_and_corrupted_pinned_sibling(self):
        with tempfile.TemporaryDirectory(prefix="fictional-sensitive-path-") as scratch:
            folder = Path(scratch)
            program = folder / "candidate.py"
            program.write_bytes(Path(candidate.__file__).read_bytes())
            for kind in ("missing", "corrupt"):
                with self.subTest(kind=kind):
                    if kind == "corrupt":
                        (folder / "native.py").write_text("# fictional wrong digest\n", encoding="utf-8")
                    proc = subprocess.run([sys.executable, "-I", "-B", str(program), "--help"],
                                          capture_output=True, check=False)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertEqual(proc.stdout, b"")
                    self.assertEqual(json.loads(proc.stderr.decode()), {"status": "failed", "phase": "conditional_candidate"})
                    self.assertNotIn(scratch.encode(), proc.stderr)


if __name__ == "__main__":
    unittest.main()
