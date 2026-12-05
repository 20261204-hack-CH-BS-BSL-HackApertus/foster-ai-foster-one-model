"""Conditionally replace focused invoice dispositions using the released Foster-One T4 head."""
import csv
import ctypes
import fcntl
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType


NATIVE_SHA = "2282001cd49915805e0da8a74b819df095f0364886b840616fe2ffb29d03d557"
TEMPLATE = "caba05cbbbdbe6f144b81480ea1970fa0ce3b8f83f49daac78b6383c44bbe747"
COLUMNS = ["id", "extraction", "disposition"]
DOC = re.compile(r"doc-[a-f0-9]{12}\Z")
LIMIT = 8 << 20
DECISIONS = {"pay", "not_pay"}


def load_pinned_native():
    source = Path(__file__).absolute().with_name("native.py")
    if source.resolve(strict=True) != source:
        raise ValueError("invalid native source")
    verified = source.read_bytes()
    if hashlib.sha256(verified).hexdigest() != NATIVE_SHA:
        raise ValueError("registered native source differs")
    # Run exactly the bytes just verified, including in an image with preexisting Python bytecode caches.
    module = ModuleType("foster_one_registered_native")
    exec(compile(verified, "<verified-foster-one-native>", "exec"), module.__dict__)
    return module


try:
    native = load_pinned_native()
except Exception:
    if __name__ == "__main__":
        print('{"status":"failed","phase":"conditional_candidate"}', file=sys.stderr)
        raise SystemExit(1) from None
    raise ValueError("registered native source unavailable") from None


def pin(value):
    return isinstance(value, str) and native.HEX.fullmatch(value) is not None


def bound_json(data, sha):
    native.require(isinstance(data, bytes) and 0 < len(data) <= LIMIT and pin(sha) and native.digest(data) == sha,
                   "invalid sealed JSON")
    return json.loads(data.decode("utf-8"), object_pairs_hook=native.unique_keys)


def bound_model(data):
    return (data.get("model"), data.get("revision"), data.get("adapter_sha256")) == (native.MODEL, native.REVISION, native.WEIGHTS)


def qualification(report):
    native.require(report["format"] == "foster-one-focused-score-v1" and bound_model(report) and
                   all(pin(report[k]) for k in ("predictions_sha256", "input_sha256", "roster_sha256", "truth_sha256")) and
                   type(report["native_forward_count"]) is int and 1 <= report["native_forward_count"] <= 32 and
                   native.exact_keys(report["cohorts"], {"corrected8", "focused24"}), "wrong qualification report")
    panel = report["cohorts"]["focused24"]
    native.require(panel["invoices"] == panel["suppliers"] == 24 and panel["previously_known_class_counts"] == {"pay": 3, "not_pay": 21} and
                   Fraction(*panel["fixed_extraction"]["fraction"]) == Fraction(1169, 1560), "wrong qualification cohort")
    metrics = panel["methods"]["adapter"]
    tp, fn, fp, tn = (metrics[k] for k in ("correct_approvals", "false_holds", "false_approvals", "correct_holds"))
    native.require(all(type(n) is int and n >= 0 for n in (tp, fn, fp, tn)) and tp + fn == 3 and fp + tn == 21,
                   "invalid qualification confusion")
    gain = (Fraction(tp, 3) - Fraction(fp, 21)) / 2
    product_gain = Fraction(1169, 1560) * gain
    paired = panel["paired"]["adapter_minus_all_hold"]
    # One invoice per supplier on this panel, so its entire omission distribution follows from these four counts.
    omissions = []
    for n, true_pay, predicted_pay in ((tp, 1, 1), (fn, 1, 0), (fp, 0, 1), (tn, 0, 0)):
        if n:
            omitted_gain = (Fraction(tp - true_pay * predicted_pay, 3 - true_pay) -
                            Fraction(fp - (1 - true_pay) * predicted_pay, 21 - (1 - true_pay))) / 2
            omissions.extend([omitted_gain] * n)
    gate = report["focused24_contest_criterion"]
    checks = {"at_least_two_of_three_payables_recovered", "product_gain_at_least_0_025", "positive_BA_gain_after_each_supplier_omission"}
    native.require(gate["reference"] == "all_hold" and gate["contest_criterion_passed"] is True and
                   native.exact_keys(gate["checks"], checks) and all(value is True for value in gate["checks"].values()) and
                   gate["supplier_omissions"] == gate["positive_omissions"] == len(omissions) == 24 and
                   gate["false_approvals"] == fp and paired["recovered_payables"] == tp and paired["new_false_approvals"] == fp and
                   Fraction(*paired["balanced_accuracy_delta"]["fraction"]) == gain and
                   Fraction(*paired["product_delta"]["fraction"]) == product_gain and
                   Fraction(*gate["minimum_omission_BA_gain"]["fraction"]) == min(omissions) and
                   Fraction(*gate["maximum_omission_BA_gain"]["fraction"]) == max(omissions) and
                   tp >= 2 and product_gain >= Fraction(1, 40) and min(omissions) > 0, "contest diagnostic did not qualify")
    return fp


def csv_records(raw):
    native.require(isinstance(raw, bytes) and 0 < len(raw) <= LIMIT and b"\r" not in raw.replace(b"\r\n", b""), "invalid CSV bytes")
    physical = io.BytesIO(raw).readlines()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    start = 0
    records = []
    for cells in reader:
        native.require(len(cells) == len(COLUMNS), "wrong CSV width")
        records.append((cells, b"".join(physical[start:reader.line_num])))
        start = reader.line_num
    native.require(start == len(physical) and len(records) == 201 and records[0][0] == COLUMNS, "unexpected template or coverage")
    return records


def head_prompt(extraction_utf8, flags):
    printed = json.loads(extraction_utf8, object_pairs_hook=native.unique_keys)
    native.require(native.exact_keys(printed, native.FIELD_KEYS) and native.exact_keys(printed["issuer"], {"name", "uid", "address"}) and
                   native.exact_keys(printed["issuer"]["address"], native.ADDRESS_KEYS) and
                   native.exact_keys(printed["payment"], {"reference", "iban"}), "unrecognized invoice structure")
    text = [printed[k] for k in ("number", "issued_on", "due_on", "currency")]
    text += [printed["issuer"]["name"], printed["issuer"]["uid"]]
    text += list(printed["issuer"]["address"].values()) + list(printed["payment"].values())
    native.require(all(value is None or isinstance(value, str) for value in text), "invalid printed text")
    for value in (printed["subtotal"], printed["total"]):
        native.require(value is None or type(value) in (str, int) or (type(value) is float and math.isfinite(value)), "invalid printed amount")
    native.require(native.exact_keys(flags, native.FLAGS | {"vendor_match_count", "blacklist_match"}) and
                   type(flags["vendor_match_count"]) is int and flags["vendor_match_count"] >= 0 and
                   type(flags["blacklist_match"]) is bool and all(flags[k] is None or type(flags[k]) is bool for k in native.FLAGS),
                   "invalid as-of registry flags")
    payload = native.canonical({"printed": printed, "registry": flags}).decode("utf-8")
    prompt = "Using the printed invoice fields and available register evidence, choose pay or hold.\n" + payload + "\nDecision:"
    native.require(len(prompt.encode("utf-8")) <= 24576, "prompt exceeds the published training limit")
    return prompt


def split_disposition(record, decision):
    end = b"\r\n" if record.endswith(b"\r\n") else b"\n" if record.endswith(b"\n") else b""
    line = record[:-len(end)] if end else record
    prefix, comma, tail = line.rpartition(b",")
    old = decision.encode("ascii")
    native.require(comma and (tail == old or tail == b'"' + old + b'"'), "unrecognized physical disposition cell")
    quote = b'"' if tail.startswith(b'"') else b""
    return prefix + comma + quote, quote + end


def forecast(input_bytes, expected_input_sha256, focused_csv_bytes, template_bytes, authority_bytes,
             expected_authority_sha256, gate_bytes, expected_gate_sha256, forward, *, source_custody_bytes,
             expected_custody_sha256, template_pin=TEMPLATE):
    auth = bound_json(authority_bytes, expected_authority_sha256)
    native.require(native.exact_keys(auth, {"format", "action", "input_sha256", "qualification_sha256", "focused_seal_sha256", "source_custody_sha256", "model", "revision", "adapter_sha256"}) and
                   auth["format"] == "foster-one-focused-candidate-authority-v1" and auth["action"] == "run_208_native_forecasts" and bound_model(auth) and
                   auth["input_sha256"] == expected_input_sha256 and auth["qualification_sha256"] == expected_gate_sha256 and
                   auth["source_custody_sha256"] == expected_custody_sha256 and pin(auth["focused_seal_sha256"]), "missing exact owner authorization")
    false_approvals = qualification(bound_json(gate_bytes, expected_gate_sha256))
    packet = bound_json(input_bytes, expected_input_sha256)
    native.require(native.exact_keys(packet, {"format", "model", "revision", "adapter_sha256", "focused_seal_sha256", "focused_csv_sha256", "template_sha256", "cohorts"}) and
                   packet["format"] == "foster-one-focused-candidate-input-v1" and bound_model(packet) and
                   packet["focused_seal_sha256"] == auth["focused_seal_sha256"] and
                   packet["focused_csv_sha256"] == native.digest(focused_csv_bytes) and packet["template_sha256"] == native.digest(template_bytes) == template_pin and
                   native.exact_keys(packet["cohorts"], {"test200", "controls8"}), "focused source binding mismatch")
    # A separate custodian checks the actual private source checkpoint bytes under the final focused seal.
    # Its authenticated map binds every projected input to the original extraction and recomputed as-of registry.
    custody = bound_json(source_custody_bytes, expected_custody_sha256)
    native.require(native.exact_keys(custody, {"format", "status", "focused_seal_sha256", "focused_csv_sha256", "template_sha256", "cohorts"}) and
                   custody["format"] == "foster-one-focused-candidate-custody-v1" and custody["status"] == "verified" and
                   all(custody[k] == packet[k] for k in ("focused_seal_sha256", "focused_csv_sha256", "template_sha256")) and
                   native.exact_keys(custody["cohorts"], {"test200", "controls8"}), "invalid independent source custody")
    template, original = csv_records(template_bytes), csv_records(focused_csv_bytes)
    prepared, seen_ids, seen_sources = {}, set(), set()
    for cohort, count in (("test200", 200), ("controls8", 8)):
        rows = packet["cohorts"][cohort]
        certified = custody["cohorts"][cohort]
        native.require(isinstance(rows, list) and isinstance(certified, list) and len(rows) == len(certified) == count, "candidate scope mismatch")
        prepared[cohort] = []
        for index, row in enumerate(rows, 1):
            fields = {"id", "source_record_sha256", "extraction_utf8_sha256", "lookup"}
            if cohort == "controls8":
                fields.add("extraction_utf8")
            native.require(native.exact_keys(row, fields) and isinstance(row["id"], str) and DOC.fullmatch(row["id"]) and
                           row["id"] not in seen_ids and pin(row["source_record_sha256"]) and row["source_record_sha256"] not in seen_sources,
                           "invalid or duplicate source record")
            seen_ids.add(row["id"])
            seen_sources.add(row["source_record_sha256"])
            cells = None
            if cohort == "test200":
                (doc, printed, decision), physical = original[index]
                native.require(template[index][0] == [doc, "", ""] and doc == row["id"] and decision in DECISIONS,
                               "template order or focused decision mismatch")
                cells = split_disposition(physical, decision)
            else:
                printed = row["extraction_utf8"]
            native.require(isinstance(printed, str) and native.digest(printed.encode("utf-8")) == row["extraction_utf8_sha256"],
                           "printed field bytes differ from source")
            native.require(certified[index - 1] == {"id": row["id"], "source_record_sha256": row["source_record_sha256"],
                           "extraction_utf8_sha256": row["extraction_utf8_sha256"], "lookup_sha256": native.digest(native.canonical(row["lookup"]))},
                           "case or registry differs from independent source custody")
            prepared[cohort].append((row, head_prompt(printed, row["lookup"]), cells))

    records = [original[0][1]]
    evidence = {"format": "foster-one-focused-candidate-predictions-v1", "input_sha256": expected_input_sha256,
                "qualification_sha256": expected_gate_sha256, "authority_sha256": expected_authority_sha256, "source_custody_sha256": expected_custody_sha256,
                "focused_seal_sha256": auth["focused_seal_sha256"], "focused_csv_sha256": packet["focused_csv_sha256"],
                "template_sha256": template_pin, "model": native.MODEL, "revision": native.REVISION, "adapter_sha256": native.WEIGHTS,
                "qualification_false_approvals": false_approvals, "native_forward_count": 0,
                "forward_seconds": 0.0, "prompt_tokens": 0, "cohorts": {}}
    for cohort, rows in prepared.items():
        evidence["cohorts"][cohort] = []
        for row, prompt, cells in rows:
            # A separate cache per row enforces the tournament's one native call per accepted source record.
            paired = native.predict({cohort: [(row["source_record_sha256"], prompt)]}, expected_input_sha256, forward)
            native.require(paired["native_forward_count"] == 1, "missing native forward")
            outcome = paired["cohorts"][cohort][0]
            evidence["cohorts"][cohort].append({"id": row["id"], "source_record_sha256": row["source_record_sha256"],
                                               "extraction_utf8_sha256": row["extraction_utf8_sha256"],
                                               "prompt_sha256": outcome["prompt_sha256"], "raw": outcome["raw"], "adapter": outcome["adapter"]})
            evidence["native_forward_count"] += 1
            evidence["forward_seconds"] += paired["forward_seconds"]
            evidence["prompt_tokens"] += paired["prompt_tokens"]
            if cells:
                records.append(cells[0] + outcome["adapter"].encode("ascii") + cells[1])
    candidate = b"".join(records)
    verify = csv_records(candidate)
    native.require(all(new[0][:2] == old[0][:2] and new[0][2] == decision["adapter"] for new, old, decision in
                       zip(verify[1:], original[1:], evidence["cohorts"]["test200"], strict=True)), "candidate byte audit failed")
    evidence["candidate_csv_sha256"] = native.digest(candidate)
    return candidate, evidence


def publish_directory(staged, target):
    # Ubuntu renameat2 publishes the complete pair atomically and preserves even a preexisting empty destination.
    if not sys.platform.startswith("linux"):
        raise RuntimeError("atomic publication requires the Linux runtime")
    staged_fd = os.open(staged, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(staged_fd)
    finally:
        os.close(staged_fd)
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(staged), -100, os.fsencode(target), 1) != 0:
        raise OSError(ctypes.get_errno(), "atomic candidate publication failed")


def main(argv=None):
    try:
        parser = native.SafeParser(description=__doc__)
        for name in ("input", "focused-csv", "template", "authority", "qualification", "source-custody", "snapshot", "adapter", "output"):
            parser.add_argument("--" + name, type=Path, required=True)
        for name in ("input-sha256", "authority-sha256", "qualification-sha256", "source-custody-sha256"):
            parser.add_argument("--" + name, required=True)
        args = parser.parse_args(argv)
        target = native.output_target(args.output)
        with native.quiet_native(), tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            private = Path(scratch) / "sealed"
            private.mkdir(mode=0o700)
            model_forward = None

            def forward(prompt):
                nonlocal model_forward
                if model_forward is None:
                    model_forward = native.load_forward(args.snapshot, args.adapter)
                return model_forward(prompt)

            # The output parent is the operator's private run directory. A second candidate invocation must not duplicate native calls.
            directory_fd = os.open(target.parent, os.O_DIRECTORY | os.O_RDONLY)
            try:
                fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                native.output_target(target)
                csv_bytes, evidence = forecast(native.read_checked(args.input, LIMIT, args.input_sha256), args.input_sha256,
                                               native.read_checked(args.focused_csv, LIMIT), native.read_checked(args.template, LIMIT, TEMPLATE),
                                               native.read_checked(args.authority, LIMIT, args.authority_sha256), args.authority_sha256,
                                               native.read_checked(args.qualification, LIMIT, args.qualification_sha256), args.qualification_sha256, forward,
                                               source_custody_bytes=native.read_checked(args.source_custody, LIMIT, args.source_custody_sha256),
                                               expected_custody_sha256=args.source_custody_sha256)
                receipt = native.canonical(evidence)
                for name, data in (("candidate.csv", csv_bytes), ("receipt.json", receipt)):
                    fd = os.open(private / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(fd, "wb") as output:
                        output.write(data)
                        output.flush()
                        os.fsync(output.fileno())
                publish_directory(private, target)
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        print(json.dumps({"status": "sealed", "test_rows": 200, "control_rows": 8, "native_forwards": 208,
                          "candidate_sha256": evidence["candidate_csv_sha256"], "receipt_sha256": native.digest(receipt)}))
        return 0
    except Exception:
        print('{"status":"failed","phase":"conditional_candidate"}', file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
