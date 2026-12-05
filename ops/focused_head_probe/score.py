"""Score the sealed 8+24 Foster-One diagnostic. Use --help for the file and pin arguments.

The operator supplies independently authenticated forecast, input, roster and truth SHA-256s.
The roster is compact, key-sorted JSON mapping cohort names to sorted case SHA-256 lists.
Successful stdout is aggregate JSON. No case, supplier, prompt or row-level outcome is printed.
"""
import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from collections import Counter
from fractions import Fraction


MODEL = "swiss-ai/Apertus-v1.5-8B"
REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
ADAPTER = "4f0034171203ac9eee497b414473ac1ae2af77d9fb94eb4a50713474e918601f"
# The two focused arms' sealed official aggregate scores; all three dispositions use the same extraction.
EXTRACTION = {"corrected8": Fraction(53, 80), "focused24": Fraction(1169, 1560)}
CLASS_COUNTS = {"corrected8": {"pay": 4, "not_pay": 4}, "focused24": {"pay": 3, "not_pay": 21}}
METHODS = ("all_hold", "raw", "adapter")
CONTRASTS = (("raw", "all_hold"), ("adapter", "all_hold"), ("adapter", "raw"))
SHA = re.compile(r"[0-9a-f]{64}")
FRACTION_GATE = Fraction(1, 40)


class Rejected(ValueError):
    """Only fixed error codes may reach the caller."""


def require(ok, code):
    if not ok:
        raise Rejected(code)


def is_pin(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def read_verified(path, digest):
    require(is_pin(digest), "invalid_expected_digest")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 4_000_000, "invalid_artifact")
        raw = source.read(info.st_size + 1)
    require(len(raw) == info.st_size and hashlib.sha256(raw).hexdigest() == digest, "bad_artifact_digest")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)


def roster_digest(cohorts):
    roster = {name: sorted(r["case_sha256"] for r in rows) for name, rows in cohorts.items()}
    raw = json.dumps(roster, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def check_cohorts(blob, row_keys):
    require(type(blob) is dict and set(blob) == CLASS_COUNTS.keys(), "wrong_cohorts")
    seen = set()
    for name, rows in blob.items():
        require(type(rows) is list and len(rows) == sum(CLASS_COUNTS[name].values()), "wrong_count")
        for row in rows:
            require(type(row) is dict and set(row) == row_keys, "wrong_row_schema")
            case = row["case_sha256"]
            require(is_pin(case) and case not in seen, "wrong_case_scope")
            seen.add(case)


def check_forecast(value, input_digest, expected_roster):
    keys = {"format", "input_sha256", "model", "revision", "adapter_sha256", "cohorts",
            "native_forward_count", "forward_seconds", "prompt_tokens"}
    require(type(value) is dict and set(value) == keys, "bad_forecast_schema")
    require(value["format"] == "foster-one-focused-predictions-v1", "wrong_forecast_format")
    require((value["model"], value["revision"], value["adapter_sha256"]) == (MODEL, REVISION, ADAPTER),
            "wrong_model")
    require(is_pin(input_digest) and value["input_sha256"] == input_digest, "wrong_input")
    cohorts = value["cohorts"]
    check_cohorts(cohorts, {"case_sha256", "prompt_sha256", "raw", "adapter"})
    require(is_pin(expected_roster) and roster_digest(cohorts) == expected_roster, "wrong_roster")
    by_prompt = {}
    for rows in cohorts.values():
        for row in rows:
            prompt, decisions = row["prompt_sha256"], (row["raw"], row["adapter"])
            require(is_pin(prompt) and all(d in ("pay", "not_pay") for d in decisions), "bad_forecast_row")
            require(by_prompt.setdefault(prompt, decisions) == decisions, "inconsistent_shared_forward")
    count, seconds, tokens = (value[k] for k in ("native_forward_count", "forward_seconds", "prompt_tokens"))
    require(type(count) is int and count == len(by_prompt), "wrong_forward_count")
    require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0, "bad_forward_duration")
    require(type(tokens) is int and count <= tokens <= 3072 * count, "bad_token_count")


def join_truth(value, forecast, expected_roster):
    require(type(value) is dict and set(value) == {"format", "cohorts"}
            and value["format"] == "foster-one-focused-truth-v1", "wrong_truth_schema")
    truth = value["cohorts"]
    check_cohorts(truth, {"case_sha256", "supplier_sha256", "label"})
    require(roster_digest(truth) == expected_roster, "wrong_truth_roster")
    joined = {}
    for name, refs in truth.items():
        by_case = {r["case_sha256"]: r for r in forecast[name]}
        suppliers = [r["supplier_sha256"] for r in refs]
        unknown_suppliers = name == "corrected8" and all(s is None for s in suppliers)
        require(unknown_suppliers or all(is_pin(s) for s in suppliers), "wrong_supplier_identity")
        require(all(r["label"] in ("pay", "not_pay") for r in refs), "wrong_reference")
        require(Counter(r["label"] for r in refs) == CLASS_COUNTS[name], "wrong_truth_class_counts")
        if name == "focused24":
            require(len(set(suppliers)) == 24, "wrong_supplier_count")
        joined[name] = [dict(by_case[r["case_sha256"]], **r, all_hold="not_pay") for r in refs]
    return joined


def ratio(value):
    return {"value": float(value), "fraction": [value.numerator, value.denominator]}


def counts(rows, method):
    return Counter((r["label"], r[method]) for r in rows)


def class_recalls(confusion):
    pay, hold = "pay", "not_pay"
    pay_recall = Fraction(confusion[pay, pay], confusion[pay, pay] + confusion[pay, hold])
    hold_recall = Fraction(confusion[hold, hold], confusion[hold, hold] + confusion[hold, pay])
    return pay_recall, hold_recall


def balanced(confusion):
    return sum(class_recalls(confusion)) / 2


def metrics(rows, method, extraction):
    confusion = counts(rows, method)
    pay_recall, hold_recall = class_recalls(confusion)
    ba = (pay_recall + hold_recall) / 2
    return {"correct_approvals": confusion["pay", "pay"], "false_holds": confusion["pay", "not_pay"],
            "false_approvals": confusion["not_pay", "pay"], "correct_holds": confusion["not_pay", "not_pay"],
            "payable_recall": ratio(pay_recall), "hold_recall": ratio(hold_recall),
            "balanced_accuracy": ratio(ba), "extraction_times_balanced_accuracy": ratio(extraction * ba)}


def paired(rows, candidate, reference, extraction):
    gain = balanced(counts(rows, candidate)) - balanced(counts(rows, reference))
    changes = Counter((r["label"], r[candidate] == r["label"]) for r in rows if r[candidate] != r[reference])
    return {"recovered_payables": changes["pay", True], "new_false_holds": changes["pay", False],
            "removed_false_approvals": changes["not_pay", True], "new_false_approvals": changes["not_pay", False],
            "balanced_accuracy_delta": ratio(gain), "product_delta": ratio(extraction * gain)}


def gate(rows, cohort_report):
    differences = []
    for supplier in {row["supplier_sha256"] for row in rows}:
        kept = [r for r in rows if r["supplier_sha256"] != supplier]
        differences.append(balanced(counts(kept, "adapter")) - balanced(counts(kept, "all_hold")))
    gain = cohort_report["paired"]["adapter_minus_all_hold"]
    checks = {"at_least_two_of_three_payables_recovered": gain["recovered_payables"] >= 2,
              "product_gain_at_least_0_025": Fraction(*gain["product_delta"]["fraction"]) >= FRACTION_GATE,
              "positive_BA_gain_after_each_supplier_omission": all(x > 0 for x in differences)}
    return {"reference": "all_hold", "checks": checks, "contest_criterion_passed": all(checks.values()),
            "supplier_omissions": len(differences), "positive_omissions": sum(x > 0 for x in differences),
            "minimum_omission_BA_gain": ratio(min(differences)),
            "maximum_omission_BA_gain": ratio(max(differences)),
            "false_approvals": cohort_report["methods"]["adapter"]["false_approvals"],
            "scope": "descriptive historical contest comparison; payment operations were not evaluated"}


def evaluate(forecast_path, forecast_sha, input_sha, roster_sha, truth_path, truth_sha):
    forecast = read_verified(forecast_path, forecast_sha)
    check_forecast(forecast, input_sha, roster_sha)
    truth = read_verified(truth_path, truth_sha)
    joined = join_truth(truth, forecast["cohorts"], roster_sha)
    result = {"format": "foster-one-focused-score-v1", "predictions_sha256": forecast_sha,
              "input_sha256": input_sha, "roster_sha256": roster_sha, "truth_sha256": truth_sha,
              "model": MODEL, "revision": REVISION, "adapter_sha256": ADAPTER,
              "native_forward_count": forecast["native_forward_count"], "cohorts": {}}
    for name, rows in joined.items():
        extraction = EXTRACTION[name]
        suppliers = {r["supplier_sha256"] for r in rows}
        report = {"invoices": len(rows), "suppliers": None if suppliers == {None} else len(suppliers),
                  "previously_known_class_counts": CLASS_COUNTS[name], "fixed_extraction": ratio(extraction),
                  "methods": {m: metrics(rows, m, extraction) for m in METHODS},
                  "paired": {f"{a}_minus_{b}": paired(rows, a, b, extraction) for a, b in CONTRASTS}}
        result["cohorts"][name] = report
    result["focused24_contest_criterion"] = gate(joined["focused24"], result["cohorts"]["focused24"])
    return result


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise Rejected("invalid_arguments")


def main(argv=None):
    try:
        cli = SafeParser(description=__doc__)
        for name in ("predictions", "predictions-sha256", "input-sha256", "roster-sha256", "truth", "truth-sha256"):
            cli.add_argument("--" + name, required=True)
        args = cli.parse_args(argv)
        result = evaluate(args.predictions, args.predictions_sha256, args.input_sha256, args.roster_sha256,
                          args.truth, args.truth_sha256)
        print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
        return 0
    except Rejected as error:
        print("scoring rejected " + str(error), file=sys.stderr)
    except (ValueError, TypeError, OSError, OverflowError, RecursionError):
        print("scoring rejected invalid_artifact_or_io", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
