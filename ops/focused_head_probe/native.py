"""Probe the released Foster-One T4 head against two sealed sets of printed evidence."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile


MODEL = "swiss-ai/Apertus-v1.5-8B"
REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
WEIGHTS = "4f0034171203ac9eee497b414473ac1ae2af77d9fb94eb4a50713474e918601f"
SPEC = "d89f89278fda3ac31eaf2433973ce38a55cd1fac476508a33cc1fb4b809f6612"
ADAPTATION_SOURCE = "abb082801e8767f8f156e0bea09fdd45fbc6de1676a8bc0b66e77b67822fbc08"
SNAPSHOT_MANIFEST = "267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4"
COHORTS = {"corrected8": 8, "focused24": 24}
HEX = re.compile(r"[a-f0-9]{64}\Z")
MAX_INPUT = 2 << 20
FLAGS = {"printed_name_matches_vendor", "printed_uid_matches_vendor", "printed_iban_matches_vendor", "paid_before_invoice_issue"}
FIELD_KEYS = {"number", "issued_on", "due_on", "currency", "subtotal", "total", "issuer", "payment"}
ADDRESS_KEYS = {"city", "country", "house_number", "street", "zip"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def unique_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def exact_keys(value, keys):
    return isinstance(value, dict) and value.keys() == keys


def checked_input(raw, expected_sha256):
    require(isinstance(raw, bytes) and 0 < len(raw) <= MAX_INPUT and digest(raw) == expected_sha256,
            "input digest or length mismatch")
    packet = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)
    require(exact_keys(packet, {"format", "model", "revision", "adapter_sha256", "cohorts"}) and
            packet["format"] == "foster-one-focused-input-v1" and packet["model"] == MODEL and
            packet["revision"] == REVISION and packet["adapter_sha256"] == WEIGHTS and
            exact_keys(packet["cohorts"], COHORTS.keys()), "input experiment binding mismatch")
    seen = set()
    prepared = {}
    for cohort, count in COHORTS.items():
        rows = packet["cohorts"][cohort]
        require(isinstance(rows, list) and len(rows) == count, "cohort size mismatch")
        prepared[cohort] = []
        for row in rows:
            require(exact_keys(row, {"case_sha256", "extraction", "lookup"}), "unexpected case fields")
            case = row["case_sha256"]
            require(isinstance(case, str) and HEX.fullmatch(case) and case not in seen, "invalid or repeated case")
            seen.add(case)
            printed, flags = row["extraction"], row["lookup"]
            require(exact_keys(printed, FIELD_KEYS) and exact_keys(printed["issuer"], {"name", "uid", "address"}) and
                    exact_keys(printed["issuer"]["address"], ADDRESS_KEYS) and
                    exact_keys(printed["payment"], {"reference", "iban"}), "unexpected printed-field layout")
            text_fields = [printed[k] for k in ("number", "issued_on", "due_on", "currency")]
            text_fields.extend([printed["issuer"]["name"], printed["issuer"]["uid"]])
            text_fields.extend(printed["issuer"]["address"].values())
            text_fields.extend(printed["payment"].values())
            require(all(value is None or isinstance(value, str) for value in text_fields), "invalid printed text")
            for value in (printed["subtotal"], printed["total"]):
                require(value is None or isinstance(value, str) or type(value) is int or
                        (type(value) is float and math.isfinite(value)), "invalid printed amount")
            require(exact_keys(flags, FLAGS | {"vendor_match_count", "blacklist_match"}) and
                    type(flags["vendor_match_count"]) is int and flags["vendor_match_count"] >= 0 and
                    type(flags["blacklist_match"]) is bool and all(flags[k] is None or type(flags[k]) is bool for k in FLAGS),
                    "invalid as-of lookup")
            evidence = canonical({"printed": printed, "registry": flags}).decode("utf-8")
            prompt = "Using the printed invoice fields and available register evidence, choose pay or hold.\n" + evidence + "\nDecision:"
            require(len(prompt.encode("utf-8")) <= 24576, "prompt exceeds trained profile")
            prepared[cohort].append((case, prompt))
    return prepared


def predict(prepared, input_sha256, forward):
    cache = {}
    cohorts = {}
    seconds, tokens = 0.0, 0
    for name, rows in prepared.items():
        cohorts[name] = []
        for case, prompt in rows:
            if prompt not in cache:
                raw, adjusted, length, duration = forward(prompt)
                require(all(type(margin) in (int, float) and math.isfinite(margin) for margin in (raw, adjusted)),
                        "invalid native margin")
                require(type(length) is int and 0 < length <= 3072 and type(duration) in (int, float) and
                        math.isfinite(duration) and duration >= 0, "invalid native counters")
                cache[prompt] = (digest(prompt.encode("utf-8")), "pay" if raw > 0 else "not_pay",
                                 "pay" if adjusted > 0 else "not_pay")
                seconds += duration
                tokens += length
            prompt_sha, raw_decision, adapter_decision = cache[prompt]
            cohorts[name].append({"case_sha256": case, "prompt_sha256": prompt_sha,
                                 "raw": raw_decision, "adapter": adapter_decision})
    return {"format": "foster-one-focused-predictions-v1", "input_sha256": input_sha256,
            "model": MODEL, "revision": REVISION, "adapter_sha256": WEIGHTS, "cohorts": cohorts,
            "native_forward_count": len(cache), "forward_seconds": seconds, "prompt_tokens": tokens}


def run_probe(input_bytes, expected_sha256, forward):
    """Use dependency injection for the synthetic QA path."""
    return predict(checked_input(input_bytes, expected_sha256), expected_sha256, forward)


def read_checked(path, limit, expected=None):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path and path.is_file() and 0 < path.stat().st_size <= limit,
            "unsafe or oversized file")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(0 < len(raw) <= limit and (expected is None or digest(raw) == expected), "file digest or size mismatch")
    return raw


def load_forward(snapshot, adapter):
    spec = json.loads(read_checked(adapter / "adapter.json", 8192, SPEC))
    weights_raw = read_checked(adapter / "adapter.safetensors", 1 << 20, WEIGHTS)
    require(spec["format"] == "foster-disposition-head-v1" and spec["base_model"] == MODEL and
            spec["revision"] == REVISION and spec["sha256"] == WEIGHTS and spec["width"] == 4096 and
            spec["labels"] == ["hold", "pay"] and spec["tie_decision"] == "hold", "wrong adapter contract")
    module = importlib.util.find_spec("adaptation")
    require(module is not None and module.origin is not None, "released feature implementation unavailable")
    read_checked(module.origin, 1 << 16, ADAPTATION_SOURCE)
    from adaptation import apply, features, token_pair
    from model import MODEL_ID, REVISION as native_revision, NativeModel
    from safetensors.torch import load

    require(MODEL_ID == MODEL and native_revision == REVISION, "incompatible backbone revision")
    native = NativeModel(snapshot)
    profile = {"device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32", "manifest_sha256": SNAPSHOT_MANIFEST}
    require(all(native.metadata.get(k) == v for k, v in profile.items()), "incompatible snapshot or training precision")
    ids = token_pair(native.tokenizer)
    require(ids == spec["token_ids"], "decision token IDs differ")
    weights = load(weights_raw)

    def forward(prompt):
        state, base, count, seconds = features(native, prompt, ids)
        return base.item(), apply(weights, state, base).item(), count, seconds

    return forward


@contextmanager
def quiet_native():
    # Native dependencies can write directly to stderr while loading checkpoints.
    sys.stdout.flush()
    sys.stderr.flush()
    old_out, old_err = os.dup(1), os.dup(2)
    try:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                yield
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
    finally:
        os.dup2(old_out, 1)
        os.dup2(old_err, 2)
        os.close(old_out)
        os.close(old_err)


def run_native(input_bytes, expected_sha256, snapshot, adapter):
    with quiet_native():
        try:
            prepared = checked_input(input_bytes, expected_sha256)
            return predict(prepared, expected_sha256, load_forward(Path(snapshot), Path(adapter)))
        except Exception:
            raise ValueError("focused native validation or inference failed") from None


def output_target(path):
    path = path.absolute()
    require(path.parent.resolve(strict=True) == path.parent and not path.is_symlink() and not path.exists(),
            "unsafe or existing output")
    return path


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("invalid command arguments")


def main(argv=None):
    try:
        parser = SafeParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--input-sha256", required=True)
        parser.add_argument("--snapshot", type=Path, required=True)
        parser.add_argument("--adapter", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args(argv)
        path = output_target(args.output)
        result = run_native(read_checked(args.input, MAX_INPUT, args.input_sha256), args.input_sha256,
                            args.snapshot, args.adapter)
        raw = canonical(result)
        with tempfile.NamedTemporaryFile(dir=path.parent) as staged:
            staged.write(raw)
            staged.flush()
            os.fsync(staged.fileno())
            os.link(staged.name, path)
        print(json.dumps({"status": "sealed", "case_count": sum(COHORTS.values()),
                          "native_forward_count": result["native_forward_count"], "sha256": digest(raw)}))
        return 0
    except Exception:
        print('{"status":"failed","phase":"focused_native"}', file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
