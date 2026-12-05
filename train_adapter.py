"""Train or apply the Foster-One structured invoice decision adapter on a verified native GPU."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

from adaptation import LABELS, apply, features, fit, latency, score, token_pair
from corpus.generate import generate_rows
from model import MODEL_ID, REVISION, NativeModel


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def check_rows(rows):
    if not isinstance(rows, list) or not 4 <= len(rows) <= 256:
        raise ValueError("Expected a JSON list of 4–256 disposition examples.")
    ids, prompts = set(), set()
    issuers = {"train": set(), "eval": set()}
    for r in rows:
        if not isinstance(r, dict) or any(not isinstance(r.get(k), str) or not r[k].strip()
                for k in ("id", "issuer", "language", "prompt", "label", "split")):
            raise ValueError("Each row needs id, issuer, language, prompt, label and split text.")
        if r["split"] not in issuers or r["label"] not in LABELS:
            raise ValueError("Unexpected split or disposition label.")
        key = " ".join(r["prompt"].split()).casefold()
        if r["id"] in ids or key in prompts:
            raise ValueError("Repeated identifier or prompt.")
        ids.add(r["id"])
        prompts.add(key)
        issuers[r["split"]].add(" ".join(r["issuer"].split()).casefold())
    if issuers["train"] & issuers["eval"]:
        raise ValueError("Issuer overlap between fit and evaluation groups.")
    for split in issuers:
        if set(r["label"] for r in rows if r["split"] == split) != set(LABELS):
            raise ValueError("Each split needs examples from both classes.")
    return {s: len(i) for s, i in issuers.items()}


def extract(native, batch, tokens):
    embedded = [features(native, r["prompt"], tokens) for r in batch]
    states, base, counts, times = zip(*embedded)
    labels = torch.tensor([LABELS.index(r["label"]) for r in batch], device=native.device, dtype=torch.float32)
    return torch.stack(states), torch.stack(base), labels, {
        "token_count": sum(counts), "forward_latency": latency(times),
        "language_counts": dict(Counter(r["language"] for r in batch)),
    }


def train(snapshot: Path, output: Path, rows: Path | None = None):
    output.mkdir(parents=True, exist_ok=False)
    synthetic = generate_rows()
    check_rows(synthetic)
    data = json.loads(rows.read_bytes()) if rows is not None else synthetic
    issuer_counts = check_rows(data)
    # NativeModel checks the pinned SHA-256 manifest and each downloaded file.
    native = NativeModel(snapshot)
    native.model.requires_grad_(False)
    tokens = token_pair(native.tokenizer)
    training = [r for r in data if r["split"] == "train"]
    train_features, train_logits, targets, train_info = extract(native, training, tokens)
    weights, parameters = fit(train_features, train_logits, targets)
    weights_file = output / "adapter.safetensors"
    save_file(weights, str(weights_file))
    adapter_hash = digest(weights_file.read_bytes())
    restored = load_file(str(weights_file))
    if not all(torch.equal(restored[k], weights[k]) for k in weights):
        raise ValueError("Safetensors reload differs from trained adapter.")
    spec = {
        "format": "foster-disposition-head-v1", "base_model": MODEL_ID, "revision": REVISION,
        "token_ids": tokens, "labels": list(LABELS), "tie_decision": "hold",
        "width": len(weights["direction"]), "sha256": adapter_hash,
        "formula": "(logit_pay - logit_hold) + last_head_input @ direction + bias",
    }
    dump(output / "adapter.json", spec)
    cohorts = {"synthetic_controls": [r for r in synthetic if r["split"] == "eval"]}
    if rows is not None:
        cohorts["organizer_structured_holdout"] = [r for r in data if r["split"] == "eval"]
    results = {}
    for name, examples in cohorts.items():
        states, margins, truth, info = extract(native, examples, tokens)
        adjusted = apply(restored, states, margins)
        results[name] = {"base": score(margins, truth), "foster_one": score(adjusted, truth), **info}
        if name == "synthetic_controls":
            results[name]["outcomes"] = [
                {"id": r["id"], "expected": r["label"], "base": LABELS[int(b > 0)],
                 "foster_one": LABELS[int(a > 0)]}
                for r, b, a in zip(examples, margins.tolist(), adjusted.tolist())]
    receipt = {
        "finished_utc": datetime.now(timezone.utc).isoformat(), "method": "frozen NF4 native text backbone; rank-one residual on pay/hold output-head margin",
        "base_model": MODEL_ID, "revision": REVISION, "quantization": native.metadata["quantization"],
        "device": native.metadata["device"], "dtype": native.metadata["dtype"], "torch": str(torch.__version__),
        "source": "private organizer printed fields and ledger evidence" if rows else "team-authored synthetic controls",
        "training_source_sha256": digest(rows.read_bytes()) if rows else digest(json.dumps(synthetic, sort_keys=True).encode()),
        "train_rows": len(training), "issuers": issuer_counts, "training_metrics": train_info, "optimization": parameters,
        "trainable_parameters": len(weights["direction"]) + 1, "adapter_sha256": adapter_hash,
        "adapter_bytes": weights_file.stat().st_size, "exact_weights_after_reload": True, "cohorts": results,
        "peak_device_allocated_bytes": torch.cuda.max_memory_allocated(native.device),
    }
    dump(output / "receipt.json", receipt)
    return receipt


def predict(snapshot, adapter, prompt):
    spec = json.loads((adapter / "adapter.json").read_bytes())
    weights = adapter / "adapter.safetensors"
    if (spec["format"] != "foster-disposition-head-v1" or spec["base_model"] != MODEL_ID or
        spec["revision"] != REVISION or spec["sha256"] != digest(weights.read_bytes()) or spec["labels"] != list(LABELS)):
        raise ValueError("Incompatible or damaged Foster-One artifact.")
    native = NativeModel(snapshot)
    ids = token_pair(native.tokenizer)
    if ids != spec["token_ids"]:
        raise ValueError("Incompatible decision tokenizer.")
    state, base, _, _ = features(native, prompt, ids)
    margin = apply(load_file(str(weights)), state, base)
    return {"decision": "pay" if margin.item() > 0 else "not_pay", "margin": margin.item()}


if __name__ == "__main__":
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="New directory for adapter and training receipt")
    action.add_argument("--predict-with", type=Path, help="Existing adapter directory. Read one prompt from stdin.")
    parser.add_argument("--rows", type=Path, help="Private train/eval rows JSON. Default uses synthetic controls.")
    args = parser.parse_args()
    if args.predict_with:
        if args.rows:
            parser.error("--rows is only valid when training")
        print(json.dumps(predict(args.snapshot, args.predict_with, sys.stdin.read(24577))))
    else:
        train(args.snapshot, args.output, args.rows)
