"""Fit Foster's output-head residual on the frozen BF16 language model and public controls."""
from datetime import datetime, timezone
import hashlib, json, torch
from time import perf_counter
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import load_file, save_file
from worker import (
    verified_json,
    verify_files,
    load_language,
    MANIFEST_HASH,
    COHORT_HASH,
    MODEL,
    REVISION,
)
from adaptation import token_pair, features, fit, apply, score, latency, LABELS
from generate import generate_rows


p = Path(__file__).resolve().parent
rows = generate_rows()
train = [r for r in rows if r["split"] == "train"]
ev = [r for r in rows if r["split"] == "eval"]
assert (
    ev == verified_json(p / "cohort.json", COHORT_HASH)
    and len(train) == 32
    and not ({r["issuer"] for r in train} & {r["issuer"] for r in ev})
)

snapshot = Path((p / "snapshot-path").read_text())
manifest = verified_json(p / "manifest.json", MANIFEST_HASH)
verify_files(snapshot, manifest)
model, tokenizer = load_language(snapshot, torch)
model.requires_grad_(False)
native = SimpleNamespace(model=model, tokenizer=tokenizer, device=torch.device("cuda:0"))
tokens = token_pair(tokenizer)


def extract(samples):
    values = [features(native, r["prompt"], tokens) for r in samples]
    h, base, counts, times = zip(*values)
    y = torch.tensor(
        [LABELS.index(r["label"]) for r in samples],
        dtype=torch.float32,
        device=native.device,
    )
    return (
        torch.stack(h),
        torch.stack(base),
        y,
        {"tokens": sum(counts), "forward_latency": latency(times)},
    )


started = perf_counter()
h, base, y, tr_info = extract(train)
weights, params = fit(h, base, y)
save_file(weights, str(p / "bf16-adapter.safetensors"))
restored = load_file(str(p / "bf16-adapter.safetensors"))
assert all(torch.equal(restored[k], weights[k]) for k in weights)

h, base, y, ev_info = extract(ev)
after = apply(restored, h, base)
receipt = {
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "model": MODEL,
    "revision": REVISION,
    "dtype": "bfloat16",
    "device": torch.cuda.get_device_name(),
    "scope": "32 team synthetic disposition training examples, 16 examples from disjoint issuers",
    "train_rows": 32,
    "train_issuers": len({r["issuer"] for r in train}),
    "eval_issuers": len({r["issuer"] for r in ev}),
    "cohort_sha256": COHORT_HASH,
    "dataset_generator_sha256": hashlib.sha256((p / "generate.py").read_bytes()).hexdigest(),
    "implementation_sha256": {
        n: hashlib.sha256((p / n).read_bytes()).hexdigest()
        for n in ["adaptation.py", "worker.py", "train_bf16.py"]
    },
    "method": "Frozen BF16 Apertus with rank-one residual on hold/pay head margin",
    "adapter_parameters": len(weights["direction"]) + 1,
    "adapter_sha256": hashlib.sha256((p / "bf16-adapter.safetensors").read_bytes()).hexdigest(),
    "exact_reload": True,
    "train": tr_info,
    "eval": ev_info,
    "fit": params,
    "base": score(base, y),
    "foster_one": score(after, y),
    "training_and_scoring_seconds": perf_counter() - started,
    "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
    "cases": [
        {
            "id": r["id"],
            "expected": r["label"],
            "base": LABELS[int(b > 0)],
            "foster_one": LABELS[int(a > 0)],
        }
        for r, b, a in zip(ev, base.tolist(), after.tolist())
    ],
}
with (p / "bf16-adapter-receipt.json").open("x") as f:
    json.dump(receipt, f, ensure_ascii=False, indent=2, allow_nan=False)
    f.write("\n")
print("Measured", receipt["base"]["correct"], receipt["foster_one"]["correct"], flush=True)
