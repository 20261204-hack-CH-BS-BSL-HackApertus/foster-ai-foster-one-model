"""Apply one published Foster-One head to a local Apertus snapshot or check its CPU arithmetic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import load as load_tensors

from adaptation import apply, features, token_pair


# Reference margins use an independent float64 summation of the same float32 weights.
RELEASES = {
    "h200-bf16": ("c3d48861265a833e2b58aedcbeec9fd41295692b95cee5560f45de9d2292c64f", -10.417525559246045),
    "t4-nf4": ("4f0034171203ac9eee497b414473ac1ae2af77d9fb94eb4a50713474e918601f", 9.258963803471929),
}
DEMO = b"Foster synthetic invoice smoke: CHF 12.00; approved purchase order; unpaid."
TOKEN_PAIR = [8681, 58356]


def read_head(bundle, variant):
    directory = bundle / "adapters"
    path = directory / (variant + ".safetensors")
    if directory.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size != 16524:
        raise ValueError("Expected the original 16,524-byte adapter file.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RELEASES[variant][0]:
        raise ValueError("Adapter SHA-256 differs from the selected training release.")
    weights = load_tensors(raw)
    shapes = {"bias": (1,), "direction": (4096,)}
    if weights.keys() != shapes.keys():
        raise ValueError("Expected a direction and bias.")
    for name, value in weights.items():
        if value.dtype != torch.float32 or value.shape != shapes[name] or not torch.isfinite(value).all().item():
            raise ValueError("Unexpected adapter shape, precision or non-finite value.")
    return weights


def head_smoke(weights, variant):
    values = hashlib.shake_256(DEMO).digest(4096)
    hidden = (torch.tensor(list(values), dtype=torch.float32) - 128) / 128
    margin = apply(weights, hidden, torch.tensor(0.25, dtype=torch.float32)).item()
    if not math.isclose(margin, RELEASES[variant][1], rel_tol=0, abs_tol=0.00005):
        raise ValueError("Adapter arithmetic differs from the float64 reference.")
    return {"operation": "synthetic_hidden_vector_cpu_check", "variant": variant,
            "margin": margin, "reference_margin": RELEASES[variant][1]}


def load_backbone(snapshot, manifest, variant):
    from nf4_runtime import NativeModel, verify_snapshot

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for a complete model prediction.")
    if manifest.is_symlink():
        raise ValueError("Use the bundled release manifest.")
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if variant == "t4-nf4":
        if native_bf16:
            raise RuntimeError("Select a T4-class CUDA device to reproduce the FP32-compute NF4 run.")
        return NativeModel(snapshot, manifest=manifest)
    if not native_bf16:
        raise RuntimeError("This release requires native BF16 GPU support.")
    from bf16_runtime import load_language

    verify_snapshot(snapshot, manifest)
    model, tokenizer = load_language(snapshot, torch)
    return SimpleNamespace(model=model, tokenizer=tokenizer, device=torch.device("cuda:0"))


def predict(native, weights, variant, prompt):
    ids = token_pair(native.tokenizer)
    if ids != TOKEN_PAIR:
        raise ValueError("The release tokenizer must encode the trained hold and pay token IDs.")
    state, base, count, elapsed = features(native, prompt, ids)
    margin = apply(weights, state, base).item()
    if not math.isfinite(margin):
        raise FloatingPointError("Adapter produced a non-finite margin.")
    return {"operation": "structured_text_decision", "variant": variant,
            "decision": "pay" if margin > 0 else "not_pay", "margin": margin,
            "base_margin": base.item(), "input_tokens": count, "forward_seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=RELEASES, required=True)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-smoke", action="store_true", help="Verify adapter arithmetic on a synthetic hidden vector.")
    mode.add_argument("--snapshot", type=Path, help="Verified Apertus snapshot; read one UTF-8 prompt on stdin.")
    args = parser.parse_args()
    weights = read_head(args.bundle, args.variant)
    if args.cpu_smoke:
        result = head_smoke(weights, args.variant)
    else:
        raw = sys.stdin.buffer.read(24577)
        if not 1 <= len(raw) <= 24576:
            parser.error("Provide 1–24576 bytes of UTF-8 structured evidence on stdin.")
        prompt = raw.decode("utf-8")
        native = load_backbone(args.snapshot, args.bundle / "base-manifest.json", args.variant)
        result = predict(native, weights, args.variant, prompt)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
