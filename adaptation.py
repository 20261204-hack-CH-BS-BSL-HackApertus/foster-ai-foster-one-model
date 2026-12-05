"""A rank-one residual on two rows of the frozen Apertus language head."""
from math import ceil
from time import perf_counter

import torch
from torch.nn import functional as F

LABELS = ("hold", "pay")


def token_pair(tokenizer):
    for prefix in ("", " "):
        tokens = [tokenizer.encode(prefix + word, add_special_tokens=False) for word in LABELS]
        if all(len(ids) == 1 and tokenizer.decode(ids) == prefix + label
               for ids, label in zip(tokens, LABELS)):
            return [ids[0] for ids in tokens]
    raise ValueError("The released tokenizer needs two unambiguous one-token decisions.")


def features(native, prompt, token_ids):
    """Capture the actual last input to the output head and its two raw logits."""
    if not isinstance(prompt, str) or not 1 <= len(prompt.encode("utf-8")) <= 24576:
        raise ValueError("Expected a nonempty prompt of at most 24 KiB.")
    encoded = native.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_tensors="pt", return_dict=True,
    ).to(native.device)
    token_count = encoded.input_ids.shape[-1]
    if token_count > 3072:
        raise ValueError("Invoice evidence exceeds the 3,072 token training profile.")
    captured = []

    def capture(_module, args):
        captured.append(args[0][0, -1].detach().float().clone())

    torch.cuda.synchronize(native.device)
    start = perf_counter()
    hook = native.model.lm_head.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            logits = native.model(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1]
            margin = (logits[token_ids[1]] - logits[token_ids[0]]).float()
    finally:
        hook.remove()
    if len(captured) != 1 or not torch.isfinite(captured[0]).all() or not torch.isfinite(margin):
        raise ValueError("Invalid frozen language head signal.")
    torch.cuda.synchronize(native.device)
    return captured[0], margin, token_count, perf_counter() - start


def fit(features, base, labels):
    """Fit BCE on training rows only; bake feature centering/scaling into the residual."""
    mean = features.mean(dim=0)
    scale = features.std(dim=0, unbiased=False).clamp_min(0.1)
    width = features.shape[1]
    standardized = (features - mean) / (scale * width ** 0.5)
    direction = torch.zeros_like(mean).requires_grad_()
    intercept = torch.zeros((), device=mean.device, requires_grad=True)
    optimizer = torch.optim.Adam([direction, intercept], lr=0.05)
    first_bce = F.binary_cross_entropy_with_logits(base, labels).item()
    for _ in range(120):
        optimizer.zero_grad()
        margins = base + standardized.mv(direction) + intercept
        bce = F.binary_cross_entropy_with_logits(margins, labels)
        objective = bce + 0.25 * direction.square().mean() + 0.005 * intercept.square()
        objective.backward()
        optimizer.step()
    delta = (direction.detach() / (scale * width ** 0.5)).contiguous()
    bias = (intercept.detach() - mean @ delta).reshape(1).contiguous()
    final_bce = F.binary_cross_entropy_with_logits(base + features.mv(delta) + bias, labels).item()
    if not torch.isfinite(delta).all() or not torch.isfinite(bias).all() or delta.norm().item() == 0:
        raise ValueError("Adapter update was not finite and nonzero.")
    return {"direction": delta.cpu(), "bias": bias.cpu()}, {
        "steps": 120, "optimizer": "Adam", "learning_rate": 0.05, "direction_penalty": 0.25,
        "bias_penalty": 0.005, "train_binary_cross_entropy_before": first_bce,
        "train_binary_cross_entropy_after": final_bce,
    }


def apply(weights, features, base):
    delta = weights["direction"].to(features.device)
    bias = weights["bias"].to(base.device)
    if delta.shape != features.shape[-1:] or bias.shape != (1,):
        raise ValueError("Adapter dimensions differ from the native language head.")
    return base + features @ delta + bias[0]


def score(margins, labels):
    truth = labels.bool()
    decisions = margins > 0
    total = len(labels)
    correct = int((decisions == truth).sum().item())
    classes = {}
    for index, label in enumerate(LABELS):
        mask = truth == bool(index)
        count = int(mask.sum().item())
        matched = int((decisions[mask] == truth[mask]).sum().item())
        if not count:
            raise ValueError("Both disposition classes are required.")
        classes[label] = {"count": count, "correct": matched, "recall": matched / count}
    return {"n": total, "correct": correct, "accuracy": correct / total, "by_class": classes,
            "balanced_accuracy": sum(result["recall"] for result in classes.values()) / 2,
            "binary_cross_entropy": F.binary_cross_entropy_with_logits(margins, labels).item()}


def latency(values):
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    median = ordered[midpoint] if len(ordered) % 2 else (ordered[midpoint - 1] + ordered[midpoint]) / 2
    return {"total_s": sum(values), "median_s": median, "p95_s": ordered[ceil(0.95 * len(ordered)) - 1]}
