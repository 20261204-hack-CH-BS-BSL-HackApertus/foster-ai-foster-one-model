"""Score Foster's 16 pinned synthetic invoice decisions on native BF16 Apertus."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter


MODEL = 'swiss-ai/Apertus-v1.5-8B'
REVISION = '1519de0ae7f3d114879291810a58259966f64c99'
MANIFEST_HASH = '267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4'
COHORT_HASH = 'd55c2d8c4354ecc0754ab220ec110d89afa021552e98ab09c70ee61bf46a3038'
LABELS = ('hold', 'pay')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verified_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Pinned input fingerprint differs for {path.name}')
    return json.loads(raw)


def verify_files(snapshot, manifest):
    if (manifest['repository'], manifest['revision']) != (MODEL, REVISION):
        raise ValueError('Wrong release manifest')
    if {x.name for x in snapshot.iterdir()} != set(manifest['files']):
        raise ValueError('Unexpected checkpoint inventory')
    for name, spec in manifest['files'].items():
        path = snapshot / name
        if path.stat().st_size != spec['size'] or file_hash(path) != spec['sha256']:
            raise ValueError(f'Checkpoint verification failed for {name}')


def decision_ids(tokenizer):
    for prefix in ('', ' '):
        words = [prefix + label for label in LABELS]
        ids = [tokenizer.encode(word, add_special_tokens=False) for word in words]
        if all(len(tokens) == 1 and tokenizer.decode(tokens) == word for tokens, word in zip(ids, words)):
            return [tokens[0] for tokens in ids]
    raise ValueError('Expected a matched pair of one-token pay and hold alternatives')


def load_language(snapshot, torch):
    from transformers import Apertus1p5ForConditionalGeneration, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model, info = Apertus1p5ForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map={'': 0}, local_files_only=True,
        trust_remote_code=False, use_safetensors=True, output_loading_info=True,
    )
    for field in ('unexpected_keys', 'missing_keys', 'mismatched_keys'):
        for issue in info[field]:
            name = issue if isinstance(issue, str) else issue[0]
            if name.startswith(('model.language_model.', 'lm_head.')):
                raise ValueError(f'Failed native language tensor check ({field})')
    if info.get('error_msgs') or info.get('conversion_errors'):
        raise ValueError('Native checkpoint conversion reported an error')
    if model.lm_head.weight.dtype != torch.bfloat16 or model.model.language_model.embed_tokens.weight.dtype != torch.bfloat16:
        raise ValueError('Unexpected language embeddings or head dtype')
    return model.eval(), tokenizer


def score_row(model, tokenizer, ids, row, torch):
    batch = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': row['prompt']}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_tensors='pt', return_dict=True,
    ).to('cuda:0')
    length = batch.input_ids.size(-1)
    if not 1 <= length <= 3072:
        raise ValueError('Synthetic prompt exceeds benchmark profile')
    torch.cuda.synchronize()
    mark = perf_counter()
    with torch.inference_mode():
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
        scores = logits[ids].float().tolist()
    torch.cuda.synchronize()
    elapsed = perf_counter() - mark
    if not all(isfinite(score) for score in scores):
        raise FloatingPointError('Non-finite decision logits')
    predicted = 'pay' if scores[1] > scores[0] else 'hold'
    return dict(id=row['id'], language=row['language'], label=row['label'], prediction=predicted,
                input_tokens=length, prefill_seconds=elapsed, hold_logit=scores[0], pay_logit=scores[1])


def summarize(records):
    total = Counter(x['label'] for x in records)
    hits = Counter(x['label'] for x in records if x['label'] == x['prediction'])
    recalls = {label: hits[label] / total[label] for label in LABELS}
    seconds = sorted(x['prefill_seconds'] for x in records)
    return dict(rows=len(records), correct=sum(hits.values()), accuracy=sum(hits.values()) / len(records),
                class_counts=dict(total), recall=recalls, balanced_accuracy=sum(recalls.values()) / 2,
                p50_prefill_seconds=median(seconds), p95_prefill_seconds=seconds[ceil(0.95 * len(seconds)) - 1],
                input_tokens_per_prefill_second=sum(x['input_tokens'] for x in records) / sum(seconds))


def run(args):
    from packaging.version import Version
    import torch
    import transformers
    begin = perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    rows = verified_json(args.cohort, COHORT_HASH)
    if len(rows) != 16 or Counter(x['label'] for x in rows) != {'pay': 8, 'hold': 8}:
        raise ValueError('Expected the fixed balanced cohort')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Native BF16 CUDA GPU required')
    if Version(transformers.__version__) < Version('5.24.0'):
        raise RuntimeError('Transformers 5.24.0 or newer required')
    manifest = verified_json(args.manifest, MANIFEST_HASH)
    verify_files(args.snapshot, manifest)
    verified = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_language(args.snapshot, torch)
    ids = decision_ids(tokenizer)
    torch.cuda.synchronize()
    loaded = perf_counter()
    records = [score_row(model, tokenizer, ids, row, torch) for row in rows]
    runtime = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                   transformers=transformers.__version__, precision='bfloat16', quantization=None,
                   peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), verify_seconds=verified - begin,
                   model_load_seconds=loaded - verified, evaluation_wall_seconds=perf_counter() - loaded)
    return dict(started_at=started, finished_at=datetime.now(timezone.utc).isoformat(), model=MODEL,
                revision=REVISION, checkpoint_manifest_sha256=MANIFEST_HASH, cohort_sha256=COHORT_HASH,
                source_sha256=file_hash(Path(__file__)), snapshot_files=len(manifest['files']),
                scope='Synthetic issuer-held-out structured invoice disposition',
                method='One forward pass, higher native next-token logit, tie selects hold',
                token_ids=dict(zip(LABELS, ids)), runtime=runtime, metrics=summarize(records), records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('snapshot', 'manifest', 'cohort', 'output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    args = parser.parse_args()
    receipt = run(args)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(receipt['metrics'], allow_nan=False), flush=True)
