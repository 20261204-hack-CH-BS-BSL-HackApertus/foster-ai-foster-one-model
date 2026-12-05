#!/bin/sh
set -eu

: "${SNAPSHOT:?Set SNAPSHOT to the pinned release directory}"
snapshot_dir=$(CDPATH= cd -P -- "$SNAPSHOT" && pwd -P)
script_path=$(realpath "$0")
brev_dir=$(dirname "$script_path")
repo_dir=$(dirname "$brev_dir")
runtime_dir="$repo_dir/.runtime"
if [ -L "$runtime_dir" ]; then
    echo 'The private runtime directory must be inside this model checkout.' >&2
    exit 1
fi
umask 077
mkdir -p "$runtime_dir"
run_dir=$(mktemp -d "$runtime_dir/foster-bf16.XXXXXXXX")

cp "$brev_dir/worker.py" "$brev_dir/train_bf16.py" "$brev_dir/manifest.json" \
    "$repo_dir/adaptation.py" "$run_dir/"
cp "$repo_dir/corpus/generate.py" "$run_dir/generate.py"
cp "$repo_dir/corpus/eval.json" "$run_dir/cohort.json"
# The historical trainer reads the full file as a path, including any newline.
printf '%s' "$snapshot_dir" > "$run_dir/snapshot-path"

export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
printf 'Writing H200 weights and receipts in %s\n' "$run_dir"
python3 "$run_dir/worker.py" --snapshot "$snapshot_dir" \
    --manifest "$run_dir/manifest.json" --cohort "$run_dir/cohort.json" \
    --output "$run_dir/result.json"
python3 "$run_dir/train_bf16.py"
sha256sum "$run_dir/bf16-adapter.safetensors"
