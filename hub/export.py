"""Assemble both observed Foster-One heads and their offline runtimes for private review."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).resolve().parent.parent
H200_SHA = "c3d48861265a833e2b58aedcbeec9fd41295692b95cee5560f45de9d2292c64f"
T4_SHA = "4f0034171203ac9eee497b414473ac1ae2af77d9fb94eb4a50713474e918601f"
NF4_RUNTIME_SHA = "5e0aea20384738efce11af6e71f412b25e2a416445fac6a66b35fb262bf92fa7"
COHORT_SHA = "d55c2d8c4354ecc0754ab220ec110d89afa021552e98ab09c70ee61bf46a3038"
CASE_ID = "3c469e1811462159"


def source_bytes(path, expected=None, size=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_048_576:
        raise ValueError(f"Expected a regular release input under one MiB: {path.name}")
    raw = path.read_bytes()
    if size is not None and len(raw) != size:
        raise ValueError(f"Unexpected size: {path.name}")
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError(f"Release digest mismatch: {path.name}")
    return raw


def export_files(h200, t4, nf4_runtime):
    bf16_evidence = json.loads(source_bytes(SOURCE / "brev/evidence.json"))
    t4_evidence = json.loads(source_bytes(SOURCE / "evidence/organizer-t4/release.json"))
    if (bf16_evidence["adapter"]["sha256"] != H200_SHA
            or t4_evidence["files"]["adapter.safetensors"]["sha256"] != T4_SHA):
        raise ValueError("The model receipts differ from the two reviewed releases.")
    cases = json.loads(source_bytes(SOURCE / "corpus/eval.json", COHORT_SHA))
    rows = [row for row in cases if row["id"] == CASE_ID and row["label"] == "pay" and row["split"] == "eval"]
    if len(rows) != 1:
        raise ValueError("The team-authored demonstration invoice must occur once in the held-out cohort.")
    files = {
        "README.md": source_bytes(SOURCE / "hub/model-card.md"),
        "predict.py": source_bytes(SOURCE / "hub/predict.py"),
        "adaptation.py": source_bytes(SOURCE / "adaptation.py", t4_evidence["build"]["sources_sha256"]["adaptation.py"]),
        "bf16_runtime.py": source_bytes(SOURCE / "brev/worker.py", json.loads(source_bytes(SOURCE / "brev/result.json"))["source_sha256"]),
        "nf4_runtime.py": source_bytes(nf4_runtime, NF4_RUNTIME_SHA),
        "base-manifest.json": source_bytes(SOURCE / "brev/manifest.json", t4_evidence["checkpoint_manifest_sha256"]),
        "examples/invoice.txt": rows[0]["prompt"].encode("utf-8"),
        "adapters/h200-bf16.safetensors": source_bytes(h200, H200_SHA, 16524),
        "adapters/t4-nf4.safetensors": source_bytes(t4, T4_SHA, 16524),
    }
    files["SHA256SUMS"] = "".join(f"{sha256(files[k]).hexdigest()}  {k}\n" for k in sorted(files)).encode("ascii")
    return files


def verify(directory, files):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected an existing regular release directory.")
    actual = set()
    expected_directories = {str(Path(name).parent) for name in files} - {'.'}
    for path in directory.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("The release contains an unexpected link or special file.")
        relative = path.relative_to(directory).as_posix()
        if path.is_dir():
            if relative not in expected_directories:
                raise ValueError(f"Additional release directory: {relative}")
            continue
        if relative not in files or source_bytes(path) != files[relative]:
            raise ValueError(f"Additional or modified release file: {relative}")
        actual.add(relative)
    if actual != set(files):
        raise ValueError("Missing release file.")


def export(target, files):
    # Stage in the same parent so an interrupted export never exposes a partial release.
    if target.is_symlink() or target.parent.is_symlink():
        raise ValueError("Select a regular output parent and directory.")
    parent = target.parent.resolve(strict=True)
    target = parent / target.name
    if target.exists():
        verify(target, files)
        return
    with TemporaryDirectory(dir=parent, prefix=".foster-hub-") as temp:
        staged = Path(temp) / "release"
        staged.mkdir(mode=0o700)
        for name, raw in files.items():
            path = staged / name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path.write_bytes(raw)
            path.chmod(0o600)
        try:
            staged.rename(target)
        except OSError:
            if not target.is_dir() or target.is_symlink():
                raise
        verify(target, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h200", type=Path, required=True)
    parser.add_argument("--t4", type=Path, required=True)
    parser.add_argument("--nf4-runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = export_files(args.h200, args.t4, args.nf4_runtime)
    export(args.output, files)
    print(f"{len(files)} release files; SHA256SUMS sha256={sha256(files['SHA256SUMS']).hexdigest()}")
