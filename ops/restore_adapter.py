"""Restore the two released Foster-One adapter files from the team's private Azure storage."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import UUID

from dispatch import az


LIMITS = {"adapter.json": 10240, "adapter.safetensors": 1048576}


def verify(directory, expected):
    if {p.name for p in directory.iterdir()} != set(LIMITS):
        raise ValueError("The adapter directory must contain exactly the two released files")
    for name, spec in expected.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != spec["bytes"]:
            raise ValueError(f"Unexpected size or file type for {name}")
        if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Release SHA-256 mismatch for {name}")
    metadata = json.loads((directory / "adapter.json").read_bytes())
    if metadata["sha256"] != expected["adapter.safetensors"]["sha256"]:
        raise ValueError("Adapter metadata and released weights differ")


def restore(azure, release, output):
    run = release["run"]
    if (release["format"] != "foster-one-azure-release-v1" or str(UUID(run)) != run
            or UUID(run).version != 4 or release["model"] != azure["model"]
            or release["revision"] != azure["revision"] or release["azure"]["state"] != "Succeeded"):
        raise ValueError("The release and Azure deployment must identify the same successful model run")
    expected = {name: release["files"][name] for name in LIMITS}
    for name, spec in expected.items():
        if not 0 < spec["bytes"] <= LIMITS[name] or not re.fullmatch(r"[a-f0-9]{64}", spec["sha256"]):
            raise ValueError("Invalid release artifact metadata")
    if output.is_symlink() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError("Select an adapter directory inside the current project")
    output = output.resolve()
    if output.exists():
        verify(output, expected)
        return
    parent = output.parent.resolve(strict=True)
    with TemporaryDirectory(dir=parent, prefix=".foster-restore-") as temp:
        scratch = Path(temp)
        staged = scratch / "adapter"
        staged.mkdir(mode=0o700)
        for name, spec in expected.items():
            common = ["--account-name", azure["storage_account"], "--container-name", azure["blob_container"],
                      "--name", f"foster/foster-one/{run}/{name}", "--auth-mode", "login"]
            remote = az(azure, scratch, "storage", "blob", "show", *common,
                        "--query", "properties.{size:contentLength,etag:etag}")
            if remote["size"] != spec["bytes"]:
                raise ValueError(f"Remote size differs from release for {name}")
            az(azure, scratch, "storage", "blob", "download", *common, "--if-match", remote["etag"],
               "--file", str(staged / name), "--no-progress")
        verify(staged, expected)
        try:
            staged.rename(output)
        except OSError:
            if not output.is_dir() or output.is_symlink():
                raise
            verify(output, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--azure-release", type=Path, required=True, help="IaC selfhost/release-8b.json")
    parser.add_argument("--model-release", type=Path,
                        default=Path(__file__).resolve().parents[1] / "evidence/organizer-t4/release.json")
    parser.add_argument("--output", type=Path, required=True,
                        help="New adapter directory inside the current checkout, under an existing parent")
    args = parser.parse_args()
    restore(json.loads(args.azure_release.read_bytes()), json.loads(args.model_release.read_bytes()), args.output)
    print("Verified release adapter")
