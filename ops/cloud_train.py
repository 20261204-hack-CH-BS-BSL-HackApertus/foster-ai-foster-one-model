"""Run a single Foster-One experiment inside the private Apertus job."""
import hashlib
import json
import os
import re
import traceback
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import UUID

from azure.identity import ManagedIdentityCredential
from azure.storage.blob import ContainerClient

from job import fetch_snapshot, read_small
from train_adapter import train


LIMITS = {"adapter.safetensors": 1024 * 1024, "adapter.json": 10240, "receipt.json": 512000}
MANIFEST = Path("/opt/selfhost/checkpoint.json")
MANIFEST_SHA256 = "267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4"


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def verified_rows(container, folder):
    name = os.environ.get("FOSTER_ROWS_BLOB")
    digest = os.environ.get("FOSTER_ROWS_SHA256")
    if not name and not digest:
        return None
    if not re.fullmatch(r"foster-dataset-[a-f0-9]{32}/out/training-slice\.json", name or ""):
        raise ValueError("Unexpected training split path")
    if not re.fullmatch(r"[a-f0-9]{64}", digest or ""):
        raise ValueError("Invalid training split fingerprint")
    raw = read_small(container.get_blob_client(name), 16000000)
    if fingerprint(raw) != digest:
        raise ValueError("Training split differs from the expected SHA-256")
    target = folder / "rows.json"
    target.write_bytes(raw)
    return target


def record_outputs(container, prefix, directory):
    if {item.name for item in directory.iterdir()} != LIMITS.keys():
        raise ValueError("Incomplete or unexpected output set")
    payloads = {}
    manifest = {}
    for name, limit in LIMITS.items():
        source = directory / name
        if source.is_symlink() or not source.is_file() or not 0 < source.stat().st_size <= limit:
            raise ValueError("Invalid artifact")
        payload = source.read_bytes()
        payloads[name] = payload
        manifest[name] = {"bytes": len(payload), "sha256": fingerprint(payload)}
    for name, payload in payloads.items():
        container.upload_blob(f"{prefix}/{name}", payload, overwrite=False)
    return manifest


def run(container, uid, model_prefix):
    started = monotonic()
    prefix = f"foster/foster-one/{uid}"
    if any(container.list_blobs(name_starts_with=prefix + "/", results_per_page=1)):
        raise FileExistsError("Run prefix already has output")
    raw = MANIFEST.read_bytes()
    if fingerprint(raw) != MANIFEST_SHA256:
        raise ValueError("Unexpected checkpoint manifest")
    checkpoint = json.loads(raw)
    if model_prefix != f"selfhost/models/{checkpoint['repository']}/{checkpoint['revision']}":
        raise ValueError("Unexpected checkpoint prefix")
    result = {"run": uid, "model": checkpoint["repository"], "revision": checkpoint["revision"],
              "started_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": fingerprint(raw)}
    stage = "inputs"
    try:
        with TemporaryDirectory() as temp, ExitStack() as files:
            directory = Path(temp)
            rows = verified_rows(container, directory)
            result["rows_sha256"] = fingerprint(rows.read_bytes()) if rows else None
            snapshot = directory / "checkpoint"
            snapshot.mkdir()
            stage = "checkpoint"
            fetch_snapshot(container, model_prefix, checkpoint, snapshot, files)
            result["snapshot_seconds"] = round(monotonic() - started, 3)
            print("verified snapshot", flush=True)
            stage = "training"
            output = directory / "output"
            train(snapshot, output, rows)
            stage = "upload"
            result["files"] = record_outputs(container, prefix, output)
            result["state"] = "completed"
    except Exception as error:
        result.update(state="failed", stage=stage, error_type=type(error).__name__,
                      frames=[f"{Path(frame.filename).name}:{frame.lineno}/{frame.name}"
                              for frame in traceback.extract_tb(error.__traceback__)[-8:]])
    result["total_seconds"] = round(monotonic() - started, 3)
    payload = json.dumps(result, allow_nan=False, indent=2).encode()
    container.upload_blob(prefix + "/execution.json", payload, overwrite=False)
    print(result["state"], fingerprint(payload), flush=True)
    return 0 if result["state"] == "completed" else 1


def main():
    uid = os.environ["FOSTER_TRAIN_RUN_ID"]
    account = os.environ["STORAGE_ACCOUNT"]
    if str(UUID(uid)) != uid or UUID(uid).version != 4 or not re.fullmatch(r"[a-z0-9]{3,24}", account):
        raise ValueError("Invalid execution ID or storage account")
    with ManagedIdentityCredential(client_id=os.environ["AZURE_CLIENT_ID"]) as identity, ContainerClient(
        f"https://{account}.blob.core.windows.net", os.environ["BLOB_CONTAINER"],
        credential=identity, max_chunk_get_size=16 * 1024**2,
    ) as container:
        return run(container, uid, os.environ["MODEL_PREFIX"])


if __name__ == "__main__":
    raise SystemExit(main())
