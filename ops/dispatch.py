"""Dispatch or read back a private one-off Azure GPU execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from uuid import uuid4


def write_new(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def az(release, scratch, *args):
    command = ["az", *args, "--subscription", release["subscription"], "--only-show-errors", "-o", "json"]
    value = subprocess.check_output(command, text=True, env={**os.environ, "TMPDIR": str(scratch)})
    return json.loads(value) if value.strip() else None


def job_arguments(release):
    return ["-g", release["resource_group"], "-n", release["job"]]


def template_digest(template):
    data = json.dumps(template, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def start(release, work, tag, split_name, split_sha):
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,80}", tag):
        raise ValueError("Invalid project image tag")
    if bool(split_name) != bool(split_sha):
        raise ValueError("Provide the private training split name and SHA-256 together")
    if split_name and (not re.fullmatch(r"foster-dataset-[0-9a-f]{32}/out/training-slice\.json", split_name)
                       or not re.fullmatch(r"[a-f0-9]{64}", split_sha)):
        raise ValueError("Invalid training split identity")
    registry = release["expected_image"].split("/")[0]
    repository = "workbench/foster-one"
    digest = az(release, work, "acr", "repository", "show", "--name", registry.split(".")[0],
                "--image", f"{repository}:{tag}", "--query", "digest")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("The private registry did not confirm the image digest")
    template = az(release, work, "containerapp", "job", "show", *job_arguments(release), "--query", "properties.template")
    if template_digest(template) != release["template_sha256"]:
        raise ValueError("Baseline job definition differs from the release")
    container, = template["containers"]
    if container["image"] != release["expected_image"] or container["name"] != "worker":
        raise ValueError("Unexpected model image or worker")
    run_id = str(uuid4())
    image = f"{registry}/{repository}@{digest}"
    container.update(image=image, command=["python3", "/opt/foster-one/ops/cloud_train.py"], args=[])
    container["env"].append({"name": "FOSTER_TRAIN_RUN_ID", "value": run_id})
    if split_name:
        container["env"].extend([{"name": "FOSTER_ROWS_BLOB", "value": split_name},
                                 {"name": "FOSTER_ROWS_SHA256", "value": split_sha}])
    record = {"run": run_id, "image": image, "job": release["job"], "rows_sha256": split_sha}
    write_new(work / "request.json", record)
    write_new(work / "template.json", template)
    name = az(release, work, "containerapp", "job", "start", *job_arguments(release),
              "--yaml", str(work / "template.json"), "--query", "name")
    if not isinstance(name, str) or not name.startswith(release["job"] + "-"):
        raise RuntimeError("Execution name unavailable. Inspect Azure history before retrying")
    write_new(work / "execution-id.json", {"name": name})
    print(name)


def read(release, work):
    record = json.loads((work / "request.json").read_bytes())
    execution = json.loads((work / "execution-id.json").read_bytes())["name"]
    status = az(release, work, "containerapp", "job", "execution", "show", *job_arguments(release),
                "--job-execution-name", execution, "--query", "properties.{state:status,start:startTime,end:endTime}")
    print(status)
    if status["state"] not in {"Failed", "Succeeded", "Stopped"}:
        return
    remote_prefix = "foster/foster-one/" + record["run"]
    blob_args = ["--account-name", release["storage_account"], "--container-name", release["blob_container"],
                 "--auth-mode", "login"]

    def fetch(name, limit):
        path = work / name
        remote = f"{remote_prefix}/{name}"
        properties = az(release, work, "storage", "blob", "show", *blob_args, "--name", remote,
                        "--query", "properties.{size:contentLength,etag:etag}")
        if not 0 < properties["size"] <= limit:
            raise ValueError("Remote artifact exceeded limit")
        if not path.exists():
            az(release, work, "storage", "blob", "download", *blob_args, "--name", remote, "--file", str(path),
               "--if-match", properties["etag"], "--no-progress")
        if path.is_symlink() or path.stat().st_size != properties["size"]:
            raise ValueError("Artifact size differs from Azure")
        return path.read_bytes()

    result = json.loads(fetch("execution.json", 65536))
    if (result["run"] != record["run"] or result["model"] != release["model"]
            or result["revision"] != release["revision"]):
        raise ValueError("Remote evidence belongs to another run")
    if result["state"] == "completed":
        if status["state"] != "Succeeded" or result["rows_sha256"] != record["rows_sha256"]:
            raise ValueError("Azure execution status or input fingerprint differs")
        limits = {"adapter.safetensors": 1048576, "adapter.json": 10240, "receipt.json": 512000}
        if set(result["files"]) != set(limits):
            raise ValueError("Unexpected output set")
        for name, limit in limits.items():
            value = fetch(name, limit)
            if hashlib.sha256(value).hexdigest() != result["files"][name]["sha256"]:
                raise ValueError("Output differs from the recorded SHA-256")
    elif result["state"] != "failed":
        raise ValueError("Unknown execution state")
    if not (work / "readback.json").exists():
        write_new(work / "readback.json", {"execution": execution, "azure": status, "image": record["image"],
                                           "result": result, "remote": remote_prefix})
    print("verified", result["state"])


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("action", choices=["start", "read"])
    arguments.add_argument("--release", required=True, type=Path, help="Team 8B deployment release record")
    arguments.add_argument("--work", required=True, type=Path, help="Existing run-specific private directory")
    arguments.add_argument("--tag")
    arguments.add_argument("--rows-blob")
    arguments.add_argument("--rows-sha256")
    options = arguments.parse_args()
    work = options.work.resolve(strict=True)
    if not work.is_relative_to(Path.cwd().resolve()) or not work.is_dir():
        arguments.error("Select a run directory inside the current project")
    release = json.loads(options.release.read_bytes())
    if options.action == "start":
        if not options.tag or any(work.iterdir()):
            arguments.error("Start needs a non-empty image tag and an empty private directory")
        start(release, work, options.tag, options.rows_blob, options.rows_sha256)
    else:
        read(release, work)
