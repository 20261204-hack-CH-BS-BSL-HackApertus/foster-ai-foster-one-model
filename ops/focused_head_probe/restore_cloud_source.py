"""Verify or restore the two private operator sources from their measured release.

From the private workspace, run the following with this script's path in TOOL.

    python3 -B "$TOOL" --source authorized-operator --output verified-operator
    python3 -B "$TOOL" --image "$LOCAL_PINNED_IMAGE" --socket "$LOCAL_UNIX_SOCKET"

Omit --output to verify only. A requested output must be a new directory in
an existing workspace parent. The digest-pinned Linux image must already be
available to the specified local Docker daemon. Image mode creates a stopped
container, copies two fixed members into memory and removes the container.
"""

import argparse
from contextlib import contextmanager, suppress
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile


IMAGE = "sha256:2d37a1d84faea22d803869a8e6b89967238ca1ba1053705915acc3a9c302b919"
SOURCES = {
    "entry.py": (9552, "4e582092bb18eb739b15287d7c13ad48297df4c574f1abfb5703fe3c219e53b8"),
    "runtime_cloud.py": (12782, "f2e334fc7527636a4f3ba0f944e1b4b9d914316fadc5a08ed76eaf0af05a5bd4"),
}
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def require(test):
    if not test:
        raise ValueError("operator source verification failed")


def shasum(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(name, raw):
    size, pin = SOURCES[name]
    require(len(raw) == size and shasum(raw) == pin)
    return raw


def components(root, path):
    absolute = path if path.is_absolute() else root / path
    parts = absolute.relative_to(root).parts
    require(".." not in parts)
    return parts


@contextmanager
def directory(root, parts):
    fd = os.open(root, DIR_FLAGS)
    try:
        for part in parts:
            child = os.open(part, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def from_directory(root, source):
    payload = {}
    with directory(root, components(root, source)) as parent:
        for name, (size, _) in SOURCES.items():
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_size == size)
                payload[name] = checked(name, stream.read(size + 1))
    return payload


def docker(socket, args, *, output=True):
    return subprocess.run(["docker", "--host", "unix://" + str(socket), *args], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE if output else subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, timeout=45, check=True).stdout


def member_body(name, archive):
    size, _ = SOURCES[name]
    require(0 < len(archive) <= size + 65536)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
        members = source.getmembers()
        require(len(members) == 1 and members[0].name == name and members[0].isreg() and members[0].size == size)
        with source.extractfile(members[0]) as stream:
            return checked(name, stream.read(size + 1))


def from_image(image, socket):
    require(re.fullmatch(r"[a-z0-9][a-z0-9./_:-]*@" + re.escape(IMAGE), image))
    require(socket is not None and socket.is_absolute() and stat.S_ISSOCK(socket.stat().st_mode))
    result = docker(socket, ["create", "--platform=linux/amd64", "--pull=never", "--network=none",
                     "--entrypoint=/bin/false", image]).strip()
    require(re.fullmatch(rb"[a-f0-9]{64}", result))
    container = result.decode("ascii")
    try:
        return {name: member_body(name, docker(socket, ["cp", container + ":/opt/head/" + name, "-"])) for name in SOURCES}
    finally:
        docker(socket, ["rm", "--volumes", container], output=False)


def write_new(root, output, payload):
    parts = components(root, output)
    require(parts)
    with directory(root, parts[:-1]) as parent:
        os.mkdir(parts[-1], mode=0o700, dir_fd=parent)
        target = os.open(parts[-1], DIR_FLAGS, dir_fd=parent)
        written = []
        try:
            for name, raw in payload.items():
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=target)
                written.append(name)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
            os.fsync(target)
            require(os.path.samestat(os.fstat(target), os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)))
        except BaseException:
            for name in written:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=target)
            with suppress(FileNotFoundError):
                if os.path.samestat(os.fstat(target), os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)):
                    os.rmdir(parts[-1], dir_fd=parent)
            raise
        finally:
            os.close(target)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "invalid restoration arguments\n")


def main(argv=None):
    parser = Parser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--source", type=Path, help="authorized local source directory inside the workspace")
    choice.add_argument("--image", help="already-pulled Linux image, including the verified digest")
    parser.add_argument("--socket", type=Path, help="absolute local Docker Unix socket path (required with --image)")
    parser.add_argument("--output", type=Path, help="new private directory inside the workspace; omit to verify only")
    args = parser.parse_args(argv)
    try:
        root = Path.cwd().resolve(strict=True)
        require((args.image is None) == (args.socket is None))
        payload = from_directory(root, args.source) if args.source is not None else from_image(args.image, args.socket)
        if args.output is not None:
            write_new(root, args.output, payload)
        print(json.dumps({"verified_files": len(payload), "bytes": sum(map(len, payload.values()))}, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, tarfile.TarError):
        print("operator source verification failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
