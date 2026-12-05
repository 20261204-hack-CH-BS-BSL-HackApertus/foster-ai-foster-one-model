"""Exercise the offline two-file restorer with invented source bytes only."""

from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import socket
import stat
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import restore_cloud_source as restore


class RestoreTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "fictional-source"
        self.source.mkdir()
        self.payload = {"entry.py": b"# Fictional entry\n", "runtime_cloud.py": b"# Fictional source bridge\n"}
        for name, raw in self.payload.items():
            (self.source / name).write_bytes(raw)
        pins = {name: (len(raw), restore.shasum(raw)) for name, raw in self.payload.items()}
        binding = patch.object(restore, "SOURCES", pins)
        binding.start()
        self.addCleanup(binding.stop)
        self.output = self.root / "restored"

    def run_tool(self, *args):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = restore.main([str(arg) for arg in args])
            return code, out.getvalue(), err.getvalue()
        finally:
            os.chdir(previous)

    def test_verify_and_private_restore_ignore_unlisted_sentinel(self):
        os.mkfifo(self.source / "unlisted-fifo")
        self.assertEqual(0, self.run_tool("--source", self.source)[0])
        self.assertFalse(self.output.exists())
        code, out, err = self.run_tool("--source", self.source, "--output", self.output)
        self.assertEqual((0, ""), (code, err))
        self.assertNotIn(str(self.root), out)
        self.assertEqual(0o700, stat.S_IMODE(self.output.stat().st_mode))
        for name, raw in self.payload.items():
            self.assertEqual(raw, (self.output / name).read_bytes())
            self.assertEqual(0o600, stat.S_IMODE((self.output / name).stat().st_mode))

    def test_corrupt_last_source_writes_nothing(self):
        (self.source / "runtime_cloud.py").write_bytes(b"x" * len(self.payload["runtime_cloud.py"]))
        code, out, err = self.run_tool("--source", self.source, "--output", self.output)
        self.assertEqual((1, "", "operator source verification failed\n"), (code, out, err))
        self.assertFalse(self.output.exists())

    def test_symlink_and_fifo_inputs_rejected(self):
        path = self.source / "entry.py"
        target = self.source / "fictional-backup"
        path.rename(target)
        path.symlink_to(target)
        self.assertEqual(1, self.run_tool("--source", self.source)[0])
        path.unlink()
        os.mkfifo(path)
        self.assertEqual(1, self.run_tool("--source", self.source)[0])

    def test_no_overwrite_or_symlinked_destination_parent(self):
        self.output.mkdir()
        self.assertEqual(1, self.run_tool("--source", self.source, "--output", self.output)[0])
        self.assertFalse((self.output / "entry.py").exists())
        link = self.root / "fictional-link"
        link.symlink_to(self.output, target_is_directory=True)
        self.assertEqual(1, self.run_tool("--source", self.source, "--output", link / "sub")[0])
        self.assertFalse((self.output / "sub").exists())
        self.assertEqual(1, self.run_tool("--source", self.source, "--output", self.root / ".." / "outside")[0])

    def archive(self, name, bad_member=False):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w") as tar:
            info = tarfile.TarInfo("../other" if bad_member else name)
            info.size = len(self.payload[name])
            tar.addfile(info, io.BytesIO(self.payload[name]))
        return data.getvalue()

    def image_args(self):
        sock = socket.socket(socket.AF_UNIX)
        self.addCleanup(sock.close)
        path = self.root / "docker.sock"
        sock.bind(str(path))
        return ["--image", "example.invalid/test/probe@" + restore.IMAGE, "--socket", path]

    def test_stopped_local_image_extracts_only_named_members(self):
        calls = []
        def fake(socket_path, args, *, output=True):
            calls.append(args)
            if args[0] == "create":
                self.assertIn("--pull=never", args)
                self.assertIn("--network=none", args)
                return b"a" * 64
            if args[0] == "cp":
                return self.archive(args[1].split("/")[-1])
        with patch.object(restore, "docker", fake):
            self.assertEqual(0, self.run_tool(*self.image_args(), "--output", self.output)[0])
        self.assertEqual(["create", "cp", "cp", "rm"], [args[0] for args in calls])
        self.assertEqual(self.payload["entry.py"], (self.output / "entry.py").read_bytes())

    def test_wrong_digest_or_member_never_restores_and_stopped_container_is_removed(self):
        args = self.image_args()
        with patch.object(restore, "docker") as run:
            self.assertEqual(1, self.run_tool("--image", "example.invalid/test/probe:latest", *args[2:])[0])
            run.assert_not_called()
            run.side_effect = [b"b" * 64, self.archive("entry.py", bad_member=True), None]
            self.assertEqual(1, self.run_tool(*args, "--output", self.output)[0])
            self.assertEqual("rm", run.call_args.args[1][0])
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
