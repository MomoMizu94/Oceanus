"""Read-only edit snapshots. Uses temporary files and no model calls."""
from contextlib import chdir
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools.edits import read_edit_snapshot


class EditSnapshotTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.file = self.root / "demo.txt"
        self.file.write_bytes(b"original\n")
        self.external = self.base / "external.txt"
        self.external.write_bytes(b"outside\n")

    def test_snapshot_preserves_exact_text_and_does_not_write(self):
        raw = "\ufeff# 日本語🙂\r\n\treturn 1\r\n# no final newline".encode("utf-8")
        self.file.write_bytes(raw)
        approval = Mock()
        snapshot = read_edit_snapshot("demo.txt", workspace_root=self.root,
                                      on_file_approval=approval)
        self.assertEqual(snapshot, {"path": str(self.file), "content": raw.decode("utf-8"),
                                    "sha256": hashlib.sha256(raw).hexdigest()})
        self.assertEqual(self.file.read_bytes(), raw)
        approval.assert_not_called()

    def test_empty_file_is_valid(self):
        self.file.write_bytes(b"")
        snapshot = read_edit_snapshot("demo.txt", workspace_root=self.root)
        self.assertEqual(snapshot["content"], "")
        self.assertEqual(snapshot["sha256"], hashlib.sha256(b"").hexdigest())

    def test_relative_path_uses_workspace_not_current_directory(self):
        with chdir(self.base):
            self.assertEqual(read_edit_snapshot("demo.txt", workspace_root=self.root)["path"],
                             str(self.file))

    def test_byte_limit_accepts_exact_fit_and_rejects_one_more(self):
        self.file.write_bytes(b"a" * 1_000_000)
        self.assertEqual(len(read_edit_snapshot("demo.txt", workspace_root=self.root)["content"]),
                         1_000_000)
        self.file.write_bytes(b"a" * 1_000_001)
        with self.assertRaises(ValueError):
            read_edit_snapshot("demo.txt", workspace_root=self.root)

    def test_limit_counts_bytes_not_characters(self):
        self.file.write_bytes(("🙂" * 250_001).encode("utf-8"))
        with self.assertRaises(ValueError):
            read_edit_snapshot("demo.txt", workspace_root=self.root)

    def test_invalid_utf8_and_nul_are_rejected_without_changes(self):
        for raw, error in ((b"\xff", UnicodeDecodeError), (b"abc\x00def", ValueError)):
            with self.subTest(raw=raw):
                self.file.write_bytes(raw)
                with self.assertRaises(error):
                    read_edit_snapshot("demo.txt", workspace_root=self.root)
                self.assertEqual(self.file.read_bytes(), raw)

    def test_missing_file_and_directory_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            read_edit_snapshot("missing.txt", workspace_root=self.root)
        self.assertFalse((self.root / "missing.txt").exists())
        with self.assertRaises((ValueError, IsADirectoryError)):
            read_edit_snapshot(".", workspace_root=self.root)

    def test_denial_or_missing_approval_prevents_open(self):
        for approval in (None, Mock(return_value=False), Mock(return_value=1)):
            with self.subTest(approval=approval), patch("agent_core.tools.edits.os.open") as opened:
                with self.assertRaises(PermissionError):
                    read_edit_snapshot(str(self.external), workspace_root=self.root,
                                       on_file_approval=approval)
                opened.assert_not_called()

    def test_descriptor_is_closed_after_success_or_rejection(self):
        real_open = os.open
        descriptors = []

        def track_open(*args, **kwargs):
            descriptor = real_open(*args, **kwargs)
            descriptors.append(descriptor)
            return descriptor

        with patch("agent_core.tools.edits.os.open", side_effect=track_open):
            read_edit_snapshot("demo.txt", workspace_root=self.root)
            with self.assertRaises((ValueError, IsADirectoryError)):
                read_edit_snapshot(".", workspace_root=self.root)
        for descriptor in descriptors:
            with self.assertRaises(OSError):
                os.fstat(descriptor)

    def test_external_read_approval_is_requested_each_time(self):
        approval = Mock(return_value=True)
        for _ in range(2):
            snapshot = read_edit_snapshot("../external.txt", workspace_root=self.root,
                                          on_file_approval=approval)
            self.assertEqual(snapshot["content"], "outside\n")
        self.assertEqual(approval.call_count, 2)
        approval.assert_called_with("read", str(self.external))

    def test_symlinks_are_resolved_before_approval(self):
        (self.root / "internal-link").symlink_to(self.file)
        (self.root / "external-link").symlink_to(self.external)
        self.assertEqual(read_edit_snapshot("internal-link", workspace_root=self.root)["path"],
                         str(self.file))
        with self.assertRaises(PermissionError):
            read_edit_snapshot("external-link", workspace_root=self.root)
        approval = Mock(return_value=True)
        read_edit_snapshot("external-link", workspace_root=self.root, on_file_approval=approval)
        approval.assert_called_once_with("read", str(self.external))

    def test_changed_content_or_line_endings_change_fingerprint(self):
        fingerprints = []
        for raw in (b"original\n", b"original\r\n", b"changed\n"):
            self.file.write_bytes(raw)
            fingerprints.append(read_edit_snapshot("demo.txt", workspace_root=self.root)["sha256"])
        self.assertEqual(len(set(fingerprints)), 3)

    def test_fifo_is_rejected_without_waiting_for_a_writer(self):
        # Run in a child so an accidental blocking open fails after a timeout.
        import multiprocessing
        fifo = self.root / "pipe"
        os.mkfifo(fifo)
        context = multiprocessing.get_context("fork")

        def check():
            try:
                read_edit_snapshot("pipe", workspace_root=self.root)
            except ValueError:
                return
            raise AssertionError("FIFO was accepted")

        process = context.Process(target=check)
        process.start()
        try:
            process.join(3)
            self.assertFalse(process.is_alive(), "Reading a FIFO blocked")
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()


if __name__ == "__main__":
    unittest.main()
