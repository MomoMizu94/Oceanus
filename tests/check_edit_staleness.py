"""Stale proposals must fail without altering the current file or proposal."""
import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools.edits import prepare_edit, verify_edit_snapshot


class EditStalenessTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.file = self.root / "demo.py"
        self.raw = b"# original comment\nreturn a - b\n"
        self.file.write_bytes(self.raw)
        self.proposal = prepare_edit("demo.py", "a - b", "a + b", workspace_root=self.root)

    def verify(self, **kwargs):
        return verify_edit_snapshot(self.proposal, workspace_root=self.root, **kwargs)

    def test_unchanged_file_passes_without_modifying_proposal_or_disk(self):
        before = copy.deepcopy(self.proposal)
        approval = Mock()
        current = self.verify(on_file_approval=approval)
        self.assertEqual(current, {"path": str(self.file), "content": self.raw.decode(),
                                   "sha256": self.proposal["original_sha256"]})
        self.assertEqual(self.proposal, before)
        self.assertEqual(self.file.read_bytes(), self.raw)
        approval.assert_not_called()

    def test_changed_target_is_rejected(self):
        changed = self.raw.replace(b"a - b", b"a * b")
        self.file.write_bytes(changed)
        before = copy.deepcopy(self.proposal)
        with self.assertRaises(ValueError):
            self.verify()
        self.assertEqual(self.file.read_bytes(), changed)
        self.assertEqual(self.proposal, before)

    def test_changes_outside_replacement_are_also_rejected(self):
        self.file.write_bytes(self.raw.replace(b"original", b"modified"))
        self.assertIn(b"a - b", self.file.read_bytes())
        with self.assertRaises(ValueError):
            self.verify()

    def test_same_size_and_restored_timestamp_do_not_hide_changes(self):
        before = self.file.stat()
        self.file.write_bytes(self.raw.replace(b"a - b", b"a * b"))
        os.utime(self.file, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(self.file.stat().st_size, before.st_size)
        self.assertEqual(self.file.stat().st_mtime_ns, before.st_mtime_ns)
        with self.assertRaises(ValueError):
            self.verify()

    def test_line_ending_changes_are_rejected(self):
        self.file.write_bytes(self.raw.replace(b"\n", b"\r\n"))
        with self.assertRaises(ValueError):
            self.verify()

    def test_missing_file_is_not_recreated(self):
        self.file.unlink()
        with self.assertRaises(FileNotFoundError):
            self.verify()
        self.assertFalse(self.file.exists())

    def test_unreadable_snapshot_errors_are_preserved(self):
        for raw, error in ((b"\xff", UnicodeDecodeError), (b"bad\x00text", ValueError),
                           (b"x" * 1_000_001, ValueError)):
            with self.subTest(raw_length=len(raw)):
                self.file.write_bytes(raw)
                with self.assertRaises(error):
                    self.verify()
                self.assertEqual(self.file.read_bytes(), raw)

    def test_redirect_to_same_contents_is_rejected(self):
        target = self.root / "other.py"
        target.write_bytes(self.raw)
        self.file.unlink()
        self.file.symlink_to(target)
        with self.assertRaises(ValueError):
            self.verify()
        self.assertTrue(self.file.is_symlink())
        self.assertEqual(target.read_bytes(), self.raw)

    def test_new_external_target_requires_approval_before_open(self):
        target = self.base / "outside.py"
        target.write_bytes(self.raw)
        self.file.unlink()
        self.file.symlink_to(target)
        with patch("agent_core.tools.edits.os.open") as opened:
            with self.assertRaises(PermissionError):
                self.verify()
            opened.assert_not_called()
        approval = Mock(return_value=True)
        with self.assertRaises(ValueError):
            self.verify(on_file_approval=approval)
        approval.assert_called_once_with("read", str(target))

    def test_external_read_approval_is_required_again(self):
        target = self.base / "outside.py"
        target.write_bytes(self.raw)
        approval = Mock(return_value=True)
        self.proposal = prepare_edit(str(target), "a - b", "a + b",
                                     workspace_root=self.root, on_file_approval=approval)
        approval.reset_mock()
        with self.assertRaises(PermissionError):
            self.verify()
        self.verify(on_file_approval=approval)
        approval.assert_called_once_with("read", str(target))
        self.assertEqual(target.read_bytes(), self.raw)

    def test_change_during_read_approval_is_detected(self):
        target = self.base / "outside.py"
        target.write_bytes(self.raw)
        self.proposal = prepare_edit(str(target), "a - b", "a + b", workspace_root=self.root,
                                     on_file_approval=Mock(return_value=True))

        def approve(operation, path):
            target.write_bytes(b"edited while approval was pending\n")
            return True

        with self.assertRaises(ValueError):
            self.verify(on_file_approval=approve)
        self.assertEqual(target.read_bytes(), b"edited while approval was pending\n")

    def test_identical_rewrite_passes_content_check(self):
        # This checks current bytes, not every historical write or inode identity.
        self.file.write_bytes(b"temporary different contents")
        self.file.write_bytes(self.raw)
        self.assertEqual(self.verify()["sha256"], self.proposal["original_sha256"])


if __name__ == "__main__":
    unittest.main()
