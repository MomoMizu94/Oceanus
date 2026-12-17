"""Cooperative cancellation before the atomic replacement. No model calls."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.tools.edits import apply_edit, prepare_edit, verify_edit_snapshot


class EditCancellationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / "demo.py"
        self.raw = b"return a - b\n"
        self.target.write_bytes(self.raw)
        self.proposal = prepare_edit("demo.py", "a - b", "a + b", workspace_root=self.root)
        self.stop = Event()
        self.approval = Mock(return_value=True)

    def apply(self, **kwargs):
        return apply_edit(self.proposal, workspace_root=self.root,
                          on_edit_approval=self.approval, should_cancel=self.stop.is_set, **kwargs)

    def assert_original_preserved(self):
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertEqual(list(self.root.glob(".oceanus-edit-*")), [])

    def test_pre_cancelled_skips_read_approval_and_temporary_file(self):
        self.stop.set()
        with patch("agent_core.tools.edits.verify_edit_snapshot") as verify:
            with patch("agent_core.tools.edits.NamedTemporaryFile") as temporary:
                with self.assertRaisesRegex(PermissionError, "cancelled"):
                    self.apply()
                verify.assert_not_called()
                temporary.assert_not_called()
        self.approval.assert_not_called()
        self.assert_original_preserved()

    def test_cancellation_during_initial_verification_skips_dialog(self):
        def verify(*args, **kwargs):
            current = verify_edit_snapshot(*args, **kwargs)
            self.stop.set()
            return current

        with patch("agent_core.tools.edits.verify_edit_snapshot", side_effect=verify):
            with self.assertRaises(PermissionError):
                self.apply()
        self.approval.assert_not_called()
        self.assert_original_preserved()

    def test_approval_followed_by_cancel_does_not_write(self):
        def approve(path, diff):
            self.stop.set()
            return True

        self.approval.side_effect = approve
        with patch("agent_core.tools.edits.NamedTemporaryFile") as temporary:
            with self.assertRaises(PermissionError):
                self.apply()
            temporary.assert_not_called()
        self.assert_original_preserved()

    def test_cancel_during_external_write_approval_skips_staging(self):
        external = self.base / "external.py"
        external.write_bytes(self.raw)
        self.proposal = prepare_edit(str(external), "a - b", "a + b", workspace_root=self.root,
                                     on_file_approval=Mock(return_value=True))

        def approve(operation, path):
            if operation == "write":
                self.stop.set()
            return True

        with patch("agent_core.tools.edits.NamedTemporaryFile") as temporary:
            with self.assertRaises(PermissionError):
                self.apply(on_file_approval=approve)
            temporary.assert_not_called()
        self.assertEqual(external.read_bytes(), self.raw)

    def test_cancel_during_temporary_save_removes_temporary_file(self):
        real_fsync = os.fsync

        def flush_then_cancel(descriptor):
            real_fsync(descriptor)
            self.stop.set()

        with patch("agent_core.tools.edits.os.fsync", side_effect=flush_then_cancel):
            with patch("agent_core.tools.edits.os.replace") as replace:
                with self.assertRaises(PermissionError):
                    self.apply()
                replace.assert_not_called()
        self.assert_original_preserved()

    def test_cancel_during_final_verification_prevents_replace(self):
        calls = 0

        def verify(*args, **kwargs):
            nonlocal calls
            current = verify_edit_snapshot(*args, **kwargs)
            calls += 1
            if list(self.root.glob(".oceanus-edit-*")):
                self.stop.set()
            return current

        with patch("agent_core.tools.edits.verify_edit_snapshot", side_effect=verify):
            with patch("agent_core.tools.edits.os.replace") as replace:
                with self.assertRaises(PermissionError):
                    self.apply()
                replace.assert_not_called()
        self.assertGreaterEqual(calls, 2)
        self.assert_original_preserved()

    def test_after_commit_cancellation_does_not_claim_nothing_was_written(self):
        real_replace = os.replace

        def replace_then_cancel(source, target):
            real_replace(source, target)
            self.stop.set()

        with patch("agent_core.tools.edits.os.replace", side_effect=replace_then_cancel):
            self.assertEqual(self.apply(), f"Edited {self.target}.")
        self.assertEqual(self.target.read_bytes(), b"return a + b\n")

    def test_later_call_can_succeed_after_cancellation_is_cleared(self):
        self.stop.set()
        with self.assertRaises(PermissionError):
            self.apply()
        self.stop.clear()
        self.apply()
        self.assertEqual(self.target.read_bytes(), b"return a + b\n")
        self.approval.assert_called_once()


if __name__ == "__main__":
    unittest.main()
