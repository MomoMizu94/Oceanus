"""Sensitive write approval using temporary files containing fake data only."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.tools.edits import apply_edit, prepare_edit


class SensitiveApplyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.target = self.root / ".env"
        self.raw = b"FAKE_VALUE=old\n"
        self.target.write_bytes(self.raw)
        self.proposal = prepare_edit(
            ".env", "old", "new", workspace_root=self.root,
            on_sensitive_approval=Mock(return_value=True),
        )

    def apply(self, **options):
        options.setdefault("on_edit_approval", Mock(return_value=True))
        return apply_edit(self.proposal, workspace_root=self.root, **options)

    def test_read_diff_and_write_approval_then_exact_write(self):
        events = []

        def sensitive(operation, path, reason):
            events.append(operation)
            self.assertEqual(path, str(self.target))
            return True

        def review(path, diff):
            events.append("diff")
            self.assertEqual(path, str(self.target))
            self.assertEqual(diff, self.proposal["diff"])
            return True

        result = self.apply(on_sensitive_approval=sensitive, on_edit_approval=review)
        self.assertEqual(events, ["read", "diff", "write"])
        self.assertEqual(result, f"Edited {self.target}.")
        self.assertEqual(self.target.read_bytes(), b"FAKE_VALUE=new\n")
        self.assertEqual(list(self.root.glob(".oceanus-edit-*")), [])

    def test_missing_read_permission_stops_before_open_or_diff(self):
        review = Mock(return_value=True)
        with patch("agent_core.tools.edits.os.open") as opened:
            with self.assertRaises(PermissionError):
                self.apply(on_edit_approval=review)
            opened.assert_not_called()
        review.assert_not_called()
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_denied_or_truthy_write_approval_never_creates_temporary_file(self):
        for decision in (False, 1, "yes"):
            with self.subTest(decision=decision):
                approval = Mock(side_effect=[True, decision])
                with patch("agent_core.tools.edits.NamedTemporaryFile") as temporary:
                    with self.assertRaises(PermissionError):
                        self.apply(on_sensitive_approval=approval)
                    temporary.assert_not_called()
                self.assertEqual([c.args[0] for c in approval.call_args_list], ["read", "write"])
                self.assertEqual(self.target.read_bytes(), self.raw)

    def test_denied_diff_does_not_request_sensitive_write(self):
        approval = Mock(return_value=True)
        with self.assertRaises(PermissionError):
            self.apply(on_sensitive_approval=approval, on_edit_approval=Mock(return_value=False))
        self.assertEqual([c.args[0] for c in approval.call_args_list], ["read"])
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_sensitive_alias_keeps_write_permission_requirement(self):
        target = self.root / "settings.txt"
        self.target.rename(target)
        self.target.symlink_to(target)
        self.proposal = prepare_edit(
            ".env", "old", "new", workspace_root=self.root,
            on_sensitive_approval=Mock(return_value=True),
        )
        approval = Mock(side_effect=[True, False])
        with self.assertRaises(PermissionError):
            self.apply(on_sensitive_approval=approval)
        self.assertEqual([c.args[:2] for c in approval.call_args_list],
                         [("read", str(target)), ("write", str(target))])
        self.assertEqual(target.read_bytes(), self.raw)
        self.assertTrue(self.target.is_symlink())

    def test_changes_during_write_approval_are_preserved(self):
        changed = b"FAKE_VALUE=changed_by_user\n"

        def approve(operation, path, reason):
            if operation == "write":
                self.target.write_bytes(changed)
            return True

        with patch("agent_core.tools.edits.NamedTemporaryFile") as temporary:
            with self.assertRaises(ValueError):
                self.apply(on_sensitive_approval=approve)
            temporary.assert_not_called()
        self.assertEqual(self.target.read_bytes(), changed)

    def test_cancellation_during_write_approval_prevents_writing(self):
        stopped = Event()

        def approve(operation, path, reason):
            if operation == "write":
                stopped.set()
            return True

        with patch("agent_core.tools.edits.NamedTemporaryFile") as temporary:
            with self.assertRaises(PermissionError):
                self.apply(on_sensitive_approval=approve, should_cancel=stopped.is_set)
            temporary.assert_not_called()
        self.assertEqual(self.target.read_bytes(), self.raw)


if __name__ == "__main__":
    unittest.main()
