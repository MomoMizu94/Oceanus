"""Approved atomic edits. All writes are confined to temporary fixtures."""
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools.edits import apply_edit, prepare_edit


class ApplyEditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / "demo.py"
        self.raw = b"# keep\nreturn a - b\n"
        self.target.write_bytes(self.raw)
        self.proposal = prepare_edit("demo.py", "a - b", "a + b", workspace_root=self.root)

    def apply(self, **kwargs):
        return apply_edit(self.proposal, workspace_root=self.root, **kwargs)

    def assert_no_temporary_files(self):
        self.assertEqual(list(self.root.glob(".oceanus-edit-*")), [])
        self.assertEqual(list(self.base.glob(".oceanus-edit-*")), [])

    def test_approved_edit_writes_exact_contents_and_preserves_permissions(self):
        self.target.chmod(0o751)
        approval = Mock(return_value=True)
        self.assertEqual(self.apply(on_edit_approval=approval), f"Edited {self.target}.")
        approval.assert_called_once_with(str(self.target), self.proposal["diff"])
        self.assertEqual(self.target.read_bytes(), b"# keep\nreturn a + b\n")
        self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o751)
        self.assert_no_temporary_files()

    def test_bom_crlf_and_no_final_newline_survive_writing(self):
        raw = "\ufeff# 日本語🙂\r\nreturn a - b".encode("utf-8")
        self.target.write_bytes(raw)
        self.proposal = prepare_edit("demo.py", "a - b", "a + b", workspace_root=self.root)
        self.apply(on_edit_approval=Mock(return_value=True))
        self.assertEqual(self.target.read_bytes(), raw.replace(b"a - b", b"a + b"))

    def test_ownership_check_uses_effective_user_id(self):
        # A changed real UID must not override the effective UID used by permissions.
        owner = self.target.stat().st_uid
        with patch("agent_core.tools.edits.os.getuid", return_value=owner + 1):
            self.apply(on_edit_approval=Mock(return_value=True))
        self.assertEqual(self.target.read_bytes(), b"# keep\nreturn a + b\n")

    def test_missing_denied_and_truthy_approval_never_write(self):
        for approval in (None, Mock(return_value=False), Mock(return_value=1)):
            with self.subTest(approval=approval):
                with patch("agent_core.tools.edits.NamedTemporaryFile") as temporary:
                    with self.assertRaises(PermissionError):
                        self.apply(on_edit_approval=approval)
                    temporary.assert_not_called()
                self.assertEqual(self.target.read_bytes(), self.raw)

    def test_stale_before_approval_does_not_prompt(self):
        self.target.write_bytes(b"user changes\n")
        approval = Mock(return_value=True)
        with self.assertRaises(ValueError):
            self.apply(on_edit_approval=approval)
        approval.assert_not_called()
        self.assertEqual(self.target.read_bytes(), b"user changes\n")

    def test_changes_during_diff_approval_are_preserved(self):
        def approve(path, diff):
            self.target.write_bytes(b"changed during review\n")
            return True

        with self.assertRaises(ValueError):
            self.apply(on_edit_approval=approve)
        self.assertEqual(self.target.read_bytes(), b"changed during review\n")
        self.assert_no_temporary_files()

    def test_changes_while_writing_temporary_file_are_preserved(self):
        real_fsync = os.fsync

        def change_after_flush(descriptor):
            real_fsync(descriptor)
            self.target.write_bytes(b"another editor saved\n")

        with patch("agent_core.tools.edits.os.fsync", side_effect=change_after_flush):
            with self.assertRaises(ValueError):
                self.apply(on_edit_approval=Mock(return_value=True))
        self.assertEqual(self.target.read_bytes(), b"another editor saved\n")
        self.assert_no_temporary_files()

    def test_identical_inode_replacement_during_approval_is_rejected(self):
        def approve(path, diff):
            other = self.root / "replacement"
            other.write_bytes(self.raw)
            os.replace(other, self.target)
            return True

        with self.assertRaises(ValueError):
            self.apply(on_edit_approval=approve)
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assert_no_temporary_files()

    def test_metadata_changes_during_approval_are_rejected(self):
        def approve(path, diff):
            self.target.chmod(0o400)
            return True

        with self.assertRaises(ValueError):
            self.apply(on_edit_approval=approve)
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o400)

    def test_symlink_redirect_during_approval_does_not_write_other_file(self):
        other = self.root / "other.py"
        other.write_bytes(self.raw)

        def approve(path, diff):
            self.target.unlink()
            self.target.symlink_to(other)
            return True

        with self.assertRaises(ValueError):
            self.apply(on_edit_approval=approve)
        self.assertEqual(other.read_bytes(), self.raw)
        self.assertTrue(self.target.is_symlink())

    def test_callback_cannot_mutate_the_proposal_being_applied(self):
        def approve(path, diff):
            self.proposal["updated_content"] = "unreviewed change"
            self.proposal["path"] = str(self.root / "unreviewed.py")
            return True

        self.apply(on_edit_approval=approve)
        self.assertEqual(self.target.read_bytes(), b"# keep\nreturn a + b\n")
        self.assertFalse((self.root / "unreviewed.py").exists())

    def test_invalid_proposals_fail_before_diff_approval(self):
        for change in ({"diff": "fake preview"}, {"updated_content": None},
                       {"updated_content": "\x00"}, {"updated_content": "x" * 1_000_001},
                       {"updated_content": self.raw.decode()}, {"updated_content": "\ud800"}):
            with self.subTest(change_key=list(change)):
                proposal = self.proposal | change
                approval = Mock(return_value=True)
                with self.assertRaises((ValueError, TypeError)):
                    apply_edit(proposal, workspace_root=self.root, on_edit_approval=approval)
                approval.assert_not_called()
                self.assertEqual(self.target.read_bytes(), self.raw)

    def test_hard_links_and_extended_attributes_are_rejected(self):
        alias = self.root / "alias.py"
        os.link(self.target, alias)
        approval = Mock(return_value=True)
        with self.assertRaises(ValueError):
            self.apply(on_edit_approval=approval)
        alias.unlink()
        with patch("agent_core.tools.edits.os.listxattr", return_value=["user.metadata"]):
            with self.assertRaises(ValueError):
                self.apply(on_edit_approval=approval)
        approval.assert_not_called()
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_special_permission_bits_are_rejected(self):
        self.target.chmod(0o4755)
        with self.assertRaises(ValueError):
            self.apply(on_edit_approval=Mock(return_value=True))
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_io_failures_preserve_original_and_remove_temporary_file(self):
        for function in ("NamedTemporaryFile", "os.fchmod", "os.fsync", "os.replace"):
            with self.subTest(function=function):
                with patch("agent_core.tools.edits." + function, side_effect=OSError("simulated failure")):
                    with self.assertRaises(OSError):
                        self.apply(on_edit_approval=Mock(return_value=True))
                self.assertEqual(self.target.read_bytes(), self.raw)
                self.assert_no_temporary_files()

    def test_external_read_and_write_require_separate_permissions(self):
        external = self.base / "outside.py"
        external.write_bytes(self.raw)
        self.proposal = prepare_edit(str(external), "a - b", "a + b", workspace_root=self.root,
                                     on_file_approval=Mock(return_value=True))
        calls = []

        def allow_read_only(operation, path):
            calls.append((operation, path))
            return operation == "read"

        with self.assertRaises(PermissionError):
            self.apply(on_file_approval=allow_read_only, on_edit_approval=Mock(return_value=True))
        self.assertEqual(calls, [("read", str(external)), ("write", str(external))])
        self.assertEqual(external.read_bytes(), self.raw)
        approval = Mock(return_value=True)
        self.apply(on_file_approval=approval, on_edit_approval=Mock(return_value=True))
        self.assertEqual(approval.call_count, 2)
        self.assertEqual(external.read_bytes(), b"# keep\nreturn a + b\n")
        self.assert_no_temporary_files()

    def test_change_during_external_write_approval_is_rejected(self):
        external = self.base / "outside.py"
        external.write_bytes(self.raw)
        self.proposal = prepare_edit(str(external), "a - b", "a + b", workspace_root=self.root,
                                     on_file_approval=Mock(return_value=True))

        def approve(operation, path):
            if operation == "write":
                external.write_bytes(b"changed at last approval\n")
            return True

        with self.assertRaises(ValueError):
            self.apply(on_file_approval=approve, on_edit_approval=Mock(return_value=True))
        self.assertEqual(external.read_bytes(), b"changed at last approval\n")
        self.assert_no_temporary_files()

    def test_temp_is_in_target_directory_and_original_exists_until_replace(self):
        real_replace = os.replace

        def replace(source, destination):
            self.assertEqual(Path(source).parent, self.target.parent)
            self.assertEqual(self.target.read_bytes(), self.raw)
            self.assertEqual(Path(source).read_bytes(), b"# keep\nreturn a + b\n")
            return real_replace(source, destination)

        with patch("agent_core.tools.edits.os.replace", side_effect=replace):
            self.apply(on_edit_approval=Mock(return_value=True))
        self.assert_no_temporary_files()


if __name__ == "__main__":
    unittest.main()
