"""Sensitive-path boundaries using temporary fake data and mocked approvals."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.guardrails import resolve_workspace_path
from agent_core.memory.session import load_session, save_session
from agent_core.output_store import save_output_log
from agent_core.sensitive_paths import sensitive_path_reason
from agent_core.tools.directories import list_directory
from agent_core.tools.edits import edit_file
from agent_core.tools.files import read_file, read_file_page, write_file
from agent_core.tools.search import search_files


class SensitiveAccessTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / ".env"
        self.target.write_text("FAKE_VALUE=example\n", encoding="utf-8")
        self.reason = sensitive_path_reason(self.target)

    def test_internal_sensitive_path_requires_its_own_callback(self):
        external = Mock(return_value=True)
        with self.assertRaisesRegex(PermissionError, "Sensitive.*requires approval"):
            resolve_workspace_path(".env", self.root, on_file_approval=external)
        external.assert_not_called()

    def test_approval_receives_operation_resolved_path_and_reason(self):
        sensitive = Mock(return_value=True)
        external = Mock(return_value=True)
        result = resolve_workspace_path(".env", self.root,
                                        on_sensitive_approval=sensitive,
                                        on_file_approval=external)
        self.assertEqual(result, self.target)
        sensitive.assert_called_once_with("read", str(self.target), self.reason)
        external.assert_not_called()

    def test_only_explicit_true_grants_sensitive_access(self):
        for decision in (False, None, 1, "yes"):
            with self.subTest(decision=decision):
                approval = Mock(return_value=decision)
                with self.assertRaisesRegex(PermissionError, "Sensitive.*denied"):
                    resolve_workspace_path(".env", self.root,
                                           on_sensitive_approval=approval)
                approval.assert_called_once()

    def test_read_write_and_later_requests_require_fresh_decisions(self):
        approval = Mock(side_effect=[True, False, True])
        resolve_workspace_path(".env", self.root, on_sensitive_approval=approval)
        with self.assertRaises(PermissionError):
            resolve_workspace_path(".env", self.root, operation="write",
                                   on_sensitive_approval=approval)
        resolve_workspace_path(".env", self.root, on_sensitive_approval=approval)
        self.assertEqual([call.args[0] for call in approval.call_args_list],
                         ["read", "write", "read"])

    def test_external_sensitive_path_requires_both_decisions(self):
        target = self.base / ".env.production"
        events = []
        def sensitive(operation, path, reason):
            events.append(("sensitive", operation, path))
            return True
        def external(operation, path):
            events.append(("external", operation, path))
            return True
        result = resolve_workspace_path(str(target), self.root, operation="write",
                                        on_sensitive_approval=sensitive,
                                        on_file_approval=external)
        self.assertEqual(result, target)
        self.assertEqual(events, [("sensitive", "write", str(target)),
                                  ("external", "write", str(target))])
        self.assertFalse(target.exists())
        with self.assertRaisesRegex(PermissionError, "External.*requires approval"):
            resolve_workspace_path(str(target), self.root,
                                   on_sensitive_approval=Mock(return_value=True))
        with self.assertRaisesRegex(PermissionError, "External.*denied"):
            resolve_workspace_path(str(target), self.root,
                                   on_sensitive_approval=Mock(return_value=True),
                                   on_file_approval=Mock(return_value=False))
        external = Mock(return_value=True)
        with self.assertRaisesRegex(PermissionError, "Sensitive.*denied"):
            resolve_workspace_path(str(target), self.root,
                                   on_sensitive_approval=Mock(return_value=False),
                                   on_file_approval=external)
        external.assert_not_called()

    def test_ordinary_internal_and_external_access_keeps_existing_rules(self):
        sensitive = Mock(return_value=False)
        external = Mock(return_value=True)
        self.assertEqual(resolve_workspace_path("main.py", self.root,
                                               on_sensitive_approval=sensitive,
                                               on_file_approval=external),
                         self.root / "main.py")
        external.assert_not_called()
        target = self.base / "outside.txt"
        self.assertEqual(resolve_workspace_path(str(target), self.root,
                                               on_sensitive_approval=sensitive,
                                               on_file_approval=external), target)
        external.assert_called_once_with("read", str(target))
        sensitive.assert_not_called()

    def test_ordinary_symlink_name_cannot_hide_sensitive_target(self):
        link = self.root / "settings.txt"
        link.symlink_to(self.target)
        with self.assertRaises(PermissionError):
            resolve_workspace_path(str(link), self.root)
        approval = Mock(return_value=True)
        self.assertEqual(resolve_workspace_path(str(link), self.root,
                                               on_sensitive_approval=approval), self.target)
        approval.assert_called_once_with("read", str(self.target), self.reason)

    def test_sensitive_symlink_name_cannot_hide_behind_ordinary_target(self):
        ordinary = self.root / "settings.txt"
        ordinary.write_text("Fake data", encoding="utf-8")
        link = self.root / ".env.local"
        link.symlink_to(ordinary)
        with self.assertRaises(PermissionError):
            resolve_workspace_path(str(link), self.root)
        approval = Mock(return_value=True)
        self.assertEqual(resolve_workspace_path(str(link), self.root,
                                               on_sensitive_approval=approval), ordinary)
        approval.assert_called_once_with("read", str(ordinary), sensitive_path_reason(link))

    def test_protected_directory_alias_and_relative_path_are_checked(self):
        ordinary = self.root / "config"
        ordinary.mkdir()
        alias = self.root / ".aws"
        alias.symlink_to(ordinary, target_is_directory=True)
        with self.assertRaises(PermissionError):
            resolve_workspace_path(".aws/new.json", self.root, operation="write")
        approval = Mock(return_value=True)
        result = resolve_workspace_path(".aws/new.json", self.root, operation="write",
                                        on_sensitive_approval=approval)
        self.assertEqual(result, ordinary / "new.json")
        self.assertFalse(result.exists())

    def test_requested_symlink_changed_during_approval_is_rejected(self):
        other = self.root / "other.txt"
        other.write_text("Other", encoding="utf-8")
        link = self.root / "link"
        link.symlink_to(self.target)
        def redirect(operation, path, reason):
            link.unlink()
            link.symlink_to(other)
            return True
        with self.assertRaisesRegex(PermissionError, "Path changed"):
            resolve_workspace_path(str(link), self.root, on_sensitive_approval=redirect)

    def test_resolved_target_changed_during_approval_is_rejected(self):
        other = self.root / "other.txt"
        other.write_text("Other", encoding="utf-8")
        def redirect(operation, path, reason):
            self.target.unlink()
            self.target.symlink_to(other)
            return True
        with self.assertRaisesRegex(PermissionError, "Path changed"):
            resolve_workspace_path(".env", self.root, on_sensitive_approval=redirect)
        self.assertEqual(other.read_text(), "Other")

    def test_target_changed_during_second_approval_is_rejected(self):
        target = self.base / ".env.production"
        target.write_text("Fake", encoding="utf-8")
        def redirect(operation, path):
            target.unlink()
            target.symlink_to(self.target)
            return True
        with self.assertRaisesRegex(PermissionError, "Path changed"):
            resolve_workspace_path(str(target), self.root,
                                   on_sensitive_approval=Mock(return_value=True),
                                   on_file_approval=redirect)

    def test_file_tools_deny_before_io_without_sensitive_callback(self):
        options = {"workspace_root": self.root, "on_file_approval": Mock(return_value=True)}
        with patch.object(Path, "read_text") as read:
            with self.assertRaises(PermissionError):
                read_file(".env", **options)
            read.assert_not_called()
        with patch.object(Path, "open") as opened:
            with self.assertRaises(PermissionError):
                read_file_page(".env", **options)
            opened.assert_not_called()
        with patch.object(Path, "write_text") as write:
            with self.assertRaises(PermissionError):
                write_file(".env", "Changed", **options)
            write.assert_not_called()
        review = Mock(return_value=True)
        with patch("agent_core.tools.edits.os.open") as opened:
            with self.assertRaises(PermissionError):
                edit_file(".env", "example", "changed", on_edit_approval=review, **options)
            opened.assert_not_called()
        review.assert_not_called()
        self.assertEqual(self.target.read_text(), "FAKE_VALUE=example\n")

    def test_protected_directory_requests_deny_before_scanning(self):
        directory = self.root / ".aws"
        directory.mkdir()
        with patch("os.scandir") as scan:
            with self.assertRaises(PermissionError):
                list_directory(".aws", workspace_root=self.root,
                               on_file_approval=Mock(return_value=True))
            with self.assertRaises(PermissionError):
                search_files(".aws", "fake", workspace_root=self.root,
                             on_search_approval=Mock(return_value=True))
            scan.assert_not_called()

    def test_session_save_and_load_still_use_application_io(self):
        directory = self.root / ".local/share/oceanus/sessions"
        directory.mkdir(parents=True)
        path = directory / "chat.json"
        history = [{"role": "user", "content": "Fake conversation"}]
        save_session(path, history)
        self.assertEqual(load_session(path), history)
        with self.assertRaises(PermissionError):
            read_file_page(str(path), workspace_root=self.root)

    def test_log_storage_still_works_but_tool_retrieval_needs_approval(self):
        directory = self.root / ".local/share/oceanus/outputs"
        result = save_output_log("Fake output", output_dir=directory)
        self.assertEqual(Path(result["path"]).read_text(), "Fake output")
        with self.assertRaises(PermissionError):
            read_file_page(result["path"], workspace_root=self.root)


if __name__ == "__main__":
    unittest.main()
