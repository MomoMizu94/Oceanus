"""External filename-search permission and approval descriptions. No model calls."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools import discovery


class FilenameApprovalTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.outside = self.base / "outside"
        (self.outside / "nested").mkdir(parents=True)
        (self.outside / "nested" / "demo.py").touch()

    def find(self, path=None, pattern="*.py", approval=None):
        if path is None:
            path = str(self.outside)
        return json.loads(discovery.find_files(
            path, pattern, workspace_root=self.root,
            on_discovery_approval=approval,
        ))

    def test_workspace_search_does_not_prompt(self):
        approval = Mock(return_value=False)
        self.assertEqual(self.find(".", approval=approval)["matches"], [])
        approval.assert_not_called()

    def test_only_true_allows_scanning(self):
        for decision in [None, False, "yes", 1]:
            with self.subTest(decision=decision):
                approval = Mock(return_value=decision)
                with patch.object(discovery.os, "scandir") as scan:
                    with self.assertRaises(PermissionError):
                        self.find(approval=approval)
                scan.assert_not_called()
        with patch.object(discovery.os, "scandir") as scan:
            with self.assertRaises(PermissionError):
                self.find()
        scan.assert_not_called()

    def test_approval_receives_resolved_root_and_pattern_on_every_call(self):
        alias = self.root / "linked"
        alias.symlink_to(self.outside, target_is_directory=True)
        approval = Mock(side_effect=[True, False, True])
        # Discovery must never open file contents, even after approval.
        with patch.object(Path, "open", side_effect=AssertionError("Unexpected file read")):
            first = self.find("linked", approval=approval)
            with self.assertRaises(PermissionError):
                self.find("linked", approval=approval)
            self.find("linked", approval=approval)
        self.assertEqual(first["matches"], ["nested/demo.py"])
        self.assertEqual(first["path"], str(self.outside))
        self.assertEqual(approval.call_count, 3)
        for call in approval.call_args_list:
            self.assertEqual(call.args, (str(self.outside), "*.py"))

    def test_invalid_patterns_fail_before_approval_or_scan(self):
        for pattern in ["", None, 3, "x" * 101, "a/b", "a\\b", "a\nb", "a\rb"]:
            with self.subTest(pattern=pattern):
                approval = Mock(return_value=True)
                with patch.object(discovery.os, "scandir") as scan:
                    with self.assertRaises(ValueError):
                        self.find(pattern=pattern, approval=approval)
                approval.assert_not_called()
                scan.assert_not_called()

    def test_protected_roots_remain_denied_and_children_are_skipped(self):
        protected = self.outside / ".ssh"
        protected.mkdir()
        (protected / "hidden.py").touch()
        (self.outside / ".env").touch()
        (self.outside / "linked.py").symlink_to(self.outside / "nested" / "demo.py")
        approval = Mock(return_value=True)
        with patch.object(discovery.os, "scandir") as scan:
            with self.assertRaises(PermissionError):
                self.find(str(protected), approval=approval)
        approval.assert_not_called()
        scan.assert_not_called()
        result = self.find(pattern="*", approval=approval)
        self.assertEqual(result["matches"], ["nested/demo.py"])
        reasons = {entry["path"]: entry["reason"] for entry in result["skipped"]}
        self.assertEqual(reasons, {
            ".ssh": "sensitive path", ".env": "sensitive path", "linked.py": "symlink",
        })

    def test_changed_root_is_rejected_after_approval(self):
        alias = self.root / "linked"
        alias.symlink_to(self.outside, target_is_directory=True)

        def change_target(path, pattern):
            alias.unlink()
            alias.symlink_to(self.root, target_is_directory=True)
            return True

        with patch.object(discovery.os, "scandir") as scan:
            with self.assertRaises(PermissionError):
                self.find("linked", approval=change_target)
        scan.assert_not_called()

    def test_search_approval_does_not_authorize_later_read(self):
        from agent_core.tools.files import read_file

        self.find(approval=Mock(return_value=True))
        with self.assertRaises(PermissionError):
            read_file(str(self.outside / "nested" / "demo.py"), workspace_root=self.root)

    def test_description_discloses_scope_and_actual_limits(self):
        from agent_core.filename_approval import describe_discovery

        text = describe_discovery("/tmp/example\nfolder", "*.py")
        self.assertIn(repr("/tmp/example\nfolder"), text)
        self.assertIn(repr("*.py"), text)
        for limit in [discovery.MAX_DEPTH, discovery.MAX_ENTRIES,
                      discovery.MAX_MATCHES, discovery.MAX_SKIPPED]:
            self.assertIn(str(limit), text)
        for name in discovery.EXCLUDED_DIRS:
            self.assertIn(name, text)
        for phrase in ["recursive", "case-sensitive", "symlink", "protected",
                       ".gitignore", "contents", "this search only"]:
            self.assertIn(phrase, text.lower())

    def test_cli_approval_requires_y_and_shows_scope(self):
        from agent_core.filename_approval import approve_discovery, describe_discovery

        for decision, expected in [("y", True), (" Y ", True), ("n", False),
                                   ("", False), ("yes", False), (EOFError(), False)]:
            with self.subTest(decision=decision):
                output = StringIO()
                with patch("builtins.input", side_effect=[decision]), redirect_stdout(output):
                    self.assertIs(approve_discovery(str(self.outside), "*.py"), expected)
                self.assertIn(describe_discovery(str(self.outside), "*.py"), output.getvalue())


if __name__ == "__main__":
    unittest.main()
