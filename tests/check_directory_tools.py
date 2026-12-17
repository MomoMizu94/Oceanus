"""Directory listing checks using temporary files, without model calls."""
import json
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch


class DirectoryListingTests(unittest.TestCase):
    def setUp(self):
        from agent_core.tools.directories import list_directory

        self.list_directory = list_directory
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.outside = self.base / "outside"
        self.root.mkdir()
        self.outside.mkdir()
        (self.outside / "private.txt").write_text("Private contents", encoding="utf-8")

    def listing(self, path=".", **kwargs):
        return json.loads(self.list_directory(path, workspace_root=self.root, **kwargs))

    def test_lists_one_level_including_hidden_names_without_reading_files(self):
        (self.root / "folder").mkdir()
        (self.root / "folder" / "nested.txt").touch()
        (self.root / "file.txt").touch()
        (self.root / ".hidden").touch()
        approval = Mock()
        with patch.object(Path, "read_text", side_effect=AssertionError("Must not read files")):
            result = self.listing(on_file_approval=approval)
        self.assertEqual(result, {
            "path": str(self.root),
            "entries": [
                {"name": ".hidden", "type": "file"},
                {"name": "file.txt", "type": "file"},
                {"name": "folder", "type": "directory"},
            ],
            "truncated": False,
        })
        approval.assert_not_called()

    def test_empty_directory_and_explicit_root(self):
        with chdir(self.outside):
            self.assertEqual(self.listing(), {
                "path": str(self.root), "entries": [], "truncated": False,
            })
        self.assertEqual(self.listing(str(self.root)), self.listing())

    def test_limit_and_invalid_limits(self):
        for name in ["one", "two", "three"]:
            (self.root / name).touch()
        limited = self.listing(max_entries=2)
        self.assertEqual(len(limited["entries"]), 2)
        self.assertTrue(limited["truncated"])
        self.assertFalse(self.listing(max_entries=3)["truncated"])
        for limit in [0, -1, 1001, True, 1.5, "2"]:
            with self.subTest(limit=limit), patch("agent_core.tools.directories.os.scandir") as scan:
                approval = Mock(return_value=True)
                with self.assertRaises(ValueError):
                    self.listing(str(self.outside), max_entries=limit, on_file_approval=approval)
                scan.assert_not_called()
                approval.assert_not_called()

    def test_denial_or_missing_approval_prevents_directory_scan(self):
        for path in [str(self.outside), "../outside"]:
            for decision in [None, False, "yes", 1]:
                with self.subTest(path=path, decision=decision):
                    approval = None if decision is None else Mock(return_value=decision)
                    with patch("agent_core.tools.directories.os.scandir") as scan:
                        with self.assertRaises(PermissionError):
                            self.listing(path, on_file_approval=approval)
                        scan.assert_not_called()

    def test_external_approval_is_per_listing_and_does_not_grant_read_access(self):
        from agent_core.tools.files import read_file

        approval = Mock(side_effect=[True, False, True])
        result = self.listing(str(self.outside), on_file_approval=approval)
        self.assertEqual(result["entries"], [{"name": "private.txt", "type": "file"}])
        with self.assertRaises(PermissionError):
            self.listing(str(self.outside), on_file_approval=approval)
        self.listing(str(self.outside), on_file_approval=approval)
        self.assertEqual(approval.call_count, 3)
        approval.assert_called_with("list", str(self.outside))
        with self.assertRaises(PermissionError):
            read_file(str(self.outside / "private.txt"), workspace_root=self.root)

    def test_child_symlinks_are_named_without_following_them(self):
        (self.root / "external").symlink_to(self.outside, target_is_directory=True)
        (self.root / "broken").symlink_to(self.base / "missing")
        result = self.listing()
        self.assertEqual(result["entries"], [
            {"name": "broken", "type": "symlink"},
            {"name": "external", "type": "symlink"},
        ])
        with self.assertRaises(PermissionError):
            self.listing("external")
        approval = Mock(return_value=True)
        self.listing("external", on_file_approval=approval)
        approval.assert_called_once_with("list", str(self.outside))

    def test_external_target_changed_during_approval_is_rejected(self):
        def replace_target(operation, path):
            self.outside.rename(self.base / "original")
            self.outside.symlink_to(self.root, target_is_directory=True)
            return True

        with patch("agent_core.tools.directories.os.scandir") as scan:
            with self.assertRaises(PermissionError):
                self.listing(str(self.outside), on_file_approval=replace_target)
            scan.assert_not_called()

    def test_missing_directory_or_file_target_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.listing("missing")
        (self.root / "file.txt").touch()
        with self.assertRaises(NotADirectoryError):
            self.listing("file.txt")


if __name__ == "__main__":
    unittest.main()
