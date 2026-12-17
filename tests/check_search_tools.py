"""Bounded content-search tests using temporary files, with no model calls."""
from contextlib import chdir
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.sensitive_paths import sensitive_path_reason


class SearchFilesTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("agent_core.tools.search")
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.outside = self.base / "outside"
        self.root.mkdir()
        self.outside.mkdir()
        (self.outside / "note.txt").write_text("external needle\n", encoding="utf-8")

    def search(self, path=".", query="needle", pattern="*", **kwargs):
        return json.loads(self.module.search_files(path, query, pattern,
                                                   workspace_root=self.root, **kwargs))

    def test_literal_case_sensitive_search_returns_paths_and_line_numbers(self):
        target = self.root / "example.py"
        target.write_text("NEEDLE\na.b needle 日本語\naxb\na.b twice a.b\n", encoding="utf-8")
        approval = Mock()
        result = self.search(query="a.b", pattern="*.py", on_search_approval=approval)
        self.assertEqual(result["matches"], [
            {"path": str(target), "line": 2, "text": "a.b needle 日本語", "text_truncated": False},
            {"path": str(target), "line": 4, "text": "a.b twice a.b", "text_truncated": False},
        ])
        self.assertEqual([m["line"] for m in self.search()["matches"]], [2])
        self.assertEqual(result["skipped"], [])
        self.assertFalse(result["truncated"])
        approval.assert_not_called()

    def test_scope_includes_subdirectories_and_only_matching_filenames(self):
        (self.root / "keep.py").write_text("needle", encoding="utf-8")
        (self.root / "omit.txt").write_text("needle", encoding="utf-8")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "nested.py").write_text("needle", encoding="utf-8")
        real_open = Path.open
        opened = []

        def observe_open(path, *args, **kwargs):
            opened.append(path)
            return real_open(path, *args, **kwargs)

        with chdir(self.outside), patch.object(Path, "open", observe_open):
            result = self.search(pattern="*.py")
        self.assertEqual(opened, [self.root / "keep.py", self.root / "sub" / "nested.py"])
        self.assertEqual([match["path"] for match in result["matches"]], [
            str(self.root / "keep.py"), str(self.root / "sub" / "nested.py"),
        ])
        self.assertEqual(result["path"], str(self.root))

    def test_invalid_queries_and_patterns_fail_before_approval_or_scan(self):
        cases = [{"query": q} for q in ["", None, 3, "x" * 1001, "a\nb", "a\rb"]]
        cases += [{"pattern": p} for p in ["", None, 3, "sub/*.py", "sub\\*.py", "x" * 101, "a\nb", "a\rb"]]
        for options in cases:
            with self.subTest(options=options), patch.object(self.module.os, "scandir") as scan:
                approval = Mock(return_value=True)
                with self.assertRaises(ValueError):
                    self.search(str(self.outside), on_search_approval=approval, **options)
                scan.assert_not_called()
                approval.assert_not_called()

    def test_external_denial_and_missing_approval_prevent_io(self):
        for decision in [None, False, "yes", 1]:
            approval = None if decision is None else Mock(return_value=decision)
            with self.subTest(decision=decision), patch.object(self.module.os, "scandir") as scan, patch.object(Path, "open") as read:
                with self.assertRaises(PermissionError):
                    self.search("../outside", on_search_approval=approval)
                scan.assert_not_called()
                read.assert_not_called()

    def test_external_approval_receives_scope_and_is_not_reused(self):
        from agent_core.tools.files import read_file

        approval = Mock(side_effect=[True, False, True])
        first = self.search(str(self.outside), pattern="*.txt", on_search_approval=approval)
        self.assertEqual(first["matches"][0]["text"], "external needle")
        with self.assertRaises(PermissionError):
            self.search(str(self.outside), pattern="*.txt", on_search_approval=approval)
        self.search(str(self.outside), pattern="*.txt", on_search_approval=approval)
        self.assertEqual(approval.call_count, 3)
        approval.assert_called_with(str(self.outside), "needle", "*.txt")
        with self.assertRaises(PermissionError):
            read_file(str(self.outside / "note.txt"), workspace_root=self.root)

    def test_child_symlinks_are_skipped_and_linked_root_requires_approval(self):
        (self.root / "link.txt").symlink_to(self.outside / "note.txt")
        (self.root / "linked-directory").symlink_to(self.outside, target_is_directory=True)
        with patch.object(Path, "open") as read:
            result = self.search()
            read.assert_not_called()
        self.assertEqual(result["matches"], [])
        self.assertEqual({item["name"] for item in result["skipped"]}, {"link.txt", "linked-directory"})
        with self.assertRaises(PermissionError):
            self.search("linked-directory")
        approval = Mock(return_value=True)
        self.search("linked-directory", on_search_approval=approval)
        approval.assert_called_once_with(str(self.outside), "needle", "*")

    def test_target_changed_during_approval_is_rejected(self):
        def replace_target(path, query, pattern):
            self.outside.rename(self.base / "original")
            self.outside.symlink_to(self.root, target_is_directory=True)
            return True

        with patch.object(self.module.os, "scandir") as scan:
            with self.assertRaises(PermissionError):
                self.search(str(self.outside), on_search_approval=replace_target)
            scan.assert_not_called()

    def test_unsearchable_files_are_reported_and_other_files_still_match(self):
        (self.root / "large").write_bytes(b"x" * (self.module.MAX_FILE_BYTES + 1))
        (self.root / "binary").write_bytes(b"needle\x00")
        (self.root / "invalid").write_bytes(b"needle\xff")
        (self.root / "valid").write_text("needle", encoding="utf-8")
        result = self.search()
        self.assertEqual({s["name"]: s["reason"] for s in result["skipped"]}, {
            "large": "The file's too large!",
            "binary": "The file's a binary file!",
            "invalid": "The file's not utf-8 file!",
        })
        self.assertEqual([m["path"] for m in result["matches"]], [str(self.root / "valid")])

    def test_unreadable_file_is_reported(self):
        (self.root / "locked").touch()
        with patch.object(Path, "open", side_effect=PermissionError("Cannot open fixture")):
            result = self.search()
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["skipped"], [{"name": "locked", "reason": "Cannot open fixture"}])

    def test_protected_files_are_reported_but_never_opened(self):
        protected = [".env", ".env.local", "id_ed25519", "credentials.json", "bundle.pem"]
        for name in protected:
            (self.root / name).write_text("needle from protected file\n", encoding="utf-8")
        ordinary = self.root / "notes.txt"
        ordinary.write_text("needle from ordinary file\n", encoding="utf-8")
        real_open = Path.open
        opened = []

        def record_open(path, *args, **kwargs):
            if sensitive_path_reason(path) is not None:
                raise AssertionError(f"Search opened protected file: {path.name}")
            opened.append(path)
            return real_open(path, *args, **kwargs)

        with patch.object(Path, "open", record_open):
            result = self.search()

        self.assertEqual(opened, [ordinary])
        self.assertEqual([match["path"] for match in result["matches"]], [str(ordinary)])
        self.assertEqual(result["matches"][0]["text"], "needle from ordinary file")
        self.assertEqual(result["skipped"], [
            {"name": name, "reason": "sensitive file"} for name in sorted(protected)
        ])
        self.assertFalse(result["truncated"])

    def test_pattern_and_external_directory_approval_do_not_read_protected_child(self):
        protected = self.outside / ".env.local"
        ordinary = self.outside / "note.txt"
        protected.write_text("external needle hidden\n", encoding="utf-8")
        approval = Mock(return_value=True)
        real_open = Path.open

        def refuse_protected_open(path, *args, **kwargs):
            if path == protected:
                raise AssertionError("Directory approval read a protected child")
            return real_open(path, *args, **kwargs)

        with patch.object(Path, "open", refuse_protected_open):
            result = self.search(str(self.outside), pattern="*.txt",
                                 on_search_approval=approval)
            self.assertEqual([match["path"] for match in result["matches"]], [str(ordinary)])
            self.assertEqual(result["skipped"], [])

            result = self.search(str(self.outside), pattern="*",
                                 on_search_approval=approval)
        self.assertEqual([match["path"] for match in result["matches"]], [str(ordinary)])
        self.assertEqual(result["skipped"], [{"name": protected.name, "reason": "sensitive file"}])
        self.assertEqual(approval.call_count, 2)

    def test_protected_search_root_is_denied_before_scan(self):
        folder = self.root / ".aws"
        folder.mkdir()
        (folder / "config").write_text("needle", encoding="utf-8")
        search_approval = Mock(return_value=True)
        with patch.object(self.module.os, "scandir") as scan:
            with self.assertRaises(PermissionError):
                self.search(".aws", on_search_approval=search_approval)
            scan.assert_not_called()
        search_approval.assert_not_called()

    def test_entry_match_and_line_limits_are_explicit(self):
        for name in ["a", "b", "c"]:
            (self.root / name).write_text("needle\nneedle\nneedle", encoding="utf-8")
        with patch.object(self.module, "MAX_ENTRIES", 2):
            result = self.search()
            self.assertTrue(result["truncated"])
            self.assertEqual(len({m["path"] for m in result["matches"]}), 2)
        with patch.object(self.module, "MAX_MATCHES", 2):
            result = self.search()
            self.assertEqual(len(result["matches"]), 2)
            self.assertTrue(result["truncated"])
        (self.root / "long.txt").write_text("needle" + "x" * self.module.MAX_LINE_CHARS, encoding="utf-8")
        result = self.search(pattern="*.txt")
        self.assertEqual(len(result["matches"][0]["text"]), self.module.MAX_LINE_CHARS)
        self.assertTrue(result["matches"][0]["text_truncated"])

    def test_empty_results_and_invalid_directory(self):
        result = self.search()
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["skipped"], [])
        self.assertFalse(result["truncated"])
        with self.assertRaises(FileNotFoundError):
            self.search("missing")

    def test_a_file_path_searches_only_that_file(self):
        # Models often pass the one file they want to search.
        # That used to fail with "Not a directory".
        target = self.root / "smoke.py"
        target.write_text("first\nneedle here\n", encoding="utf-8")
        (self.root / "other.py").write_text("needle\n", encoding="utf-8")
        result = self.search("smoke.py", pattern="*.txt")
        self.assertEqual(result["matches"], [
            {"path": str(target), "line": 2, "text": "needle here", "text_truncated": False},
        ])
        self.assertEqual(result["path"], str(target))
        self.assertEqual(result["skipped"], [])

    def test_a_file_path_still_gets_the_safety_checks(self):
        (self.root / ".env").write_text("needle=secret\n", encoding="utf-8")
        self.assertIsNotNone(sensitive_path_reason(self.root / ".env"))
        with self.assertRaises(PermissionError):
            self.search(".env")
        binary = self.root / "image.png"
        binary.write_bytes(b"\x89PNG\x00needle")
        result = self.search("image.png")
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["skipped"], [{"name": "image.png", "reason": "The file's a binary file!"}])


if __name__ == "__main__":
    unittest.main()
