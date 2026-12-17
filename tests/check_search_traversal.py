"""Bounded content-search traversal without opening file contents."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.tools import discovery, search


class SearchTraversalTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def collect(self, pattern="*"):
        # Traversal must inspect directory entries only, never file contents.
        with patch.object(Path, "open", side_effect=AssertionError("Unexpected content read")):
            return search._collect_search_files(self.root, pattern)

    def test_nested_files_use_basename_patterns_and_return_absolute_paths(self):
        (self.root / "src" / "nested").mkdir(parents=True)
        for name in ["main.py", "src/helper.py", "src/nested/deep.py", "src/notes.txt", "src/UPPER.PY"]:
            (self.root / name).touch()
        result = self.collect("*.py")
        self.assertEqual(result["files"], [
            self.root / "main.py", self.root / "src/helper.py", self.root / "src/nested/deep.py",
        ])
        self.assertEqual(result["skipped"], [])
        self.assertFalse(result["truncated"])

    def test_protected_generated_and_symlink_directories_are_not_scanned(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "keep.py").touch()
        for name in discovery.EXCLUDED_DIRS | {".ssh"}:
            (self.root / name).mkdir()
            (self.root / name / "hidden.py").touch()
        (self.root / "src" / ".env").touch()
        (self.root / "linked").symlink_to(self.root / "src", target_is_directory=True)
        result = self.collect()
        self.assertEqual(result["files"], [self.root / "src" / "keep.py"])
        skipped = {item["name"]: item["reason"] for item in result["skipped"]}
        self.assertEqual(skipped[".ssh"], "sensitive directory")
        self.assertEqual(skipped["src/.env"], "sensitive file")
        self.assertEqual(skipped["linked"], "symlink")
        for name in discovery.EXCLUDED_DIRS:
            self.assertEqual(skipped[name], "excluded directory")
        self.assertFalse(result["truncated"])

    def test_excluded_directory_names_do_not_exclude_ordinary_files(self):
        for name in ["build", "dist", "node_modules"]:
            (self.root / name).touch()
        self.assertEqual(self.collect()["files"], [
            self.root / "build", self.root / "dist", self.root / "node_modules",
        ])

    def test_depth_limit_does_not_stop_other_branches(self):
        (self.root / "a" / "deeper").mkdir(parents=True)
        (self.root / "b").mkdir()
        for name in ["root.py", "a/one.py", "a/deeper/hidden.py", "b/two.py"]:
            (self.root / name).touch()
        with patch.object(search, "MAX_DEPTH", 2):
            result = self.collect("*.py")
        self.assertEqual(result["files"], [
            self.root / "a/one.py", self.root / "b/two.py", self.root / "root.py",
        ])
        self.assertTrue(result["truncated"])

    def test_entry_budget_is_shared_across_directories_and_counts_nonmatches(self):
        (self.root / "src").mkdir()
        for name in ["a.txt", "b.txt", "c.txt"]:
            (self.root / "src" / name).touch()
        with patch.object(search, "MAX_ENTRIES", 2):
            result = self.collect("*.py")
        self.assertEqual(result["files"], [])
        self.assertTrue(result["truncated"])
        with patch.object(search, "MAX_ENTRIES", 2):
            result = self.collect("*.txt")
        self.assertEqual(len(result["files"]), 1)
        self.assertTrue(result["truncated"])

    def test_skip_budget_and_exact_entry_boundary(self):
        for name in [".ssh", ".aws", ".kube"]:
            (self.root / name).mkdir()
        with patch.object(search, "MAX_SKIPPED", 1):
            result = self.collect()
        self.assertEqual(len(result["skipped"]), 1)
        self.assertTrue(result["truncated"])
        with patch.object(search, "MAX_ENTRIES", 3):
            result = self.collect()
        self.assertEqual(len(result["skipped"]), 3)
        self.assertFalse(result["truncated"])

    def test_gitignore_does_not_remove_ordinary_candidates(self):
        (self.root / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
        (self.root / "ignored.py").touch()
        self.assertEqual(self.collect("*.py")["files"], [self.root / "ignored.py"])

    def test_protected_files_are_filtered_by_pattern_but_protected_directories_always_skipped(self):
        (self.root / ".env").touch()
        (self.root / ".ssh").mkdir()
        result = self.collect("*.py")
        self.assertEqual(result["files"], [])
        self.assertEqual(result["skipped"], [{"name": ".ssh", "reason": "sensitive directory"}])


if __name__ == "__main__":
    unittest.main()
