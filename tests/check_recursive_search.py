"""Recursive content-search integration and shared budgets. No model calls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools import search


class RecursiveSearchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def find(self, pattern="*"):
        return json.loads(search.search_files(".", "needle", pattern, workspace_root=self.root))

    def test_protected_generated_and_symlink_children_are_never_read(self):
        (self.root / "src").mkdir()
        valid = self.root / "src" / "keep.py"
        valid.write_text("needle", encoding="utf-8")
        (self.root / "src" / ".env").write_text("needle", encoding="utf-8")
        for name in search.EXCLUDED_DIRS | {".ssh"}:
            (self.root / name).mkdir()
            (self.root / name / "hidden.py").write_text("needle", encoding="utf-8")
        (self.root / "linked.py").symlink_to(valid)
        reader = Mock(wraps=search._read_search_text)
        with patch.object(search, "_read_search_text", reader):
            result = self.find()
        reader.assert_called_once_with(valid)
        self.assertEqual(result["matches"][0]["path"], str(valid))
        reasons = {entry["name"]: entry["reason"] for entry in result["skipped"]}
        self.assertEqual(reasons["src/.env"], "sensitive file")
        self.assertEqual(reasons[".ssh"], "sensitive directory")
        self.assertEqual(reasons["linked.py"], "symlink")
        for name in search.EXCLUDED_DIRS:
            self.assertEqual(reasons[name], "excluded directory")

    def test_depth_and_entry_truncation_survive_content_matching(self):
        (self.root / "src" / "nested").mkdir(parents=True)
        (self.root / "src" / "found.py").write_text("needle", encoding="utf-8")
        (self.root / "src" / "nested" / "deep.py").write_text("needle", encoding="utf-8")
        with patch.object(search, "MAX_DEPTH", 2):
            result = self.find("*.py")
        self.assertTrue(result["truncated"])
        self.assertEqual([match["path"] for match in result["matches"]], [str(self.root / "src" / "found.py")])
        with patch.object(search, "MAX_ENTRIES", 1):
            result = self.find("*.py")
        self.assertTrue(result["truncated"])
        self.assertEqual(result["matches"], [])

    def test_match_budget_is_shared_and_stops_later_file_reads(self):
        for name in ["a", "b", "c"]:
            (self.root / name).mkdir()
            (self.root / name / "file.py").write_text("needle", encoding="utf-8")
        reader = Mock(wraps=search._read_search_text)
        with patch.object(search, "MAX_MATCHES", 2), patch.object(search, "_read_search_text", reader):
            result = self.find("*.py")
        self.assertEqual(len(result["matches"]), 2)
        self.assertEqual(reader.call_count, 2)
        self.assertTrue(result["truncated"])

    def test_read_errors_have_relative_names_and_share_skip_budget(self):
        (self.root / "src").mkdir()
        for name in ["a.py", "b.py", "c.py"]:
            (self.root / "src" / name).write_text("needle", encoding="utf-8")
        with patch.object(search, "MAX_SKIPPED", 1), patch.object(
            search, "_read_search_text", side_effect=PermissionError("Fixture denied")
        ) as reader:
            result = self.find("*.py")
        reader.assert_called_once()
        self.assertEqual(result["skipped"], [{"name": "src/a.py", "reason": "Fixture denied"}])
        self.assertTrue(result["truncated"])

    def test_collected_skips_and_read_failures_use_one_budget(self):
        (self.root / ".ssh").mkdir()
        for name in ["a.py", "b.py", "c.py"]:
            (self.root / name).write_text("needle", encoding="utf-8")
        with patch.object(search, "MAX_SKIPPED", 2), patch.object(
            search, "_read_search_text", side_effect=ValueError("Fixture unreadable")
        ) as reader:
            result = self.find()
        reader.assert_called_once()
        self.assertEqual(len(result["skipped"]), 2)
        self.assertTrue(result["truncated"])

    def test_nested_oversized_binary_invalid_and_valid_files_are_distinguished(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "large").write_bytes(b"x" * 9)
        (self.root / "src" / "binary").write_bytes(b"\x00")
        (self.root / "src" / "invalid").write_bytes(b"\xff")
        (self.root / "src" / "valid").write_text("needle", encoding="utf-8")
        with patch.object(search, "MAX_FILE_BYTES", 8):
            result = self.find()
        self.assertEqual(result["skipped"], [
            {"name": "src/binary", "reason": "The file's a binary file!"},
            {"name": "src/invalid", "reason": "The file's not utf-8 file!"},
            {"name": "src/large", "reason": "The file's too large!"},
        ])
        self.assertEqual([match["path"] for match in result["matches"]], [str(self.root / "src" / "valid")])
        self.assertFalse(result["truncated"])


if __name__ == "__main__":
    unittest.main()
