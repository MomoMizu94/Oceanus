"""Bounded filename discovery tests using temporary directories, without a model."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class FilenameSearchTests(unittest.TestCase):
    def setUp(self):
        from agent_core.tools import discovery

        self.discovery = discovery
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.outside = self.base / "outside"
        self.root.mkdir()
        self.outside.mkdir()

    def find(self, path=".", pattern="*", **kwargs):
        return json.loads(self.discovery.find_files(
            path, pattern, workspace_root=self.root, **kwargs
        ))

    def test_finds_nested_filenames_without_reading_file_contents(self):
        (self.root / "src" / "nested").mkdir(parents=True)
        (self.root / "main.py").write_text("needle", encoding="utf-8")
        (self.root / "src" / "helper.py").touch()
        (self.root / "src" / "nested" / "deep.py").touch()
        (self.root / "src" / "notes.txt").touch()

        with patch.object(Path, "open", side_effect=AssertionError("Do not read files")):
            result = self.find(pattern="*.py")

        self.assertEqual(result["path"], str(self.root))
        self.assertEqual(result["pattern"], "*.py")
        self.assertEqual(result["matches"], [
            "main.py", "src/helper.py", "src/nested/deep.py"
        ])
        self.assertEqual(result["skipped"], [])
        self.assertFalse(result["truncated"])

    def test_relative_root_and_case_sensitive_basename_pattern(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "hello.py").touch()
        (self.root / "src" / "Hello.py").touch()
        (self.root / "src" / "hello.txt").touch()

        result = self.find(path="src", pattern="h*.py")
        self.assertEqual(result["path"], str(self.root / "src"))
        self.assertEqual(result["matches"], ["hello.py"])

    def test_immediate_scan_reports_skipped_entries(self):
        (self.root / "keep.py").touch()
        (self.root / ".env").write_text("FAKE_TOKEN=example\n", encoding="utf-8")
        (self.root / ".ssh").mkdir()
        (self.root / ".ssh" / "hidden.py").touch()
        generated = (".git", ".venv", "__pycache__", "node_modules", "build", "dist")
        for name in generated:
            (self.root / name).mkdir()
            (self.root / name / "generated.py").touch()
        (self.root / "linked.py").symlink_to(self.root / "keep.py")
        (self.root / "linked_dir").symlink_to(self.outside, target_is_directory=True)
        (self.root / "broken.py").symlink_to(self.outside / "missing.py")

        with patch.object(Path, "open", side_effect=AssertionError("Must not read files")):
            with patch.object(self.discovery.os, "scandir", wraps=self.discovery.os.scandir) as scan:
                result = self.find(pattern="*.py")

        scan.assert_called_once_with(self.root)
        self.assertEqual(result["matches"], ["keep.py"])
        expected = {
            ".env": "sensitive path",
            ".ssh": "sensitive path",
            "linked.py": "symlink",
            "linked_dir": "symlink",
            "broken.py": "symlink",
        }
        for name in generated:
            expected[name] = "excluded directory"
        skipped = {}
        for item in result["skipped"]:
            skipped[item["path"]] = item["reason"]
        self.assertEqual(skipped, expected)
        self.assertEqual(len(result["skipped"]), len(expected))
        self.assertFalse(result["truncated"])

    def test_immediate_scan_keeps_files_named_like_excluded_directories(self):
        for name in ("build", "dist", "node_modules"):
            (self.root / name).touch()

        result = self.find()

        self.assertEqual(result["matches"], ["build", "dist", "node_modules"])
        self.assertEqual(result["skipped"], [])
        self.assertFalse(result["truncated"])

    def test_skips_symlinks_protected_paths_and_generated_directories(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "keep.py").touch()
        (self.root / ".env").touch()
        (self.root / ".ssh").mkdir()
        (self.root / ".ssh" / "key.py").touch()
        for name in (".git", ".venv", "__pycache__", "node_modules", "build", "dist"):
            (self.root / name).mkdir()
            (self.root / name / "generated.py").touch()
        (self.outside / "outside.py").touch()
        (self.root / "linked.py").symlink_to(self.outside / "outside.py")
        (self.root / "linked_dir").symlink_to(self.outside, target_is_directory=True)

        result = self.find()

        self.assertEqual(result["matches"], ["src/keep.py"])
        skipped = {item["path"]: item["reason"] for item in result["skipped"]}
        self.assertEqual(skipped[".env"], "sensitive path")
        self.assertEqual(skipped[".ssh"], "sensitive path")
        self.assertEqual(skipped["linked.py"], "symlink")
        self.assertEqual(skipped["linked_dir"], "symlink")
        for name in (".git", ".venv", "__pycache__", "node_modules", "build", "dist"):
            self.assertEqual(skipped[name], "excluded directory")
        self.assertFalse(result["truncated"])

    def test_gitignore_is_not_applied_in_this_first_version(self):
        (self.root / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
        (self.root / "ignored.py").touch()

        self.assertEqual(self.find(pattern="*.py")["matches"], ["ignored.py"])

    def test_external_root_is_denied_before_scanning(self):
        with patch.object(self.discovery.os, "scandir") as scan:
            with self.assertRaises(PermissionError):
                self.find(path=str(self.outside))
            scan.assert_not_called()

    def test_invalid_patterns_are_rejected_before_scanning(self):
        for pattern in ("", None, 3, "a/b", "a\\b", "a\nb", "a\rb", "x" * 101):
            with self.subTest(pattern=pattern), patch.object(self.discovery.os, "scandir") as scan:
                with self.assertRaises(ValueError):
                    self.find(pattern=pattern)
                scan.assert_not_called()

    def test_depth_limit_reports_incomplete_results(self):
        (self.root / "direct.py").touch()
        (self.root / "nested").mkdir()
        (self.root / "nested" / "deeper.py").touch()

        with patch.object(self.discovery, "MAX_DEPTH", 1):
            result = self.find(pattern="*.py")

        self.assertEqual(result["matches"], ["direct.py"])
        self.assertTrue(result["truncated"])

    def test_flat_limits_bound_output(self):
        for name in ("a.py", "b.py", "c.py"):
            (self.root / name).touch()
        with patch.object(self.discovery, "MAX_ENTRIES", 2):
            result = self.find(pattern="*.py")
        self.assertLessEqual(len(result["matches"]), 2)
        self.assertTrue(result["truncated"])

        with patch.object(self.discovery, "MAX_MATCHES", 2):
            result = self.find(pattern="*.py")
        self.assertEqual(len(result["matches"]), 2)
        self.assertTrue(result["truncated"])

        for name in ("link_a", "link_b", "link_c"):
            (self.root / name).symlink_to(self.outside, target_is_directory=True)
        with patch.object(self.discovery, "MAX_SKIPPED", 2):
            result = self.find()
        self.assertLessEqual(len(result["skipped"]), 2)
        self.assertTrue(result["truncated"])

    def test_flat_limits_count_nonmatches_and_stop_iteration(self):
        for number in range(6):
            (self.root / f"note-{number}.txt").touch()

        real_scandir = self.discovery.os.scandir
        seen = []

        @contextmanager
        def counted_scan(path):
            with real_scandir(path) as entries:
                def record_entries():
                    for entry in entries:
                        seen.append(entry.name)
                        yield entry

                yield record_entries()

        with patch.object(self.discovery, "MAX_ENTRIES", 2):
            with patch.object(self.discovery.os, "scandir", counted_scan):
                result = self.find(pattern="*.py")

        self.assertEqual(result["matches"], [])
        self.assertEqual(result["skipped"], [])
        self.assertTrue(result["truncated"])
        # At most one extra entry may be fetched to check for remaining work.
        self.assertGreaterEqual(len(seen), 2)
        self.assertLessEqual(len(seen), 3)

    def test_flat_limits_exact_boundary_is_complete(self):
        for kind in ("matches", "skipped"):
            folder = self.root / kind
            folder.mkdir()
            for number in range(2):
                if kind == "matches":
                    name = f"file-{number}.py"
                else:
                    name = f".env.fixture-{number}"
                (folder / name).touch()

            with self.subTest(kind=kind):
                with patch.multiple(self.discovery, MAX_ENTRIES=2, MAX_MATCHES=2, MAX_SKIPPED=2):
                    result = self.find(path=kind)

                self.assertEqual(len(result[kind]), 2)
                self.assertFalse(result["truncated"])

    def test_entry_budget_applies_across_all_directories(self):
        for name in ("a", "b"):
            (self.root / name).mkdir()
            (self.root / name / "match.py").touch()

        # Two directory entries at the root leave room for only one child entry.
        with patch.object(self.discovery, "MAX_ENTRIES", 3):
            result = self.find(pattern="*.py")

        self.assertLessEqual(len(result["matches"]), 1)
        self.assertTrue(result["truncated"])

    def test_nested_results_use_paths_relative_to_selected_root(self):
        selected = self.root / "src"
        for name in ("a", "b"):
            folder = selected / name
            folder.mkdir(parents=True)
            (folder / "same.py").touch()
            (folder / ".env").touch()
        (selected / "a" / ".venv").mkdir()
        (selected / "a" / ".venv" / "hidden.py").touch()
        (selected / "b" / "linked").symlink_to(self.outside, target_is_directory=True)

        result = self.find(path="src", pattern="*.py")

        self.assertEqual(result["path"], str(selected))
        self.assertEqual(result["matches"], ["a/same.py", "b/same.py"])
        skipped = {}
        for item in result["skipped"]:
            skipped[item["path"]] = item["reason"]
        self.assertEqual(skipped, {
            "a/.env": "sensitive path",
            "b/.env": "sensitive path",
            "a/.venv": "excluded directory",
            "b/linked": "symlink",
        })
        self.assertFalse(result["truncated"])

    def test_depth_limit_still_allows_other_directories_to_be_searched(self):
        for name in ("a", "b"):
            folder = self.root / name
            (folder / "deeper").mkdir(parents=True)
            (folder / "keep.py").touch()
            (folder / "deeper" / "hidden.py").touch()

        with patch.object(self.discovery, "MAX_DEPTH", 2):
            with patch.object(self.discovery.os, "scandir", wraps=self.discovery.os.scandir) as scan:
                result = self.find(pattern="*.py")

        self.assertEqual(result["matches"], ["a/keep.py", "b/keep.py"])
        self.assertTrue(result["truncated"])
        scanned = set()
        for call in scan.call_args_list:
            scanned.add(call.args[0])
        self.assertEqual(scanned, {self.root, self.root / "a", self.root / "b"})

    def test_match_and_skip_limits_are_shared_between_directories(self):
        for kind in ("matches", "skipped"):
            selected = self.root / kind
            for name in ("a", "b", "c"):
                folder = selected / name
                folder.mkdir(parents=True)
                if kind == "matches":
                    (folder / "keep.py").touch()
                else:
                    (folder / ".env").touch()

            with self.subTest(kind=kind):
                with patch.multiple(self.discovery, MAX_MATCHES=2, MAX_SKIPPED=2):
                    result = self.find(path=kind)

                self.assertEqual(len(result[kind]), 2)
                self.assertTrue(result["truncated"])


if __name__ == "__main__":
    unittest.main()
