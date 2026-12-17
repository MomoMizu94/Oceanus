"""Bounded file reads, page reconstruction, and approval checks. No models."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools import files


class FilePageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / "note.txt"
        self.target.write_text("abcdef", encoding="utf-8")
        self.external = self.base / "external.txt"
        self.external.write_text("outside", encoding="utf-8")

    def read(self, path="note.txt", **options):
        return json.loads(files.read_file_page(path, workspace_root=self.root, **options))

    def test_small_file_has_complete_content_and_no_next_offset(self):
        approval = Mock(return_value=False)
        self.assertEqual(self.read(on_file_approval=approval), {
            "path": str(self.target), "offset": 0, "content": "abcdef",
            "truncated": False, "next_offset": None,
        })
        approval.assert_not_called()

    def test_default_page_is_bounded(self):
        self.target.write_text("a" * 9000, encoding="utf-8")
        page = self.read()
        self.assertEqual(len(page["content"]), 8000)
        self.assertTrue(page["truncated"])
        self.assertEqual(page["next_offset"], 8000)

    def test_pages_reconstruct_unicode_and_original_line_endings(self):
        original = 'α\r\n日本語🙂\nQuotes " and \\ slash\rEnd'
        self.target.write_bytes(original.encode("utf-8"))
        chunks = []
        offset = 0
        for _ in range(len(original) + 1):
            page = self.read(offset=offset, max_chars=3)
            self.assertEqual(page["offset"], offset)
            self.assertLessEqual(len(page["content"]), 3)
            chunks.append(page["content"])
            if not page["truncated"]:
                self.assertIsNone(page["next_offset"])
                break
            self.assertEqual(page["next_offset"], offset + len(page["content"]))
            offset = page["next_offset"]
        else:
            self.fail("Pagination did not terminate")
        self.assertEqual("".join(chunks), original)

    def test_exact_page_boundary_is_not_reported_as_truncated(self):
        page = self.read(max_chars=6)
        self.assertEqual(page["content"], "abcdef")
        self.assertFalse(page["truncated"])
        self.assertIsNone(page["next_offset"])

    def test_empty_file_and_offset_at_end(self):
        page = self.read(offset=6)
        self.assertEqual(page["content"], "")
        self.assertFalse(page["truncated"])
        self.target.write_text("", encoding="utf-8")
        self.assertEqual(self.read()["content"], "")

    def test_offset_past_end_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "offset"):
            self.read(offset=7)

    def test_invalid_options_fail_before_approval_or_open(self):
        options = [
            {"offset": value} for value in (-1, True, 1.5, "1", None)
        ] + [
            {"max_chars": value} for value in (0, -1, 16001, True, 1.5, "2", None)
        ]
        approval = Mock(return_value=True)
        for option in options:
            with self.subTest(option=option), patch.object(Path, "open") as opened:
                with self.assertRaises(ValueError):
                    self.read(str(self.external), on_file_approval=approval, **option)
                opened.assert_not_called()
        approval.assert_not_called()

    def test_maximum_page_size_is_accepted(self):
        self.target.write_text("a" * 16001, encoding="utf-8")
        page = self.read(max_chars=16000)
        self.assertEqual(len(page["content"]), 16000)
        self.assertTrue(page["truncated"])

    def test_read_sizes_are_bounded_even_when_skipping_a_long_line(self):
        sizes = []
        class CheckedStream(io.StringIO):
            def read(self, size=-1):
                sizes.append(size)
                if not 0 < size <= 16001:
                    raise AssertionError(f"Unbounded read: {size}")
                return super().read(size)

        with patch.object(files, "_open_text_file", return_value=CheckedStream("a" * 50000)):
            page = self.read(offset=40000, max_chars=10)
        self.assertEqual(page["content"], "a" * 10)
        self.assertEqual(page["next_offset"], 40010)
        self.assertGreater(len(sizes), 1)

    def test_external_pages_require_fresh_approval_before_open(self):
        approval = Mock(side_effect=[True, False, True])
        page = self.read(str(self.external), max_chars=3, on_file_approval=approval)
        self.assertEqual(page["content"], "out")
        with patch.object(Path, "open") as opened:
            with self.assertRaises(PermissionError):
                self.read(str(self.external), offset=page["next_offset"], on_file_approval=approval)
            opened.assert_not_called()
        self.assertEqual(self.read(str(self.external), offset=3, on_file_approval=approval)["content"], "side")
        self.assertEqual([call.args for call in approval.call_args_list], [("read", str(self.external))] * 3)

    def test_external_path_and_symlink_cannot_bypass_denial(self):
        link = self.root / "link.txt"
        link.symlink_to(self.external)
        for path in (str(self.external), "../external.txt", "link.txt"):
            for decision in (None, False, 1, "yes"):
                with self.subTest(path=path, decision=decision), patch.object(Path, "open") as opened:
                    approval = None if decision is None else Mock(return_value=decision)
                    with self.assertRaises(PermissionError):
                        self.read(path, on_file_approval=approval)
                    opened.assert_not_called()

    def test_missing_and_non_utf8_files_report_errors(self):
        with self.assertRaises(FileNotFoundError):
            self.read("missing.txt")
        self.target.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            self.read()


if __name__ == "__main__":
    unittest.main()
