"""Line ranges, exact text, bounded reads, and approvals. No model requests."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools import files


class FileLineTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / "note.txt"
        self.target.write_text("first\nsecond\nthird\nfourth\n", encoding="utf-8")
        self.external = self.base / "outside.txt"
        self.external.write_text("outside\nsecond\n", encoding="utf-8")

    def read(self, path="note.txt", **options):
        return json.loads(files.read_file_lines(path, workspace_root=self.root, **options))

    def test_inclusive_range_has_numbers_exact_text_and_continuation(self):
        approval = Mock(return_value=False)
        result = self.read(start_line=2, end_line=3, on_file_approval=approval)
        self.assertEqual(result, {
            "path": str(self.target), "start_line": 2, "end_line": 3,
            "lines": [{"number": 2, "text": "second\n"}, {"number": 3, "text": "third\n"}],
            "truncated": True, "next_line": 4,
        })
        approval.assert_not_called()
        last = self.read(start_line=result["next_line"], end_line=100)
        self.assertEqual(last["lines"], [{"number": 4, "text": "fourth\n"}])
        self.assertEqual(last["end_line"], 4)
        self.assertFalse(last["truncated"])
        self.assertIsNone(last["next_line"])

    def test_oversized_read_gives_the_inclusive_end_for_this_start(self):
        with self.assertRaisesRegex(ValueError, "start_line=395, use end_line=594"):
            self.read(start_line=395, end_line=598)

    def test_unicode_cr_lf_and_crlf_are_preserved(self):
        original = "α\r\n日本語\r🙂\nlast"
        self.target.write_bytes(original.encode("utf-8"))
        result = self.read(start_line=1, end_line=4)
        self.assertEqual(result["lines"], [
            {"number": 1, "text": "α\r\n"}, {"number": 2, "text": "日本語\r"},
            {"number": 3, "text": "🙂\n"}, {"number": 4, "text": "last"},
        ])
        self.assertEqual("".join(line["text"] for line in result["lines"]), original)
        self.assertFalse(result["truncated"])

    def test_empty_file_and_final_newline_do_not_create_a_phantom_line(self):
        self.target.write_text("", encoding="utf-8")
        result = self.read()
        self.assertEqual(result["lines"], [])
        self.assertIsNone(result["end_line"])
        self.assertIsNone(result["next_line"])
        self.assertFalse(result["truncated"])
        self.target.write_text("only\n", encoding="utf-8")
        result = self.read()
        self.assertEqual(result["lines"], [{"number": 1, "text": "only\n"}])
        self.assertEqual(result["end_line"], 1)

    def test_start_beyond_eof_is_an_error(self):
        for start, end in [(5, 5), (6, 10)]:
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "file has 4 lines"):
                self.read(start_line=start, end_line=end)
        self.target.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "file has 0 lines"):
            self.read(start_line=2, end_line=2)

    def test_invalid_arguments_fail_before_approval_or_open(self):
        cases = [{"start_line": value} for value in [0, -1, True, "1", 1.5, None]]
        cases += [{"end_line": value} for value in [0, -1, True, "2", 1.5, None]]
        cases += [{"start_line": 3, "end_line": 2}, {"start_line": 1, "end_line": files.MAX_READ_LINES + 1}]
        approval = Mock(return_value=True)
        for options in cases:
            with self.subTest(options=options), patch.object(Path, "open") as opened:
                with self.assertRaises(ValueError):
                    self.read(str(self.external), on_file_approval=approval, **options)
                opened.assert_not_called()
        approval.assert_not_called()

    def test_maximum_line_count_is_accepted(self):
        self.target.write_text("x\n" * files.MAX_READ_LINES, encoding="utf-8")
        result = self.read(start_line=1, end_line=files.MAX_READ_LINES)
        self.assertEqual(len(result["lines"]), files.MAX_READ_LINES)
        self.assertFalse(result["truncated"])

    def test_content_budget_rejects_partial_lines_and_accepts_exact_boundary(self):
        self.target.write_text("abc\nd\n", encoding="utf-8")
        with patch.object(files, "MAX_READ_CHARS", 6):
            result = self.read(start_line=1, end_line=2)
        self.assertEqual("".join(line["text"] for line in result["lines"]), "abc\nd\n")
        with patch.object(files, "MAX_READ_CHARS", 5):
            with self.assertRaises(ValueError):
                self.read(start_line=1, end_line=2)
        self.target.write_text("a" * files.MAX_READ_CHARS + "\nlast\n", encoding="utf-8")
        for options in [{"start_line": 1, "end_line": 1}, {"start_line": 2, "end_line": 2}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.read(**options)

    def test_read_requests_are_bounded(self):
        requests = []

        class CheckedStream(io.StringIO):
            def readline(self, size=-1):
                requests.append(size)
                if not 0 < size <= files.MAX_READ_CHARS + 1:
                    raise AssertionError(f"Unbounded readline: {size}")
                return super().readline(size)

            def read(self, size=-1):
                if size != 1:
                    raise AssertionError(f"Unexpected read size: {size}")
                return super().read(size)

        with patch.object(files, "_open_text_file", return_value=CheckedStream("first\nsecond\nthird\n")):
            result = self.read(start_line=2, end_line=2)
        self.assertEqual(result["lines"], [{"number": 2, "text": "second\n"}])
        self.assertTrue(result["truncated"])
        self.assertEqual(len(requests), 2)

    def test_external_ranges_require_fresh_approval_before_open(self):
        approval = Mock(side_effect=[True, False, True])
        result = self.read(str(self.external), start_line=1, end_line=1, on_file_approval=approval)
        self.assertEqual(result["lines"][0]["text"], "outside\n")
        with patch.object(Path, "open") as opened:
            with self.assertRaises(PermissionError):
                self.read(str(self.external), start_line=2, end_line=2, on_file_approval=approval)
        opened.assert_not_called()
        self.assertEqual(self.read(str(self.external), start_line=2, end_line=2,
                                   on_file_approval=approval)["lines"][0]["text"], "second\n")
        self.assertEqual([call.args for call in approval.call_args_list], [("read", str(self.external))] * 3)

    def test_symlink_cannot_bypass_external_denial(self):
        (self.root / "linked.txt").symlink_to(self.external)
        for path in [str(self.external), "../outside.txt", "linked.txt"]:
            for decision in [None, False, "yes", 1]:
                with self.subTest(path=path, decision=decision), patch.object(Path, "open") as opened:
                    approval = None if decision is None else Mock(return_value=decision)
                    with self.assertRaises(PermissionError):
                        self.read(path, on_file_approval=approval)
                    opened.assert_not_called()

    def test_sensitive_external_read_needs_both_approvals(self):
        target = self.base / ".env"
        target.write_text("FAKE_VALUE=example\n", encoding="utf-8")
        external = Mock(return_value=True)
        with patch.object(Path, "open") as opened:
            with self.assertRaises(PermissionError):
                self.read(str(target), on_file_approval=external)
            opened.assert_not_called()
        external.assert_not_called()
        sensitive = Mock(return_value=True)
        result = self.read(str(target), on_file_approval=external, on_sensitive_approval=sensitive)
        self.assertEqual(result["lines"][0]["text"], "FAKE_VALUE=example\n")
        sensitive.assert_called_once()
        external.assert_called_once_with("read", str(target))

    def test_missing_and_non_utf8_files_report_errors(self):
        with self.assertRaises(FileNotFoundError):
            self.read("missing.txt")
        self.target.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            self.read()


if __name__ == "__main__":
    unittest.main()
