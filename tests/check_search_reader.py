"""Bounded content-search reads. No model requests or external files."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from agent_core.tools import search


class SearchReaderTests(unittest.TestCase):
    def read_bytes(self, data, limit=16):
        source = BytesIO(data)
        observed_read = Mock(wraps=source.read)
        source.read = observed_read
        with patch.object(search, "MAX_FILE_BYTES", limit), patch.object(
            Path, "open", return_value=source
        ) as opened:
            try:
                return search._read_search_text(Path("example.txt"))
            finally:
                opened.assert_called_once_with("rb")
                observed_read.assert_called_once_with(limit + 1)
                self.assertTrue(source.closed)

    def test_utf8_empty_text_and_line_endings_are_preserved(self):
        for text in ["", "hello", "ä日本語", "first\r\nsecond\n"]:
            with self.subTest(text=text):
                self.assertEqual(self.read_bytes(text.encode("utf-8")), text)

    def test_limit_counts_bytes_and_accepts_exact_boundary(self):
        self.assertEqual(self.read_bytes("ää".encode("utf-8"), limit=4), "ää")
        with self.assertRaisesRegex(ValueError, "^The file's too large!$"):
            self.read_bytes("ää".encode("utf-8"), limit=3)

    def test_oversized_file_is_rejected_after_a_bounded_read(self):
        with self.assertRaisesRegex(ValueError, "^The file's too large!$"):
            self.read_bytes(b"x" * 1000, limit=8)

    def test_binary_and_invalid_utf8_have_distinct_reasons(self):
        for data, reason in [
            (b"hello\x00world", "The file's a binary file!"),
            (b"hello\xff", "The file's not utf-8 file!"),
        ]:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, f"^{reason}$"):
                    self.read_bytes(data)

    def test_io_errors_reach_the_caller(self):
        for error in [PermissionError("Cannot read fixture"), FileNotFoundError("Missing fixture")]:
            with self.subTest(error=type(error).__name__), patch.object(Path, "open", side_effect=error):
                with self.assertRaises(type(error)) as caught:
                    search._read_search_text(Path("example.txt"))
                self.assertIs(caught.exception, error)


if __name__ == "__main__":
    unittest.main()
