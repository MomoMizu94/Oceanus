"""Bounded output buffering. No subprocesses, models, or persistent logs."""
import io
import unittest
from unittest.mock import patch

from agent_core.output_store import MAX_OUTPUT_CHARS
from agent_core.shell_capture import OutputBuffer


class OutputBufferTests(unittest.TestCase):
    def test_empty_output(self):
        self.assertEqual(OutputBuffer().finish(), {
            "content": "", "stored_chars": 0,
            "original_chars": 0, "truncated": False,
        })

    def test_output_at_limit_is_complete(self):
        buffer = OutputBuffer(max_chars=5)
        buffer.feed(b"ab")
        buffer.feed(b"cde")
        self.assertEqual(buffer.finish(), {
            "content": "abcde", "stored_chars": 5,
            "original_chars": 5, "truncated": False,
        })

    def test_output_beyond_limit_is_counted_but_not_retained(self):
        buffer = OutputBuffer(max_chars=5)
        for chunk in (b"abc", b"def", b"ghi"):
            buffer.feed(chunk)
        self.assertEqual(buffer.finish(), {
            "content": "abcde", "stored_chars": 5,
            "original_chars": 9, "truncated": True,
        })

    def test_default_limit_matches_log_storage_limit(self):
        buffer = OutputBuffer()
        block = b"x" * 4096
        remaining = MAX_OUTPUT_CHARS + 1
        while remaining:
            chunk = block[:remaining]
            buffer.feed(chunk)
            remaining -= len(chunk)
        result = buffer.finish()
        self.assertEqual(result["stored_chars"], MAX_OUTPUT_CHARS)
        self.assertEqual(len(result["content"]), MAX_OUTPUT_CHARS)
        self.assertEqual(result["original_chars"], MAX_OUTPUT_CHARS + 1)
        self.assertTrue(result["truncated"])

    def test_utf8_characters_split_between_reads_remain_intact(self):
        text = "Aα🙂日本語Z"
        buffer = OutputBuffer(max_chars=4)
        for byte in text.encode("utf-8"):
            buffer.feed(bytes([byte]))
        self.assertEqual(buffer.finish(), {
            "content": text[:4], "stored_chars": 4,
            "original_chars": len(text), "truncated": True,
        })

    def test_newline_sequences_are_preserved(self):
        buffer = OutputBuffer()
        for chunk in (b"a\r", b"\nb\r", b"c\n"):
            buffer.feed(chunk)
        self.assertEqual(buffer.finish()["content"], "a\r\nb\rc\n")

    def test_invalid_utf8_and_incomplete_final_character_are_replaced(self):
        chunks = (b"A\xff", b"B\xe2", b"\x82")
        buffer = OutputBuffer()
        for chunk in chunks:
            buffer.feed(chunk)
        result = buffer.finish()
        self.assertEqual(result["content"], "A\ufffdB\ufffd")
        self.assertEqual(result["original_chars"], 4)
        self.assertFalse(result["truncated"])

    def test_incomplete_final_character_counts_even_after_cap(self):
        buffer = OutputBuffer(max_chars=1)
        buffer.feed(b"A\xe2")
        self.assertEqual(buffer.finish(), {
            "content": "A", "stored_chars": 1,
            "original_chars": 2, "truncated": True,
        })

    def test_storage_stops_growing_while_more_output_arrives(self):
        storage = io.StringIO()
        with patch("agent_core.shell_capture.StringIO", return_value=storage):
            buffer = OutputBuffer(max_chars=8)
        for _ in range(1000):
            buffer.feed(b"x" * 4096)
            self.assertLessEqual(storage.tell(), 8)
        result = buffer.finish()
        self.assertEqual(result["content"], "x" * 8)
        self.assertEqual(result["original_chars"], 4_096_000)
        self.assertTrue(result["truncated"])

    def test_finish_is_repeatable_and_feeding_after_finish_is_rejected(self):
        buffer = OutputBuffer()
        buffer.feed(b"A\xe2")
        first = buffer.finish()
        self.assertEqual(buffer.finish(), first)
        self.assertEqual(first["content"], "A\ufffd")
        with self.assertRaises(RuntimeError):
            buffer.feed(b"later output")

    def test_invalid_limits_fail_before_allocating_storage(self):
        with patch("agent_core.shell_capture.StringIO") as storage:
            for value in (0, -1, MAX_OUTPUT_CHARS + 1, True, "8", None):
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):
                        OutputBuffer(max_chars=value)
            storage.assert_not_called()


if __name__ == "__main__":
    unittest.main()
