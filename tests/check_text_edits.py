"""Exact replacement rules. No filesystem access, model calls, or tool dispatch."""
import unittest

from agent_core.tools.edits import EXACT_MATCH, replace_once


def replaced(original: str, old_text: str, new_text: str) -> str:
    """ Return the edited text, and check that the match was exact """
    updated, match_mode = replace_once(original, old_text, new_text)
    assert match_mode == EXACT_MATCH, match_mode
    return updated


class ExactReplacementTests(unittest.TestCase):
    def test_changes_only_the_selected_text(self):
        original = "# Keep this comment\ndef add(a, b):\n    return a - b\n\n# Keep this too\n"
        expected = "# Keep this comment\ndef add(a, b):\n    return a + b\n\n# Keep this too\n"
        self.assertEqual(replaced(original, "return a - b", "return a + b"), expected)

    def test_replacement_at_start_end_or_across_whole_string(self):
        for old, new, expected in (("abc", "X", "Xdef"), ("def", "X", "abcX"), ("abcdef", "X", "X")):
            with self.subTest(old=old):
                self.assertEqual(replaced("abcdef", old, new), expected)

    def test_missing_text_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            replace_once("return a + b", "return a - b", "return a * b")

    def test_multiple_matches_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "more than once"):
            replace_once("x = 1\ny = 1\n", "= 1", "= 2")

    def test_overlapping_matches_are_also_ambiguous(self):
        # str.count('aa') would report only one non-overlapping match in 'aaa'.
        with self.assertRaisesRegex(ValueError, "more than once"):
            replace_once("aaa", "aa", "b")

    def test_more_context_disambiguates_repeated_text(self):
        original = "def first():\n    return 0\n\ndef second():\n    return 0\n"
        old = "def second():\n    return 0"
        new = "def second():\n    return 1"
        self.assertEqual(replaced(original, old, new),
                         "def first():\n    return 0\n\ndef second():\n    return 1\n")

    def test_empty_old_text_is_rejected(self):
        for original in ("", "contents"):
            with self.subTest(original=original):
                with self.assertRaisesRegex(ValueError, "must not be empty"):
                    replace_once(original, "", "new text")

    def test_identical_replacement_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "old_text and new_text must be different"):
            replace_once("hello", "hello", "hello")

    def test_deletion_and_insertion_using_context(self):
        self.assertEqual(replaced("before\nremove\nafter\n", "remove\n", ""), "before\nafter\n")
        self.assertEqual(replaced("before\nafter\n", "before\n", "before\ninserted\n"),
                         "before\ninserted\nafter\n")

    def test_unicode_whitespace_and_line_endings_are_preserved(self):
        original = "# α🙂\r\ndef f():\r\n\treturn 'old'\r\n# no final newline"
        expected = "# α🙂\r\ndef f():\r\n\treturn '日本語'\r\n# no final newline"
        self.assertEqual(replaced(original, "'old'", "'日本語'"), expected)

    def test_matching_is_literal_and_case_sensitive(self):
        self.assertEqual(replaced("a.*b A.*B", "a.*b", "literal"), "literal A.*B")
        with self.assertRaises(ValueError):
            replace_once("UPPER", "upper", "lower")

    def test_non_string_arguments_are_rejected(self):
        for index in range(3):
            for value in (None, b"text", 1, True):
                values = ["original", "original", "replacement"]
                values[index] = value
                with self.subTest(index=index, value=value):
                    with self.assertRaises(TypeError):
                        replace_once(*values)


if __name__ == "__main__":
    unittest.main()
