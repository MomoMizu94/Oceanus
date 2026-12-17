""" Checks for edits whose old_text differs from the file only in whitespace """

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent_core.tools.edits import (
    EXACT_MATCH, MATCH_NOTES, SHIFTED_INDENT_MATCH, TRAILING_SPACE_MATCH,
    edit_file, prepare_edit, replace_once,
)


class TrailingSpaceTests(unittest.TestCase):
    def test_spaces_at_line_ends_in_the_file(self):
        original = "def f():\n    x = 1   \n    return x\n"
        updated, mode = replace_once(original, "    x = 1\n    return x\n", "    x = 2\n    return x\n")
        self.assertEqual(updated, "def f():\n    x = 2\n    return x\n")
        self.assertEqual(mode, TRAILING_SPACE_MATCH)

    def test_spaces_at_line_ends_in_old_text(self):
        original = "first\nsecond\n"
        updated, mode = replace_once(original, "first  \nsecond\n", "one\ntwo\n")
        self.assertEqual(updated, "one\ntwo\n")
        self.assertEqual(mode, TRAILING_SPACE_MATCH)

    def test_old_text_without_a_final_break_keeps_the_files_break(self):
        updated, mode = replace_once("a  \nb\nc\n", "a\nb", "A\nB")
        self.assertEqual(updated, "A\nB\nc\n")
        self.assertEqual(mode, TRAILING_SPACE_MATCH)

    def test_windows_line_breaks_stay(self):
        updated, _ = replace_once("a  \r\nb\r\nc\r\n", "a\nb\n", "A\nB\n")
        self.assertEqual(updated, "A\r\nB\r\nc\r\n")

    def test_windows_line_breaks_stay_when_the_match_holds_no_break(self):
        updated, _ = replace_once("a\r\nfoo  \r\nb\r\n", "foo   ", "x\ny")
        self.assertEqual(updated, "a\r\nx\r\ny\r\nb\r\n")

    def test_unchanged_lines_keep_the_files_spaces_at_line_ends(self):
        # Two spaces at a line end are a Markdown line break
        original = "Line one  \nLine two  \nLine three\n"
        updated, _ = replace_once(original, "Line one\nLine two\nLine three\n", "Line one\nLine two\nLine 3\n")
        self.assertEqual(updated, "Line one  \nLine two  \nLine 3\n")

    def test_a_last_line_without_a_break_gets_none(self):
        updated, _ = replace_once("a\nfoo", "foo \n", "bar\n")
        self.assertEqual(updated, "a\nbar")


class ShiftedIndentTests(unittest.TestCase):
    def test_block_copied_without_its_indentation(self):
        original = "class C:\n    def f(self):\n        return 1\n"
        updated, mode = replace_once(
            original, "def f(self):\n    return 1\n", "def f(self):\n    # Changed\n    return 2\n",
        )
        self.assertEqual(updated, "class C:\n    def f(self):\n        # Changed\n        return 2\n")
        self.assertEqual(mode, SHIFTED_INDENT_MATCH)

    def test_block_copied_with_too_much_indentation(self):
        original = "if ready:\n    start()\n    finish()\n"
        updated, mode = replace_once(original, "        start()\n        finish()", "        begin()\n        finish()")
        self.assertEqual(updated, "if ready:\n    begin()\n    finish()\n")
        self.assertEqual(mode, SHIFTED_INDENT_MATCH)

    def test_shifted_lines_keep_the_files_spaces_at_line_ends(self):
        original = "if ready:\n    start()  \n    finish()\n"
        updated, _ = replace_once(original, "start()\nfinish()\n", "start()\nwait()\n")
        self.assertEqual(updated, "if ready:\n    start()  \n    wait()\n")

    def test_blank_lines_inside_the_block(self):
        original = "    a = 1\n\n    b = 2\n"
        updated, _ = replace_once(original, "a = 1\n  \nb = 2\n", "a = 1\n\nb = 3\n")
        self.assertEqual(updated, "    a = 1\n\n    b = 3\n")

    def test_new_text_indented_less_than_old_text_is_refused(self):
        original = "class C:\n    def f(self):\n        return 1\n"
        with self.assertRaisesRegex(ValueError, "can't be shifted"):
            # old_text is two spaces in, so new_text lines must start with at least two spaces
            replace_once(original, "  def f(self):\n      return 1", "def g():\n    return 1")


class StillStrictTests(unittest.TestCase):
    def test_an_exact_match_comes_first(self):
        # The indentation-shifted try would find two matches here, but the exact one is unique
        original = "x = 1\n    x = 1\n"
        updated, mode = replace_once(original, "    x = 1\n", "    x = 2\n")
        self.assertEqual(updated, "x = 1\n    x = 2\n")
        self.assertEqual(mode, EXACT_MATCH)

    def test_more_than_one_tolerant_match_is_refused(self):
        original = "def a():\n    return 1\n\ndef b():\n    return 1\n"
        with self.assertRaisesRegex(ValueError, "more than once"):
            # The extra spaces rule out an exact match, so only the loose tries run
            replace_once(original, "return 1  \n", "return 2\n")

    def test_indentation_inside_the_block_must_still_match(self):
        original = "if x:\n    y()\n"
        with self.assertRaisesRegex(ValueError, "not found"):
            replace_once(original, "if x:\ny()\n", "if x:\nz()\n")

    def test_only_whole_lines_are_matched_loosely(self):
        # Part of a line with an extra space doesn't match
        with self.assertRaisesRegex(ValueError, "not found"):
            replace_once("return a - b\n", "a - b ", "a + b")

    def test_other_differences_are_still_not_found(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            replace_once("    return a - b\n", "return a-b\n", "return a + b\n")

    def test_old_text_of_only_blank_lines_is_not_matched_loosely(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            replace_once("a\n\nb\n", "  \n  \n", "x\n")


class EditToolTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.target = self.root / "demo.py"

    def test_result_says_how_it_matched_and_the_diff_is_real(self):
        self.target.write_text("def add(a, b):\n    return a - b   \n")
        approval = Mock(return_value=True)
        result = edit_file("demo.py", "return a - b\n", "return a + b\n",
                           workspace_root=self.root, on_edit_approval=approval)
        self.assertEqual(self.target.read_text(), "def add(a, b):\n    return a + b\n")
        self.assertEqual(result, f"Edited {self.target}. {MATCH_NOTES[SHIFTED_INDENT_MATCH]}")
        # The approval shows the file's real line, with its trailing spaces
        diff = approval.call_args.args[1]
        self.assertIn("-    return a - b   \n", diff)
        self.assertIn("+    return a + b\n", diff)

    def test_exact_edits_report_as_before(self):
        self.target.write_text("value = 1\n")
        result = edit_file("demo.py", "value = 1", "value = 2",
                           workspace_root=self.root, on_edit_approval=Mock(return_value=True))
        self.assertEqual(result, f"Edited {self.target}.")

    def test_a_loose_match_that_changes_nothing_is_refused(self):
        self.target.write_text("value = 1  \n")
        with self.assertRaisesRegex(ValueError, "wouldn't change the file"):
            prepare_edit("demo.py", "value = 1\n", "value = 1  \n", workspace_root=self.root)


if __name__ == "__main__":
    unittest.main()
