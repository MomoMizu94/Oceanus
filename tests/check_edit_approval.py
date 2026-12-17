"""CLI review display and real writer integration, without model calls."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.edit_approval import approve_edit, describe_edit
from agent_core.tools.edits import apply_edit, prepare_edit


class EditApprovalTests(unittest.TestCase):
    def test_display_identifies_path_and_keeps_full_diff(self):
        path = "/tmp/[bold]例.py"
        diff = "--- original\n+++ updated\n@@ -1 +1 @@\n-old\n+new🙂\n"
        text = describe_edit(path, diff)
        self.assertIn(repr(path), text)
        self.assertIn(diff, text)

    def test_path_control_characters_are_escaped(self):
        path = "/tmp/bad\n\x1b[2J\r\u202efile.py"
        text = describe_edit(path, "-old\n+new\n")
        self.assertIn(repr(path), text)
        for character in ("\x1b", "\r", "\u202e"):
            self.assertNotIn(character, text)

    def test_diff_control_characters_are_visible_not_executed(self):
        text = describe_edit("demo.py", "-\told\r\n+\x1b[2J\x07\x08\x00\u202e\x9bnew\n")
        for character in ("\t", "\r", "\x1b", "\x07", "\x08", "\x00", "\u202e", "\x9b"):
            self.assertNotIn(character, text)
            self.assertIn(repr(character)[1:-1], text)

    def test_literal_escape_text_differs_from_actual_control_character(self):
        actual = describe_edit("demo.py", "+\tindent\n")
        literal = describe_edit("demo.py", "+\\tindent\n")
        self.assertIn("+\\tindent\n", actual)
        self.assertIn("+\\\\tindent\n", literal)
        self.assertNotEqual(actual, literal)

    def test_only_y_approves(self):
        for answer, expected in (("y", True), ("Y", True), (" y ", True), ("", False),
                                 ("n", False), ("yes", False), ("true", False)):
            with self.subTest(answer=answer), redirect_stdout(io.StringIO()):
                with patch("builtins.input", return_value=answer) as prompt:
                    self.assertIs(approve_edit("demo.py", "-old\n+new\n"), expected)
                    prompt.assert_called_once()

    def test_eof_denies(self):
        with redirect_stdout(io.StringIO()), patch("builtins.input", side_effect=EOFError):
            self.assertIs(approve_edit("demo.py", "-old\n+new\n"), False)

    def test_complete_display_precedes_input(self):
        output = io.StringIO()
        diff = "-old\n+new\n"

        def answer(prompt):
            self.assertIn(describe_edit("demo.py", diff), output.getvalue())
            return "n"

        with redirect_stdout(output), patch("builtins.input", side_effect=answer):
            self.assertFalse(approve_edit("demo.py", diff))

    def test_each_call_prompts_again(self):
        with redirect_stdout(io.StringIO()), patch("builtins.input", side_effect=["n", "y"]) as prompt:
            self.assertFalse(approve_edit("demo.py", "-old\n+new\n"))
            self.assertTrue(approve_edit("demo.py", "-old\n+new\n"))
            self.assertEqual(prompt.call_count, 2)

    def test_writer_uses_cli_decision_and_preserves_actual_tabs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "demo.py"
            original = b"\treturn a - b\n"
            for answer in ("n", "y"):
                with self.subTest(answer=answer):
                    target.write_bytes(original)
                    proposal = prepare_edit("demo.py", "a - b", "a + b", workspace_root=root)
                    output = io.StringIO()
                    with redirect_stdout(output), patch("builtins.input", return_value=answer):
                        if answer == "n":
                            with self.assertRaises(PermissionError):
                                apply_edit(proposal, workspace_root=root, on_edit_approval=approve_edit)
                        else:
                            apply_edit(proposal, workspace_root=root, on_edit_approval=approve_edit)
                    expected = original if answer == "n" else b"\treturn a + b\n"
                    self.assertEqual(target.read_bytes(), expected)
                    self.assertIn("\\treturn", output.getvalue())
                    self.assertNotIn("\t", output.getvalue())

    def test_change_while_cli_prompt_is_open_is_preserved(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "demo.py"
            target.write_text("old\n")
            proposal = prepare_edit("demo.py", "old", "new", workspace_root=root)

            def answer(prompt):
                target.write_text("changed during review\n")
                return "y"

            with redirect_stdout(io.StringIO()), patch("builtins.input", side_effect=answer):
                with self.assertRaises(ValueError):
                    apply_edit(proposal, workspace_root=root, on_edit_approval=approve_edit)
            self.assertEqual(target.read_text(), "changed during review\n")


if __name__ == "__main__":
    unittest.main()
