"""Sensitive-access display and CLI decisions. Only fake temporary data is used."""

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.guardrails import resolve_workspace_path
from agent_core.sensitive_approval import approve_sensitive_access, describe_sensitive_access


class SensitiveApprovalTests(unittest.TestCase):
    def test_description_identifies_operation_path_and_reason(self):
        path = "/workspace/[bold]例/.env"
        reason = "Environment files may contain secrets."
        for operation in ("read", "write", "list"):
            with self.subTest(operation=operation):
                text = describe_sensitive_access(operation, path, reason)
                self.assertIn(operation, text)
                self.assertIn(repr(path), text)
                self.assertIn(repr(reason), text)
                self.assertIn("model", text.lower())
                self.assertIn("history", text.lower())
                self.assertIn("external", text.lower())
                self.assertIn("future", text.lower())

    def test_operation_descriptions_distinguish_read_write_and_list(self):
        read = describe_sensitive_access("read", "/workspace/.env", "Example reason").lower()
        write = describe_sensitive_access("write", "/workspace/.env", "Example reason").lower()
        listing = describe_sensitive_access("list", "/workspace/.aws", "Example reason").lower()
        self.assertIn("read protected file contents", read)
        self.assertIn("overwrite", write)
        self.assertIn("names and types", listing)
        self.assertIn("does not approve reading", listing)

    def test_path_and_reason_control_characters_are_escaped(self):
        path = "/workspace/bad\n\x1b[2J\r\u202e.env"
        reason = "Reason\twith\ncontrol\x07\x08\x00\x9bcharacters"
        text = describe_sensitive_access("read", path, reason)
        self.assertIn(repr(path), text)
        self.assertIn(repr(reason), text)
        for character in ("\x1b", "\r", "\u202e", "\t", "\x07", "\x08", "\x00", "\x9b"):
            self.assertNotIn(character, text)
        # The field's newline must appear as text, not as another dialog line.
        self.assertIn("bad\\n", text)

    def test_literal_escape_text_stays_distinct_from_actual_control(self):
        actual = describe_sensitive_access("read", "/workspace/a\tb", "Reason")
        literal = describe_sensitive_access("read", "/workspace/a\\tb", "Reason")
        self.assertNotEqual(actual, literal)
        self.assertIn(repr("/workspace/a\tb"), actual)
        self.assertIn(repr("/workspace/a\\tb"), literal)

    def test_only_y_approves(self):
        for answer, expected in (("y", True), ("Y", True), (" y ", True),
                                 ("", False), ("n", False), ("yes", False), ("true", False)):
            with self.subTest(answer=answer), redirect_stdout(io.StringIO()):
                with patch("builtins.input", return_value=answer) as prompt:
                    self.assertIs(approve_sensitive_access("read", "/workspace/.env", "Reason"),
                                  expected)
                    prompt.assert_called_once()

    def test_eof_denies(self):
        with redirect_stdout(io.StringIO()), patch("builtins.input", side_effect=EOFError):
            self.assertIs(approve_sensitive_access("read", "/workspace/.env", "Reason"), False)

    def test_description_and_disclosure_precede_input(self):
        output = io.StringIO()
        def answer(prompt):
            shown = output.getvalue().lower()
            for required in (".env", "reason", "read", "model", "history"):
                self.assertIn(required, shown)
            return "n"
        with redirect_stdout(output), patch("builtins.input", side_effect=answer):
            self.assertFalse(approve_sensitive_access("read", "/workspace/.env", "Reason"))

    def test_later_requests_prompt_again_after_approval_or_denial(self):
        with redirect_stdout(io.StringIO()):
            with patch("builtins.input", side_effect=["y", "n", "y"]) as prompt:
                decisions = [approve_sensitive_access("read", "/workspace/.env", "Reason")
                             for _ in range(3)]
                self.assertEqual(decisions, [True, False, True])
                self.assertEqual(prompt.call_count, 3)

    def test_invalid_requests_fail_before_display_or_input(self):
        invalid = [(operation, "/workspace/.env", "Reason")
                   for operation in ("search", "delete", "READ", "read\nApprove", None)]
        invalid += [("read", value, "Reason") for value in ("", None, 42)]
        invalid += [("read", "/workspace/.env", value) for value in ("", None, 42)]
        for arguments in invalid:
            with self.subTest(arguments=arguments):
                output = io.StringIO()
                with redirect_stdout(output), patch("builtins.input") as prompt:
                    with self.assertRaises(ValueError):
                        approve_sensitive_access(*arguments)
                    prompt.assert_not_called()
                self.assertEqual(output.getvalue(), "")

    def test_callback_never_opens_the_target(self):
        with patch.object(Path, "open") as opened, patch("os.open") as descriptor:
            with redirect_stdout(io.StringIO()), patch("builtins.input", return_value="y"):
                self.assertTrue(approve_sensitive_access("read", "/missing/.env", "Reason"))
            opened.assert_not_called()
            descriptor.assert_not_called()

    def test_real_resolver_uses_decision_before_returning_sensitive_path(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            target = root / ".env"
            target.write_text("FAKE_VALUE=sample\n", encoding="utf-8")
            for answer in ("n", "y"):
                with self.subTest(answer=answer):
                    output = io.StringIO()
                    with redirect_stdout(output), patch("builtins.input", return_value=answer):
                        if answer == "n":
                            with self.assertRaises(PermissionError):
                                resolve_workspace_path(".env", root,
                                                       on_sensitive_approval=approve_sensitive_access)
                        else:
                            resolved = resolve_workspace_path(".env", root,
                                                              on_sensitive_approval=approve_sensitive_access)
                            self.assertEqual(resolved, target)
                    self.assertNotIn("FAKE_VALUE", output.getvalue())
                    self.assertEqual(target.read_text(), "FAKE_VALUE=sample\n")

    def test_sensitive_approval_does_not_replace_external_approval(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            root = base / "workspace"
            root.mkdir()
            target = base / ".env"
            target.write_text("Fake", encoding="utf-8")
            external = Mock(return_value=False)
            with redirect_stdout(io.StringIO()), patch("builtins.input", return_value="y"):
                with self.assertRaises(PermissionError):
                    resolve_workspace_path(str(target), root,
                                           on_sensitive_approval=approve_sensitive_access,
                                           on_file_approval=external)
            external.assert_called_once_with("read", str(target))
            self.assertEqual(target.read_text(), "Fake")


if __name__ == "__main__":
    unittest.main()
