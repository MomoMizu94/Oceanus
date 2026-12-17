""" Check root project instructions with temporary files and mocked models """
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import BytesIO, StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core import cli, instructions
from agent_core.memory.session import load_session_state, save_session
from agent_core.permissions import PermissionMode, permission_instructions
from tests.skill_catalog import built_in_catalog


def setUpModule():
    # Keep the user's installed skills out of the expected prompt; only built-in skills are listed
    patcher = patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class ProjectInstructionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.workspace = self.home / "Project with spaces"
        self.workspace.mkdir()
        self.path = self.workspace / "AGENTS.md"
        self.session = self.home / "session.json"
        self.original_cwd = Path.cwd()
        self.addCleanup(os.chdir, self.original_cwd)
        home_patch = patch.object(Path, "home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def load(self):
        return instructions.load_project_instructions(self.workspace)

    def test_missing_file_does_not_create_it_or_search_other_directories(self):
        (self.home / "AGENTS.md").write_text("PARENT_RULE")
        nested = self.workspace / "src"
        nested.mkdir()
        (nested / "AGENTS.md").write_text("NESTED_RULE")
        os.chdir(nested)
        self.assertEqual(self.load(), "")
        self.assertFalse(self.path.exists())
        self.path.write_text("ROOT_RULE")
        self.assertEqual(self.load(), "ROOT_RULE")

    def test_exact_text_and_empty_files_are_preserved(self):
        for text in ["", " \t\r\n", "  Use 日本語 and ä\r\n"]:
            with self.subTest(text=text):
                self.path.write_bytes(text.encode("utf-8"))
                self.assertEqual(self.load(), text)

    def test_exact_byte_limit_and_invalid_contents(self):
        data = "ä".encode("utf-8") * (instructions.MAX_INSTRUCTION_BYTES // 2)
        self.path.write_bytes(data)
        self.assertEqual(self.load(), data.decode("utf-8"))
        for invalid in [data + b"x", b"bad\xff", b"bad\x00text"]:
            with self.subTest(size=len(invalid)):
                self.path.write_bytes(invalid)
                with self.assertRaises(ValueError) as caught:
                    self.load()
                self.assertIn(str(self.path), str(caught.exception))

    def test_shared_reader_is_bounded(self):
        source = BytesIO(b"x" * 100)
        source.read = Mock(wraps=source.read)
        with patch.object(instructions, "MAX_INSTRUCTION_BYTES", 8):
            with self.assertRaises(ValueError):
                instructions._read_instruction_text(source, self.path)
        source.read.assert_called_once_with(9)

    def test_symlinks_are_rejected_even_when_broken_or_inside_workspace(self):
        outside = self.home / "outside.md"
        outside.write_text("OUTSIDE_RULE")
        inside = self.workspace / "rules.md"
        inside.write_text("INSIDE_RULE")
        for target in [outside, inside, self.home / "missing.md"]:
            with self.subTest(target=target):
                self.path.symlink_to(target)
                try:
                    with self.assertRaises(OSError) as caught:
                        self.load()
                    self.assertIn(str(self.path), str(caught.exception))
                finally:
                    self.path.unlink()

    def test_directories_and_pipes_are_rejected(self):
        self.path.mkdir()
        with self.assertRaises(ValueError):
            self.load()
        self.path.rmdir()
        os.mkfifo(self.path)
        with self.assertRaises(ValueError):
            self.load()

    def test_permission_failures_propagate_and_close_directory(self):
        real_open = os.open
        opened = []

        def deny_file(path, flags, **kwargs):
            if path == "AGENTS.md":
                raise PermissionError("Fixture denied")
            descriptor = real_open(path, flags, **kwargs)
            opened.append(descriptor)
            return descriptor

        with patch.object(instructions.os, "open", side_effect=deny_file):
            with self.assertRaises(OSError) as caught:
                self.load()
        self.assertIn(str(self.path), str(caught.exception))
        for descriptor in opened:
            with self.assertRaises(OSError):
                os.fstat(descriptor)

    def test_missing_workspace_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            instructions.load_project_instructions(self.home / "missing")

    def test_prompt_order_precedence_and_permissions(self):
        personal = self.home / ".oceanus" / "AGENTS.md"
        personal.parent.mkdir()
        personal.write_text("PERSONAL_RULE")
        self.path.write_text("PROJECT_RULE")
        prompt = instructions.build_system_prompt("BUILT_IN", workspace=self.workspace)
        self.assertTrue(prompt.startswith("BUILT_IN"))
        self.assertLess(prompt.index("PERSONAL_RULE"), prompt.index("PROJECT_RULE"))
        self.assertEqual(prompt.count("PROJECT_RULE"), 1)
        self.assertIn("take precedence over conflicting personal preferences", prompt)
        self.assertIn("explicit requests take precedence", prompt)
        self.assertIn("do not override the built-in rules", prompt)
        self.assertIn("tool permissions or operation approvals", prompt)

    def test_empty_or_removed_project_keeps_personal_prompt(self):
        expected = instructions.build_system_prompt("BUILT_IN")
        for contents in ["", " \n\t"]:
            self.path.write_text(contents)
            self.assertEqual(instructions.build_system_prompt(
                "BUILT_IN", workspace=self.workspace), expected)
        self.path.unlink()
        self.assertEqual(instructions.build_system_prompt(
            "BUILT_IN", workspace=self.workspace), expected)

    def run_cli(self, *options):
        seen = []
        reply = Mock(content="Done", tool_calls=[])
        reply.model_dump.return_value = {"role": "assistant", "content": "Done"}

        def model(messages, **kwargs):
            seen.append(deepcopy(messages))
            self.assertEqual(kwargs["allowed_tools"], frozenset())
            return reply

        argv = ["oceanus", "Continue", "--no-tools", *options]
        with patch("sys.argv", argv), patch("agent_core.loop.call_model", side_effect=model), \
                patch("builtins.input", side_effect=AssertionError("Unexpected approval")), \
                redirect_stdout(StringIO()):
            cli.main()
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_cli_selected_workspace_then_resumed_compacted_history_refreshes(self):
        (self.home / "AGENTS.md").write_text("WRONG_WORKSPACE")
        self.path.write_text("FIRST_PROJECT_RULE")
        os.chdir(self.home)
        first = self.run_cli("--workspace", str(self.workspace), "--save", str(self.session))
        self.assertIn("FIRST_PROJECT_RULE", first[0]["content"])
        self.assertNotIn("WRONG_WORKSPACE", first[0]["content"])
        full, _, workspace = load_session_state(self.session)
        active = [deepcopy(full[0]), {"role": "assistant", "content": "SUMMARY"}]
        save_session(self.session, full, workspace=workspace, active_messages=active)
        for contents in ["SECOND_PROJECT_RULE", None]:
            with self.subTest(contents=contents):
                old_full, old_active, _ = load_session_state(self.session)
                if contents is None:
                    self.path.unlink()
                else:
                    self.path.write_text(contents)
                os.chdir(self.home)
                seen = self.run_cli("--resume", str(self.session))
                # The CLI adds the permission-mode text after the project instructions
                expected = (
                    instructions.build_system_prompt("", workspace=self.workspace)
                    + built_in_catalog() + permission_instructions(PermissionMode.ASK)
                )
                self.assertTrue(seen[0]["content"].endswith(expected))
                self.assertNotIn("FIRST_PROJECT_RULE", seen[0]["content"])
                if contents is None:
                    self.assertNotIn("SECOND_PROJECT_RULE", seen[0]["content"])
                self.assertEqual(seen[1:-1], old_active[1:])
                full, active, _ = load_session_state(self.session)
                self.assertEqual(full[0], active[0])
                self.assertEqual(full[1:-2], old_full[1:])

    def test_invalid_project_stops_cli_before_agent_or_checkpoint(self):
        history = [{"role": "system", "content": "SAVED_RULE"}]
        save_session(self.session, history, workspace=self.workspace)
        original = self.session.read_bytes()
        for data in [b"bad\xff", b"bad\x00", b"x" * (instructions.MAX_INSTRUCTION_BYTES + 1)]:
            with self.subTest(size=len(data)):
                self.path.write_bytes(data)
                argv = ["oceanus", "Continue", "--resume", str(self.session)]
                errors = StringIO()
                with patch("sys.argv", argv), patch("agent_core.cli.run_agent") as agent, \
                        redirect_stderr(errors):
                    with self.assertRaises(SystemExit) as caught:
                        cli.main()
                self.assertEqual(caught.exception.code, 2)
                agent.assert_not_called()
                self.assertIn("Could not load instructions", errors.getvalue())
                self.assertIn(str(self.path), errors.getvalue())
                self.assertEqual(self.session.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
