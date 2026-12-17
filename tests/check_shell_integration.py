"""Shell capture through formatting and interfaces. Models are always mocked."""
import asyncio
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.memory.session import load_session
from agent_core.loop import run_agent
from agent_core.shell_capture import capture_shell
from agent_core.tools.shell import run_shell
from tests.check_file_tool_status import tool_request
from tests.check_shell_output import output_logs
from tests.shell_fixtures import captured_result


class ShellIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        # Keep the workspace separate from the fake home used for output logs.
        self.root = Path(temporary.name) / "workspace"
        self.root.mkdir()
        home = Path(temporary.name) / "home"
        home.mkdir()
        home_patch = patch.object(Path, "home", return_value=home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def format_capture(self, captured):
        with patch("agent_core.tools.shell.capture_shell", return_value=captured) as reader:
            result = run_shell("test command", on_approval=lambda *_: True)
        reader.assert_called_once_with("test command", cwd=str(Path.cwd()), timeout=60)
        return result

    def test_capture_loss_is_preserved_in_log_metadata(self):
        result = self.format_capture(captured_result("a" * 9000, "b" * 8000, max_chars=5000))
        logs = output_logs(result)
        self.assertEqual(len(logs), 2)
        for log, original in zip(logs, (9000, 8000)):
            self.assertEqual(log["original_chars"], original)
            self.assertEqual(log["stored_chars"], 5000)
            self.assertTrue(log["truncated"])
            self.assertFalse(log["capture_incomplete"])
            self.assertEqual(log["next_offset"], 4000)
        self.assertIn("Remaining output was discarded", result)

    def test_small_clipped_capture_is_not_reported_as_complete(self):
        result = self.format_capture(captured_result("abcdef", max_chars=3))
        self.assertIn("STDOUT:\nabc", result)
        self.assertIn("retained 3 of 6 received characters", result)
        self.assertIn("Remaining output was discarded", result)
        self.assertEqual(output_logs(result), [])

    def test_timeout_includes_both_partial_streams_and_process_status(self):
        result = self.format_capture(captured_result("before timeout", "partial error", returncode=-9, timed_out=True))
        self.assertTrue(result.startswith("Command timed out after 60 seconds."))
        self.assertIn("Direct process exit code: -9", result)
        self.assertIn("STDOUT:\nbefore timeout", result)
        self.assertIn("STDERR:\npartial error", result)

    def test_zero_exit_code_does_not_hide_timeout_or_incomplete_capture(self):
        result = self.format_capture(captured_result("x" * 5000, timed_out=True, capture_incomplete=True))
        self.assertTrue(result.startswith("Command timed out"))
        self.assertIn("Direct process exit code: 0", result)
        self.assertIn("Output collection stopped before EOF", result)
        self.assertIn("Counts cover only received text", result)
        self.assertIn("Detached processes may still be running", result)
        log, = output_logs(result)
        self.assertTrue(log["capture_incomplete"])
        self.assertFalse(log["truncated"])
        self.assertEqual(log["original_chars"], 5000)

    def test_storage_failure_preserves_timeout_capture_loss_and_exit_code(self):
        with patch("agent_core.tools.shell.save_output_log", side_effect=OSError("disk full")):
            result = self.format_capture(captured_result("x" * 6000, returncode=-9, timed_out=True, max_chars=5000))
        self.assertIn("Command timed out", result)
        self.assertIn("Direct process exit code: -9", result)
        self.assertIn("retained 5000 of 6000", result)
        self.assertIn("Log unavailable", result)
        self.assertEqual(output_logs(result), [])

    def test_only_explicit_approval_reaches_reader_and_approval_happens_first(self):
        with patch("agent_core.tools.shell.capture_shell", return_value=captured_result()) as reader:
            for decision in (False, None, 1, "yes"):
                with self.subTest(decision=decision):
                    self.assertIn("denied", run_shell("test", on_approval=Mock(return_value=decision)))
            reader.assert_not_called()

            def approve(command, cwd):
                reader.assert_not_called()
                self.assertEqual(command, "test")
                self.assertEqual(cwd, str(Path.cwd()))
                return True

            run_shell("test", on_approval=approve)
            reader.assert_called_once()

    @unittest.skipUnless(sys.platform.startswith("linux"), "Real command checks run on Linux.")
    def test_real_reader_output_is_saved_with_original_counts(self):
        def bounded_reader(command, *, cwd, timeout):
            return capture_shell(command, cwd=cwd, timeout=timeout, max_chars=5000)
        command = "exec " + shlex.join(["/usr/bin/python3", "-c", "import os; os.write(1, b'x' * 6000)"])
        with chdir(self.root), patch("agent_core.tools.shell.capture_shell", side_effect=bounded_reader) as reader:
            result = run_shell(command, on_approval=lambda *_: True)
        reader.assert_called_once()
        self.assertTrue(result.startswith("Exit code: 0"))
        log, = output_logs(result)
        self.assertEqual(Path(log["path"]).read_text(), "x" * 5000)
        self.assertEqual(log["original_chars"], 6000)
        self.assertTrue(log["truncated"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Real command checks run on Linux.")
    def test_real_timeout_output_reaches_formatter(self):
        def short_reader(command, *, cwd, timeout):
            return capture_shell(command, cwd=cwd, timeout=1)
        command = "exec " + shlex.join(["/usr/bin/python3", "-c", "import os, time; os.write(1, b'partial'); time.sleep(10)"])
        with chdir(self.root), patch("agent_core.tools.shell.capture_shell", side_effect=short_reader) as reader:
            result = run_shell(command, on_approval=lambda *_: True)
        reader.assert_called_once()
        self.assertIn("Command timed out", result)
        self.assertIn("STDOUT:\npartial", result)

    def test_loop_preserves_exact_result_in_history_and_callback(self):
        history, displayed = [], []
        final = Mock(content="Finished.", tool_calls=[])
        final.model_dump.return_value = {"role": "assistant", "content": "Finished."}
        with patch("agent_core.loop.call_model", side_effect=[tool_request(("run_shell", {"command": "test"})), final]), patch(
            "agent_core.tools.shell.capture_shell", return_value=captured_result("partial", timed_out=True, capture_incomplete=True)
        ):
            run_agent("Test.", conversation_history=history, on_approval=lambda *_: True,
                      on_tool_result=lambda name, result: displayed.append((name, result)))
        tool, = [message for message in history if message["role"] == "tool"]
        self.assertEqual(displayed, [("run_shell", tool["content"])])
        self.assertIn("Command timed out", tool["content"])
        self.assertIn("Output collection stopped before EOF", tool["content"])

    def test_cli_prints_and_saves_timeout_and_partial_output(self):
        session = self.root / "session.json"
        final = Mock(content="Finished.", tool_calls=[])
        final.model_dump.return_value = {"role": "assistant", "content": "Finished."}
        output = StringIO()
        with chdir(self.root), patch("sys.argv", ["oceanus", "Test.", "--save", str(session)]), patch(
            "agent_core.loop.call_model", side_effect=[tool_request(("run_shell", {"command": "test"})), final]
        ), patch("builtins.input", return_value="y"), patch(
            "agent_core.tools.shell.capture_shell", return_value=captured_result("partial", timed_out=True)
        ) as reader, redirect_stdout(output):
            main()
        reader.assert_called_once()
        tool, = [message for message in load_session(session) if message["role"] == "tool"]
        self.assertIn(tool["content"], output.getvalue())
        self.assertIn("Command timed out", tool["content"])
        self.assertIn("STDOUT:\npartial", tool["content"])


class ShellTUIIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_approved_timeout_result_is_displayed_and_saved_in_history(self):
        from agent_core.approval_screen import ShellApprovalScreen
        from agent_core.tui import OceanusApp
        from agent_core.prompt_editor import PromptEditor

        final = Mock(content="Finished.", tool_calls=[])
        final.model_dump.return_value = {"role": "assistant", "content": "Finished."}
        app = OceanusApp()
        messages = []
        write = app.write_message

        def record(text, **options):
            messages.append(text)
            write(text, **options)

        with TemporaryDirectory() as directory, chdir(directory), patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
            "agent_core.loop.call_model", side_effect=[tool_request(("run_shell", {"command": "test"})), final]
        ), patch("agent_core.tools.shell.capture_shell", return_value=captured_result("partial", timed_out=True, capture_incomplete=True)) as reader, patch.object(
            app, "write_message", side_effect=record
        ):
            async with app.run_test(size=(100, 35)) as pilot:
                app.query_one("#permission-select").value = "read-only"
                app.query_one("#task-input", PromptEditor).text = "Test."
                await pilot.press("enter")
                async with asyncio.timeout(8):
                    while not isinstance(app.screen, ShellApprovalScreen):
                        await asyncio.sleep(0.01)
                reader.assert_not_called()
                await pilot.press("y")
                async with asyncio.timeout(8):
                    while app.busy:
                        await asyncio.sleep(0.01)
                reader.assert_called_once()
                tool, = [message for message in app.conversation_history if message["role"] == "tool"]
                self.assertIn("Command timed out", tool["content"])
                self.assertIn("STDOUT:\npartial", tool["content"])
                self.assertIn("Output collection stopped before EOF", tool["content"])
                self.assertTrue(any(tool["content"] in message for message in messages))
                self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)


if __name__ == "__main__":
    unittest.main()
