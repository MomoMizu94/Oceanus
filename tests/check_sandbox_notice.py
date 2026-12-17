"""Approval notices and prerequisite errors. No live models or shell launches."""
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from textual.app import App
from textual.widgets import Button, Static

from agent_core import approval_screen, guardrails, loop, shell_capture, shell_sandbox
from tests.check_file_tool_status import tool_request


class SandboxNoticeTests(unittest.TestCase):
    def test_non_posix_capture_reports_setup_error_before_path_or_process_work(self):
        # This early check must use the same reportable error as other prerequisites.
        with patch.object(shell_capture.os, "name", "nt"):
            with patch.object(shell_capture.subprocess, "Popen") as launch:
                with self.assertRaises(shell_sandbox.ShellSandboxError):
                    shell_capture.capture_shell("printf hello", cwd="unused")
        launch.assert_not_called()

    def test_cli_shows_limits_before_accepting_a_decision(self):
        for answer, expected in [("y", True), ("n", False), ("", False)]:
            with self.subTest(answer=answer):
                output = StringIO()

                def choose(prompt):
                    # The user must see the limits before being asked to approve.
                    self.assertIn(shell_sandbox.SHELL_SANDBOX_NOTICE, output.getvalue())
                    self.assertIn("printf hello", output.getvalue())
                    self.assertIn("/tmp/project", output.getvalue())
                    return answer

                with redirect_stdout(output), patch("builtins.input", side_effect=choose):
                    self.assertIs(guardrails.approve_shell("printf hello", "/tmp/project"), expected)

    def test_prerequisite_errors_have_a_specific_type(self):
        with patch.object(shell_sandbox.sys, "platform", "linux"):
            with patch.object(shell_sandbox.shutil, "which", return_value=None):
                with self.assertRaises(shell_sandbox.ShellSandboxError) as error:
                    shell_sandbox.find_bubblewrap()
        self.assertIn("bubblewrap", str(error.exception).lower())
        with patch.object(shell_sandbox.sys, "platform", "darwin"):
            with self.assertRaises(shell_sandbox.ShellSandboxError) as error:
                shell_sandbox.find_bubblewrap()
        self.assertIn("Linux", str(error.exception))

    def test_missing_launcher_becomes_a_tool_result_and_conversation_continues(self):
        history = []
        final = Mock(content="The sandbox is unavailable.", tool_calls=[])
        final.model_dump.return_value = {"role": "assistant", "content": final.content}
        request = tool_request(("run_shell", {"command": "printf hello"}))
        displayed = []

        with TemporaryDirectory() as directory, chdir(directory):
            with patch.object(loop, "call_model", side_effect=[request, final]) as model:
                with patch.object(shell_sandbox.shutil, "which", return_value=None):
                    with patch("agent_core.shell_capture.subprocess.Popen") as launch:
                        answer = loop.run_agent(
                            "Run the fixture command.", conversation_history=history,
                            on_approval=lambda *_: True,
                            on_tool_result=lambda name, text: displayed.append((name, text)),
                        )
        launch.assert_not_called()
        self.assertEqual(answer, final.content)
        self.assertEqual(model.call_count, 2)
        result, = [message for message in history if message["role"] == "tool"]
        self.assertEqual(result["tool_call_id"], "call_0")
        self.assertIn("ShellSandboxError", result["content"])
        self.assertIn("bubblewrap", result["content"].lower())
        self.assertNotIn("Exit code: 0", result["content"])
        self.assertEqual(displayed, [("run_shell", result["content"])])

    def test_unrelated_runtime_errors_are_not_relabelled_as_setup_failures(self):
        request = tool_request(("run_shell", {"command": "printf hello"}))
        with patch.object(loop, "call_model", return_value=request):
            with patch("agent_core.tools.shell.capture_shell", side_effect=RuntimeError("Fixture programming error")):
                with self.assertRaisesRegex(RuntimeError, "Fixture programming error"):
                    loop.run_agent("Run.", on_approval=lambda *_: True)


class DialogApp(App):
    def __init__(self):
        super().__init__()
        self.decisions = []

    def on_mount(self):
        self.push_screen(
            approval_screen.ShellApprovalScreen("printf '[bold]hello[/bold]'", "/tmp/project"),
            self.decisions.append,
        )


class SandboxNoticeTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_notice_keeps_approval_denial_and_default_deny_working(self):
        for key, expected in [("y", True), ("n", False), ("escape", False), ("enter", False)]:
            with self.subTest(key=key):
                app = DialogApp()
                async with app.run_test(size=(85, 25)) as pilot:
                    await pilot.pause()
                    screen = app.screen
                    self.assertIsInstance(screen, approval_screen.ShellApprovalScreen)
                    self.assertIs(app.focused, screen.query_one("#deny", Button))
                    notice = screen.query_one("#shell-limits", Static)
                    self.assertEqual(str(notice.content), shell_sandbox.SHELL_SANDBOX_NOTICE)
                    # Command text remains literal even when it contains markup brackets.
                    command_text = [str(widget.content) for widget in screen.query("#shell-details Static")]
                    self.assertTrue(any("[bold]hello[/bold]" in text for text in command_text))
                    await pilot.press(key)
                    await pilot.pause()
                    self.assertEqual(app.decisions, [expected])


if __name__ == "__main__":
    unittest.main()

