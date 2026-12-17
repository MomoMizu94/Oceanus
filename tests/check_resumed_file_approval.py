"""Resume saved conversations through CLI and TUI without reusing approval.

Models are mocked. File operations and session save/load use temporary files.
"""
import asyncio
from contextlib import chdir, contextmanager, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.prompt_editor import PromptEditor

from agent_core.cli import main as cli_main
from agent_core.file_approval_screen import FileApprovalScreen
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from agent_core.session_picker import SessionPicker
from agent_core.tui import OceanusApp


def tool_request(tool, path, call_id):
    arguments = {"path": str(path)}
    if tool == "write_file":
        arguments["content"] = f"Written by {call_id}."
    function = {"name": tool, "arguments": json.dumps(arguments)}
    reply = Mock(content=None, tool_calls=[SimpleNamespace(
        id=call_id, function=SimpleNamespace(**function)
    )])
    reply.model_dump.return_value = {
        "role": "assistant",
        "tool_calls": [{"id": call_id, "type": "function", "function": function}],
    }
    return reply


def final_reply():
    reply = Mock(content="Finished.", tool_calls=[])
    reply.model_dump.return_value = {"role": "assistant", "content": "Finished."}
    return reply


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


class FileApprovalFixtures:
    def setUp(self):
        temporary = TemporaryDirectory(prefix="oceanus-resume-approval-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.workspace = base / "workspace"
        self.workspace.mkdir()
        self.target = base / "external.txt"
        sessions = base / "sessions"
        sessions.mkdir()
        self.session = sessions / "saved.json"

    def previous_operation(self, tool, approved):
        self.target.write_text("Original contents.", encoding="utf-8")
        previous_path = self.target
        if tool == "write_file":
            # write_file only creates new files, so the earlier write goes to a path that doesn't exist yet
            previous_path = self.target.with_name("previous.txt")
            previous_path.unlink(missing_ok=True)
        history = []
        approval = Mock(return_value=approved)
        with chdir(self.workspace), patch(
            "agent_core.loop.call_model",
            side_effect=[tool_request(tool, previous_path, "previous"), final_reply()],
        ):
            run_agent(
                "Earlier file operation.",
                system_prompt="Previous instructions.",
                conversation_history=history,
                on_file_approval=approval,
            )
        approval.assert_called_once()
        payload = json.loads(history[-2]["content"])
        self.assertEqual(payload["status"], "success" if approved else "error")
        save_session(self.session, history, workspace=self.workspace)
        return history

    @contextmanager
    def observe_access(self):
        original_open = Path.open
        original_write = Path.write_text
        accesses = []

        def opened(path, *args, **kwargs):
            mode = kwargs.get("mode", args[0] if args else "r")
            if path == self.target and "r" in mode:
                accesses.append("read")
            return original_open(path, *args, **kwargs)

        def write(path, *args, **kwargs):
            if path == self.target:
                accesses.append("write")
            return original_write(path, *args, **kwargs)

        with patch.object(Path, "open", opened), patch.object(Path, "write_text", write):
            yield accesses

    def check_result(self, history, previous, tool, approved, before, accesses):
        # The current system prompt may replace the first saved message.
        self.assertEqual(history[1:len(previous)], previous[1:])
        message = history[-2]
        self.assertEqual(message["tool_call_id"], "resumed")
        payload = json.loads(message["content"])
        self.assertEqual(payload["status"], "success" if approved else "error")
        operation = "read" if tool == "read_file" else "write"
        self.assertEqual(accesses, [operation] if approved else [])
        if not approved:
            self.assertEqual(payload["error_type"], "PermissionError")
        elif tool == "read_file":
            self.assertEqual(json.loads(payload["content"])["content"], before)
        expected = "Written by resumed." if approved and tool == "write_file" else before
        if expected is None:
            # A denied write leaves the new file uncreated
            self.assertFalse(self.target.exists())
        else:
            self.assertEqual(self.target.read_text(encoding="utf-8"), expected)


class CLIResumeApprovalTests(FileApprovalFixtures, unittest.TestCase):
    def test_saved_approval_and_denial_both_require_a_new_decision(self):
        for tool in ("read_file", "write_file"):
            for previous_approval in (True, False):
                for approved in (True, False):
                    with self.subTest(tool=tool, previous=previous_approval, approved=approved):
                        previous = self.previous_operation(tool, previous_approval)
                        before = self.target.read_text(encoding="utf-8")
                        if tool == "write_file":
                            # The resumed write creates the target, so it can't exist yet
                            self.target.unlink()
                            before = None

                        def choose(prompt):
                            self.assertEqual(accesses, [], "File accessed before approval")
                            return "y" if approved else "n"

                        argv = ["oceanus", "Another file operation.", "--resume", str(self.session),
                                "--save", str(self.session)]
                        with chdir(self.workspace), self.observe_access() as accesses, patch(
                            "sys.argv", argv
                        ), patch("builtins.input", side_effect=choose) as approval, patch(
                            "agent_core.loop.call_model",
                            side_effect=[tool_request(tool, self.target, "resumed"), final_reply()],
                        ) as model, redirect_stdout(StringIO()):
                            cli_main()
                        approval.assert_called_once()
                        self.assertEqual(model.call_count, 2)
                        self.check_result(load_session(self.session), previous, tool, approved, before, accesses)


class TUIResumeApprovalTests(FileApprovalFixtures, unittest.IsolatedAsyncioTestCase):
    async def test_saved_approval_and_denial_both_require_a_new_dialog(self):
        for tool in ("read_file", "write_file"):
            for previous_approval in (True, False):
                for approved in (True, False):
                    with self.subTest(tool=tool, previous=previous_approval, approved=approved):
                        previous = self.previous_operation(tool, previous_approval)
                        before = self.target.read_text(encoding="utf-8")
                        if tool == "write_file":
                            # The resumed write creates the target, so it can't exist yet
                            self.target.unlink()
                            before = None
                        with chdir(self.workspace), self.observe_access() as accesses, patch(
                            "agent_core.loop.call_model",
                            side_effect=[tool_request(tool, self.target, "resumed"), final_reply()],
                        ) as model, patch("agent_core.tui.list_ollama_models", return_value=["qwen2.5:7b"]):
                            app = OceanusApp()
                            # Keep all session writes inside this test's directory.
                            app.session_path = self.session.parent / "fresh.json"
                            async with app.run_test(size=(100, 35)) as pilot:
                                await pilot.press(*"/continue", "enter")
                                # The list reads the saved conversations after it opens
                                await until(lambda: isinstance(app.screen, SessionPicker) and app.screen.paths)
                                await pilot.press("enter")
                                await until(lambda: app.conversation_history == previous)
                                self.assertEqual(app.session_path, self.session)
                                model.assert_not_called()
                                self.assertEqual(accesses, [])

                                app.query_one("#task-input", PromptEditor).text = "Another file operation."
                                await pilot.press("enter")
                                await until(lambda: isinstance(app.screen, FileApprovalScreen) or not app.busy)
                                self.assertIsInstance(app.screen, FileApprovalScreen)
                                self.assertEqual(app.screen.path, str(self.target))
                                self.assertEqual(app.screen.operation, "read" if tool == "read_file" else "write")
                                self.assertEqual(accesses, [], "File accessed before approval")
                                await pilot.press("y" if approved else "escape")
                                await until(lambda: not app.busy)
                                self.assertEqual(len(app.screen_stack), 1)
                                self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)
                                self.assertEqual(model.call_count, 2)
                                saved = load_session(self.session)
                                self.assertEqual(saved, app.conversation_history)
                        self.check_result(saved, previous, tool, approved, before, accesses)


if __name__ == "__main__":
    unittest.main()
