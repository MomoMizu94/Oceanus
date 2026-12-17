"""Directory tool integration with mocked models and temporary directories."""
import asyncio
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.tools.registry import get_tool_schemas


def request(path):
    function = {"name": "list_directory", "arguments": json.dumps({"path": str(path), "max_entries": 20})}
    reply = Mock(content=None, tool_calls=[SimpleNamespace(id="listing", function=SimpleNamespace(**function))])
    reply.model_dump.return_value = {"role": "assistant", "tool_calls": [
        {"id": "listing", "type": "function", "function": function}
    ]}
    return reply


def final_reply():
    reply = Mock(content="Finished.", tool_calls=[])
    reply.model_dump.return_value = {"role": "assistant", "content": "Finished."}
    return reply


def setUpModule():
    # Keep the user's installed skills out of these checks, so scan counts only include the tool's own scans
    patcher = patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class DirectoryIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.base / "outside"
        self.target.mkdir()
        (self.target / "note.txt").touch()

    def run_listing(self, path, **kwargs):
        history = []
        status = Mock()
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=[request(path), final_reply()]):
            answer = run_agent("List this directory.", conversation_history=history,
                               on_tool_status=status, **kwargs)
        result = json.loads(next(message["content"] for message in history if message["role"] == "tool"))
        status.assert_called_once_with("list_directory", result["status"])
        return answer, result

    def test_schema_filtering_and_internal_listing(self):
        schemas = get_tool_schemas({"list_directory"})
        self.assertEqual(len(schemas), 1)
        definition = schemas[0]["function"]
        self.assertEqual(definition["name"], "list_directory")
        self.assertTrue(definition["strict"])
        parameters = definition["parameters"]
        self.assertEqual(set(parameters["properties"]), {"path", "max_entries"})
        self.assertEqual(set(parameters["required"]), {"path", "max_entries"})
        self.assertFalse(parameters["additionalProperties"])
        approval = Mock()
        _, result = self.run_listing(".", on_file_approval=approval, allowed_tools={"list_directory"})
        self.assertEqual(result["status"], "success")
        self.assertEqual(json.loads(result["content"])["path"], str(self.root))
        approval.assert_not_called()

    def test_external_decision_is_fresh_on_every_request(self):
        approval = Mock(side_effect=[False, True, False])
        for permitted in [False, True, False]:
            with self.subTest(permitted=permitted):
                _, result = self.run_listing(self.target, on_file_approval=approval)
                self.assertEqual(result["status"], "success" if permitted else "error")
                if permitted:
                    self.assertEqual(json.loads(result["content"])["entries"], [{"name": "note.txt", "type": "file"}])
                else:
                    self.assertEqual(result["error_type"], "PermissionError")
        self.assertEqual(approval.call_count, 3)
        approval.assert_called_with("list", str(self.target))

    def test_missing_approval_or_disallowed_tool_prevents_scanning(self):
        for options in [{}, {"allowed_tools": set()}]:
            with self.subTest(options=options), patch("agent_core.tools.directories.os.scandir") as scan:
                _, result = self.run_listing(self.target, **options)
                self.assertEqual(result["error_type"], "PermissionError")
                scan.assert_not_called()

    def test_cancellation_during_approval_prevents_scanning(self):
        stop = Event()

        def approve_then_cancel(operation, path):
            stop.set()
            return True

        with patch("agent_core.tools.directories.os.scandir") as scan:
            answer, result = self.run_listing(self.target, on_file_approval=approve_then_cancel,
                                              should_cancel=stop.is_set)
            self.assertEqual(answer, "Task cancelled.")
            self.assertEqual(result["error_type"], "PermissionError")
            scan.assert_not_called()

    def test_cli_lists_only_after_approval(self):
        for decision in ["y", "n", EOFError()]:
            with self.subTest(decision=decision):
                output = StringIO()
                with chdir(self.root), patch("sys.argv", ["oceanus", "List directory", "--tools", "list_directory"]), patch(
                    "agent_core.loop.call_model", side_effect=[request(self.target), final_reply()]
                ), patch("builtins.input", side_effect=[decision]) as prompt, patch(
                    "agent_core.tools.directories.os.scandir", wraps=os.scandir
                ) as scan, redirect_stdout(output):
                    main()
                prompt.assert_called_once()
                self.assertIn(str(self.target), output.getvalue())
                self.assertIn("Operation: list", output.getvalue())
                self.assertIn("immediate", output.getvalue().lower())
                self.assertIn("contents", output.getvalue().lower())
                self.assertEqual(scan.call_count, 1 if decision == "y" else 0)
                expected = "success" if decision == "y" else "error"
                self.assertIn(f"Tool execution (list_directory): {expected}", output.getvalue())


class DirectoryTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_approval_denial_and_recovery(self):
        from agent_core.tui import OceanusApp
        from agent_core.file_approval_screen import FileApprovalScreen
        from agent_core.prompt_editor import PromptEditor
        from textual.widgets import Button, Static

        async def until(predicate):
            async with asyncio.timeout(10):
                while not predicate():
                    await asyncio.sleep(0.01)

        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            root = base / "workspace"
            target = base / "outside"
            root.mkdir()
            target.mkdir()
            (target / "note.txt").touch()
            with chdir(root), patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
                "agent_core.loop.call_model"
            ) as model, patch("agent_core.tools.directories.os.scandir", wraps=os.scandir) as scan:
                app = OceanusApp()
                async with app.run_test(size=(100, 35)) as pilot:
                    await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                    for key in ["escape", "y", "n", "y"]:
                        with self.subTest(key=key):
                            scan.reset_mock()
                            model.reset_mock()
                            model.side_effect = [request(target), final_reply()]
                            start = len(app.conversation_history)
                            app.query_one("#task-input", PromptEditor).text = "List the external directory."
                            await pilot.press("enter")
                            await until(lambda: isinstance(app.screen, FileApprovalScreen) or not app.busy)
                            self.assertIsInstance(app.screen, FileApprovalScreen)
                            self.assertEqual(app.screen.operation, "list")
                            self.assertEqual(app.screen.path, str(target))
                            self.assertIs(app.focused, app.screen.query_one("#deny", Button))
                            details = " ".join(str(widget.content) for widget in app.screen.query(Static))
                            self.assertIn("immediate", details.lower())
                            self.assertIn("contents", details.lower())
                            scan.assert_not_called()
                            await pilot.press(key)
                            await until(lambda: not app.busy)
                            results = [json.loads(m["content"]) for m in app.conversation_history[start:]
                                       if m["role"] == "tool"]
                            self.assertEqual(len(results), 1)
                            self.assertEqual(results[0]["status"], "success" if key == "y" else "error")
                            self.assertEqual(scan.call_count, 1 if key == "y" else 0)
                            self.assertEqual(model.call_count, 2)
                            self.assertEqual(len(app.screen_stack), 1)
                            self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)


if __name__ == "__main__":
    unittest.main()
