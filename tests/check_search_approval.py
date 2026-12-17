"""Search approval through the loop, CLI, and TUI. No live model calls."""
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

from agent_core.loop import run_agent
from agent_core.cli import main
from agent_core.memory.session import load_session, save_session
from agent_core.tools.registry import get_tool_schemas

QUERY = "[bold]needle[/bold]"


def request(path, **extra):
    function = {"name": "search_files", "arguments": json.dumps({
        "path": str(path), "query": QUERY, "pattern": "*.txt", **extra,
    })}
    reply = Mock(content=None, tool_calls=[SimpleNamespace(id="search", function=SimpleNamespace(**function))])
    reply.model_dump.return_value = {"role": "assistant", "tool_calls": [
        {"id": "search", "type": "function", "function": function},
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


class SearchApprovalTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.target = self.base / "external"
        self.root.mkdir()
        self.target.mkdir()
        (self.target / "note.txt").write_text(QUERY, encoding="utf-8")
        (self.target / "nested").mkdir()
        (self.target / "nested" / "deep.txt").write_text("First line\n" + QUERY, encoding="utf-8")

    def run_search(self, path=None, extra=None, **options):
        history = options.pop("conversation_history", [])
        status = Mock()
        raw = Mock()
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=[
            request(path or self.target, **(extra or {})), final_reply(),
        ]) as model:
            answer = run_agent("Search files.", conversation_history=history,
                               on_tool_status=status, on_tool_result=raw, **options)
        result = json.loads([m for m in history if m["role"] == "tool"][-1]["content"])
        status.assert_called_once_with("search_files", result["status"])
        raw.assert_called_once()
        return answer, result, history, model.call_count

    def test_schema_and_internal_search(self):
        schema = get_tool_schemas({"search_files"})[0]["function"]
        self.assertEqual(schema["name"], "search_files")
        self.assertTrue(schema["strict"])
        parameters = schema["parameters"]
        self.assertEqual(set(parameters["properties"]), {"path", "query", "pattern"})
        self.assertEqual(set(parameters["required"]), {"path", "query", "pattern"})
        self.assertFalse(parameters["additionalProperties"])
        approval = Mock()
        result = self.run_search(self.root, allowed_tools={"search_files"}, on_search_approval=approval)[1]
        self.assertEqual(result["status"], "success")
        self.assertEqual(json.loads(result["content"])["matches"], [])
        approval.assert_not_called()

    def test_approval_receives_exact_scope_and_returns_real_matches(self):
        approval = Mock(return_value=True)
        file_approval = Mock()
        result = self.run_search(on_search_approval=approval, on_file_approval=file_approval)[1]
        approval.assert_called_once_with(str(self.target), QUERY, "*.txt")
        file_approval.assert_not_called()
        self.assertEqual(result["status"], "success")
        matches = json.loads(result["content"])["matches"]
        self.assertEqual({(match["path"], match["line"], match["text"]) for match in matches}, {
            (str(self.target / "note.txt"), 1, QUERY),
            (str(self.target / "nested" / "deep.txt"), 2, QUERY),
        })

    def test_denied_missing_and_disallowed_search_never_scans(self):
        for options in [{}, {"on_search_approval": Mock(return_value=False)},
                        {"on_search_approval": Mock(return_value="yes")},
                        {"allowed_tools": set(), "on_search_approval": Mock(return_value=True)}]:
            with self.subTest(options=options), patch("agent_core.tools.search.os.scandir") as scan:
                result = self.run_search(**options)[1]
                self.assertEqual(result["error_type"], "PermissionError")
                scan.assert_not_called()
                if options.get("allowed_tools") == set():
                    options["on_search_approval"].assert_not_called()

    def test_cancellation_after_dialog_approval_prevents_search(self):
        stopped = Event()
        def approve(path, query, pattern):
            stopped.set()
            return True
        with patch("agent_core.tools.search.os.scandir") as scan:
            answer, result, _, calls = self.run_search(on_search_approval=approve, should_cancel=stopped.is_set)
            self.assertEqual(answer, "Task cancelled.")
            self.assertEqual(result["error_type"], "PermissionError")
            self.assertEqual(calls, 1)
            scan.assert_not_called()

    def test_model_cannot_override_runtime_arguments(self):
        for extra in [{"workspace_root": str(self.base)}, {"on_search_approval": True}]:
            with self.subTest(extra=extra), patch("agent_core.tools.search.os.scandir") as scan:
                result = self.run_search(extra=extra, on_search_approval=Mock(return_value=True))[1]
                self.assertEqual(result["error_type"], "TypeError")
                scan.assert_not_called()

    def test_saved_approval_does_not_authorize_next_search(self):
        _, _, history, _ = self.run_search(on_search_approval=Mock(return_value=True))
        session = self.base / "session.json"
        save_session(session, history)
        for decision in [False, True]:
            approval = Mock(return_value=decision)
            result = self.run_search(conversation_history=load_session(session), on_search_approval=approval)[1]
            approval.assert_called_once_with(str(self.target), QUERY, "*.txt")
            self.assertEqual(result["status"], "success" if decision else "error")

    def test_cli_selection_scope_and_fresh_approval_after_resume(self):
        session = self.base / "cli-session.json"
        for index, decision in enumerate(["y", "n", EOFError(), "y"]):
            output = StringIO()
            arguments = ["oceanus", "Search files.", "--tools", "search_files", "--save", str(session)]
            if index:
                arguments.extend(["--resume", str(session)])
            with chdir(self.root), patch("sys.argv", arguments), patch(
                "agent_core.loop.call_model", side_effect=[request(self.target), final_reply()]
            ), patch("builtins.input", side_effect=[decision]) as prompt, redirect_stdout(output):
                main()
            prompt.assert_called_once()
            self.assertIn(str(self.target), output.getvalue())
            self.assertIn(repr(QUERY), output.getvalue())
            self.assertIn("*.txt", output.getvalue())
            self.assertIn("recursive", output.getvalue().lower())
            self.assertIn("1048576", output.getvalue())
            result = json.loads([m for m in load_session(session) if m["role"] == "tool"][-1]["content"])
            self.assertEqual(result["status"], "success" if decision == "y" else "error")

    def test_description_escapes_control_characters_and_uses_search_limits(self):
        from agent_core.search_approval import describe_search
        from agent_core.tools.search import MAX_ENTRIES, MAX_FILE_BYTES, MAX_MATCHES, MAX_LINE_CHARS, MAX_DEPTH, MAX_SKIPPED
        text = describe_search("/tmp/a\nb", "\x1b[31m", "*.txt")
        self.assertIn(repr("/tmp/a\nb"), text)
        self.assertIn(repr("\x1b[31m"), text)
        self.assertNotIn("\x1b", text)
        for limit in [MAX_ENTRIES, MAX_FILE_BYTES, MAX_MATCHES, MAX_LINE_CHARS, MAX_DEPTH, MAX_SKIPPED]:
            self.assertIn(str(limit), text)
        for phrase in ["recursive", "protected", ".gitignore", "model", "session"]:
            self.assertIn(phrase, text.lower())


class SearchApprovalTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_search_decisions_resume_and_recovery(self):
        from agent_core.tui import OceanusApp
        from agent_core.file_approval_screen import FileApprovalScreen
        from agent_core.prompt_editor import PromptEditor
        from textual.widgets import Button, Static
        from agent_core.search_approval import describe_search
        import os

        async def until(predicate):
            async with asyncio.timeout(10):
                while not predicate():
                    await asyncio.sleep(0.01)

        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            root, target = base / "workspace", base / "external"
            root.mkdir()
            target.mkdir()
            (target / "note.txt").write_text(QUERY, encoding="utf-8")
            (target / "nested").mkdir()
            (target / "nested" / "deep.txt").write_text("First line\n" + QUERY, encoding="utf-8")
            with chdir(root), patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
                "agent_core.loop.call_model"
            ) as model, patch("agent_core.tools.search.os.scandir", wraps=os.scandir) as scan:
                app = OceanusApp()
                async with app.run_test(size=(100, 40)) as pilot:
                    await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                    for index, key in enumerate(["y", "escape", "n", "y"]):
                        with self.subTest(key=key):
                            scan.reset_mock()
                            model.reset_mock()
                            model.side_effect = [request(target), final_reply()]
                            start = len(app.conversation_history)
                            app.query_one("#task-input", PromptEditor).text = "Search files."
                            await pilot.press("enter")
                            await until(lambda: isinstance(app.screen, FileApprovalScreen) or not app.busy)
                            self.assertIsInstance(app.screen, FileApprovalScreen)
                            self.assertEqual(app.screen.operation, "search")
                            self.assertIs(app.focused, app.screen.query_one("#deny", Button))
                            info = app.screen.query_one("#file-info", Static)
                            self.assertEqual(str(info.content), describe_search(str(target), QUERY, "*.txt"))
                            self.assertIn(QUERY, app.export_screenshot())
                            scan.assert_not_called()
                            await pilot.press(key)
                            await until(lambda: not app.busy)
                            result = json.loads(next(m["content"] for m in app.conversation_history[start:] if m["role"] == "tool"))
                            self.assertEqual(result["status"], "success" if key == "y" else "error")
                            if key == "y":
                                payload = json.loads(result["content"])
                                self.assertEqual({(match["path"], match["line"]) for match in payload["matches"]}, {
                                    (str(target / "note.txt"), 1), (str(target / "nested" / "deep.txt"), 2),
                                })
                            self.assertEqual(scan.call_count, 2 if key == "y" else 0)
                            self.assertEqual(model.call_count, 2)
                            self.assertEqual(len(app.screen_stack), 1)
                            if index == 0:
                                session = base / "saved.json"
                                save_session(session, app.conversation_history, workspace=app.workspace)
                                app.restore_session(session)

    async def test_search_dialog_rejects_missing_scope_and_checks_cancellation(self):
        from agent_core.file_approval_screen import FileApprovalScreen
        from agent_core.tui import OceanusApp
        from unittest.mock import AsyncMock
        for options in [{}, {"query": "needle"}, {"pattern": "*.py"}]:
            with self.assertRaises(ValueError):
                FileApprovalScreen("search", "/tmp/example", **options)
        app = OceanusApp()
        app.cancel_event.set()
        with patch.object(app, "push_screen_wait", new_callable=AsyncMock) as show:
            self.assertFalse(await app.show_search_approval("/tmp/example", QUERY, "*.txt"))
            show.assert_not_called()
        app.cancel_event.clear()
        async def approve_then_cancel(*args):
            app.cancel_event.set()
            return True
        with patch.object(app, "push_screen_wait", side_effect=approve_then_cancel):
            self.assertFalse(await app.show_search_approval("/tmp/example", QUERY, "*.txt"))


if __name__ == "__main__":
    unittest.main()
