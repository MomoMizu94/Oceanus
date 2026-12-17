"""Headless web approval checks. Models and search requests are mocked."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from textual.app import App
from agent_core.prompt_editor import PromptEditor
from textual.widgets import Button, Select, Static

from agent_core.memory.session import save_session
from agent_core.tui import OceanusApp
from agent_core.web_approval import describe_web_search
from agent_core.web_approval_screen import WebApprovalScreen
from tests.check_tool_allowlist import request, final_reply


QUERY = '[bold]Python[/bold] documentation'


async def until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


def setUpModule():
    # These checks cover approval dialogs for tools that skills normally switch on,
    # so start the TUI with every tool available, as before skills existed
    from agent_core.tools.registry import TOOL_REGISTRY
    patcher = patch("agent_core.tui.CORE_TOOLS", frozenset(TOOL_REGISTRY))
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class DialogApp(App):
    def __init__(self, query):
        super().__init__()
        self.search_query = query
        self.decisions = []

    def on_mount(self):
        self.push_screen(WebApprovalScreen(self.search_query), self.decisions.append)


class WebDialogTests(unittest.IsolatedAsyncioTestCase):
    async def test_keyboard_and_buttons_with_default_denial_and_literal_text(self):
        choices = [(key, None) for key in ("y", "Y", "n", "N", "escape", "enter")]
        choices += [(None, "approve"), (None, "deny")]
        for key, button in choices:
            with self.subTest(key=key, button=button):
                app = DialogApp(QUERY)
                async with app.run_test(size=(100, 35)) as pilot:
                    await pilot.pause()
                    screen = app.screen
                    self.assertIsInstance(screen, WebApprovalScreen)
                    self.assertIs(app.focused, screen.query_one("#deny", Button))
                    self.assertEqual(str(screen.query_one("#web-info", Static).content),
                                     describe_web_search(QUERY))
                    self.assertIn("[bold]Python[/bold]", app.export_screenshot())
                    if button:
                        self.assertTrue(await pilot.click(f"#{button}"))
                    else:
                        await pilot.press(key)
                    await pilot.pause()
                    self.assertEqual(app.decisions, [button == "approve" or key in ("y", "Y")])
                    self.assertEqual(len(app.screen_stack), 1)

    async def test_long_query_keeps_details_and_buttons_accessible(self):
        query = "word " * 200
        app = DialogApp(query)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            info = app.screen.query_one("#web-info", Static)
            self.assertEqual(str(info.content), describe_web_search(query))
            details = app.screen.query_one("#web-details")
            self.assertGreater(details.max_scroll_y, 0)
            self.assertTrue(await pilot.click("#deny"))
            await pilot.pause()
            self.assertEqual(app.decisions, [False])

    async def test_invalid_query_rejected_before_mount(self):
        for query in (None, "", "a\nb", "x" * 1001):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    WebApprovalScreen(query)


class WebTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_approval_denial_resume_failure_and_recovery(self):
        with (
            TemporaryDirectory() as temporary,
            patch("agent_core.tui.list_ollama_models", return_value=[]),
            patch("agent_core.tui.build_system_prompt", return_value="Test instructions."),
            patch("agent_core.loop.call_model") as model,
            patch("agent_core.tools.web._request_tavily_search") as transport,
        ):
            app = OceanusApp()
            app.session_path = Path(temporary) / "checkpoint.json"
            async with app.run_test(size=(100, 40)) as pilot:
                await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                choices = [("y", None), ("escape", None), ("n", None),
                           ("y", TimeoutError("Tavily request timed out.")), ("y", None)]
                for index, (key, error) in enumerate(choices):
                    with self.subTest(key=key, error=error):
                        model.reset_mock()
                        model.side_effect = [request("web_search", arguments=json.dumps({"query": QUERY})),
                                             final_reply()]
                        transport.reset_mock()
                        transport.side_effect = error
                        transport.return_value = {"results": [], "truncated": False}
                        start = len(app.conversation_history)
                        app.query_one("#task-input", PromptEditor).text = "Search the documentation."
                        await pilot.press("enter")
                        await until(lambda: isinstance(app.screen, WebApprovalScreen) or not app.busy)
                        self.assertIsInstance(app.screen, WebApprovalScreen)
                        self.assertIs(app.focused, app.screen.query_one("#deny", Button))
                        transport.assert_not_called()
                        await pilot.press(key)
                        await until(lambda: not app.busy)
                        messages = [m for m in app.conversation_history[start:] if m["role"] == "tool"]
                        self.assertEqual(len(messages), 1)
                        self.assertEqual(messages[0]["tool_call_id"], "call_0")
                        result = json.loads(messages[0]["content"])
                        self.assertEqual(result["status"], "success" if key == "y" and error is None else "error")
                        if key == "y":
                            transport.assert_called_once_with(QUERY)
                        else:
                            transport.assert_not_called()
                        self.assertEqual(model.call_count, 2)
                        self.assertEqual(len(app.screen_stack), 1)
                        self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)
                        self.assertFalse(app.query_one("#model-select", Select).disabled)
                        if index == 0:
                            saved = Path(temporary) / "session.json"
                            save_session(saved, app.conversation_history, workspace=app.workspace)
                            app.restore_session(saved)

    async def test_ui_checks_cancellation_before_and_after_waiting(self):
        app = OceanusApp()
        app.cancel_event.set()
        with patch.object(app, "push_screen_wait", new_callable=AsyncMock) as show:
            self.assertFalse(await app.show_web_approval(QUERY))
            show.assert_not_called()
        app.cancel_event.clear()

        async def approve_then_cancel(screen):
            app.cancel_event.set()
            return True

        with patch.object(app, "push_screen_wait", side_effect=approve_then_cancel):
            self.assertFalse(await app.show_web_approval(QUERY))


if __name__ == "__main__":
    unittest.main()
