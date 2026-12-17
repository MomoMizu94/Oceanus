"""Headless page approval checks with mocked models and workers"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import ANY, AsyncMock, patch

from textual.app import App
from agent_core.prompt_editor import PromptEditor
from textual.widgets import Button, Select, Static

from agent_core.memory.session import save_session
from agent_core.tui import OceanusApp
from agent_core.fetch_approval import describe_page_fetch
from agent_core.fetch_approval_screen import FetchApprovalScreen
from tests.check_tool_allowlist import request, final_reply


URL = 'https://example.org/[bold]Python[/bold]'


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
    def __init__(self, url):
        super().__init__()
        self.page_url = url
        self.decisions = []

    def on_mount(self):
        self.push_screen(FetchApprovalScreen(self.page_url), self.decisions.append)


class FetchDialogTests(unittest.IsolatedAsyncioTestCase):
    async def test_keyboard_and_buttons_with_default_denial_and_literal_text(self):
        choices = [(key, None) for key in ("y", "Y", "n", "N", "escape", "enter")]
        choices += [(None, "approve"), (None, "deny")]
        for key, button in choices:
            with self.subTest(key=key, button=button):
                app = DialogApp(URL)
                async with app.run_test(size=(100, 35)) as pilot:
                    await pilot.pause()
                    screen = app.screen
                    self.assertIsInstance(screen, FetchApprovalScreen)
                    self.assertIs(app.focused, screen.query_one("#deny", Button))
                    self.assertEqual(str(screen.query_one("#fetch-info", Static).content),
                                     describe_page_fetch(URL))
                    self.assertIn("[bold]Python[/bold]", app.export_screenshot())
                    if button:
                        self.assertTrue(await pilot.click(f"#{button}"))
                    else:
                        await pilot.press(key)
                    await pilot.pause()
                    self.assertEqual(app.decisions, [button == "approve" or key in ("y", "Y")])
                    self.assertEqual(len(app.screen_stack), 1)

    async def test_long_url_keeps_details_and_buttons_accessible(self):
        url = "https://example.org/" + "word/" * 400
        app = DialogApp(url)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            info = app.screen.query_one("#fetch-info", Static)
            self.assertEqual(str(info.content), describe_page_fetch(url))
            details = app.screen.query_one("#fetch-details")
            self.assertGreater(details.max_scroll_y, 0)
            self.assertTrue(await pilot.click("#deny"))
            await pilot.pause()
            self.assertEqual(app.decisions, [False])

    async def test_invalid_url_rejected_before_mount(self):
        for url in (None, "", "a\nb", "x" * 2049):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    FetchApprovalScreen(url)


class FetchTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_escape_stops_running_worker_and_next_task_can_run(self):
        real_popen = subprocess.Popen
        processes = []

        def launch(arguments, **options):
            # Exercise the real controller with a local worker that waits
            code = "import sys, time; sys.stdin.buffer.read(); time.sleep(30)"
            process = real_popen([sys.executable, "-I", "-c", code], **options)
            processes.append(process)
            return process

        with (
            TemporaryDirectory() as temporary,
            patch("agent_core.tui.list_ollama_models", return_value=[]),
            patch("agent_core.tui.build_system_prompt", return_value="Test instructions."),
            patch("agent_core.loop.call_model") as model,
            patch("agent_core.fetch_runtime.subprocess.Popen", side_effect=launch),
        ):
            model.side_effect = [request("fetch_page", arguments=json.dumps({"url": URL})), final_reply()]
            app = OceanusApp()
            app.session_path = Path(temporary) / "checkpoint.json"
            try:
                async with app.run_test(size=(100, 40)) as pilot:
                    await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                    app.query_one("#task-input", PromptEditor).text = "Read the page."
                    await pilot.press("enter")
                    await until(lambda: isinstance(app.screen, FetchApprovalScreen) or not app.busy)
                    self.assertIsInstance(app.screen, FetchApprovalScreen)
                    self.assertEqual(processes, [])
                    await pilot.press("y")
                    await until(lambda: bool(processes))
                    self.assertTrue(app.busy)
                    await pilot.press("escape")
                    await until(lambda: not app.busy)
                    self.assertIsNotNone(processes[0].poll())
                    self.assertTrue(processes[0].stdin.closed)
                    self.assertTrue(processes[0].stdout.closed)
                    result = json.loads(next(m["content"] for m in app.conversation_history if m["role"] == "tool"))
                    self.assertEqual(result["error_type"], "InterruptedError")
                    model.assert_called_once()
                    self.assertEqual(len(app.screen_stack), 1)

                    model.reset_mock()
                    model.side_effect = [final_reply()]
                    app.query_one("#task-input", PromptEditor).text = "Reply without tools."
                    await pilot.press("enter")
                    await until(lambda: not app.busy)
                    model.assert_called_once()
                    self.assertEqual(app.conversation_history[-1]["content"], "Done.")
                    # Let the task thread finish before shutting down the test app
                    await app.workers.wait_for_complete()
                    await pilot.pause()
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=2)

    async def test_approval_denial_resume_failure_and_recovery(self):
        with (
            TemporaryDirectory() as temporary,
            patch("agent_core.tui.list_ollama_models", return_value=[]),
            patch("agent_core.tui.build_system_prompt", return_value="Test instructions."),
            patch("agent_core.loop.call_model") as model,
            patch("agent_core.fetch_runtime._collect_fetch_reply") as transport,
        ):
            app = OceanusApp()
            app.session_path = Path(temporary) / "checkpoint.json"
            async with app.run_test(size=(100, 40)) as pilot:
                await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                choices = [("y", None), ("escape", None), ("n", None),
                           ("y", TimeoutError("Page request timed out.")), ("y", None)]
                for index, (key, error) in enumerate(choices):
                    with self.subTest(key=key, error=error):
                        model.reset_mock()
                        model.side_effect = [request("fetch_page", arguments=json.dumps({"url": URL})),
                                             final_reply()]
                        transport.reset_mock()
                        transport.side_effect = error
                        transport.return_value = json.dumps({"status": "success", "result": {"url": URL, "content_type": "text/plain", "content": "Page text", "truncated": False}}).encode("ascii")
                        start = len(app.conversation_history)
                        app.query_one("#task-input", PromptEditor).text = "Read the documentation page."
                        await pilot.press("enter")
                        await until(lambda: isinstance(app.screen, FetchApprovalScreen) or not app.busy)
                        self.assertIsInstance(app.screen, FetchApprovalScreen)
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
                            transport.assert_called_once_with(URL, should_cancel=ANY)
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
            self.assertFalse(await app.show_fetch_approval(URL))
            show.assert_not_called()
        app.cancel_event.clear()

        async def approve_then_cancel(screen):
            app.cancel_event.set()
            return True

        with patch.object(app, "push_screen_wait", side_effect=approve_then_cancel):
            self.assertFalse(await app.show_fetch_approval(URL))


if __name__ == "__main__":
    unittest.main()
