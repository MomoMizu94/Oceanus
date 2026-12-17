"""Headless filename-search approval checks using real tools and mocked models."""
import asyncio
from contextlib import chdir
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from agent_core.prompt_editor import PromptEditor
from textual.widgets import Button, Static

from agent_core.file_approval_screen import FileApprovalScreen
from agent_core.filename_approval import describe_discovery
from agent_core.memory.session import save_session
from agent_core.tui import OceanusApp
from tests.check_tool_allowlist import final_reply, request


async def until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


def setUpModule():
    # Keep the user's installed skills out of these checks, so scan counts only include the tool's own scans
    patcher = patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class FilenameTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_decisions_resume_and_recovery(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            root = base / "workspace"
            target = base / "[bold]external"
            root.mkdir()
            (target / "nested").mkdir(parents=True)
            (target / "nested" / "example.py").touch()
            with chdir(root), patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
                "agent_core.loop.call_model"
            ) as model, patch("agent_core.tools.discovery.os.scandir", wraps=os.scandir) as scan:
                app = OceanusApp()
                async with app.run_test(size=(110, 42)) as pilot:
                    await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                    for action in ["y", "escape", "n", "approve", "deny", "enter"]:
                        with self.subTest(action=action):
                            scan.reset_mock()
                            model.reset_mock()
                            arguments = json.dumps({"path": str(target), "pattern": "*.py"})
                            model.side_effect = [request("find_files", arguments=arguments), final_reply()]
                            start = len(app.conversation_history)
                            app.query_one("#task-input", PromptEditor).text = "Find Python filenames."
                            await pilot.press("enter")
                            await until(lambda: isinstance(app.screen, FileApprovalScreen) or not app.busy)
                            self.assertIsInstance(app.screen, FileApprovalScreen)
                            self.assertEqual(app.screen.operation, "discovery")
                            self.assertIs(app.focused, app.screen.query_one("#deny", Button))
                            info = app.screen.query_one("#file-info", Static)
                            self.assertEqual(str(info.content), describe_discovery(str(target), "*.py"))
                            self.assertIn("[bold]external", app.export_screenshot())
                            scan.assert_not_called()

                            if action in ("approve", "deny"):
                                self.assertTrue(await pilot.click(f"#{action}"))
                            else:
                                await pilot.press(action)
                            await until(lambda: not app.busy)

                            messages = app.conversation_history[start:]
                            results = [json.loads(message["content"]) for message in messages
                                       if message["role"] == "tool"]
                            self.assertEqual(len(results), 1)
                            approved = action in ("y", "approve")
                            self.assertEqual(results[0]["status"], "success" if approved else "error")
                            if approved:
                                payload = json.loads(results[0]["content"])
                                self.assertEqual(payload["matches"], ["nested/example.py"])
                            else:
                                self.assertEqual(results[0]["error_type"], "PermissionError")
                            self.assertEqual(scan.call_count, 2 if approved else 0)
                            self.assertEqual(model.call_count, 2)
                            self.assertEqual(len(app.screen_stack), 1)
                            self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)

                            if action == "y":
                                session = base / "saved.json"
                                save_session(session, app.conversation_history, workspace=app.workspace)
                                app.restore_session(session)

    async def test_missing_pattern_is_rejected(self):
        with self.assertRaises(ValueError):
            FileApprovalScreen("discovery", "/tmp/example")

    async def test_cancellation_before_or_during_dialog_prevents_approval(self):
        app = OceanusApp()
        app.cancel_event.set()
        with patch.object(app, "push_screen_wait", new_callable=AsyncMock) as show:
            self.assertFalse(await app.show_discovery_approval("/tmp/example", "*.py"))
        show.assert_not_called()

        app.cancel_event.clear()

        async def approve_then_cancel(screen):
            app.cancel_event.set()
            return True

        with patch.object(app, "push_screen_wait", side_effect=approve_then_cancel):
            self.assertFalse(await app.show_discovery_approval("/tmp/example", "*.py"))


if __name__ == "__main__":
    unittest.main()
