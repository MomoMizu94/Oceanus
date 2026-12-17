"""Sensitive approval through the real TUI worker with mocked model replies."""

import asyncio
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from agent_core.prompt_editor import PromptEditor
from textual.widgets import Button, Static

from agent_core.edit_approval_screen import EditApprovalScreen
from agent_core.sensitive_approval_screen import SensitiveApprovalScreen
from agent_core.tui import OceanusApp
from tests.check_tool_allowlist import final_reply, request


async def until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


class SensitiveTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_callback_rejects_cancellation_and_non_true_decisions(self):
        app = OceanusApp()
        args = ("read", "/example/.env", "Protected filename")
        app.cancel_event.set()
        with patch.object(app, "push_screen_wait", new_callable=AsyncMock) as show:
            self.assertFalse(await app.show_sensitive_approval(*args))
            show.assert_not_called()
        app.cancel_event.clear()

        for decision, expected in ((True, True), (False, False), (None, False), (1, False)):
            with self.subTest(decision=decision):
                with patch.object(app, "push_screen_wait", new_callable=AsyncMock,
                                  return_value=decision) as show:
                    self.assertIs(await app.show_sensitive_approval(*args), expected)
                    self.assertIsInstance(show.call_args.args[0], SensitiveApprovalScreen)

        async def cancel_during_dialog(screen):
            app.cancel_event.set()
            return True

        with patch.object(app, "push_screen_wait", side_effect=cancel_during_dialog):
            self.assertFalse(await app.show_sensitive_approval(*args))

    async def test_sensitive_edit_needs_read_diff_and_write_decisions(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            target = root / ".env"
            original = b"FAKE_VALUE=old\n"
            args = json.dumps({"path": ".env", "old_text": "old", "new_text": "new"})

            with chdir(root), patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
                "agent_core.loop.call_model"
            ) as model:
                app = OceanusApp()
                async with app.run_test(size=(100, 35)) as pilot:
                    await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                    for decisions, expected_status, expected_data in (
                        (("y", "y", "y"), "success", b"FAKE_VALUE=new\n"),
                        (("y", "y", "escape"), "error", original),
                        (("n",), "error", original),
                        (("y", "y", "n"), "error", original),
                    ):
                        with self.subTest(decisions=decisions):
                            target.write_bytes(original)
                            model.reset_mock()
                            model.side_effect = [request("edit_file", arguments=args), final_reply()]
                            start = len(app.conversation_history)
                            app.query_one("#task-input", PromptEditor).text = "Edit the test file."
                            await pilot.press("enter")
                            for screen_type, key in zip(
                                (SensitiveApprovalScreen, EditApprovalScreen, SensitiveApprovalScreen),
                                decisions,
                            ):
                                await until(lambda: isinstance(app.screen, screen_type) or not app.busy)
                                self.assertIsInstance(app.screen, screen_type)
                                if screen_type is SensitiveApprovalScreen:
                                    self.assertIs(app.focused, app.screen.query_one("#deny", Button))
                                    self.assertIn("model provider", str(
                                        app.screen.query_one("#sensitive-info", Static).content
                                    ))
                                self.assertEqual(target.read_bytes(), original)
                                await pilot.press(key)
                            await until(lambda: not app.busy)
                            result = json.loads(next(
                                m["content"] for m in app.conversation_history[start:] if m["role"] == "tool"
                            ))
                            self.assertEqual(result["status"], expected_status)
                            self.assertEqual(target.read_bytes(), expected_data)
                            self.assertEqual(model.call_count, 2)
                            self.assertEqual(len(app.screen_stack), 1)


if __name__ == "__main__":
    unittest.main()
