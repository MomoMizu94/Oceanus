"""Check application shortcuts while the multiline editor has focus"""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.command import CommandPalette

from agent_core.memory.session import save_session
from agent_core.prompt_editor import PromptEditor
from agent_core.session_picker import SessionPicker
from agent_core.tui import OceanusApp


class PromptControlTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        discovery = patch("agent_core.tui.list_ollama_models", return_value=[])
        discovery.start()
        self.addCleanup(discovery.stop)

    async def ready(self, app, pilot):
        async with asyncio.timeout(5):
            while app.query_one(PromptEditor).disabled:
                await asyncio.sleep(0.01)
        await pilot.pause()

    async def test_retired_shortcuts_leave_composer_and_checkpoint_alone(self):
        app = OceanusApp()
        app.session_path = self.root / "session.json"
        app.conversation_history = [{"role": "user", "content": "Previous task"}]
        async with app.run_test() as pilot:
            editor = app.query_one(PromptEditor)
            await self.ready(app, pilot)
            editor.load_text("Draft")
            await pilot.press("ctrl+s", "ctrl+o", "ctrl+p", "ctrl+q")
            self.assertTrue(app.is_running)
            self.assertIs(app.focused, editor)
            self.assertEqual(editor.text, "Draft")
            self.assertFalse(app.session_path.exists())
            for retired in ("save", "quit", "palette"):
                self.assertNotIn(retired, app.command_descriptions())
            editor.load_text("/save")
            await pilot.press("enter")
            self.assertEqual(editor.text, "/save")
            self.assertFalse(app.session_path.exists())

    async def test_ctrl_x_cuts_the_last_line_while_a_task_is_running(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app, pilot)
            editor = app.query_one(PromptEditor)
            editor.load_text("Draft")
            app.busy = True
            await pilot.press("ctrl+x")
            self.assertEqual(editor.text, "")
            self.assertEqual(app.clipboard, "Draft")
            await pilot.press("ctrl+x")
            self.assertFalse(app.cancel_event.is_set())
            app.busy = False

    async def test_theme_and_keys_remain_available_from_the_prompt(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app, pilot)
            await pilot.press("slash", "t", "h", "e", "m", "e", "enter")
            self.assertIsInstance(app.screen, CommandPalette)
            await pilot.press("escape")
            await pilot.press("slash", "k", "e", "y", "s", "enter")
            self.assertTrue(app.screen.query("HelpPanel"))

    async def test_session_picker_escape_and_enter_restore_editor_focus_without_sending(self):
        path = self.root / "saved.json"
        history = [
            {"role": "user", "content": "First line\n\n  Last line\n"},
            {"role": "assistant", "content": "Saved reply"},
        ]
        save_session(path, history, workspace=Path.cwd())
        app = OceanusApp()
        app.session_path = self.root / "new.json"
        with patch("agent_core.tui.run_agent") as agent:
            async with app.run_test(size=(90, 30)) as pilot:
                await self.ready(app, pilot)
                editor = app.query_one(PromptEditor)
                await pilot.press(*"/continue", "enter")
                await pilot.pause()
                self.assertIsInstance(app.screen, SessionPicker)
                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(app.conversation_history, [])
                self.assertEqual(editor.text, "")
                self.assertIs(app.focused, editor)

                await pilot.press(*"/continue", "enter")
                await pilot.pause()
                self.assertIsInstance(app.screen, SessionPicker)
                # The list reads the saved conversations after it opens
                await app.screen.workers.wait_for_complete()
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                self.assertEqual(len(app.screen_stack), 1)
                self.assertEqual(app.conversation_history, history)
                self.assertEqual(app.session_path, path)
                self.assertEqual(editor.text, "")
                self.assertFalse(editor.disabled)
                self.assertIs(app.focused, editor)
                self.assertFalse(app.busy)
                agent.assert_not_called()


if __name__ == "__main__":
    unittest.main()
