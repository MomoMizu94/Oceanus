"""Check multiline submission through the TUI with a mocked agent"""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.events import Paste
from textual.widgets import Select

from agent_core.conversation_message import ConversationMessage
from agent_core.memory.session import load_session
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_model_truncation import response


class PromptSubmissionTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_paste_waits_for_enter_then_sends_and_saves_exact_text(self):
        text = "  First instruction\n\n    Indented ä\nLast instruction  \n"
        app = OceanusApp()
        app.session_path = self.root / "session.json"
        with patch("agent_core.loop.call_model", return_value=response().choices[0].message) as agent:
            async with app.run_test(size=(90, 30)) as pilot:
                await self.ready(app, pilot)
                editor = app.query_one(PromptEditor)
                app.post_message(Paste(text))
                await pilot.pause()
                agent.assert_not_called()
                self.assertEqual(editor.text, text)
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                await pilot.pause()
                agent.assert_called_once()
                prompt = app.query_one("ConversationMessage.user", ConversationMessage)
                self.assertEqual(prompt.text, text)
                self.assertEqual(editor.text, "")
                self.assertFalse(editor.disabled)
                self.assertFalse(app.query_one("#model-select", Select).disabled)
                self.assertIs(app.focused, editor)
                await pilot.press("ctrl+z")
                self.assertEqual(editor.text, "")
                self.assertEqual(load_session(app.session_path)[-2], {"role": "user", "content": text})

    async def test_shift_enter_blank_and_busy_prompts_do_not_start_parallel_tasks(self):
        app = OceanusApp()
        with patch("agent_core.tui.run_agent") as agent:
            async with app.run_test() as pilot:
                await self.ready(app, pilot)
                editor = app.query_one(PromptEditor)
                editor.load_text(" \t")
                await pilot.press("enter")
                self.assertEqual(editor.text, " \t")
                editor.load_text("First")
                editor.move_cursor((0, 5))
                await pilot.press("shift+enter", "S")
                self.assertEqual(editor.text, "First\nS")
                agent.assert_not_called()
                app.busy = True
                await pilot.press("enter")
                self.assertEqual(editor.text, "")
                self.assertEqual(app.pending_messages, [{"role": "user", "content": "First\nS"}])
                app.busy = False
                editor.disabled = True
                app.post_message(PromptEditor.Submitted("Queued submission"))
                await pilot.pause()
                agent.assert_not_called()
                self.assertEqual(len(app.query(ConversationMessage)), 0)


if __name__ == "__main__":
    unittest.main()
