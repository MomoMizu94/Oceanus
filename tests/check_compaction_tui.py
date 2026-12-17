""" Check compaction through the TUI worker, display, and session controls """

import asyncio
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.memory.session import load_session_state, save_session
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_compaction_integration import MODEL, history_fixture
from tests.check_model_truncation import response


async def wait_until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


class CompactionTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.previous_directory = Path.cwd()
        self.addCleanup(os.chdir, self.previous_directory)
        for patcher in (
            patch.object(Path, "home", return_value=self.root),
            patch("agent_core.tui.list_ollama_models", return_value=[]),
            patch("agent_core.reasoning_selector.ollama_reasoning_modes", return_value=[False, "low", "medium"]),
            patch("agent_core.tui.build_system_prompt", return_value="Current instructions"),
            # Keep HOME, so model profiles come from the test's own home folder
            patch.dict(os.environ, {"HOME": os.environ["HOME"]}, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.seen = []

    def model(self, messages, **kwargs):
        self.seen.append(deepcopy(messages))
        return response().choices[0].message

    async def submit(self, app, pilot):
        editor = app.query_one(PromptEditor)
        editor.load_text("Continue the parser repair")
        editor.focus()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        self.assertFalse(app.busy)
        self.assertFalse(editor.disabled)

    async def test_display_full_history_save_compacted_context_and_resume(self):
        path = self.root / "session.json"
        original = history_fixture()
        save_session(path, original, workspace=self.previous_directory)
        app = OceanusApp()
        with patch("agent_core.loop.call_model", side_effect=self.model), patch(
            "agent_core.compaction_runtime.generate_compaction_summary", return_value="Parser bug found. Preserve tests.",
        ) as summary, patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=[80000, 100]), patch.object(
            app, "write_message", wraps=app.write_message,
        ) as display:
            async with app.run_test(size=(100, 35)) as pilot:
                await wait_until(lambda: not app.query_one(PromptEditor).disabled)
                app.restore_session(path)
                app.model = MODEL
                await pilot.pause()
                await self.submit(app, pilot)
                self.assertGreater(len(app.conversation_history), len(app.active_messages))
                self.assertEqual(app.conversation_history[1:-2], original[1:])
                texts = [call.args[0] for call in display.call_args_list]
                self.assertIn(original[2]["content"], texts)
                self.assertTrue(any(text.startswith("Compacting conversation:") for text in texts))
                self.assertTrue(any(text.startswith("Conversation compacted:") for text in texts))
                expected = deepcopy(app.active_messages)
                await self.submit(app, pilot)
                self.assertEqual(self.seen[-1][:-1], expected)
                full, active, workspace = load_session_state(path)
                self.assertEqual(full, app.conversation_history)
                self.assertEqual(active, app.active_messages)
                self.assertEqual(workspace, self.previous_directory)
                summary.assert_called_once()

        resumed = OceanusApp()
        with patch("agent_core.loop.call_model", side_effect=self.model):
            async with resumed.run_test(size=(100, 35)) as pilot:
                await wait_until(lambda: not resumed.query_one(PromptEditor).disabled)
                resumed.restore_session(path)
                await pilot.pause()
                self.assertEqual(resumed.active_messages, active)
                self.assertEqual(resumed.conversation_history, full)
                await self.submit(resumed, pilot)
                self.assertEqual(self.seen[-1][:-1], active)

    async def test_summary_failure_preserves_views_and_can_be_saved(self):
        app = OceanusApp()
        original = history_fixture()
        with patch("agent_core.loop.call_model") as model, patch(
            "agent_core.compaction_runtime.generate_compaction_summary", side_effect=TimeoutError("Timed out"),
        ), patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000):
            async with app.run_test(size=(100, 35)) as pilot:
                await wait_until(lambda: not app.query_one(PromptEditor).disabled)
                app.conversation_history = deepcopy(original)
                app.model = MODEL
                await self.submit(app, pilot)
                model.assert_not_called()
                self.assertEqual(app.conversation_history, app.active_messages)
                self.assertEqual(app.conversation_history[1:-1], original[1:])
                full, active, _ = load_session_state(app.session_path)
                self.assertEqual(full, active)
                self.assertEqual(full, app.conversation_history)


if __name__ == "__main__":
    unittest.main()
