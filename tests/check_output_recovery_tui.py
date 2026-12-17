""" Check retry status, saving, and cancellation through the real TUI worker """

import asyncio
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from agent_core.memory.session import load_session_state
from agent_core.model_client import ModelOutputTruncatedError
from agent_core.output_recovery import RECOVERY_GUIDANCE
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_model_truncation import response, tool


async def wait_until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


class OutputRecoveryTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for patcher in (
            patch.object(Path, "home", return_value=self.root),
            patch("agent_core.tui.list_ollama_models", return_value=[]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def submit(self, app, pilot):
        await wait_until(lambda: not app.query_one(PromptEditor).disabled)
        editor = app.query_one(PromptEditor)
        editor.load_text("Explain the parser")
        editor.focus()
        await pilot.press("enter")

    async def test_status_recovered_answer_and_saved_history(self):
        app = OceanusApp()
        seen = []

        def model(messages, **kwargs):
            seen.append(deepcopy(messages))
            if len(seen) == 1:
                raise ModelOutputTruncatedError("Output limit")
            return response(content="A complete answer").choices[0].message

        with patch("agent_core.loop.call_model", side_effect=model), patch.object(
            app, "write_message", wraps=app.write_message,
        ) as display:
            async with app.run_test(size=(100, 35)) as pilot:
                await self.submit(app, pilot)
                await app.workers.wait_for_complete()
                await pilot.pause()
                self.assertFalse(app.busy)
                self.assertFalse(app.query_one(PromptEditor).disabled)
                messages = [call.args[0] for call in display.call_args_list]
                self.assertTrue(any("Retrying with guidance" in item for item in messages))
                self.assertIn("Output-limit recovery returned a complete response.", messages)
                self.assertIn("A complete answer", messages)
                self.assertIn(RECOVERY_GUIDANCE, seen[1][0]["content"])
                full, active, _ = load_session_state(app.session_path)
                self.assertEqual(full, active)
                self.assertNotIn(RECOVERY_GUIDANCE, str(full))
                self.assertEqual(full[-1]["content"], "A complete answer")

    async def test_cancel_during_retry_discards_reply_and_never_executes_tools(self):
        app = OceanusApp()
        started = Event()
        release = Event()
        calls = []

        def model(messages, **kwargs):
            calls.append(deepcopy(messages))
            if len(calls) == 1:
                raise ModelOutputTruncatedError("Output limit")
            started.set()
            if not release.wait(10):
                raise TimeoutError("The test did not release its model mock")
            return response("tool_calls", None, [tool()]).choices[0].message

        with patch("agent_core.loop.call_model", side_effect=model), patch("agent_core.loop.get_tool_function") as lookup:
            try:
                async with app.run_test(size=(100, 35)) as pilot:
                    await self.submit(app, pilot)
                    await wait_until(started.is_set)
                    await pilot.press("escape")
                    release.set()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    lookup.assert_not_called()
                    self.assertEqual(len(calls), 2)
                    self.assertFalse(app.busy)
                    self.assertEqual([item["role"] for item in app.conversation_history], ["system", "user"])
                    self.assertNotIn(RECOVERY_GUIDANCE, str(app.active_messages))
                    full, active, _ = load_session_state(app.session_path)
                    self.assertEqual(full, active)
            finally:
                release.set()


if __name__ == "__main__":
    unittest.main()
