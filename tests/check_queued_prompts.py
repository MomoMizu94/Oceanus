"""Exercise prompt handoffs with a blocked tool or model call and real session saves."""
import asyncio
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from textual.widgets import Static

from agent_core.loop import run_agent
from agent_core.memory.session import load_session_state
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from agent_core.turn_budget import ANSWER_THEN_CONTINUE_NOTE, RUNTIME_NOTE_PREFIX
from tests.check_model_truncation import response, tool
from tests.check_runtime_notes import runtime_guidance


async def wait_until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


class QueuedPromptTests(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, *, tool_batch=False, cancel=False, fail=False):
        started = Event()
        release = Event()
        requests = []
        finished_tools = []

        def read_file(path, **options):
            if not finished_tools:
                started.set()
                self.assertTrue(release.wait(8))
            finished_tools.append(path)
            return path

        def model(messages, **options):
            requests.append(deepcopy(messages))
            if len(requests) == 1:
                if tool_batch:
                    calls = [tool("read_file", '{"path":"one"}', "a"), tool("read_file", '{"path":"two"}', "b")]
                    return response(content=None, calls=calls).choices[0].message
                started.set()
                self.assertTrue(release.wait(8))
                if fail:
                    raise RuntimeError("Provider failed")
            return response(content="Done").choices[0].message

        with TemporaryDirectory() as temporary, patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
            "agent_core.loop.call_model", side_effect=model
        ), patch("agent_core.loop.get_tool_function", return_value=read_file):
            app = OceanusApp()
            app.session_path = Path(temporary) / "session.json"
            async with app.run_test(size=(90, 35)) as pilot:
                editor = app.query_one(PromptEditor)
                await wait_until(lambda: not editor.disabled)
                editor.load_text("Initial request")
                await pilot.press("enter")
                try:
                    await wait_until(started.is_set)
                    editor.load_text("First follow-up")
                    await pilot.press("enter")
                    app.post_message(PromptEditor.Submitted("Second [Image 1]", [{"label": "[Image 1]"}]))
                    await wait_until(lambda: len(app.pending_messages) == 2)
                    self.assertEqual(len(requests), 1)
                    self.assertTrue(app.query_one("#pending-prompts").display)
                    queue = app.query_one("#pending-text", Static)
                    self.assertEqual(queue.content, "First follow-up\nSecond [Image 1]")
                    editor.load_text("Unsent draft")
                    if cancel:
                        app.action_cancel_task()
                finally:
                    release.set()
                await wait_until(lambda: not app.busy)
                self.assertEqual(editor.text, "Unsent draft")
                self.assertFalse(app.query_one("#pending-prompts").display)
                history, active, _ = load_session_state(app.session_path)
                users = [m for m in history if m["role"] == "user"]
                if cancel or fail:
                    self.assertEqual(len(requests), 1)
                    self.assertEqual(len(users), 1)
                    self.assertEqual(len([m for m in app.query("ConversationMessage") if m.heading == "Unsent follow-up"]), 2)
                    return
                self.assertEqual(len(requests), 2)
                self.assertEqual([m["content"] for m in users], ["Initial request", "First follow-up", "Second [Image 1]"])
                self.assertEqual(users[2]["attachments"], [{"label": "[Image 1]"}])
                self.assertEqual(history, active)
                # The note never reaches the saved conversation
                for message in history:
                    self.assertNotIn(RUNTIME_NOTE_PREFIX, str(message.get("content")))
                if tool_batch:
                    # The follow-ups stopped the task between tool calls, so the work isn't finished.
                    # The next request tells the model to answer and keep working.
                    self.assertEqual(requests[1][-3:-1], users[1:])
                    self.assertIn(ANSWER_THEN_CONTINUE_NOTE, runtime_guidance(requests[1]))
                    self.assertEqual(finished_tools, ["one", "two"])
                    self.assertEqual([m["tool_call_id"] for m in requests[1][-5:-3]], ["a", "b"])
                else:
                    # The first task gave its final answer first, so nothing is left to continue
                    self.assertEqual(requests[1][-2:], users[1:])
                    self.assertEqual(runtime_guidance(requests[1]), "")
                    self.assertEqual(requests[1][-3]["content"], "Done")

    async def test_queue_during_batch(self):
        await self.exercise(tool_batch=True)

    async def test_queue_during_final_answer(self):
        await self.exercise()

    async def test_cancellation_keeps_followups_unsent(self):
        await self.exercise(cancel=True)

    async def test_worker_error_keeps_followups_unsent(self):
        await self.exercise(fail=True)


class UnfinishedTaskNoteTests(unittest.TestCase):
    """ The loop's note for a message that stopped a task halfway """

    def setUp(self):
        self.requests = []
        # The model answers the question and goes on with a tool call, then finishes
        call = tool("read_file", '{"path":"menu.py"}', "c1")
        self.replies = [
            response("tool_calls", "About ten more minutes.", [call]).choices[0].message,
            response(content="The menu is done.").choices[0].message,
        ]
        self.enterContext(patch("agent_core.loop.call_model", side_effect=self.model))
        self.enterContext(patch("agent_core.loop.get_tool_function", return_value=lambda path, **options: "menu"))
        # Keep HOME, so model profiles come from the test's own home folder
        self.enterContext(patch.dict(os.environ, {"HOME": os.environ["HOME"]}, clear=True))

    def model(self, messages, **options):
        self.requests.append(deepcopy(messages))
        return self.replies[len(self.requests) - 1]

    def run_followup(self, *, continues_unfinished_task):
        history = [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": "Build the pause menu"},
            {"role": "assistant", "content": "", "tool_calls": [tool("read_file", '{"path":"game.py"}', "c0")]},
            {"role": "tool", "tool_call_id": "c0", "content": "game code"},
        ]
        answer = run_agent(
            "How long until you're done?", conversation_history=history,
            active_messages=deepcopy(history), allowed_tools={"read_file"},
            continues_unfinished_task=continues_unfinished_task,
        )
        return answer, history

    def test_the_first_request_asks_to_answer_and_keep_working(self):
        answer, history = self.run_followup(continues_unfinished_task=True)
        self.assertEqual(answer, "The menu is done.")
        first_request = self.requests[0]
        self.assertEqual(first_request[-2]["content"], "How long until you're done?")
        self.assertIn(ANSWER_THEN_CONTINUE_NOTE, runtime_guidance(first_request))
        # After the model has answered once, the note goes away, so it doesn't answer again
        self.assertEqual(runtime_guidance(self.requests[1]), "")
        for message in history:
            self.assertNotIn(RUNTIME_NOTE_PREFIX, str(message.get("content")))

    def test_a_new_request_gets_no_note(self):
        self.run_followup(continues_unfinished_task=False)
        self.assertEqual(runtime_guidance(self.requests[0]), "")


if __name__ == "__main__":
    unittest.main()
