""" Checks that long conversations keep only the newest entries on screen """

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.containers import VerticalScroll

from agent_core.memory.session import save_session
from agent_core.tui import (
    EARLIER_BATCH, HIDE_AFTER_EXTRA, LIVE_ENTRIES, SAVED_MESSAGES_SHOWN, OceanusApp,
)


def saved_history(exchanges: int, *, reused_id: str | None = None) -> list[dict]:
    """ Return a saved conversation where each exchange has a tool call, its result and a reply """
    # reused_id gives every call the same id, as some models do
    history = [{"role": "system", "content": "Be brief"}]
    for number in range(exchanges):
        call_id = reused_id or f"call_{number}"
        history.append({"role": "user", "content": f"Question {number}"})
        history.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "read_file", "arguments": f'{{"path": "file{number}.txt"}}'},
        }]})
        history.append({"role": "tool", "tool_call_id": call_id, "content": f"Contents {number}"})
        history.append({"role": "assistant", "content": f"Answer {number}"})
    return history


class LongChatTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.app = OceanusApp()
        self.app.session_path = self.root / "session.json"
        # Outside tests, Textual runs the app without a waiting task of its own.
        # The app's wait_for_refresh() then fails, and "Show earlier messages" once crashed on it.
        # run_test gives the app such a task, so the call is made to fail here as it does for real.
        self.app.wait_for_refresh = self.fail_as_in_a_real_run

    async def fail_as_in_a_real_run(self):
        raise AssertionError("Node must be running before calling wait_for_refresh")

    def shown_entries(self):
        shown = []
        for entry in self.app.conversation_entries():
            if entry.display:
                shown.append(entry)
        return shown

    def entry_texts(self):
        texts = []
        for entry in self.app.conversation_entries():
            text = getattr(entry, "text", None)
            if text is not None:
                texts.append(text)
        return texts

    async def write_messages(self, pilot, count):
        for number in range(count):
            self.app.write_message(f"Message {number}", kind="assistant")
        await pilot.pause()

    async def show_earlier(self, pilot):
        conversation = self.app.query_one("#conversation", VerticalScroll)
        conversation.scroll_home(animate=False)
        await pilot.pause()
        await pilot.click("#show-earlier")
        await self.app.workers.wait_for_complete()
        await pilot.pause()

    async def test_old_entries_are_hidden_while_at_the_bottom(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            line = self.app.query_one("#show-earlier")
            await self.write_messages(pilot, LIVE_ENTRIES + HIDE_AFTER_EXTRA)
            # Up to the extra allowance, nothing is hidden
            self.assertEqual(len(self.shown_entries()), LIVE_ENTRIES + HIDE_AFTER_EXTRA)
            self.assertFalse(line.display)

            await self.write_messages(pilot, 1)
            self.assertEqual(len(self.shown_entries()), LIVE_ENTRIES)
            self.assertTrue(line.display)
            # The newest entry is never hidden
            self.assertIs(self.shown_entries()[-1], self.app.conversation_entries()[-1])

    async def test_nothing_is_hidden_while_the_user_reads_further_up(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.write_messages(pilot, LIVE_ENTRIES)
            conversation = self.app.query_one("#conversation", VerticalScroll)
            conversation.scroll_home(animate=False)
            await pilot.pause()
            await self.write_messages(pilot, HIDE_AFTER_EXTRA + 10)
            self.assertEqual(len(self.shown_entries()), LIVE_ENTRIES + HIDE_AFTER_EXTRA + 10)

    async def test_show_earlier_brings_back_hidden_entries_and_keeps_the_view(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.write_messages(pilot, LIVE_ENTRIES + HIDE_AFTER_EXTRA + 1)
            hidden_count = len(self.app.conversation_entries()) - LIVE_ENTRIES
            first_shown = self.shown_entries()[0]
            await self.show_earlier(pilot)
            self.assertEqual(len(self.shown_entries()), LIVE_ENTRIES + min(hidden_count, EARLIER_BATCH))
            # The entry that was at the top stays near the top of the view
            conversation = self.app.query_one("#conversation", VerticalScroll)
            self.assertLess(first_shown.region.y - conversation.region.y, 4)

    async def test_an_opened_session_builds_only_its_newest_messages(self):
        history = saved_history(60)
        path = self.root / "long.json"
        save_session(path, history, workspace=self.root, active_messages=history)
        async with self.app.run_test(size=(120, 30)) as pilot:
            self.app.restore_session(path)
            await pilot.pause()
            unbuilt_count = len(history) - SAVED_MESSAGES_SHOWN
            self.assertEqual(len(self.app.unbuilt_history), unbuilt_count)
            self.assertTrue(self.app.query_one("#show-earlier").display)
            self.assertNotIn("Question 0", self.entry_texts())

            while self.app.query_one("#show-earlier").display:
                await self.show_earlier(pilot)

            texts = self.entry_texts()
            # Every message is built once, in the saved order
            self.assertEqual(texts.count("Question 0"), 1)
            self.assertLess(texts.index("Question 0"), texts.index("Question 1"))
            self.assertLess(texts.index("Answer 58"), texts.index("Question 59"))
            # The full history and the model's view didn't change
            self.assertEqual(self.app.conversation_history, history)

    async def test_tool_rows_built_later_keep_their_headings(self):
        history = saved_history(60)
        path = self.root / "long.json"
        save_session(path, history, workspace=self.root, active_messages=history)
        async with self.app.run_test(size=(120, 30)) as pilot:
            self.app.restore_session(path)
            await pilot.pause()
            while self.app.query_one("#show-earlier").display:
                await self.show_earlier(pilot)
            headings = []
            for entry in self.app.conversation_entries():
                heading = getattr(entry, "heading", None)
                if heading:
                    headings.append(str(heading))
            self.assertTrue(any("file0.txt" in heading for heading in headings), headings[:3])

    async def test_reused_call_ids_keep_each_rows_own_heading(self):
        # Ids only need to be unique within one reply, so every reply here uses "call_0"
        history = saved_history(60, reused_id="call_0")
        path = self.root / "long.json"
        save_session(path, history, workspace=self.root, active_messages=history)
        async with self.app.run_test(size=(120, 30)) as pilot:
            self.app.restore_session(path)
            await pilot.pause()
            while self.app.query_one("#show-earlier").display:
                await self.show_earlier(pilot)
            headings = []
            for entry in self.app.conversation_entries():
                heading = getattr(entry, "heading", None)
                # Tool rows are the only ones whose heading names a file
                if heading and ".txt" in str(heading):
                    headings.append(str(heading))
            expected_files = [f"file{number}.txt" for number in range(60)]
            self.assertEqual(len(headings), 60)
            for heading, file_name in zip(headings, expected_files):
                self.assertIn(file_name, heading)


if __name__ == "__main__":
    unittest.main()
