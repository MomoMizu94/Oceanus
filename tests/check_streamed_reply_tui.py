""" Checks that the TUI shows a reply while the model writes it """

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from textual.widgets import Markdown

from agent_core.conversation_message import ConversationMessage
from agent_core.memory.session import save_session
from agent_core.prompt_editor import PromptEditor
from agent_core.streamed_reply import PieceBuffer, StreamedReply, ThinkingBlock
from agent_core.tui import OceanusApp


class PieceBufferTests(unittest.TestCase):
    def test_take_returns_pieces_in_order_and_empties_the_buffer(self):
        buffer = PieceBuffer()
        buffer.add("thinking", "a")
        buffer.add("content", "b")
        self.assertEqual(buffer.take(), [("thinking", "a"), ("content", "b")])
        self.assertEqual(buffer.take(), [])


class StreamTuiTestCase(unittest.IsolatedAsyncioTestCase):
    """ Starts the app with a fake model that writes its reply step by step """

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        # The fake model waits at this point, so the test can look at the half-written reply
        self.halfway = Event()
        self.carry_on = Event()
        self.ending = "kept"
        self.send_answer = True
        self.enterContext(patch("agent_core.tui.run_agent", side_effect=self.fake_run_agent))
        self.app = OceanusApp()
        self.app.session_path = self.root / "session.json"

    def fake_run_agent(self, task, **options):
        stream = options["on_model_stream"]
        stream("start", "")
        stream("thinking", "Let me ")
        stream("thinking", "check.")
        if self.send_answer:
            stream("content", "Hello")
            stream("content", " there!")
        self.halfway.set()
        self.carry_on.wait(10)
        stream("end", self.ending)
        if self.ending == "kept":
            return "Hello there!"
        return "Task cancelled."

    async def start_task(self, pilot):
        editor = self.app.query_one(PromptEditor)
        editor.focus()
        editor.load_text("Say hello")
        await pilot.press("enter")
        while not self.halfway.is_set():
            await pilot.pause(0.05)
        # Give the screen's timer time to collect the pieces
        await pilot.pause(0.3)

    async def finish_task(self, pilot):
        self.carry_on.set()
        await self.app.workers.wait_for_complete()
        await pilot.pause()

    def agent_messages(self):
        found = []
        for message in self.app.query(ConversationMessage):
            if message.has_class("assistant"):
                found.append(message.text)
        return found


class LiveReplyTests(StreamTuiTestCase):
    async def test_thinking_and_text_appear_while_the_model_writes(self):
        async with self.app.run_test() as pilot:
            await self.start_task(pilot)
            reply = self.app.query_one(StreamedReply)
            block = reply.query_one(ThinkingBlock)
            # The answer has started, so the thinking is complete
            self.assertEqual(block.title, "Thought · 2 tokens")
            self.assertTrue(block.collapsed)
            self.assertEqual(reply.query_one(Markdown).source, "Hello there!")
            # The answer isn't a normal message yet
            self.assertEqual(self.agent_messages(), [])
            await self.finish_task(pilot)

    async def test_kept_reply_leaves_thinking_and_one_normal_message(self):
        async with self.app.run_test() as pilot:
            await self.start_task(pilot)
            await self.finish_task(pilot)
            reply = self.app.query_one(StreamedReply)
            self.assertEqual(reply.query_one(ThinkingBlock).title, "Thought · 2 tokens")
            # The preview is gone, so the answer shows once
            self.assertEqual(len(reply.query(Markdown)), 0)
            self.assertEqual(self.agent_messages(), ["Hello there!"])
            conversation = list(self.app.query_one("#conversation").children)
            self.assertLess(conversation.index(reply), conversation.index(self.app.query(ConversationMessage).last()))

    async def test_cancel_while_thinking_shows_that_thinking_stopped(self):
        self.ending = "discarded"
        self.send_answer = False
        async with self.app.run_test() as pilot:
            await self.start_task(pilot)
            block = self.app.query_one(ThinkingBlock)
            self.assertEqual(block.title, "Thinking… 2 tokens")
            await self.finish_task(pilot)
            self.assertEqual(block.title, "Thinking stopped · 2 tokens")

    async def test_cancel_while_answering_removes_the_half_written_text(self):
        self.ending = "discarded"
        async with self.app.run_test() as pilot:
            await self.start_task(pilot)
            await self.finish_task(pilot)
            reply = self.app.query_one(StreamedReply)
            # The thinking had finished before the cancel
            self.assertEqual(reply.query_one(ThinkingBlock).title, "Thought · 2 tokens")
            self.assertEqual(len(reply.query(Markdown)), 0)
            # Only the loop's answer shows. The half-written text is gone.
            self.assertEqual(self.agent_messages(), ["Task cancelled."])

    async def test_opening_the_block_shows_the_thinking(self):
        async with self.app.run_test() as pilot:
            await self.start_task(pilot)
            block = self.app.query_one(ThinkingBlock)
            # Folded thinking isn't drawn
            self.assertEqual(str(block.body.render()), "")
            block.collapsed = False
            await pilot.pause()
            self.assertEqual(str(block.body.render()), "Let me check.")
            await self.finish_task(pilot)

    async def test_setting_can_start_blocks_open(self):
        self.app.expand_thinking = True
        async with self.app.run_test() as pilot:
            await self.start_task(pilot)
            block = self.app.query_one(ThinkingBlock)
            self.assertFalse(block.collapsed)
            self.assertEqual(str(block.body.render()), "Let me check.")
            await self.finish_task(pilot)


class QuickUpdateTests(StreamTuiTestCase):
    async def test_quick_updates_keep_every_piece_once_and_in_order(self):
        async with self.app.run_test() as pilot:
            reply = StreamedReply()
            self.app.mount_entry(reply)
            # Each update starts before the previous one has reached the screen
            for word in ("One", " two", " three", "\n\nNew", " paragraph."):
                self.app.call_later(reply.add_pieces, [("content", word)])
            await pilot.pause(0.5)
            self.assertEqual(reply.answer.source, "One two three\n\nNew paragraph.")
            # Two paragraphs on screen, not a repeated first one
            self.assertEqual(len(reply.answer.query("MarkdownParagraph")), 2)
            await reply.finish(True)
            await pilot.pause()
            # With no thinking, nothing is left
            self.assertEqual(len(self.app.query(StreamedReply)), 0)


class NoThinkingTests(StreamTuiTestCase):
    def fake_run_agent(self, task, **options):
        stream = options["on_model_stream"]
        stream("start", "")
        stream("content", "Plain answer.")
        stream("end", "kept")
        return "Plain answer."

    async def test_reply_without_thinking_leaves_only_the_message(self):
        async with self.app.run_test() as pilot:
            editor = self.app.query_one(PromptEditor)
            editor.focus()
            editor.load_text("Say something")
            await pilot.press("enter")
            await self.app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(len(self.app.query(StreamedReply)), 0)
            self.assertEqual(self.agent_messages(), ["Plain answer."])


class RestoreTests(StreamTuiTestCase):
    async def test_saved_thinking_comes_back_folded(self):
        path = self.root / "session-saved.json"
        history = [
            {"role": "user", "content": "List files."},
            {"role": "assistant", "content": "", "reasoning_content": "I should list them.",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "list_files", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
            {"role": "assistant", "content": "There is a.txt.", "reasoning_content": "One file."},
        ]
        save_session(path, history, workspace=self.root, active_messages=history)
        async with self.app.run_test() as pilot:
            self.app.restore_session(path)
            await pilot.pause()
            blocks = list(self.app.query(ThinkingBlock))
            self.assertEqual(len(blocks), 2)
            for block in blocks:
                self.assertEqual(block.title, "Thought")
                self.assertTrue(block.collapsed)
            self.assertEqual(blocks[0].text, "I should list them.")
            self.assertIn("There is a.txt.", self.agent_messages())


if __name__ == "__main__":
    unittest.main()
