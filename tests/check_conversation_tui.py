"""Check the conversation display with Textual workers and temporary sessions"""

import asyncio
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.containers import VerticalScroll
from agent_core.prompt_editor import PromptEditor
from textual.widgets import Collapsible, Markdown, Select, Static

from agent_core.conversation_message import ConversationMessage
from agent_core.edit_approval_screen import EditApprovalScreen
from agent_core.memory.session import load_session, save_session
from agent_core.tui import OceanusApp


class ConversationTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        discovery = patch("agent_core.tui.list_ollama_models", return_value=[])
        discovery.start()
        self.addCleanup(discovery.stop)
        instructions = patch("agent_core.tui.build_system_prompt", return_value="Test instructions")
        instructions.start()
        self.addCleanup(instructions.stop)
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    async def ready(self, app):
        async with asyncio.timeout(5):
            while app.query_one("#task-input", PromptEditor).disabled:
                await asyncio.sleep(0.01)

    async def test_tool_transcript_and_small_edit_popup_spacing(self):
        app = OceanusApp()
        async with app.run_test(size=(88, 36)) as pilot:
            await self.ready(app)
            for turn in range(3):
                app.write_message(f"Model turn {turn + 1}", kind="status")
                app.write_message("Checking the level.", kind="assistant")
                app.write_message("File contents", kind="tool", heading="Tool result: read_file")
            await pilot.pause()
            entries = list(app.query(ConversationMessage))
            for entry in entries:
                if entry.has_class("tool"):
                    self.assertTrue(entry.query_one(Collapsible).collapsed)
                    self.assertGreater(entry.query_one("CollapsibleTitle").size.height, 0)
                elif entry.has_class("status"):
                    # Notes have no mark, only their text
                    self.assertEqual(len(entry.query(".message-heading")), 0)
                    self.assertGreater(entry.query_one(".message-body").size.height, 0)
                else:
                    heading = entry.query_one(".message-heading").region
                    body = entry.query_one(".message-body").region
                    self.assertEqual(body.y, heading.y)
                    self.assertGreaterEqual(body.x, heading.right)
            for previous, current in zip(entries, entries[1:]):
                self.assertGreater(current.region.y, previous.region.bottom)

            await pilot.resize_terminal(60, 16)
            screen = EditApprovalScreen("level5.py", "+a line\n" * 80)
            await app.push_screen(screen)
            await pilot.pause()
            title = screen.query_one("#edit-dialog > Static")
            details = screen.query_one("#edit-details", VerticalScroll)
            approve = screen.query_one("#approve")
            # One blank line separates the title from the diff, as in every dialog
            self.assertEqual(details.region.y - title.region.bottom, 1)
            self.assertGreaterEqual(details.size.height, 4)
            self.assertGreater(details.max_scroll_y, 0)
            self.assertTrue(screen.region.contains_region(approve.region))
            self.assertTrue(screen.query_one("#deny").has_focus)
            await pilot.press("escape")
            self.assertIsNot(app.screen, screen)

    async def submit(self, app, pilot, task):
        entry = app.query_one("#task-input", PromptEditor)
        entry.focus()
        entry.text = task
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

    def messages(self, app):
        conversation = app.query_one("#conversation", VerticalScroll)
        return list(conversation.query(ConversationMessage))

    def assert_message(self, message, kind, text, heading=None):
        self.assertTrue(message.has_class(kind))
        if kind == "assistant":
            self.assertEqual(message.query_one(".message-body", Markdown).source, text)
        else:
            self.assertEqual(message.query_one(".message-body", Static).content, text)
        if heading is not None:
            self.assertEqual(message.query_one(Collapsible).title, heading)

    async def test_live_callbacks_keep_roles_order_and_literal_text(self):
        task = "Error: [bold]read this literally[/bold]"
        raw = "PermissionError: example text inside a successful file read"
        answer = "## Result\n\n**Error:** this phrase is part of a successful model answer"

        def run(task, **options):
            options["on_progress"]("This is model turn: 1/10")
            options["on_progress"]("Agent: I'll read the file.")
            options["on_tool_status"]("read_file", "success")
            options["on_tool_result"]("read_file", raw)
            options["conversation_history"].extend([
                {"role": "user", "content": task},
                {"role": "assistant", "content": answer},
            ])
            return answer

        app = OceanusApp()
        with patch("agent_core.tui.run_agent", side_effect=run) as agent, patch.object(
            app, "show_activity", wraps=app.show_activity
        ) as activity:
            async with app.run_test(size=(100, 35)) as pilot:
                await self.ready(app)
                await self.submit(app, pilot, task)
                agent.assert_called_once()
                messages = self.messages(app)
                self.assertEqual(len(messages), 4)
                self.assert_message(messages[0], "user", task)
                self.assert_message(messages[1], "assistant", "I'll read the file.")
                self.assert_message(messages[2], "tool", raw, "read_file")
                self.assertTrue(messages[2].query_one(Collapsible).collapsed)
                self.assert_message(messages[3], "assistant", answer)
                activity.assert_any_call("Model turn 1/10")
                self.assertEqual(app.query_one("#activity", Static).content, "")
                self.assertEqual(app.conversation_history[-1]["content"], answer)
                self.assertFalse(app.busy)
                self.assertFalse(app.query_one("#model-select", Select).disabled)
                self.assertIs(app.focused, app.query_one("#task-input", PromptEditor))

    async def test_worker_error_preserves_history_and_allows_next_task(self):
        app = OceanusApp()
        history = [{"role": "user", "content": "Earlier task"}]
        app.conversation_history = deepcopy(history)
        with patch("agent_core.tui.run_agent", side_effect=[OSError("Fixture failed"), "Recovered"]):
            async with app.run_test(size=(80, 25)) as pilot:
                await self.ready(app)
                await self.submit(app, pilot, "Try the task")
                self.assert_message(self.messages(app)[-1], "error", "OSError: Fixture failed")
                self.assertEqual(app.conversation_history, history)
                self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)
                self.assertFalse(app.query_one("#model-select", Select).disabled)
                await self.submit(app, pilot, "Try again")
                self.assert_message(self.messages(app)[-1], "assistant", "Recovered")

    async def test_restored_citation_opens_on_click(self):
        url = "https://archlinux.org/news/"
        history = [{"role": "user", "content": "Show news"},
                   {"role": "assistant", "content": f"[Arch news]({url})"}]
        path = self.root / "news.json"
        save_session(path, history, workspace=Path.cwd())
        app = OceanusApp()
        with patch.object(app, "open_url") as open_url:
            async with app.run_test(size=(105, 50)) as pilot:
                await self.ready(app)
                app.restore_session(path)
                await pilot.pause()
                open_url.assert_not_called()
                await pilot.click("MarkdownParagraph", offset=(2, 0))
                open_url.assert_called_once_with(url)
                self.assertEqual(app.conversation_history, history)

    async def test_restore_replaces_display_and_notices_stay_out_of_history(self):
        history = [
            {"role": "system", "content": "Do not display system instructions"},
            {"role": "user", "content": "[bold]Read the file[/bold]"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "read_1", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"demo.py"}'},
            }]},
            {"role": "tool", "tool_call_id": "read_1",
             "content": '{"status":"success","content":"PermissionError: example"}'},
            {"role": "assistant", "content": "## Finished\n\n```python\nvalue = 1\n```"},
        ]
        path = self.root / "session.json"
        save_session(path, history, workspace=Path.cwd())
        app = OceanusApp()
        async with app.run_test(size=(80, 25)) as pilot:
            await self.ready(app)
            app.write_message("Remove this old display entry", kind="notice")
            await pilot.pause()
            app.restore_session(path)
            await pilot.pause()
            messages = self.messages(app)
            self.assertEqual(len(messages), 4)
            for message, saved in zip(messages, [history[1], history[3], history[4]]):
                self.assert_message(message, saved["role"], saved["content"])
            self.assert_message(messages[-1], "notice", f"Session opened: {path}")
            self.assertEqual(app.conversation_history, history)
            details = messages[1].query_one(Collapsible)
            self.assertTrue(details.collapsed)
            details.query_one("CollapsibleTitle").focus()
            await pilot.press("enter")
            await pilot.pause()
            self.assertFalse(details.collapsed)
            self.assertEqual(app.conversation_history, history)
            self.assertEqual(load_session(path), history)

    async def test_invalid_or_cancelled_restore_keeps_current_display(self):
        app = OceanusApp()
        async with app.run_test(size=(80, 25)) as pilot:
            await self.ready(app)
            app.write_message("Keep this entry", kind="assistant")
            await pilot.pause()
            before = self.messages(app)
            previous_path = app.session_path
            for text in ("invalid json", "[]", "[42]"):
                with self.subTest(text=text):
                    path = self.root / "invalid.json"
                    path.write_text(text, encoding="utf-8")
                    app.restore_session(path)
                    await pilot.pause()
                    self.assertEqual(self.messages(app), before)
                    self.assertEqual(app.conversation_history, [])
                    self.assertEqual(app.session_path, previous_path)
            app.restore_session(None)
            self.assertEqual(self.messages(app), before)

    async def test_late_markdown_growth_follows_bottom_until_user_scrolls_up(self):
        app = OceanusApp()
        async with app.run_test(size=(60, 18)) as pilot:
            await self.ready(app)
            conversation = app.query_one("#conversation", VerticalScroll)
            app.write_message("Earlier output\n" * 20, kind="tool")
            app.write_message("Initial reply", kind="assistant")
            await pilot.pause()
            # This scrolling check needs the earlier output to be visible
            self.messages(app)[0].query_one(Collapsible).collapsed = False
            await pilot.pause()
            conversation.scroll_end(animate=False)
            await pilot.pause()
            self.assertTrue(conversation.is_vertical_scroll_end)

            # Grow the body after the first scroll has already finished
            body = self.messages(app)[-1].query_one(".message-body", Markdown)
            old_bottom = conversation.max_scroll_y
            await body.update("Paragraph with more content.\n\n" * 20)
            await pilot.pause()
            self.assertGreater(conversation.max_scroll_y, old_bottom)
            self.assertTrue(conversation.is_vertical_scroll_end)

            conversation.scroll_home(animate=False)
            await pilot.pause()
            await body.update("Paragraph with more content.\n\n" * 30)
            await pilot.pause()
            self.assertEqual(conversation.scroll_y, 0)

    async def test_new_output_follows_bottom_without_interrupting_scrollback(self):
        app = OceanusApp()
        async with app.run_test(size=(60, 18)) as pilot:
            await self.ready(app)
            conversation = app.query_one("#conversation", VerticalScroll)
            for number in range(12):
                app.write_message(f"Message {number}\n" + "Example text " * 20, kind="assistant")
            await pilot.pause()
            self.assertGreater(conversation.max_scroll_y, 0)
            self.assertTrue(conversation.is_vertical_scroll_end)
            conversation.scroll_home(animate=False)
            await pilot.pause()
            app.write_message("New output while reading earlier messages", kind="status")
            await pilot.pause()
            self.assertEqual(conversation.scroll_y, 0)
            conversation.scroll_end(animate=False)
            await pilot.pause()
            app.write_message("New output at the bottom", kind="assistant")
            await pilot.pause()
            self.assertTrue(conversation.is_vertical_scroll_end)
            await pilot.resize_terminal(36, 18)
            await pilot.pause()
            self.assertEqual(len(self.messages(app)), 14)
            conversation.scroll_end(animate=False)
            await pilot.pause()
            self.assertTrue(conversation.is_vertical_scroll_end)


if __name__ == "__main__":
    unittest.main()
