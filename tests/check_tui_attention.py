""" Checks for Tab, scrolling, the "more below" line, clicks on the input box and desktop notifications """

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from textual.containers import VerticalScroll
from textual.events import MouseScrollUp

from agent_core.approval_screen import ShellApprovalScreen
from agent_core.prompt_editor import PromptEditor
from agent_core.question_screen import QuestionScreen
from agent_core.tui import OceanusApp, notification_body


class NotificationBodyTests(unittest.TestCase):
    def test_first_line_without_markdown_marks(self):
        text = "\n## **Step 3.3** is done\n\nMore details below."
        self.assertEqual(notification_body(text), "Step 3.3 is done")

    def test_long_lines_are_shortened(self):
        body = notification_body("x" * 500)
        self.assertEqual(len(body), 160)
        self.assertTrue(body.endswith("…"))

    def test_markup_characters_are_escaped(self):
        self.assertEqual(notification_body("Use <b> & stuff"), "Use &lt;b&gt; &amp; stuff")


class TuiAttentionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        # The fake model waits until the test has moved focus where it wants it
        self.release = Event()
        self.enterContext(patch("agent_core.tui.run_agent", side_effect=self.fake_run_agent))
        # The test records notifications instead of showing them on the desktop
        self.notify = self.enterContext(patch("agent_core.tui.notify"))
        self.app = OceanusApp()
        self.app.session_path = self.root / "session.json"

    async def fill_conversation(self, pilot):
        for number in range(40):
            self.app.write_message(f"Message {number}", kind="assistant")
        await pilot.pause()

    def fake_run_agent(self, task, **options):
        self.release.wait(10)
        return "**Done.** All checks pass."

    async def run_one_task(self, pilot, *, window_focused):
        self.release.clear()
        editor = self.app.query_one(PromptEditor)
        editor.focus()
        editor.load_text("Say hello")
        await pilot.press("enter")
        # A key press counts as focus, so the user leaves the window after sending
        self.app.app_focus = window_focused
        self.release.set()
        await self.app.workers.wait_for_complete()
        await pilot.pause()
        # The notification runs in its own worker
        await self.app.workers.wait_for_complete()

    async def test_tab_never_moves_focus_into_the_conversation(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.fill_conversation(pilot)
            conversation = self.app.query_one("#conversation", VerticalScroll)
            for _ in range(12):
                await pilot.press("tab")
                focused = self.app.focused
                self.assertIsNotNone(focused)
                self.assertNotIn(conversation, focused.ancestors_with_self)
            # Moving focus didn't scroll the conversation away from its end
            self.assertTrue(conversation.is_vertical_scroll_end)

    async def test_page_keys_scroll_the_conversation_while_typing(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.fill_conversation(pilot)
            conversation = self.app.query_one("#conversation", VerticalScroll)
            editor = self.app.query_one(PromptEditor)
            editor.focus()
            editor.load_text("half-written task")
            await pilot.pause()
            page_height = conversation.scrollable_content_region.height
            at_end = conversation.scroll_y

            await pilot.press("pageup")
            await pilot.pause()
            self.assertEqual(conversation.scroll_y, at_end - page_height)
            # The input box keeps the focus and its text
            self.assertIs(self.app.focused, editor)
            self.assertEqual(editor.text, "half-written task")

            await pilot.press("pagedown")
            await pilot.pause()
            self.assertTrue(conversation.is_vertical_scroll_end)

    async def test_page_keys_stay_with_an_open_dialog(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.fill_conversation(pilot)
            conversation = self.app.query_one("#conversation", VerticalScroll)
            self.app.push_screen(QuestionScreen("Which one?", ["A", "B"]))
            await pilot.pause()
            await pilot.press("pageup")
            await pilot.pause()
            self.assertTrue(conversation.is_vertical_scroll_end)

    async def test_mouse_wheel_scrolls_four_lines(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.fill_conversation(pilot)
            conversation = self.app.query_one("#conversation", VerticalScroll)
            at_end = conversation.scroll_y
            wheel_turn = MouseScrollUp(conversation, 5, 5, 0, -1, 0, False, False, False)
            conversation.post_message(wheel_turn)
            await pilot.pause()
            await pilot.wait_for_scheduled_animations()
            self.assertEqual(conversation.scroll_y, at_end - 4)

    async def test_more_below_line_follows_the_scroll_position(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.fill_conversation(pilot)
            conversation = self.app.query_one("#conversation", VerticalScroll)
            more_below = self.app.query_one("#more-below")
            self.assertFalse(more_below.display)
            height_at_end = conversation.size.height

            conversation.scroll_home(animate=False)
            await pilot.pause()
            self.assertTrue(more_below.display)
            # The line sits on top of the conversation, so the text doesn't shift
            self.assertEqual(conversation.size.height, height_at_end)

            await pilot.click("#more-below")
            await pilot.pause()
            self.assertTrue(conversation.is_vertical_scroll_end)
            self.assertFalse(more_below.display)

    async def test_more_below_line_stays_hidden_while_a_short_conversation_fits(self):
        # Textual pins a short conversation to the bottom with a negative scroll position.
        # The line once showed then, and clicking it couldn't hide it.
        async with self.app.run_test(size=(120, 30)) as pilot:
            for number in range(3):
                self.app.write_message(f"Message {number}", kind="assistant")
            await pilot.pause()
            more_below = self.app.query_one("#more-below")
            self.assertFalse(more_below.display)

            self.app.write_message("Task cancelled.", kind="error")
            await pilot.pause()
            self.assertFalse(more_below.display)

    async def test_more_below_line_is_hidden_on_the_greeting_screen(self):
        # The line once showed at the top of the empty greeting screen
        async with self.app.run_test(size=(110, 34)) as pilot:
            await pilot.pause(0.5)
            self.assertFalse(self.app.query_one("#more-below").display)

    async def test_more_below_line_sits_on_the_last_row(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.fill_conversation(pilot)
            conversation = self.app.query_one("#conversation", VerticalScroll)
            conversation.scroll_home(animate=False)
            await pilot.pause()
            more_below = self.app.query_one("#more-below")
            self.assertEqual(more_below.region.y, conversation.region.bottom - 1)

    async def test_clicking_the_input_frame_starts_typing(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            for target in ("#composer", "#prompt-mark"):
                self.app.query_one("#model-select").focus()
                await pilot.pause()
                # Offset (0, 0) is the frame's top-left corner, outside the text itself
                await pilot.click(target, offset=(0, 0))
                await pilot.pause()
                self.assertIsInstance(self.app.focused, PromptEditor, target)

    async def test_finished_task_notifies_only_when_the_window_is_away(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.run_one_task(pilot, window_focused=True)
            self.notify.assert_not_called()

            await self.run_one_task(pilot, window_focused=False)
            self.notify.assert_called_once_with("Oceanus is ready", "Done. All checks pass.")

    async def test_approval_dialog_notifies_when_the_window_is_away(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            self.app.app_focus = False
            self.app.push_screen(ShellApprovalScreen("ls", str(self.root)))
            await pilot.pause()
            await self.app.workers.wait_for_complete()
            self.notify.assert_called_once()
            self.assertEqual(self.notify.call_args.args[0], "Oceanus needs your approval")


if __name__ == "__main__":
    unittest.main()
