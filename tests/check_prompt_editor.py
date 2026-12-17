"""Check prompt editing without starting the agent or contacting a model"""

import unittest

from textual.app import App, ComposeResult
from textual.events import Paste
from textual.widgets import Button

from agent_core.prompt_editor import PromptEditor


class EditorApp(App):
    def __init__(self):
        super().__init__()
        self.submitted = []

    def compose(self) -> ComposeResult:
        yield PromptEditor(id="prompt")
        yield Button("Next control", id="next")

    def on_mount(self) -> None:
        self.query_one(PromptEditor).focus()

    def on_prompt_editor_submitted(self, event: PromptEditor.Submitted) -> None:
        self.submitted.append(event.text)


class PromptEditorTests(unittest.IsolatedAsyncioTestCase):
    async def test_shift_enter_inserts_newline_and_cursor_can_edit_an_earlier_line(self):
        app = EditorApp()
        async with app.run_test(size=(70, 20)) as pilot:
            editor = app.query_one(PromptEditor)
            await pilot.press("a", "b", "shift+enter", "c", "d")
            self.assertEqual(editor.text, "ab\ncd")
            await pilot.press("up", "home", "X")
            self.assertEqual(editor.text, "Xab\ncd")
            self.assertIs(app.focused, editor)
            self.assertEqual(app.submitted, [])

    async def test_enter_submits_exact_text_without_inserting_a_newline(self):
        app = EditorApp()
        async with app.run_test() as pilot:
            editor = app.query_one(PromptEditor)
            text = "  First line\n\nSecond line  \n"
            editor.load_text(text)
            await pilot.press("enter")
            self.assertEqual(app.submitted, [text])
            self.assertEqual(editor.text, text)

    async def test_blank_or_read_only_editor_does_not_submit(self):
        app = EditorApp()
        async with app.run_test() as pilot:
            editor = app.query_one(PromptEditor)
            for text in ("", " \n\t"):
                editor.load_text(text)
                await pilot.press("enter")
                self.assertEqual(editor.text, text)
            editor.load_text("Keep this")
            editor.read_only = True
            await pilot.press("enter", "shift+enter")
            self.assertEqual(editor.text, "Keep this")
            self.assertEqual(app.submitted, [])

    async def test_shift_enter_replaces_selection_and_can_be_undone(self):
        app = EditorApp()
        async with app.run_test() as pilot:
            editor = app.query_one(PromptEditor)
            editor.load_text("Replace these words")
            editor.select_all()
            await pilot.press("shift+enter")
            self.assertEqual(editor.text, "\n")
            self.assertEqual(editor.cursor_location, (1, 0))
            await pilot.press("ctrl+z")
            self.assertEqual(editor.text, "Replace these words")

    async def test_multiline_paste_keeps_blank_lines_indentation_unicode_and_markup(self):
        text = "First line\n\n    indented\n\tTabbed ä 🐙\n[bold]literal[/bold]\n"
        app = EditorApp()
        async with app.run_test(size=(70, 20)) as pilot:
            editor = app.query_one(PromptEditor)
            app.post_message(Paste(text))
            await pilot.pause()
            self.assertEqual(editor.text, text)
            self.assertEqual(editor.cursor_location, (5, 0))
            self.assertEqual(app.submitted, [])

    async def test_long_prompt_scrolls_to_both_ends_without_losing_text(self):
        lines = []
        for number in range(60):
            lines.append(f"Instruction {number}")
        text = "\n".join(lines)
        app = EditorApp()
        async with app.run_test(size=(70, 20)) as pilot:
            editor = app.query_one(PromptEditor)
            app.post_message(Paste(text))
            await pilot.pause()
            self.assertGreater(editor.max_scroll_y, 0)
            self.assertGreater(editor.scroll_y, 0)
            self.assertEqual(editor.cursor_location[0], 59)
            for _ in range(20):
                await pilot.press("pageup")
            await pilot.press("home")
            await pilot.pause()
            self.assertEqual(editor.cursor_location, (0, 0))
            self.assertEqual(editor.scroll_y, 0)
            for _ in range(20):
                await pilot.press("pagedown")
            await pilot.press("end")
            await pilot.pause()
            self.assertEqual(editor.cursor_location, (59, len(lines[-1])))
            self.assertGreater(editor.scroll_y, 0)
            self.assertEqual(editor.text, text)

    async def test_wrapping_after_resize_does_not_insert_newlines(self):
        text = "A long instruction with spaces. " * 30
        app = EditorApp()
        async with app.run_test(size=(90, 20)) as pilot:
            editor = app.query_one(PromptEditor)
            editor.load_text(text)
            await pilot.pause()
            wide_height = editor.virtual_size.height
            await pilot.resize_terminal(34, 16)
            await pilot.pause()
            self.assertGreater(editor.virtual_size.height, wide_height)
            self.assertEqual(editor.text, text)
            self.assertNotIn("\n", editor.text)
            self.assertEqual(editor.max_scroll_x, 0)

    async def test_tab_moves_focus_without_inserting_text(self):
        app = EditorApp()
        async with app.run_test() as pilot:
            editor = app.query_one(PromptEditor)
            editor.load_text("Keep this draft")
            await pilot.press("tab")
            self.assertIs(app.focused, app.query_one("#next", Button))
            await pilot.press("shift+tab")
            self.assertIs(app.focused, editor)
            self.assertEqual(editor.text, "Keep this draft")

    async def test_pasted_selection_can_be_replaced_and_undone(self):
        app = EditorApp()
        async with app.run_test() as pilot:
            editor = app.query_one(PromptEditor)
            original = "First instruction\nSecond instruction"
            editor.load_text(original)
            editor.select_all()
            app.post_message(Paste("Replacement\ntext"))
            await pilot.pause()
            self.assertEqual(editor.text, "Replacement\ntext")
            await pilot.press("ctrl+z")
            self.assertEqual(editor.text, original)


if __name__ == "__main__":
    unittest.main()
