"""Headless diff-review dialog tests. No model calls or file writes."""
import unittest

from textual.app import App
from textual.color import Color
from textual.containers import VerticalScroll
from textual.widgets import Button, Static

from agent_core.edit_approval import escape_for_display
from agent_core.edit_approval_screen import EditApprovalScreen, format_edit_diff


class DialogApp(App):
    def __init__(self, path="/tmp/demo.py", diff="-old\n+new\n"):
        super().__init__()
        self.path = path
        self.diff = diff
        self.decisions = []

    def on_mount(self):
        self.push_screen(EditApprovalScreen(self.path, self.diff), self.decisions.append)


class EditApprovalScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_rendered_lines_follow_theme_changes(self):
        app = DialogApp(diff="-removed\n+added\n")
        async with app.run_test(size=(110, 30)) as pilot:
            info = app.screen.query_one("#edit-info", Static)
            for theme in ("textual-dark", "textual-light"):
                app.theme = theme
                await pilot.pause()
                rendered = {}
                for row in range(info.size.height):
                    for segment in info.render_line(row):
                        if segment.text in ("-removed", "+added"):
                            rendered[segment.text] = segment.style.color
                palette = app.get_css_variables()
                self.assertEqual(rendered, {
                    "-removed": Color.parse(palette["error"]).rich_color,
                    "+added": Color.parse(palette["success"]).rich_color,
                })

    def test_theme_styles_identify_headers_and_literal_changes(self):
        diff = "--- original\n+++ updated\n@@ -1 +1 @@\n--- old\n+++ new\n context\n"
        content = format_edit_diff(diff)
        self.assertEqual(content.plain, escape_for_display(diff))
        styles = {content.plain[span.start:span.end]: span.style for span in content.spans}
        self.assertEqual(styles, {
            "--- original": "bold $primary", "+++ updated": "bold $primary",
            "@@ -1 +1 @@": "bold $accent", "--- old": "$error", "+++ new": "$success",
        })

    async def test_keyboard_decisions_and_default_focus(self):
        for key, expected in (("y", True), ("Y", True), ("n", False), ("N", False),
                              ("escape", False), ("enter", False)):
            with self.subTest(key=key):
                app = DialogApp()
                async with app.run_test(size=(100, 35)) as pilot:
                    await pilot.pause()
                    self.assertIsInstance(app.screen, EditApprovalScreen)
                    self.assertIs(app.focused, app.screen.query_one("#deny", Button))
                    await pilot.press(key)
                    await pilot.pause()
                    self.assertEqual(app.decisions, [expected])
                    self.assertEqual(len(app.screen_stack), 1)

    async def test_button_decisions_at_small_terminal_size(self):
        for button, expected in (("approve", True), ("deny", False)):
            with self.subTest(button=button):
                app = DialogApp()
                async with app.run_test(size=(60, 20)) as pilot:
                    await pilot.pause()
                    self.assertTrue(await pilot.click(f"#{button}"))
                    await pilot.pause()
                    self.assertEqual(app.decisions, [expected])

    async def test_markup_is_literal_and_controls_are_escaped(self):
        path = "/tmp/[bold]notes[/bold].py"
        diff = "-[red]old[/red]\n+[green]new[/green]\n+\tindent\x1b[2J\n"
        app = DialogApp(path, diff)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            info = app.screen.query_one("#edit-info", Static)
            self.assertEqual(str(info.content), escape_for_display(diff))
            self.assertNotIn("\x1b", str(info.content))
            self.assertNotIn("\t", str(info.content))
            screenshot = app.export_screenshot()
            for literal in ("[bold]notes[/bold].py", "-[red]old[/red]", "+[green]new[/green]"):
                self.assertIn(literal, screenshot)
            self.assertEqual(app.decisions, [])

    async def test_the_title_names_the_file_with_controls_escaped(self):
        path = "notes\x1b[2J.txt"
        app = DialogApp(path, "-old\n+new\n")
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            title = str(app.screen.query_one("#edit-dialog > Static", Static).content)
            self.assertEqual(title, "Allow this edit to notes\\x1b[2J.txt?")

    async def test_long_diff_can_be_scrolled_to_its_end(self):
        diff = "--- original\n+++ updated\n" + "".join(f"+line {n:03d}\n" for n in range(200))
        diff += "+FINAL_DIFF_LINE\n"
        app = DialogApp(diff=diff)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            info = app.screen.query_one("#edit-info", Static)
            self.assertEqual(str(info.content), escape_for_display(diff))
            scroll = app.screen.query_one("#edit-details", VerticalScroll)
            self.assertGreater(scroll.max_scroll_y, 0)
            self.assertNotIn("FINAL_DIFF_LINE", app.export_screenshot())
            scroll.scroll_end(animate=False)
            await pilot.pause()
            self.assertIn("FINAL_DIFF_LINE", app.export_screenshot())
            self.assertEqual(app.decisions, [])
            self.assertTrue(await pilot.click("#deny"))
            await pilot.pause()
            self.assertEqual(app.decisions, [False])

    async def test_later_dialog_requires_a_new_decision(self):
        app = DialogApp()
        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.press("y")
            await pilot.pause()
            self.assertEqual(app.decisions, [True])
            app.push_screen(EditApprovalScreen("/tmp/second.py", "-a\n+b\n"), app.decisions.append)
            await pilot.pause()
            self.assertEqual(app.decisions, [True])
            self.assertIs(app.focused, app.screen.query_one("#deny", Button))
            # The second dialog names the second file in its title
            self.assertIn("second.py", str(app.screen.query_one("#edit-dialog > Static", Static).content))
            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(app.decisions, [True, False])


if __name__ == "__main__":
    unittest.main()
