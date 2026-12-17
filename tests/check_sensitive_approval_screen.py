"""Headless sensitive-access dialog checks. No files or models are accessed."""

import unittest

from textual.app import App
from textual.containers import VerticalScroll
from textual.widgets import Button, Static

from agent_core.sensitive_approval import describe_sensitive_access
from agent_core.sensitive_approval_screen import SensitiveApprovalScreen


class DialogApp(App):
    def __init__(self, operation="read", path="/example/.env", reason="Environment file"):
        super().__init__()
        self.operation = operation
        self.path = path
        self.reason = reason
        self.decisions = []

    def on_mount(self):
        self.push_screen(
            SensitiveApprovalScreen(self.operation, self.path, self.reason),
            self.decisions.append,
        )


class SensitiveApprovalScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_keyboard_decisions_and_default_denial(self):
        for key, expected in (("y", True), ("Y", True), ("n", False), ("N", False),
                              ("escape", False), ("enter", False)):
            with self.subTest(key=key):
                app = DialogApp()
                async with app.run_test(size=(100, 35)) as pilot:
                    await pilot.pause()
                    self.assertIsInstance(app.screen, SensitiveApprovalScreen)
                    self.assertIs(app.focused, app.screen.query_one("#deny", Button))
                    await pilot.press(key)
                    await pilot.pause()
                    self.assertEqual(app.decisions, [expected])
                    self.assertEqual(len(app.screen_stack), 1)

    async def test_buttons_work_in_small_terminal(self):
        for button, expected in (("approve", True), ("deny", False)):
            with self.subTest(button=button):
                app = DialogApp()
                async with app.run_test(size=(60, 20)) as pilot:
                    await pilot.pause()
                    self.assertTrue(await pilot.click(f"#{button}"))
                    await pilot.pause()
                    self.assertEqual(app.decisions, [expected])

    async def test_each_operation_uses_the_shared_disclosure(self):
        for operation in ("read", "write", "list"):
            with self.subTest(operation=operation):
                app = DialogApp(operation)
                async with app.run_test(size=(100, 35)) as pilot:
                    await pilot.pause()
                    text = str(app.screen.query_one("#sensitive-info", Static).content)
                    self.assertEqual(text, describe_sensitive_access(operation, app.path, app.reason))
                    self.assertIn("model provider", text)
                    self.assertIn("conversation history", text)
                    self.assertEqual(app.decisions, [])

    async def test_markup_and_control_characters_are_not_interpreted(self):
        app = DialogApp(path="/example/[bold]name[/bold]\n.env",
                        reason="[red]protected[/red]\x1b[2J\t")
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            text = str(app.screen.query_one("#sensitive-info", Static).content)
            self.assertEqual(text, describe_sensitive_access(app.operation, app.path, app.reason))
            self.assertNotIn("\x1b", text)
            self.assertNotIn("\t", text)
            self.assertIn("\\n.env", text)
            screenshot = app.export_screenshot()
            self.assertIn("[bold]name[/bold]", screenshot)
            self.assertIn("[red]protected[/red]", screenshot)

    async def test_long_details_scroll_and_leave_buttons_accessible(self):
        app = DialogApp(reason="Protected path " * 200 + "FINAL_REASON_MARKER")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            scroll = app.screen.query_one("#sensitive-details", VerticalScroll)
            self.assertGreater(scroll.max_scroll_y, 0)
            scroll.scroll_end(animate=False)
            await pilot.pause()
            self.assertEqual(scroll.scroll_y, scroll.max_scroll_y)
            self.assertIn("separate.", app.export_screenshot())
            self.assertTrue(await pilot.click("#deny"))
            await pilot.pause()
            self.assertEqual(app.decisions, [False])

    async def test_later_dialog_needs_another_decision(self):
        app = DialogApp()
        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.press("y")
            await pilot.pause()
            app.push_screen(SensitiveApprovalScreen("write", app.path, app.reason), app.decisions.append)
            await pilot.pause()
            self.assertEqual(app.decisions, [True])
            self.assertIs(app.focused, app.screen.query_one("#deny", Button))
            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(app.decisions, [True, False])

    def test_invalid_details_are_rejected(self):
        for args in (("search", "/example/.env", "reason"),
                     ("read", "", "reason"), ("read", "/example/.env", "")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                SensitiveApprovalScreen(*args)


if __name__ == "__main__":
    unittest.main()
