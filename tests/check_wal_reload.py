"""Check live palette changes without touching desktop settings or calling models"""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.color import Color
from textual.containers import VerticalScroll
from agent_core.prompt_editor import PromptEditor
from textual.widgets import Button, Markdown, Select

from agent_core.conversation_message import ConversationMessage
from agent_core.fetch_approval_screen import FetchApprovalScreen
from agent_core.tui import OceanusApp
from tests.check_wal_theme import palette


class WalReloadTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.path = self.home / ".cache" / "wal" / "colors.json"
        self.path.parent.mkdir(parents=True)
        home = patch.object(Path, "home", return_value=self.home)
        home.start()
        self.addCleanup(home.stop)
        discovery = patch("agent_core.tui.list_ollama_models", return_value=[])
        discovery.start()
        self.addCleanup(discovery.stop)

    def write_palette(self, background="#101010", foreground="#eeeeee"):
        data = palette()
        data["special"] = {"background": background, "foreground": foreground}
        self.path.write_text(json.dumps(data), encoding="utf-8")

    async def ready(self, app, pilot):
        async with asyncio.timeout(5):
            while app.query_one("#task-input", PromptEditor).disabled:
                await asyncio.sleep(0.01)
        await pilot.pause()

    async def test_timer_applies_changes_and_preserves_messages_draft_and_scrollback(self):
        self.write_palette()
        app = OceanusApp()
        async with app.run_test(size=(90, 30)) as pilot:
            await self.ready(app, pilot)
            conversation = app.query_one("#conversation", VerticalScroll)
            for number in range(20):
                app.write_message(f"Message {number}: **keep this text**", kind="assistant")
            history = [{"role": "user", "content": "Keep history"}]
            app.conversation_history = history
            await pilot.pause()
            conversation.scroll_home(animate=False)
            draft = app.query_one("#task-input", PromptEditor)
            draft.text = "An unfinished question"
            draft.cursor_location = (0, 5)
            draft.focus()
            await pilot.pause()
            entries = list(conversation.query(ConversationMessage))
            self.assertGreater(conversation.max_scroll_y, 0)

            for background, foreground in (("#eeeeee", "#101010"), ("#202030", "#eeeeee")):
                self.write_palette(background, foreground)
                # Wait for the real timer rather than invoking the callback
                async with asyncio.timeout(5):
                    while app.screen.styles.background != Color.parse(background):
                        await asyncio.sleep(0.02)
                await pilot.pause()
                self.assertEqual(list(conversation.query(ConversationMessage)), entries)
                self.assertIs(app.conversation_history, history)
                self.assertEqual(draft.text, "An unfinished question")
                self.assertEqual(draft.cursor_location, (0, 5))
                self.assertIs(app.focused, draft)
                self.assertEqual(conversation.scroll_y, 0)
                self.assertFalse(app.busy)
                self.assertFalse(app.query_one("#model-select", Select).disabled)
                paragraph = entries[0].query_one(Markdown).query_one("MarkdownParagraph")
                accent = Color.parse(app.get_css_variables()["text-accent"])
                self.assertEqual(paragraph.get_component_styles("strong").color, accent)
            self.assertTrue(app.has_class("-dark-mode"))

    async def test_missing_and_invalid_updates_keep_last_valid_theme_then_recover(self):
        self.write_palette()
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app, pilot)
            original = app.current_theme
            for contents in (None, b"", b'{"special":', b"\xff", b"{}"):
                if contents is None:
                    self.path.unlink()
                else:
                    self.path.write_bytes(contents)
                app.reload_wal_theme()
                await pilot.pause()
                self.assertIs(app.current_theme, original)
                self.assertEqual(app.screen.styles.background, Color.parse("#101010"))
            self.write_palette("#303040")
            app.reload_wal_theme()
            await pilot.pause()
            self.assertEqual(app.screen.styles.background, Color.parse("#303040"))

    async def test_palette_created_after_startup_activates_without_restart(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app, pilot)
            self.assertNotEqual(app.theme, "oceanus-wal")
            self.write_palette()
            app.reload_wal_theme()
            await pilot.pause()
            self.assertEqual(app.theme, "oceanus-wal")
            self.assertEqual(app.screen.styles.background, Color.parse("#101010"))

    async def test_unchanged_colors_do_not_reapply_theme(self):
        self.write_palette()
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app, pilot)
            data = palette()
            data["wallpaper"] = "/irrelevant/wallpaper.png"
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            with patch.object(app, "register_theme", wraps=app.register_theme) as register:
                app.reload_wal_theme()
                app.reload_wal_theme()
                register.assert_not_called()

    async def test_open_approval_keeps_focus_and_decision_during_update(self):
        self.write_palette()
        app = OceanusApp()
        async with app.run_test(size=(90, 35)) as pilot:
            await self.ready(app, pilot)
            main_screen = app.screen
            app.busy = True
            app.query_one("#task-input", PromptEditor).disabled = True
            decisions = []
            for key, expected, background in (("escape", False, "#303040"), ("y", True, "#404050")):
                dialog = FetchApprovalScreen("https://example.org/")
                await app.push_screen(dialog, decisions.append)
                await pilot.pause()
                self.write_palette(background)
                app.reload_wal_theme()
                await pilot.pause()
                self.assertIs(app.screen, dialog)
                self.assertIs(app.focused, dialog.query_one("#deny", Button))
                self.assertEqual(len(decisions), 0 if key == "escape" else 1)
                surface = Color.parse(app.get_css_variables()["surface"])
                self.assertEqual(dialog.query_one("#fetch-dialog").styles.background, surface)
                self.assertEqual(main_screen.styles.background, Color.parse(background))
                self.assertTrue(app.busy)
                self.assertFalse(app.cancel_event.is_set())
                await pilot.press(key)
                await pilot.pause()
                self.assertIs(app.screen, main_screen)
                self.assertIs(decisions[-1], expected)


if __name__ == "__main__":
    unittest.main()
