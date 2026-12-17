"""Verify startup theming with temporary palettes and no model requests"""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.color import Color
from agent_core.prompt_editor import PromptEditor
from textual.widgets import Markdown, Select, Static

from agent_core.conversation_message import ConversationMessage
from agent_core.tui import OceanusApp
from tests.check_wal_theme import palette
from tests.preview_conversation_message import MessagePreview


class WalTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        self.path = self.home / ".cache" / "wal" / "colors.json"
        self.path.parent.mkdir(parents=True)
        home = patch.object(Path, "home", return_value=self.home)
        home.start()
        self.addCleanup(home.stop)
        discovery = patch("agent_core.tui.list_ollama_models", return_value=[])
        discovery.start()
        self.addCleanup(discovery.stop)

    async def ready(self, app, pilot):
        async with asyncio.timeout(5):
            while app.query_one("#task-input", PromptEditor).disabled:
                await asyncio.sleep(0.01)
        await pilot.pause()

    async def test_startup_uses_dark_and_light_palettes_without_changing_controls(self):
        for dark in (True, False):
            with self.subTest(dark=dark):
                data = palette()
                if not dark:
                    data["special"] = {"background": "#eeeeee", "foreground": "#101010"}
                self.path.write_text(json.dumps(data), encoding="utf-8")
                app = OceanusApp()
                async with app.run_test(size=(80, 30)) as pilot:
                    await self.ready(app, pilot)
                    self.assertEqual(app.theme, "oceanus-wal")
                    self.assertEqual(app.current_theme.dark, dark)
                    self.assertEqual(app.screen.styles.background, Color.parse(data["special"]["background"]))
                    self.assertFalse(app.query_one("#model-select", Select).disabled)
                    self.assertIs(app.focused, app.query_one("#task-input", PromptEditor))
                    self.assertEqual(app.conversation_history, [])

    async def test_missing_or_invalid_palette_keeps_default_theme_and_input(self):
        for contents in (None, "{unfinished", '{"special":{},"colors":{}}'):
            with self.subTest(contents=contents):
                if contents is not None:
                    self.path.write_text(contents, encoding="utf-8")
                app = OceanusApp()
                async with app.run_test(size=(80, 25)) as pilot:
                    await self.ready(app, pilot)
                    self.assertNotEqual(app.theme, "oceanus-wal")
                    self.assertFalse(app.busy)
                    self.assertIs(app.focused, app.query_one("#task-input", PromptEditor))

    async def test_message_colors_and_bold_use_active_theme(self):
        self.path.write_text(json.dumps(palette()), encoding="utf-8")
        app = OceanusApp()
        async with app.run_test(size=(90, 35)) as pilot:
            await self.ready(app, pilot)
            app.write_message("Prompt", kind="user")
            app.write_message("Ordinary text and **important text**", kind="assistant")
            app.write_message("PermissionError: example file text", kind="tool")
            app.write_message("success", kind="status")
            app.write_message("Notice", kind="notice")
            app.write_message("Runtime failure", kind="error")
            await pilot.pause()
            colors = app.get_css_variables()
            messages = list(app.query(ConversationMessage))
            self.assertEqual(messages[0].styles.background, Color.parse(colors["surface"]))
            self.assertEqual(messages[0].styles.color, Color.parse(colors["foreground"]))
            heading = messages[1].query_one(".message-heading", Static)
            self.assertEqual(heading.styles.color, Color.parse(colors["text-accent"]))
            body = messages[1].query_one(".message-body", Markdown)
            paragraph = body.query_one("MarkdownParagraph")
            emphasis = paragraph.get_component_styles("strong")
            self.assertTrue(emphasis.text_style.bold)
            self.assertEqual(emphasis.color, Color.parse(colors["text-accent"]))
            self.assertNotEqual(emphasis.rich_style.color, paragraph.rich_style.color)
            for message in messages[2:]:
                raw = message.query_one(".message-body", Static)
                # Notes from Oceanus use the theme's purple, so they stand apart from the agent
                expected = "foreground-muted"
                if message.has_class("status") or message.has_class("notice"):
                    expected = "text-primary"
                self.assertEqual(raw.styles.color, Color.parse(colors[expected]))
            self.assertEqual(messages[-1].query_one(".message-heading", Static).styles.color,
                             Color.parse(colors["text-error"]))
            self.assertEqual(app.conversation_history, [])

    async def test_standalone_preview_uses_the_same_palette(self):
        self.path.write_text(json.dumps(palette()), encoding="utf-8")
        app = MessagePreview()
        async with app.run_test(size=(90, 35)) as pilot:
            await pilot.pause()
            self.assertEqual(app.theme, "oceanus-wal")
            self.assertEqual(app.screen.styles.background, Color.parse("#101010"))
            self.assertEqual(app.query_one("#preview-brand", Static).styles.color,
                             Color.parse(app.get_css_variables()["text-accent"]))


if __name__ == "__main__":
    unittest.main()
