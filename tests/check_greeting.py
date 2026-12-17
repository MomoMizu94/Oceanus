"""Check the opening artwork in the terminal, with model discovery mocked."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.memory.session import save_session
from agent_core.prompt_editor import PromptEditor
from agent_core.slash_commands import CommandMenu
from agent_core.greeting import GreetingPortrait, PORTRAIT_SIZES, portrait_frame
from agent_core.tui import OceanusApp


class GreetingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.app = OceanusApp()
        self.app.session_path = Path(self.enterContext(TemporaryDirectory())) / "session.json"

    async def test_greeting_animates_and_leaves_when_prompt_is_submitted(self):
        self.app.animation_level = "full"
        with patch.object(self.app, "run_task") as run:
            async with self.app.run_test(size=(84, 26)) as pilot:
                portrait = self.app.query_one(GreetingPortrait)
                self.assertIn("▀", portrait.render().plain)
                self.assertEqual(self.app.conversation_history, [])
                first = portrait.lowered
                async with asyncio.timeout(3):
                    while portrait.lowered == first:
                        await asyncio.sleep(0.02)
                editor = self.app.query_one(PromptEditor)
                self.assertIs(self.app.focused, editor)
                await pilot.press("h", "i", "enter")
                await pilot.pause()
                self.assertEqual(run.call_args.args[0], "hi")
                self.assertFalse(self.app.query(GreetingPortrait))

    async def test_static_greeting_resizes_and_disappears_on_resume(self):
        self.app.animation_level = "none"
        history = [{"role": "user", "content": "An earlier question"}]
        save_session(self.app.session_path, history, workspace=self.app.workspace)
        async with self.app.run_test(size=(84, 26)) as pilot:
            portrait = self.app.query_one(GreetingPortrait)
            large_size = portrait.pixel_size()
            self.assertEqual(portrait.render(), portrait_frame(large_size, False, portrait.background_colors[1].rgb))
            await pilot.resize_terminal(55, 19)
            await pilot.pause()
            self.assertLess(portrait.pixel_size(), large_size)
            self.assertEqual(portrait.render(), portrait_frame(portrait.pixel_size(), False, portrait.background_colors[1].rgb))
            await pilot.resize_terminal(33, 12)
            await pilot.pause(0.4)
            self.assertFalse(portrait.lowered)
            self.assertEqual(portrait.render().plain, "")
            await pilot.resize_terminal(84, 26)
            await pilot.press("slash", "c", "o", "n", "enter")
            await self.app.workers.wait_for_complete()
            await pilot.press("escape")
            self.assertIs(self.app.query_one(GreetingPortrait), portrait)
            self.app.restore_session(self.app.session_path)
            await pilot.pause()
            self.assertFalse(self.app.query(GreetingPortrait))
            self.assertEqual(self.app.conversation_history, history)

    async def test_opening_menus_preserve_portrait_position_and_size(self):
        self.app.animation_level = "none"
        async with self.app.run_test(size=(84, 26)) as pilot:
            portrait = self.app.query_one(GreetingPortrait)
            editor = self.app.query_one(PromptEditor)
            menu = self.app.query_one(CommandMenu)
            region = portrait.region
            size = portrait.pixel_size()
            self.assertGreater(size, 0)
            for trigger, prefix in [("slash", "m"), ("dollar_sign", "u")]:
                editor.load_text("")
                await pilot.press(trigger)
                await self.app.workers.wait_for_complete()
                await pilot.pause()
                for key in (None, prefix, "escape"):
                    if key is not None:
                        await pilot.press(key)
                    self.assertEqual(menu.display, key != "escape")
                    if menu.display:
                        widget, _ = self.app.screen.get_widget_at(menu.region.x + 2, menu.region.y)
                        self.assertIs(widget, menu)
                    self.assertEqual(portrait.region, region)
                    self.assertEqual(portrait.pixel_size(), size)

    def test_idle_motion_preserves_dimensions_and_transparent_corners(self):
        for size in PORTRAIT_SIZES:
            first = portrait_frame(size, False, (20, 20, 20))
            lowered = portrait_frame(size, True, (20, 20, 20))
            self.assertNotEqual(first, lowered)
            for frame in (first, lowered):
                rows = frame.plain.splitlines()
                self.assertEqual(len(rows), size // 2)
                self.assertTrue(all(len(row) == size for row in rows))
                self.assertEqual(rows[0][0], " ")
                self.assertEqual(rows[-1][-1], " ")

    def test_theme_blend_respects_edge_alpha_and_fades_the_shoulders(self):
        from PIL import Image
        from rich.console import Console

        sprite = Image.new("RGBA", (10, 10), (200, 200, 200, 255))
        sprite.putpixel((0, 0), (200, 200, 200, 64))
        portrait_frame.cache_clear()
        self.addCleanup(portrait_frame.cache_clear)
        with patch("agent_core.greeting.portrait_image", return_value=sprite):
            for background in (10, 250):
                backdrop = (background,) * 3
                frame = portrait_frame(12, False, backdrop)
                # The first cell row uses lower blocks because the top padding is empty
                console = Console()
                edge = frame.get_style_at_offset(console, 1).color.triplet.red
                face = frame.get_style_at_offset(console, 5).color.triplet.red
                shoulder = frame.get_style_at_offset(console, 5 * 13 + 5).color.triplet.red
                self.assertLess(abs(edge - background), abs(face - background))
                self.assertLess(abs(shoulder - background), abs(face - background))
                self.assertLess(abs(face - background), abs(200 - background))


if __name__ == "__main__":
    unittest.main()
