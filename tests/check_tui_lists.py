""" Checks for the terminal app's lists: one-line rows, the skill filter and the conversation list """

import asyncio
from datetime import datetime
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.app import App
from textual.widgets import Input, OptionList, Static

from agent_core.approval_screen import ShellApprovalScreen
from agent_core.list_rows import list_row, name_column_width
from agent_core.memory.session import save_session
from agent_core.session_picker import SessionPicker, when_label
from agent_core.skill_picker import SkillPicker, matching_skills, skill_options
from agent_core.skills import Skill
from agent_core.tui import OceanusApp


async def until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


def skill(name: str, description: str) -> Skill:
    return Skill(name=name, description=description, path=Path(f"/skills/{name}/SKILL.md"), body="")


CATALOG = [
    skill("imagegen", "Generate or edit raster images.\nUse for photos and sprites."),
    skill("unslop", "Remove common AI writing patterns."),
    skill("teach", "Teach the user a new skill or concept."),
]


class RowTests(unittest.TestCase):

    def test_names_line_up_and_descriptions_stay_on_one_line(self):
        width = name_column_width(["$imagegen", "$unslop"])
        self.assertEqual(width, len("$imagegen") + 2)
        row = list_row("$unslop", "Remove common\n  AI writing.", width=width)
        self.assertEqual(row.plain, "$unslop    Remove common AI writing.")

    def test_a_long_name_is_cut_so_descriptions_stay_lined_up(self):
        width = name_column_width(["a" * 40])
        self.assertEqual(width, 26)
        row = list_row("a" * 40, "next", width=width)
        self.assertEqual(row.plain.index("next"), 26)
        self.assertIn("…", row.plain)

    def test_skill_rows_and_duplicates(self):
        duplicate = [*CATALOG, skill("unslop", "Another copy.")]
        options = skill_options(duplicate, ["A skill folder couldn't be read"])
        texts = [str(option.prompt) for option in options]
        self.assertTrue(texts[0].startswith("$imagegen  "))
        # Two skills named unslop can't be chosen, and say which file to rename
        unslop_rows = [option for option in options if "$unslop" in str(option.prompt)]
        self.assertTrue(all(option.disabled for option in unslop_rows))
        self.assertIn("Rename one of them", str(unslop_rows[0].prompt))
        self.assertTrue(options[-1].disabled)

    def test_the_filter_matches_every_word_in_the_name_or_description(self):
        self.assertEqual([found.name for found in matching_skills(CATALOG, "photo")], ["imagegen"])
        self.assertEqual([found.name for found in matching_skills(CATALOG, "TEACH concept")], ["teach"])
        self.assertEqual(matching_skills(CATALOG, "teach photo"), [])
        self.assertEqual(len(matching_skills(CATALOG, "  ")), 3)

    def test_save_times_read_the_way_people_say_them(self):
        now = datetime(2026, 12, 8, 20, 0)
        self.assertEqual(when_label(datetime(2026, 12, 8, 18, 12).timestamp(), now), "Today 18:12")
        self.assertEqual(when_label(datetime(2026, 12, 7, 9, 5).timestamp(), now), "Yesterday 09:05")
        self.assertEqual(when_label(datetime(2026, 12, 3, 14, 2).timestamp(), now), "Thu 14:02")
        self.assertEqual(when_label(datetime(2026, 11, 19, 8, 0).timestamp(), now), "Nov 19")
        self.assertEqual(when_label(datetime(2025, 11, 19, 8, 0).timestamp(), now), "2025-11-19")


class PickerApp(App):
    """ Opens one picker and keeps what it returns """

    def __init__(self, picker):
        super().__init__()
        self.picker = picker
        self.result = "not closed"

    def on_mount(self):
        self.push_screen(self.picker, self.keep)

    def keep(self, value):
        self.result = value


class SkillPickerTests(unittest.IsolatedAsyncioTestCase):

    async def test_typing_filters_and_the_strip_shows_the_whole_description(self):
        with patch("agent_core.skill_picker.discover_skills", return_value=(CATALOG, [])):
            app = PickerApp(SkillPicker())
            async with app.run_test(size=(90, 30)) as pilot:
                picker = app.picker
                options = picker.query_one(OptionList)
                await until(lambda: options.option_count == 3)
                # The filter box has the keyboard, and the arrows still move the list
                self.assertIsInstance(app.focused, Input)
                await pilot.press("down")
                detail = picker.query_one("#skill-detail", Static)
                self.assertEqual(str(detail.render()), "Remove common AI writing patterns.")
                for key in "photo":
                    await pilot.press(key)
                self.assertEqual(options.option_count, 1)
                self.assertIn("Use for photos and sprites.", str(detail.render()))
                await pilot.press("enter")
                self.assertEqual(app.result, "imagegen")

    async def test_nothing_matching_leaves_nothing_to_choose(self):
        with patch("agent_core.skill_picker.discover_skills", return_value=(CATALOG, [])):
            app = PickerApp(SkillPicker())
            async with app.run_test(size=(90, 30)) as pilot:
                options = app.picker.query_one(OptionList)
                await until(lambda: options.option_count == 3)
                for key in "zzz":
                    await pilot.press(key)
                self.assertEqual(options.option_count, 0)
                self.assertEqual(str(app.picker.query_one("#skill-detail", Static).render()), "")
                await pilot.press("enter")
                self.assertEqual(app.result, "not closed")


class SessionPickerTests(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.game = self.directory / "game"
        self.first = self.directory / "session-a.json"
        self.second = self.directory / "session-b.json"
        self.elsewhere = self.directory / "session-c.json"
        history = [{"role": "user", "content": "Make a new level\nfor the game"}, {"role": "assistant", "content": "Done."}]
        save_session(self.first, history, workspace=self.game)
        save_session(self.second, [{"role": "user", "content": "Plan the week"}], workspace=self.game)
        save_session(self.elsewhere, [{"role": "user", "content": "Another project"}], workspace=self.directory)
        (self.directory / "broken.json").write_text("{")
        # The first file is the newer one
        os.utime(self.second, (1_700_000_000, 1_700_000_000))

    async def test_list_shows_only_this_folders_conversations_by_first_prompt(self):
        app = PickerApp(SessionPicker(directory=self.directory, workspace=self.game))
        async with app.run_test(size=(100, 30)) as pilot:
            picker = app.picker
            await picker.workers.wait_for_complete()
            await pilot.pause()
            options = picker.query_one(OptionList)
            # The other folder's conversation and the damaged file are left out
            self.assertEqual(picker.paths, [self.first, self.second])
            self.assertEqual(options.highlighted, 0)
            rows = [str(options.get_option_at_index(index).prompt) for index in range(2)]
            self.assertTrue(rows[0].startswith("Today "))
            self.assertIn("Make a new level for the game", rows[0])
            self.assertNotIn("session-a.json", rows[0])
            detail = str(picker.query_one("#session-detail", Static).render())
            self.assertIn("2 messages in", detail)
            self.assertIn(str(self.game), detail)
            await pilot.press("down")
            detail = str(picker.query_one("#session-detail", Static).render())
            self.assertIn("1 message in", detail)
            await pilot.press("enter")
            self.assertEqual(app.result, self.second)


class StatusLineTests(unittest.IsolatedAsyncioTestCase):

    async def test_controls_read_as_one_line_and_open_lists_stay_on_screen(self):
        models = [f"model-{index}:7b" for index in range(10)]
        with patch("agent_core.tui.list_ollama_models", return_value=models), \
                patch("agent_core.reasoning_selector.ollama_reasoning_modes", return_value=[]):
            app = OceanusApp()
            async with app.run_test(size=(110, 36)) as pilot:
                await pilot.pause(0.3)
                # No arrows, and each part is only as wide as its text plus its padding
                for arrow in app.query("#model-controls .arrow"):
                    self.assertFalse(arrow.display)
                model_label = app.query_one("#model-select SelectCurrent #label", Static)
                self.assertEqual(str(model_label.render()), "model-0:7b")
                self.assertEqual(model_label.size.width, len("model-0:7b"))
                await app.invoke_prompt_command("model")
                await pilot.pause()
                overlay = app.query_one("#model-select SelectOverlay")
                # Wide enough for long model names, but not across the whole screen
                self.assertGreaterEqual(overlay.region.width, 32)
                self.assertLessEqual(overlay.region.width, 60)
                self.assertTrue(app.screen.region.contains_region(overlay.region))


    async def test_a_long_model_name_gives_way_so_every_setting_stays_visible(self):
        long_name = "hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M"
        with patch("agent_core.tui.list_ollama_models", return_value=[long_name]), \
                patch("agent_core.reasoning_selector.ollama_reasoning_modes", return_value=[]):
            app = OceanusApp()
            async with app.run_test(size=(90, 30)) as pilot:
                await pilot.pause(0.3)
                row = app.query_one("#model-controls")
                for control in app.query("#model-controls Select"):
                    self.assertTrue(row.region.contains_region(control.region), control.id)
                label = app.query_one("#model-select SelectCurrent #label", Static)
                self.assertTrue(label.render_line(0).text.rstrip().endswith("…"))


class DialogSizeTests(unittest.IsolatedAsyncioTestCase):

    async def test_a_short_dialog_fits_its_content_with_the_command_first(self):
        app = PickerApp(ShellApprovalScreen("ls -la", "/home/me/project"))
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            dialog = app.picker.query_one("#shell-dialog")
            self.assertLess(dialog.region.height, 25)
            details = [str(widget.content) for widget in app.picker.query("#shell-details Static")]
            self.assertEqual(details[0], "ls -la")
            self.assertTrue(dialog.region.contains_region(app.picker.query_one("#approve").region))

    async def test_long_details_scroll_and_the_buttons_stay_inside_the_dialog(self):
        command = "\n".join(f"echo line {number}" for number in range(80))
        app = PickerApp(ShellApprovalScreen(command, "/home/me/project"))
        async with app.run_test(size=(60, 20)) as pilot:
            await pilot.pause()
            dialog = app.picker.query_one("#shell-dialog")
            for button in ("#deny", "#approve"):
                region = app.picker.query_one(button).region
                self.assertTrue(dialog.region.contains_region(region))
                # Half a row of button above and below the label
                self.assertEqual(region.height, 3)

    async def test_the_keyboard_scrolls_the_details_while_the_buttons_keep_the_focus(self):
        command = "\n".join(f"echo line {number}" for number in range(80))
        app = PickerApp(ShellApprovalScreen(command, "/home/me/project"))
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            details = app.picker.query_one("#shell-details")
            deny = app.picker.query_one("#deny")
            self.assertTrue(deny.has_focus)
            await pilot.press("down", "down")
            self.assertEqual(details.scroll_y, 2)
            await pilot.press("up")
            self.assertEqual(details.scroll_y, 1)
            await pilot.press("pagedown")
            self.assertGreater(details.scroll_y, 5)
            await pilot.press("end")
            self.assertEqual(details.scroll_y, details.max_scroll_y)
            await pilot.press("pageup", "home")
            self.assertEqual(details.scroll_y, 0)
            # Scrolling never answers the dialog, and the keys for answering still work
            self.assertTrue(deny.has_focus)
            self.assertEqual(app.result, "not closed")
            await pilot.press("n")
            self.assertIs(app.result, False)


if __name__ == "__main__":
    unittest.main()
