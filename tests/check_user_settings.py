""" Checks for remembered settings and the /thinking command """

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.prompt_editor import PromptEditor
from agent_core.streamed_reply import StreamedReply, ThinkingBlock
from agent_core.tui import OceanusApp
from agent_core.user_settings import load_settings, save_setting, settings_path


class ScratchHomeTestCase:
    """ Points the home folder at an empty scratch folder for each test """

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.home)}))
        self.file = self.home / ".oceanus" / "settings.json"

    def write_file(self, text):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(text)


class SettingsFileTests(ScratchHomeTestCase, unittest.TestCase):
    def test_path_follows_the_home_folder(self):
        self.assertEqual(settings_path(), self.file)

    def test_missing_file_gives_the_defaults(self):
        self.assertEqual(load_settings(), ({"expand_thinking": False}, None))

    def test_saved_value_is_read_back(self):
        save_setting("expand_thinking", True)
        self.assertEqual(load_settings(), ({"expand_thinking": True}, None))
        # Only the settings file is left, no temporary files
        self.assertEqual([path.name for path in self.file.parent.iterdir()], ["settings.json"])

    def test_saving_keeps_other_entries(self):
        self.write_file(json.dumps({"something_later": 3, "expand_thinking": False}))
        save_setting("expand_thinking", True)
        self.assertEqual(json.loads(self.file.read_text()), {"something_later": 3, "expand_thinking": True})

    def test_wrong_types_keep_the_default(self):
        for value in ("yes", 1, None, [True]):
            with self.subTest(value=value):
                self.write_file(json.dumps({"expand_thinking": value}))
                self.assertEqual(load_settings(), ({"expand_thinking": False}, None))

    def test_broken_file_gives_defaults_and_a_warning(self):
        for text in ("{not json", "[true]"):
            with self.subTest(text=text):
                self.write_file(text)
                settings, warning = load_settings()
                self.assertEqual(settings, {"expand_thinking": False})
                self.assertIn("Couldn't read", warning)
                self.assertIn("Using the default settings", warning)

    def test_saving_replaces_a_broken_file(self):
        self.write_file("{not json")
        save_setting("expand_thinking", True)
        self.assertEqual(json.loads(self.file.read_text()), {"expand_thinking": True})

    def test_unknown_names_and_wrong_types_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown setting"):
            save_setting("colour", "blue")
        with self.assertRaisesRegex(ValueError, "must be bool"):
            save_setting("expand_thinking", 1)
        self.assertFalse(self.file.exists())


class ThinkingCommandTests(ScratchHomeTestCase, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        self.project = self.home / "project"
        self.project.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.project)
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.enterContext(patch("agent_core.tui.run_agent", return_value="Done."))

    def make_app(self):
        app = OceanusApp()
        app.session_path = self.home / "session.json"
        self.notices = []
        app.notify = lambda message, **options: self.notices.append((message, options.get("severity")))
        return app

    async def run_command(self, app, pilot, text):
        editor = app.query_one(PromptEditor)
        editor.focus()
        editor.load_text(text)
        await pilot.press("enter")
        await pilot.pause()

    async def test_command_switches_saves_and_switches_back(self):
        app = self.make_app()
        async with app.run_test() as pilot:
            self.assertFalse(app.expand_thinking)
            await self.run_command(app, pilot, "/thinking")
            self.assertTrue(app.expand_thinking)
            self.assertEqual(load_settings()[0]["expand_thinking"], True)
            self.assertIn(("Thinking blocks now start open.", None), self.notices)
            await self.run_command(app, pilot, "/thinking")
            self.assertFalse(app.expand_thinking)
            self.assertEqual(load_settings()[0]["expand_thinking"], False)
            self.assertIn(("Thinking blocks now start folded.", None), self.notices)

    async def test_next_launch_starts_with_the_saved_choice(self):
        save_setting("expand_thinking", True)
        app = self.make_app()
        async with app.run_test() as pilot:
            self.assertTrue(app.expand_thinking)
            # A new block uses the remembered choice
            reply = StreamedReply(expand_thinking=app.expand_thinking, saved_thinking="Saved thought.")
            app.mount_entry(reply)
            await pilot.pause()
            self.assertFalse(reply.query_one(ThinkingBlock).collapsed)

    async def test_failed_save_still_switches_for_this_session(self):
        # A file where the folder should be makes saving fail
        (self.home / ".oceanus").write_text("not a folder")
        app = self.make_app()
        async with app.run_test() as pilot:
            await self.run_command(app, pilot, "/thinking")
            self.assertTrue(app.expand_thinking)
            message, severity = self.notices[-1]
            self.assertIn("until Oceanus closes", message)
            self.assertEqual(severity, "warning")

    async def test_broken_file_warns_at_start(self):
        self.write_file("{not json")
        app = self.make_app()
        async with app.run_test() as pilot:
            await pilot.pause()
            self.assertFalse(app.expand_thinking)
            message, severity = self.notices[0]
            self.assertIn("settings.json", message)
            self.assertEqual(severity, "warning")


if __name__ == "__main__":
    unittest.main()
