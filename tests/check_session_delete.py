""" Checks for deleting saved conversations, from the file level up to the picker """

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.widgets import OptionList, Static

from agent_core.memory.session import save_session
from agent_core.memory.session_delete import delete_session
from agent_core.prompt_editor import PromptEditor
from agent_core.session_picker import SessionPicker
from agent_core.tui import OceanusApp


def conversation(text, image=None):
    """ A short saved conversation, optionally with one pasted image """
    message = {"role": "user", "content": text}
    if image is not None:
        message["attachments"] = [{"id": image, "label": "[Image 1]"}]
    return [message]


class DeleteFileTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory())) / "sessions"
        self.attachments = self.directory / "attachments"
        self.attachments.mkdir(parents=True)

    def save(self, name, history):
        path = self.directory / name
        save_session(path, history)
        return path

    def add_image(self, name):
        (self.attachments / name).write_bytes(b"picture")
        return self.attachments / name

    def test_deletes_the_file_and_images_only_it_used(self):
        own = self.add_image("image-own1.png")
        shared = self.add_image("image-shared1.png")
        target = self.save("session-a.json", conversation("one", "image-own1.png") + conversation("two", "image-shared1.png"))
        self.save("session-b.json", conversation("copy", "image-shared1.png"))
        self.assertEqual(delete_session(target, self.directory), 1)
        self.assertFalse(target.exists())
        self.assertFalse(own.exists())
        # Another conversation still uses this one
        self.assertTrue(shared.exists())

    def test_mentioned_but_missing_image_is_fine(self):
        target = self.save("session-a.json", conversation("one", "image-gone1.png"))
        self.assertEqual(delete_session(target, self.directory), 0)
        self.assertFalse(target.exists())

    def test_unreadable_other_conversation_keeps_the_images(self):
        if os.geteuid() == 0:
            self.skipTest("root can read files without permission")
        image = self.add_image("image-own1.png")
        target = self.save("session-a.json", conversation("one", "image-own1.png"))
        other = self.save("session-b.json", conversation("other"))
        other.chmod(0)
        self.addCleanup(other.chmod, 0o600)
        self.assertEqual(delete_session(target, self.directory), 0)
        self.assertTrue(image.exists())

    def test_refuses_files_that_are_not_conversations_in_the_folder(self):
        outside = Path(self.enterContext(TemporaryDirectory())) / "session-x.json"
        save_session(outside, conversation("outside"))
        notes = self.directory / "notes.json"
        notes.write_text("[]")
        real = self.save("session-real.json", conversation("real"))
        link = self.directory / "session-link.json"
        link.symlink_to(real)
        for path in (outside, notes, link, self.directory / "session-missing.json"):
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                delete_session(path, self.directory)
        self.assertTrue(outside.exists())
        self.assertTrue(notes.exists())
        self.assertTrue(real.exists())


class PickerDeleteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.project = self.root / "project"
        self.project.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.project)
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.enterContext(patch("agent_core.tui.run_agent"))
        self.directory = self.root / "sessions"
        self.directory.mkdir()
        self.older = self.directory / "session-older.json"
        self.newer = self.directory / "session-newer.json"
        save_session(self.older, conversation("Older task"), workspace=self.project, active_messages=conversation("Older task"))
        os.utime(self.older, (1, 1))
        save_session(self.newer, conversation("Newer task"), workspace=self.project, active_messages=conversation("Newer task"))
        self.app = OceanusApp()
        self.app.session_path = self.directory / "session-current.json"

    async def open_continue(self, pilot):
        editor = self.app.query_one(PromptEditor)
        editor.focus()
        editor.load_text("/continue")
        await pilot.press("enter")
        await self.app.workers.wait_for_complete()
        await pilot.pause()
        return self.app.screen

    def hint(self, picker):
        return str(picker.query_one("#session-hint", Static).render())

    async def test_delete_asks_first_and_y_deletes(self):
        async with self.app.run_test() as pilot:
            picker = await self.open_continue(pilot)
            self.assertIsInstance(picker, SessionPicker)
            self.assertEqual(picker.paths, [self.newer, self.older])
            await pilot.press("delete")
            self.assertIn("Delete this conversation", self.hint(picker))
            self.assertTrue(self.newer.exists())
            await pilot.press("y")
            await picker.workers.wait_for_complete()
            await pilot.pause()
            self.assertFalse(self.newer.exists())
            self.assertTrue(self.older.exists())
            self.assertEqual(picker.paths, [self.older])
            self.assertEqual(picker.query_one(OptionList).option_count, 1)
            self.assertIn("Deleted", self.hint(picker))
            # The list stays open for more
            self.assertIs(self.app.screen, picker)

    async def test_n_moving_and_escape_keep_the_conversation(self):
        async with self.app.run_test() as pilot:
            picker = await self.open_continue(pilot)
            await pilot.press("delete", "n")
            self.assertIsNone(picker.pending_delete)
            await pilot.press("delete", "down")
            self.assertIsNone(picker.pending_delete)
            await pilot.press("delete", "escape")
            # The first Esc only cancels the question
            self.assertIs(self.app.screen, picker)
            self.assertIsNone(picker.pending_delete)
            await pilot.press("y")
            await pilot.pause()
            self.assertTrue(self.newer.exists())
            self.assertTrue(self.older.exists())

    async def test_open_conversation_cannot_be_deleted(self):
        self.app.session_path = self.newer
        async with self.app.run_test() as pilot:
            picker = await self.open_continue(pilot)
            await pilot.press("delete")
            self.assertIn("open now", self.hint(picker))
            await pilot.press("y")
            await pilot.pause()
            self.assertTrue(self.newer.exists())


if __name__ == "__main__":
    unittest.main()
