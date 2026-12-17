"""Check asynchronous image paste without accessing the real clipboard"""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from textual.events import Paste
from textual.widgets.text_area import Selection

from agent_core import prompt_editor
from agent_core.image_attachments import save_image_bytes
from tests.check_image_validation import image_bytes
from tests.check_prompt_image_markers import MarkerEditorApp


class PromptImagePasteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "attachments"
        self.data = image_bytes()
        self.app = MarkerEditorApp()
        self.pilot = await self.enterAsyncContext(self.app.run_test())
        self.editor = self.app.query_one(prompt_editor.PromptEditor)
        read_patch = patch.object(prompt_editor, "read_clipboard_image", return_value=self.data)
        self.read = read_patch.start()
        self.addCleanup(read_patch.stop)
        save_patch = patch.object(prompt_editor, "save_image_bytes", side_effect=self.store_image)
        self.save = save_patch.start()
        self.addCleanup(save_patch.stop)
        notice_patch = patch.object(self.editor, "notify")
        self.notice = notice_patch.start()
        self.addCleanup(notice_patch.stop)

    def store_image(self, data):
        return save_image_bytes(data, attachment_dir=self.directory)

    async def finish_paste(self):
        await self.app.workers.wait_for_complete()
        await self.pilot.pause()
        self.assertFalse(self.editor.paste_pending)

    async def wait_started(self, started):
        async with asyncio.timeout(2):
            while not started.is_set():
                await asyncio.sleep(0.01)

    def delayed_read(self):
        started = Event()
        release = Event()
        self.addCleanup(release.set)

        def read():
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test clipboard did not finish")
            return self.data

        self.read.side_effect = read
        return started, release

    async def test_ctrl_v_stores_image_and_replaces_selection_without_submitting(self):
        self.editor.load_text("Explain this please")
        self.editor.selection = Selection((0, 8), (0, 12))
        await self.pilot.press("ctrl+v")
        await self.finish_paste()
        self.assertEqual(self.editor.text, "Explain [Image 1] please")
        attachment = self.editor.get_attachments()[0]
        self.assertEqual((self.directory / attachment["id"]).read_bytes(), self.data)
        self.assertEqual(attachment["label"], "[Image 1]")
        self.assertEqual(self.app.submissions, [])
        self.assertIs(self.app.focused, self.editor)

    async def test_two_pastes_have_distinct_ids_and_undo_redo_keeps_files(self):
        for _ in range(2):
            await self.pilot.press("ctrl+v")
            await self.finish_paste()
        attachments = self.editor.get_attachments()
        self.assertEqual(self.editor.text, "[Image 1][Image 2]")
        self.assertNotEqual(attachments[0]["id"], attachments[1]["id"])
        self.editor.undo()
        self.assertEqual(len(self.editor.get_attachments()), 1)
        self.editor.redo()
        self.assertEqual(self.editor.get_attachments(), attachments)
        self.assertEqual(len(list(self.directory.iterdir())), 2)

    async def test_no_image_leaves_draft_and_selection_unchanged(self):
        self.read.return_value = None
        self.editor.load_text("Keep this")
        self.editor.select_all()
        selected = self.editor.selection
        self.editor.action_paste_image()
        await self.finish_paste()
        self.assertEqual(self.editor.text, "Keep this")
        self.assertEqual(self.editor.selection, selected)
        self.save.assert_not_called()
        self.notice.assert_called_once()

    async def test_read_errors_preserve_draft_and_allow_retry(self):
        for error in (OSError("missing reader"), ValueError("invalid image"), TimeoutError("timeout")):
            with self.subTest(error=type(error).__name__):
                self.read.side_effect = error
                self.editor.action_paste_image()
                await self.finish_paste()
                self.assertEqual(self.editor.text, "")
                self.assertEqual(self.editor.get_attachments(), [])
        self.save.assert_not_called()
        self.read.side_effect = None
        self.editor.action_paste_image()
        await self.finish_paste()
        self.assertEqual(self.editor.text, "[Image 1]")

    async def test_failed_storage_does_not_insert_marker(self):
        self.save.side_effect = OSError("storage full")
        self.editor.action_paste_image()
        await self.finish_paste()
        self.assertEqual(self.editor.text, "")
        self.assertEqual(self.editor.get_attachments(), [])
        self.assertEqual(self.editor.next_image_number, 1)

    async def test_fifth_image_does_not_consume_storage_but_selection_can_replace_one(self):
        for _ in range(4):
            self.editor.action_paste_image()
            await self.finish_paste()
        self.save.reset_mock()
        self.editor.action_paste_image()
        await self.finish_paste()
        self.save.assert_not_called()
        self.assertEqual(len(list(self.directory.iterdir())), 4)
        self.editor.selection = Selection((0, 1), (0, 3))
        self.editor.action_paste_image()
        await self.finish_paste()
        self.save.assert_called_once()
        self.assertEqual(self.editor.text, "[Image 5][Image 2][Image 3][Image 4]")

    async def test_disabled_and_read_only_editors_do_not_read_clipboard(self):
        self.editor.disabled = True
        self.editor.action_paste_image()
        self.editor.disabled = False
        self.editor.read_only = True
        self.editor.action_paste_image()
        self.read.assert_not_called()
        self.assertFalse(self.editor.paste_pending)

    async def test_pending_paste_blocks_duplicate_reads_and_enter_but_not_text_editing(self):
        started, release = self.delayed_read()
        self.editor.action_paste_image()
        await self.wait_started(started)
        await self.pilot.press("ctrl+v", "enter", "X")
        self.assertEqual(self.app.submissions, [])
        self.assertEqual(self.editor.text, "X")
        self.assertEqual(self.read.call_count, 1)
        release.set()
        await self.finish_paste()
        self.save.assert_not_called()
        self.assertEqual(self.editor.text, "X")

    async def test_cursor_move_during_read_does_not_insert_at_a_new_position(self):
        self.editor.load_text("abc")
        started, release = self.delayed_read()
        self.editor.action_paste_image()
        await self.wait_started(started)
        self.editor.move_cursor((0, 2))
        release.set()
        await self.finish_paste()
        self.assertEqual(self.editor.text, "abc")
        self.save.assert_not_called()

    async def test_edit_then_undo_still_invalidates_pending_paste(self):
        started, release = self.delayed_read()
        self.editor.action_paste_image()
        await self.wait_started(started)
        self.editor.insert("temporary", maintain_selection_offset=False)
        self.editor.undo()
        self.assertEqual(self.editor.text, "")
        release.set()
        await self.finish_paste()
        self.save.assert_not_called()

    async def test_new_draft_with_same_text_invalidates_pending_paste(self):
        started, release = self.delayed_read()
        self.editor.action_paste_image()
        await self.wait_started(started)
        self.editor.load_text("")
        release.set()
        await self.finish_paste()
        self.save.assert_not_called()

    async def test_disabled_editor_discards_completed_read(self):
        started, release = self.delayed_read()
        self.editor.action_paste_image()
        await self.wait_started(started)
        self.editor.disabled = True
        release.set()
        await self.finish_paste()
        self.save.assert_not_called()
        self.assertEqual(self.editor.text, "")

    async def test_draft_change_during_storage_does_not_attach_to_new_draft(self):
        started = Event()
        release = Event()
        self.addCleanup(release.set)

        def save(data):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test storage did not finish")
            return self.store_image(data)

        self.save.side_effect = save
        self.editor.action_paste_image()
        await self.wait_started(started)
        self.editor.load_text("New draft")
        release.set()
        await self.finish_paste()
        self.assertEqual(self.editor.text, "New draft")
        self.assertEqual(self.editor.get_attachments(), [])
        self.assertEqual(len(list(self.directory.iterdir())), 1)

    async def test_terminal_text_paste_remains_literal(self):
        text = "first\n[Image 1]\nlast"
        self.app.post_message(Paste(text))
        await self.pilot.pause()
        self.assertEqual(self.editor.text, text)
        self.assertEqual(self.editor.get_attachments(), [])
        self.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
