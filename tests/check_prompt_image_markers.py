"""Exercise attachment markers in the prompt editor without clipboard access"""

import unittest

from textual.app import App, ComposeResult
from textual.events import Paste
from textual.widgets.text_area import Selection

from agent_core.prompt_editor import PromptEditor


class MarkerEditorApp(App):
    def __init__(self):
        super().__init__()
        self.submissions = []

    def compose(self) -> ComposeResult:
        yield PromptEditor()

    def on_mount(self):
        self.query_one(PromptEditor).focus()

    def on_prompt_editor_submitted(self, event):
        self.submissions.append(event)


class PromptImageMarkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = MarkerEditorApp()
        self.pilot = await self.enterAsyncContext(self.app.run_test())
        self.editor = self.app.query_one(PromptEditor)

    def attach(self, name="first"):
        attachment = {"id": f"image-{name}.png", "name": "clipboard.png"}
        self.editor.insert_image(attachment)
        return attachment

    async def test_skill_prefix_and_undo_preserve_image(self):
        self.attach()
        attachments = self.editor.get_attachments()
        self.editor.insert_chosen_skill("research")
        self.assertEqual(self.editor.text, "$research\n[Image 1]")
        self.assertEqual(self.editor.get_attachments(), attachments)
        await self.pilot.press("ctrl+z")
        self.assertEqual(self.editor.text, "[Image 1]")
        self.assertEqual(self.editor.get_attachments(), attachments)

    async def test_insertion_replaces_selection_and_keeps_metadata_separate(self):
        self.editor.load_text("Explain this please")
        self.editor.selection = Selection((0, 8), (0, 12))
        attachment = self.attach()
        self.assertEqual(self.editor.text, "Explain [Image 1] please")
        self.assertEqual(self.editor.cursor_location, (0, 17))
        self.assertEqual(self.editor.get_attachments(), [{**attachment, "label": "[Image 1]"}])

    async def test_manual_labels_and_text_paste_do_not_attach_images(self):
        self.app.post_message(Paste("[Image 1]"))
        await self.pilot.pause()
        self.assertEqual(self.editor.get_attachments(), [])
        self.attach()
        self.assertEqual(len(self.editor.get_attachments()), 1)

    async def test_backspace_and_delete_remove_whole_marker(self):
        for key, location in (("backspace", (0, 9)), ("delete", (0, 0))):
            with self.subTest(key=key):
                self.editor.load_text("")
                self.attach()
                self.editor.move_cursor(location)
                await self.pilot.press(key)
                self.assertEqual(self.editor.text, "")
                self.assertEqual(self.editor.get_attachments(), [])
                await self.pilot.press("ctrl+z")
                self.assertEqual(self.editor.text, "[Image 1]")
                self.assertEqual(len(self.editor.get_attachments()), 1)

    async def test_typing_inside_marker_moves_text_after_it(self):
        self.attach()
        self.editor.move_cursor((0, 3))
        await self.pilot.press("X")
        self.assertEqual(self.editor.text, "[Image 1]X")
        self.assertEqual(self.editor.get_attachments()[0]["label"], "[Image 1]")

    async def test_paste_over_partial_marker_can_be_undone_and_redone(self):
        self.attach()
        self.editor.selection = Selection((0, 2), (0, 5))
        self.app.post_message(Paste("new\ntext"))
        await self.pilot.pause()
        self.assertEqual(self.editor.text, "new\ntext")
        self.assertEqual(self.editor.get_attachments(), [])
        self.editor.undo()
        self.assertEqual(self.editor.text, "[Image 1]")
        self.assertEqual(len(self.editor.get_attachments()), 1)
        self.editor.redo()
        self.assertEqual(self.editor.text, "new\ntext")
        self.assertEqual(self.editor.get_attachments(), [])

    async def test_submission_copies_attachments_before_draft_is_cleared(self):
        original = self.attach()
        await self.pilot.press("enter")
        self.assertEqual(len(self.app.submissions), 1)
        submitted = self.app.submissions[0]
        self.editor.load_text("")
        original["id"] = "changed"
        self.assertEqual(submitted.text, "[Image 1]")
        self.assertEqual(submitted.attachments[0]["id"], "image-first.png")
        self.assertEqual(submitted.attachments[0]["label"], "[Image 1]")

    async def test_new_draft_clears_markers_undo_history_and_numbering(self):
        self.attach()
        self.editor.load_text("[Image 1]")
        self.editor.undo()
        self.assertEqual(self.editor.text, "[Image 1]")
        self.assertEqual(self.editor.get_attachments(), [])
        self.editor.load_text("")
        self.attach()
        self.assertEqual(self.editor.text, "[Image 1]")

    async def test_order_follows_marker_positions_and_labels_are_not_renumbered(self):
        self.attach("first")
        self.editor.move_cursor((0, 0))
        self.attach("second")
        attachments = self.editor.get_attachments()
        self.assertEqual([item["id"] for item in attachments], ["image-second.png", "image-first.png"])
        self.assertEqual([item["label"] for item in attachments], ["[Image 2]", "[Image 1]"])
        self.editor.select_all()
        self.editor.delete(*self.editor.selection)
        self.attach("third")
        self.assertEqual(self.editor.text, "[Image 3]")

    async def test_snapshot_changes_cannot_mutate_editor_metadata(self):
        self.attach()
        attachments = self.editor.get_attachments()
        attachments[0]["id"] = "changed"
        attachments.clear()
        self.assertEqual(self.editor.get_attachments()[0]["id"], "image-first.png")

    async def test_four_images_and_replacing_selected_image(self):
        for number in range(4):
            self.attach(str(number))
        before = self.editor.text
        with self.assertRaises(ValueError):
            self.attach("extra")
        self.assertEqual(self.editor.text, before)
        self.editor.selection = Selection((0, 1), (0, 2))
        self.attach("replacement")
        self.assertEqual(self.editor.text, "[Image 5][Image 2][Image 3][Image 4]")
        self.assertEqual(len(self.editor.get_attachments()), 4)

    async def test_disabled_and_read_only_editors_do_not_accept_images(self):
        self.editor.read_only = True
        self.attach()
        self.editor.read_only = False
        self.editor.disabled = True
        self.attach()
        self.assertEqual(self.editor.text, "")
        self.assertEqual(self.editor.get_attachments(), [])

    async def test_cut_then_text_paste_does_not_recreate_attachment(self):
        self.attach()
        self.editor.select_all()
        self.editor.action_cut()
        self.assertEqual(self.editor.get_attachments(), [])
        self.editor.action_paste()
        self.assertEqual(self.editor.text, "[Image 1]")
        self.assertEqual(self.editor.get_attachments(), [])
        self.editor.undo()
        self.editor.undo()
        self.assertEqual(self.editor.text, "[Image 1]")
        self.assertEqual(len(self.editor.get_attachments()), 1)

    async def test_old_text_only_submission_constructor_remains_valid(self):
        event = PromptEditor.Submitted("Hello")
        self.assertEqual(event.text, "Hello")
        self.assertEqual(event.attachments, [])


if __name__ == "__main__":
    unittest.main()
