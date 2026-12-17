"""Check marker edits and native Textual undo without using the clipboard"""

from copy import deepcopy
import unittest

from textual.app import App, ComposeResult
from textual.widgets import TextArea
from textual.widgets.text_area import Edit

from agent_core.prompt_image_edit import PromptEdit


class MarkerTestApp(App):
    def compose(self) -> ComposeResult:
        yield TextArea()


class PromptImageEditTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = MarkerTestApp()
        self.pilot = await self.enterAsyncContext(self.app.run_test())
        self.editor = self.app.query_one(TextArea)
        self.editor.image_markers = []

    def change(self, text, start, end=None, attachment=None):
        if end is None:
            end = start
        document = self.editor.document
        begin = document.get_location_from_index(start)
        finish = document.get_location_from_index(end)
        edit = Edit(text, begin, finish, False)
        return self.editor.edit(PromptEdit(edit, attachment))

    def add_image(self, number=1, start=None, end=None):
        if start is None:
            start = len(self.editor.text)
        attachment = {"id": f"image-test{number}.png", "name": "clipboard.png"}
        self.change(f"[Image {number}]", start, end, attachment)
        return attachment

    def assert_markers(self, expected):
        actual = []
        for marker in self.editor.image_markers:
            actual.append((marker.start, marker.end, marker.attachment["id"]))
        self.assertEqual(actual, expected)

    async def test_image_insertion_and_typed_label_are_distinct(self):
        self.change("[Image 1] ", 0)
        self.assertEqual(self.editor.image_markers, [])
        self.add_image()
        self.assertEqual(self.editor.text, "[Image 1] [Image 1]")
        self.assert_markers([(10, 19, "image-test1.png")])

    async def test_edits_before_after_and_inside_marker_keep_it_intact(self):
        self.add_image()
        self.change("before ", 0)
        self.change(" after", 10)
        self.assertEqual(self.editor.text, "before [Image 1] after")
        self.assert_markers([(7, 16, "image-test1.png")])

    async def test_partial_deletion_removes_whole_marker_and_undo_restores_it(self):
        self.change("left  right", 0)
        self.add_image(start=5)
        self.change("", 8, 9)
        self.assertEqual(self.editor.text, "left  right")
        self.assertEqual(self.editor.image_markers, [])
        self.editor.undo()
        self.assertEqual(self.editor.text, "left [Image 1] right")
        self.assert_markers([(5, 14, "image-test1.png")])
        self.editor.redo()
        self.assertEqual(self.editor.text, "left  right")
        self.assertEqual(self.editor.image_markers, [])

    async def test_insertion_undo_redo_and_new_branch_do_not_restore_wrong_image(self):
        self.add_image()
        self.editor.undo()
        self.assertEqual(self.editor.text, "")
        self.assertEqual(self.editor.image_markers, [])
        self.editor.redo()
        self.assert_markers([(0, 9, "image-test1.png")])
        self.editor.undo()
        self.change("[Image 1]", 0)
        self.editor.redo()
        self.assertEqual(self.editor.text, "[Image 1]")
        self.assertEqual(self.editor.image_markers, [])

    async def test_replacement_spanning_multiple_markers_removes_both(self):
        self.add_image(1)
        self.change(" gap ", 9)
        self.add_image(2)
        self.change("replacement", 3, 18)
        self.assertEqual(self.editor.text, "replacement")
        self.assertEqual(self.editor.image_markers, [])
        self.editor.undo()
        self.assertEqual(self.editor.text, "[Image 1] gap [Image 2]")
        self.assertEqual(len(self.editor.image_markers), 2)

    async def test_markers_remain_in_document_order(self):
        self.add_image(1)
        self.add_image(2, start=0)
        self.assert_markers([(0, 9, "image-test2.png"), (9, 18, "image-test1.png")])

    async def test_newlines_unicode_and_reversed_selection_keep_offsets_correct(self):
        self.change("ä🐙\n", 0)
        self.add_image()
        self.change("more\n", 0)
        self.assert_markers([(8, 17, "image-test1.png")])
        self.change("", 12, 10)
        self.assertEqual(self.editor.text, "more\nä🐙\n")
        self.assertEqual(self.editor.image_markers, [])

    async def test_crlf_document_uses_actual_inserted_length(self):
        self.editor.load_text("line\r\n")
        self.add_image()
        self.change("next\n", 0)
        self.assertEqual(self.editor.text, "next\r\nline\r\n[Image 1]")
        self.assert_markers([(12, 21, "image-test1.png")])

    async def test_attachment_metadata_is_copied(self):
        original = self.add_image()
        original["id"] = "changed"
        self.assert_markers([(0, 9, "image-test1.png")])
        self.editor.image_markers[0].attachment["id"] = "also changed"
        self.editor.undo()
        self.editor.redo()
        self.assert_markers([(0, 9, "image-test1.png")])

    async def test_fifth_image_is_rejected_but_replacing_an_existing_one_is_allowed(self):
        for number in range(1, 5):
            self.add_image(number)
        before = self.editor.text
        markers = deepcopy(self.editor.image_markers)
        with self.assertRaises(ValueError):
            self.add_image(5)
        self.assertEqual(self.editor.text, before)
        self.assertEqual(self.editor.image_markers, markers)
        self.add_image(5, start=0, end=1)
        self.assertEqual(self.editor.text, "[Image 5][Image 2][Image 3][Image 4]")
        self.assertEqual(len(self.editor.image_markers), 4)

    async def test_deleting_adjacent_text_does_not_delete_marker(self):
        self.change("ab", 0)
        self.add_image(start=1)
        self.change("", 10, 11)
        self.change("", 0, 1)
        self.assertEqual(self.editor.text, "[Image 1]")
        self.assert_markers([(0, 9, "image-test1.png")])


if __name__ == "__main__":
    unittest.main()
