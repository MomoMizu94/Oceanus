"""Diff previews use strings only; no models or filesystem writes."""
import unittest

from agent_core.tools.edits import build_edit_preview, replace_once


class EditPreviewTests(unittest.TestCase):
    def test_replacement_shows_context_and_changed_lines(self):
        original = "def add(a, b):\n    return a - b\n"
        updated, match_mode = replace_once(original, "a - b", "a + b")
        self.assertEqual(match_mode, "exact")
        preview = build_edit_preview(original, updated)
        self.assertEqual(preview, {
            "diff": "--- original\n+++ updated\n@@ -1,2 +1,2 @@\n"
                    " def add(a, b):\n-    return a - b\n+    return a + b\n",
            "truncated": False,
        })

    def test_unchanged_text_produces_no_diff(self):
        self.assertEqual(build_edit_preview("same\n", "same\n"),
                         {"diff": "", "truncated": False})

    def test_insertion_and_deletion(self):
        self.assertIn("+new\n", build_edit_preview("", "new\n")["diff"])
        self.assertIn("-old\n", build_edit_preview("old\n", "")["diff"])

    def test_missing_final_newline_has_separate_markers(self):
        preview = build_edit_preview("old", "new")
        self.assertIn("-old\n\\ No newline at end of file\n"
                      "+new\n\\ No newline at end of file\n", preview["diff"])

    def test_adding_final_newline_is_visible(self):
        preview = build_edit_preview("same", "same\n")["diff"]
        self.assertIn("-same\n\\ No newline at end of file\n+same\n", preview)

    def test_unicode_tabs_and_crlf_are_preserved_in_diff(self):
        preview = build_edit_preview("\tα🙂\r\n", "\t日本語\r\n")["diff"]
        self.assertIn("-\tα🙂\r\n+\t日本語\r\n", preview)

    def test_only_nearby_context_is_included(self):
        original = "".join(f"line {number}\n" for number in range(30))
        preview = build_edit_preview(original, original.replace("line 15\n", "changed\n"))["diff"]
        self.assertIn(" line 12\n", preview)
        self.assertIn(" line 18\n", preview)
        self.assertNotIn("line 0\n", preview)
        self.assertNotIn("line 29\n", preview)

    def test_exact_limit_and_one_character_over(self):
        full = build_edit_preview("old\n", "new\n")["diff"]
        self.assertEqual(build_edit_preview("old\n", "new\n", max_chars=len(full)),
                         {"diff": full, "truncated": False})
        self.assertEqual(build_edit_preview("old\n", "new\n", max_chars=len(full) - 1),
                         {"diff": full[:-1], "truncated": True})

    def test_default_limit_caps_a_long_line(self):
        preview = build_edit_preview("x" * 20_000, "y" * 20_000)
        self.assertEqual(len(preview["diff"]), 16_000)
        self.assertTrue(preview["truncated"])

    def test_small_limit_counts_unicode_characters(self):
        full = build_edit_preview("🙂\n", "α\n")["diff"]
        limit = full.index("🙂") + 1
        self.assertEqual(build_edit_preview("🙂\n", "α\n", max_chars=limit),
                         {"diff": full[:limit], "truncated": True})
        self.assertEqual(build_edit_preview("x", "y", max_chars=1),
                         {"diff": "-", "truncated": True})

    def test_invalid_limits_are_rejected(self):
        for limit in (0, -1, 16_001, True, 1.5, "20", None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                build_edit_preview("old", "new", max_chars=limit)

    def test_non_string_inputs_are_rejected(self):
        for value in (None, b"text", 1, True):
            for original, updated in ((value, "text"), ("text", value)):
                with self.subTest(original=original, updated=updated):
                    with self.assertRaises(TypeError):
                        build_edit_preview(original, updated)


if __name__ == "__main__":
    unittest.main()
