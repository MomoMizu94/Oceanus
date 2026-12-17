"""Check pywal palettes using temporary files, without changing desktop colors"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import mock_open, patch

from textual.color import Color

from agent_core.wal_theme import DARK_ERROR, DARK_SUCCESS, LIGHT_ERROR, LIGHT_SUCCESS, load_wal_theme


def palette():
    return {
        "special": {"background": "#101010", "foreground": "#eeeeee"},
        "colors": {
            "color1": "#c05555", "color2": "#77aa66", "color3": "#ccaa66",
            "color4": "#6688bb", "color5": "#aa77aa", "color6": "#66aaaa",
        },
    }


class WalThemeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "colors.json"

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def test_valid_palette_maps_colors_and_derives_distinct_surfaces(self):
        self.write(palette())
        theme = load_wal_theme(self.path)
        self.assertIsNotNone(theme)
        self.assertEqual(theme.name, "oceanus-wal")
        self.assertEqual(theme.background, "#101010")
        self.assertEqual(theme.foreground, "#eeeeee")
        self.assertEqual(theme.primary, "#6688bb")
        self.assertEqual(theme.secondary, "#aa77aa")
        self.assertEqual(theme.accent, "#66aaaa")
        # Red and green are fixed, so a diff's removed and added lines never share a color
        self.assertEqual(theme.error, DARK_ERROR)
        self.assertEqual(theme.success, DARK_SUCCESS)
        self.assertEqual(theme.warning, "#ccaa66")
        self.assertTrue(theme.dark)
        self.assertLess(Color.parse(theme.background).brightness, Color.parse(theme.surface).brightness)
        self.assertLess(Color.parse(theme.surface).brightness, Color.parse(theme.panel).brightness)

    def test_light_palette_is_detected(self):
        data = palette()
        data["special"] = {"background": "#eeeeee", "foreground": "#101010"}
        self.write(data)
        theme = load_wal_theme(self.path)
        self.assertFalse(theme.dark)
        self.assertEqual((theme.error, theme.success), (LIGHT_ERROR, LIGHT_SUCCESS))
        self.assertGreater(Color.parse(theme.background).brightness, Color.parse(theme.surface).brightness)

    def test_missing_unreadable_or_directory_returns_none(self):
        self.assertIsNone(load_wal_theme(self.path))
        self.assertIsNone(load_wal_theme(self.path.parent))
        with patch.object(Path, "open", side_effect=PermissionError("Fixture")):
            self.assertIsNone(load_wal_theme(self.path))

    def test_partial_write_and_invalid_encoding_can_recover(self):
        for raw in (b"", b'{"special":', b"\xff"):
            with self.subTest(raw=raw):
                self.path.write_bytes(raw)
                self.assertIsNone(load_wal_theme(self.path))
        self.write(palette())
        self.assertIsNotNone(load_wal_theme(self.path))

    def test_invalid_structure_and_colors_are_rejected(self):
        invalid = [None, [], {}, {"special": [], "colors": {}}, {"special": {}, "colors": []}]
        for value in (None, 7, "red", "#123", "#gggggg", "#112233; color: red", " #112233"):
            data = palette()
            data["colors"]["color4"] = value
            invalid.append(data)
        for data in invalid:
            with self.subTest(data=data):
                self.write(data)
                self.assertIsNone(load_wal_theme(self.path))

    def test_oversized_palette_has_a_bounded_read(self):
        opened = mock_open(read_data=b" " * (64 * 1024 + 1))
        with patch.object(Path, "open", opened):
            self.assertIsNone(load_wal_theme(self.path))
        opened().read.assert_called_once_with(64 * 1024 + 1)

    def test_each_load_reads_current_colors_and_ignores_wallpaper_metadata(self):
        data = palette()
        data["wallpaper"] = "/does/not/need/to/exist.png"
        self.write(data)
        first = load_wal_theme(self.path)
        data["colors"]["color4"] = "#ABCDEF"
        self.write(data)
        second = load_wal_theme(self.path)
        self.assertEqual(first.primary, "#6688bb")
        self.assertEqual(second.primary, "#ABCDEF")


if __name__ == "__main__":
    unittest.main()
