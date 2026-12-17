"""Global instruction loading using fake home directories. No model calls."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core import instructions


class PersonalInstructionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        self.path = self.home / ".oceanus" / "AGENTS.md"
        home_patch = patch.object(instructions.Path, "home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def write(self, data):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_bytes(data)

    def test_missing_directory_returns_empty_without_creating_it(self):
        self.assertEqual(instructions.load_personal_instructions(), "")
        self.assertFalse(self.path.parent.exists())

    def test_missing_file_returns_empty(self):
        self.path.parent.mkdir()
        self.assertEqual(instructions.load_personal_instructions(), "")
        self.assertFalse(self.path.exists())

    def test_exact_text_is_preserved(self):
        for text in ["", "  \n", "Use named values.\r\nExplain ä and 日本語.\n"]:
            with self.subTest(text=text):
                self.write(text.encode("utf-8"))
                self.assertEqual(instructions.load_personal_instructions(), text)

    def test_default_budget_and_exact_byte_boundary(self):
        self.assertEqual(instructions.MAX_INSTRUCTION_BYTES, 64 * 1024)
        text = "ä" * (instructions.MAX_INSTRUCTION_BYTES // 2)
        self.write(text.encode("utf-8"))
        self.assertEqual(instructions.load_personal_instructions(), text)
        self.write(text.encode("utf-8") + b"x")
        with self.assertRaises(ValueError):
            instructions.load_personal_instructions()

    def test_bounded_read_rejects_large_file_without_returning_a_prefix(self):
        source = BytesIO(b"x" * 100)
        observed_read = Mock(wraps=source.read)
        source.read = observed_read
        with patch.object(instructions, "MAX_INSTRUCTION_BYTES", 8), patch.object(
            Path, "open", return_value=source
        ) as opened:
            with self.assertRaises(ValueError):
                instructions.load_personal_instructions()
        opened.assert_called_once_with("rb")
        observed_read.assert_called_once_with(9)
        self.assertTrue(source.closed)

    def test_invalid_utf8_and_null_characters_are_rejected(self):
        for data in [b"instructions\xff", b"instructions\x00hidden"]:
            with self.subTest(data=data):
                self.write(data)
                with self.assertRaises(ValueError):
                    instructions.load_personal_instructions()

    def test_directory_at_file_path_is_an_error(self):
        self.path.mkdir(parents=True)
        with self.assertRaises(IsADirectoryError):
            instructions.load_personal_instructions()

    def test_permission_error_is_not_treated_as_missing(self):
        error = PermissionError("Fixture access denied")
        with patch.object(Path, "open", side_effect=error):
            with self.assertRaises(PermissionError) as caught:
                instructions.load_personal_instructions()
        self.assertIs(caught.exception, error)

    def test_read_failure_propagates_and_closes_file(self):
        source = BytesIO(b"instructions")
        source.read = Mock(side_effect=OSError("Fixture read failed"))
        with patch.object(Path, "open", return_value=source):
            with self.assertRaises(OSError):
                instructions.load_personal_instructions()
        self.assertTrue(source.closed)

    def test_each_call_observes_changes_and_removal(self):
        self.write(b"First instructions.")
        self.assertEqual(instructions.load_personal_instructions(), "First instructions.")
        self.write(b"Updated instructions.")
        self.assertEqual(instructions.load_personal_instructions(), "Updated instructions.")
        self.path.unlink()
        self.assertEqual(instructions.load_personal_instructions(), "")

    def test_only_the_personal_path_is_opened(self):
        opened_paths = []

        def open_fixture(path, mode):
            opened_paths.append((path, mode))
            return BytesIO(b"Personal instructions.")

        with patch.object(Path, "open", new=open_fixture):
            self.assertEqual(instructions.load_personal_instructions(), "Personal instructions.")
        self.assertEqual(opened_paths, [(self.path, "rb")])


if __name__ == "__main__":
    unittest.main()
