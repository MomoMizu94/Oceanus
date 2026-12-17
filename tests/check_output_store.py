"""Persistent bounded output logs. Uses temporary directories, no model calls."""
import json
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile, TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.output_store import save_output_log
from agent_core.tools.files import read_file_page


class OutputStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.logs = self.base / "logs"

    def save(self, text, **options):
        return save_output_log(text, output_dir=self.logs, **options)

    def test_content_survives_closed_handle_with_original_unicode_and_newlines(self):
        text = 'α\r\n日本語🙂\n"quoted"\rEnd'
        result = self.save(text)
        path = Path(result["path"])
        self.assertTrue(path.is_absolute())
        self.assertEqual(path.parent, self.logs)
        self.assertEqual(path.read_bytes(), text.encode("utf-8"))
        self.assertEqual(result, {
            "path": str(path), "stored_chars": len(text),
            "original_chars": len(text), "truncated": False,
        })

    def test_cap_preserves_whole_characters_and_reports_omitted_content(self):
        result = self.save("α🙂日本語", max_chars=3)
        self.assertEqual(Path(result["path"]).read_text(encoding="utf-8"), "α🙂日")
        self.assertEqual(result["stored_chars"], 3)
        self.assertEqual(result["original_chars"], 5)
        self.assertTrue(result["truncated"])

    def test_empty_and_exact_limit_are_complete(self):
        for text in ("", "abc"):
            with self.subTest(text=text):
                result = self.save(text, max_chars=3)
                self.assertEqual(Path(result["path"]).read_text(), text)
                self.assertFalse(result["truncated"])

    def test_default_cap_is_one_million_characters(self):
        result = self.save("a" * 1_000_001)
        self.assertEqual(Path(result["path"]).stat().st_size, 1_000_000)
        self.assertTrue(result["truncated"])

    def test_default_location_is_alongside_sessions(self):
        with patch.object(Path, "home", return_value=self.base):
            result = save_output_log("Saved output")
        self.assertEqual(Path(result["path"]).parent, self.base / ".local/share/oceanus/outputs")

    def test_new_directory_and_files_have_private_permissions(self):
        result = self.save("Local output")
        self.assertEqual(stat.S_IMODE(self.logs.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(Path(result["path"]).stat().st_mode), 0o600)

    def test_new_logs_do_not_overwrite_or_remove_previous_logs(self):
        first = self.save("First")
        second = self.save("Second")
        self.assertNotEqual(first["path"], second["path"])
        self.assertEqual(Path(first["path"]).read_text(), "First")
        self.assertEqual(Path(second["path"]).read_text(), "Second")

    def test_invalid_inputs_fail_before_creating_storage(self):
        for value in (0, -1, 1_000_001, True, "3", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.save("Output", max_chars=value)
                self.assertFalse(self.logs.exists())
        with self.assertRaises(TypeError):
            self.save(b"Output")
        self.assertFalse(self.logs.exists())

    def test_write_failure_removes_incomplete_log_and_preserves_existing_logs(self):
        previous = self.save("Keep this")
        def failing_file(*args, **kwargs):
            handle = NamedTemporaryFile(*args, **kwargs)
            handle.write = Mock(side_effect=OSError("Simulated disk full"))
            return handle
        with patch("agent_core.output_store.NamedTemporaryFile", side_effect=failing_file):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.save("New output")
        self.assertEqual(list(self.logs.iterdir()), [Path(previous["path"])])
        self.assertEqual(Path(previous["path"]).read_text(), "Keep this")

    def test_encoding_failure_removes_incomplete_log(self):
        with self.assertRaises(UnicodeEncodeError):
            self.save("\ud800")
        self.assertEqual(list(self.logs.iterdir()), [])

    def test_saved_log_can_be_paged_but_does_not_bypass_external_approval(self):
        workspace = self.base / "workspace"
        workspace.mkdir()
        result = self.save("abcdef")
        with self.assertRaises(PermissionError):
            read_file_page(result["path"], workspace_root=workspace)
        approval = Mock(return_value=True)
        first = json.loads(read_file_page(result["path"], max_chars=3, workspace_root=workspace, on_file_approval=approval))
        second = json.loads(read_file_page(result["path"], offset=first["next_offset"], max_chars=3, workspace_root=workspace, on_file_approval=approval))
        self.assertEqual(first["content"] + second["content"], "abcdef")
        self.assertFalse(second["truncated"])
        self.assertEqual(approval.call_count, 2)


if __name__ == "__main__":
    unittest.main()
