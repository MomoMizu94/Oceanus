"""Attachment copies use generated images and temporary directories only"""

import fcntl
from io import BytesIO
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import image_attachments
from agent_core.sensitive_paths import sensitive_path_reason
from tests.check_image_validation import image_bytes


class ImageStorageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "attachments"
        self.source = self.root / "screenshot.png"
        self.data = image_bytes()
        self.source.write_bytes(self.data)

    def save(self, path=None):
        if path is None:
            path = self.source
        return image_attachments.save_image_attachment(
            path, attachment_dir=self.directory,
        )

    def test_copy_survives_original_changes_and_deletion(self):
        result = self.save()
        stored = self.directory / result["id"]
        self.assertEqual(self.source.read_bytes(), self.data)
        self.source.write_bytes(b"changed")
        self.source.unlink()
        self.assertEqual(stored.read_bytes(), self.data)
        self.assertEqual(result, {
            "id": stored.name,
            "name": "screenshot.png",
            "size_bytes": len(self.data),
            "media_type": "image/png",
            "width": 8,
            "height": 6,
        })
        self.assertEqual(Path(result["id"]).name, result["id"])

    def test_supported_formats_use_content_not_original_extension(self):
        for image_format, suffix in (("PNG", ".png"), ("JPEG", ".jpeg"), ("WEBP", ".webp")):
            with self.subTest(image_format=image_format):
                source = self.root / "wrong.txt"
                data = image_bytes(image_format)
                source.write_bytes(data)
                result = self.save(source)
                stored = self.directory / result["id"]
                self.assertEqual(stored.suffix, suffix)
                self.assertEqual(stored.read_bytes(), data)

    def test_unique_private_files_and_directory(self):
        first = self.save()
        second = self.save()
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(stat.S_IMODE(self.directory.stat().st_mode), 0o700)
        for result in (first, second):
            stored = self.directory / result["id"]
            self.assertEqual(stat.S_IMODE(stored.stat().st_mode), 0o600)

    def test_default_location_is_protected_and_expands_home(self):
        with patch.object(Path, "home", return_value=self.root):
            with patch.dict(os.environ, {"HOME": str(self.root)}):
                result = image_attachments.save_image_attachment("~/screenshot.png")
        stored = self.root / ".local/share/oceanus/sessions/attachments" / result["id"]
        self.assertEqual(stored.read_bytes(), self.data)
        self.assertIsNotNone(sensitive_path_reason(stored))

    def test_exact_read_limit_and_oversize_do_not_create_partial_copies(self):
        with patch.object(image_attachments, "MAX_IMAGE_BYTES", len(self.data)):
            first = self.save()
            self.source.write_bytes(self.data + b"x")
            with self.assertRaises(ValueError):
                self.save()
        self.assertEqual(list(self.directory.iterdir()), [self.directory / first["id"]])

    def test_reader_requests_only_limit_plus_one_bytes(self):
        stream = BytesIO(b"123456789")
        with patch.object(image_attachments, "MAX_IMAGE_BYTES", 4):
            with patch.object(image_attachments.os, "fdopen", return_value=stream):
                data = image_attachments._read_image_file(self.source)
        self.assertEqual(data, b"12345")

    def test_invalid_and_missing_sources_create_no_storage(self):
        self.source.write_bytes(b"not a picture")
        for source in (self.source, self.root / "missing", self.root):
            with self.subTest(source=source):
                with self.assertRaises((ValueError, OSError)):
                    self.save(source)
                self.assertFalse(self.directory.exists())

    def test_named_pipe_is_rejected_without_blocking(self):
        pipe = self.root / "pipe"
        os.mkfifo(pipe)
        # Run in a child so a blocking implementation fails within three seconds
        program = """
import sys
from pathlib import Path
from agent_core.image_attachments import _read_image_file
try:
    _read_image_file(Path(sys.argv[1]))
except ValueError:
    sys.exit(0)
sys.exit(1)
"""
        result = subprocess.run(
            [sys.executable, "-c", program, str(pipe)],
            capture_output=True, text=True, timeout=3,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_byte_budget_preserves_existing_copy(self):
        with patch.object(image_attachments, "MAX_ATTACHMENT_STORAGE_BYTES", len(self.data)):
            first = self.save()
            with self.assertRaises(OSError):
                self.save()
        stored = self.directory / first["id"]
        self.assertEqual(list(self.directory.iterdir()), [stored])
        self.assertEqual(stored.read_bytes(), self.data)

    def test_byte_budget_sums_files_and_counts_previous_runs(self):
        self.directory.mkdir(mode=0o700)
        (self.directory / "first").write_bytes(b"abcd")
        (self.directory / "second").write_bytes(b"abcd")
        with patch.object(image_attachments, "MAX_ATTACHMENT_STORAGE_BYTES", len(self.data) + 7):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(len(list(self.directory.iterdir())), 2)

    def test_file_budget_counts_empty_files(self):
        self.directory.mkdir(mode=0o700)
        (self.directory / "empty").touch()
        with patch.object(image_attachments, "MAX_ATTACHMENT_FILES", 2):
            self.save()
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(len(list(self.directory.iterdir())), 2)

    def test_single_image_cannot_exceed_total_budget(self):
        with patch.object(image_attachments, "MAX_ATTACHMENT_STORAGE_BYTES", len(self.data) - 1):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_storage_symlinks_subdirectories_and_public_permissions_are_rejected(self):
        self.directory.mkdir(mode=0o700)
        link = self.directory / "link"
        link.symlink_to(self.source)
        with self.assertRaises(OSError):
            self.save()
        link.unlink()
        child = self.directory / "child"
        child.mkdir()
        with self.assertRaises(OSError):
            self.save()
        child.rmdir()
        self.directory.chmod(0o755)
        with self.assertRaises(PermissionError):
            self.save()
        self.directory.chmod(0o700)
        alias = self.root / "alias"
        alias.symlink_to(self.directory, target_is_directory=True)
        with self.assertRaises(OSError):
            image_attachments.save_image_attachment(self.source, attachment_dir=alias)

    def test_busy_storage_fails_without_writing_and_recovers(self):
        self.directory.mkdir(mode=0o700)
        descriptor = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(OSError):
                self.save()
            self.assertEqual(list(self.directory.iterdir()), [])
        finally:
            os.close(descriptor)
        self.save()

    def test_failed_write_removes_partial_copy_and_releases_lock(self):
        create_file = image_attachments.NamedTemporaryFile

        def fail_during_write(**options):
            stored = create_file(**options)

            def failed_write(data):
                stored.file.write(data[:4])
                raise OSError("Simulated disk full")

            stored.write = failed_write
            return stored

        with patch.object(image_attachments, "NamedTemporaryFile", side_effect=fail_during_write):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(list(self.directory.iterdir()), [])
        self.save()


if __name__ == "__main__":
    unittest.main()
