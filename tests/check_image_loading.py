"""Load stored image copies without trusting paths from saved sessions"""

from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from agent_core import image_attachments
from agent_core.memory.session import load_session, save_session
from tests.check_image_validation import image_bytes


class ImageLoadingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "attachments"
        self.source = self.root / "screenshot.png"
        self.data = image_bytes()
        self.source.write_bytes(self.data)
        self.attachment = image_attachments.save_image_attachment(
            self.source, attachment_dir=self.directory,
        )
        self.stored = self.directory / self.attachment["id"]

    def load(self, attachment_id=None):
        if attachment_id is None:
            attachment_id = self.attachment["id"]
        return image_attachments.load_image_attachment(
            attachment_id, attachment_dir=self.directory,
        )

    def test_saved_id_loads_exact_bytes_and_detected_metadata(self):
        self.assertEqual(self.load(), {
            "data": self.data,
            "media_type": "image/png",
            "width": 8,
            "height": 6,
        })

    def test_id_survives_json_round_trip_and_original_deletion(self):
        session_path = self.root / "session.json"
        save_session(session_path, [{"attachment": self.attachment}])
        self.source.unlink()
        restored = load_session(session_path)[0]["attachment"]
        self.assertEqual(self.load(restored["id"])["data"], self.data)

    def test_invalid_ids_fail_before_filesystem_access(self):
        invalid = [
            None, 3, b"image-abc.png", "", ".", "..", "../image-abc.png",
            "/tmp/image-abc.png", "sub/image-abc.png", "sub\\image-abc.png",
            "https://example.org/image-abc.png", "image-abc.png\n",
            "image-abc.png\x00", "image-.png", "image-abc.gif",
            "image-" + "x" * 101 + ".png",
        ]
        for attachment_id in invalid:
            with self.subTest(attachment_id=attachment_id):
                with patch.object(image_attachments.os, "open") as opened:
                    with self.assertRaises(ValueError):
                        image_attachments.load_image_attachment(
                            attachment_id, attachment_dir=self.directory,
                        )
                    opened.assert_not_called()

    def test_missing_copy_fails_even_when_original_still_exists(self):
        self.stored.unlink()
        with self.assertRaises(FileNotFoundError):
            self.load()
        self.assertTrue(self.source.exists())

    def test_missing_storage_is_not_created_during_load(self):
        missing = self.root / "missing"
        with self.assertRaises(FileNotFoundError):
            image_attachments.load_image_attachment(
                self.attachment["id"], attachment_dir=missing,
            )
        self.assertFalse(missing.exists())

    def test_invalid_oversized_and_animated_copies_are_revalidated(self):
        self.stored.write_bytes(b"not an image")
        with self.assertRaises(ValueError):
            self.load()
        self.stored.write_bytes(self.data + b"x")
        with patch.object(image_attachments, "MAX_IMAGE_BYTES", len(self.data)):
            with self.assertRaises(ValueError):
                self.load()
        output = BytesIO()
        with Image.new("RGB", (8, 6), "red") as first:
            with Image.new("RGB", (8, 6), "blue") as second:
                first.save(output, format="PNG", save_all=True, append_images=[second])
        self.stored.write_bytes(output.getvalue())
        with self.assertRaises(ValueError):
            self.load()

    def test_metadata_comes_from_bytes_not_filename(self):
        jpeg = image_bytes("JPEG", size=(4, 3))
        self.stored.write_bytes(jpeg)
        result = self.load()
        self.assertEqual(result["data"], jpeg)
        self.assertEqual(result["media_type"], "image/jpeg")
        self.assertEqual((result["width"], result["height"]), (4, 3))

    def test_symlink_copy_is_rejected_even_when_target_is_valid(self):
        self.stored.unlink()
        self.stored.symlink_to(self.source)
        with self.assertRaises(OSError):
            self.load()
        self.assertEqual(self.source.read_bytes(), self.data)

    def test_symlink_storage_and_public_directory_are_rejected(self):
        alias = self.root / "alias"
        alias.symlink_to(self.directory, target_is_directory=True)
        with self.assertRaises(OSError):
            image_attachments.load_image_attachment(
                self.attachment["id"], attachment_dir=alias,
            )
        self.directory.chmod(0o755)
        with self.assertRaises(PermissionError):
            self.load()

    def test_default_directory_loads_existing_copy(self):
        with patch.object(Path, "home", return_value=self.root):
            attachment = image_attachments.save_image_attachment(self.source)
            result = image_attachments.load_image_attachment(attachment["id"])
        self.assertEqual(result["data"], self.data)

    def test_read_stays_in_opened_directory_if_parent_path_is_replaced(self):
        read_file = image_attachments._read_image_file
        moved = self.root / "moved"

        def replace_parent_then_read(path, **options):
            self.directory.rename(moved)
            self.directory.mkdir(mode=0o700)
            self.stored.write_bytes(image_bytes("JPEG"))
            return read_file(path, **options)

        with patch.object(image_attachments, "_read_image_file", side_effect=replace_parent_then_read):
            self.assertEqual(self.load()["data"], self.data)

    def test_named_pipe_copy_fails_without_waiting(self):
        self.stored.unlink()
        os.mkfifo(self.stored)
        program = """
import sys
from pathlib import Path
from agent_core.image_attachments import load_image_attachment
try:
    load_image_attachment(sys.argv[1], attachment_dir=Path(sys.argv[2]))
except ValueError:
    sys.exit(0)
sys.exit(1)
"""
        result = subprocess.run(
            [sys.executable, "-c", program, self.attachment["id"], str(self.directory)],
            capture_output=True, text=True, timeout=3,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
