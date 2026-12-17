"""Store clipboard bytes with the same rules as file attachments"""

from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import clipboard_images, image_attachments
from tests.check_image_validation import image_bytes


class ImageByteStorageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "attachments"
        self.data = image_bytes()

    def save(self, data):
        return image_attachments.save_image_bytes(data, attachment_dir=self.directory)

    def test_formats_keep_bytes_and_use_the_actual_image_extension(self):
        for image_format, extension in (("PNG", "png"), ("JPEG", "jpeg"), ("WEBP", "webp")):
            with self.subTest(image_format=image_format):
                data = image_bytes(image_format)
                result = self.save(data)
                stored = self.directory / result["id"]
                self.assertEqual(stored.read_bytes(), data)
                self.assertEqual(result, {
                    "id": stored.name,
                    "name": f"clipboard.{extension}",
                    "size_bytes": len(data),
                    "media_type": f"image/{extension}",
                    "width": 8,
                    "height": 6,
                })
                restored = image_attachments.load_image_attachment(result["id"], attachment_dir=self.directory)
                self.assertEqual(restored["data"], data)

    def test_invalid_bytes_create_no_storage(self):
        for data in (None, "image.png", bytearray(self.data), b"", b"not an image", image_bytes("GIF")):
            with self.subTest(data_type=type(data).__name__):
                with self.assertRaises(ValueError):
                    self.save(data)
                self.assertFalse(self.directory.exists())

    def test_exact_image_limit_and_overflow(self):
        with patch.object(image_attachments, "MAX_IMAGE_BYTES", len(self.data)):
            first = self.save(self.data)
            with self.assertRaises(ValueError):
                self.save(self.data + b"x")
        self.assertEqual(list(self.directory.iterdir()), [self.directory / first["id"]])

    def test_default_storage_is_private_and_each_paste_gets_a_unique_id(self):
        with patch.object(Path, "home", return_value=self.root):
            first = image_attachments.save_image_bytes(self.data)
            second = image_attachments.save_image_bytes(self.data)
        directory = self.root / ".local/share/oceanus/sessions/attachments"
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        for result in (first, second):
            self.assertEqual(stat.S_IMODE((directory / result["id"]).stat().st_mode), 0o600)

    def test_file_and_clipboard_attachments_share_byte_budget(self):
        source = self.root / "original.png"
        source.write_bytes(self.data)
        with patch.object(image_attachments, "MAX_ATTACHMENT_STORAGE_BYTES", len(self.data) * 2):
            first = image_attachments.save_image_attachment(source, attachment_dir=self.directory)
            second = self.save(self.data)
            with self.assertRaises(OSError):
                self.save(self.data)
            with self.assertRaises(OSError):
                image_attachments.save_image_attachment(source, attachment_dir=self.directory)
        self.assertEqual(first["name"], "original.png")
        self.assertEqual(second["name"], "clipboard.png")
        self.assertEqual(len(list(self.directory.iterdir())), 2)

    def test_file_and_clipboard_attachments_share_file_budget(self):
        source = self.root / "original.png"
        source.write_bytes(self.data)
        with patch.object(image_attachments, "MAX_ATTACHMENT_FILES", 1):
            self.save(self.data)
            with self.assertRaises(OSError):
                self.save(self.data)
            with self.assertRaises(OSError):
                image_attachments.save_image_attachment(source, attachment_dir=self.directory)
        self.assertEqual(len(list(self.directory.iterdir())), 1)

    def test_clipboard_result_can_be_saved_without_a_source_file(self):
        with patch.object(clipboard_images, "_read_clipboard_output", side_effect=[b"image/png\n", self.data]):
            data = clipboard_images.read_clipboard_image()
        result = self.save(data)
        self.assertEqual(list(self.root.iterdir()), [self.directory])
        self.assertEqual((self.directory / result["id"]).read_bytes(), self.data)


if __name__ == "__main__":
    unittest.main()
