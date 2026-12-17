"""Build request content from generated attachments without contacting a model"""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import image_attachments
from tests.check_image_validation import image_bytes


class ImageContentTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "attachments"

    def attach(self, image_format="PNG", size=(8, 6)):
        data = image_bytes(image_format, size)
        source = self.root / "original"
        source.write_bytes(data)
        saved = image_attachments.save_image_attachment(
            source, attachment_dir=self.directory,
        )
        source.unlink()
        return saved["id"], data

    def build(self, text, attachment_ids):
        return image_attachments.build_user_content(
            text, attachment_ids, attachment_dir=self.directory,
        )

    def decode_part(self, part):
        self.assertEqual(set(part), {"type", "image_url"})
        self.assertEqual(part["type"], "image_url")
        self.assertEqual(set(part["image_url"]), {"url"})
        prefix, encoded = part["image_url"]["url"].split(",", 1)
        data = base64.b64decode(encoded, validate=True)
        return prefix, data

    def test_plain_text_remains_exact_string_without_reading_images(self):
        for text in ("", "   ", "Describe this", "  α\r\n\tβ\n"):
            with self.subTest(text=text):
                with patch.object(image_attachments, "load_image_attachment") as load:
                    self.assertEqual(self.build(text, []), text)
                    load.assert_not_called()

    def test_supported_images_round_trip_exact_bytes(self):
        for image_format, media_type in (
            ("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp"),
        ):
            with self.subTest(image_format=image_format):
                attachment_id, original = self.attach(image_format)
                content = self.build("Describe this", [attachment_id])
                self.assertEqual(content[0], {"type": "text", "text": "Describe this"})
                self.assertEqual(len(content), 2)
                prefix, decoded = self.decode_part(content[1])
                self.assertEqual(prefix, f"data:{media_type};base64")
                self.assertEqual(decoded, original)
                self.assertEqual(json.loads(json.dumps(content)), content)

    def test_multiline_text_and_selected_image_order_are_preserved(self):
        first_id, first_bytes = self.attach("PNG", (3, 2))
        second_id, second_bytes = self.attach("JPEG", (7, 5))
        ids = [second_id, first_id]
        text = "  Compare these:\r\n\tWhat changed? 🐙\n"
        content = self.build(text, ids)
        self.assertEqual(content[0]["text"], text)
        self.assertEqual(self.decode_part(content[1])[1], second_bytes)
        self.assertEqual(self.decode_part(content[2])[1], first_bytes)
        self.assertEqual(ids, [second_id, first_id])

    def test_image_only_content_has_no_empty_text_part(self):
        attachment_id, data = self.attach()
        content = self.build("", [attachment_id])
        self.assertEqual(len(content), 1)
        self.assertEqual(self.decode_part(content[0])[1], data)

    def test_four_images_fit_and_fifth_fails_before_loading(self):
        attachment_id, data = self.attach()
        content = self.build("", [attachment_id] * 4)
        self.assertEqual(len(content), 4)
        for part in content:
            self.assertEqual(self.decode_part(part)[1], data)
        with patch.object(image_attachments, "load_image_attachment") as load:
            with self.assertRaises(ValueError):
                self.build("Compare", [attachment_id] * 5)
            load.assert_not_called()

    def test_invalid_argument_types_fail_before_loading(self):
        cases = [(None, []), (3, []), (b"text", []), ("text", None),
                 ("text", "image-abc.png"), ("text", ()), ("text", {})]
        for text, ids in cases:
            with self.subTest(text=text, ids=ids):
                with patch.object(image_attachments, "load_image_attachment") as load:
                    with self.assertRaises(ValueError):
                        self.build(text, ids)
                    load.assert_not_called()

    def test_unsafe_ids_cannot_become_paths_or_remote_urls(self):
        invalid = ["../original", "https://example.org/image.png", "file:///tmp/x.png", None]
        for attachment_id in invalid:
            with self.subTest(attachment_id=attachment_id):
                with patch.object(image_attachments.os, "open") as opened:
                    with self.assertRaises(ValueError):
                        self.build("Describe", [attachment_id])
                    opened.assert_not_called()

    def test_missing_or_corrupt_images_fail_instead_of_sending_only_text(self):
        attachment_id, _ = self.attach()
        stored = self.directory / attachment_id
        stored.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.build("Describe", [attachment_id])
        stored.unlink()
        with self.assertRaises(FileNotFoundError):
            self.build("Describe", [attachment_id])

    def test_content_uses_revalidated_format_instead_of_id_extension(self):
        attachment_id, _ = self.attach("PNG")
        data = image_bytes("JPEG")
        (self.directory / attachment_id).write_bytes(data)
        content = self.build("", [attachment_id])
        prefix, decoded = self.decode_part(content[0])
        self.assertEqual(prefix, "data:image/jpeg;base64")
        self.assertEqual(decoded, data)


if __name__ == "__main__":
    unittest.main()
