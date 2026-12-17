"""Check image bytes using generated fixtures without reading personal images"""

from io import BytesIO
import unittest
from unittest.mock import patch

from PIL import Image

from agent_core import image_attachments


def image_bytes(image_format="PNG", size=(8, 6)):
    output = BytesIO()
    with Image.new("RGB", size, color=(40, 100, 160)) as picture:
        picture.save(output, format=image_format)
    return output.getvalue()


class ImageValidationTests(unittest.TestCase):
    def test_supported_images_report_actual_format_and_dimensions(self):
        formats = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
        for image_format, media_type in formats.items():
            with self.subTest(image_format=image_format):
                data = image_bytes(image_format)
                self.assertEqual(image_attachments.validate_image_bytes(data), {
                    "media_type": media_type, "width": 8, "height": 6,
                })

    def test_wrong_types_and_empty_data_fail_before_decoding(self):
        for data in (None, "image.png", bytearray(b"PNG"), b""):
            with self.subTest(data=data):
                with patch.object(image_attachments.Image, "open") as opened:
                    with self.assertRaises(ValueError):
                        image_attachments.validate_image_bytes(data)
                    opened.assert_not_called()

    def test_byte_limit_accepts_boundary_and_rejects_overflow_before_decoding(self):
        data = image_bytes()
        with patch.object(image_attachments, "MAX_IMAGE_BYTES", len(data)):
            self.assertEqual(image_attachments.validate_image_bytes(data)["width"], 8)
            with patch.object(image_attachments.Image, "open") as opened:
                with self.assertRaises(ValueError):
                    image_attachments.validate_image_bytes(data + b"x")
                opened.assert_not_called()

    def test_pixel_limit_is_checked_before_loading_pixels(self):
        with patch.object(image_attachments, "MAX_IMAGE_PIXELS", 48):
            self.assertEqual(image_attachments.validate_image_bytes(image_bytes())["height"], 6)
            larger = image_bytes(size=(7, 7))
            with patch("PIL.PngImagePlugin.PngImageFile.load") as load:
                with self.assertRaises(ValueError):
                    image_attachments.validate_image_bytes(larger)
                load.assert_not_called()

    def test_nonimages_and_unsupported_formats_are_rejected(self):
        invalid = [b"not an image", b"<svg xmlns='http://www.w3.org/2000/svg'></svg>",
                   image_bytes("GIF"), image_bytes("BMP"), image_bytes("TIFF")]
        for data in invalid:
            with self.subTest(prefix=data[:16]):
                with self.assertRaises(ValueError):
                    image_attachments.validate_image_bytes(data)

    def test_truncated_png_and_jpeg_are_rejected(self):
        for image_format in ("PNG", "JPEG"):
            data = image_bytes(image_format)
            with self.subTest(image_format=image_format):
                with self.assertRaises(ValueError):
                    image_attachments.validate_image_bytes(data[:-20])

    def test_animated_png_and_webp_are_rejected(self):
        for image_format in ("PNG", "WEBP"):
            output = BytesIO()
            with Image.new("RGB", (8, 6), "red") as first:
                with Image.new("RGB", (8, 6), "blue") as second:
                    first.save(output, format=image_format, save_all=True,
                               append_images=[second], duration=100, loop=0)
            with self.subTest(image_format=image_format):
                with self.assertRaises(ValueError):
                    image_attachments.validate_image_bytes(output.getvalue())

    def test_pillow_pixel_warnings_and_errors_become_validation_errors(self):
        data = image_bytes()
        for threshold in (30, 10):
            with self.subTest(threshold=threshold):
                with patch.object(Image, "MAX_IMAGE_PIXELS", threshold):
                    with self.assertRaises(ValueError):
                        image_attachments.validate_image_bytes(data)

    def test_validation_preserves_data_and_supports_transparency(self):
        output = BytesIO()
        with Image.new("RGBA", (3, 2), (50, 60, 70, 0)) as picture:
            picture.save(output, format="PNG")
        data = output.getvalue()
        before = bytes(data)
        self.assertEqual(image_attachments.validate_image_bytes(data), {
            "media_type": "image/png", "width": 3, "height": 2,
        })
        self.assertEqual(data, before)


if __name__ == "__main__":
    unittest.main()
