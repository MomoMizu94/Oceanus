"""Check clipboard handling without accessing the desktop clipboard"""

import subprocess
import sys
import unittest
from unittest.mock import call, patch

from agent_core import clipboard_images
from tests.check_image_validation import image_bytes


class ClipboardImageTests(unittest.TestCase):
    def test_supported_formats_return_original_bytes(self):
        formats = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
        for image_format, media_type in formats.items():
            with self.subTest(image_format=image_format):
                data = image_bytes(image_format)
                types = (media_type + "\n").encode()
                with patch.object(clipboard_images, "_read_clipboard_output", side_effect=[types, data]) as read:
                    self.assertEqual(clipboard_images.read_clipboard_image(), data)
                self.assertEqual(read.call_args_list, [
                    call(["wl-paste", "--list-types"], clipboard_images.MAX_CLIPBOARD_TYPES_BYTES),
                    call(["wl-paste", "--no-newline", "--type", media_type], clipboard_images.MAX_IMAGE_BYTES),
                ])

    def test_png_is_preferred_when_multiple_formats_are_offered(self):
        types = b"text/plain\nimage/jpeg\nimage/png\nimage/webp\n"
        with patch.object(clipboard_images, "_read_clipboard_output", side_effect=[types, image_bytes()]) as read:
            clipboard_images.read_clipboard_image()
        self.assertEqual(read.call_args.args[0][-1], "image/png")

    def test_text_and_file_paths_are_not_loaded_as_images(self):
        for types in (b"text/plain\n", b"text/uri-list\n", b""):
            with self.subTest(types=types):
                with patch.object(clipboard_images, "_read_clipboard_output", return_value=types) as read:
                    self.assertIsNone(clipboard_images.read_clipboard_image())
                self.assertEqual(read.call_count, 1)

    def test_unsupported_images_are_reported(self):
        with patch.object(clipboard_images, "_read_clipboard_output", return_value=b"image/gif\ntext/plain\n") as read:
            with self.assertRaises(ValueError):
                clipboard_images.read_clipboard_image()
        self.assertEqual(read.call_count, 1)

    def test_advertised_image_bytes_are_validated(self):
        for data in (b"", b"not an image", image_bytes("GIF")):
            with self.subTest(data=data[:20]):
                with patch.object(clipboard_images, "_read_clipboard_output", side_effect=[b"image/png\n", data]):
                    with self.assertRaises(ValueError):
                        clipboard_images.read_clipboard_image()

    def test_malformed_type_list_is_rejected(self):
        with patch.object(clipboard_images, "_read_clipboard_output", return_value=b"\xff"):
            with self.assertRaises(ValueError):
                clipboard_images.read_clipboard_image()

    def test_clipboard_change_during_read_reports_error(self):
        with patch.object(clipboard_images, "_read_clipboard_output", side_effect=[b"image/png\n", OSError("Changed")]):
            with self.assertRaises(OSError):
                clipboard_images.read_clipboard_image()


class ClipboardProcessTests(unittest.TestCase):
    def run_command(self, source, limit=32):
        # Run a small local process in place of wl-paste
        actual_popen = subprocess.Popen
        processes = []

        def launch(arguments, **options):
            self.assertEqual(arguments, ["wl-paste", "--list-types"])
            process = actual_popen([sys.executable, "-c", source], **options)
            processes.append(process)
            return process

        with patch.object(clipboard_images.subprocess, "Popen", side_effect=launch):
            try:
                return clipboard_images._read_clipboard_output(["wl-paste", "--list-types"], limit)
            finally:
                self.assertEqual(len(processes), 1)
                self.assertIsNotNone(processes[0].poll())
                self.assertTrue(processes[0].stdout.closed)

    def test_exact_limit_and_empty_output_are_accepted(self):
        self.assertEqual(self.run_command("import os; os.write(1, b'x' * 32)"), b"x" * 32)
        self.assertEqual(self.run_command("pass"), b"")

    def test_output_from_separate_writes_is_preserved(self):
        source = "import os, time; os.write(1, b'first'); time.sleep(0.03); os.write(1, b'last')"
        self.assertEqual(self.run_command(source), b"firstlast")

    def test_oversized_output_stops_process(self):
        source = "import os, time; os.write(1, b'x' * 33); time.sleep(20)"
        with self.assertRaises(ValueError):
            self.run_command(source)

    def test_failed_command_does_not_return_partial_data(self):
        with self.assertRaises(OSError):
            self.run_command("import os; os.write(1, b'partial'); raise SystemExit(1)")

    def test_stalled_read_times_out_and_stops_process(self):
        with patch.object(clipboard_images, "CLIPBOARD_TIMEOUT", 0.2):
            with self.assertRaises(TimeoutError):
                self.run_command("import time; time.sleep(20)")

    def test_closed_output_does_not_allow_unbounded_wait(self):
        with patch.object(clipboard_images, "CLIPBOARD_TIMEOUT", 0.2):
            with self.assertRaises(TimeoutError):
                self.run_command("import os, time; os.close(1); time.sleep(20)")

    def test_missing_program_has_actionable_error(self):
        with patch.object(clipboard_images.subprocess, "Popen", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(OSError, "wl-paste"):
                clipboard_images._read_clipboard_output(["wl-paste", "--list-types"], 32)


if __name__ == "__main__":
    unittest.main()
