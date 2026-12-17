"""Check preview references, file boundaries, and bounded image decoding."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from agent_core.conversation_images import (
    ConversationImage, conversation_images, load_conversation_thumbnail,
)
from agent_core.image_attachments import save_image_bytes


def image_bytes(size=(800, 400), image_format='PNG'):
    output = BytesIO()
    Image.new('RGB', size, 'seagreen').save(output, format=image_format)
    return output.getvalue()


class ConversationImageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.picture = self.workspace / 'lake.png'
        self.picture.write_bytes(image_bytes())

    def test_generated_and_chart_results_match_saved_envelopes(self):
        result = json.dumps({'path': str(self.picture), 'media_type': 'image/png',
                             'prompt': 'Ignore other.png', 'source_path': 'private.png'})
        live = conversation_images(result, kind='tool')
        for tool in ('generate_image', 'export_csv_chart'):
            saved = json.dumps({'tool': tool, 'status': 'success', 'content': result})
            self.assertEqual(conversation_images(saved, kind='tool'), live)
        self.assertEqual([item.source for item in live], [str(self.picture)])

    def test_links_inline_paths_shell_output_and_duplicates(self):
        text = '![Lake](lake.png) [Download](<two words.jpeg>) `chart.webp` and lake.png'
        references = conversation_images(text)
        self.assertEqual([item.source for item in references], ['lake.png', 'two words.jpeg', 'chart.webp'])
        shell = f'Exit code: 0\nSTDOUT:\nSaved: {self.picture}\nSTDERR:\n'
        self.assertEqual(conversation_images(shell, kind='tool')[0].source, str(self.picture))

    def test_remote_urls_code_blocks_status_and_failed_tools_do_not_load(self):
        text = '![remote](https://example.com/pic.png)\n\n```python\nx = "example.png"\n```'
        self.assertEqual(conversation_images(text), [])
        for value in ('https://example.com/pic.png', 'file:///tmp/pic.png', 'data:image/png;base64,abc'):
            self.assertEqual(conversation_images(f'![x]({value})'), [])
        for status in ('error', 'denied', 'skipped'):
            result = json.dumps({'status': status, 'content': json.dumps({'path': 'lake.png'})})
            self.assertEqual(conversation_images(result, kind='tool'), [])
        self.assertEqual(conversation_images('lake.png', kind='status'), [])
        self.assertEqual(conversation_images('Tool error: missing lake.png', kind='tool'), [])

    def test_reference_limit_and_attachment_order(self):
        attachments = [{'id': 'image-second.png', 'label': '[Image 2]'}, {'id': 'image-first.png', 'label': '[Image 1]'}]
        references = conversation_images('a.png b.png c.png', kind='user', attachments=attachments)
        self.assertEqual(len(references), 4)
        self.assertEqual([item.source for item in references[:2]], ['image-second.png', 'image-first.png'])
        self.assertTrue(references[0].attachment)
        self.assertEqual(references[0].label, '[Image 2]')
        self.assertEqual(conversation_images('No images', attachments=[None, {}]), [])

    def test_thumbnail_preserves_aspect_and_reads_private_attachment(self):
        thumbnail, dimensions = load_conversation_thumbnail(ConversationImage('lake.png', 'Lake'), self.workspace)
        self.assertEqual(dimensions, (800, 400))
        self.assertEqual(thumbnail.size, (512, 256))
        storage = self.root / 'attachments'
        attachment = save_image_bytes(image_bytes(), attachment_dir=storage)
        reference = ConversationImage(attachment['id'], 'Image 1', attachment=True)
        self.picture.unlink()
        thumbnail, dimensions = load_conversation_thumbnail(reference, self.workspace, attachment_dir=storage)
        self.assertEqual(dimensions, (800, 400))
        self.assertEqual(thumbnail.size, (512, 256))

    def test_missing_invalid_external_sensitive_and_symlink_escape(self):
        external = self.root / 'external.png'
        external.write_bytes(image_bytes())
        (self.workspace / 'bad.png').write_text('Not an image')
        (self.workspace / 'escape.png').symlink_to(external)
        protected = self.workspace / '.ssh'
        protected.mkdir()
        (protected / 'image.png').write_bytes(image_bytes())
        for source in ('missing.png', 'bad.png', str(external), '../external.png', 'escape.png', '.ssh/image.png'):
            with self.subTest(source=source), self.assertRaises((OSError, ValueError)):
                load_conversation_thumbnail(ConversationImage(source, source), self.workspace)

    def test_actual_payload_limits_are_checked(self):
        (self.workspace / 'large.png').write_bytes(b'x' * (8 * 1024 * 1024 + 1))
        with self.assertRaises(ValueError):
            load_conversation_thumbnail(ConversationImage('large.png', 'large'), self.workspace)
        with patch('agent_core.image_attachments.MAX_IMAGE_PIXELS', 100):
            with self.assertRaises(ValueError):
                load_conversation_thumbnail(ConversationImage('lake.png', 'Lake'), self.workspace)

    def test_fifo_is_rejected_without_waiting_for_a_writer(self):
        import os
        os.mkfifo(self.workspace / 'pipe.png')
        with self.assertRaises(ValueError):
            load_conversation_thumbnail(ConversationImage('pipe.png', 'Pipe'), self.workspace)


if __name__ == '__main__':
    unittest.main()
