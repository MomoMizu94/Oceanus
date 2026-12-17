""" Check approved image snapshots and offline PDF embedding """
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from weasyprint.urls import FatalURLFetchingError

from agent_core import report_images
from agent_core.report_markdown import image_sources, render_markdown_html
from agent_core.report_pdf import NoResourceFetcher
from agent_core.report_runtime import render_report_pdf_in_worker
from agent_core.tools.reports import export_pdf


def picture_bytes(format='PNG', size=(120, 60)):
    output = io.BytesIO()
    Image.new('RGB', size, '#346ea5').save(output, format=format)
    return output.getvalue()


class ReportImageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / 'workspace'
        self.root.mkdir()
        self.reports = self.root / 'reports'
        self.reports.mkdir()
        self.source = self.reports / 'report.md'
        self.image = self.reports / 'chart one.png'
        self.image.write_bytes(picture_bytes())
        self.markdown = '# Results\n\n![A chart](chart%20one.png)\n'
        self.source.write_text(self.markdown)

    def collect(self, markdown=None, **options):
        return report_images.collect_report_images(
            self.markdown if markdown is None else markdown, self.source,
            workspace_root=self.root, **options,
        )

    def export(self, **options):
        return json.loads(export_pdf('reports/report.md', 'report.pdf', workspace_root=self.root, **options))

    def test_relative_paths_are_based_on_markdown_and_metadata_matches_snapshot(self):
        images, metadata = self.collect()
        original = self.image.read_bytes()
        self.assertEqual(base64.b64decode(images['chart%20one.png']), original)
        self.assertEqual(metadata[0]['path'], str(self.image))
        self.assertEqual(metadata[0]['bytes'], len(original))
        self.image.write_bytes(b'changed after snapshot')
        urls, resources = report_images.decode_report_images(images)
        self.assertEqual(resources[urls['chart%20one.png']][0], original)

    def test_destination_uses_workspace_while_images_use_markdown_directory(self):
        nested_pdf = self.reports / 'report.pdf'
        nested_pdf.write_bytes(b'Existing nested report')
        (self.root / 'chart one.png').write_bytes(b'Wrong directory: do not read this image')
        result = self.export()
        self.assertEqual(result['path'], str(self.root / 'report.pdf'))
        self.assertTrue((self.root / 'report.pdf').read_bytes().startswith(b'%PDF-'))
        self.assertEqual(result['images'][0]['path'], str(self.image))
        self.assertEqual(nested_pdf.read_bytes(), b'Existing nested report')

    def test_reference_images_work_but_code_and_raw_html_are_not_resources(self):
        markdown = ('![First][chart]\n\n![Again][chart]\n\n[chart]: chart%20one.png\n\n'
                    '`![Inline](absent.png)`\n\n```\n![Code](absent2.png)\n```\n'
                    '<img src="absent3.png">')
        self.assertEqual(image_sources(markdown), ['chart%20one.png'])
        images, _ = self.collect(markdown)
        urls, _ = report_images.decode_report_images(images)
        rendered = render_markdown_html(markdown, image_urls=urls)
        self.assertEqual(rendered.count('<img '), 2)
        self.assertIn('&lt;img', rendered)

    def test_missing_snapshot_fails_instead_of_silently_omitting_image(self):
        with self.assertRaisesRegex(ValueError, 'approved snapshot'):
            render_markdown_html(self.markdown, image_urls={})

    def test_remote_and_data_images_fail_without_opening_files(self):
        for reference in ('https://example.org/a.png', '//example.org/a.png',
                          'data:image/png;base64,aGVsbG8=', 'chart.png?x=1', 'chart.png#x'):
            with self.subTest(reference=reference), patch.object(report_images.os, 'open') as opened:
                with self.assertRaisesRegex(ValueError, 'local paths'):
                    self.collect(f'![Image]({reference})')
                opened.assert_not_called()

    def test_external_and_sensitive_images_require_their_own_approvals(self):
        external = self.base / 'external.png'
        external.write_bytes(picture_bytes())
        for target in (external, self.root / '.env'):
            if not target.exists():
                target.write_bytes(picture_bytes())
            with self.subTest(target=target), patch.object(report_images.os, 'open') as opened:
                with self.assertRaises(PermissionError):
                    self.collect(f'![Image]({target})')
                opened.assert_not_called()
        approval = Mock(return_value=True)
        images, _ = self.collect(f'![Image]({external})', on_file_approval=approval)
        self.assertEqual(len(images), 1)
        approval.assert_called_once_with('read', str(external))

    def test_symlink_to_external_image_does_not_bypass_approval(self):
        external = self.base / 'external.png'
        external.write_bytes(picture_bytes())
        link = self.reports / 'linked.png'
        link.symlink_to(external)
        with self.assertRaises(PermissionError):
            self.collect('![Image](linked.png)')

    def test_cancellation_after_approval_prevents_read(self):
        external = self.base / 'external.png'
        external.write_bytes(picture_bytes())
        cancelled = False

        def approve(*args):
            nonlocal cancelled
            cancelled = True
            return True

        with patch.object(report_images.os, 'open') as opened, self.assertRaises(InterruptedError):
            self.collect(f'![Image]({external})', on_file_approval=approve, should_cancel=lambda: cancelled)
        opened.assert_not_called()

    def test_count_and_byte_limits_fail_before_publication(self):
        with patch.object(report_images, 'MAX_REPORT_IMAGES', 1), self.assertRaises(ValueError):
            self.collect('![One](one.png) ![Two](two.png)')
        with patch.object(report_images, 'MAX_IMAGE_BYTES', 1), self.assertRaises(ValueError):
            self.collect()
        with patch.object(report_images, 'MAX_REPORT_IMAGE_BYTES', 1), self.assertRaises(ValueError):
            self.collect()
        with self.assertRaises(FileNotFoundError):
            self.collect('![Missing](missing.png)')

    def test_pipe_image_is_rejected_without_waiting_for_a_writer(self):
        os.mkfifo(self.reports / 'pipe.png')
        with self.assertRaisesRegex(ValueError, 'regular files'):
            self.collect('![Image](pipe.png)')

    def test_animated_image_is_rejected(self):
        output = io.BytesIO()
        first = Image.new('RGB', (8, 8), 'red')
        second = Image.new('RGB', (8, 8), 'blue')
        first.save(output, format='PNG', save_all=True, append_images=[second], duration=100, loop=0)
        with self.assertRaisesRegex(ValueError, 'Animated'):
            report_images.decode_report_images({'x': base64.b64encode(output.getvalue()).decode()})

    def test_read_only_export_still_requires_write_approval(self):
        with self.assertRaises(PermissionError):
            self.export(require_write_approval=True)
        self.assertFalse((self.root / 'report.pdf').exists())

    def test_formats_and_pixel_budget_are_validated_from_bytes(self):
        for format in ('PNG', 'JPEG', 'WEBP'):
            images = {'image.bin': base64.b64encode(picture_bytes(format)).decode()}
            urls, resources = report_images.decode_report_images(images)
            self.assertEqual(resources[urls['image.bin']][1], 'image/' + format.lower())
        images = {'image.png': base64.b64encode(picture_bytes()).decode()}
        with patch.object(report_images, 'MAX_REPORT_IMAGE_PIXELS', 1), self.assertRaises(ValueError):
            report_images.decode_report_images(images)
        with patch.object(report_images, 'MAX_REPORT_IMAGE_BYTES', 1), self.assertRaises(ValueError):
            report_images.decode_report_images(images)
        for raw in (b'<svg xmlns="http://www.w3.org/2000/svg"/>', b'not an image', picture_bytes()[:30]):
            with self.subTest(raw=raw[:10]), self.assertRaises(ValueError):
                report_images.decode_report_images({'x': base64.b64encode(raw).decode()})
        with self.assertRaises(ValueError):
            report_images.decode_report_images({'x': 'invalid base64!'})

    def test_fetcher_serves_only_approved_memory_resources(self):
        images, _ = self.collect()
        urls, resources = report_images.decode_report_images(images)
        fetcher = NoResourceFetcher(resources)
        self.assertEqual(fetcher.fetch(urls['chart%20one.png']).read(), self.image.read_bytes())
        for url in ('https://example.org/a.png', 'file:///etc/passwd',
                    'https://oceanus.invalid/report-images/999', 'data:image/png;base64,aGVsbG8='):
            with self.subTest(url=url), self.assertRaises(FatalURLFetchingError):
                fetcher.fetch(url)

    @unittest.skipUnless(shutil.which('pdfimages'), 'pdfimages is not installed')
    def test_real_export_embeds_image_and_preserves_source(self):
        result = self.export()
        inspected = subprocess.run(['pdfimages', '-list', result['path']], capture_output=True,
                                   text=True, check=True, timeout=10)
        self.assertRegex(inspected.stdout, r'image\s+120\s+60')
        self.assertEqual(result['images'][0]['path'], str(self.image))
        self.assertEqual(self.source.read_text(), self.markdown)
        self.assertEqual(self.image.read_bytes(), picture_bytes())
        with self.assertRaises(FileExistsError):
            self.export()

    def test_invalid_image_or_denied_read_does_not_publish_pdf(self):
        self.image.write_bytes(b'invalid image')
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse((self.root / 'report.pdf').exists())
        external = self.base / 'outside.png'
        external.write_bytes(picture_bytes())
        self.source.write_text(f'![Image]({external})')
        with self.assertRaises(PermissionError):
            self.export()
        self.assertFalse((self.root / 'report.pdf').exists())

    def test_worker_rejects_bad_images_and_unmatched_references(self):
        for images in ({'x': 'not base64'}, {'x': base64.b64encode(b'not an image').decode()}, {}):
            with self.subTest(images=images), self.assertRaises(ValueError):
                render_report_pdf_in_worker('![Image](x)', images=images, timeout=10)


if __name__ == '__main__':
    unittest.main()
