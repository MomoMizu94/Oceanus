""" Local PDF reading with generated documents and no live models """
from contextlib import chdir
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from weasyprint import HTML

from agent_core.loop import run_agent
from agent_core.pdf_read_limits import MAX_PDF_INPUT_BYTES
from agent_core.pdf_read_runtime import extract_pdf_page, parse_pdf_info
from agent_core.pdf_read_worker import apply_pdf_read_limits, poppler_arguments
from agent_core.tools.pdf import read_pdf
from agent_core.tools.registry import TOOL_REGISTRY
from tests.check_tool_allowlist import request, final_reply


class PDFReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = HTML(string=(
            '<style>@page { size: A4; margin: 20mm } .next { break-before: page }</style>'
            '<p>First page: café. PermissionError is just example text.</p>'
            '<p class="next">Second page: different evidence.</p>'
        )).write_pdf()
        image = Image.new('RGB', (80, 80), 'white')
        output = BytesIO()
        image.save(output, format='PDF')
        cls.scan = output.getvalue()

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / 'workspace'
        self.root.mkdir()
        self.path = self.root / 'paper.pdf'
        self.path.write_bytes(self.document)
        self.enterContext(chdir(self.root))

    def read(self, **options):
        return json.loads(read_pdf('paper.pdf', workspace_root=self.root, **options))

    def test_real_page_selection_and_page_citations(self):
        first = self.read()
        self.assertEqual(first['page_count'], 2)
        self.assertEqual(first['page'], 1)
        self.assertEqual(first['path'], str(self.path))
        self.assertEqual(first['sha256'], hashlib.sha256(self.document).hexdigest())
        self.assertIn('café', first['content'])
        self.assertIn('PermissionError', first['content'])
        self.assertNotIn('Second page', first['content'])
        self.assertEqual((first['next_page'], first['next_offset']), (2, 0))
        self.assertFalse(first['page_truncated'])
        second = self.read(page=2)
        self.assertIn('Second page', second['content'])
        self.assertNotIn('First page', second['content'])
        self.assertIsNone(second['next_page'])
        self.assertIsNone(second['next_offset'])
        self.assertEqual(second['text_status'], 'text')

    def test_real_long_page_continuation_preserves_text(self):
        complete = self.read()['content']
        first = self.read(max_chars=8)
        self.assertTrue(first['page_truncated'])
        self.assertEqual((first['next_page'], first['next_offset']), (1, 8))
        rest = self.read(page=first['next_page'], offset=first['next_offset'])
        self.assertEqual(first['content'] + rest['content'], complete)
        self.assertEqual(rest['next_page'], 2)
        self.assertEqual(self.read(offset=len(complete))['content'], '')
        with self.assertRaisesRegex(ValueError, 'offset'):
            self.read(offset=len(complete) + 1)

    def test_image_only_page_is_not_reported_as_successful_ocr(self):
        self.path.write_bytes(self.scan)
        result = self.read()
        self.assertEqual(result['text_status'], 'no_extractable_text')
        self.assertEqual(result['content'].strip(), '')
        self.assertIn('No OCR was performed', ' '.join(result['warnings']))
        self.assertIsNone(result['next_page'])

    def test_page_outside_document_and_invalid_pdf_fail(self):
        with self.assertRaisesRegex(ValueError, 'does not exist'):
            self.read(page=3)
        for content in (b'not a PDF', b'%PDF-1.7\nmalformed\n%%EOF'):
            self.path.write_bytes(content)
            with self.assertRaises(ValueError):
                self.read()

    def test_invalid_arguments_never_open_or_ask(self):
        cases = [
            {'page': 0}, {'page': True}, {'page': 10001}, {'page': '1'},
            {'offset': -1}, {'offset': True}, {'max_chars': 0},
            {'max_chars': True}, {'max_chars': 16001},
        ]
        for arguments in cases:
            with self.subTest(arguments=arguments), patch('agent_core.tools.pdf.os.open') as opened:
                approval = Mock()
                with self.assertRaises(ValueError):
                    self.read(on_file_approval=approval, **arguments)
                opened.assert_not_called()
                approval.assert_not_called()

    def test_external_denial_precedes_reading_and_parsing(self):
        outside = self.base / 'external.pdf'
        outside.write_bytes(self.document)
        Path('link.pdf').symlink_to(outside)
        for path in (str(outside), 'link.pdf'):
            with patch('agent_core.tools.pdf.os.open') as opened, patch('agent_core.tools.pdf.extract_pdf_page') as parsed:
                approval = Mock(return_value=False)
                with self.assertRaises(PermissionError):
                    read_pdf(path, workspace_root=self.root, on_file_approval=approval)
                approval.assert_called_once_with('read', str(outside))
                opened.assert_not_called()
                parsed.assert_not_called()

    def test_sensitive_file_denial_and_exact_true_requirement(self):
        sensitive = self.root / '.env.pdf'
        sensitive.write_bytes(self.document)
        for decision in (False, 1, None):
            with patch('agent_core.tools.pdf.os.open') as opened:
                approval = Mock(return_value=decision)
                with self.assertRaises(PermissionError):
                    read_pdf(str(sensitive), workspace_root=self.root, on_sensitive_approval=approval)
                approval.assert_called_once()
                opened.assert_not_called()

    def test_cancellation_after_approval_does_not_read(self):
        cancelled = False
        def approve(*args):
            nonlocal cancelled
            cancelled = True
            return True
        outside = self.base / 'external.pdf'
        outside.write_bytes(self.document)
        with patch('agent_core.tools.pdf.os.open') as opened:
            with self.assertRaises(InterruptedError):
                read_pdf(str(outside), workspace_root=self.root,
                         on_file_approval=approve, should_cancel=lambda: cancelled)
            opened.assert_not_called()

    def test_waiting_for_approval_does_not_consume_extraction_deadline(self):
        now = 0.0
        def approve(*args):
            nonlocal now
            now = 100.0
            return True
        outside = self.base / 'external.pdf'
        outside.write_bytes(self.document)
        with patch('agent_core.tools.pdf.time.monotonic', side_effect=lambda: now), patch(
            'agent_core.tools.pdf.extract_pdf_page', return_value=(1, 'Evidence')
        ) as parser:
            result = json.loads(read_pdf(str(outside), workspace_root=self.root, on_file_approval=approve))
        self.assertEqual(result['content'], 'Evidence')
        self.assertEqual(parser.call_args.kwargs['timeout'], 30.0)

    def test_fifo_and_oversized_input_never_start_parser(self):
        fifo = self.root / 'pipe.pdf'
        os.mkfifo(fifo)
        with patch('agent_core.tools.pdf.extract_pdf_page') as parsed:
            with self.assertRaisesRegex(ValueError, 'regular'):
                read_pdf(str(fifo), workspace_root=self.root)
            with self.path.open('wb') as output:
                output.truncate(MAX_PDF_INPUT_BYTES + 1)
            with self.assertRaisesRegex(ValueError, '10 MiB'):
                self.read()
            parsed.assert_not_called()

    def test_character_limits_use_characters_not_encoded_bytes(self):
        with patch('agent_core.tools.pdf.extract_pdf_page', return_value=(1, 'ä🙂abc')):
            first = self.read(max_chars=2)
            self.assertEqual(first['content'], 'ä🙂')
            self.assertEqual(first['next_offset'], 2)
            self.assertTrue(first['page_truncated'])
            last = self.read(offset=2, max_chars=3)
            self.assertEqual(last['content'], 'abc')
            self.assertFalse(last['page_truncated'])
            self.assertIsNone(last['next_page'])

    def test_permission_modes_and_allowlist_apply_in_loop(self):
        outside = self.base / 'external.pdf'
        outside.write_bytes(self.document)
        for mode in ('ask', 'auto', 'full', 'read-only'):
            for path in ('paper.pdf', str(outside)):
                history = []
                approval = Mock(return_value=False)
                replies = [request('read_pdf', arguments=json.dumps({'path': path})), final_reply()]
                with patch('agent_core.loop.call_model', side_effect=replies), patch(
                    'agent_core.tools.pdf.extract_pdf_page', return_value=(1, 'PermissionError: example')
                ) as parsed:
                    run_agent('Read it', permission_mode=mode, conversation_history=history,
                              on_file_approval=approval)
                result = json.loads(history[-2]['content'])
                if path == 'paper.pdf' or mode == 'full':
                    self.assertEqual(result['status'], 'success')
                    parsed.assert_called_once()
                    approval.assert_not_called()
                else:
                    self.assertEqual(result['status'], 'error')
                    parsed.assert_not_called()
                    approval.assert_called_once()
        with patch('agent_core.loop.call_model', side_effect=[request('read_pdf'), final_reply()]), patch(
            'agent_core.loop.get_tool_function'
        ) as lookup:
            run_agent('Read it', allowed_tools=set())
            lookup.assert_not_called()

    def test_runtime_settings_are_not_model_arguments(self):
        for key, value in (('workspace_root', '/'), ('on_file_approval', True), ('should_cancel', False)):
            arguments = {'path': 'paper.pdf', key: value}
            history = []
            with patch('agent_core.loop.call_model', side_effect=[
                request('read_pdf', arguments=json.dumps(arguments)), final_reply(),
            ]), patch('agent_core.tools.pdf.os.open') as opened:
                run_agent('Read it', permission_mode='full', conversation_history=history)
            self.assertEqual(json.loads(history[-2]['content'])['error_type'], 'TypeError')
            opened.assert_not_called()
        properties = TOOL_REGISTRY['read_pdf']['schema']['function']['parameters']['properties']
        self.assertEqual(set(properties), {'path', 'page', 'offset', 'max_chars'})


class PDFMetadataTests(unittest.TestCase):
    def test_metadata_rejects_encryption_and_ambiguous_counts(self):
        self.assertEqual(parse_pdf_info(b'Pages: 2\nEncrypted: no\n'), 2)
        cases = [b'Pages: 1\nEncrypted: yes (print:yes)\n', b'Pages: 1\n',
                 b'Pages: 0\nEncrypted: no\n', b'Pages: 10001\nEncrypted: no\n',
                 b'Pages: 1\nPages: 2\nEncrypted: no\n',
                 b'Pages: 1\nEncrypted: no\nEncrypted: no\n']
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_pdf_info(raw)

    def test_worker_commands_use_fixed_programs_and_stdin(self):
        with patch('agent_core.pdf_read_worker.shutil.which', return_value='/usr/bin/pdftotext') as which:
            arguments = poppler_arguments('text', 2)
        which.assert_called_once_with('pdftotext', path='/usr/bin:/bin')
        self.assertEqual(arguments[-2:], ['-', '-'])
        self.assertIn('2', arguments)
        with patch('agent_core.pdf_read_worker.shutil.which', return_value=None):
            with self.assertRaises(FileNotFoundError):
                poppler_arguments('info', 1)
        for operation, page in (('shell', 1), ('text', True), ('text', 0)):
            with self.assertRaises(ValueError):
                poppler_arguments(operation, page)

    def test_resource_limits_preserve_stricter_inherited_limits(self):
        with patch('resource.getrlimit', return_value=(1, 2)), patch('resource.setrlimit') as setter:
            apply_pdf_read_limits()
        self.assertEqual(setter.call_args_list[0].args, (resource.RLIMIT_AS, (1, 2)))
        self.assertEqual(setter.call_args_list[1].args, (resource.RLIMIT_CPU, (1, 2)))
        self.assertEqual(setter.call_args_list[2].args, (resource.RLIMIT_CORE, (0, 0)))


if __name__ == '__main__':
    unittest.main()
