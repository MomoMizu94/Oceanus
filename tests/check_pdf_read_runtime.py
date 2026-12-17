""" Bounded PDF subprocess transport without live models or network requests """
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from agent_core import pdf_read_runtime as runtime
from agent_core import pdf_read_worker as worker
from agent_core.pdf_read_limits import (
    MAX_PDF_INFO_BYTES, MAX_PDF_INPUT_BYTES, PDF_EXIT_LIMITS, PDF_EXIT_UNAVAILABLE,
)


PDF = b'%PDF-1.7\nFixture'


class PDFReadRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.real_launch = subprocess.Popen
        self.children = []
        self.addCleanup(self.check_cleanup)

    def check_cleanup(self):
        for process in self.children:
            running = process.poll() is None
            if running:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
            self.assertFalse(running, 'PDF parser was left running')
            self.assertTrue(process.stdin.closed)
            self.assertTrue(process.stdout.closed)

    def dummy(self, source):
        def launch(arguments, **options):
            self.assertEqual(arguments[:4], [sys.executable, '-I', '-c', runtime.PDF_READ_WORKER_START])
            self.assertEqual(arguments[-2:], ['info', '1'])
            self.assertEqual(options['env'], {})
            self.assertEqual(options['cwd'], '/')
            self.assertFalse(options['shell'])
            self.assertTrue(options['start_new_session'])
            self.assertEqual(options['stderr'], subprocess.DEVNULL)
            process = self.real_launch([sys.executable, '-I', '-c', source], **options)
            self.children.append(process)
            return process
        return patch.object(runtime.subprocess, 'Popen', side_effect=launch)

    def capture(self, data=PDF, timeout=3, should_cancel=None):
        return runtime._capture_pdf_command(
            data, 'info', 1, deadline=time.monotonic() + timeout,
            should_cancel=should_cancel,
        )

    def test_input_is_bytes_over_stdin_without_inherited_credentials(self):
        source = '''
import os, sys
assert sys.flags.isolated
assert not any(os.environ.get(name) for name in ('OPENAI_API_KEY', 'HOME', 'PYTHONPATH'))
assert os.getcwd() == '/'
body = sys.stdin.buffer.read()
assert body.startswith(b'%PDF-')
sys.stdout.buffer.write(b'Pages: 1\\nEncrypted: no\\n')
'''
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'fixture', 'PYTHONPATH': '/fixture'}):
            with self.dummy(source):
                self.assertEqual(self.capture(), b'Pages: 1\nEncrypted: no\n')

    def test_large_input_handles_pipe_backpressure(self):
        source = f'''
import sys
body = sys.stdin.buffer.read()
assert len(body) == {MAX_PDF_INPUT_BYTES}
print('complete')
'''
        data = b'%PDF-' + b'x' * (MAX_PDF_INPUT_BYTES - 5)
        with self.dummy(source):
            self.assertEqual(self.capture(data=data), b'complete\n')

    def test_reply_overflow_stops_worker(self):
        source = f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write(b'x' * {MAX_PDF_INFO_BYTES + 1}); sys.stdout.flush()"
        with self.dummy(source):
            with self.assertRaisesRegex(ValueError, 'extraction limit'):
                self.capture()

    def test_exact_reply_limit_is_accepted(self):
        source = f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write(b'x' * {MAX_PDF_INFO_BYTES})"
        with self.dummy(source):
            self.assertEqual(len(self.capture()), MAX_PDF_INFO_BYTES)

    def test_unread_stdin_and_open_pipe_cannot_block_deadline(self):
        with self.dummy('import time; time.sleep(20)'):
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                self.capture(data=b'x' * MAX_PDF_INPUT_BYTES, timeout=0.15)
            self.assertLess(time.monotonic() - started, 2)

    def test_cancellation_during_read_stops_worker(self):
        started = time.monotonic()
        with self.dummy('import sys, time; sys.stdin.buffer.read(); time.sleep(20)'):
            with self.assertRaises(InterruptedError):
                self.capture(should_cancel=lambda: time.monotonic() - started > 0.1)

    def test_cancellation_before_start_prevents_process(self):
        with patch.object(runtime.subprocess, 'Popen') as launch:
            with self.assertRaises(InterruptedError):
                self.capture(should_cancel=lambda: True)
            launch.assert_not_called()

    def test_nonzero_exits_and_incomplete_input_never_return_partial_output(self):
        for status, error in ((PDF_EXIT_UNAVAILABLE, OSError), (PDF_EXIT_LIMITS, OSError), (1, ValueError), (3, ValueError)):
            source = f"import sys; sys.stdin.buffer.read(); print('partial'); sys.exit({status})"
            with self.subTest(status=status), self.dummy(source):
                with self.assertRaises(error):
                    self.capture()
        with self.dummy('print("partial")'):
            with self.assertRaisesRegex(OSError, 'complete input'):
                self.capture(data=b'x' * MAX_PDF_INPUT_BYTES)

    def test_encrypted_info_prevents_text_extraction(self):
        with patch.object(runtime, '_capture_pdf_command', return_value=b'Pages: 2\nEncrypted: yes\n') as capture:
            with self.assertRaisesRegex(ValueError, 'Encrypted'):
                runtime.extract_pdf_page(PDF, 1)
        capture.assert_called_once()
        self.assertEqual(capture.call_args.args[1], 'info')

    def test_invalid_input_does_not_launch(self):
        with patch.object(runtime.subprocess, 'Popen') as launch:
            for timeout in (0, -1, True, '1', float('inf'), float('nan')):
                with self.assertRaises(ValueError):
                    runtime.extract_pdf_page(PDF, 1, timeout=timeout)
            for data, page in ((b'bad', 1), (PDF, True), (PDF, 0), (PDF, 10001),
                               (b'%PDF-' + b'x' * MAX_PDF_INPUT_BYTES, 1)):
                with self.assertRaises(ValueError):
                    runtime.extract_pdf_page(data, page)
            with patch.object(runtime.sys, 'platform', 'win32'):
                with self.assertRaises(OSError):
                    runtime.extract_pdf_page(PDF, 1)
            launch.assert_not_called()

    def test_worker_uses_offline_sandbox_without_workspace_mount(self):
        order = []
        def limit():
            order.append('limits')
        def launch(program, arguments, environment):
            order.append('launch')
            self.assertIn('--unshare-net', arguments)
            self.assertIn('--die-with-parent', arguments)
            self.assertIn('--clearenv', arguments)
            self.assertNotIn('--bind', arguments)
            self.assertNotIn('--bind-fd', arguments)
            self.assertEqual(arguments[-2:], ['-', '-'])
            self.assertNotIn('OPENAI_API_KEY', environment)
            self.assertNotIn(str(Path.cwd()), arguments)
            raise OSError('Stop before exec')
        with patch.object(worker, 'apply_pdf_read_limits', side_effect=limit), patch.object(
            worker.os, 'execve', side_effect=launch
        ), patch.dict(os.environ, {'OPENAI_API_KEY': 'fixture'}):
            self.assertEqual(worker.main(['text', '1']), PDF_EXIT_UNAVAILABLE)
        self.assertEqual(order, ['limits', 'launch'])


if __name__ == '__main__':
    unittest.main()
