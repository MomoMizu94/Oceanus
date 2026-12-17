import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_core import report_runtime
from agent_core.report_limits import MAX_REPORT_JOB_BYTES


PDF = b"%PDF-1.7\n%%EOF\n"


@unittest.skipUnless(sys.platform.startswith("linux"), "PDF worker requires Linux")
class ReportRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.real_popen = subprocess.Popen
        self.processes = []
        self.addCleanup(self.check_children_stopped)

    def check_children_stopped(self):
        for process in self.processes:
            running = process.poll() is None
            if running:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
            self.assertFalse(running, "PDF worker was left running")
            self.assertTrue(process.stdin.closed)
            self.assertTrue(process.stdout.closed)

    def launch_dummy(self, source):
        def launch(arguments, **options):
            self.assertEqual(arguments, [
                sys.executable, "-I", "-c", report_runtime.REPORT_WORKER_START,
                str(Path(report_runtime.__file__).resolve().parent.parent),
            ])
            self.assertEqual(options["env"], {})
            self.assertEqual(options["cwd"], "/")
            self.assertIs(options["shell"], False)
            self.assertIs(options["start_new_session"], True)
            self.assertEqual(options["stderr"], subprocess.DEVNULL)
            process = self.real_popen([sys.executable, "-I", "-c", source], **options)
            self.processes.append(process)
            return process
        return patch.object(report_runtime.subprocess, "Popen", side_effect=launch)

    def test_real_worker_renders_unicode_report(self):
        result = report_runtime.render_report_pdf_in_worker("# Café\n\nReport", timeout=10)
        self.assertTrue(result.startswith(b"%PDF-"))
        self.assertTrue(result.rstrip().endswith(b"%%EOF"))

    def test_large_unicode_job_is_sent_through_stdin(self):
        source = f'''
import json, sys
job = json.loads(sys.stdin.buffer.read().decode("ascii"))
assert job == {{"markdown": "🐙" * 200_000, "title": "Café"}}
sys.stdout.buffer.write({PDF!r})
'''
        with self.launch_dummy(source):
            result = report_runtime.render_report_pdf_in_worker("🐙" * 200_000, title="Café", timeout=5)
        self.assertEqual(result, PDF)
        self.assertLessEqual(len(report_runtime._encode_report_job("🐙" * 200_000, "🐙" * 200)), MAX_REPORT_JOB_BYTES)

    def test_worker_does_not_inherit_credentials_or_python_settings(self):
        source = f'''
import os, sys
sys.stdin.buffer.read()
assert not any(os.environ.get(key) for key in ("OPENAI_API_KEY", "TAVILY_API_KEY", "HTTPS_PROXY", "PYTHONPATH"))
assert sys.flags.isolated and os.getcwd() == "/"
sys.stdout.buffer.write({PDF!r})
'''
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-secret", "PYTHONPATH": "/fake"}):
            with self.launch_dummy(source):
                self.assertEqual(report_runtime.render_report_pdf_in_worker("Report"), PDF)

    def test_invalid_input_never_launches(self):
        with patch.object(report_runtime.subprocess, "Popen") as launch:
            for timeout in [0, -1, True, "60", float("inf"), float("nan")]:
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    report_runtime.render_report_pdf_in_worker("Report", timeout=timeout)
            for markdown, title in [(None, "Report"), ("", "Report"), ("a\x00b", "Report"),
                                    ("a" * 200_001, "Report"), ("Report", None), ("Report", " "),
                                    ("Report", "a" * 201), ("Report", "a\x00b")]:
                with self.assertRaises(ValueError):
                    report_runtime.render_report_pdf_in_worker(markdown, title=title)
            with patch.object(report_runtime.sys, "platform", "win32"):
                with self.assertRaises(OSError):
                    report_runtime.render_report_pdf_in_worker("Report")
        launch.assert_not_called()

    def test_cancel_before_launch(self):
        with patch.object(report_runtime.subprocess, "Popen") as launch:
            with self.assertRaises(InterruptedError):
                report_runtime.render_report_pdf_in_worker("Report", should_cancel=lambda: True)
        launch.assert_not_called()

    def test_timeout_while_worker_does_not_read_large_input(self):
        started = time.monotonic()
        with self.launch_dummy("import time; time.sleep(30)"):
            with self.assertRaises(TimeoutError):
                report_runtime.render_report_pdf_in_worker("a" * 200_000, timeout=0.3)
        self.assertLess(time.monotonic() - started, 3)

    def test_cancel_during_rendering(self):
        started = time.monotonic()

        def should_cancel():
            return time.monotonic() - started >= 0.2

        with self.launch_dummy("import sys, time; sys.stdin.buffer.read(); time.sleep(30)"):
            with self.assertRaises(InterruptedError):
                report_runtime.render_report_pdf_in_worker("Report", should_cancel=should_cancel)
        self.assertLess(time.monotonic() - started, 3)

    def test_closed_output_does_not_bypass_deadline(self):
        with self.launch_dummy("import os, sys, time; sys.stdin.buffer.read(); os.close(1); time.sleep(30)"):
            with self.assertRaises(TimeoutError):
                report_runtime.render_report_pdf_in_worker("Report", timeout=0.3)

    def test_output_does_not_reset_deadline(self):
        source = '''
import sys, time
sys.stdin.buffer.read()
while True:
    sys.stdout.buffer.write(b"x")
    sys.stdout.buffer.flush()
    time.sleep(0.02)
'''
        with self.launch_dummy(source):
            with self.assertRaises(TimeoutError):
                report_runtime.render_report_pdf_in_worker("Report", timeout=0.3)

    def test_output_boundary_and_overflow(self):
        for size in [1024, 1025]:
            pdf = b"%PDF-1.7\n" + b"x" * (size - 15) + b"\n%%EOF"
            self.assertEqual(len(pdf), size)
            source = f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write({pdf!r})"
            with self.subTest(size=size), patch.object(report_runtime, "MAX_PDF_BYTES", 1024), self.launch_dummy(source):
                if size == 1024:
                    self.assertEqual(report_runtime.render_report_pdf_in_worker("Report"), pdf)
                else:
                    with self.assertRaisesRegex(OSError, "too large"):
                        report_runtime.render_report_pdf_in_worker("Report")

    def test_invalid_and_partial_pdf_replies_are_rejected(self):
        for reply in [b"", b"text", b"%PDF-1.7\npartial", b"wrong\n%%EOF"]:
            source = f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write({reply!r})"
            with self.subTest(reply=reply), self.launch_dummy(source):
                with self.assertRaisesRegex(OSError, "invalid PDF"):
                    report_runtime.render_report_pdf_in_worker("Report")

    def test_error_codes_and_crashes_never_return_a_partial_result(self):
        cases = [(2, ValueError), (3, PermissionError), (4, OSError), (5, OSError), (6, OSError), (9, OSError)]
        for code, error in cases:
            source = f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write({PDF!r}); print('private detail', file=sys.stderr); sys.exit({code})"
            with self.subTest(code=code), self.launch_dummy(source):
                with self.assertRaises(error) as caught:
                    report_runtime.render_report_pdf_in_worker("Report")
                self.assertNotIn("private detail", str(caught.exception))

    def test_cpu_signal_maps_to_timeout(self):
        source = "import os, resource, signal, sys; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); sys.stdin.buffer.read(); os.kill(os.getpid(), signal.SIGXCPU)"
        with self.launch_dummy(source):
            with self.assertRaisesRegex(TimeoutError, "CPU"):
                report_runtime.render_report_pdf_in_worker("Report")

    def test_closed_stdin_does_not_accept_an_unsent_job(self):
        source = f"import os, sys; os.close(0); sys.stdout.buffer.write({PDF!r})"
        with self.launch_dummy(source):
            with self.assertRaisesRegex(OSError, "complete request"):
                report_runtime.render_report_pdf_in_worker("a" * 200_000)

    def test_cancellation_after_exit_discards_pdf(self):
        def should_cancel():
            return bool(self.processes and self.processes[0].poll() is not None)

        source = f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write({PDF!r})"
        with self.launch_dummy(source):
            with self.assertRaises(InterruptedError):
                report_runtime.render_report_pdf_in_worker("Report", should_cancel=should_cancel)

    def test_callback_failure_stops_worker(self):
        def should_cancel():
            if self.processes:
                raise RuntimeError("callback failed")
            return False

        with self.launch_dummy("import time; time.sleep(30)"):
            with self.assertRaisesRegex(RuntimeError, "callback failed"):
                report_runtime.render_report_pdf_in_worker("Report", should_cancel=should_cancel)

    def test_cleanup_stops_descendant_after_leader_exit(self):
        with TemporaryDirectory() as directory:
            pid_path = Path(directory) / "child.pid"
            source = f'''
import os, sys, time
sys.stdin.buffer.read()
child = os.fork()
if child == 0:
    os.close(0)
    os.close(1)
    time.sleep(30)
else:
    with open({str(pid_path)!r}, "w") as output:
        output.write(str(child))
    sys.stdout.buffer.write({PDF!r})
'''
            with self.launch_dummy(source):
                self.assertEqual(report_runtime.render_report_pdf_in_worker("Report"), PDF)
            child = int(pid_path.read_text())
            status_path = Path(f"/proc/{child}/stat")
            deadline = time.monotonic() + 2
            while status_path.exists() and time.monotonic() < deadline:
                try:
                    state = status_path.read_text().split(") ", 1)[1][0]
                except FileNotFoundError:
                    break
                if state == "Z":
                    break
                time.sleep(0.01)
            else:
                if status_path.exists():
                    os.kill(child, signal.SIGKILL)
                    self.fail("Worker descendant was left running")


if __name__ == "__main__":
    unittest.main()
