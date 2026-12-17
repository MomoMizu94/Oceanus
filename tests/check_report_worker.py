import io
import json
import resource
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from weasyprint.urls import FatalURLFetchingError

from agent_core import report_pdf, report_worker
from agent_core.report_limits import (
    MAX_REPORT_JOB_BYTES, REPORT_CPU_SECONDS, REPORT_MEMORY_BYTES,
    REPORT_EXIT_BLOCKED, REPORT_EXIT_FAILED, REPORT_EXIT_INVALID,
    REPORT_EXIT_LIMITS, REPORT_EXIT_MEMORY,
)


@unittest.skipUnless(sys.platform.startswith("linux"), "PDF worker requires Linux")
class ReportWorkerTests(unittest.TestCase):
    def run_job(self, raw, **render_options):
        output = io.BytesIO()
        with (
            patch.object(report_worker, "_apply_report_limits"),
            patch.object(report_worker.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(raw))),
            patch.object(report_worker.sys, "stdout", SimpleNamespace(buffer=output)),
            patch.object(report_pdf, "render_report_pdf", **render_options) as render,
        ):
            status = report_worker.main()
        return status, output.getvalue(), render

    def test_success_preserves_binary_pdf_and_input(self):
        pdf = b"%PDF-1.7\n\xff\x00binary\n%%EOF\n"
        raw = json.dumps({"markdown": "Café", "title": "Report"}).encode("ascii")
        status, output, render = self.run_job(raw, return_value=pdf)
        self.assertEqual((status, output), (0, pdf))
        render.assert_called_once_with("Café", title="Report")

    def test_malformed_and_oversized_jobs_do_not_render(self):
        for raw in [b"", b"\xff", b"{", b"[]", b"{}", b'{"markdown":"Hi"}',
                    b'{"markdown":"Hi","title":"Report","path":"/tmp/out.pdf"}',
                    b"x" * (MAX_REPORT_JOB_BYTES + 1), b"[" * 2000]:
            with self.subTest(length=len(raw)):
                status, output, render = self.run_job(raw)
                self.assertEqual((status, output), (REPORT_EXIT_INVALID, b""))
                render.assert_not_called()

    def test_fixed_exit_codes_do_not_expose_exception_details(self):
        raw = b'{"markdown":"Hi","title":"Report"}'
        cases = [
            (ValueError("private report text"), REPORT_EXIT_INVALID),
            (FatalURLFetchingError("private path"), REPORT_EXIT_BLOCKED),
            (MemoryError("private text"), REPORT_EXIT_MEMORY),
            (OSError("private path"), REPORT_EXIT_FAILED),
            (RuntimeError("private details"), REPORT_EXIT_FAILED),
        ]
        for error, expected in cases:
            with self.subTest(error=type(error).__name__):
                status, output, _ = self.run_job(raw, side_effect=error)
                self.assertEqual((status, output), (expected, b""))

    def test_invalid_rendered_data_is_not_written(self):
        for pdf in [None, "text", b"", b"%PDF-1.7\npartial", b"wrong\n%%EOF"]:
            with self.subTest(value=pdf):
                status, output, _ = self.run_job(b'{"markdown":"Hi","title":"Report"}', return_value=pdf)
                self.assertEqual((status, output), (REPORT_EXIT_FAILED, b""))
        with patch.object(report_worker, "MAX_PDF_BYTES", 8):
            status, output, _ = self.run_job(
                b'{"markdown":"Hi","title":"Report"}', return_value=b"%PDF-1.7\n%%EOF",
            )
        self.assertEqual((status, output), (REPORT_EXIT_FAILED, b""))

    def test_limit_setup_failure_stops_before_reading_or_rendering(self):
        with (
            patch.object(report_worker, "_apply_report_limits", side_effect=OSError),
            patch.object(report_worker.sys, "stdin") as source,
            patch.object(report_pdf, "render_report_pdf") as render,
        ):
            self.assertEqual(report_worker.main(), REPORT_EXIT_LIMITS)
        source.buffer.read.assert_not_called()
        render.assert_not_called()

    def test_existing_stricter_limits_are_not_raised(self):
        with (
            patch.object(resource, "getrlimit", return_value=(1, 2)),
            patch.object(resource, "setrlimit") as set_limit,
        ):
            report_worker._apply_report_limits()
        self.assertEqual(set_limit.call_args_list[0].args[1], (1, 2))
        self.assertEqual(set_limit.call_args_list[1].args[1], (1, 2))
        self.assertEqual(set_limit.call_args_list[2].args[1], (0, 0))

    def run_child(self, source, timeout=5):
        root = str(Path(__file__).resolve().parent.parent)
        bootstrap = "import sys; sys.path.insert(0, sys.argv[1]); "
        return subprocess.run(
            [sys.executable, "-I", "-c", bootstrap + source, root],
            cwd="/", env={}, capture_output=True, timeout=timeout,
        )

    def test_real_limits_and_import_order(self):
        source = '''
import json, resource
from agent_core import report_worker
assert "weasyprint" not in sys.modules
report_worker._apply_report_limits()
print(json.dumps([resource.getrlimit(kind) for kind in
                 (resource.RLIMIT_AS, resource.RLIMIT_CPU, resource.RLIMIT_CORE)]))
'''
        result = self.run_child(source)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        memory, cpu, core = json.loads(result.stdout)
        self.assertLessEqual(memory[1], REPORT_MEMORY_BYTES)
        self.assertLessEqual(cpu[0], REPORT_CPU_SECONDS)
        self.assertLessEqual(cpu[1], REPORT_CPU_SECONDS + 1)
        self.assertEqual(core, [0, 0])

    def test_memory_limit_actually_prevents_a_large_allocation(self):
        source = '''
from agent_core import report_worker
report_worker.REPORT_MEMORY_BYTES = 64 * 1024 * 1024
report_worker._apply_report_limits()
try:
    bytearray(128 * 1024 * 1024)
except MemoryError:
    print("bounded")
'''
        result = self.run_child(source)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout, b"bounded\n")

    def test_cpu_limit_stops_a_busy_worker(self):
        import signal

        source = '''
from agent_core import report_worker
report_worker.REPORT_CPU_SECONDS = 1
report_worker._apply_report_limits()
while True:
    pass
'''
        result = self.run_child(source)
        self.assertIn(result.returncode, [-signal.SIGXCPU, -signal.SIGKILL])


if __name__ == "__main__":
    unittest.main()
