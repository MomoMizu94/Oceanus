"""Exercise the reader with local test commands, never models or user commands."""
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from agent_core.shell_capture import OutputBuffer, capture_shell
from agent_core.shell_sandbox import ShellSandboxError


@unittest.skipUnless(sys.platform == "linux", "The shell sandbox requires Linux.")
class ShellReaderTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.processes = []
        self.addCleanup(self.clean_processes)
        real_popen = subprocess.Popen

        def launch(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            self.processes.append(process)
            return process

        process_patch = patch("agent_core.shell_capture.subprocess.Popen", side_effect=launch)
        self.launch = process_patch.start()
        self.addCleanup(process_patch.stop)

    def clean_processes(self):
        # Test-owned groups only. This also cleans up after failed assertions.
        for process in self.processes:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=2)
            for pipe in (process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()

    def run_python(self, code, **options):
        # Use the interpreter available in the sandbox, not the host test venv.
        command = "exec " + shlex.join(["/usr/bin/python3", "-c", code])
        return capture_shell(command, cwd=str(self.root), **options)

    def assert_process_closed(self):
        self.assertEqual(len(self.processes), 1)
        process = self.processes[0]
        self.assertIsNotNone(process.returncode)
        self.assertTrue(process.stdout.closed)
        self.assertTrue(process.stderr.closed)

    def test_exit_code_cwd_stdin_and_separate_streams(self):
        result = self.run_python(
            "import json, os, sys; "
            "print(json.dumps({'cwd': os.getcwd(), 'stdin': sys.stdin.read()})); "
            "os.write(2, b'warning\\r\\n'); sys.exit(7)"
        )
        self.assertEqual(result["returncode"], 7)
        self.assertFalse(result["timed_out"])
        self.assertFalse(result["capture_incomplete"])
        self.assertEqual(json.loads(result["stdout"]["content"]), {
            "cwd": str(self.root), "stdin": "",
        })
        self.assertEqual(result["stderr"]["content"], "warning\r\n")
        self.assert_process_closed()

    def test_empty_successful_command(self):
        result = self.run_python("pass")
        self.assertEqual(result["returncode"], 0)
        self.assertFalse(result["timed_out"])
        for name in ("stdout", "stderr"):
            self.assertEqual(result[name], {
                "content": "", "stored_chars": 0,
                "original_chars": 0, "truncated": False,
            })

    def test_both_pipes_are_drained_past_the_storage_cap_in_small_reads(self):
        sizes = []
        real_feed = OutputBuffer.feed

        def record_feed(buffer, data):
            sizes.append(len(data))
            return real_feed(buffer, data)

        code = (
            "import os\n"
            "for _ in range(128):\n"
            "    os.write(1, b'a' * 4096)\n"
            "    os.write(2, b'b' * 4096)\n"
        )
        with patch.object(OutputBuffer, "feed", record_feed):
            result = self.run_python(code, max_chars=17, timeout=5)
        self.assertFalse(result["timed_out"])
        self.assertFalse(result["capture_incomplete"])
        for name, character in (("stdout", "a"), ("stderr", "b")):
            self.assertEqual(result[name], {
                "content": character * 17, "stored_chars": 17,
                "original_chars": 128 * 4096, "truncated": True,
            })
        self.assertTrue(sizes)
        self.assertLessEqual(max(sizes), 4096)
        self.assert_process_closed()

    def test_unicode_invalid_bytes_and_final_incomplete_character(self):
        data = "α🙂日本語".encode("utf-8") + b"\xff\xe2"
        result = self.run_python(f"import os; os.write(1, {data!r})")
        text = "α🙂日本語\ufffd\ufffd"
        self.assertEqual(result["stdout"]["content"], text)
        self.assertEqual(result["stdout"]["original_chars"], len(text))

    def test_timeout_keeps_partial_output_and_reaps_process(self):
        result = self.run_python(
            "import os, time; os.write(1, b'before\\xe2'); "
            "os.write(2, b'partial error'); time.sleep(10)", timeout=1,
        )
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["capture_incomplete"])
        self.assertEqual(result["returncode"], -signal.SIGKILL)
        self.assertEqual(result["stdout"]["content"], "before\ufffd")
        self.assertEqual(result["stderr"]["content"], "partial error")
        self.assert_process_closed()

    def test_timeout_still_applies_after_both_pipes_close(self):
        started = time.monotonic()
        result = self.run_python(
            "import os, time; os.close(1); os.close(2); time.sleep(10)", timeout=0.3,
        )
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["capture_incomplete"])
        self.assertLess(time.monotonic() - started, 3)
        self.assert_process_closed()

    def test_descendant_is_stopped_when_sandbox_command_exits(self):
        result = self.run_python(
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)']); "
            "print('parent done', flush=True)", timeout=1,
        )
        # Bubblewrap ends the PID namespace after the main command exits.
        # Its sleeping child cannot keep the output pipes open on the host.
        self.assertEqual(result["returncode"], 0)
        self.assertFalse(result["timed_out"])
        self.assertFalse(result["capture_incomplete"])
        self.assertEqual(result["stdout"]["content"], "parent done\n")
        self.assert_process_closed()

    def test_detached_descendant_does_not_hold_reader_open_indefinitely(self):
        # Never use a PID reported inside the sandbox to signal a host process.
        # Keep the main command alive so the capture timeout ends the whole job.
        code = (
            "import subprocess, sys, time; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'], "
            "start_new_session=True); "
            "print('detached child started', flush=True); time.sleep(10)"
        )
        started = time.monotonic()
        result = self.run_python(code, timeout=1)
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["capture_incomplete"])
        self.assertEqual(result["returncode"], -signal.SIGKILL)
        self.assertEqual(result["stdout"]["content"], "detached child started\n")
        self.assertLess(time.monotonic() - started, 4)
        self.assert_process_closed()

    def test_read_failure_closes_pipes_and_stops_command(self):
        with patch.object(OutputBuffer, "feed", side_effect=OSError("simulated read failure")):
            with self.assertRaisesRegex(OSError, "simulated read failure"):
                self.run_python("import os, time; os.write(1, b'hello'); time.sleep(10)")
        self.assert_process_closed()

    def test_registration_failure_closes_pipes_and_stops_command(self):
        import selectors
        reader = selectors.DefaultSelector()
        with patch("agent_core.shell_capture.selectors.DefaultSelector", return_value=reader):
            with patch.object(reader, "register", side_effect=OSError("registration failed")):
                with self.assertRaisesRegex(OSError, "registration failed"):
                    self.run_python("import time; time.sleep(10)")
        self.assert_process_closed()

    def test_invalid_limits_fail_before_launch(self):
        for value in (0, -1, float("nan"), float("inf"), True, "60"):
            with self.subTest(timeout=value):
                with self.assertRaises(ValueError):
                    self.run_python("pass", timeout=value)
        with self.assertRaises(ValueError):
            self.run_python("pass", max_chars=0)
        self.launch.assert_not_called()

    def test_unsupported_platform_fails_before_launch(self):
        with patch("agent_core.shell_capture.os.name", "nt"):
            with self.assertRaises(ShellSandboxError):
                capture_shell("unused", cwd=str(self.root))
        self.launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
