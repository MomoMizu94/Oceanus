"""Exercise real child processes without DNS lookups or HTTP requests."""
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_core import fetch_runtime


class FetchRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.real_popen = subprocess.Popen
        self.processes = []
        self.addCleanup(self.check_children_stopped)

    def check_children_stopped(self):
        for process in self.processes:
            running = process.poll() is None
            if running:
                # Prevent a failing test from leaving a process behind.
                process.kill()
                process.wait(timeout=2)
            self.assertFalse(running, "Controller left its child running")
            self.assertTrue(process.stdin.closed)
            self.assertTrue(process.stdout.closed)

    def launch_dummy(self, source):
        def launch(arguments, **options):
            # Check the real launch configuration before substituting a local
            # test program. Keep the actual pipes, environment, and process flags.
            self.assertEqual(arguments, [
                sys.executable, "-I", "-c", fetch_runtime.FETCH_WORKER_START,
                str(Path(fetch_runtime.__file__).resolve().parent.parent),
            ])
            self.assertEqual(options["env"], {})
            self.assertEqual(options["cwd"], "/")
            self.assertIs(options["shell"], False)
            self.assertIs(options["start_new_session"], True)
            self.assertEqual(options["stderr"], subprocess.DEVNULL)
            process = self.real_popen([sys.executable, "-I", "-c", source], **options)
            self.processes.append(process)
            return process
        return patch.object(fetch_runtime.subprocess, "Popen", side_effect=launch)

    def test_real_worker_imports_and_rejects_non_web_url_without_network(self):
        # The real worker rejects this scheme before DNS or socket activity.
        result = fetch_runtime._collect_fetch_reply("file:///not-a-web-page", timeout=5)
        reply = json.loads(result)
        self.assertEqual(reply["status"], "error")
        self.assertEqual(reply["error_type"], "ValueError")

    def test_url_is_sent_only_in_stdin_and_reply_is_preserved(self):
        source = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
        url = 'https://example.org/?q="hello"&value=\\literal'
        with self.launch_dummy(source):
            result = fetch_runtime._collect_fetch_reply(url, timeout=5)
        self.assertEqual(json.loads(result), {"url": url})

    def test_sensitive_environment_values_are_not_inherited(self):
        source = '''
import json, os, sys
sys.stdin.buffer.read()
keys = ["OPENAI_API_KEY", "TAVILY_API_KEY", "HTTPS_PROXY", "SSLKEYLOGFILE", "PYTHONPATH"]
print(json.dumps({"values": [os.environ.get(key) for key in keys],
                  "isolated": sys.flags.isolated, "cwd": os.getcwd()}))
'''
        environment = {name: "test-only-secret" for name in (
            "OPENAI_API_KEY", "TAVILY_API_KEY", "HTTPS_PROXY", "SSLKEYLOGFILE", "PYTHONPATH"
        )}
        with patch.dict(os.environ, environment), self.launch_dummy(source):
            result = json.loads(fetch_runtime._collect_fetch_reply("https://example.org/", timeout=5))
        self.assertEqual(result, {"values": [None] * 5, "isolated": 1, "cwd": "/"})

    def test_invalid_configuration_and_large_jobs_never_launch(self):
        with patch.object(fetch_runtime.subprocess, "Popen") as launch:
            for timeout in (0, -1, True, "60", float("inf"), float("nan")):
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    fetch_runtime._collect_fetch_reply("https://example.org/", timeout=timeout)
            for url in (None, 3, "x" * 8193, "🐙" * 2048):
                with self.subTest(url=str(url)[:30]), self.assertRaises(ValueError):
                    fetch_runtime._collect_fetch_reply(url)
        launch.assert_not_called()

    def test_cancel_before_launch_never_starts_worker(self):
        with patch.object(fetch_runtime.subprocess, "Popen") as launch:
            with self.assertRaises(InterruptedError):
                fetch_runtime._collect_fetch_reply("https://example.org/", should_cancel=lambda: True)
        launch.assert_not_called()

    def test_timeout_stops_worker_that_never_reads_the_job(self):
        start = time.monotonic()
        with self.launch_dummy("import time; time.sleep(30)"):
            with self.assertRaises(TimeoutError):
                fetch_runtime._collect_fetch_reply("https://example.org/", timeout=0.3)
        self.assertLess(time.monotonic() - start, 3)

    def test_cancellation_stops_worker_without_waiting_for_its_reply(self):
        start = time.monotonic()
        def should_cancel():
            return time.monotonic() - start > 0.2
        with self.launch_dummy("import sys, time; sys.stdin.buffer.read(); time.sleep(30)"):
            with self.assertRaises(InterruptedError):
                fetch_runtime._collect_fetch_reply("https://example.org/", should_cancel=should_cancel, timeout=5)
        self.assertLess(time.monotonic() - start, 3)

    def test_closed_output_pipe_does_not_let_a_running_worker_escape_timeout(self):
        source = "import os, sys, time; sys.stdin.buffer.read(); os.close(1); time.sleep(30)"
        with self.launch_dummy(source):
            with self.assertRaises(TimeoutError):
                fetch_runtime._collect_fetch_reply("https://example.org/", timeout=0.3)

    def test_output_does_not_restart_deadline(self):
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
                fetch_runtime._collect_fetch_reply("https://example.org/", timeout=0.3)

    def test_exact_reply_limit_is_accepted_and_overflow_stops_worker(self):
        for size in (262_144, 262_145):
            source = f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write(b'x' * {size})"
            with self.subTest(size=size), self.launch_dummy(source):
                if size == 262_144:
                    reply = fetch_runtime._collect_fetch_reply("https://example.org/", timeout=5)
                    self.assertEqual(reply, b"x" * size)
                else:
                    with self.assertRaisesRegex(OSError, "too large"):
                        fetch_runtime._collect_fetch_reply("https://example.org/", timeout=5)

    def test_crash_does_not_return_partial_reply_or_private_stderr(self):
        source = '''
import sys
sys.stdin.buffer.read()
print('{"status":"success"}')
print("private error detail", file=sys.stderr)
sys.exit(2)
'''
        with self.launch_dummy(source):
            with self.assertRaises(OSError) as caught:
                fetch_runtime._collect_fetch_reply("https://example.org/", timeout=5)
        self.assertNotIn("private error detail", str(caught.exception))

    def test_callback_failure_still_stops_child(self):
        def should_cancel():
            if self.processes:
                raise RuntimeError("callback failed")
            return False
        with self.launch_dummy("import time; time.sleep(30)"):
            with self.assertRaisesRegex(RuntimeError, "callback failed"):
                fetch_runtime._collect_fetch_reply("https://example.org/", should_cancel=should_cancel)

    def test_cancellation_after_worker_exit_discards_reply(self):
        def should_cancel():
            return bool(self.processes and self.processes[0].poll() is not None)
        with self.launch_dummy("import sys; sys.stdin.buffer.read(); print('completed')"):
            with self.assertRaises(InterruptedError):
                fetch_runtime._collect_fetch_reply("https://example.org/", should_cancel=should_cancel, timeout=5)


if __name__ == "__main__":
    unittest.main()
