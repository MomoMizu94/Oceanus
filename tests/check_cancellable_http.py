""" Checks that Esc can stop an HTTP request at any point, against a local test server """

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx

from agent_core.cancellable_http import CancellableClient, cancel_when


class SlowHandler(BaseHTTPRequestHandler):
    """ Answers like a slow model server: a long silence, or a slow stream of lines """

    # Addresses the server saw, which shows whether a request came through it as a proxy
    seen = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        SlowHandler.seen.append(self.path)
        # A proxy gets the whole address, such as http://example.invalid/quick
        self.path = urlsplit(self.path).path
        if self.path == "/silent":
            # Like Ollama reading a long prompt: no headers for a long time
            time.sleep(5)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        lines = 3 if self.path == "/quick" else 50
        for number in range(lines):
            try:
                self.wfile.write(f'{{"line": {number}}}\n'.encode())
                self.wfile.flush()
            except OSError:
                return
            if self.path == "/slow":
                time.sleep(0.1)

    def log_message(self, *arguments):
        pass


class CancelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def read_lines(self, path, should_cancel, deadline=None, base=None):
        """ Read the server's lines, and return them with the time it took """
        if base is None:
            base = self.base
        client = CancellableClient(timeout=30)
        self.client = client
        lines = []
        start = time.monotonic()
        with client, cancel_when(should_cancel, client, deadline):
            try:
                with client.stream("POST", base + path, json={}) as response:
                    for line in response.iter_lines():
                        lines.append(line)
            except httpx.HTTPError:
                pass
        return lines, time.monotonic() - start, client.cancelled

    def cancel_after(self, seconds):
        started = time.monotonic()
        return lambda: time.monotonic() - started > seconds

    def test_finished_request_is_untouched(self):
        lines, seconds, cancelled = self.read_lines("/quick", lambda: False)
        self.assertEqual(len(lines), 3)
        self.assertFalse(cancelled)

    def test_no_cancel_check_works_too(self):
        lines, _, cancelled = self.read_lines("/quick", None)
        self.assertEqual(len(lines), 3)
        self.assertFalse(cancelled)

    def test_cancel_while_the_server_is_silent(self):
        lines, seconds, cancelled = self.read_lines("/silent", self.cancel_after(0.3))
        self.assertTrue(cancelled)
        self.assertEqual(lines, [])
        # The server stays silent for 5 seconds, so a quick end proves the wait was cut
        self.assertLess(seconds, 1.5)

    def test_cancel_in_the_middle_of_the_stream(self):
        lines, seconds, cancelled = self.read_lines("/slow", self.cancel_after(0.35))
        self.assertTrue(cancelled)
        self.assertGreater(len(lines), 0)
        self.assertLess(len(lines), 50)
        self.assertLess(seconds, 1.5)

    def test_cancelled_client_refuses_new_requests(self):
        client = CancellableClient()
        client.cancel()
        with client, self.assertRaises(httpx.ConnectError):
            client.post(self.base + "/quick", json={})

    def test_deadline_stops_a_stream_that_keeps_sending(self):
        # The server sends a line every 0.1 seconds, so no single wait is long
        lines, seconds, cancelled = self.read_lines("/slow", None, deadline=time.monotonic() + 0.5)
        self.assertTrue(cancelled)
        self.assertTrue(self.client.timed_out)
        self.assertLess(len(lines), 50)
        self.assertLess(seconds, 1.5)

    def test_esc_is_not_reported_as_a_timeout(self):
        lines, seconds, cancelled = self.read_lines("/slow", self.cancel_after(0.3),
                                                    deadline=time.monotonic() + 30)
        self.assertTrue(cancelled)
        self.assertFalse(self.client.timed_out)

    def test_proxy_settings_are_still_used_and_cancel_works_through_them(self):
        proxy = {"HTTP_PROXY": self.base, "http_proxy": self.base, "NO_PROXY": "", "no_proxy": ""}
        SlowHandler.seen.clear()
        with patch.dict(os.environ, proxy):
            lines, _, _ = self.read_lines("/quick", lambda: False, base="http://example.invalid")
            self.assertEqual(len(lines), 3)
            self.assertEqual(SlowHandler.seen, ["http://example.invalid/quick"])
            lines, seconds, cancelled = self.read_lines("/silent", self.cancel_after(0.3),
                                                        base="http://example.invalid")
        self.assertTrue(cancelled)
        self.assertLess(seconds, 1.5)

    def test_watcher_thread_ends_with_the_request(self):
        before = threading.active_count()
        self.read_lines("/quick", lambda: False)
        self.assertEqual(threading.active_count(), before)


if __name__ == "__main__":
    unittest.main()
