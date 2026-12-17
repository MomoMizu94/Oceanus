"""Check the worker's JSON contract without launching network requests."""
import io
import json
import types
import unittest
from unittest.mock import patch

from agent_core import fetch_worker


class TrackingInput(io.BytesIO):
    def read(self, amount=-1):
        self.read_amount = amount
        return super().read(amount)


class FetchWorkerTests(unittest.TestCase):
    def setUp(self):
        self.request = self.enterContext(patch.object(fetch_worker, "_request_fetch_page"))
        self.request.return_value = {
            "url": "https://example.org/", "content_type": "text/html",
            "charset": "utf-8", "body": b"<p>hello</p>",
        }

    def call_main(self, raw):
        source = TrackingInput(raw)
        output = io.BytesIO()
        stdin = types.SimpleNamespace(buffer=source)
        stdout = types.SimpleNamespace(buffer=output)
        with patch.object(fetch_worker.sys, "stdin", stdin):
            with patch.object(fetch_worker.sys, "stdout", stdout):
                fetch_worker.main()
        self.assertEqual(source.read_amount, 8193)
        data = output.getvalue()
        self.assertTrue(data.isascii())
        self.assertLessEqual(len(data), 262_144)
        return json.loads(data)

    def test_job_downloads_once_and_extracts_real_html(self):
        result = fetch_worker._run_fetch_job("https://example.org/")
        self.assertEqual(result, {
            "status": "success",
            "result": {"url": "https://example.org/", "content_type": "text/html",
                       "content": "hello\n", "truncated": False},
        })
        self.request.assert_called_once_with("https://example.org/")

    def test_truncation_survives_worker_boundary(self):
        self.request.return_value["body"] = b"x" * 16_001
        result = fetch_worker._run_fetch_job("https://example.org/")
        self.assertEqual(result["result"]["content"], "x" * 16_000)
        self.assertTrue(result["result"]["truncated"])

    def test_expected_errors_keep_categories_without_leaking_details(self):
        for error_type in (PermissionError, TimeoutError, ValueError, OSError):
            with self.subTest(error_type=error_type.__name__):
                self.request.reset_mock()
                self.request.side_effect = error_type("private page token and /internal/path")
                result = fetch_worker._run_fetch_job("https://example.org/")
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["error_type"], error_type.__name__)
                self.assertNotIn("private", result["message"])
                self.assertNotIn("/internal/path", result["message"])
                self.request.assert_called_once()

    def test_unexpected_errors_are_failures_not_empty_successes(self):
        self.request.side_effect = RuntimeError("private implementation details")
        result = fetch_worker._run_fetch_job("https://example.org/")
        self.assertEqual(result, {"status": "error", "error_type": "RuntimeError",
                                  "message": "The page worker failed unexpectedly."})

    def test_extraction_failure_is_reported(self):
        self.request.return_value["body"] = b"\xff"
        result = fetch_worker._run_fetch_job("https://example.org/")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_type"], "ValueError")

    def test_interrupts_are_not_converted_to_success_or_ordinary_errors(self):
        self.request.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            fetch_worker._run_fetch_job("https://example.org/")

    def test_main_accepts_one_url_only_job_and_preserves_unicode(self):
        self.request.return_value["body"] = "Käyttö 🐙".encode()
        result = self.call_main(b'{"url":"https://example.org/"}')
        self.assertEqual(result["result"]["content"], "Käyttö 🐙")
        self.request.assert_called_once_with("https://example.org/")

    def test_main_rejects_invalid_input_before_fetching(self):
        requests = [b"", b"not JSON", b"\xff", b"[]", b"null", b'"text"',
                    b'{}', b'{"url":123}', b'{"url":null}',
                    b'{"url":"https://example.org/","timeout":999}',
                    b'{"url":"https://example.org/","approved":true}',
                    b'{"url":"https://example.org/"} {}', b" " * 8193,
                    b"[" * 2000 + b"0" + b"]" * 2000]
        for raw in requests:
            with self.subTest(raw=raw[:60]):
                result = self.call_main(raw)
                self.assertEqual(result, {"status": "error", "error_type": "ValueError",
                                          "message": "Invalid page worker request."})
        self.request.assert_not_called()

    def test_request_limit_accepts_exact_boundary(self):
        raw = b'{"url":"https://example.org/"}'
        result = self.call_main(raw + b" " * (8192 - len(raw)))
        self.assertEqual(result["status"], "success")

    def test_reply_limit_rejects_oversized_output(self):
        oversized = {"status": "success", "result": {"content": "x" * 262_145}}
        with patch.object(fetch_worker, "_run_fetch_job", return_value=oversized):
            result = self.call_main(b'{"url":"https://example.org/"}')
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_type"], "RuntimeError")
        self.assertNotIn("result", result)

    def test_reply_budget_accepts_maximum_unicode_text(self):
        self.request.return_value["body"] = ("🐙" * 16_000).encode()
        result = self.call_main(b'{"url":"https://example.org/"}')
        self.assertEqual(result["result"]["content"], "🐙" * 16_000)
        self.assertFalse(result["result"]["truncated"])


if __name__ == "__main__":
    unittest.main()
