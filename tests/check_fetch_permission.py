"""Check page-fetch approval without network requests"""
import json
import unittest
from threading import Event
from unittest.mock import Mock, patch

from agent_core import fetch_runtime
from agent_core.tools import fetch


URL = "https://Example.org:443/docs?q=one%20two&lang=fi#sample"


class FetchPermissionTests(unittest.TestCase):
    def setUp(self):
        self.collect = self.enterContext(patch.object(fetch_runtime, "_collect_fetch_reply"))
        self.result = {
            "url": URL, "content_type": "text/plain",
            "content": "PermissionError: example\nKäyttö 🐙", "truncated": False,
        }
        self.collect.return_value = self.encode_result()
        # Fail if the wrapper attempts DNS or bypasses the process controller
        self.dns = self.enterContext(patch.object(fetch.socket, "getaddrinfo", side_effect=AssertionError("Unexpected DNS")))
        self.request = self.enterContext(patch.object(fetch, "_request_fetch_page", side_effect=AssertionError("Unexpected direct request")))
        self.addCleanup(self.dns.assert_not_called)
        self.addCleanup(self.request.assert_not_called)

    def encode_result(self):
        return json.dumps({"status": "success", "result": self.result}, ensure_ascii=True).encode("ascii")

    def test_missing_callback_denies_before_worker_start(self):
        with self.assertRaises(PermissionError):
            fetch.fetch_page(URL)
        self.collect.assert_not_called()

    def test_only_boolean_true_grants_access(self):
        for decision in (False, None, 0, 1, "yes", "True", [], [True], {}):
            with self.subTest(decision=decision):
                approval = Mock(return_value=decision)
                with self.assertRaises(PermissionError):
                    fetch.fetch_page(URL, on_fetch_approval=approval)
                approval.assert_called_once_with(URL)
        self.collect.assert_not_called()

    def test_invalid_addresses_fail_before_approval(self):
        urls = [None, "", "https://", "file:///tmp/page", "https://user:pass@example.org/",
                "https://example.org:8443/", "https://example.org//path", "https://example.org/\n",
                "http://127.0.0.1/", "http://10.0.0.1/", "http://[::1]/", "http://localhost/",
                "http://host.local/", "http://host.home.arpa/", "http://singlelabel/", "http://2130706433/"]
        for url in urls:
            with self.subTest(url=url):
                approval = Mock(return_value=True)
                with self.assertRaises((ValueError, PermissionError)):
                    fetch.fetch_page(url, on_fetch_approval=approval)
                approval.assert_not_called()
        self.collect.assert_not_called()

    def test_exact_url_is_approved_before_worker_and_result_is_preserved(self):
        def approve(url):
            self.collect.assert_not_called()
            self.assertEqual(url, URL)
            return True
        cancel = Mock(return_value=False)
        output = fetch.fetch_page(URL, on_fetch_approval=approve, should_cancel=cancel)
        self.assertIsInstance(output, str)
        self.assertEqual(json.loads(output), self.result)
        self.collect.assert_called_once_with(URL, should_cancel=cancel)

    def test_truncation_and_empty_content_are_preserved(self):
        for content, truncated in (("", False), ("x" * 16_000, True)):
            with self.subTest(truncated=truncated):
                self.result.update(content=content, truncated=truncated)
                self.collect.return_value = self.encode_result()
                output = fetch.fetch_page(URL, on_fetch_approval=Mock(return_value=True))
                self.assertEqual(json.loads(output), self.result)

    def test_each_call_requires_fresh_approval(self):
        approval = Mock(side_effect=[True, False, True])
        fetch.fetch_page(URL, on_fetch_approval=approval)
        with self.assertRaises(PermissionError):
            fetch.fetch_page(URL, on_fetch_approval=approval)
        fetch.fetch_page(URL, on_fetch_approval=approval)
        self.assertEqual(approval.call_count, 3)
        self.assertEqual(self.collect.call_count, 2)

    def test_approval_failure_never_starts_worker(self):
        for error in (EOFError(), RuntimeError("dialog failed")):
            with self.subTest(error=type(error).__name__), self.assertRaises(type(error)):
                fetch.fetch_page(URL, on_fetch_approval=Mock(side_effect=error))
        self.collect.assert_not_called()

    def test_cancellation_before_approval_does_not_prompt(self):
        approval = Mock(return_value=True)
        with self.assertRaises(InterruptedError):
            fetch.fetch_page(URL, on_fetch_approval=approval, should_cancel=lambda: True)
        approval.assert_not_called()
        self.collect.assert_not_called()

    def test_cancellation_during_approval_prevents_launch_for_either_decision(self):
        for decision in (True, False):
            stop = Event()
            def approve(url):
                stop.set()
                return decision
            with self.subTest(decision=decision), self.assertRaises(InterruptedError):
                fetch.fetch_page(URL, on_fetch_approval=approve, should_cancel=stop.is_set)
        self.collect.assert_not_called()

    def test_cancellation_before_return_discards_result(self):
        stop = Event()
        def collect(url, *, should_cancel):
            stop.set()
            return self.encode_result()
        self.collect.side_effect = collect
        with self.assertRaises(InterruptedError):
            fetch.fetch_page(URL, on_fetch_approval=Mock(return_value=True), should_cancel=stop.is_set)
        self.collect.assert_called_once()

    def test_controller_errors_propagate_without_retry(self):
        for error_class in (TimeoutError, InterruptedError, OSError):
            self.collect.reset_mock()
            self.collect.side_effect = error_class("stopped")
            approval = Mock(return_value=True)
            with self.subTest(error_class=error_class), self.assertRaises(error_class):
                fetch.fetch_page(URL, on_fetch_approval=approval)
            approval.assert_called_once_with(URL)
            self.collect.assert_called_once_with(URL, should_cancel=None)

    def test_worker_failure_and_malformed_reply_are_not_success(self):
        cases = [
            (b"not JSON", ValueError),
            (json.dumps({"status": "error", "error_type": "PermissionError", "message": "private"}).encode(), PermissionError),
            (json.dumps({"status": "success", "result": {**self.result, "url": "https://other.example.org/"}}).encode(), ValueError),
        ]
        for raw, error_class in cases:
            self.collect.reset_mock()
            self.collect.return_value = raw
            with self.subTest(raw=raw), self.assertRaises(error_class):
                fetch.fetch_page(URL, on_fetch_approval=Mock(return_value=True))
            self.collect.assert_called_once()

    def test_unrecognized_options_cannot_disable_approval_or_change_limits(self):
        for options in ({"approved": True}, {"timeout": 999}, {"headers": {}}, {"follow_redirects": True}):
            approval = Mock(return_value=True)
            with self.subTest(options=options), self.assertRaises(TypeError):
                fetch.fetch_page(URL, on_fetch_approval=approval, **options)
            approval.assert_not_called()
        self.collect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
