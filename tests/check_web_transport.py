"""Check the Tavily transport using fake credentials and HTTP responses."""
import http.client
import json
import unittest
from unittest.mock import MagicMock, patch

from agent_core.tools import web


class WebTransportTests(unittest.TestCase):
    def setUp(self):
        # Replace the environment completely so tests never read a real key.
        environment = patch.dict(web.os.environ, {"TAVILY_API_KEY": "fake-test-key"}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.response = MagicMock()
        self.response.__enter__.return_value = self.response
        self.response.status = 200
        self.response.getheader.return_value = "identity"
        self.response.read.return_value = b'{"results": []}'
        factory = patch.object(web.http.client, "HTTPSConnection")
        self.factory = factory.start()
        self.addCleanup(factory.stop)
        self.connection = self.factory.return_value
        self.connection.getresponse.return_value = self.response

    def test_fixed_https_request_and_parsed_response(self):
        query = 'Python "käyttö" documentation'
        self.response.read.return_value = json.dumps({"results": [{
            "title": "Docs", "url": "https://example.org/", "content": "Text",
        }]}).encode()
        result = web._request_tavily_search(query)
        self.factory.assert_called_once_with("api.tavily.com", timeout=15)
        self.connection.request.assert_called_once()
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("POST", "/search"))
        self.assertEqual(json.loads(kwargs["body"]), web.build_search_payload(query))
        self.assertEqual(kwargs["headers"], {
            "Authorization": "Bearer fake-test-key",
            "Content-Type": "application/json", "Accept": "application/json",
            "Accept-Encoding": "identity",
        })
        self.assertNotIn(b"fake-test-key", kwargs["body"])
        self.assertEqual(result["results"][0]["snippet"], "Text")
        self.response.read.assert_called_once_with(1_048_577)
        self.connection.close.assert_called_once()
        self.response.__exit__.assert_called_once()

    def test_invalid_query_never_opens_a_connection(self):
        with self.assertRaises(ValueError):
            web._request_tavily_search("")
        self.factory.assert_not_called()

    def test_missing_and_invalid_keys_fail_without_connection_or_disclosure(self):
        for key in (None, "", "  ", "fake\r\nX-Test: injected", "fake key", "fäke"):
            with self.subTest(key=key):
                environment = {} if key is None else {"TAVILY_API_KEY": key}
                with patch.dict(web.os.environ, environment, clear=True):
                    with self.assertRaises(ValueError) as error:
                        web._request_tavily_search("Python docs")
                    if key and key.strip():
                        self.assertNotIn(key, str(error.exception))
        self.factory.assert_not_called()

    def test_key_is_read_fresh_for_each_request(self):
        web._request_tavily_search("First")
        with patch.dict(web.os.environ, {"TAVILY_API_KEY": "second-fake-key"}):
            web._request_tavily_search("Second")
        headers = self.connection.request.call_args.kwargs["headers"]
        self.assertEqual(headers["Authorization"], "Bearer second-fake-key")

    def test_http_errors_and_redirects_do_not_read_bodies_or_retry(self):
        for status in (301, 302, 307, 308, 400, 401, 403, 429, 432, 433, 500):
            with self.subTest(status=status):
                self.connection.reset_mock()
                self.response.reset_mock()
                self.response.status = status
                self.response.read.return_value = b"private-provider-error"
                with self.assertRaises(ValueError) as error:
                    web._request_tavily_search("Python docs")
                self.assertNotIn("private-provider-error", str(error.exception))
                self.connection.request.assert_called_once()
                self.response.read.assert_not_called()
                self.connection.close.assert_called_once()
                self.response.__exit__.assert_called_once()

    def test_network_and_protocol_failures_close_without_retry(self):
        for stage in ("request", "getresponse", "read"):
            for failure in (TimeoutError("fake-test-key"), OSError("fake-test-key"),
                            http.client.HTTPException("fake-test-key")):
                with self.subTest(stage=stage, failure=type(failure).__name__):
                    self.connection.reset_mock()
                    target = self.response.read if stage == "read" else getattr(self.connection, stage)
                    target.side_effect = failure
                    try:
                        with self.assertRaises(OSError) as error:
                            web._request_tavily_search("Python docs")
                    finally:
                        target.side_effect = None
                    self.assertNotIn("fake-test-key", str(error.exception))
                    self.assertEqual(isinstance(error.exception, TimeoutError),
                                     isinstance(failure, TimeoutError))
                    self.connection.request.assert_called_once()
                    self.connection.close.assert_called_once()

    def test_unexpected_compression_is_rejected_before_reading(self):
        self.response.getheader.return_value = "gzip"
        with self.assertRaises(ValueError):
            web._request_tavily_search("Python docs")
        self.response.read.assert_not_called()
        self.connection.close.assert_called_once()

    def test_response_byte_limit_accepts_boundary_and_rejects_extra_byte(self):
        base = b'{"results": []}'
        with patch.object(web, "MAX_SEARCH_RESPONSE_BYTES", 32):
            self.response.read.return_value = base.ljust(32)
            self.assertEqual(web._request_tavily_search("Python docs"),
                             {"results": [], "truncated": False})
            self.response.read.assert_called_with(33)
            self.response.read.return_value = base.ljust(33)
            with self.assertRaises(ValueError):
                web._request_tavily_search("Python docs")

    def test_bad_json_encoding_and_schema_fail_after_connection_closes(self):
        for raw in (b"", b"fake-test-key", b"\xff", b"null", b"{}",
                    b'{"results": [null]}', b"[" * 2000 + b"]" * 2000):
            with self.subTest(raw_size=len(raw)):
                self.connection.reset_mock()
                self.response.read.return_value = raw
                with self.assertRaises(ValueError) as error:
                    web._request_tavily_search("Python docs")
                self.assertNotIn("fake-test-key", str(error.exception))
                self.connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
