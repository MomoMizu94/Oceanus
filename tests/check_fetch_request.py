"""Exercise the real HTTP parser using an in-memory socket response."""
import http.client
import io
import socket
import unittest
from unittest.mock import Mock, patch

from agent_core.tools import fetch
from agent_core.fetch_worker import _run_fetch_job


class ReplySocket:
    """Supply response bytes and record the exact outgoing HTTP request."""

    def __init__(self, reply):
        self.reader = io.BytesIO(reply)
        self.sent = bytearray()
        self.closed = False

    def sendall(self, data):
        self.sent.extend(data)

    def makefile(self, mode):
        return self.reader

    def close(self):
        self.closed = True


def reply(body=b"hello", status="200 OK", headers=None):
    if headers is None:
        headers = {"Content-Type": "text/html; charset=utf-8",
                   "Content-Length": str(len(body))}
    lines = [f"HTTP/1.1 {status}"]
    for name, value in headers.items():
        lines.append(f"{name}: {value}")
    head = "\r\n".join(lines) + "\r\n\r\n"
    return head.encode("ascii") + body


class FetchRequestTests(unittest.TestCase):
    def setUp(self):
        self.resolve = self.enterContext(patch.object(fetch, "_resolve_fetch_addresses"))
        self.resolve.return_value = ["8.8.8.8", "1.1.1.1"]
        self.open_socket = self.enterContext(patch.object(fetch, "_open_fetch_socket"))
        self.fallback = self.enterContext(patch.object(
            http.client.HTTPConnection, "connect",
            side_effect=AssertionError("Unchecked HTTP connection")))
        self.lookup = self.enterContext(patch.object(
            socket, "getaddrinfo", side_effect=AssertionError("Unexpected DNS")))

    def use_reply(self, response):
        self.wire = ReplySocket(response)
        self.open_socket.return_value = self.wire
        return self.wire

    def tearDown(self):
        self.fallback.assert_not_called()
        self.lookup.assert_not_called()

    def test_https_request_uses_checked_socket_and_exact_public_headers(self):
        wire = self.use_reply(reply())
        url = "https://DOCS.PYTHON.ORG:443/3/?q=a%20b#methods"
        with patch.dict("os.environ", {"HTTP_PROXY": "http://127.0.0.1:8080",
                                       "TAVILY_API_KEY": "fake-secret"}):
            result = fetch._request_fetch_page(url)
        self.resolve.assert_called_once_with("docs.python.org", 443)
        self.open_socket.assert_called_once_with("docs.python.org", "8.8.8.8", "https")
        self.assertEqual(bytes(wire.sent),
                         b"GET /3/?q=a%20b HTTP/1.1\r\n"
                         b"Host: docs.python.org\r\nUser-Agent: Oceanus/0.1\r\n"
                         b"Accept: text/html, text/plain, application/rss+xml, application/atom+xml, application/rdf+xml, application/xml, text/xml\r\nAccept-Encoding: identity\r\n"
                         b"Connection: close\r\n\r\n")
        self.assertEqual(result, {"url": url, "content_type": "text/html",
                                  "charset": "utf-8", "body": b"hello"})
        self.assertTrue(wire.closed)
        self.assertTrue(wire.reader.closed)

    def test_root_path_empty_query_and_ipv6_host_header(self):
        self.resolve.return_value = ["2606:4700:4700::1111"]
        wire = self.use_reply(reply())
        fetch._request_fetch_page("http://[2606:4700:4700::1111]?#section")
        self.assertTrue(wire.sent.startswith(b"GET /? HTTP/1.1\r\n"))
        self.assertIn(b"Host: [2606:4700:4700::1111]\r\n", wire.sent)
        self.resolve.assert_called_once_with("2606:4700:4700::1111", 80)

    def test_invalid_urls_and_ambiguous_path_fail_before_dns(self):
        for url in ("file:///etc/passwd", "http://localhost/", "https://example.org//path"):
            with self.subTest(url=url):
                with self.assertRaises((ValueError, PermissionError)):
                    fetch._request_fetch_page(url)
        self.resolve.assert_not_called()
        self.open_socket.assert_not_called()

    def test_redirects_and_error_statuses_are_not_followed(self):
        for status in ("301 Moved", "302 Found", "307 Redirect", "308 Redirect",
                       "204 Empty", "401 Unauthorized", "404 Missing", "500 Failed"):
            with self.subTest(status=status):
                self.resolve.reset_mock()
                self.open_socket.reset_mock()
                wire = self.use_reply(reply(b"private provider details", status, {
                    "Location": "http://127.0.0.1/", "Content-Type": "text/html"}))
                with self.assertRaises(ValueError) as caught:
                    fetch._request_fetch_page("https://example.org/")
                self.assertNotIn("private provider details", str(caught.exception))
                self.assertTrue(wire.closed)
                self.resolve.assert_called_once()
                self.open_socket.assert_called_once()

    def test_rejects_missing_binary_compressed_and_unknown_transfer_types(self):
        for headers in ({}, {"Content-Type": "application/pdf"},
                        {"Content-Type": "application/json"},
                        {"Content-Type": "text/plain", "Content-Encoding": "gzip"},
                        {"Content-Type": "text/html", "Transfer-Encoding": "gzip"}):
            with self.subTest(headers=headers):
                wire = self.use_reply(reply(headers=headers))
                with self.assertRaises(ValueError):
                    fetch._request_fetch_page("https://example.org/")
                self.assertTrue(wire.closed)

    def test_keeps_bytes_and_charset_for_later_decoding(self):
        self.use_reply(reply(b"caf\xe9", headers={
            "Content-Type": "Text/Plain; charset=iso-8859-1", "Content-Length": "4"}))
        result = fetch._request_fetch_page("https://example.org/")
        self.assertEqual(result["body"], b"caf\xe9")
        self.assertEqual(result["content_type"], "text/plain")
        self.assertEqual(result["charset"], "iso-8859-1")

    def test_feed_charset_from_header_or_xml(self):
        body = "<rss><channel><item><title>Café</title></item></channel></rss>"
        for content_type, declaration, encoding in (
            ("application/rss+xml; charset=iso-8859-1", "", "latin-1"),
            ("application/rss+xml; charset=iso-8859-1", '<?xml version="1.0" encoding="utf-8"?>', "latin-1"),
            ("application/rss+xml", '<?xml version="1.0" encoding="iso-8859-1"?>', "latin-1"),
            ("application/rss+xml", "", "utf-16"),
        ):
            with self.subTest(content_type=content_type, encoding=encoding):
                wire_body = (declaration + body).encode(encoding)
                self.use_reply(reply(wire_body, headers={"Content-Type": content_type}))
                result = _run_fetch_job("https://example.org/feed")
                self.assertEqual(result["result"]["content"], "Café")

    def test_rdf_media_type_accepts_only_feed_documents(self):
        for channel, status in (("<channel/>", "success"), ("", "error")):
            rdf = ('<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                   'xmlns="http://purl.org/rss/1.0/">' + channel + '</rdf:RDF>')
            self.use_reply(reply(rdf.encode(), headers={"Content-Type": "application/rdf+xml"}))
            self.assertEqual(_run_fetch_job("https://example.org/feed")["status"], status)

    def test_accepts_exact_body_limit_and_rejects_overflow(self):
        with patch.object(fetch, "MAX_FETCH_RESPONSE_BYTES", 5):
            for declared in (True, False):
                for size in (0, 5, 6):
                    with self.subTest(declared=declared, size=size):
                        headers = {"Content-Type": "text/plain"}
                        if declared:
                            headers["Content-Length"] = str(size)
                        wire = self.use_reply(reply(b"x" * size, headers=headers))
                        if size <= 5:
                            result = fetch._request_fetch_page("https://example.org/")
                            self.assertEqual(result["body"], b"x" * size)
                        else:
                            with self.assertRaises(ValueError):
                                fetch._request_fetch_page("https://example.org/")
                        self.assertTrue(wire.closed)

    def test_chunked_body_is_decoded_and_still_size_limited(self):
        headers = {"Content-Type": "text/plain", "Transfer-Encoding": "chunked"}
        with patch.object(fetch, "MAX_FETCH_RESPONSE_BYTES", 5):
            self.use_reply(reply(b"2\r\nhe\r\n3\r\nllo\r\n0\r\n\r\n", headers=headers))
            self.assertEqual(fetch._request_fetch_page("https://example.org/")["body"], b"hello")
            wire = self.use_reply(reply(b"6\r\nhello!\r\n0\r\n\r\n", headers=headers))
            with self.assertRaises(ValueError):
                fetch._request_fetch_page("https://example.org/")
            self.assertTrue(wire.closed)

    def test_incomplete_declared_or_chunked_body_is_an_error(self):
        for body, headers in ((b"hi", {"Content-Type": "text/plain", "Content-Length": "10"}),
                              (b"5\r\nhi", {"Content-Type": "text/plain", "Transfer-Encoding": "chunked"})):
            with self.subTest(headers=headers):
                wire = self.use_reply(reply(body, headers=headers))
                with self.assertRaises((ValueError, OSError)):
                    fetch._request_fetch_page("https://example.org/")
                self.assertTrue(wire.closed)

    def test_read_requests_only_the_limit_plus_one_byte(self):
        wire = self.use_reply(reply())
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.status = 200
        response.length = None
        response.getheader.side_effect = lambda name, default=None: {
            "Content-Type": "text/plain"}.get(name, default)
        response.headers.get_content_type.return_value = "text/plain"
        response.headers.get_content_charset.return_value = None
        response.read.return_value = b"ok"
        with patch.object(http.client.HTTPConnection, "getresponse", return_value=response):
            fetch._request_fetch_page("https://example.org/")
        response.read.assert_called_once_with(2_097_153)
        self.assertTrue(wire.closed)

    def test_lost_socket_cannot_trigger_automatic_hostname_connection(self):
        self.open_socket.return_value = None
        with self.assertRaises(OSError):
            fetch._request_fetch_page("https://example.org/")
        self.open_socket.assert_called_once()

    def test_resolution_denial_never_opens_socket(self):
        self.resolve.side_effect = PermissionError("disallowed address")
        with self.assertRaises(PermissionError):
            fetch._request_fetch_page("https://example.org/")
        self.open_socket.assert_not_called()

    def test_connection_timeout_is_reported_without_retry(self):
        self.open_socket.side_effect = TimeoutError("internal error details")
        with self.assertRaises(TimeoutError) as caught:
            fetch._request_fetch_page("https://example.org/")
        self.assertNotIn("internal error details", str(caught.exception))
        self.open_socket.assert_called_once()

    def test_send_failure_closes_socket(self):
        wire = self.use_reply(reply())
        wire.sendall = Mock(side_effect=OSError("internal error details"))
        with self.assertRaises(OSError) as caught:
            fetch._request_fetch_page("https://example.org/")
        self.assertNotIn("internal error details", str(caught.exception))
        self.assertTrue(wire.closed)

    def test_malformed_response_closes_socket(self):
        wire = self.use_reply(b"not an HTTP response\r\n\r\n")
        with self.assertRaises(OSError):
            fetch._request_fetch_page("https://example.org/")
        self.assertTrue(wire.closed)


if __name__ == "__main__":
    unittest.main()
