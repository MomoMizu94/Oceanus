"""Check URL structure without making DNS lookups or HTTP requests."""
import socket
import unittest
from unittest.mock import patch

from agent_core.tools.fetch import parse_fetch_url


class FetchURLTests(unittest.TestCase):
    def test_preserves_path_query_and_fragment(self):
        url = "https://docs.python.org/3/library/pathlib.html?q=a%20b#methods"
        result = parse_fetch_url(url)
        self.assertEqual(result.scheme, "https")
        self.assertEqual(result.hostname, "docs.python.org")
        self.assertEqual(result.path, "/3/library/pathlib.html")
        self.assertEqual(result.query, "q=a%20b")
        self.assertEqual(result.fragment, "methods")
        self.assertEqual(result.geturl(), url)

    def test_accepts_standard_ports_and_case_insensitive_hosts(self):
        for url, port in (("http://example.org", None),
                          ("http://example.org:80/", 80),
                          ("https://example.org:443/", 443),
                          ("HTTPS://EXAMPLE.ORG/", None)):
            with self.subTest(url=url):
                result = parse_fetch_url(url)
                self.assertEqual(result.hostname, "example.org")
                self.assertEqual(result.port, port)

    def test_accepts_encoded_path_and_international_domain_ascii_form(self):
        url = "https://xn--bcher-kva.example/%C3%A4?q=%E2%82%AC"
        self.assertEqual(parse_fetch_url(url).geturl(), url)

    def test_rejects_non_text_empty_and_oversized_input(self):
        for url in (None, 3, True, b"https://example.org", [], {}, ""):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    parse_fetch_url(url)
        prefix = "https://example.org/"
        boundary = prefix + "a" * (2048 - len(prefix))
        self.assertEqual(parse_fetch_url(boundary).geturl(), boundary)
        with self.assertRaises(ValueError):
            parse_fetch_url(boundary + "a")

    def test_rejects_whitespace_controls_backslashes_and_raw_unicode(self):
        for character in (" ", "\t", "\n", "\r", "\x00", "\x1b", "\x7f",
                          "\\", "ä", "\u202e", "\ud800"):
            for url in (character + "https://example.org/",
                        "https://example.org/a" + character + "b"):
                with self.subTest(url=repr(url)):
                    with self.assertRaises(ValueError):
                        parse_fetch_url(url)

    def test_rejects_other_schemes_and_missing_hosts(self):
        for url in ("file:///etc/passwd", "ftp://example.org/file",
                    "data:text/plain,hello", "javascript:alert(1)",
                    "//example.org/path", "example.org/path", "/path",
                    "https:///path", "https://", "http:path"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    parse_fetch_url(url)

    def test_rejects_credentials_without_echoing_them(self):
        for credentials in ("user", "user:private-password", "", ":"):
            with self.subTest(credentials=credentials):
                with self.assertRaises(ValueError) as caught:
                    parse_fetch_url(f"https://{credentials}@example.org/")
                self.assertNotIn("private-password", str(caught.exception))

    def test_rejects_invalid_nonstandard_and_ambiguous_ports(self):
        for url in ("https://example.org:80", "http://example.org:443",
                    "https://example.org:8443", "https://example.org:0",
                    "https://example.org:65536", "https://example.org:abc",
                    "https://example.org:", "https://example.org:0443",
                    "https://example.org:+443"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    parse_fetch_url(url)

    def test_ipv6_brackets_must_not_hide_trailing_text(self):
        for url in ("https://[2606:4700:4700::1111]/",
                    "https://[2606:4700:4700::1111]:443/"):
            self.assertEqual(parse_fetch_url(url).hostname, "2606:4700:4700::1111")
        for url in ("https://[::1", "https://[not-an-address]/",
                    "https://[::1]example.org/", "https://[::1]extra:443/"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    parse_fetch_url(url)

    def test_rejects_encoded_hosts_and_ipv6_zone_identifiers(self):
        for url in ("https://%65xample.org/", "http://[fe80::1%25eth0]/"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    parse_fetch_url(url)

    def test_structure_check_does_not_resolve_or_authorize_addresses(self):
        # These are structurally valid. The next layer must reject local IPs
        # and local DNS results before the HTTP client can use them.
        with patch.object(socket, "getaddrinfo") as lookup:
            with patch.object(socket, "create_connection") as connect:
                for url in ("http://127.0.0.1/", "http://[::1]/",
                            "https://localhost/", "https://example.org/"):
                    self.assertIsNotNone(parse_fetch_url(url).hostname)
        lookup.assert_not_called()
        connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
