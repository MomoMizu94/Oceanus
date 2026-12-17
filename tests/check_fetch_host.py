"""Check hostname spelling and literal IP policy without DNS requests."""
import socket
import unittest
from unittest.mock import patch

from agent_core.tools.fetch import validate_fetch_host


class FetchHostTests(unittest.TestCase):
    def test_normalizes_case_and_one_final_dot(self):
        for value in ("DOCS.PYTHON.ORG", "docs.python.org.", "docs.python.org"):
            self.assertEqual(validate_fetch_host(value), "docs.python.org")

    def test_accepts_ordinary_and_ascii_international_names(self):
        for value in ("docs.python.org", "my-docs.example.org",
                      "xn--bcher-kva.de", "123.example.org",
                      "example.xn--p1ai"):
            with self.subTest(value=value):
                self.assertEqual(validate_fetch_host(value), value)

    def test_accepts_and_normalizes_public_ip_literals(self):
        self.assertEqual(validate_fetch_host("8.8.8.8"), "8.8.8.8")
        self.assertEqual(validate_fetch_host("2606:4700:4700:0:0:0:0:1111"),
                         "2606:4700:4700::1111")

    def test_literal_ips_cannot_bypass_public_address_checks(self):
        for value in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1",
                      "fe80::1", "::ffff:8.8.8.8", "2002:0808:0808::1"):
            with self.subTest(value=value):
                with self.assertRaises(PermissionError):
                    validate_fetch_host(value)
        with self.assertRaises(ValueError):
            validate_fetch_host("2606:4700:4700::1111%eth0")

    def test_rejects_local_names_and_their_subdomains(self):
        for value in ("localhost", "LOCALHOST.", "app.localhost", "local",
                      "printer.local", "home.arpa", "router.home.arpa."):
            with self.subTest(value=value):
                with self.assertRaises(PermissionError):
                    validate_fetch_host(value)
        # A matching word elsewhere is not the same suffix.
        self.assertEqual(validate_fetch_host("local.example.org"), "local.example.org")
        self.assertEqual(validate_fetch_host("notlocal.org"), "notlocal.org")

    def test_rejects_wrong_types_empty_names_and_single_labels(self):
        for value in (None, 123, True, b"example.org", [], {}, "", ".", "..",
                      "printer", "printer."):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_fetch_host(value)

    def test_rejects_invalid_label_characters_and_boundaries(self):
        for value in (".example.org", "example..org", "example.org..",
                      "-docs.example.org", "docs-.example.org", "_docs.example.org",
                      "example.org:443", "example.org/path", "user@example.org",
                      "example.org?x=1", "example.org#part", "example.org\\path",
                      "exa%mple.org", " example.org", "example.org ",
                      "example.\norg", "example.\torg", "example.\x00org",
                      "bücher.de", "example.\u202eorg"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_fetch_host(value)

    def test_checks_label_and_total_length_boundaries(self):
        label_boundary = "a" * 63 + ".org"
        self.assertEqual(validate_fetch_host(label_boundary), label_boundary)
        with self.assertRaises(ValueError):
            validate_fetch_host("a" * 64 + ".org")
        host_boundary = ".".join(["a" * 63, "b" * 63, "c" * 63, "d" * 61])
        self.assertEqual(len(host_boundary), 253)
        self.assertEqual(validate_fetch_host(host_boundary + "."), host_boundary)
        with self.assertRaises(ValueError):
            validate_fetch_host(host_boundary + "d")

    def test_rejects_malformed_and_alternative_numeric_addresses(self):
        for value in ("127.1", "2130706433", "0x7f000001", "0177.0.0.1",
                      "008.008.008.008", "256.1.1.1", "8.8.2056",
                      "0x7f.0x0.0x0.0x1", "example.123", "example.123abc"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_fetch_host(value)

    def test_performs_no_dns_or_connection_calls(self):
        with patch.object(socket, "getaddrinfo") as lookup:
            with patch.object(socket, "create_connection") as connect:
                validate_fetch_host("docs.python.org")
                validate_fetch_host("8.8.8.8")
                with self.assertRaises(PermissionError):
                    validate_fetch_host("printer.local")
        lookup.assert_not_called()
        connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
