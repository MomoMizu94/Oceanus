"""Check direct-IP connections and TLS settings without opening real sockets."""
import socket
import ssl
import unittest
from unittest.mock import call, patch

from agent_core.tools.fetch import _open_fetch_socket


class FetchSocketTests(unittest.TestCase):
    def setUp(self):
        # Use a real context to inspect its certificate verification settings.
        # Replace certificate loading and the TLS handshake with mocks.
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.load_certs = self.enterContext(patch.object(self.context, "load_default_certs"))
        self.alpn = self.enterContext(patch.object(self.context, "set_alpn_protocols"))
        self.wrap = self.enterContext(patch.object(self.context, "wrap_socket"))
        self.secure_socket = self.wrap.return_value
        self.context_factory = self.enterContext(
            patch.object(ssl, "SSLContext", return_value=self.context))

        self.factory = self.enterContext(patch.object(socket, "socket"))
        self.raw = self.factory.return_value
        self.lookup = self.enterContext(patch.object(
            socket, "getaddrinfo", side_effect=AssertionError("Unexpected DNS lookup")))
        self.create_connection = self.enterContext(patch.object(
            socket, "create_connection", side_effect=AssertionError("Unexpected resolver wrapper")))

    def tearDown(self):
        self.lookup.assert_not_called()
        self.create_connection.assert_not_called()

    def test_http_connects_to_numeric_ipv4_with_timeout_and_no_tls(self):
        result = _open_fetch_socket("example.org", "8.8.8.8", "http")
        self.assertIs(result, self.raw)
        self.factory.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        self.assertEqual(self.raw.method_calls, [call.settimeout(15), call.connect(("8.8.8.8", 80))])
        self.context_factory.assert_not_called()
        self.wrap.assert_not_called()
        self.raw.close.assert_not_called()

    def test_https_keeps_hostname_for_sni_and_certificate_validation(self):
        result = _open_fetch_socket("DOCS.PYTHON.ORG.", "8.8.8.8", "https")
        self.assertIs(result, self.secure_socket)
        self.raw.connect.assert_called_once_with(("8.8.8.8", 443))
        self.context_factory.assert_called_once_with(ssl.PROTOCOL_TLS_CLIENT)
        self.load_certs.assert_called_once_with()
        self.alpn.assert_called_once_with(["http/1.1"])
        self.assertTrue(self.context.check_hostname)
        self.assertEqual(self.context.verify_mode, ssl.CERT_REQUIRED)
        self.assertIsNone(self.context.keylog_filename)
        self.wrap.assert_called_once_with(self.raw, server_hostname="docs.python.org")
        self.raw.close.assert_not_called()
        self.secure_socket.close.assert_not_called()

    def test_ipv6_uses_numeric_destination_and_zero_scope(self):
        _open_fetch_socket("example.org", "2606:4700:4700:0:0:0:0:1111", "https")
        self.factory.assert_called_once_with(socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        self.raw.connect.assert_called_once_with(("2606:4700:4700::1111", 443, 0, 0))
        self.wrap.assert_called_once_with(self.raw, server_hostname="example.org")

    def test_literal_ip_is_also_the_tls_verification_target(self):
        _open_fetch_socket("8.8.8.8", "8.8.8.8", "https")
        self.wrap.assert_called_once_with(self.raw, server_hostname="8.8.8.8")

    def test_invalid_input_never_creates_socket_or_tls_context(self):
        cases = [
            ("printer.local", "8.8.8.8", "https"),
            ("example.org", "127.0.0.1", "https"),
            ("example.org", "::1", "https"),
            ("example.org", "::ffff:8.8.8.8", "https"),
            ("example.org", "example.org", "https"),
            ("example.org", "8.8.8.8", "ftp"),
            ("example.org", "8.8.8.8", None),
            ("8.8.8.8", "1.1.1.1", "https"),
        ]
        for arguments in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises((ValueError, PermissionError)):
                    _open_fetch_socket(*arguments)
        self.factory.assert_not_called()
        self.context_factory.assert_not_called()

    def test_tls_configuration_failure_prevents_connection(self):
        self.load_certs.side_effect = OSError("certificate store unavailable")
        with self.assertRaises(OSError):
            _open_fetch_socket("example.org", "8.8.8.8", "https")
        self.factory.assert_not_called()

    def test_timeout_setup_failure_closes_socket(self):
        self.raw.settimeout.side_effect = OSError("timeout setup failed")
        with self.assertRaises(OSError):
            _open_fetch_socket("example.org", "8.8.8.8", "https")
        self.raw.connect.assert_not_called()
        self.raw.close.assert_called_once_with()
        self.wrap.assert_not_called()

    def test_connect_timeout_closes_socket_without_retry(self):
        error = TimeoutError("connection timed out")
        self.raw.connect.side_effect = error
        with self.assertRaises(TimeoutError) as caught:
            _open_fetch_socket("example.org", "8.8.8.8", "https")
        self.assertIs(caught.exception, error)
        self.factory.assert_called_once()
        self.raw.connect.assert_called_once()
        self.raw.close.assert_called_once_with()
        self.wrap.assert_not_called()

    def test_certificate_failure_closes_socket_without_plaintext_fallback(self):
        error = ssl.SSLCertVerificationError("hostname mismatch")
        self.wrap.side_effect = error
        with self.assertRaises(ssl.SSLCertVerificationError) as caught:
            _open_fetch_socket("example.org", "8.8.8.8", "https")
        self.assertIs(caught.exception, error)
        self.factory.assert_called_once()
        self.raw.connect.assert_called_once_with(("8.8.8.8", 443))
        self.raw.close.assert_called_once_with()
        self.assertTrue(self.context.check_hostname)
        self.assertEqual(self.context.verify_mode, ssl.CERT_REQUIRED)

    def test_interruption_during_connect_or_handshake_closes_socket(self):
        for target in (self.raw.connect, self.wrap):
            with self.subTest(stage=target._mock_name):
                self.raw.close.reset_mock()
                target.side_effect = KeyboardInterrupt()
                try:
                    with self.assertRaises(KeyboardInterrupt):
                        _open_fetch_socket("example.org", "8.8.8.8", "https")
                    self.raw.close.assert_called_once_with()
                finally:
                    target.side_effect = None

    def test_socket_creation_failure_is_propagated(self):
        self.factory.side_effect = OSError("no socket resources")
        with self.assertRaises(OSError):
            _open_fetch_socket("example.org", "8.8.8.8", "http")
        self.raw.connect.assert_not_called()
        self.raw.close.assert_not_called()

    def test_successful_socket_belongs_to_caller_for_cleanup(self):
        result = _open_fetch_socket("example.org", "8.8.8.8", "https")
        result.close()
        self.secure_socket.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
