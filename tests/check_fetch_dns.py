"""Check DNS handling with simulated resolver replies and no network traffic."""
import socket
import unittest
from unittest.mock import patch

from agent_core.tools.fetch import _resolve_fetch_addresses


def ipv4(address="8.8.8.8", port=443):
    return (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP,
            "", (address, port))


def ipv6(address="2606:4700:4700::1111", port=443, flow=0, scope=0):
    return (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP,
            "", (address, port, flow, scope))


class FetchDNSTests(unittest.TestCase):
    def setUp(self):
        # Never allow these tests to use a real resolver or connection.
        self.lookup = self.enterContext(patch.object(socket, "getaddrinfo"))
        self.lookup.return_value = [ipv4()]
        self.connect = self.enterContext(patch.object(socket, "create_connection"))

    def tearDown(self):
        self.connect.assert_not_called()

    def test_looks_up_absolute_name_once_with_tcp_and_both_families(self):
        self.assertEqual(_resolve_fetch_addresses("DOCS.PYTHON.ORG", 443), ["8.8.8.8"])
        self.lookup.assert_called_once_with(
            "docs.python.org.", 443, family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)

    def test_normalizes_existing_final_dot_and_supports_http_port(self):
        self.lookup.return_value = [ipv4(port=80)]
        self.assertEqual(_resolve_fetch_addresses("docs.python.org.", 80), ["8.8.8.8"])
        self.assertEqual(self.lookup.call_args.args, ("docs.python.org.", 80))

    def test_public_literals_skip_dns(self):
        for address in ("8.8.8.8", "2606:4700:4700::1111"):
            with self.subTest(address=address):
                self.assertEqual(_resolve_fetch_addresses(address, 443), [address])
        self.lookup.assert_not_called()

    def test_invalid_input_is_rejected_before_dns(self):
        for host in ("printer", "printer.local", "127.0.0.1", "::1",
                     "169.254.169.254", "example..org", None):
            with self.subTest(host=host):
                with self.assertRaises((ValueError, PermissionError)):
                    _resolve_fetch_addresses(host, 443)
        for port in (None, True, "443", 443.0, 0, 8080, -1, 65536):
            with self.subTest(port=port):
                with self.assertRaises(ValueError):
                    _resolve_fetch_addresses("example.org", port)
        self.lookup.assert_not_called()

    def test_keeps_order_and_deduplicates_normalized_addresses(self):
        self.lookup.return_value = [
            ipv6("2606:4700:4700:0:0:0:0:1111"), ipv4(), ipv6(), ipv4("1.1.1.1")]
        self.assertEqual(_resolve_fetch_addresses("example.org", 443),
                         ["2606:4700:4700::1111", "8.8.8.8", "1.1.1.1"])

    def test_any_disallowed_result_rejects_whole_lookup_in_either_order(self):
        for forbidden in (ipv4("127.0.0.1"), ipv4("10.0.0.1"),
                          ipv4("169.254.169.254"), ipv4("100.64.0.1"),
                          ipv6("::1"), ipv6("::ffff:8.8.8.8")):
            for records in ([ipv4(), forbidden], [forbidden, ipv4()]):
                with self.subTest(records=records):
                    self.lookup.return_value = records
                    with self.assertRaises(PermissionError):
                        _resolve_fetch_addresses("example.org", 443)

    def test_empty_and_oversized_results_are_errors(self):
        self.lookup.return_value = []
        with self.assertRaises(OSError):
            _resolve_fetch_addresses("example.org", 443)
        self.lookup.return_value = [ipv4()] * 64
        self.assertEqual(_resolve_fetch_addresses("example.org", 443), ["8.8.8.8"])
        self.lookup.return_value = [ipv4()] * 65
        with self.assertRaises(ValueError):
            _resolve_fetch_addresses("example.org", 443)

    def test_disallowed_last_result_is_not_hidden_by_duplicates(self):
        self.lookup.return_value = [ipv4()] * 63 + [ipv4("127.0.0.1")]
        with self.assertRaises(PermissionError):
            _resolve_fetch_addresses("example.org", 443)

    def test_resolver_failure_is_sanitized_without_retry(self):
        for error in (socket.gaierror("private resolver details"),
                      OSError("private resolver details")):
            with self.subTest(error=type(error).__name__):
                self.lookup.reset_mock()
                self.lookup.side_effect = error
                with self.assertRaises(OSError) as caught:
                    _resolve_fetch_addresses("example.org", 443)
                self.assertNotIn("private resolver details", str(caught.exception))
                self.lookup.assert_called_once()

    def test_rejects_unexpected_family_protocol_type_port_and_ip_text(self):
        for record in (
            (socket.AF_UNIX, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("8.8.8.8", 443)),
            (socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_TCP, "", ("8.8.8.8", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_UDP, "", ("8.8.8.8", 443)),
            ipv4(port=80), ipv4("example.org"), ipv4("127.1"),
            ipv4("2606:4700:4700::1111"), ipv6("8.8.8.8"),
        ):
            with self.subTest(record=record):
                self.lookup.return_value = [record]
                with self.assertRaises(ValueError):
                    _resolve_fetch_addresses("example.org", 443)

    def test_rejects_scoped_or_special_flow_ipv6(self):
        for record in (ipv6(scope=2), ipv6(flow=1)):
            with self.subTest(record=record):
                self.lookup.return_value = [record]
                with self.assertRaises(PermissionError):
                    _resolve_fetch_addresses("example.org", 443)

    def test_fresh_calls_do_not_reuse_previous_resolution(self):
        self.lookup.side_effect = [[ipv4()], [ipv4("127.0.0.1")]]
        self.assertEqual(_resolve_fetch_addresses("example.org", 443), ["8.8.8.8"])
        with self.assertRaises(PermissionError):
            _resolve_fetch_addresses("example.org", 443)
        self.assertEqual(self.lookup.call_count, 2)


if __name__ == "__main__":
    unittest.main()
