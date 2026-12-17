"""Check destination addresses without contacting any of them."""
import socket
import ipaddress
import unittest
from unittest.mock import patch

from agent_core.tools.fetch import validate_public_ip


class FetchIPTests(unittest.TestCase):
    def test_tunnel_policy_does_not_depend_on_global_classification(self):
        # Python versions have changed special-address classifications. Our
        # explicit no-tunnels policy must hold even if is_global says True.
        with patch.object(ipaddress.IPv6Address, "is_global",
                          new=property(lambda address: True)):
            for address in ("2002:0808:0808::1",
                            "2001:0000:4136:e378:8000:63bf:3fff:fdd2"):
                with self.subTest(address=address):
                    with self.assertRaises(PermissionError):
                        validate_public_ip(address)

    def test_accepts_public_ipv4(self):
        for address in ("1.1.1.1", "8.8.8.8", "93.184.216.34"):
            with self.subTest(address=address):
                self.assertEqual(validate_public_ip(address), address)

    def test_accepts_and_normalizes_public_ipv6(self):
        address = "2606:4700:4700:0000:0000:0000:0000:1111"
        self.assertEqual(validate_public_ip(address), "2606:4700:4700::1111")
        self.assertEqual(validate_public_ip("2001:4860:4860::8888"),
                         "2001:4860:4860::8888")

    def test_rejects_private_loopback_and_link_local_ipv4(self):
        for address in ("10.0.0.1", "172.16.0.1", "172.31.255.255",
                        "192.168.1.1", "127.0.0.1", "127.255.255.254",
                        "169.254.169.254", "169.254.1.1"):
            with self.subTest(address=address):
                with self.assertRaises(PermissionError):
                    validate_public_ip(address)

    def test_rejects_shared_documentation_and_special_ipv4(self):
        # Shared carrier addresses are not private according to ipaddress,
        # but they are not globally reachable either. Checking only is_private
        # would miss them.
        for address in ("100.64.0.1", "100.127.255.254", "0.0.0.0",
                        "192.0.2.1", "198.51.100.1", "203.0.113.1",
                        "198.18.0.1", "240.0.0.1", "255.255.255.255"):
            with self.subTest(address=address):
                with self.assertRaises(PermissionError):
                    validate_public_ip(address)

    def test_rejects_multicast_in_both_address_families(self):
        for address in ("224.0.0.1", "239.255.255.255", "ff02::1", "ff0e::1"):
            with self.subTest(address=address):
                with self.assertRaises(PermissionError):
                    validate_public_ip(address)

    def test_rejects_local_documentation_and_reserved_ipv6(self):
        for address in ("::", "::1", "fc00::1", "fd12:3456::1",
                        "fe80::1", "fec0::1", "2001:db8::1", "4000::1"):
            with self.subTest(address=address):
                with self.assertRaises(PermissionError):
                    validate_public_ip(address)

    def test_rejects_mapped_translated_and_tunneled_ipv6(self):
        # Even a public embedded IPv4 address does not make these forms part
        # of the first version's supported destination policy.
        for address in ("::ffff:127.0.0.1", "::ffff:8.8.8.8",
                        "64:ff9b::7f00:1", "64:ff9b::808:808",
                        "64:ff9b:1::808:808", "2002:0808:0808::1",
                        "2002:7f00:1::1", "2001:0000:4136:e378:8000:63bf:3fff:fdd2"):
            with self.subTest(address=address):
                with self.assertRaises(PermissionError):
                    validate_public_ip(address)

    def test_rejects_wrong_types_and_non_numeric_addresses(self):
        for value in (None, True, 134744072, b"\x08\x08\x08\x08", [], {},
                      "", "localhost", "example.org", "https://1.1.1.1/",
                      "[2606:4700:4700::1111]", "1.1.1.1:80", "1.1.1.1/32",
                      " 1.1.1.1", "1.1.1.1\n", "1.1.1.999"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_public_ip(value)

    def test_rejects_alternative_ipv4_notation(self):
        for value in ("127.1", "2130706433", "0x7f000001", "0177.0.0.1",
                      "008.008.008.008", "8.8.2056"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_public_ip(value)

    def test_rejects_network_interface_suffixes(self):
        for value in ("fe80::1%eth0", "2606:4700:4700::1111%eth0",
                      "2606:4700:4700::1111%25eth0"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_public_ip(value)

    def test_never_looks_up_or_connects_to_an_address(self):
        with patch.object(socket, "getaddrinfo") as lookup:
            with patch.object(socket, "create_connection") as connect:
                validate_public_ip("8.8.8.8")
                with self.assertRaises(PermissionError):
                    validate_public_ip("127.0.0.1")
                with self.assertRaises(ValueError):
                    validate_public_ip("example.org")
        lookup.assert_not_called()
        connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
