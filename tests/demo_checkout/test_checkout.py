import unittest
from checkout.service import quote_order


class CheckoutTests(unittest.TestCase):
    def test_small_order(self):
        self.assertEqual(quote_order(2000)["total_cents"], 2500)

    def test_free_shipping(self):
        self.assertEqual(quote_order(6000)["shipping_cents"], 0)

    def test_exact_threshold(self):
        self.assertEqual(quote_order(5000)["shipping_cents"], 0)

    def test_discount_changes_shipping_eligibility(self):
        self.assertEqual(quote_order(5500, 10)["total_cents"], 5450)

    def test_shipping_charged_when_discount_drops_below_threshold(self):
        quote = quote_order(5500, 10)
        self.assertEqual(quote["subtotal_cents"], 4950)
        self.assertEqual(quote["shipping_cents"], 500)
        self.assertEqual(quote["total_cents"], 5450)

    def test_invalid_discount(self):
        with self.assertRaises(ValueError):
            quote_order(1000, 101)
