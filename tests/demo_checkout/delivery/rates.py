FREE_SHIPPING_THRESHOLD = 5000
SHIPPING_CENTS = 500


def shipping_cost(subtotal_cents):
    if subtotal_cents >= FREE_SHIPPING_THRESHOLD:
        return 0
    return SHIPPING_CENTS
