from catalog.pricing import discounted_subtotal
from delivery.rates import shipping_cost


def quote_order(subtotal_cents, discount_percent=0):
    discounted = discounted_subtotal(subtotal_cents, discount_percent)
    shipping = shipping_cost(discounted)
    return {
        "subtotal_cents": discounted,
        "shipping_cents": shipping,
        "total_cents": discounted + shipping,
    }
