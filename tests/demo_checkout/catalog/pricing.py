def discounted_subtotal(subtotal_cents, discount_percent):
    if subtotal_cents < 0 or not 0 <= discount_percent <= 100:
        raise ValueError("Invalid price or discount")
    return subtotal_cents * (100 - discount_percent) // 100
