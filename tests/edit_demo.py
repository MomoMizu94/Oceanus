"""Disposable file for trying Oceanus's edit approval dialog."""

from dataclasses import dataclass


@dataclass
class Parcel:
    recipient: str
    weight_kg: float
    express: bool = False


def shipping_cost(parcel: Parcel) -> float:
    base_fee = 4.95
    weight_fee = parcel.weight_kg * 1.20
    express_fee = 7.50 if parcel.express else 0.0
    return round(base_fee + weight_fee + express_fee, 2)


def describe_parcel(parcel: Parcel) -> str:
    service = "express" if parcel.express else "standard"
    return f"Parcel for {parcel.recipient}: {parcel.weight_kg:.1f} kg, {service}"


def main() -> None:
    sample = Parcel(recipient="Avery", weight_kg=2.5, express=True)
    print(describe_parcel(sample))
    print(f"Shipping cost: ${shipping_cost(sample):.2f}")


if __name__ == "__main__":
    main()
