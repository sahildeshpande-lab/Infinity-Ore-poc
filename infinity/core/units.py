"""Unit context and dimensional validation using Pint."""
from __future__ import annotations

import pint

ureg = pint.UnitRegistry()
Q_ = ureg.Quantity

DIM_ENERGY = ureg.joule.dimensionality
DIM_MASS = ureg.kilogram.dimensionality
DIM_VELOCITY = (ureg.km / ureg.hour).dimensionality

REQUIRED_UNITS = {
    "energy_J": DIM_ENERGY,
    "mass_kg": DIM_MASS,
    "velocity_kmh": DIM_VELOCITY,
}


class UnitValidationError(ValueError):
    """Raised when a quantity has the wrong dimensionality."""


def validate_quantity(value, expected_dim, name: str) -> pint.Quantity:
    if not isinstance(value, pint.Quantity):
        raise UnitValidationError(
            f"{name}: expected a Pint Quantity, got {type(value).__name__}"
        )
    if value.dimensionality != expected_dim:
        raise UnitValidationError(
            f"{name}: expected dimensionality {expected_dim}, got {value.dimensionality}"
        )
    return value


def validate_values(values: dict[str, pint.Quantity]) -> dict[str, pint.Quantity]:
    validated: dict[str, pint.Quantity] = {}
    for name, q in values.items():
        expected = REQUIRED_UNITS.get(name)
        if expected is None:
            raise UnitValidationError(f"unknown quantity name: {name}")
        validated[name] = validate_quantity(q, expected, name)
    return validated
