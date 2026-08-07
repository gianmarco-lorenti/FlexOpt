"""Small validation helpers for core domain objects."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numbers import Number


def validate_name(
    value: object,
) -> str:
    """Validate a non-empty string name and return it unchanged."""
    if not isinstance(value, str):
        raise TypeError("`name` must be a string.")
    if not value:
        raise ValueError("`name` cannot be empty.")
    return value


def validate_unique_names(items: Iterable[object]) -> None:
    """Ensure the items expose unique string `name` attributes."""
    names = tuple(validate_name(getattr(item, "name", None)) for item in items)
    validate_unique_values(names, label="names")


def validate_unique_values(
    values: Iterable[object],
    *,
    label: str = "values",
) -> tuple[object, ...]:
    """Ensure values are unique and return them as a tuple."""
    values = tuple(values)
    if len(values) != len(set(values)):
        raise ValueError(f"`{label}` must be unique.")
    return values


def validate_collection(
    items: object,
    *,
    item_type: type[object],
) -> tuple[object, ...]:
    """Validate a homogeneous tuple of items and return it unchanged."""
    if not isinstance(items, tuple):
        raise TypeError(f"`items` must be a tuple of {item_type.__name__} objects.")
    for item in items:
        if not isinstance(item, item_type):
            raise TypeError(f"`items` must contain {item_type.__name__} objects.")
    return items


def validate_numeric_scalar(
    value: object,
    label: str = "`value`",
):
    """Validate a numeric scalar and return it unchanged."""
    if not np.isscalar(value) or not isinstance(value, Number):
        raise TypeError(f"{label} must be a numeric scalar.")
    if np.isnan(value):
        raise ValueError(f"{label} cannot be NaN.")
    return value
