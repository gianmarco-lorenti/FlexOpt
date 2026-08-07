"""Quantity-related domain models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flexopt.core._validation import validate_name, validate_numeric_scalar


@dataclass(frozen=True)
class Bounds:
    """Store lower and upper numeric bounds.

    Parameters
    ----------
    lower:
        Lower bound.
    upper:
        Upper bound.

    Returns
    -------
    None
        This dataclass stores the validated bounds.
    """

    lower: float = -np.inf
    upper: float = np.inf

    def __post_init__(self) -> None:
        validate_numeric_scalar(self.lower, label="`lower`")
        validate_numeric_scalar(self.upper, label="`upper`")
        if self.lower > self.upper:
            raise ValueError("`lower` cannot be greater than `upper`.")


@dataclass(frozen=True)
class Symbol:
    """Represent a declared system input or output symbol."""

    name: str

    def __post_init__(self) -> None:
        validate_name(self.name)


@dataclass(frozen=True)
class Variable:
    """Represent an input variable to optimize."""

    name: str
    bounds: Bounds

    def __post_init__(self) -> None:
        validate_name(self.name)
        if not isinstance(self.bounds, Bounds):
            raise TypeError("`bounds` must be a Bounds instance.")


@dataclass(frozen=True)
class FixedInput:
    """Represent a system input fixed to one scalar value."""

    name: str
    value: float

    def __post_init__(self) -> None:
        validate_name(self.name)
        validate_numeric_scalar(self.value)


@dataclass(frozen=True)
class Constant:
    """Represent a scalar constant available to expressions."""

    name: str
    value: float

    def __post_init__(self) -> None:
        validate_name(self.name)
        validate_numeric_scalar(self.value)
