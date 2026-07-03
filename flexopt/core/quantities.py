"""Quantity-related domain models."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Number

import numpy as np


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
        if not np.isscalar(self.lower) or not isinstance(self.lower, Number):
            raise TypeError("`lower` must be a numeric scalar.")
        if not np.isscalar(self.upper) or not isinstance(self.upper, Number):
            raise TypeError("`upper` must be a numeric scalar.")
        if np.isnan(self.lower) or np.isnan(self.upper):
            raise ValueError("`lower` and `upper` cannot be NaN.")
        if self.lower > self.upper:
            raise ValueError("`lower` cannot be greater than `upper`.")


@dataclass(frozen=True)
class Symbol:
    """Represent a declared system input or output symbol."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("`name` must be a string.")
        if not self.name:
            raise ValueError("Symbol name cannot be empty.")


@dataclass(frozen=True)
class Variable:
    """Represent an input variable to optimize."""

    name: str
    bounds: Bounds

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("`name` must be a string.")
        if not self.name:
            raise ValueError("Variable name cannot be empty.")
        if not isinstance(self.bounds, Bounds):
            raise TypeError("`bounds` must be a Bounds instance.")


@dataclass(frozen=True)
class FixedInput:
    """Represent a system input fixed to one scalar value."""

    name: str
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("`name` must be a string.")
        if not self.name:
            raise ValueError("Fixed input name cannot be empty.")
        if not np.isscalar(self.value) or not isinstance(self.value, Number):
            raise TypeError("`value` must be a numeric scalar.")


@dataclass(frozen=True)
class Constant:
    """Represent a scalar constant available to expressions."""

    name: str
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("`name` must be a string.")
        if not self.name:
            raise ValueError("Constant name cannot be empty.")
        if not np.isscalar(self.value) or not isinstance(self.value, Number):
            raise TypeError("`value` must be a numeric scalar.")
