"""Construction helpers for quantity primitives."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from flexopt.core.quantities import Bounds, Constant, FixedInput, Symbol, Variable


def build_symbol(name: str | Symbol) -> Symbol:
    """Build a symbol from a name or return an existing symbol."""
    if isinstance(name, Symbol):
        return name
    return Symbol(name=name)


def build_bounds(spec) -> Bounds:
    """Build numeric bounds from a compact specification."""
    if spec is None:
        return Bounds()
    if isinstance(spec, Bounds):
        return spec
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if len(spec) != 2:
            raise ValueError("Bound specifications must contain two values.")
        lower, upper = spec
        lower = -np.inf if lower is None else lower
        upper = np.inf if upper is None else upper
        return Bounds(lower=lower, upper=upper)
    raise TypeError("Bounds must be built from Bounds, None, or a two-value sequence.")


def build_variable(name: str, spec) -> Variable:
    """Build a variable from a compact bounds specification."""
    if isinstance(spec, Variable):
        if spec.name != name:
            raise ValueError(
                f"Variable spec name '{spec.name}' does not match '{name}'."
            )
        return spec
    return Variable(name=name, bounds=build_bounds(spec))


def build_fixed_input(name: str, spec) -> FixedInput:
    """Build a fixed input from a scalar specification."""
    if isinstance(spec, FixedInput):
        if spec.name != name:
            raise ValueError(
                f"Fixed input spec name '{spec.name}' does not match '{name}'."
            )
        return spec
    return FixedInput(name=name, value=spec)


def build_constant(name: str, spec) -> Constant:
    """Build a constant from a scalar specification."""
    if isinstance(spec, Constant):
        if spec.name != name:
            raise ValueError(
                f"Constant spec name '{spec.name}' does not match '{name}'."
            )
        return spec
    return Constant(name=name, value=spec)
