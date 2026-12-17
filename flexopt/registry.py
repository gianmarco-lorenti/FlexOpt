"""Registry for user-provided solver callables."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


SolverCallable = Callable[[np.ndarray], np.ndarray]

_SOLVERS: dict[str, SolverCallable] = {}


def register_solver(name: str, solver_fn: SolverCallable) -> None:
    """Register a callable that maps input arrays to output arrays."""
    _SOLVERS[name] = solver_fn


def get_solver(name: str) -> SolverCallable:
    """Return a registered solver callable."""
    try:
        return _SOLVERS[name]
    except KeyError as exc:
        known = ", ".join(sorted(_SOLVERS)) or "<none>"
        raise KeyError(f"Unknown solver '{name}'. Registered solvers: {known}") from exc
