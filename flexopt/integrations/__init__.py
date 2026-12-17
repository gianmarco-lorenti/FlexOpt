"""Integration registry for turning core problems into solver-specific objects."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from flexopt.core import Problem

from .pymoo import build as build_pymoo
from .pyheterogeneous import build as build_pyheterogeneous


Builder = Callable[..., object]

_INTEGRATIONS: dict[str, Builder] = {
    "pymoo": build_pymoo,
    "pyheterogeneous": build_pyheterogeneous,
}


def register(name: str, builder: Builder) -> None:
    """Register a solver-specific integration builder."""
    if not name:
        raise ValueError("Integration name cannot be empty.")
    if not callable(builder):
        raise TypeError("`builder` must be callable.")
    _INTEGRATIONS[name] = builder


def get(name: str) -> Builder:
    """Return a registered integration builder."""
    try:
        return _INTEGRATIONS[name]
    except KeyError as exc:
        known = ", ".join(sorted(_INTEGRATIONS)) or "<none>"
        raise KeyError(f"Unknown integration '{name}'. Registered: {known}") from exc


def build(problem: Problem, integration: str = "pymoo", **kwargs):
    """Build a solver-specific object from a core problem."""
    builder = get(integration)
    return builder(problem, **kwargs)


def build_from_file(path: str | Path, integration: str = "pymoo", **kwargs):
    """Load a problem from file and build the requested integration."""
    from flexopt.config import load_problem

    return build(load_problem(path), integration=integration, **kwargs)


__all__ = [
    "Builder",
    "build",
    "build_from_file",
    "get",
    "register",
]
