"""Expression domain models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Expression:
    """Represent a declarative expression."""

    name: str
    expr: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("`name` must be a string.")
        if not self.name:
            raise ValueError("Expression name cannot be empty.")
        if not isinstance(self.expr, str):
            raise TypeError("`expr` must be a string.")
        if not self.expr:
            raise ValueError(f"Expression '{self.name}' must define an expr.")


@dataclass(frozen=True)
class Objective(Expression):
    """Represent an objective expression."""


@dataclass(frozen=True)
class InequalityConstraint(Expression):
    """Represent an inequality constraint expression."""


@dataclass(frozen=True)
class EqualityConstraint(Expression):
    """Represent an equality constraint expression."""
