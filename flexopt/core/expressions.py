"""Expression domain models."""

from __future__ import annotations

from dataclasses import dataclass

from flexopt.core._validation import validate_name


@dataclass(frozen=True)
class Expression:
    """Represent a declarative expression."""

    name: str
    expr: str

    def __post_init__(self) -> None:
        validate_name(self.name)
        if not isinstance(self.expr, str):
            raise TypeError("`expr` must be a string.")
        if not self.expr:
            raise ValueError(f"Expression '{self.name}' must define an expr.")


@dataclass(frozen=True)
class Objective(Expression):
    """Represent an objective expression."""
    # TODO: Add support for objective sense (minimize/maximize). 
    # TODO: Add check for valid objective expression (i.e., no signs).


@dataclass(frozen=True)
class InequalityConstraint(Expression):
    """Represent an inequality constraint expression."""
    # TODO: Add check for valid inequality constraint expression ('<', '>', '<=', '>=').


@dataclass(frozen=True)
class EqualityConstraint(Expression):
    """Represent an equality constraint expression."""
    # TODO: Add check for valid equality constraint expression ('==').
