"""Hard limits on the number of points each solver may execute."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral


class BudgetExceededError(RuntimeError):
    """Raised when a request would execute more points than a budget allows."""


@dataclass(eq=False)
class Budget:
    """Cap the points executed by selected solvers across evaluations.

    Parameters
    ----------
    limits:
        Maximum number of executed points per solver name. Solvers not listed
        are unlimited. Copied at initialization; values must be integers >= 0.

    Attributes
    ----------
    used:
        Points charged so far per limited solver. Starts at zero.

    Methods
    -------
    remaining(solver):
        Points still available for a solver, or None if it is unlimited.
    check(points):
        Raise BudgetExceededError if any requested amount exceeds what remains.
    charge(solver, n_points):
        Add executed points to a solver's usage, after checking the limit.
    reset():
        Set every usage back to zero, keeping the limits.

    Notes
    -----
    A budget only counts points it is charged with. The Evaluator charges the
    points it actually executes, so results reused from a cache or already
    present on a candidate are free. Points of a call that raises are still
    charged: the attempt has been made.
    """

    limits: dict[str, int]
    used: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        """Validate and copy the limits, starting every usage at zero."""
        if not isinstance(self.limits, Mapping):
            raise TypeError("`limits` must be a mapping from solver names to integers.")
        limits = {}
        for name, limit in self.limits.items():
            if not isinstance(name, str) or not name:
                raise TypeError("Budget solver names must be non-empty strings.")
            # bool is an Integral, but True/False as a limit is surely a mistake.
            if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 0:
                raise ValueError(f"Budget limit for '{name}' must be an integer >= 0.")
            limits[name] = int(limit)
        self.limits = limits
        self.used = dict.fromkeys(limits, 0)

    def remaining(self, solver: str) -> int | None:
        """Return the points still available for a solver, None if unlimited."""
        if solver not in self.limits:
            return None
        return self.limits[solver] - self.used[solver]

    def check(self, points: Mapping[str, int]) -> None:
        """Check a whole request at once, so it is accepted or refused entirely.

        Raises
        ------
        BudgetExceededError
            If a limited solver is asked for more points than it has left.
        """
        exceeded = [
            f"'{name}' needs {n_points} points, {self.remaining(name)} left"
            for name, n_points in points.items()
            if name in self.limits and n_points > self.remaining(name)
        ]
        if exceeded:
            raise BudgetExceededError(f"Budget exceeded: {'; '.join(exceeded)}.")

    def charge(self, solver: str, n_points: int) -> None:
        """Record executed points; unlimited solvers are ignored."""
        if solver not in self.limits:
            return
        self.check({solver: n_points})
        self.used[solver] += n_points

    def reset(self) -> None:
        """Forget all usage while keeping the configured limits."""
        self.used = dict.fromkeys(self.limits, 0)
