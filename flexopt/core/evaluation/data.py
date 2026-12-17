"""Individual candidates and their accumulated evaluation results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from flexopt.core._validation import validate_numeric_scalar
from flexopt.core.problem import Problem


@dataclass(eq=False)
class Candidate:
    """Represent one design point and the results computed for it.

    Parameters
    ----------
    problem:
        Problem defining the variables, fixed inputs and target expressions.
        Results belong to this problem; an evaluator for another problem
        cannot reuse this candidate.
    variables:
        Values of the optimization variables, keyed by name. Copied and
        normalized to floats at initialization. Treat these values and the
        problem reference as unchanged for the candidate's lifetime; create
        another candidate to represent a different design point.

    Attributes
    ----------
    outputs:
        Numerical outputs returned by executed solvers.
    objectives:
        Values of requested objective expressions.
    ineq_constraints:
        Values of requested inequality constraint expressions.
    eq_constraints:
        Values of requested equality constraint expressions.
    evaluated:
        Dictionary of sets with the same four category names above. Each set
        contains names whose values have been computed and saved. The
        evaluator updates values and their corresponding sets together.

    Notes
    -----
    Results start empty and accumulate in place across evaluations. Different
    candidates can have different evaluated outputs and targets. Input/result
    dictionaries are not protected against manual mutation.
    """

    problem: Problem
    variables: dict[str, float]
    outputs: dict[str, float] = field(init=False, default_factory=dict)
    objectives: dict[str, float] = field(init=False, default_factory=dict)
    ineq_constraints: dict[str, float] = field(init=False, default_factory=dict)
    eq_constraints: dict[str, float] = field(init=False, default_factory=dict)
    evaluated: dict[str, set[str]] = field(init=False, default_factory=lambda: {
        "outputs": set(),
        "objectives": set(),
        "ineq_constraints": set(),
        "eq_constraints": set(),
    })

    def __post_init__(self) -> None:
        """Validate variable coverage and copy values in problem order."""
        if not isinstance(self.problem, Problem):
            raise TypeError("`problem` must be a Problem instance.")
        if not isinstance(self.variables, Mapping):
            raise TypeError("`variables` must be a mapping from names to scalar values.")
        names = tuple(item.name for item in self.problem.variables)
        if set(self.variables) != set(names):
            raise ValueError("Candidate variable names must match problem variables.")
        for name in names:
            validate_numeric_scalar(self.variables[name], label=f"Variable '{name}'")
        self.variables = {name: float(self.variables[name]) for name in names}

    def _store_results(self, category: str, values: dict[str, float]) -> None:
        """Save values before marking their names as evaluated."""
        getattr(self, category).update(values)
        self.evaluated[category].update(values)
