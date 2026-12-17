"""Passive candidate storage, independent of an integration's reuse policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from flexopt.core._validation import validate_numeric_scalar
from flexopt.core.evaluation.data import Candidate
from flexopt.core.problem import Problem


@dataclass(eq=False)
class Archive:
    """Keep candidate references for one explicitly assigned problem.

    Parameters
    ----------
    problem:
        Problem shared by all archived candidates. Do not change this reference
        during the archive's lifetime; clear() removes entries, not the binding.

    Methods
    -------
    get(variables):
        Return the latest candidate at this point or None. Keys use exact variable values
        in problem declaration order, without rounding.
    add(candidate):
        Store the candidate itself, without copying its accumulated results.
        Distinct objects at the same point are retained separately. Adding the
        same object again does not duplicate it or change the lookup index.
    clear():
        Remove all entries while retaining the assigned problem.

    Notes
    -----
    Iteration follows insertion order; len(archive) counts candidate objects,
    including repeated points. Results remain live references, not snapshots.
    This class never evaluates candidates or decides whether to reuse them.
    """

    problem: Problem
    _candidates: list[Candidate] = field(init=False, default_factory=list, repr=False)
    _by_variables: dict[tuple[float, ...], Candidate] = field(init=False, default_factory=dict, repr=False)
    _candidate_ids: set[int] = field(init=False, default_factory=set, repr=False)

    def __post_init__(self) -> None:
        """Validate the explicit problem binding."""
        if not isinstance(self.problem, Problem):
            raise TypeError("`problem` must be a Problem instance.")

    def _key(self, variables: Mapping[str, float]) -> tuple[float, ...]:
        """Validate variable coverage and preserve the problem's column order."""
        if not isinstance(variables, Mapping):
            raise TypeError("`variables` must be a mapping from names to scalar values.")
        names = tuple(item.name for item in self.problem.variables)
        if set(variables) != set(names):
            raise ValueError("Archive variable names must match problem variables.")
        for name in names:
            validate_numeric_scalar(variables[name], label=f"Variable '{name}'")
        return tuple(float(variables[name]) for name in names)

    def get(self, variables: Mapping[str, float]) -> Candidate | None:
        """Return the most recently added candidate at these exact values, or None."""
        return self._by_variables.get(self._key(variables))

    def add(self, candidate: Candidate) -> None:
        """Keep a candidate once by identity, allowing repeated variable values."""
        if not isinstance(candidate, Candidate):
            raise TypeError("`candidate` must be a Candidate instance.")
        if candidate.problem is not self.problem:
            raise ValueError("Candidate belongs to a different problem.")
        key = self._key(candidate.variables)
        if id(candidate) in self._candidate_ids:
            return
        self._candidates.append(candidate)
        self._candidate_ids.add(id(candidate))
        self._by_variables[key] = candidate

    def __len__(self) -> int:
        """Return the number of distinct candidate objects stored."""
        return len(self._candidates)

    def __iter__(self):
        """Iterate over candidate references in insertion order."""
        return iter(self._candidates)

    def clear(self) -> None:
        """Remove stored references without changing candidates or the problem."""
        self._candidates.clear()
        self._by_variables.clear()
        self._candidate_ids.clear()
