"""pymoo integration for FlexOpt core problems."""

from __future__ import annotations

import numpy as np
from pymoo.core.problem import Problem as PymooBaseProblem

from flexopt.core import Archive, Budget, Log, Problem as FlexOptProblem, Model
from flexopt.core.evaluation.data import Candidate
from flexopt.core.evaluation.evaluator import Evaluator


class PymooProblem(PymooBaseProblem):
    """Batched pymoo problem with optional candidate recording and reuse.

    archive stores candidate references even with use_cache=False, after their
    evaluation: only candidates with at least one computed result are added, so
    a batch refused by the budget leaves the archive unchanged. With
    use_cache=True, candidates at identical variable values are reused, also
    within one batch; an archive is created when none is supplied. Only solver execution is skipped:
    pymoo's requests, evaluation flags and n_eval accounting remain its own.
    log optionally records actual solver calls through the FlexOpt evaluator.
    budget optionally caps executed points per solver: a pymoo batch that does
    not fit raises BudgetExceededError before any solver runs.
    """

    def __init__(self, problem: FlexOptProblem, *, archive: Archive | None = None,
                 use_cache: bool = False, log: Log | None = None,
                 budget: Budget | None = None):
        if not isinstance(problem, FlexOptProblem):
            raise TypeError("`problem` must be a FlexOpt Problem instance.")
        if not isinstance(use_cache, bool):
            raise TypeError("`use_cache` must be a bool.")
        if archive is not None:
            if not isinstance(archive, Archive):
                raise TypeError("`archive` must be an Archive instance or None.")
            if archive.problem is not problem:
                raise ValueError("Archive belongs to a different problem.")
        self.problem = problem
        self.archive = Archive(problem) if archive is None and use_cache else archive
        self.use_cache = use_cache
        self.evaluator = Evaluator(problem, log=log, budget=budget)

        self.variables = list(problem.variables)

        xl = np.array([quantity.bounds.lower for quantity in self.variables], dtype=float)
        xu = np.array([quantity.bounds.upper for quantity in self.variables], dtype=float)

        super().__init__(
            n_var=problem.n_variables,
            n_obj=problem.n_objectives,
            n_ieq_constr=problem.n_ineq_constraints,
            n_eq_constr=problem.n_eq_constraints,
            xl=xl,
            xu=xu,
        )

    def _get_candidates(self, X: np.ndarray) -> list[Candidate]:
        """Create candidates or reuse exact points according to adapter policy."""
        names = [item.name for item in self.problem.variables]
        candidates = []
        # New candidates are archived only after evaluation, so repeated rows
        # of this batch must find each other here to be executed once.
        fresh: dict[tuple[float, ...], Candidate] = {}
        for row in X:
            variables = dict(zip(names, row))
            candidate = None
            if self.use_cache:
                key = tuple(float(value) for value in row)
                candidate = self.archive.get(variables) or fresh.get(key)
            if candidate is None:
                candidate = Candidate(self.problem, variables)
                if self.use_cache:
                    fresh[key] = candidate
            candidates.append(candidate)
        return candidates

    def _archive(self, candidates: list[Candidate]) -> None:
        """Archive candidates holding results; unevaluated ones are left out."""
        if self.archive is None:
            return
        for candidate in candidates:
            # Also called after a failed request, to keep results already paid for.
            if any(candidate.evaluated.values()):
                self.archive.add(candidate)

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.problem.n_variables:
            raise ValueError("X must have one column per problem variable.")
        candidates = self._get_candidates(X)
        try:
            self.evaluator.evaluate(candidates)
        finally:
            self._archive(candidates)

        # Reconstruct optimizer matrices in problem declaration order, regardless
        # of the order in which individual candidate results were accumulated.
        def collect(category, quantities):
            names = [item.name for item in quantities]
            return np.asarray([
                [getattr(candidate, category)[name] for name in names]
                for candidate in candidates
            ], dtype=float).reshape(len(candidates), len(names))

        out["F"] = collect("objectives", self.problem.objectives)
        if self.problem.has_ineq_constraints:
            out["G"] = collect("ineq_constraints", self.problem.ineq_constraints)
        if self.problem.has_eq_constraints:
            out["H"] = collect("eq_constraints", self.problem.eq_constraints)

        fixed = {item.name: float(item.value) for item in self.problem.fixed_inputs}
        out["inputs"] = np.asarray([
            [candidate.variables[item.name] if item.name in candidate.variables
             else fixed[item.name] for item in self.problem.inputs]
            for candidate in candidates
        ], dtype=float).reshape(len(candidates), len(self.problem.inputs))
        out["outputs"] = collect("outputs", self.problem.outputs)


def build(problem: FlexOptProblem, model: Model | None = None, *, archive: Archive | None = None,
          use_cache: bool = False, log: Log | None = None,
          budget: Budget | None = None) -> PymooProblem:
    """Transform a core Problem into a pymoo problem."""
    if model is not None and problem.model != model:
        raise ValueError("`problem.model` must match the passed `model`.")
    return PymooProblem(problem=problem, archive=archive, use_cache=use_cache, log=log,
                        budget=budget)


__all__ = ["PymooProblem", "build"]
