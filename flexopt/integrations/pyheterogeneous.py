"""Translate pyheterogeneous target requests to FlexOpt evaluations."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np

from flexopt.core import Archive, Budget, Log, Problem
from flexopt.integrations.pymoo import PymooProblem


class PyheterogeneousProblem(PymooProblem):
    """Expose FlexOpt through pyhet's X/targets/dictionary interface.

    Parameters
    ----------
    problem:
        FlexOpt problem. Equality constraints are currently unsupported by
        the pyhet evaluation path and are rejected explicitly.
    archive:
        Optional Archive belonging to the exact same problem. Records fresh
        candidates even when reuse is disabled, once they hold results.
    use_cache:
        Reuse archived candidates at exact variable values. Defaults to False.
        When True without an archive, the adapter creates one.
    log:
        Optional Log passed to the FlexOpt evaluator. This adapter does not
        alter pyhet scheduling, block expansion, counters or estimated costs.
    budget:
        Optional Budget capping executed points per solver, enforced by the
        FlexOpt evaluator independently of pyhet's own budget counter.

    Notes
    -----
    All outputs of executed solvers stay on the candidates. Only requested
    targets are returned to pyhet, even when other targets are already cached.
    """

    def __init__(self, problem: Problem, *, archive: Archive | None = None,
                 use_cache: bool = False, log: Log | None = None,
                 budget: Budget | None = None):
        if not isinstance(problem, Problem):
            raise TypeError("`problem` must be a FlexOpt Problem instance.")
        if problem.has_eq_constraints:
            raise ValueError("The pyheterogeneous integration does not support equality constraints.")
        super().__init__(problem, archive=archive, use_cache=use_cache, log=log, budget=budget)
        # Keep external indices and internal expression names separate.
        self._target_map = {
            **{("F", i): ("objectives", item.name) for i, item in enumerate(problem.objectives)},
            **{("G", i): ("ineq_constraints", item.name) for i, item in enumerate(problem.ineq_constraints)},
        }

    def _select_targets(self, targets) -> tuple[tuple[str, int], ...]:
        """Normalize one target or a sequence and reject unknown indices/types."""
        if targets is None:
            return tuple(self._target_map)
        if isinstance(targets, tuple) and len(targets) == 2 and isinstance(targets[0], str):
            targets = (targets,)
        if isinstance(targets, (str, bytes)) or not isinstance(targets, Sequence):
            raise TypeError("`targets` must be a target tuple, a sequence of tuples or None.")
        selected = {}
        for target in targets:
            if (not isinstance(target, tuple) or len(target) != 2
                    or not isinstance(target[0], str) or not isinstance(target[1], Integral)):
                raise ValueError(f"Invalid pyheterogeneous target: {target!r}.")
            if target not in self._target_map:
                raise ValueError(f"Unknown pyheterogeneous target: {target!r}.")
            selected[target] = None
        return tuple(selected)

    def evaluate(self, X, *args, targets=None, **kwargs):
        """Return F/G matrices and tuple-keyed columns for requested targets.

        None requests every F/G target; an empty sequence requests none.
        The return value is always a dictionary, including when called directly
        by a pyhet scheduler. Extra pymoo keyword arguments are accepted.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim not in (1, 2) or X.shape[-1] != self.n_var:
            raise ValueError("X must have one column per problem variable.")
        kwargs["return_as_dictionary"] = True
        # _evaluate supplies the complete response. Do not prepopulate it with
        # unrelated return_values_of keys, which pyhet could interpret as real.
        kwargs["return_values_of"] = []
        return super().evaluate(X, *args, targets=targets, **kwargs)

    def _evaluate(self, X, out, *args, targets=None, **kwargs):
        selected = self._select_targets(targets)
        candidates = self._get_candidates(X)
        names = tuple(self._target_map[target][1] for target in selected)
        try:
            self.evaluator.evaluate(candidates, targets=names)
        finally:
            self._archive(candidates)

        # Matrices retain pyhet's full dimensions. Unrequested columns are
        # placeholders, not additional evaluated targets.
        out["F"] = np.full((len(X), self.n_obj), np.inf)
        out["G"] = np.full((len(X), self.n_ieq_constr), np.inf)
        for target in selected:
            category, name = self._target_map[target]
            values = np.asarray([getattr(candidate, category)[name] for candidate in candidates], dtype=float)
            out[target] = values
            kind, index = target
            out[kind][:, index] = values


def build(problem: Problem, *, archive: Archive | None = None, use_cache: bool = False,
          log: Log | None = None, budget: Budget | None = None) -> PyheterogeneousProblem:
    """Build the request adapter; pyhet owns eval_times, blocks and scheduling."""
    return PyheterogeneousProblem(problem, archive=archive, use_cache=use_cache, log=log,
                                  budget=budget)


__all__ = ["PyheterogeneousProblem", "build"]
