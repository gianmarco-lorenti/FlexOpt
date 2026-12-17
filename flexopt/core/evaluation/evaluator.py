"""Vectorized solver execution for candidates with partial evaluation state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from flexopt.core.evaluation.budget import Budget
from flexopt.core.evaluation.data import Candidate
from flexopt.core.evaluation.expression_engine import ExpressionEngine
from flexopt.core.evaluation.log import Log
from flexopt.core.problem import Problem
from flexopt.core.solver import Solver


@dataclass(frozen=True)
class Evaluator:
    """Evaluate requested targets, accumulating results on individual candidates.

    Parameters
    ----------
    problem:
        Problem defining the solver and expression evaluations.
    expression_engine:
        Optional expression engine; the default engine is created when omitted.
    log:
        Optional Log recording requests linked to actual solver calls. Reused
        results do not produce call records, but their requests remain recorded.
        Analytical expressions have no solver call records. No candidate cache
        is consulted automatically.
    budget:
        Optional Budget limiting the points executed per solver. Each request
        is checked as a whole before any solver runs, so it is either executed
        entirely or refused with BudgetExceededError without side effects.
        Reused results are free; executed points are charged as attempted.
    """

    problem: Problem
    expression_engine: ExpressionEngine | None = None
    log: Log | None = None
    budget: Budget | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.problem, Problem):
            raise TypeError("`problem` must be a Problem instance.")
        if self.log is not None and not isinstance(self.log, Log):
            raise TypeError("`log` must be a Log instance or None.")
        if self.budget is not None:
            if not isinstance(self.budget, Budget):
                raise TypeError("`budget` must be a Budget instance or None.")
            # A misspelled solver name would silently leave a solver unlimited.
            unknown = set(self.budget.limits) - {item.name for item in self.problem.model.solvers}
            if unknown:
                raise ValueError(f"Budget limits unknown solvers: {', '.join(sorted(unknown))}.")
        if self.expression_engine is None:
            object.__setattr__(self, "expression_engine", ExpressionEngine())
        elif not isinstance(self.expression_engine, ExpressionEngine):
            raise TypeError("`expression_engine` must be an ExpressionEngine instance.")

    def _select_targets(self, targets: Sequence[str] | None) -> tuple[str, ...]:
        """Validate requested names and return them in problem declaration order."""
        if targets is None:
            return self.problem.targets
        if isinstance(targets, (str, bytes)) or not isinstance(targets, Sequence):
            raise TypeError("`targets` must be a sequence of target names or None.")
        if any(not isinstance(name, str) for name in targets):
            raise TypeError("Every target name must be a string.")
        requested = set(targets)
        unknown = requested - set(self.problem.targets)
        if unknown:
            raise ValueError(f"Unknown targets: {', '.join(sorted(unknown))}.")
        return tuple(name for name in self.problem.targets if name in requested)

    def _build_solver_inputs(
        self, solver: Solver, candidates: list[Candidate],
    ) -> np.ndarray:
        """Build a batch in solver input order using variables and fixed inputs."""
        fixed = {item.name: float(item.value) for item in self.problem.fixed_inputs}
        rows = [
            [candidate.variables[item.name] if item.name in candidate.variables
             else fixed[item.name] for item in solver.inputs]
            for candidate in candidates
        ]
        return np.asarray(rows, dtype=float).reshape(len(candidates), solver.n_inputs)

    def _run_solver(
        self, solver: Solver, inputs: np.ndarray, *, request_id: int | None = None,
    ) -> np.ndarray:
        """Execute and validate one solver call, optionally logging its outcome."""
        if self.budget is not None:
            # Charge before running: a call that raises has still been attempted.
            self.budget.charge(solver.name, len(inputs))
        started = perf_counter() if self.log is not None else None
        error = None
        try:
            values = np.asarray(solver.solver_fn(inputs), dtype=float)
            expected_shape = (len(inputs), solver.n_outputs)
            if values.shape != expected_shape:
                raise ValueError(
                    f"Solver '{solver.name}' returned shape {values.shape}; "
                    f"expected {expected_shape}."
                )
            return values
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # One record for either outcome; input preparation and result
            # storage happen outside this method and are not timed.
            if self.log is not None:
                self.log.record(solver.name, len(inputs), perf_counter() - started, error,
                                request_id=request_id)

    def _run_solvers(
        self, batches: list[tuple[Solver, list[Candidate]]], *, request_id: int | None = None,
    ) -> None:
        """Run each nonempty solver batch and save all outputs on its candidates."""
        for solver, candidates in batches:
            if not candidates:
                continue
            inputs = self._build_solver_inputs(solver, candidates)
            values = self._run_solver(solver, inputs, request_id=request_id)
            # Commit only after the complete batch has passed shape validation.
            for candidate, row in zip(candidates, values):
                candidate._store_results("outputs", {
                    output.name: float(value)
                    for output, value in zip(solver.outputs, row)
                })

    def _evaluate_expressions(
        self, expressions, candidates: list[Candidate], category: str,
    ) -> None:
        """Compute requested formulas only for candidates missing their values."""
        fixed = {item.name: float(item.value) for item in self.problem.fixed_inputs}
        constants = {item.name: float(item.value) for item in self.problem.constants}
        for expression in expressions:
            batch = [candidate for candidate in candidates
                     if expression.name not in candidate.evaluated[category]]
            if not batch:
                continue
            # A formula's rows may have different other available outputs.
            # Gather only symbols actually referenced by this expression.
            contexts = [
                {**candidate.variables, **fixed, **candidate.outputs, **constants}
                for candidate in batch
            ]
            context = {
                name: np.asarray([row[name] for row in contexts], dtype=float)
                for name in self.expression_engine.referenced_symbols(expression)
            }
            values = np.asarray(
                self.expression_engine.evaluate(expression, local_dict=context), dtype=float,
            )
            if values.ndim == 0:
                values = np.full(len(batch), float(values))
            if values.shape != (len(batch),):
                raise ValueError(
                    f"Expression '{expression.name}' must have one value per candidate."
                )
            for candidate, value in zip(batch, values):
                candidate._store_results(category, {expression.name: float(value)})

    def evaluate(
        self, candidates: Sequence[Candidate], *, targets: Sequence[str] | None = None,
    ) -> list[Candidate]:
        """Evaluate requested targets and update the supplied candidates in place.

        Parameters
        ----------
        candidates:
            Candidates belonging to this evaluator's exact Problem instance.
            Each candidate may already contain a different subset of results.
        targets:
            Names from problem.targets. None requests all targets and all
            model outputs; an empty sequence requests nothing. Repeated
            target names are ignored. Previously evaluated values are reused.

        Returns
        -------
        list[Candidate]
            The same candidate objects in their original order, with results
            accumulated. All outputs of executed solvers are saved, but only
            requested expressions are evaluated. No results are shared between
            distinct candidate objects, even if their variables are equal.

        Raises
        ------
        ValueError
            If a target is unknown or a candidate belongs to another problem.
        TypeError
            If candidates or targets have an invalid type.
        """
        selected_targets = self._select_targets(targets)
        selected = set(selected_targets)
        if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
            raise TypeError("`candidates` must be a sequence of Candidate instances.")
        result = list(candidates)
        for candidate in result:
            if not isinstance(candidate, Candidate):
                raise TypeError("Every candidate must be a Candidate instance.")
            if candidate.problem is not self.problem:
                raise ValueError("Candidate belongs to a different problem.")
        # The same object can occur more than once in the returned sequence;
        # it must still enter each solver/expression batch at most once.
        unique = list({id(candidate): candidate for candidate in result}.values())
        groups = (
            ("objectives", self.problem.objectives),
            ("ineq_constraints", self.problem.ineq_constraints),
            ("eq_constraints", self.problem.eq_constraints),
        )
        batches = {solver.name: [] for solver in self.problem.model.solvers}
        for candidate in unique:
            # First exclude targets already computed on this particular point.
            pending = [
                expression.name for category, expressions in groups
                for expression in expressions
                if expression.name in selected
                and expression.name not in candidate.evaluated[category]
            ]
            required = {
                solver.name for name in pending
                for solver in self.problem.solvers_for_target(name)
            }
            for solver in self.problem.model.solvers:
                if targets is not None and solver.name not in required:
                    continue
                # Available outputs let a newly requested formula bypass its
                # solver even when that formula itself has never been evaluated.
                if any(output.name not in candidate.evaluated["outputs"]
                       for output in solver.outputs):
                    batches[solver.name].append(candidate)

        request_id = None
        if self.log is not None:
            # Include dependencies of already evaluated targets, otherwise a
            # fully reused request would disappear from the requested counts.
            requested_solvers = ({solver.name for solver in self.problem.model.solvers}
                                 if targets is None else {
                                     solver.name for name in selected
                                     for solver in self.problem.solvers_for_target(name)})
            counts = {}
            for solver in self.problem.model.solvers:
                if solver.name not in requested_solvers:
                    continue
                batch = batches[solver.name]
                pending_ids = {id(candidate) for candidate in batch}
                pending_rows = sum(id(candidate) in pending_ids for candidate in result)
                counts[solver.name] = {
                    "requested_points": len(result), "reused_points": len(result)-pending_rows,
                    "duplicate_points": pending_rows-len(batch), "pending_points": len(batch),
                }
            request_id = self.log.begin_request(len(result), len(unique), selected_targets, counts)
        try:
            if self.budget is not None:
                # Refuse the whole request up front, so a budget error never
                # leaves some solvers executed and others not.
                self.budget.check({name: len(batch) for name, batch in batches.items()})
            self._run_solvers([
                (solver, batches[solver.name]) for solver in self.problem.model.solvers
            ], request_id=request_id)
            for category, expressions in groups:
                self._evaluate_expressions(
                    tuple(item for item in expressions if item.name in selected), unique, category,
                )
        except Exception as exc:
            if self.log is not None:
                self.log.finish_request(request_id, f"{type(exc).__name__}: {exc}")
            raise
        else:
            if self.log is not None:
                self.log.finish_request(request_id)
        return result


def evaluate(
    problem: Problem, candidates: Sequence[Candidate], *, targets: Sequence[str] | None = None,
    log: Log | None = None, budget: Budget | None = None,
) -> list[Candidate]:
    """Update candidates, optionally logging and limiting solver calls.

    See Evaluator.evaluate() for target selection and candidate reuse behavior.
    """
    return Evaluator(problem, log=log, budget=budget).evaluate(candidates, targets=targets)
