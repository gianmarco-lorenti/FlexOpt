"""pymoo integration for FlexOpt core problems."""

from __future__ import annotations

import numpy as np
from pymoo.core.problem import ElementwiseProblem

from flexopt.core import Problem, System
from flexopt.core.evaluation import (
    Candidates,
    Evaluator,
    INPUT_DIM,
    OUTPUT_DIM,
    VARIABLE_DIM,
    build_dataarray,
    dataarray_row_to_dict,
)


class PymooProblem(ElementwiseProblem):
    """Elementwise pymoo problem built from a FlexOpt Problem description."""

    def __init__(self, problem: Problem):
        self.problem = problem
        self.evaluator = Evaluator(problem)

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

    def _evaluate(self, x, out, *args, **kwargs):
        variables = build_dataarray(
            np.asarray(x, dtype=float),
            items=self.problem.variables,
            item_dim=VARIABLE_DIM,
            candidate_labels=(0,),
        )
        evaluated = self.evaluator.evaluate(Candidates(variables=variables))

        out["F"] = evaluated.objectives.isel(candidate=0).values
        if self.problem.has_ineq_constraints:
            out["G"] = evaluated.ineq_constraints.isel(candidate=0).values
        if self.problem.has_eq_constraints:
            out["H"] = evaluated.eq_constraints.isel(candidate=0).values

        out["details"] = {
            "inputs": dataarray_row_to_dict(evaluated.inputs, item_dim=INPUT_DIM),
            "outputs": dataarray_row_to_dict(evaluated.outputs, item_dim=OUTPUT_DIM),
        }


def build(problem: Problem, system: System | None = None) -> PymooProblem:
    """Transform a core Problem into a pymoo problem."""
    if system is not None and problem.system != system:
        raise ValueError("`problem.system` must match the passed `system`.")
    return PymooProblem(problem=problem)


__all__ = ["PymooProblem", "build"]
