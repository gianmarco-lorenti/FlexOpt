"""Runtime evaluation for optimization problems."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from flexopt.core.evaluation import (
    CANDIDATE_DIM,
    EQUALITY_DIM,
    INPUT_DIM,
    INEQUALITY_DIM,
    OBJECTIVE_DIM,
    OUTPUT_DIM,
    VARIABLE_DIM,
)
from flexopt.core.evaluation.arrays import (
    build_dataarray,
    dataarray_to_local_dict,
    dataarray_to_numpy2d,
    ensure_dataarray,
)
from flexopt.core.evaluation.data import Candidates, Evaluations
from flexopt.core.evaluation.expression_engine import ExpressionEngine
from flexopt.core.problem import Problem


@dataclass(frozen=True)
class Evaluator:
    """Evaluate candidate points for one problem."""

    problem: Problem
    expression_engine: ExpressionEngine | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.problem, Problem):
            raise TypeError("`problem` must be a Problem instance.")
        if self.expression_engine is None:
            object.__setattr__(self, "expression_engine", ExpressionEngine())
        elif not isinstance(self.expression_engine, ExpressionEngine):
            raise TypeError("`expression_engine` must be an ExpressionEngine instance.")

    def _ensure_variables(self, candidates: Candidates) -> xr.DataArray:
        if not isinstance(candidates, Candidates):
            raise TypeError("`candidates` must be a Candidates instance.")

        variables = ensure_dataarray(
            candidates.variables,
            row_dim=CANDIDATE_DIM,
            col_dim=VARIABLE_DIM,
            label="variables",
        )
        expected_names = tuple(item.name for item in self.problem.variables)
        if tuple(variables.coords[VARIABLE_DIM].values) != expected_names:
            raise ValueError("Candidate variable labels must match problem variables.")
        return variables

    def _local_dict_from_dataarrays(
        self,
        *arrays: xr.DataArray,
    ) -> dict[str, np.ndarray]:
        context: dict[str, np.ndarray] = {}
        for array in arrays:
            context.update(
                dataarray_to_local_dict(
                    array,
                    row_dim=array.dims[0],
                    col_dim=array.dims[1],
                    label=array.dims[1],
                )
            )
        return context

    def _evaluate_expressions(
        self,
        expressions,
        context,
        n_points: int,
        item_dim: str,
        candidate_labels,
    ) -> xr.DataArray | None:
        if not expressions:
            return None
        columns = []
        for expression in expressions:
            values = np.asarray(
                self.expression_engine.evaluate(
                    expression,
                    local_dict=context,
                ),
                dtype=float,
            )
            if values.ndim == 0:
                values = np.full(n_points, float(values))
            if values.ndim != 1:
                raise ValueError(
                    f"Expression '{expression.name}' must evaluate to one dimension."
                )
            if values.size != n_points:
                raise ValueError(
                    f"Expression '{expression.name}' must have one value per "
                    "solution point."
                )
            columns.append(values)
        return build_dataarray(
            np.column_stack(columns),
            col_labels=[expression.name for expression in expressions],
            col_dim=item_dim,
            row_labels=candidate_labels,
            row_dim=CANDIDATE_DIM,
        )

    def build_full_inputs(self, variables: xr.DataArray) -> xr.DataArray:
        """Build complete batched system inputs from variable values."""
        fixed_inputs_by_name = {item.name: item for item in self.problem.fixed_inputs}
        variable_names = {item.name for item in self.problem.variables}
        candidate_labels = tuple(variables.coords[CANDIDATE_DIM].values)
        input_columns = []
        for input_name in (item.name for item in self.problem.inputs):
            if input_name in variable_names:
                input_columns.append(
                    np.asarray(
                        variables.sel({VARIABLE_DIM: input_name}).values,
                        dtype=float,
                    ).ravel()
                )
            else:
                fixed_input = fixed_inputs_by_name[input_name]
                input_columns.append(
                    np.full(variables.sizes[CANDIDATE_DIM], fixed_input.value, dtype=float)
                )
        return build_dataarray(
            values=np.column_stack(input_columns),
            col_labels=[item.name for item in self.problem.inputs],
            col_dim=INPUT_DIM,
            row_labels=candidate_labels,
            row_dim=CANDIDATE_DIM,
        )

    def _evaluate_system(self, inputs: xr.DataArray) -> xr.DataArray:
        inputs = ensure_dataarray(
            inputs,
            row_dim=CANDIDATE_DIM,
            col_dim=INPUT_DIM,
            label="inputs",
        )
        if tuple(inputs.coords[INPUT_DIM].values) != tuple(
            item.name for item in self.problem.inputs
        ):
            raise ValueError("Input labels must match system inputs.")

        outputs = build_dataarray(
            self.problem.system.system_fn(
                dataarray_to_numpy2d(
                    inputs,
                    row_dim=CANDIDATE_DIM,
                    col_dim=INPUT_DIM,
                )
            ),
            col_labels=[item.name for item in self.problem.outputs],
            col_dim=OUTPUT_DIM,
            row_labels=tuple(inputs.coords[CANDIDATE_DIM].values),
            row_dim=CANDIDATE_DIM,
        )
        if outputs.sizes[CANDIDATE_DIM] != inputs.sizes[CANDIDATE_DIM]:
            raise ValueError("Outputs must have one row per input point.")
        return outputs

    def evaluate(self, candidates: Candidates) -> Evaluations:
        """Return a new evaluated candidate batch."""
        variables = self._ensure_variables(candidates)
        inputs = self.build_full_inputs(variables)
        n_points = int(variables.sizes[CANDIDATE_DIM])
        outputs = self._evaluate_system(inputs)

        context = self._local_dict_from_dataarrays(variables, outputs)
        context.update(
            {item.name: float(item.value) for item in self.problem.fixed_inputs}
        )
        context.update({item.name: float(item.value) for item in self.problem.constants})
        objectives = self._evaluate_expressions(
            self.problem.objectives,
            context,
            n_points,
            OBJECTIVE_DIM,
            tuple(inputs.coords[CANDIDATE_DIM].values),
        )
        ineq_constraints = self._evaluate_expressions(
            self.problem.ineq_constraints,
            context,
            n_points,
            INEQUALITY_DIM,
            tuple(inputs.coords[CANDIDATE_DIM].values),
        )
        eq_constraints = self._evaluate_expressions(
            self.problem.eq_constraints,
            context,
            n_points,
            EQUALITY_DIM,
            tuple(inputs.coords[CANDIDATE_DIM].values),
        )

        return Evaluations(
            inputs=inputs,
            outputs=outputs,
            variables=variables,
            objectives=objectives,
            ineq_constraints=ineq_constraints,
            eq_constraints=eq_constraints,
        )


def evaluate(problem: Problem, candidates: Candidates) -> Evaluations:
    """Evaluate candidate points for a problem."""
    return Evaluator(problem).evaluate(candidates)
