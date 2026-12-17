"""Construction helpers for problems."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from flexopt.build.quantities import (
    build_constant,
    build_fixed_input,
    build_symbol,
    build_variable,
)
from flexopt.core.expressions import (
    EqualityConstraint,
    InequalityConstraint,
    Objective,
)
from flexopt.core.evaluation.expression_engine import ExpressionEngine
from flexopt.core.problem import Problem
from flexopt.core.solver import Solver
from flexopt.core.model import Model


def _collection(specs: Mapping[str, object], builder) -> tuple[object, ...]:
    if not isinstance(specs, Mapping):
        raise TypeError("Specs must be a mapping from names to specs.")
    return tuple(builder(name, spec) for name, spec in specs.items())


def _expression_collection(specs: Mapping[str, str], expr_type) -> tuple[object, ...]:
    if not isinstance(specs, Mapping):
        raise TypeError("Expression specs must be a mapping from names to exprs.")
    return tuple(expr_type(name=name, expr=expr) for name, expr in specs.items())


def build_problem(
    *,
    model: Model | None = None,
    variables: Mapping[str, object],
    objectives: Mapping[str, str],
    fixed_inputs: Mapping[str, object] | None = None,
    constants: Mapping[str, object] | None = None,
    ineq_constraints: Mapping[str, str] | None = None,
    eq_constraints: Mapping[str, str] | None = None,
) -> Problem:
    """Build a validated problem from compact specs."""
    fixed_inputs = {} if fixed_inputs is None else fixed_inputs
    constants = {} if constants is None else constants
    ineq_constraints = {} if ineq_constraints is None else ineq_constraints
    eq_constraints = {} if eq_constraints is None else eq_constraints

    if not isinstance(variables, Mapping):
        raise TypeError("`variables` must be a mapping from names to specs.")
    if not isinstance(fixed_inputs, Mapping):
        raise TypeError("`fixed_inputs` must be a mapping from names to specs.")
    if not isinstance(constants, Mapping):
        raise TypeError("`constants` must be a mapping from names to specs.")
    if not isinstance(ineq_constraints, Mapping):
        raise TypeError(
            "`ineq_constraints` must be a mapping from names to specs."
        )
    if not isinstance(eq_constraints, Mapping):
        raise TypeError("`eq_constraints` must be a mapping from names to specs.")

    if model is None:
        # Preserve the implicit analytical model as an executable solver,
        # so its inputs also define the Model interface.
        input_names = tuple((*variables, *fixed_inputs))
        expressions = (
            _expression_collection(objectives, Objective)
            + _expression_collection(ineq_constraints, InequalityConstraint)
            + _expression_collection(eq_constraints, EqualityConstraint)
        )
        output_names = tuple(item.name for item in expressions)
        if len(output_names) != len(set(output_names)):
            raise ValueError("Analytical objectives and constraints must have unique names.")
        engine = ExpressionEngine()
        for expression in expressions:
            engine.validate(expression, allowed_symbols=set(input_names) | set(constants))

        def analytical_fn(values):
            context = {name: values[:, i] for i, name in enumerate(input_names)}
            context.update({name: float(value) for name, value in constants.items()})
            columns = []
            for expression in expressions:
                result = np.asarray(engine.evaluate(expression, local_dict=context), dtype=float)
                if result.ndim == 0:
                    result = np.full(len(values), float(result))
                if result.shape != (len(values),):
                    raise ValueError(f"Expression '{expression.name}' must have one value per candidate.")
                columns.append(result)
            return np.column_stack(columns)

        model = Model(
            name="implicit_model",
            solvers=(Solver(
                name="analytical",
                inputs=tuple(build_symbol(name) for name in input_names),
                outputs=tuple(build_symbol(name) for name in output_names),
                solver_fn=analytical_fn,
            ),),
        )
        objectives = {name: name for name in objectives}
        ineq_constraints = {name: name for name in ineq_constraints}
        eq_constraints = {name: name for name in eq_constraints}
    objectives = _expression_collection(objectives, Objective)
    ineq_constraints = _expression_collection(ineq_constraints, InequalityConstraint)
    eq_constraints = _expression_collection(eq_constraints, EqualityConstraint)

    return Problem(
        model=model,
        variables=_collection(variables, build_variable),
        objectives=objectives,
        fixed_inputs=_collection(fixed_inputs, build_fixed_input),
        constants=_collection(constants, build_constant),
        ineq_constraints=ineq_constraints,
        eq_constraints=eq_constraints,
    )
