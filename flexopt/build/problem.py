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
from flexopt.core.evaluation.expression_engine import ExpressionEngine
from flexopt.core.expressions import (
    EqualityConstraint,
    Expression,
    InequalityConstraint,
    Objective,
)
from flexopt.core.problem import Problem
from flexopt.core.system import System


def _collection(specs: Mapping[str, object], builder) -> tuple[object, ...]:
    if not isinstance(specs, Mapping):
        raise TypeError("Specs must be a mapping from names to specs.")
    return tuple(builder(name, spec) for name, spec in specs.items())


def _expression_collection(specs: Mapping[str, str], expr_type) -> tuple[object, ...]:
    if not isinstance(specs, Mapping):
        raise TypeError("Expression specs must be a mapping from names to exprs.")
    return tuple(expr_type(name=name, expr=expr) for name, expr in specs.items())


def _identity_expression_collection(
    specs: Mapping[str, str],
    expr_type,
) -> tuple[object, ...]:
    if not isinstance(specs, Mapping):
        raise TypeError("Expression specs must be a mapping from names to exprs.")
    return tuple(expr_type(name=name, expr=name) for name in specs)


def _build_implicit_system_and_problem(
    *,
    variables: Mapping[str, object],
    fixed_inputs: Mapping[str, object],
    constants: Mapping[str, object],
    objectives: Mapping[str, str],
    ineq_constraints: Mapping[str, str],
    eq_constraints: Mapping[str, str],
) -> tuple[System, tuple[Objective, ...], tuple[InequalityConstraint, ...], tuple[EqualityConstraint, ...]]:
    variable_names = tuple(variables.keys())
    source_specs = (
        tuple(objectives.items())
        + tuple(ineq_constraints.items())
        + tuple(eq_constraints.items())
    )
    output_names = tuple(name for name, _ in source_specs)
    if len(output_names) != len(set(output_names)):
        raise ValueError(
            "Analytical objectives and constraints must have unique names."
        )

    expression_engine = ExpressionEngine()
    source_expressions = tuple(Expression(name=name, expr=expr) for name, expr in source_specs)

    fixed_values = {name: float(value) for name, value in fixed_inputs.items()}
    constant_values = {name: float(value) for name, value in constants.items()}
    allowed_source_symbols = set(variable_names)
    allowed_source_symbols.update(fixed_values)
    allowed_source_symbols.update(constant_values)
    for expression in source_expressions:
        expression_engine.validate(
            expression,
            allowed_symbols=allowed_source_symbols,
        )

    def system_fn(values):
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2:
            raise ValueError("System inputs must be a 2D array.")
        if array.shape[1] != len(variable_names):
            raise ValueError(
                "Implicit system inputs must match the problem variables."
            )

        n_points = array.shape[0]
        context = {
            name: array[:, index]
            for index, name in enumerate(variable_names)
        }
        context.update(
            {
                name: np.full(n_points, value, dtype=float)
                for name, value in fixed_values.items()
            }
        )
        context.update(
            {
                name: np.full(n_points, value, dtype=float)
                for name, value in constant_values.items()
            }
        )

        columns = []
        for expression in source_expressions:
            values = np.asarray(
                expression_engine.evaluate(expression, local_dict=context),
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
                    f"Expression '{expression.name}' must have one value per candidate."
                )
            columns.append(values)

        return (
            np.column_stack(columns)
            if columns
            else np.empty((n_points, 0), dtype=float)
        )

    system = System(
        name="implicit_system",
        inputs=tuple(build_symbol(name) for name in variable_names),
        outputs=tuple(build_symbol(name) for name in output_names),
        system_fn=system_fn,
    )
    return (
        system,
        _identity_expression_collection(objectives, Objective),
        _identity_expression_collection(ineq_constraints, InequalityConstraint),
        _identity_expression_collection(eq_constraints, EqualityConstraint),
    )


def build_problem(
    *,
    system: System | None = None,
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

    if system is None:
        system, objectives, ineq_constraints, eq_constraints = (
            _build_implicit_system_and_problem(
                variables=variables,
                fixed_inputs=fixed_inputs,
                constants=constants,
                objectives=objectives,
                ineq_constraints=ineq_constraints,
                eq_constraints=eq_constraints,
            )
        )
    else:
        objectives = _expression_collection(objectives, Objective)
        ineq_constraints = _expression_collection(
            ineq_constraints,
            InequalityConstraint,
        )
        eq_constraints = _expression_collection(eq_constraints, EqualityConstraint)

    return Problem(
        system=system,
        variables=_collection(variables, build_variable),
        objectives=objectives,
        fixed_inputs=_collection(fixed_inputs, build_fixed_input),
        constants=_collection(constants, build_constant),
        ineq_constraints=ineq_constraints,
        eq_constraints=eq_constraints,
    )
