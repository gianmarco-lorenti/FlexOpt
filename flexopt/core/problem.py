"""Problem domain model."""

from __future__ import annotations

from dataclasses import dataclass

from flexopt.core._validation import (
    validate_collection, 
    validate_unique_names
)
from flexopt.core.evaluation.expression_engine import ExpressionEngine
from flexopt.core.expressions import (
    EqualityConstraint,
    InequalityConstraint,
    Objective,
)
from flexopt.core.quantities import Constant, FixedInput, Symbol, Variable
from flexopt.core.system import System


@dataclass(frozen=True)
class Problem:
    """Describe an optimization problem built on top of a system."""

    system: System
    variables: tuple[Variable, ...]
    objectives: tuple[Objective, ...]
    ineq_constraints: tuple[InequalityConstraint, ...]
    eq_constraints: tuple[EqualityConstraint, ...]
    fixed_inputs: tuple[FixedInput, ...]
    constants: tuple[Constant, ...]

    @property
    def inputs(self) -> tuple[Symbol, ...]:
        """Declared input symbols for this problem."""
        return self.system.inputs

    @property
    def outputs(self) -> tuple[Symbol, ...]:
        """Declared system outputs."""
        return self.system.outputs

    @property
    def n_variables(self) -> int:
        """Number of optimized variables."""
        return len(self.variables)

    @property
    def n_objectives(self) -> int:
        """Number of objective expressions."""
        return len(self.objectives)

    @property
    def n_ineq_constraints(self) -> int:
        """Number of inequality constraint expressions."""
        return len(self.ineq_constraints)

    @property
    def n_eq_constraints(self) -> int:
        """Number of equality constraint expressions."""
        return len(self.eq_constraints)

    @property
    def has_ineq_constraints(self) -> bool:
        """Whether the problem defines inequality constraints."""
        return bool(self.ineq_constraints)

    @property
    def has_eq_constraints(self) -> bool:
        """Whether the problem defines equality constraints."""
        return bool(self.eq_constraints)

    def __post_init__(self) -> None:
        if not isinstance(self.system, System):
            raise TypeError("`system` must be a System instance.")

        # check typed collections
        validate_collection(self.variables, item_type=Variable)
        validate_collection(self.objectives, item_type=Objective)
        validate_collection(self.ineq_constraints, item_type=InequalityConstraint)
        validate_collection(self.eq_constraints, item_type=EqualityConstraint)
        validate_collection(self.fixed_inputs, item_type=FixedInput)
        validate_collection(self.constants, item_type=Constant)

        # check required problem fields
        if not self.variables:
            raise ValueError("Problem must define at least one variable.")
        if not self.objectives:
            raise ValueError("Problem must define at least one objective.")

        # check duplicate names
        validate_unique_names(self.fixed_inputs)
        validate_unique_names(self.variables)
        validate_unique_names(self.objectives)
        validate_unique_names(self.ineq_constraints)
        validate_unique_names(self.eq_constraints)
        validate_unique_names(self.constants)

        # cache name sets
        variable_names = {item.name for item in self.variables}
        fixed_input_names = {item.name for item in self.fixed_inputs}
        constant_names = {item.name for item in self.constants}
        system_input_names = {item.name for item in self.system.inputs}
        system_output_names = {item.name for item in self.system.outputs}

        # check fixed inputs vs variables
        if fixed_input_names & variable_names:
            overlap = ", ".join(sorted(fixed_input_names & variable_names))
            raise ValueError(
                f"Fixed inputs and variables must be disjoint. Overlap: {overlap}."
            )

        # check outputs vs inputs
        if system_output_names & (variable_names | fixed_input_names):
            overlap = ", ".join(
                sorted(system_output_names & (variable_names | fixed_input_names))
            )
            raise ValueError(
                f"System outputs must be disjoint from problem inputs. Overlap: {overlap}."
            )

        # check declared system inputs
        for quantity in self.fixed_inputs:
            if quantity.name not in system_input_names:
                raise ValueError(
                    f"Fixed input '{quantity.name}' is not declared by the system."
                )

        for quantity in self.variables:
            if quantity.name not in system_input_names:
                raise ValueError(
                    f"Variable '{quantity.name}' is not declared by the system."
                )

        # check full input coverage
        missing = system_input_names - (fixed_input_names | variable_names)
        if missing:
            raise ValueError(
                "Fixed inputs and variables must cover every system input. "
                f"Missing: {', '.join(sorted(missing))}."
            )

        # check constant clashes
        if constant_names & (system_input_names | system_output_names):
            overlap = ", ".join(
                sorted(constant_names & (system_input_names | system_output_names))
            )
            raise ValueError(
                f"Constants must be disjoint from system inputs and outputs. "
                f"Overlap: {overlap}."
            )

        # check analytical expressions
        allowed_symbols = system_input_names | system_output_names | constant_names
        expression_engine = ExpressionEngine()
        for expression in (
            tuple(self.objectives)
            + tuple(self.ineq_constraints)
            + tuple(self.eq_constraints)
        ):
            expression_engine.validate(expression, allowed_symbols=allowed_symbols)
