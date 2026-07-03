"""Problem domain model."""

from __future__ import annotations

from dataclasses import dataclass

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

    @property
    def has_constants(self) -> bool:
        """Whether the problem defines reusable scalar constants."""
        return bool(self.constants)

    @property
    def has_constraints(self) -> bool:
        """Whether the problem defines any constraints."""
        return self.has_ineq_constraints or self.has_eq_constraints

    def __post_init__(self) -> None:
        if not isinstance(self.system, System):
            raise TypeError("`system` must be a System instance.")

        if not isinstance(self.variables, tuple):
            raise TypeError("`variables` must be a tuple of Variable objects.")
        for item in self.variables:
            if not isinstance(item, Variable):
                raise TypeError("`variables` must contain Variable objects.")

        if not isinstance(self.objectives, tuple):
            raise TypeError("`objectives` must be a tuple of Objective objects.")
        for item in self.objectives:
            if not isinstance(item, Objective):
                raise TypeError("`objectives` must contain Objective objects.")

        if not isinstance(self.ineq_constraints, tuple):
            raise TypeError(
                "`ineq_constraints` must be a tuple of InequalityConstraint objects."
            )
        for item in self.ineq_constraints:
            if not isinstance(item, InequalityConstraint):
                raise TypeError(
                    "`ineq_constraints` must contain InequalityConstraint objects."
                )

        if not isinstance(self.eq_constraints, tuple):
            raise TypeError(
                "`eq_constraints` must be a tuple of EqualityConstraint objects."
            )
        for item in self.eq_constraints:
            if not isinstance(item, EqualityConstraint):
                raise TypeError(
                    "`eq_constraints` must contain EqualityConstraint objects."
                )

        if not isinstance(self.fixed_inputs, tuple):
            raise TypeError("`fixed_inputs` must be a tuple of FixedInput objects.")
        for item in self.fixed_inputs:
            if not isinstance(item, FixedInput):
                raise TypeError("`fixed_inputs` must contain FixedInput objects.")

        if not isinstance(self.constants, tuple):
            raise TypeError("`constants` must be a tuple of Constant objects.")
        for item in self.constants:
            if not isinstance(item, Constant):
                raise TypeError("`constants` must contain Constant objects.")

        if not self.variables:
            raise ValueError("Problem must define at least one variable.")
        if not self.objectives:
            raise ValueError("Problem must define at least one objective.")

        if len({item.name for item in self.fixed_inputs}) != len(self.fixed_inputs):
            raise ValueError("`fixed_inputs` items must have unique names.")
        if len({item.name for item in self.variables}) != len(self.variables):
            raise ValueError("`variables` items must have unique names.")
        if len({item.name for item in self.objectives}) != len(self.objectives):
            raise ValueError("`objectives` items must have unique names.")
        if len({item.name for item in self.ineq_constraints}) != len(
            self.ineq_constraints
        ):
            raise ValueError("`ineq_constraints` items must have unique names.")
        if len({item.name for item in self.eq_constraints}) != len(self.eq_constraints):
            raise ValueError("`eq_constraints` items must have unique names.")
        if len({item.name for item in self.constants}) != len(self.constants):
            raise ValueError("`constants` items must have unique names.")

        variable_names = {item.name for item in self.variables}
        fixed_input_names = {item.name for item in self.fixed_inputs}
        constant_names = {item.name for item in self.constants}
        system_input_names = {item.name for item in self.system.inputs}
        system_output_names = {item.name for item in self.system.outputs}

        if fixed_input_names & variable_names:
            overlap = ", ".join(sorted(fixed_input_names & variable_names))
            raise ValueError(
                f"Fixed inputs and variables must be disjoint. Overlap: {overlap}."
            )

        if system_output_names & (variable_names | fixed_input_names):
            overlap = ", ".join(
                sorted(system_output_names & (variable_names | fixed_input_names))
            )
            raise ValueError(
                f"System outputs must be disjoint from problem inputs. Overlap: {overlap}."
            )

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

        missing = system_input_names - (fixed_input_names | variable_names)
        if missing:
            raise ValueError(
                "Fixed inputs and variables must cover every system input. "
                f"Missing: {', '.join(sorted(missing))}."
            )

        if constant_names & (system_input_names | system_output_names):
            overlap = ", ".join(
                sorted(constant_names & (system_input_names | system_output_names))
            )
            raise ValueError(
                f"Constants must be disjoint from system inputs and outputs. "
                f"Overlap: {overlap}."
            )

        allowed_symbols = system_input_names | system_output_names | constant_names
        expression_engine = ExpressionEngine()
        for expression in (
            tuple(self.objectives)
            + tuple(self.ineq_constraints)
            + tuple(self.eq_constraints)
        ):
            expression_engine.validate(expression, allowed_symbols=allowed_symbols)
