"""Problem domain model."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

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
from flexopt.core.solver import Solver
from flexopt.core.model import Model


@dataclass(frozen=True)
class Problem:
    """Describe an optimization problem built on top of a model.

    Parameters
    ----------
    model:
        Model supplying the numerical outputs used in the expressions.
    variables:
        Optimized inputs and their bounds.
    objectives:
        Objective expressions. Target names must be unique across objectives,
        inequality constraints and equality constraints.
    ineq_constraints:
        Inequality expressions following the convention g(x) <= 0.
    eq_constraints:
        Equality expressions following the convention h(x) = 0.
    fixed_inputs:
        Fixed input values. Together with variables, these must cover exactly
        the model inputs, without overlapping each other.
    constants:
        Scalar parameters available in expressions, distinct from model
        input and output names.

    Attributes
    ----------
    inputs:
        Input symbols exposed by the associated model.
    outputs:
        Output symbols exposed by the associated model.
    targets:
        Tuple of target names in declaration order: objectives, inequality
        constraints, then equality constraints. Computed once at initialization.

    Methods
    -------
    solvers_for_target(name):
        Return the solvers required by an objective or constraint, in model
        declaration order. Dependencies are computed once at initialization.
        Expressions using only inputs and constants require no solvers.
    replace_solver(name, solver):
        Return a new problem whose model has the named solver replaced, with
        the same variables, expressions, fixed inputs and constants.

    Returns
    -------
    None
        This dataclass stores the validated problem definition.
    """

    model: Model
    variables: tuple[Variable, ...]
    objectives: tuple[Objective, ...]
    ineq_constraints: tuple[InequalityConstraint, ...]
    eq_constraints: tuple[EqualityConstraint, ...]
    fixed_inputs: tuple[FixedInput, ...]
    constants: tuple[Constant, ...]
    targets: tuple[str, ...] = field(init=False, compare=False)
    _solvers_for_target: dict[str, tuple[Solver, ...]] = field(
        init=False, repr=False, compare=False,
    )

    def solvers_for_target(self, name: str) -> tuple[Solver, ...]:
        """Return the required solvers using the precomputed target lookup.

        Raises
        ------
        ValueError
            If the name is not a declared objective or constraint.
        """
        if name not in self._solvers_for_target:
            raise ValueError(f"Target '{name}' is not declared by this problem.")
        return self._solvers_for_target[name]

    def replace_solver(self, name: str, solver: Solver) -> Problem:
        """Return a copy of this problem with one model solver swapped.

        See Model.replace_solver() for the interface requirements. The result
        is a distinct problem: candidates, archives and evaluators of this
        problem cannot be used with it, which keeps results of the two apart
        (for example true solver outputs and surrogate predictions).
        """
        return replace(self, model=self.model.replace_solver(name, solver))

    @property
    def inputs(self) -> tuple[Symbol, ...]:
        """Declared input symbols for this problem."""
        return self.model.inputs

    @property
    def outputs(self) -> tuple[Symbol, ...]:
        """Declared model outputs."""
        return self.model.outputs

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
        """Validate the definition and derive solver dependencies per target."""
        if not isinstance(self.model, Model):
            raise TypeError("`model` must be a Model instance.")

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
        # A target name identifies one expression, regardless of its category.
        expressions = self.objectives + self.ineq_constraints + self.eq_constraints
        validate_unique_names(expressions)
        validate_unique_names(self.constants)

        # cache name sets
        variable_names = {item.name for item in self.variables}
        fixed_input_names = {item.name for item in self.fixed_inputs}
        constant_names = {item.name for item in self.constants}
        model_input_names = {item.name for item in self.model.inputs}
        model_output_names = {item.name for item in self.model.outputs}

        # check fixed inputs vs variables
        if fixed_input_names & variable_names:
            overlap = ", ".join(sorted(fixed_input_names & variable_names))
            raise ValueError(
                f"Fixed inputs and variables must be disjoint. Overlap: {overlap}."
            )

        # check outputs vs inputs
        if model_output_names & (variable_names | fixed_input_names):
            overlap = ", ".join(
                sorted(model_output_names & (variable_names | fixed_input_names))
            )
            raise ValueError(
                f"Model outputs must be disjoint from problem inputs. Overlap: {overlap}."
            )

        # check declared model inputs
        for quantity in self.fixed_inputs:
            if quantity.name not in model_input_names:
                raise ValueError(
                    f"Fixed input '{quantity.name}' is not declared by the model."
                )

        for quantity in self.variables:
            if quantity.name not in model_input_names:
                raise ValueError(
                    f"Variable '{quantity.name}' is not declared by the model."
                )

        # check full input coverage
        missing = model_input_names - (fixed_input_names | variable_names)
        if missing:
            raise ValueError(
                "Fixed inputs and variables must cover every model input. "
                f"Missing: {', '.join(sorted(missing))}."
            )

        # check constant clashes
        if constant_names & (model_input_names | model_output_names):
            overlap = ", ".join(
                sorted(constant_names & (model_input_names | model_output_names))
            )
            raise ValueError(
                f"Constants must be disjoint from model inputs and outputs. "
                f"Overlap: {overlap}."
            )

        # check analytical expressions
        allowed_symbols = model_input_names | model_output_names | constant_names
        expression_engine = ExpressionEngine()
        solvers_by_target = {}
        for expression in expressions:
            expression_engine.validate(expression, allowed_symbols=allowed_symbols)
            # Only model outputs require numerical solvers; inputs and
            # constants are already available to analytical expressions.
            required_outputs = (
                expression_engine.referenced_symbols(expression) & model_output_names
            )
            required_solver_names = {
                self.model.solver_for_output(name).name
                for name in required_outputs
            }
            # Preserve model order and include each solver only once, even
            # when several of its outputs occur in the same expression.
            solvers_by_target[expression.name] = tuple(
                solver for solver in self.model.solvers
                if solver.name in required_solver_names
            )

        # Keep derived data out of the constructor and expose a lookup method,
        # following the same convention as Model's output-to-solver mapping.
        object.__setattr__(self, "_solvers_for_target", solvers_by_target)
        object.__setattr__(self, "targets", tuple(item.name for item in expressions))
