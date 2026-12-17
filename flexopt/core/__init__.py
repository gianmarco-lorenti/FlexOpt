"""Core domain models for flexible optimization problems."""

from flexopt.core.evaluation import (
    CANDIDATE_DIM,
    Candidate,
    Archive,
    Log,
    EQUALITY_DIM,
    Evaluator,
    EXPRESSION_BACKENDS,
    ExpressionBackend,
    ExpressionEngine,
    INEQUALITY_DIM,
    INPUT_DIM,
    OBJECTIVE_DIM,
    OUTPUT_DIM,
    NumExprBackend,
    VARIABLE_DIM,
    build_dataarray,
    dataarray_labels,
    dataarray_row_to_dict,
    dataarray_to_local_dict,
    dataarray_to_numpy2d,
    ensure_dataarray,
    evaluate,
)
from flexopt.core.expressions import (
    Expression,
    EqualityConstraint,
    InequalityConstraint,
    Objective,
)
from flexopt.core.problem import Problem
from flexopt.core.quantities import Bounds, Constant, FixedInput, Symbol, Variable
from flexopt.core.model import Model

from flexopt.core.solver import Solver

__all__ = [
    "Solver",
    "Bounds",
    "evaluate",
    "Evaluator",
    "Expression",
    "ExpressionBackend",
    "ExpressionEngine",
    "NumExprBackend",
    "EXPRESSION_BACKENDS",
    "Objective",
    "InequalityConstraint",
    "EqualityConstraint",
    "CANDIDATE_DIM",
    "VARIABLE_DIM",
    "INPUT_DIM",
    "OUTPUT_DIM",
    "OBJECTIVE_DIM",
    "INEQUALITY_DIM",
    "EQUALITY_DIM",
    "build_dataarray",
    "ensure_dataarray",
    "dataarray_to_numpy2d",
    "dataarray_to_local_dict",
    "dataarray_labels",
    "dataarray_row_to_dict",
    "Problem",
    "Candidate",
    "Archive",
    "Log",
    "Symbol",
    "Variable",
    "FixedInput",
    "Constant",
    "Model",
]
