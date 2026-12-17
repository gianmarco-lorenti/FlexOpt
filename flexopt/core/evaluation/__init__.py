"""Runtime evaluation primitives for FlexOpt."""

CANDIDATE_DIM = "candidate"
VARIABLE_DIM = "variable"
INPUT_DIM = "input"
OUTPUT_DIM = "output"
OBJECTIVE_DIM = "objective"
INEQUALITY_DIM = "inequality"
EQUALITY_DIM = "equality"

from flexopt.core.evaluation.arrays import (
    build_dataarray,
    dataarray_labels,
    dataarray_row_to_dict,
    dataarray_to_local_dict,
    dataarray_to_numpy2d,
    ensure_dataarray,
)
from flexopt.core.evaluation.data import Candidate
from flexopt.core.evaluation.archive import Archive
from flexopt.core.evaluation.log import Log
from flexopt.core.evaluation.budget import Budget, BudgetExceededError
from flexopt.core.evaluation.evaluator import Evaluator, evaluate
from flexopt.core.evaluation.expression_engine import (
    EXPRESSION_BACKENDS,
    ExpressionBackend,
    ExpressionEngine,
    NumExprBackend,
)

__all__ = [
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
    "dataarray_labels",
    "dataarray_to_local_dict",
    "dataarray_row_to_dict",
    "Candidate",
    "Archive",
    "Log",
    "Budget",
    "BudgetExceededError",
    "Evaluator",
    "evaluate",
    "ExpressionBackend",
    "ExpressionEngine",
    "NumExprBackend",
    "EXPRESSION_BACKENDS",
]
