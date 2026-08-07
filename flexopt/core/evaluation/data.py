"""Runtime containers for candidate and evaluated batches."""

from __future__ import annotations

from dataclasses import dataclass

import xarray as xr

from flexopt.core._validation import (
    validate_name,
    validate_unique_values,
)
from flexopt.core.evaluation import (
    CANDIDATE_DIM,
    EQUALITY_DIM,
    INEQUALITY_DIM,
    INPUT_DIM,
    OBJECTIVE_DIM,
    OUTPUT_DIM,
    VARIABLE_DIM,
)
from flexopt.core.evaluation.arrays import (
    ensure_dataarray,
)


def _validate_string_labels(labels: object, *, label: str) -> tuple[str, ...]:
    labels = tuple(labels)
    validated = tuple(validate_name(item) for item in labels)
    return validate_unique_values(validated, label=label)


@dataclass(frozen=True)
class Candidates:
    """Store candidate decision points."""

    variables: xr.DataArray

    @property
    def n_points(self) -> int:
        """Number of candidate points stored in the batch."""
        return int(self.variables.sizes[CANDIDATE_DIM])

    def __post_init__(self) -> None:
        variables = ensure_dataarray(
            self.variables,
            row_dim=CANDIDATE_DIM,
            col_dim=VARIABLE_DIM,
            label="variables",
        )
        validate_unique_values(tuple(variables.coords[CANDIDATE_DIM].values), label=CANDIDATE_DIM)
        _validate_string_labels(variables.coords[VARIABLE_DIM].values, label=VARIABLE_DIM)
        object.__setattr__(self, "variables", variables)


@dataclass(frozen=True)
class Evaluations(Candidates):
    """Store candidates enriched with inputs, outputs, and evaluation values."""

    inputs: xr.DataArray
    outputs: xr.DataArray
    objectives: xr.DataArray
    ineq_constraints: xr.DataArray | None = None
    eq_constraints: xr.DataArray | None = None

    def __post_init__(self) -> None:
        super().__post_init__()

        candidate_labels = tuple(self.variables.coords[CANDIDATE_DIM].values)
        for attribute, item_dim in (
            ("inputs", INPUT_DIM),
            ("outputs", OUTPUT_DIM),
            ("objectives", OBJECTIVE_DIM),
            ("ineq_constraints", INEQUALITY_DIM),
            ("eq_constraints", EQUALITY_DIM),
        ):
            value = getattr(self, attribute)
            if value is None:
                if attribute in {"inputs", "outputs", "objectives"}:
                    raise TypeError(f"`{attribute}` must be a DataArray instance.")
                continue

            array = ensure_dataarray(
                value,
                row_dim=CANDIDATE_DIM,
                col_dim=item_dim,
                label=attribute,
            )
            validate_unique_values(tuple(array.coords[CANDIDATE_DIM].values), label=CANDIDATE_DIM)
            _validate_string_labels(array.coords[item_dim].values, label=item_dim)
            if array.sizes[CANDIDATE_DIM] != self.n_points:
                raise ValueError(
                    f"`{attribute}` must have the same number of points as `variables`."
                )
            if tuple(array.coords[CANDIDATE_DIM].values) != candidate_labels:
                raise ValueError(
                    f"`{attribute}` must share the same `{CANDIDATE_DIM}` labels as `variables`."
                )
            object.__setattr__(self, attribute, array)
