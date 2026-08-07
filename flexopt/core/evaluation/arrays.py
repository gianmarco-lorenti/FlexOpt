"""Helpers for runtime xarray-based arrays."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import xarray as xr

from flexopt.core._validation import validate_unique_values


def _normalize_labels(labels: Sequence[Any], *, label: str) -> tuple[Any, ...]:
    if not isinstance(labels, tuple):
        labels = tuple(labels)
    return validate_unique_values(labels, label=label)


def build_dataarray(
    values: np.ndarray | Sequence[Sequence[Any]] | Sequence[Any],
    *,
    col_labels: Sequence[Any],
    col_dim: str,
    row_labels: Sequence[Any] | None = None,
    row_dim: str = "row",
    name: str | None = None,
) -> xr.DataArray:
    """Build a 2D DataArray from numpy-like values and labels."""
    col_labels = _normalize_labels(col_labels, label=col_dim)
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"`values` must be a 1D or 2D array.")
    if array.shape[1] != len(col_labels):
        raise ValueError(
            f"The number of `{col_dim}` labels must match the number of columns."
        )

    if row_labels is None:
        row_labels = tuple(range(array.shape[0]))
    else:
        row_labels = _normalize_labels(row_labels, label=row_dim)
        if len(row_labels) != array.shape[0]:
            raise ValueError(
                f"The number of `{row_dim}` labels must match the number of rows."
            )

    return xr.DataArray(
        array,
        dims=(row_dim, col_dim),
        coords={
            row_dim: list(row_labels),
            col_dim: list(col_labels),
        },
        name=name,
    )


def ensure_dataarray(
    data: xr.DataArray,
    *,
    row_dim: str,
    col_dim: str,
    label: str = "data",
) -> xr.DataArray:
    """Validate a 2D DataArray and normalize its dimension order."""
    if not isinstance(data, xr.DataArray):
        raise TypeError(f"`{label}` must be an xarray.DataArray instance.")
    if data.ndim != 2:
        raise ValueError(f"`{label}` must be a 2D DataArray.")
    if row_dim not in data.dims:
        raise ValueError(f"`{label}` must define the `{row_dim}` dimension.")
    if col_dim not in data.dims:
        raise ValueError(f"`{label}` must define the `{col_dim}` dimension.")
    if set(data.dims) != {row_dim, col_dim}:
        raise ValueError(
            f"`{label}` must use only the `{row_dim}` and `{col_dim}` dimensions."
        )

    array = data.transpose(row_dim, col_dim)
    _normalize_labels(tuple(array.coords[row_dim].values), label=row_dim)
    _normalize_labels(tuple(array.coords[col_dim].values), label=col_dim)
    return array


def dataarray_to_numpy2d(
    data: xr.DataArray,
    *,
    row_dim: str,
    col_dim: str,
    label: str = "data",
) -> np.ndarray:
    """Convert a 2D DataArray into a 2D numpy array."""
    return np.asarray(
        ensure_dataarray(
            data,
            row_dim=row_dim,
            col_dim=col_dim,
            label=label,
        ).values,
        dtype=float,
    )


def dataarray_labels(
    data: xr.DataArray,
    *,
    dim: str,
    other_dim: str,
    label: str = "data",
) -> tuple[Any, ...]:
    """Return the coordinate labels for one DataArray dimension."""
    array = ensure_dataarray(
        data,
        row_dim=other_dim,
        col_dim=dim,
        label=label,
    )
    return tuple(array.coords[dim].values)


def dataarray_to_local_dict(
    data: xr.DataArray,
    *,
    row_dim: str,
    col_dim: str,
    label: str = "data",
) -> dict[Any, np.ndarray]:
    """Build a local_dict suitable for expression evaluation."""
    array = ensure_dataarray(
        data,
        row_dim=row_dim,
        col_dim=col_dim,
        label=label,
    )
    return {
        name: np.asarray(array.sel({col_dim: name}).values, dtype=float).ravel()
        for name in dataarray_labels(array, dim=col_dim, other_dim=row_dim)
    }


def dataarray_row_to_dict(
    data: xr.DataArray,
    *,
    row_dim: str,
    col_dim: str,
    row_index: int = 0,
    label: str = "data",
) -> dict[Any, float]:
    """Return one row as a label-to-float mapping."""
    array = ensure_dataarray(
        data,
        row_dim=row_dim,
        col_dim=col_dim,
        label=label,
    )
    row = array.isel({row_dim: row_index})
    return {
        name: float(value)
        for name, value in zip(
            dataarray_labels(array, dim=col_dim, other_dim=row_dim),
            np.asarray(row.values, dtype=float).ravel(),
            strict=True,
        )
    }
