"""Helpers for runtime xarray-based arrays."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import xarray as xr


def _item_name(item: Any, *, label: str) -> str:
    if not hasattr(item, "name"):
        raise TypeError(f"Each `{label}` item must define a `name` attribute.")
    name = getattr(item, "name")
    if not isinstance(name, str):
        raise TypeError(f"Each `{label}` item must define a string `name`.")
    if not name:
        raise ValueError(f"Each `{label}` item must define a non-empty `name`.")
    return name


def _item_names(items: Sequence[Any], *, label: str) -> tuple[str, ...]:
    if not isinstance(items, tuple):
        raise TypeError(f"`{label}` must be a tuple.")
    return tuple(_item_name(item, label=label) for item in items)


def _validate_string_labels(labels: Sequence[Any], *, label: str) -> tuple[str, ...]:
    if not isinstance(labels, tuple):
        labels = tuple(labels)
    validated = []
    for item in labels:
        if not isinstance(item, str):
            raise TypeError(f"`{label}` labels must be strings.")
        if not item:
            raise ValueError(f"`{label}` labels must be non-empty strings.")
        validated.append(item)
    if len(validated) != len(set(validated)):
        raise ValueError(f"`{label}` labels must be unique.")
    return tuple(validated)


def _validate_labels(labels: Sequence[Any], *, label: str) -> tuple[Any, ...]:
    if not isinstance(labels, tuple):
        labels = tuple(labels)
    if len(labels) != len(set(labels)):
        raise ValueError(f"`{label}` labels must be unique.")
    return labels


def build_dataarray(
    values: np.ndarray | Sequence[Sequence[Any]] | Sequence[Any],
    *,
    items: Sequence[Any],
    item_dim: str,
    candidate_labels: Sequence[Any] | None = None,
    candidate_dim: str = "candidate",
    name: str | None = None,
) -> xr.DataArray:
    """Build a 2D DataArray from numpy-like values and named items."""
    item_names = _item_names(items, label=item_dim)
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"`{item_dim}` values must be a 1D or 2D array.")
    if array.shape[1] != len(item_names):
        raise ValueError(
            f"The number of `{item_dim}` labels must match the number of columns."
        )

    if candidate_labels is None:
        candidate_labels = tuple(range(array.shape[0]))
    else:
        candidate_labels = _validate_labels(
            candidate_labels,
            label=f"{candidate_dim}",
        )
        if len(candidate_labels) != array.shape[0]:
            raise ValueError(
                f"The number of `{candidate_dim}` labels must match the number of rows."
            )

    return xr.DataArray(
        array,
        dims=(candidate_dim, item_dim),
        coords={
            candidate_dim: list(candidate_labels),
            item_dim: list(item_names),
        },
        name=name,
    )


def ensure_dataarray(
    data: xr.DataArray,
    *,
    item_dim: str,
    candidate_dim: str = "candidate",
    label: str = "data",
) -> xr.DataArray:
    """Validate a FlexOpt 2D DataArray and normalize its dimension order."""
    if not isinstance(data, xr.DataArray):
        raise TypeError(f"`{label}` must be an xarray.DataArray instance.")
    if data.ndim != 2:
        raise ValueError(f"`{label}` must be a 2D DataArray.")
    if candidate_dim not in data.dims:
        raise ValueError(f"`{label}` must define the `{candidate_dim}` dimension.")
    if item_dim not in data.dims:
        raise ValueError(f"`{label}` must define the `{item_dim}` dimension.")
    if set(data.dims) != {candidate_dim, item_dim}:
        raise ValueError(
            f"`{label}` must use only the `{candidate_dim}` and `{item_dim}` dimensions."
        )

    array = data.transpose(candidate_dim, item_dim)
    _validate_labels(
        tuple(array.coords[candidate_dim].values),
        label=f"{label} {candidate_dim}",
    )
    _validate_string_labels(
        tuple(array.coords[item_dim].values),
        label=f"{label} {item_dim}",
    )
    return array


def dataarray_to_numpy2d(
    data: xr.DataArray,
    *,
    item_dim: str,
    candidate_dim: str = "candidate",
    label: str = "data",
) -> np.ndarray:
    """Convert a FlexOpt DataArray into a 2D numpy array."""
    return np.asarray(
        ensure_dataarray(
            data,
            item_dim=item_dim,
            candidate_dim=candidate_dim,
            label=label,
        ).values,
        dtype=float,
    )


def dataarray_item_names(
    data: xr.DataArray,
    *,
    item_dim: str,
    candidate_dim: str = "candidate",
    label: str = "data",
) -> tuple[str, ...]:
    """Return the coordinate labels for the item dimension."""
    array = ensure_dataarray(
        data,
        item_dim=item_dim,
        candidate_dim=candidate_dim,
        label=label,
    )
    return tuple(str(name) for name in array.coords[item_dim].values)


def dataarray_to_local_dict(
    data: xr.DataArray,
    *,
    item_dim: str,
    candidate_dim: str = "candidate",
    label: str = "data",
) -> dict[str, np.ndarray]:
    """Build a local_dict suitable for expression evaluation."""
    array = ensure_dataarray(
        data,
        item_dim=item_dim,
        candidate_dim=candidate_dim,
        label=label,
    )
    return {
        name: np.asarray(array.sel({item_dim: name}).values, dtype=float).ravel()
        for name in dataarray_item_names(array, item_dim=item_dim)
    }


def dataarray_row_to_dict(
    data: xr.DataArray,
    *,
    item_dim: str,
    candidate_index: int = 0,
    candidate_dim: str = "candidate",
    label: str = "data",
) -> dict[str, float]:
    """Return one candidate row as a name-to-float mapping."""
    array = ensure_dataarray(
        data,
        item_dim=item_dim,
        candidate_dim=candidate_dim,
        label=label,
    )
    row = array.isel({candidate_dim: candidate_index})
    return {
        name: float(value)
        for name, value in zip(
            dataarray_item_names(array, item_dim=item_dim),
            np.asarray(row.values, dtype=float).ravel(),
            strict=True,
        )
    }
