"""Independently executable numerical models."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from flexopt.core._validation import validate_collection, validate_name, validate_unique_names
from flexopt.core.quantities import Symbol


@dataclass(frozen=True)
class Solver:
    """Describe an independently executable black-box model and its interface.

    Parameters
    ----------
    name:
        Solver identifier, unique within the enclosing model.
    inputs:
        Ordered tuple of input symbols required by this solver. The enclosing
        model derives its inputs from the union of all solver inputs.
    outputs:
        Ordered tuple of output symbols computed together by one solver call.
        At least one output is required; input and output names must be unique
        and disjoint. Other solvers in the model cannot produce these outputs.
    solver_fn:
        Callable implementing the numerical evaluation. It receives a 2D
        array ordered like ``inputs``, with shape ``(n_points, n_inputs)``,
        and returns a 2D array ordered like ``outputs``, with shape
        ``(n_points, n_outputs)``. Every call computes all declared outputs.

    Returns
    -------
    None
        This dataclass stores the validated solver definition. Array shapes
        are checked by the evaluator when the callable is executed.
    """

    name: str
    inputs: tuple[Symbol, ...]
    outputs: tuple[Symbol, ...]
    solver_fn: Callable

    @property
    def n_inputs(self) -> int:
        """Number of declared solver inputs."""
        return len(self.inputs)

    @property
    def n_outputs(self) -> int:
        """Number of declared solver outputs."""
        return len(self.outputs)

    def __post_init__(self) -> None:
        """Validate input/output symbols and the numerical callable."""
        validate_name(self.name)
        validate_collection(self.inputs, item_type=Symbol)
        validate_collection(self.outputs, item_type=Symbol)
        validate_unique_names(self.inputs + self.outputs)
        if not self.outputs:
            raise ValueError("Solver must define at least one output.")
        if not callable(self.solver_fn):
            raise TypeError("`solver_fn` must be callable.")
