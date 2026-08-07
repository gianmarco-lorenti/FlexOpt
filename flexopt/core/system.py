"""System domain model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from flexopt.core._validation import (
    validate_collection,
    validate_name,
    validate_unique_names,
)
from flexopt.core.quantities import Symbol


@dataclass(frozen=True)
class System:
    """Describe a black-box system and its interface.

    Parameters
    ----------
    name:
        System identifier.
    inputs:
        Declared system inputs.
    outputs:
        Declared system outputs.
    system_fn:
        Callable implementing the system evaluation. It receives a 2D input
        array ordered like ``inputs`` and returns a 2D output array ordered like
        ``outputs``.

    Returns
    -------
    None
        This dataclass stores the validated system definition.
    """

    name: str
    inputs: tuple[Symbol, ...]
    outputs: tuple[Symbol, ...]
    system_fn: Callable

    @property
    def n_inputs(self) -> int:
        """Number of declared system inputs."""
        return len(self.inputs)

    @property
    def n_outputs(self) -> int:
        """Number of declared system outputs."""
        return len(self.outputs)

    def __post_init__(self) -> None:
        validate_name(self.name)
        # check symbol containers
        validate_collection(self.inputs, item_type=Symbol)
        validate_collection(self.outputs, item_type=Symbol)

        # check input and output names
        validate_unique_names(self.inputs + self.outputs)

        # check system callable
        if not callable(self.system_fn):
            raise TypeError("`system_fn` must be callable.")
        # check at least one input
        if not self.inputs:
            raise ValueError("System must define at least one input.")
