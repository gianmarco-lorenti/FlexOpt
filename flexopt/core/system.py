"""System domain model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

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
        if not self.name:
            raise ValueError("System name cannot be empty.")
        if not isinstance(self.inputs, tuple):
            raise TypeError("`inputs` must be a tuple of Symbol objects.")
        for item in self.inputs:
            if not isinstance(item, Symbol):
                raise TypeError("`inputs` must contain Symbol objects.")

        if not isinstance(self.outputs, tuple):
            raise TypeError("`outputs` must be a tuple of Symbol objects.")
        for item in self.outputs:
            if not isinstance(item, Symbol):
                raise TypeError("`outputs` must contain Symbol objects.")

        if not callable(self.system_fn):
            raise TypeError("`system_fn` must be callable.")
        if not self.inputs:
            raise ValueError("System must define at least one input.")
        if len({item.name for item in self.inputs}) != len(self.inputs):
            raise ValueError("`inputs` items must have unique names.")
        if len({item.name for item in self.outputs}) != len(self.outputs):
            raise ValueError("`outputs` items must have unique names.")

        # Keep input and output names globally unique across the system
        input_names = tuple(item.name for item in self.inputs)
        output_names = tuple(item.name for item in self.outputs)
        all_names = input_names + output_names
        if len(all_names) != len(set(all_names)):
            raise ValueError("System inputs and outputs must have unique names.")
