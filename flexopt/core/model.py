"""Model interface and its independent numerical solvers."""
from __future__ import annotations

from dataclasses import dataclass, field

from flexopt.core._validation import validate_collection, validate_name, validate_unique_names
from flexopt.core.quantities import Symbol
from flexopt.core.solver import Solver


@dataclass(frozen=True)
class Model:
    """Describe a model composed of independent numerical solvers.

    Parameters
    ----------
    name:
        Model identifier.
    solvers:
        Ordered tuple of solvers implementing the model. Each solver reads
        its own inputs and computes all its declared outputs in one call.

    Attributes
    ----------
    inputs:
        Union of solver inputs, without duplicates, in order of first
        appearance in ``solvers``.
    outputs:
        Combined solver outputs in solver declaration order. Output names
        must be unique across all solvers and disjoint from model inputs.

    Methods
    -------
    solver_for_output(name):
        Return the solver producing the named output using a precomputed
        dictionary. Raise ValueError if the output name is not declared.

    Returns
    -------
    None
    """

    name: str
    solvers: tuple[Solver, ...]
    inputs: tuple[Symbol, ...] = field(init=False, compare=False)
    outputs: tuple[Symbol, ...] = field(init=False, compare=False)
    _solver_for_output: dict[str, Solver] = field(
        init=False, repr=False, compare=False)

    def solver_for_output(self, name: str) -> Solver:
        """Return an output's producing solver using the precomputed lookup.

        Raises
        ------
        ValueError
            If the output name is not declared by this model.
        """
        if name not in self._solver_for_output:
            raise ValueError(f"Output '{name}' is not declared by this model.")
        return self._solver_for_output[name]

    @property
    def n_inputs(self) -> int:
        """Number of distinct model inputs."""
        return len(self.inputs)

    @property
    def n_outputs(self) -> int:
        """Number of declared model outputs."""
        return len(self.outputs)

    def __post_init__(self) -> None:
        """Validate the solver interfaces and index output producers."""
        # Validate constructor arguments before deriving the model interface.
        validate_name(self.name)
        validate_collection(self.solvers, item_type=Solver)
        validate_unique_names(self.solvers)
        inputs_by_name = {}
        outputs = []
        producers = {}
        for solver in self.solvers:
            # Shared inputs appear once, preserving their first declared order.
            for symbol in solver.inputs:
                inputs_by_name.setdefault(symbol.name, symbol)
            for output in solver.outputs:
                # Every output must have exactly one producing solver.
                if output.name in producers:
                    previous = producers[output.name]
                    raise ValueError(
                        f"Output '{output.name}' is produced by both "
                        f"solver '{previous.name}' and solver '{solver.name}'."
                    )
                producers[output.name] = solver
                outputs.append(output)
        inputs = tuple(inputs_by_name.values())
        outputs = tuple(outputs)
        # Also reject names shared by model inputs and outputs.
        validate_unique_names(inputs + outputs)
        if not inputs:
            raise ValueError("Model must define at least one input.")
        # Frozen dataclasses allow derived fields to be set this way at creation.
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        # Keep the lookup private; callers access it through solver_for_output().
        object.__setattr__(self, "_solver_for_output", producers)
