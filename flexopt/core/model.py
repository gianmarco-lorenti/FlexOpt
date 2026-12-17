"""Model interface and its independent numerical solvers."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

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
    replace_solver(name, solver):
        Return a new model where the named solver is replaced by another one
        with the same input and output names, for example a surrogate.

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

    def replace_solver(self, name: str, solver: Solver) -> Model:
        """Return a copy of this model with one solver swapped for another.

        Parameters
        ----------
        name:
            Name of the solver to replace.
        solver:
            Replacement solver. Its input and output names must match those of
            the replaced solver as sets; their order and the solver name may
            differ. It keeps the replaced solver's position in the model.

        Returns
        -------
        Model
            A new model with the same name. This model is left unchanged.

        Raises
        ------
        ValueError
            If no solver has this name or the interfaces differ.
        """
        if not isinstance(solver, Solver):
            raise TypeError("`solver` must be a Solver instance.")
        old = next((item for item in self.solvers if item.name == name), None)
        if old is None:
            raise ValueError(f"Solver '{name}' is not declared by this model.")
        # Expressions and other solvers refer to symbols by name, so matching
        # names is what keeps the rest of the model and problem valid.
        for label in ("inputs", "outputs"):
            expected = {item.name for item in getattr(old, label)}
            actual = {item.name for item in getattr(solver, label)}
            if expected != actual:
                raise ValueError(
                    f"Solver '{solver.name}' must have the same {label} as '{name}'. "
                    f"Missing: {sorted(expected - actual)}; unexpected: {sorted(actual - expected)}."
                )
        solvers = tuple(solver if item is old else item for item in self.solvers)
        return replace(self, solvers=solvers)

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
