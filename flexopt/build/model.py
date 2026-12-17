"""Construction helpers for models."""
from collections.abc import Iterable
from flexopt.core.solver import Solver
from flexopt.core.model import Model


def build_model(*, name: str, solvers: Iterable[Solver]) -> Model:
    """Build a model from one or more solvers in declaration order.

    Parameters
    ----------
    name:
        Model identifier.
    solvers:
        Ordered iterable of Solver instances. A single solver is supplied as
        a one-element iterable, for example ``solvers=[solver]``.

    Returns
    -------
    Model
        Validated model containing the supplied solvers.

    """
    return Model(name=name, solvers=tuple(solvers))
