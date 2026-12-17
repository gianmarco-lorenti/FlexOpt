"""Construction helpers for individual solvers."""
from flexopt.build.quantities import build_symbol
from flexopt.core.solver import Solver


def build_solver(*, name: str, inputs, outputs, solver_fn) -> Solver:
    """Build a solver from ordered symbol names or Symbol instances."""
    for label, items in (("inputs", inputs), ("outputs", outputs)):
        if isinstance(items, (str, bytes)) or not hasattr(items, "__iter__"):
            raise TypeError(f"`{label}` must be an ordered sequence of symbols or names.")
    return Solver(
        name=name,
        inputs=tuple(build_symbol(item) for item in inputs),
        outputs=tuple(build_symbol(item) for item in outputs),
        solver_fn=solver_fn,
    )
