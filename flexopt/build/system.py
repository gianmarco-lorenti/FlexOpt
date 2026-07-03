"""Construction helpers for system primitives."""

from __future__ import annotations

from flexopt.build.quantities import build_symbol
from flexopt.core.system import System


def build_system(*, name: str, inputs, outputs, system_fn) -> System:
    """Build a system from ordered input and output names or symbols."""
    if isinstance(inputs, (str, bytes)) or not hasattr(inputs, "__iter__"):
        raise TypeError("`inputs` must be an ordered sequence of symbols or names.")
    if isinstance(outputs, (str, bytes)) or not hasattr(outputs, "__iter__"):
        raise TypeError("`outputs` must be an ordered sequence of symbols or names.")

    return System(
        name=name,
        inputs=tuple(build_symbol(input_name) for input_name in inputs),
        outputs=tuple(build_symbol(output_name) for output_name in outputs),
        system_fn=system_fn,
    )
