"""TEAM 22 helpers for checking FlexOpt results."""

from __future__ import annotations

import numpy as np

from flexopt import Evaluator, NamedArray, Solutions


def _as_2d_array(x: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("Expected a 1D or 2D array-like input.")
    return arr


def eval_geometry(x_full: np.ndarray) -> np.ndarray:
    """
    Geometry feasibility constraint:
    r1 + d1/2 - (r2 - d2/2) <= 0
    """
    x_full = _as_2d_array(x_full)
    r1 = x_full[:, 0]
    r2 = x_full[:, 1]
    d1 = x_full[:, 4]
    d2 = x_full[:, 5]
    return (r1 + 0.5 * d1) - (r2 - 0.5 * d2)


def eval_g_quench(x_full: np.ndarray, b_max1, b_max2) -> np.ndarray:
    """
    Quench constraint using the TEAM 22 critical curve and the maximum Bmax.
    """
    x_full = _as_2d_array(x_full)
    b_max1 = np.asarray(b_max1, dtype=float).reshape(-1)
    b_max2 = np.asarray(b_max2, dtype=float).reshape(-1)

    j1 = x_full[:, 6] / 1e6
    j2 = x_full[:, 7] / 1e6
    b_lim1 = (54.0 - np.abs(j1)) / 6.4
    b_lim2 = (54.0 - np.abs(j2)) / 6.4
    return np.maximum(b_max1 - b_lim1, b_max2 - b_lim2)


def eval_volume(x_full: np.ndarray, *, pi: float) -> np.ndarray:
    """
    Analytical coil volume used by FlexOpt.
    """
    x_full = _as_2d_array(x_full)
    r1 = x_full[:, 0]
    r2 = x_full[:, 1]
    h1 = x_full[:, 2]
    h2 = x_full[:, 3]
    d1 = x_full[:, 4]
    d2 = x_full[:, 5]
    return 4.0 * pi * (r1 * h1 * d1 + r2 * h2 * d2)


def eval_energy_window(e_tot, *, e_ref: float, delta_e_max: float) -> np.ndarray:
    """
    Stored-energy window constraint:
    abs(e_tot - e_ref) / e_ref - delta_e_max <= 0
    """
    e_tot = np.asarray(e_tot, dtype=float)
    return np.abs(e_tot - e_ref) / e_ref - delta_e_max


def eval_fg(problem, x):
    """
    Evaluate TEAM 22 objectives and constraints for a pymoo solution array.

    Parameters
    ----------
    problem:
        FlexOpt problem or pymoo wrapper returned by build(..., "pymoo").
    x:
        Array of shape (n_points, n_active_variables) from NSGA2.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        F and G arrays computed with the explicit helper formulas.
    """
    core_problem = getattr(problem, "problem", problem)
    variables = NamedArray(columns=core_problem.variables, values=_as_2d_array(x))
    evaluated = Evaluator(core_problem).evaluate(Solutions(variables=variables))
    x_full = evaluated.inputs.values
    outputs = evaluated.outputs

    constants = core_problem.constants.lookup_by("name")
    e_ref = constants["e_ref"].value
    delta_e_max = constants["delta_e_max"].value
    pi = constants["pi"].value

    output_names = outputs.columns.values_by("name")

    objective_names = core_problem.objectives.values_by("name")
    constraint_names = core_problem.ineq_constraints.values_by("name")

    objective_columns = []
    for name in objective_names:
        if name in output_names:
            objective_columns.append(outputs.sel_cols(name, attribute="name").values.ravel())
        elif "volume" in name:
            objective_columns.append(eval_volume(x_full, pi=pi))
        else:
            raise KeyError(f"Unsupported TEAM 22 objective '{name}'.")

    constraint_columns = []
    for name in constraint_names:
        if "quench" in name:
            b_max1 = outputs.sel_cols("b_max1", attribute="name").values.ravel()
            b_max2 = outputs.sel_cols("b_max2", attribute="name").values.ravel()
            constraint_columns.append(eval_g_quench(x_full, b_max1, b_max2))
        elif "energy" in name:
            e_tot = outputs.sel_cols("e_tot", attribute="name").values.ravel()
            constraint_columns.append(
                eval_energy_window(e_tot, e_ref=e_ref, delta_e_max=delta_e_max)
            )
        elif "overlap" in name or "geometry" in name:
            constraint_columns.append(eval_geometry(x_full))
        else:
            raise KeyError(f"Unsupported TEAM 22 constraint '{name}'.")

    return np.column_stack(objective_columns), np.column_stack(constraint_columns)
