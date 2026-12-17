"""Analytical TEAM 22 quantities, declared as solvers next to pybisol.

Each function receives a 2D array ordered like the solver inputs in
problem.yaml and returns a 2D array with one column per declared output.
"""

import numpy as np


def volume(X):
    """Return the total coil volume as (n, 1); inputs: r1, r2, h1, h2, d1, d2."""
    r1, r2, h1, h2, d1, d2 = np.asarray(X, dtype=float).T
    return (4.0 * np.pi * (r1*h1*d1 + r2*h2*d2))[:, None]


def geometry(X):
    """Return the radial overlap of the coils as (n, 1); inputs: r1, r2, d1, d2."""
    r1, r2, d1, d2 = np.asarray(X, dtype=float).T
    return ((r1 + 0.5*d1) - (r2 - 0.5*d2))[:, None]
