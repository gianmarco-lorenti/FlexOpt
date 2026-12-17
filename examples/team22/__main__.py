"""Optimize TEAM 22 with NSGA-II under a budget of pybisol evaluations.

Run from the repository root (pybisol must be installed):

    python -m examples.team22

Settings are at the top of the file.
"""
from pathlib import Path

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

from flexopt import Archive, Budget, BudgetExceededError, Log, load_problem
from flexopt.integrations import build

CONFIG = Path(__file__).with_name("problem.yaml")
BUDGET = 200       # pybisol evaluations; volume and geometry are free
POP_SIZE = 20
SEED = 1

problem = load_problem(CONFIG)
archive, log, budget = Archive(problem), Log(), Budget({"pybisol": BUDGET})
pymoo_problem = build(problem, "pymoo", archive=archive, log=log, budget=budget)

try:
    minimize(pymoo_problem, NSGA2(pop_size=POP_SIZE), ("n_evals", BUDGET), seed=SEED)
except BudgetExceededError as exc:
    # The termination above matches the budget, so this is only a safety net.
    print(f"Stopped by the budget: {exc}")

# Read the results from the archive. The pymoo adapter archives candidates
# before evaluating them, so a batch refused by the budget leaves unevaluated
# entries: keep only the evaluated ones.
evaluated = [c for c in archive if c.evaluated["objectives"]]
F = np.array([[c.objectives[o.name] for o in problem.objectives] for c in evaluated])
G = np.array([[c.ineq_constraints[g.name] for g in problem.ineq_constraints] for c in evaluated])
feasible = (G <= 0).all(axis=1)
front = [
    i for i in np.flatnonzero(feasible)
    if not any((F[j] <= F[i]).all() and (F[j] < F[i]).any() for j in np.flatnonzero(feasible))
]

print(f"pybisol points used: {budget.used['pybisol']} / {BUDGET}")
print(f"Solver calls: {log.stats(metrics=['calls', 'points'])}")
print(f"Archived points: {len(evaluated)}, feasible: {feasible.sum()}, on the front: {len(front)}")
for i in sorted(front, key=lambda i: F[i, 0]):
    print("  " + ", ".join(f"{o.name}={F[i, k]:.4g}" for k, o in enumerate(problem.objectives)))
