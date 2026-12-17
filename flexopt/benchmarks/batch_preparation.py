"""Compare pre-refactor xarray batches with individual Candidate objects.

Run from the repository root:
    python -m flexopt.benchmarks.batch_preparation

Only container creation and preparing the solver input matrix are timed.
Problem construction, random input generation, target scheduling, solver calls,
output storage and expression evaluation are excluded. The xarray path below
reproduces the checks/conversions used immediately before the Candidate refactor.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import random
import statistics
import sys
import timeit

import numpy as np
import xarray as xr

from flexopt import Candidate, Evaluator
from flexopt.build import build_problem, build_solver, build_model
from flexopt.core._validation import validate_name, validate_unique_values
from flexopt.core.evaluation.arrays import (
    build_dataarray, dataarray_to_numpy2d, ensure_dataarray,
)


@dataclass(frozen=True)
class PreviousCandidates:
    """Previous Candidates construction and validation, retained for timing."""

    variables: xr.DataArray

    def __post_init__(self):
        variables = ensure_dataarray(
            self.variables, row_dim="candidate", col_dim="variable", label="variables",
        )
        validate_unique_values(tuple(variables.coords["candidate"].values), label="candidate")
        labels = tuple(validate_name(name) for name in variables.coords["variable"].values)
        validate_unique_values(labels, label="variable")
        object.__setattr__(self, "variables", variables)


def create_previous(X, names):
    return PreviousCandidates(build_dataarray(
        X, col_labels=names, col_dim="variable", row_labels=tuple(range(len(X))),
        row_dim="candidate",
    ))


def prepare_previous(candidates, problem, solver):
    """Previous _ensure_variables, build_full_inputs and pre-call conversions."""
    variables = ensure_dataarray(
        candidates.variables, row_dim="candidate", col_dim="variable", label="variables",
    )
    if tuple(variables.coords["variable"].values) != tuple(q.name for q in problem.variables):
        raise ValueError("Candidate variable labels must match problem variables.")
    fixed = {item.name: item for item in problem.fixed_inputs}
    variable_names = {item.name for item in problem.variables}
    columns = []
    for name in (item.name for item in problem.inputs):
        if name in variable_names:
            columns.append(np.asarray(variables.sel(variable=name).values, dtype=float).ravel())
        else:
            columns.append(np.full(variables.sizes["candidate"], fixed[name].value, dtype=float))
    inputs = build_dataarray(
        np.column_stack(columns), col_labels=[q.name for q in problem.inputs], col_dim="input",
        row_labels=tuple(variables.coords["candidate"].values), row_dim="candidate",
    )
    inputs = ensure_dataarray(inputs, row_dim="candidate", col_dim="input", label="inputs")
    if tuple(inputs.coords["input"].values) != tuple(q.name for q in problem.inputs):
        raise ValueError("Input labels must match model inputs.")
    solver_inputs = inputs.sel(input=[q.name for q in solver.inputs])
    return dataarray_to_numpy2d(solver_inputs, row_dim="candidate", col_dim="input")


def create_current(X, names, problem):
    return [Candidate(problem, dict(zip(names, row))) for row in X]


def forbidden_solver(X):
    raise AssertionError("The benchmark must never execute a solver.")


def measure(functions, rounds, target_seconds, rng):
    """Calibrate loops, then alternate shuffled timing blocks across variants.

    timeit disables cyclic garbage collection during timing. Report median
    time per operation, plus p10/p90 across independent timing blocks.
    """
    timers = {name: timeit.Timer(fn) for name, fn in functions.items()}
    loops = {}
    for name, timer in timers.items():
        number = 1
        while True:
            elapsed = timer.timeit(number=number)
            if elapsed >= target_seconds or number >= 100_000:
                break
            number = min(100_000, number * max(2, min(10, int(target_seconds / max(elapsed, 1e-9)))))
        loops[name] = number
    samples = {name: [] for name in functions}
    for _ in range(rounds):
        order = list(functions)
        rng.shuffle(order)
        for name in order:
            samples[name].append(timers[name].timeit(number=loops[name]) / loops[name] * 1e6)
    return {
        name: {
            "median_us": statistics.median(values),
            "p10_us": float(np.percentile(values, 10)),
            "p90_us": float(np.percentile(values, 90)),
            "loops_per_round": loops[name],
        }
        for name, values in samples.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--block-ms", type=float, default=12)
    parser.add_argument("--output", type=Path, default=Path("flexopt/benchmarks/results"))
    args = parser.parse_args()
    if args.rounds < 3 or args.block_ms <= 0:
        parser.error("Use at least 3 rounds and a positive block duration.")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, detailed = [], []
    rng = np.random.default_rng(2026)
    timing_rng = random.Random(2026)
    for n in (5, 10, 20, 50, 100):
        for d in (2, 3, 4, 5, 10, 20):
            names = tuple(f"x{i}" for i in range(d))
            # Reverse solver input order to verify ordering, not just shapes.
            solver = build_solver(
                name="synthetic", inputs=names[::-1], outputs=["y"], solver_fn=forbidden_solver,
            )
            problem = build_problem(
                model=build_model(name="synthetic", solvers=[solver]),
                variables={name: [-10, 10] for name in names}, objectives={"f": "y"},
            )
            evaluator = Evaluator(problem)
            X = rng.normal(size=(n, d))
            old = create_previous(X, names)
            new = create_current(X, names, problem)
            # Both paths must deliver identical ordered matrices before timing.
            np.testing.assert_array_equal(prepare_previous(old, problem, solver), X[:, ::-1])
            np.testing.assert_array_equal(evaluator._build_solver_inputs(solver, new), X[:, ::-1])
            functions = {
                "previous_create": lambda: create_previous(X, names),
                "current_create": lambda: create_current(X, names, problem),
                "previous_prepare": lambda: prepare_previous(old, problem, solver),
                "current_prepare": lambda: evaluator._build_solver_inputs(solver, new),
                "previous_total": lambda: prepare_previous(create_previous(X, names), problem, solver),
                "current_total": lambda: evaluator._build_solver_inputs(solver, create_current(X, names, problem)),
            }
            stats = measure(functions, args.rounds, args.block_ms / 1000, timing_rng)
            row = {"individuals": n, "variables": d}
            row.update({f"{name}_us": stat["median_us"] for name, stat in stats.items()})
            row["total_speedup_previous_over_current"] = row["previous_total_us"] / row["current_total_us"]
            rows.append(row)
            detailed.append({"individuals": n, "variables": d, "timings": stats})
            print(
                f"N={n:3} D={d:2}: total old={row['previous_total_us']:8.1f} us "
                f"new={row['current_total_us']:8.1f} us "
                f"ratio={row['total_speedup_previous_over_current']:5.2f}x",
                flush=True,
            )
    with (args.output / "batch_preparation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "python": sys.version, "platform": platform.platform(),
        "processor": platform.processor(), "numpy": np.__version__, "xarray": xr.__version__,
        "rounds": args.rounds, "target_block_ms": args.block_ms,
        "units": "microseconds per complete batch operation",
        "scope": "One solver using all variables in reversed order; no fixed inputs or prior results.",
        "excluded": "Problem setup, RNG, scheduling, solver execution, outputs, expressions; memory not measured.",
        "gc": "Cyclic garbage collection disabled by timeit; ordinary allocation/refcounting included.",
        "results": detailed,
    }
    (args.output / "batch_preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Results saved in {args.output}")


if __name__ == "__main__":
    main()
