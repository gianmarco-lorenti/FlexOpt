"""Check pymoo evaluation accounting against actual solver execution.

Run from the repository root:
    python -m flexopt.benchmarks.pymoo_cache

This uses the real pymoo Evaluator and Population, without an optimizer, so
every combination receives the same controlled sequence of requests. First
evaluate a population, request the same objects again, then create fresh
Individual objects with a mixture of previously seen and new X. No optimizer's
duplicate elimination or termination policy interferes with the experiment.
"""
from itertools import product
import json
from pathlib import Path

import numpy as np

from flexopt import Archive, Log
from flexopt.build import build_problem
from flexopt.integrations.pymoo import PymooProblem
from pymoo.core.evaluator import Evaluator
from pymoo.core.population import Population


# Edit these settings; all four flag combinations use the same inputs.
SETTINGS = {
    "n_points": 8,
    "n_variables": 3,
    "n_new_points": 4,
    "repeat_same_population": 1,
    "seed": 1,
}
OUTPUT = Path(__file__).resolve().parent / "results/pymoo_cache.json"


class CountingProblem(PymooProblem):
    """Count batches and rows actually forwarded by pymoo to the adapter."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.points = 0

    def _evaluate(self, X, out, *args, **kwargs):
        self.calls += 1
        self.points += len(X)
        super()._evaluate(X, out, *args, **kwargs)


def run_case(settings, *, skip_already_evaluated, use_cache):
    """Run one combination with a fresh problem, archive, evaluator and RNG."""
    n, d = settings["n_points"], settings["n_variables"]
    n_new = settings["n_new_points"]
    if n < 1 or d < 1 or not 0 < n_new <= n or settings["repeat_same_population"] < 1:
        raise ValueError("Use positive points, variables and repeats, and 0 < n_new_points <= n_points.")
    names = [f"x{i}" for i in range(d)]
    core = build_problem(
        variables={name: [-2, 2] for name in names},
        objectives={"sphere": "+".join(f"{name}**2" for name in names)},
        ineq_constraints={"sum_limit": "+".join(names) + "-0.5"},
    )
    archive, log = Archive(core), Log()
    problem = CountingProblem(core, archive=archive, use_cache=use_cache, log=log)
    evaluator = Evaluator(skip_already_evaluated=skip_already_evaluated)
    rng = np.random.default_rng(settings["seed"])
    X = rng.uniform(-1, 1, size=(n, d))
    original = Population.new(X=X.copy())
    mixed_X = np.vstack((X[:n-n_new], rng.uniform(-1, 1, size=(n_new, d))))
    requests = [("initial", original)]
    requests.extend((f"same_objects_{i+1}", original)
                    for i in range(settings["repeat_same_population"]))
    requests.append(("fresh_objects_mixed_X", Population.new(X=mixed_X)))

    steps = []
    for name, pop in requests:
        previous_eval, previous_calls, previous_points = evaluator.n_eval, problem.calls, problem.points
        previous_solver = log.stats()
        evaluator.eval(problem, pop)
        expected_F = np.sum(pop.get("X")**2, axis=1, keepdims=True)
        expected_G = np.sum(pop.get("X"), axis=1, keepdims=True) - 0.5
        np.testing.assert_allclose(pop.get("F"), expected_F, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(pop.get("G"), expected_G, rtol=1e-14, atol=1e-14)
        stats = log.stats()
        solver_delta = {
            solver: {metric: values[metric] - previous_solver.get(solver, {}).get(metric, 0)
                     for metric in ("calls", "points")}
            for solver, values in stats.items()
        }
        steps.append({
            "step": name, "X": pop.get("X").tolist(),
            "F": pop.get("F").tolist(), "G": pop.get("G").tolist(),
            "evaluated": [sorted(ind.evaluated) for ind in pop],
            "pymoo_n_eval": evaluator.n_eval,
            "pymoo_evaluated_points": evaluator.n_eval - previous_eval,
            "problem_calls": problem.calls - previous_calls,
            "problem_points": problem.points - previous_points,
            "solver_counts": solver_delta, "archive_candidates": len(archive),
        })
    stats = log.stats()
    return {
        "skip_already_evaluated": skip_already_evaluated, "use_cache": use_cache,
        "eval_requests": len(requests), "problem_calls": problem.calls,
        "problem_points": problem.points, "pymoo_n_eval": evaluator.n_eval,
        "solver_calls": sum(item["calls"] for item in stats.values()),
        "solver_points": sum(item["points"] for item in stats.values()),
        "archive_candidates": len(archive), "solver_stats": stats,
        "solver_log": log.records, "steps": steps,
    }


def benchmark(settings):
    """Assert that cache changes solver work, never pymoo requests or results."""
    cases = [run_case(settings, skip_already_evaluated=skip, use_cache=cache)
             for skip, cache in product((False, True), repeat=2)]
    for skip in (False, True):
        without, cached = [case for case in cases if case["skip_already_evaluated"] == skip]
        for key in ("eval_requests", "problem_calls", "problem_points", "pymoo_n_eval"):
            assert without[key] == cached[key], f"Cache changed pymoo's {key}"
        for left, right in zip(without["steps"], cached["steps"]):
            for key in ("X", "F", "G", "evaluated", "pymoo_n_eval", "pymoo_evaluated_points",
                        "problem_calls", "problem_points"):
                assert left[key] == right[key], f"Cache changed {key} at {left['step']}"
        assert cached["solver_points"] <= without["solver_points"], "Cache increased solver work"
        assert cached["archive_candidates"] <= without["archive_candidates"]
    # pymoo skips the already evaluated objects; fresh objects still reach the adapter.
    for case in cases:
        expected_points = settings["n_points"] * (
            2 if case["skip_already_evaluated"] else 2 + settings["repeat_same_population"])
        assert case["pymoo_n_eval"] == expected_points
        expected_solver_points = (settings["n_points"] + settings["n_new_points"]
                                  if case["use_cache"] else expected_points)
        assert case["solver_points"] == expected_solver_points
    return cases


def main():
    cases = benchmark(SETTINGS)
    print("pymoo skip_already_evaluated x FlexOpt use_cache")
    print(f"Settings: {SETTINGS}")
    print(f"{'Skip':>6} {'Cache':>6} {'Eval req':>9} {'Problem calls':>14} {'n_eval':>8} "
          f"{'Solver calls':>13} {'Solver points':>14} {'Archived':>10}")
    for case in cases:
        print(f"{str(case['skip_already_evaluated']):>6} {str(case['use_cache']):>6} "
              f"{case['eval_requests']:>9} {case['problem_calls']:>14} {case['pymoo_n_eval']:>8} "
              f"{case['solver_calls']:>13} {case['solver_points']:>14} {case['archive_candidates']:>10}")
        print("       Per step: pymoo evaluated points / actual solver points")
        for step in case["steps"]:
            points = sum(item["points"] for item in step["solver_counts"].values())
            print(f"       {step['step']:<25} {step['pymoo_evaluated_points']:>4} / {points}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"settings": SETTINGS, "cases": cases}, indent=2) + "\n")
    print("PASS: cache preserves pymoo accounting, returned values and evaluated flags.")
    print(f"Full results, per-step X/F/G and solver logs: {OUTPUT}")


if __name__ == "__main__":
    main()
