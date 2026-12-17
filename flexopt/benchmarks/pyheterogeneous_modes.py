"""Exercise real HECFB DOE/adaptive evaluation under all eight adapter policies.

Run from the repository root:
    python -m flexopt.benchmarks.pyheterogeneous_modes

Uses only analytical solvers, independently of TEAM22 and motor applications.
HECFB, pyhet's evaluator and synchronous scheduler are executed unchanged; a
benchmark subclass only sets the evaluator's existing constructor policies.
"""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime
from itertools import product
import json
from pathlib import Path
import random
from time import perf_counter

import joblib
import numpy as np

if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack

from flexopt import Archive, Log
from flexopt.build import build_model, build_problem, build_solver
from flexopt.integrations import build
from pymoo.core.callback import Callback
from pymoo.factory import get_reference_directions
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pyheterogeneous.algorithms.he_rho_generalized_cons_first_block import HECFB
from pyheterogeneous.core.problem import HeterogeneousExpensiveProblem
from pyheterogeneous.core.scheduler import SynchronousScheduler
from pyheterogeneous.core.termination import SchedulerTimeTermination


SETTINGS = {
    "n_doe": 12,
    "pop_size": 4,
    "surrogate_generations": 2,
    "generations": 3,  # Initial DOE plus two real adaptive updates.
    "seed": 1,
    "pyhet_cache": False,  # Isolate FlexOpt reuse; pyhet's cache is independent.
}
OUTPUT = Path(__file__).resolve().parent / "results/pyheterogeneous_modes"


def shared_solver(X):
    """One physical call supplies an objective and a constraint."""
    return np.column_stack((np.sum(X**2, axis=1), np.sum(X, axis=1)-0.5))


def other_solver(X):
    return np.sum((X-1)**2, axis=1, keepdims=True)


def expected_values(X):
    # Check the formulas directly, without making additional solver calls.
    F = np.column_stack((np.sum(X**2, axis=1), np.sum((X-1)**2, axis=1)))
    G = np.sum(X, axis=1, keepdims=True)-0.5
    return F, G


class ObservedProblem(HeterogeneousExpensiveProblem):
    """Check each requested true value and record requests before surrogate use."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requests = []

    def evaluate(self, X, *args, **kwargs):
        out = super().evaluate(X, *args, **kwargs)
        X = np.atleast_2d(X)
        F, G = expected_values(X)
        for key, value in out.items():
            if isinstance(key, tuple):
                kind, index = key
                expected = (F if kind == "F" else G)[:, index]
                np.testing.assert_allclose(np.asarray(value).reshape(-1), expected,
                                           rtol=1e-12, atol=1e-12)
        self.requests.append({"X": X.copy(), "targets": deepcopy(kwargs.get("targets")),
                              "F": out["F"].copy(), "G": out["G"].copy()})
        return out


class ModeAlgorithm(HECFB):
    """Select the real pyhet evaluator's existing single/batch policies."""

    def __init__(self, *, population_mode, target_mode, **kwargs):
        super().__init__(**kwargs)
        self.population_mode, self.target_mode = population_mode, target_mode

    def _setup(self, problem, **kwargs):
        super()._setup(problem, **kwargs)
        self.evaluator.set_of_solutions = self.population_mode
        self.evaluator.target_values = self.target_mode


class Termination(SchedulerTimeTermination):
    def __init__(self, generations):
        super().__init__(1e6)
        self.generations = generations

    def do_continue(self, algorithm):
        return not self.force_termination and algorithm.n_gen < self.generations


def snapshot(pop):
    return {"X": pop.get("X").copy(), "F": pop.get("F").copy(), "G": pop.get("G").copy(),
            "evaluated": [sorted(ind.evaluated, key=repr) for ind in pop]}


class Trace(Callback):
    def __init__(self, log):
        super().__init__()
        self.log = log
        self.generations = []
        self.previous_requests = self.previous_records = self.previous_n_eval = 0
        self.previous_stats = {}

    def notify(self, algorithm):
        requests = algorithm.problem.requests[self.previous_requests:]
        target_requests = {"F0": 0, "F1": 0, "G0": 0}
        for item in requests:
            for kind, index in item["targets"]:
                target_requests[f"{kind}{index}"] += len(item["X"])
        totals = self.log.stats()
        stats = {name: {key: value-self.previous_stats.get(name, {}).get(key, 0)
                        for key, value in values.items()}
                 for name, values in totals.items()}
        record = {
            "generation": algorithm.n_gen,
            "phase": "DOE" if algorithm.n_gen == 1 else "adaptive",
            "population": snapshot(algorithm.pop),
            "surrogate_before": None if algorithm.surr_init_pop is None else snapshot(algorithm.surr_init_pop),
            "surrogate_after": None if algorithm.surr_pred_pop is None else snapshot(algorithm.surr_pred_pop),
            "pyhet_n_eval": algorithm.evaluator.n_eval,
            "pyhet_n_eval_delta": algorithm.evaluator.n_eval-self.previous_n_eval,
            "pyhet_budget": float(algorithm.scheduler.time()),
            "requests": deepcopy(requests), "request_calls": len(requests),
            "request_points": sum(len(item["X"]) for item in requests),
            "target_requests": target_requests,
            "solver_stats": stats,
            "solver_log": deepcopy(self.log.records[self.previous_records:]),
            "cache_stats": dict(algorithm.problem.cache_stats()),
        }
        self.generations.append(record)
        self.previous_requests = len(algorithm.problem.requests)
        self.previous_records = len(self.log.records)
        self.previous_n_eval = algorithm.evaluator.n_eval
        self.previous_stats = totals


def run_case(settings, *, use_cache, target_mode, population_mode):
    """Run a fresh real HECFB optimization for one policy combination."""
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    core = build_problem(
        model=build_model(name="analytical", solvers=[
            build_solver(name="shared", inputs=["x", "y"], outputs=["a", "b"], solver_fn=shared_solver),
            build_solver(name="other", inputs=["x", "y"], outputs=["c"], solver_fn=other_solver),
        ]), variables={"x": [-2, 2], "y": [-2, 2]},
        objectives={"sphere": "a", "shifted": "c"}, ineq_constraints={"linear": "b"},
    )
    archive, log = Archive(core), Log()
    adapter = build(core, "pyheterogeneous", archive=archive, use_cache=use_cache, log=log)
    # Separate target groups intentionally expose shared solver output reuse.
    # Group expansion would otherwise mask this through pyhet's own policy.
    problem = ObservedProblem(adapter, [[("F", 0), 1.0], [("F", 1), 0.25], [("G", 0), 1.0]],
                              cache=settings["pyhet_cache"])
    trace = Trace(log)
    algorithm = ModeAlgorithm(
        population_mode=population_mode, target_mode=target_mode,
        heterogeneous=True, use_surrogate=True,
        surv_selection="prob-independent-evaltime-alpha-time",
        sigma_factor=20, cons_sigma_level=-0.5, block_obj_cons=[], debug=False,
        scheduler=SynchronousScheduler(),
        ref_dirs=get_reference_directions("energy", 2, settings["pop_size"], seed=10),
        n_doe=settings["n_doe"], sampling=LHS(), surr_gen=settings["surrogate_generations"],
        n_infills=settings["pop_size"], pop_size=settings["pop_size"], n_offsprings=settings["pop_size"],
    )
    started = perf_counter()
    result = minimize(problem, algorithm, Termination(settings["generations"]), seed=settings["seed"],
                      callback=trace, verbose=False, copy_algorithm=False, copy_termination=False)
    if len(trace.generations) != settings["generations"]:
        raise AssertionError("The requested DOE/adaptive generations did not complete.")
    if not any(row["phase"] == "adaptive" and row["request_calls"] for row in trace.generations):
        raise AssertionError("No real adaptive requests were exercised.")
    return {
        "use_cache": use_cache, "target_mode": target_mode, "population_mode": population_mode,
        "generations": trace.generations, "solver_stats": log.stats(),
        "pyhet_n_eval": result.algorithm.evaluator.n_eval,
        "wall_time_sec": perf_counter()-started, "archive_candidates": len(archive),
    }


def check_cache_equivalence(without, cached):
    """Compare pyhet behavior at fixed batching policy, excluding solver work."""
    for left, right in zip(without["generations"], cached["generations"]):
        for key in ("pyhet_n_eval", "pyhet_budget", "request_calls", "request_points", "target_requests", "cache_stats"):
            if left[key] != right[key]:
                raise AssertionError(f"FlexOpt cache changed pyhet {key} at generation {left['generation']}")
        for phase in ("population", "surrogate_before", "surrogate_after"):
            a, b = left[phase], right[phase]
            if a is None or b is None:
                assert a is b
                continue
            for key in ("X", "F", "G"):
                np.testing.assert_array_equal(a[key], b[key])
            assert a["evaluated"] == b["evaluated"]
        for a, b in zip(left["requests"], right["requests"]):
            assert a["targets"] == b["targets"]
            for key in ("X", "F", "G"):
                np.testing.assert_array_equal(a[key], b[key])
        for name, stats in left["solver_stats"].items():
            for key in ("calls", "points"):
                assert right["solver_stats"].get(name, {}).get(key, 0) <= stats[key]


def summary_case(data):
    return {key: value for key, value in data.items() if key != "generations"} | {
        "generations": [{key: value for key, value in row.items()
                         if key not in ("population", "surrogate_before", "surrogate_after", "requests")}
                        for row in data["generations"]],
    }


def main():
    if SETTINGS["generations"] < 2 or SETTINGS["n_doe"] < 6 or SETTINGS["surrogate_generations"] < 2:
        raise ValueError("Use generations>=2, n_doe>=6, surrogate_generations>=2.")
    output = OUTPUT / f"seed_{SETTINGS['seed']}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    cases, errors, checks = [], [], []
    for target, population, cache in product(("single", "batch"), ("single", "batch"), (False, True)):
        name = f"targets_{target}_population_{population}_cache_{cache}"
        print(f"Running {name}", flush=True)
        try:
            with (output / f"{name}.log").open("w") as stream:
                with redirect_stdout(stream), redirect_stderr(stream):
                    data = run_case(SETTINGS, use_cache=cache, target_mode=target, population_mode=population)
            joblib.dump(data, output / f"{name}.pkl")
            cases.append(data)
            for row in data["generations"]:
                points = sum(stats["points"] for stats in row["solver_stats"].values())
                calls = sum(stats["calls"] for stats in row["solver_stats"].values())
                print(f"  gen={row['generation']} {row['phase']:<8} requests={row['request_calls']:>3} "
                      f"points={row['request_points']:>3} pyhet_n_eval_delta={row['pyhet_n_eval_delta']:>3} "
                      f"target_values={sum(row['target_requests'].values()):>3} "
                      f"solver_calls={calls:>3} solver_points={points:>3}")
        except Exception as exc:
            errors.append({"case": name, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  FAILED: {errors[-1]['error']}", flush=True)
    for target, population in product(("single", "batch"), repeat=2):
        pair = [case for case in cases if case["target_mode"] == target and case["population_mode"] == population]
        if len(pair) == 2:
            try:
                check_cache_equivalence(*pair)
                checks.append({"target_mode": target, "population_mode": population, "cache_preserves_pyhet": True})
            except AssertionError as exc:
                errors.append({"case": f"cache_equivalence_{target}_{population}", "error": str(exc)})
    summary = {"settings": SETTINGS, "cases": [summary_case(case) for case in cases],
               "checks": checks, "errors": errors}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Completed {len(cases)}/8 combinations; cache equivalence checks {len(checks)}/4; errors={len(errors)}")
    print(f"Logs, full populations/requests and summary: {output}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
