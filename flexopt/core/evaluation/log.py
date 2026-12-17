"""Lightweight evaluation requests linked to actual solver calls."""

from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(eq=False)
class Log:
    """Record requests and solver calls without retaining numerical results.

    Attributes
    ----------
    records:
        One dictionary per attempted solver call: solver name, n_points,
        elapsed_s and error. None means success; otherwise error is a string.
        Durations include solver execution and output validation, excluding
        input preparation and candidate result storage.
        Each call also has request_id, linking it to an entry in requests.
        Manually recorded calls can have request_id=None.
    requests:
        One entry per validated evaluator request, even if fully reused.
        Entries contain request_id, n_points, n_unique_points, targets, error
        and per-solver counts: requested_points, executed_points (attempted),
        reused_points (already available), duplicate_points (repeated references
        to the same pending Candidate) and pending_points (not attempted).

    Methods
    -------
    begin_request(n_points, n_unique_points, targets, solvers):
        Register logical demand and return its identifier.
    finish_request(request_id, error=None):
        Record the outcome of a request.
    record(solver, n_points, elapsed_s, error=None, request_id=None):
        Append one call record.
    stats(solvers=None, metrics=None):
        Return selected statistics for all or selected solver names. Totals include
        failed calls and their attempted points, not only successful calls.
    clear():
        Remove all records.
    """

    records: list[dict] = field(init=False, default_factory=list)
    requests: list[dict] = field(init=False, default_factory=list)

    def begin_request(self, n_points, n_unique_points, targets, solvers) -> int:
        """Register requested work without counting it as already executed."""
        request_id = len(self.requests)
        self.requests.append({
            "request_id": request_id, "n_points": n_points, "n_unique_points": n_unique_points,
            "targets": tuple(targets), "error": None,
            "solvers": {name: {**counts, "executed_points": 0} for name, counts in solvers.items()},
        })
        return request_id

    def finish_request(self, request_id: int, error: str | None = None) -> None:
        """Record completion or failure, including expression errors."""
        self.requests[request_id]["error"] = error

    def record(
        self, solver: str, n_points: int, elapsed_s: float, error: str | None = None,
        *, request_id: int | None = None,
    ) -> None:
        """Append a call's measurements; error is None when the call succeeded."""
        self.records.append({
            "solver": solver,
            "n_points": n_points,
            "elapsed_s": elapsed_s,
            "error": error,
            "request_id": request_id,
        })
        if request_id is not None:
            counts = self.requests[request_id]["solvers"][solver]
            counts["executed_points"] += n_points
            counts["pending_points"] -= n_points

    def stats(
        self, solvers: Sequence[str] | str | None = None, *,
        metrics: Sequence[str] | str | None = None,
    ) -> dict[str, dict[str, int | float]]:
        """Aggregate calls, attempted points and time, including failed calls.

        Parameters
        ----------
        solvers:
            Solver name or sequence of names. None includes every recorded
            solver. Explicitly requested names without calls get zero totals.
        metrics:
            Name or sequence selected from calls, points, wall_time_sec.
            None includes all three. Unknown names raise ValueError.
        """
        available = ("calls", "points", "wall_time_sec")
        if solvers is None:
            solvers = tuple(dict.fromkeys(record["solver"] for record in self.records))
        elif isinstance(solvers, str):
            solvers = (solvers,)
        else:
            solvers = tuple(solvers)
        if any(not isinstance(name, str) for name in solvers):
            raise TypeError("Solver names must be strings.")
        if metrics is None:
            metrics = available
        elif isinstance(metrics, str):
            metrics = (metrics,)
        else:
            metrics = tuple(metrics)
        if any(not isinstance(name, str) for name in metrics):
            raise TypeError("Metric names must be strings.")
        unknown = set(metrics) - set(available)
        if unknown:
            raise ValueError(f"Unknown metrics: {', '.join(sorted(unknown))}.")

        totals = {name: {"calls": 0, "points": 0, "wall_time_sec": 0.0} for name in solvers}
        for record in self.records:
            if record["solver"] not in totals:
                continue
            entry = totals[record["solver"]]
            entry["calls"] += 1
            entry["points"] += record["n_points"]
            entry["wall_time_sec"] += record["elapsed_s"]
        return {name: {metric: values[metric] for metric in metrics} for name, values in totals.items()}

    def clear(self) -> None:
        """Remove solver calls and requests; request identifiers restart at zero."""
        self.records.clear()
        self.requests.clear()
