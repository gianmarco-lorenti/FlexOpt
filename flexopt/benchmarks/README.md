# Evaluation benchmarks

Run from the repository root with the project environment active:

```bash
python -m flexopt.benchmarks.pymoo_cache
```

Edit `SETTINGS` at the top of `pymoo_cache.py` to change the number of points,
variables, new points, repeated requests and seed. All four combinations of
pymoo `skip_already_evaluated` and FlexOpt `use_cache` receive the same inputs.
The problem is analytical: a sphere objective and a linear inequality.

The script uses pymoo's real Evaluator and Population directly. It evaluates
one population, requests the same Individual objects again, and finally submits
new objects mixing old and new X. This controlled sequence avoids an optimizer's
selection, duplicate elimination and termination obscuring the distinction.

- `Eval req`: calls made to pymoo Evaluator.eval, including fully skipped ones.
- `Problem calls`: vectorized batches pymoo actually forwards to the adapter.
- `n_eval`: pymoo's evaluated-point counter, independent of solver reuse.
- `Solver calls/points`: physical execution measured by FlexOpt Log.
- `Archived`: distinct Candidate objects retained, including repeated X when
  `use_cache=False`.

An Archive is supplied in all cases: disabling reuse does not disable recording.
Automatic checks verify that cache preserves pymoo request accounting, returned
values and evaluated flags. Full per-step inputs/results and solver logs are
saved to `results/pymoo_cache.json`. This is a behavioral benchmark, not a timing
comparison or an optimization run.

The older `batch_preparation.py` benchmark measures container/batch preparation
costs without executing solvers.

## pyheterogeneous: DOE and adaptive generations

```bash
python -m flexopt.benchmarks.pyheterogeneous_modes
```

This runs real HECFB optimizations using two analytical solvers, one of which
supplies both an objective and a constraint. `SETTINGS` controls DOE size,
population size, number of surrogate/outer generations and seed. The default
three outer generations comprise the DOE and two adaptive updates.

All eight combinations are exercised: FlexOpt `use_cache` on/off, pyhet
`target_values` single/batch and `set_of_solutions` single/batch. The independent
wrapper cache defaults to off to isolate FlexOpt's effect; it can be changed
explicitly through `SETTINGS["pyhet_cache"]`. Target groups are separate so the
wrapper does not mask reuse of the shared solver's outputs.

For each generation the console and `summary.json` distinguish request calls,
requested points, requested target values, pyhet n_eval, and actual solver
calls/points. The JSON includes per-target request counts and per-solver
statistics. Pickle traces also retain populations before/after surrogate
generations, requests with X/F/G, flags and individual solver-call records.
Every invocation creates its own timestamped output directory.

Cache on/off is compared at fixed batching policy: actual requests, population
trajectory, returned values, flags, pyhet budget and n_eval must match exactly.
Every true requested target is also checked against its analytical formula.
Policies are not required to have identical counters to one another.

The benchmark only sets the evaluator's existing policy attributes after
HECFB setup. HECFB itself sends singleton requests in its adaptive selection
loop: population batch mode cannot combine separately submitted calls. This
is visible in the measured adaptive batch sizes; the benchmark does not change
the algorithm's scheduling to manufacture batch requests.
