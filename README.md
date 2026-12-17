# FlexOpt

FlexOpt builds optimization problems on top of black-box numerical solvers
from a short configuration file, evaluates them selectively, and hands them to
optimizers such as [pymoo](https://pymoo.org).

- **Model**: one or more independent solvers. Each solver maps a batch of
  inputs to a batch of outputs.
- **Problem**: variables with bounds, fixed inputs, constants, and objectives
  and constraints written as expressions over inputs and outputs.
- **Evaluation**: only the solvers a requested target needs are run. Results
  accumulate on candidates and can be reused through an archive.
- **Accounting**: a log records every solver call, and a budget can cap the
  points each solver may execute.

## Installation

Python 3.12 or newer.

```bash
pip install .            # or: pip install -e . for development
```

Dependencies: numpy, numexpr, xarray, PyYAML and pymoo.

## Defining a problem

```yaml
model:
  name: coils
  solvers:
  - name: volume                 # cheap analytical solver
    inputs: [r, h, d]
    outputs: [volume]
    callable: mypackage.solvers.volume
  - name: field                  # expensive simulation
    inputs: [r, h, d, j]
    outputs: [energy, b_stray]
    callable: mypackage.solvers.field
problem:
  variables:
    r: [1.0, 4.0]
    h: [0.1, 1.8]
    d: [0.1, 0.8]
  fixed_inputs:
    j: 2.0e+7
  constants:
    e_ref: 1.8e+8
  objectives:
    volume: volume
    stray: b_stray
  ineq_constraints:              # g(x) <= 0
    energy: abs(energy - e_ref) / e_ref - 0.1
```

Each solver callable receives an array of shape `(n_points, n_inputs)`, with
columns in the declared input order, and returns `(n_points, n_outputs)`.
A solver source is declared with exactly one of:

- `callable`: a dotted import path (`package.module.function`), or a `.py`
  file or package path exposing `solve()`. Relative paths are resolved from the
  config file.
- `function`: a name registered beforehand with `flexopt.register_solver`.
- `path`: a filesystem path, as for `callable`.

Rules enforced when the problem is built:

- variables and fixed inputs together cover every model input, without overlap;
- each output is produced by exactly one solver;
- target names (objectives and constraints) are unique;
- expressions use only inputs, outputs and constants.

In YAML, write exponents with a sign (`1.8e+8`, not `1.8e8`): PyYAML reads
the unsigned form as a string, which FlexOpt rejects.

Equality constraints go under `eq_constraints` (`h(x) = 0`). Without a `model`
section, the problem is purely analytical.

```python
from flexopt import load_problem

problem = load_problem("problem.yaml")
```

Problems can also be built in Python with `flexopt.build`
(`build_solver`, `build_model`, `build_problem`).

## Evaluating

```python
from flexopt import Candidate, Evaluator, Log

log = Log()
evaluator = Evaluator(problem, log=log)
candidates = [Candidate(problem, {"r": 2.0, "h": 0.5, "d": 0.3})]

evaluator.evaluate(candidates, targets=["volume"])   # runs only the volume solver
evaluator.evaluate(candidates)                       # runs field; volume is reused
print(candidates[0].objectives, candidates[0].ineq_constraints)
print(log.stats())    # calls, points and wall time per solver
```

A candidate keeps every output and target computed for it, so later requests
only run what is missing. All outputs of an executed solver are stored, but only
the requested expressions are evaluated.

### Archive and cache

`Archive(problem)` stores candidates. With an adapter's `use_cache=True`, a
point with exactly the same variable values reuses the archived candidate
instead of running the solvers again.

### Budget

```python
from flexopt import Budget

budget = Budget({"field": 200})          # solvers not listed are unlimited
evaluator = Evaluator(problem, budget=budget)
```

Each request is checked as a whole before any solver runs: it is either
executed entirely or refused with `BudgetExceededError`, with no side effects.
Only executed points are charged, so results reused from a candidate or the
cache are free. `budget.used` and `budget.remaining("field")` report usage.

### Replacing a solver

```python
surrogate_problem = problem.replace_solver("field", surrogate_solver)
```

This returns a new problem where one solver is replaced, for example by a
surrogate model. The replacement must have the same input and output names;
variables, expressions and constants are unchanged. The two problems are
distinct, so their candidates cannot be mixed.

## Optimizing with pymoo

```python
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from flexopt import Archive, Budget, Log
from flexopt.integrations import build

pymoo_problem = build(problem, "pymoo", archive=Archive(problem), log=Log(),
                      budget=Budget({"field": 200}), use_cache=False)
result = minimize(pymoo_problem, NSGA2(pop_size=20), ("n_evals", 200), seed=1)
```

The adapter evaluates whole populations in one batch. A `pyheterogeneous`
adapter is also registered, for optimizers that request individual objectives
and constraints.

## Example

`examples/team22` solves the TEAM 22 benchmark (two superconducting coils,
eight variables, two objectives) with the `pybisol` solver, which must be
installed separately:

```bash
python -m examples.team22
```

## Tests

```bash
python -m unittest discover -s flexopt/tests -t .
```

The pyheterogeneous tests are skipped when that package is not installed.

## License

MIT
