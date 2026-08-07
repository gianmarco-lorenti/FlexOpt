# flexible_problem

This folder contains a small pattern for building `pymoo` problems from a
lightweight config file.

## Idea

1. Define a black-box system through ordered `inputs` and `outputs`.
2. Mark each input as either:
   - variable, with `bounds`
   - fixed input, with `value`
3. Register a Python function that computes outputs from the full input dict.
4. Define objective and constraint expressions over inputs and outputs.

The config stays user-facing and compact. Internally, FlexOpt builds separate
`System` and `Problem` dataclasses and then hands them to a solver-specific
integration layer.

In the current implementation, the system callable must be registered in
Python before loading the config. The `examples/` runner shows one way to do
that automatically from a `system.callable` field, while `function` remains the
registry key used by FlexOpt.

The config can also declare reusable scalar `constants` for expressions, which
is handy for values like `e_ref` or `pi` that you do not want to repeat in
multiple formulas.

## Main dataclasses

- `Bounds`
- `Quantity`
- `Expression`
- `System`
- `Problem`

`System` describes the black box. `Problem` describes the optimization built on
top of it.

## Minimal config shape

```json
{
  "name": "analytic_example",
  "function": "analytic_system",
  "inputs": [
    {"name": "x1", "bounds": [0.0, 3.14]},
    {"name": "x2", "value": 1.5}
  ],
  "constants": {
    "e_ref": 180000000.0
  },
  "outputs": ["y1", "y2"],
  "objectives": [{"name": "obj1", "expr": "y1"}],
  "ineq_constraints": [{"name": "con1", "expr": "y2 - 0.5"}]
}
```

Rules for each input:

- `value` means fixed input
- `bounds` means variable input
- both together are an error
- neither is an error

Constraint expressions follow the `pymoo` convention `g(x) <= 0`.
Equality constraints can optionally be provided under `eq_constraints`.

## Example usage

Install dependencies first:

```bash
pip install pymoo numexpr PyYAML numpy
```

Then run:

```bash
python -m examples
```

The default example in `examples/` demonstrates how to wrap the TEAM 22
`pybisol` solver in a FlexOpt system and optimize:

- `b_stray_sq`
- analytical coil volume written in the config

with constraints on quench and stored energy.

The example keeps the problem declarative in JSON while the runner performs
the one-time system registration from `system.callable` before building the
FlexOpt problem.

For solver-specific backends, use the integration registry:

```python
from flexopt import load_problem
from flexopt.integrations import build

problem = load_problem("config.json")
backend_problem = build(problem, "pymoo")
```
