# FlexOpt Examples

This folder contains runnable examples for `FlexOpt`.

## TEAM 22 bi-objective example

The default example solves a TEAM 22 optimization problem with:

- objective 1: `b_stray_sq`
- objective 2: analytical coil volume written in the config
- constraint 1: quench margin written in the config from `pybisol` `Bmax`
- constraint 2: stored energy within `10%` of `180 MJ`

### Prerequisites

Install the TEAM 22 solver wrapper first from the sibling project:

```bash
cd ../team22_example/pybisol
python -m pip install -r requirements.txt
python -m pip install .
```

Use the `py_3_14` virtual environment that already contains the remaining
dependencies required by `FlexOpt`.

### Run

From the `FlexOpt` root:

```bash
python -m examples
```

You can also run the module directly:

```bash
python examples/main_multi_objective.py
```

The config keeps the problem definition declarative and uses:

- `system.name` as the registry key
- `system.path` as a direct filesystem path to the solver package or module
- objective and constraint formulas directly in the JSON/YAML
- reusable scalar `constants` such as `e_ref` and `pi`

For TEAM 22, `system.path: "../../team22_example/pybisol"` tells FlexOpt to
register the solver automatically before building the problem.
