"""Load JSON/YAML configs and parse them into core objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from flexopt.build import build_problem, build_model, build_solver
from flexopt.core import Problem, Model, Solver
from flexopt.registry import get_solver


class _Yaml12Loader(yaml.SafeLoader):
    """Safe YAML loader that reads floats with YAML 1.2 rules.

    PyYAML follows YAML 1.1, where a float exponent needs a sign and a dot:
    `1.8e8` and `1e7` are read as strings. YAML 1.2 accepts both, which is what
    people expect when writing physical constants and bounds.
    """


_FLOAT_TAG = "tag:yaml.org,2002:float"
# Copy the resolver table instead of mutating SafeLoader's shared one, so
# yaml.safe_load elsewhere in the process keeps its usual behavior.
_Yaml12Loader.yaml_implicit_resolvers = {
    first: [item for item in resolvers if item[0] != _FLOAT_TAG]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
# A dot or an exponent is required, so plain integers are still read as int.
_Yaml12Loader.add_implicit_resolver(
    _FLOAT_TAG,
    re.compile(r"""^(?:[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?
                 |[-+]?[0-9]+[eE][-+]?[0-9]+
                 |[-+]?\.(?:inf|Inf|INF)
                 |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."),
)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON or YAML configuration file."""
    config_path = Path(path)
    suffix = config_path.suffix.lower()

    if suffix == ".json":
        return json.loads(config_path.read_text())

    if suffix in {".yaml", ".yml"}:
        return yaml.load(config_path.read_text(), Loader=_Yaml12Loader)

    raise ValueError(f"Unsupported config format '{suffix}'. Use .json or .yaml/.yml")


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = config.get(name, {})
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise TypeError(f"`{name}` must be a mapping.")
    return section


def _name_from_item(item, label: str) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping) and isinstance(item.get("name"), str):
        return item["name"]
    raise TypeError(f"{label} entries must be names or mappings with a name.")


def _names(raw, label: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        return tuple(str(name) for name in raw)
    if isinstance(raw, Sequence) and not isinstance(raw, str):
        return tuple(_name_from_item(item, label) for item in raw)
    raise TypeError(f"`{label}` must be a sequence or mapping.")


def _quantity_specs(raw, *, spec_key: str, label: str) -> dict[str, object]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return {
            name: _normalize_quantity_spec(spec, spec_key=spec_key, name=str(name))
            for name, spec in raw.items()
        }
    if isinstance(raw, Sequence) and not isinstance(raw, str):
        specs: dict[str, object] = {}
        for item in raw:
            if not isinstance(item, Mapping):
                raise TypeError(f"{label} entries must be mappings.")
            name = item.get("name")
            if not isinstance(name, str):
                raise TypeError(f"{label} entries must define a string name.")
            if spec_key not in item:
                raise ValueError(f"{label} '{name}' must define `{spec_key}`.")
            specs[name] = _normalize_quantity_spec(
                item[spec_key],
                spec_key=spec_key,
                name=name,
            )
        return specs
    raise TypeError(f"`{label}` must be a mapping or sequence.")


def _normalize_quantity_spec(spec, *, spec_key: str, name: str):
    if spec_key == "bounds":
        return _normalize_bounds_spec(spec, name=name)
    return spec


def _normalize_bounds_spec(spec, *, name: str):
    if spec is None:
        return (-np.inf, np.inf)
    if isinstance(spec, (list, tuple)):
        if len(spec) != 2:
            raise ValueError(
                f"Bounds for '{name}' must contain exactly two values."
            )
        lower, upper = spec
        lower = -np.inf if lower is None else lower
        upper = np.inf if upper is None else upper
        return (lower, upper)
    raise TypeError(f"Bounds for '{name}' must be a sequence or None.")


def _expression_specs(raw, *, label: str) -> dict[str, str]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, Sequence) and not isinstance(raw, str):
        specs: dict[str, str] = {}
        for item in raw:
            if not isinstance(item, Mapping):
                raise TypeError(f"{label} entries must be mappings.")
            name = item.get("name")
            expr = item.get("expr")
            if not isinstance(name, str):
                raise TypeError(f"{label} entries must define a string name.")
            if not isinstance(expr, str):
                raise TypeError(f"{label} '{name}' must define a string expr.")
            specs[name] = expr
        return specs
    raise TypeError(f"`{label}` must be a mapping or sequence.")


def _split_input_specs(raw_inputs) -> tuple[dict[str, object], dict[str, object]]:
    variables: dict[str, object] = {}
    fixed_inputs: dict[str, object] = {}
    if raw_inputs is None:
        return variables, fixed_inputs
    if not isinstance(raw_inputs, Sequence) or isinstance(raw_inputs, str):
        raise TypeError("`inputs` must be a sequence when used as problem inputs.")

    for item in raw_inputs:
        if not isinstance(item, Mapping):
            raise TypeError("Problem input entries must be mappings.")
        name = item.get("name")
        if not isinstance(name, str):
            raise TypeError("Problem input entries must define a string name.")
        has_bounds = "bounds" in item
        has_value = "value" in item
        if has_bounds == has_value:
            raise ValueError(
                f"Input '{name}' must define exactly one of `bounds` or `value`."
            )
        if has_bounds:
            variables[name] = _normalize_quantity_spec(
                item["bounds"],
                spec_key="bounds",
                name=name,
            )
        else:
            fixed_inputs[name] = item["value"]
    return variables, fixed_inputs


def _problem_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return _section(config, "problem") or config


def _resolve_callable(target: str, *, base_path: Path | None = None):
    """Resolve a callable path declared in the config."""
    target_path = Path(target)
    candidates: list[Path] = [target_path]
    if base_path is not None and not target_path.is_absolute():
        candidates.insert(0, base_path / target_path)

    for candidate in candidates:
        if candidate.is_dir():
            init_path = candidate / "__init__.py"
            if not init_path.exists():
                sys.path.insert(0, str(candidate.parent))
                try:
                    module = importlib.import_module(candidate.name)
                finally:
                    sys.path.pop(0)
            else:
                spec = importlib.util.spec_from_file_location(
                    candidate.name,
                    init_path,
                    submodule_search_locations=[str(candidate)],
                )
                if spec is None or spec.loader is None:
                    raise ImportError(
                        f"Could not import callable package from {candidate}"
                    )
                module = importlib.util.module_from_spec(spec)
                # Relative imports inside a package require its module entry
                # to exist before __init__.py is executed.
                previous = sys.modules.get(spec.name)
                sys.modules[spec.name] = module
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    if previous is None:
                        sys.modules.pop(spec.name, None)
                    else:
                        sys.modules[spec.name] = previous
                    raise
            if not hasattr(module, "solve"):
                raise AttributeError(
                    f"Callable package {candidate} must expose a `solve` function."
                )
            return getattr(module, "solve")

        if candidate.suffix.lower() == ".py" or candidate.exists():
            resolved = candidate if candidate.is_absolute() else candidate.resolve()
            spec = importlib.util.spec_from_file_location(resolved.stem, resolved)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not import callable from {resolved}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if not hasattr(module, "solve"):
                raise AttributeError(
                    f"Callable file {resolved} must expose a `solve` function."
                )
            return getattr(module, "solve")

    if "." in target:
        module_name, attr_name = target.rsplit(".", 1)
        module = importlib.import_module(module_name)
        if not hasattr(module, attr_name):
            raise AttributeError(
                f"Module '{module_name}' does not expose '{attr_name}'."
            )
        return getattr(module, attr_name)

    module = importlib.import_module(target)
    if not hasattr(module, "solve"):
        raise AttributeError(f"Module '{target}' must expose a `solve` function.")
    return getattr(module, "solve")


def parse_solver(
    config: Mapping[str, Any],
    *,
    base_path: Path | None = None,
) -> Solver:
    """Build one solver from its declared interface and function source.

    Required fields are name, inputs and outputs. Declare exactly one source:
    function (registry key), callable (Python import path or filesystem path),
    or path (filesystem path). Relative paths are resolved from base_path.
    Files and packages expose solve(); dotted import paths name the callable.
    Imported callables are used directly, without modifying the global registry.
    """
    if not isinstance(config, Mapping):
        raise TypeError("Each solver config must be a mapping.")
    name = config.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("Solver configs must define a non-empty string `name`.")
    sources = [key for key in ("function", "callable", "path") if key in config]
    if len(sources) != 1:
        raise ValueError(f"Solver '{name}' must define exactly one of function, callable or path.")
    source = sources[0]
    target = config[source]
    if not isinstance(target, str) or not target:
        raise ValueError(f"Solver '{name}' must define a non-empty string `{source}`.")
    inputs = _names(config.get("inputs"), "solver inputs")
    outputs = _names(config.get("outputs"), "solver outputs")
    solver_fn = get_solver(target) if source == "function" else _resolve_callable(target, base_path=base_path)
    return build_solver(name=name, inputs=inputs, outputs=outputs, solver_fn=solver_fn)


def parse_model(
    config: Mapping[str, Any],
    *,
    base_path: Path | None = None,
) -> Model | None:
    """Parse model: {name, solvers: [...]} from a problem configuration.

    Each solver is parsed by parse_solver(). Model inputs and outputs are
    derived from its solvers and cannot be declared separately. An omitted
    model section returns None for an implicit analytical problem.
    """
    if not isinstance(config, Mapping):
        raise TypeError("Config must be a mapping.")
    if "model" not in config:
        return None
    raw_model = _section(config, "model")
    unknown = set(raw_model) - {"name", "solvers"}
    if unknown:
        raise ValueError(f"Unknown model fields: {', '.join(sorted(unknown))}.")
    name = raw_model.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("Model configs must define a non-empty string `name`.")
    solvers = raw_model.get("solvers")
    if isinstance(solvers, (str, bytes)) or not isinstance(solvers, Sequence):
        raise TypeError("`model.solvers` must be an ordered sequence of solver configs.")
    if not solvers:
        raise ValueError("Model configs must define at least one solver.")
    return build_model(
        name=name,
        solvers=tuple(parse_solver(item, base_path=base_path) for item in solvers),
    )


def parse_problem(config: Mapping[str, Any], model: Model | None = None) -> Problem:
    """Parse the problem section of a config.

    If no model is declared, build a minimal implicit one from the declared
    variables and fixed inputs.
    """
    raw_problem = _problem_config(config)

    variables = _quantity_specs(
        raw_problem.get("variables"),
        spec_key="bounds",
        label="variables",
    )
    fixed_inputs = _quantity_specs(
        raw_problem.get("fixed_inputs"),
        spec_key="value",
        label="fixed_inputs",
    )
    constants = _quantity_specs(
        raw_problem.get("constants"),
        spec_key="value",
        label="constants",
    )

    if not variables and "inputs" in raw_problem:
        variables, fixed_inputs = _split_input_specs(raw_problem.get("inputs"))

    return build_problem(
        model=model,
        variables=variables,
        fixed_inputs=fixed_inputs,
        constants=constants,
        objectives=_expression_specs(
            raw_problem.get("objectives"),
            label="objectives",
        ),
        ineq_constraints=_expression_specs(
            raw_problem.get("ineq_constraints", raw_problem.get("constraints")),
            label="ineq_constraints",
        ),
        eq_constraints=_expression_specs(
            raw_problem.get("eq_constraints", raw_problem.get("equalities")),
            label="eq_constraints",
        ),
    )


def parse_model_and_problem(
    config: Mapping[str, Any],
    *,
    base_path: Path | None = None,
) -> tuple[Model, Problem]:
    """Parse a config mapping into a model and a problem."""
    model = parse_model(config, base_path=base_path)
    problem = parse_problem(config, model=model)
    return (model if model is not None else problem.model), problem


def load_model_and_problem(path: str | Path) -> tuple[Model, Problem]:
    """Load and parse a config file into a model and a problem."""
    config_path = Path(path)
    return parse_model_and_problem(
        load_config(config_path),
        base_path=config_path.resolve().parent,
    )


def load_problem(path: str | Path) -> Problem:
    """Load and parse a config file into a problem."""
    return load_model_and_problem(path)[1]
