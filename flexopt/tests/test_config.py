"""Multi-solver configs, callable resolution and file loading."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import yaml

from flexopt import Candidate, Evaluator, parse_solver
from flexopt.config import load_config, load_problem, parse_model, parse_model_and_problem
from flexopt.registry import register_solver


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.mass = Mock(side_effect=lambda x: x*2)
        self.em = Mock(side_effect=lambda x: x[:, :1] + 10*x[:, 1:2])
        register_solver("config_test_mass", self.mass)
        register_solver("config_test_em", self.em)
        self.config = {
            "model": {"name": "motor", "solvers": [
                {"name": "mass", "inputs": ["x"], "outputs": ["m"], "function": "config_test_mass"},
                {"name": "em", "inputs": ["z", "x"], "outputs": ["T"], "function": "config_test_em"},
            ]},
            "problem": {
                "variables": {"x": [0, 10]}, "fixed_inputs": {"z": 5},
                "objectives": {"cost": "m", "torque": "-T"},
                "ineq_constraints": {"geometry": "x-z"},
            },
        }

    def test_multiple_solvers_and_selective_evaluation(self):
        model, problem = parse_model_and_problem(self.config)
        self.assertEqual(tuple(item.name for item in model.inputs), ("x", "z"))
        self.assertEqual(tuple(item.name for item in model.outputs), ("m", "T"))
        point = Candidate(problem, {"x": 2})
        evaluator = Evaluator(problem)
        evaluator.evaluate([point], targets=["torque"])
        self.mass.assert_not_called()
        np.testing.assert_array_equal(self.em.call_args.args[0], [[5, 2]])
        self.assertEqual(point.objectives, {"torque": -25})
        evaluator.evaluate([point], targets=["cost"])
        self.mass.assert_called_once()
        self.em.assert_called_once()
        self.assertEqual(point.objectives["cost"], 4)

    def test_dotted_callable_and_single_solver_model(self):
        config = copy.deepcopy(self.config)
        config["model"]["solvers"] = [{
            "name": "negate", "inputs": ["x", "z"], "outputs": ["a", "b"],
            "callable": "numpy.negative",
        }]
        config["problem"]["objectives"] = {"f": "a+b"}
        _, problem = parse_model_and_problem(config)
        point = Candidate(problem, {"x": 2})
        Evaluator(problem).evaluate([point])
        self.assertEqual(point.objectives, {"f": -7})

    def test_relative_python_path_loaded_from_json(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "solver.py").write_text("def solve(x):\n    return x*3\n")
            config = copy.deepcopy(self.config)
            config["model"]["solvers"][0].pop("function")
            config["model"]["solvers"][0]["path"] = "solver.py"
            path = directory / "problem.json"
            path.write_text(json.dumps(config))
            problem = load_problem(path)
            point = Candidate(problem, {"x": 2})
            Evaluator(problem).evaluate([point], targets=["cost"])
            self.assertEqual(point.objectives, {"cost": 6})

    def test_package_path_supports_relative_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "flexopt_config_test_package"
            package.mkdir()
            (package / "__init__.py").write_text("from .implementation import solve\n")
            (package / "implementation.py").write_text("def solve(x):\n    return x*4\n")
            try:
                solver = parse_solver({
                    "name": "package", "inputs": ["x"], "outputs": ["y"],
                    "callable": package.name,
                }, base_path=Path(directory))
                np.testing.assert_array_equal(solver.solver_fn(np.array([[2]])), [[8]])
            finally:
                for name in tuple(sys.modules):
                    if name == package.name or name.startswith(package.name + "."):
                        sys.modules.pop(name, None)

    def test_yaml_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.yaml"
            path.write_text(yaml.safe_dump(self.config, sort_keys=False))
            problem = load_problem(path)
            point = Candidate(problem, {"x": 3})
            Evaluator(problem).evaluate([point], targets=["cost"])
            self.assertEqual(point.objectives, {"cost": 6})

    def test_yaml_numbers_follow_yaml_1_2(self):
        text = """
        unsigned: 1.8e8
        no_dot: 1e7
        signed: -2.5E-3
        leading_dot: .5
        plain_int: 10
        infinity: -.inf
        word: e8
        name: r1
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "numbers.yaml"
            path.write_text(text)
            values = load_config(path)
        self.assertEqual(values["unsigned"], 1.8e8)
        self.assertEqual(values["no_dot"], 1e7)
        self.assertEqual(values["signed"], -2.5e-3)
        self.assertEqual(values["leading_dot"], 0.5)
        self.assertIsInstance(values["plain_int"], int)
        self.assertEqual(values["infinity"], -np.inf)
        self.assertEqual((values["word"], values["name"]), ("e8", "r1"))
        # The global PyYAML loader is left untouched.
        self.assertEqual(yaml.safe_load("x: 1e7"), {"x": "1e7"})

    def test_no_model_keeps_implicit_analytical_problem(self):
        _, problem = parse_model_and_problem({
            "variables": {"x": [0, 10]}, "objectives": {"square": "x**2"},
        })
        point = Candidate(problem, {"x": 3})
        Evaluator(problem).evaluate([point])
        self.assertEqual(point.objectives, {"square": 9})

    def test_old_model_interface_and_invalid_model_definitions_are_rejected(self):
        for model in (
            {"name": "old", "inputs": ["x"], "outputs": ["y"], "function": "old"},
            {"name": "m", "solvers": []},
            {"solvers": self.config["model"]["solvers"]},
        ):
            with self.subTest(model=model), self.assertRaises(ValueError):
                parse_model({"model": model})
        for solvers in (None, "mass", {"mass": {}}):
            with self.subTest(solvers=solvers), self.assertRaises(TypeError):
                parse_model({"model": {"name": "m", "solvers": solvers}})

    def test_solver_function_sources_are_explicit_and_exclusive(self):
        basic = {"name": "s", "inputs": ["x"], "outputs": ["y"]}
        for extra in ({}, {"function": "config_test_mass", "callable": "numpy.negative"},
                      {"callable": ""}, {"function": None}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                parse_solver({**basic, **extra})
        with self.assertRaises(KeyError):
            parse_solver({**basic, "function": "config_test_unregistered"})
        with self.assertRaises(TypeError):
            parse_solver({**basic, "callable": "numpy.pi"})

    def test_model_still_rejects_conflicting_output_producers(self):
        config = copy.deepcopy(self.config)
        config["model"]["solvers"][1]["outputs"] = ["m"]
        with self.assertRaisesRegex(ValueError, "produced by both"):
            parse_model(config)


if __name__ == "__main__":
    unittest.main()
