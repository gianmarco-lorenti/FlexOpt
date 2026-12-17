"""Behavior checks for independent solvers and the previous config format."""
import unittest
import copy
import pickle
from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import numpy as np

from flexopt import Candidate, Evaluator, Solver, Symbol, Model
from flexopt.build import build_problem, build_solver, build_model
from flexopt.integrations.pymoo import build as build_pymoo


def candidates(problem, values, names=("x",)):
    return [Candidate(problem, dict(zip(names, row))) for row in values]


def result_values(candidates, category):
    return [list(getattr(candidate, category).values()) for candidate in candidates]


class SolverTests(unittest.TestCase):
    def test_derived_interface_is_precomputed_and_immutable(self):
        solver = build_solver(name="s", inputs=("x",), outputs=("y",), solver_fn=np.negative)
        model = Model("model", (solver,))
        self.assertIs(model.inputs, model.inputs)
        self.assertIs(model.outputs, model.outputs)
        self.assertEqual(model.n_inputs, 1)
        self.assertEqual(model.n_outputs, 1)
        with self.assertRaises(FrozenInstanceError):
            model.inputs = ()
        with self.assertRaises(FrozenInstanceError):
            model.outputs = ()
        self.assertIs(model.solver_for_output("y"), solver)
        for name, value in (("inputs", ()), ("outputs", ()), ("_solver_for_output", {})):
            with self.subTest(field=name), self.assertRaises(TypeError):
                Model("model", (solver,), **{name: value})

    def test_copy_and_pickle_preserve_lookup(self):
        solver = build_solver(name="s", inputs=("x",), outputs=("y",), solver_fn=np.negative)
        model = Model("model", (solver,))
        for clone in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
            self.assertEqual(clone, model)
            self.assertIs(clone.solver_for_output("y"), clone.solvers[0])

    def test_input_subsets_order_fixed_inputs_and_all_solver_outputs(self):
        first = Mock(side_effect=lambda x: x[:, :1] + 2*x[:, 1:2])
        second = Mock(side_effect=lambda x: np.column_stack((x[:, 0]**2, x[:, 0]+1)))
        mass = build_solver(name="mass", inputs=("z", "x"), outputs=("mass",), solver_fn=first)
        em = build_solver(name="em", inputs=("x",), outputs=("T", "TR"), solver_fn=second)
        model = build_model(name="motor", solvers=(mass, em))
        self.assertEqual(tuple(item.name for item in model.inputs), ("z", "x"))
        problem = build_problem(
            model=model, variables={"x": (0, 10)}, fixed_inputs={"z": 5},
            objectives={"cost": "mass + T"}, ineq_constraints={"ripple": "TR - 4"},
        )
        points = candidates(problem, [[2], [3]])
        result = Evaluator(problem).evaluate(points)
        np.testing.assert_array_equal(first.call_args.args[0], [[5, 2], [5, 3]])
        np.testing.assert_array_equal(second.call_args.args[0], [[2], [3]])
        np.testing.assert_array_equal(result_values(result, "outputs"), [[9, 4, 3], [11, 9, 4]])
        np.testing.assert_array_equal(result_values(result, "objectives"), [[13], [20]])
        np.testing.assert_array_equal(result_values(result, "ineq_constraints"), [[-1], [0]])
        self.assertIs(result[0], points[0])
        self.assertEqual(first.call_count, 1)
        self.assertEqual(second.call_count, 1)
        self.assertIs(model.solver_for_output("TR"), em)
        with self.assertRaisesRegex(ValueError, "Output 'unknown' is not declared"):
            model.solver_for_output("unknown")
        pymoo_out = build_pymoo(problem).evaluate(
            np.array([[2], [3]]), return_as_dictionary=True,
        )
        np.testing.assert_array_equal(pymoo_out["F"], [[13], [20]])
        np.testing.assert_array_equal(pymoo_out["G"], [[-1], [0]])

    def test_analytical_problem_uses_implicit_solver(self):
        problem = build_problem(
            variables={"x": (0, 10)}, fixed_inputs={"z": 5}, constants={"c": 2},
            objectives={"obj": "x*z+c"}, eq_constraints={"eq": "x-2"},
        )
        self.assertEqual(len(problem.model.solvers), 1)
        self.assertEqual(tuple(item.name for item in problem.model.inputs), ("x", "z"))
        result = Evaluator(problem).evaluate(candidates(problem, [[2], [3]]))
        self.assertEqual(len(result[0].outputs), 2)
        np.testing.assert_array_equal(result_values(result, "objectives"), [[12], [17]])
        np.testing.assert_array_equal(result_values(result, "eq_constraints"), [[0], [1]])

    def test_invalid_model_interfaces(self):
        x, y, z = Symbol("x"), Symbol("y"), Symbol("z")
        solver = Solver("s", (x,), (y,), lambda x: x)
        for solvers in ((solver, solver), (solver, Solver("s2", (x,), (y,), lambda x: x))):
            with self.assertRaises(ValueError):
                Model("invalid", solvers)
        with self.assertRaises(ValueError):
            Model("invalid", (solver, Solver("s2", (y,), (z,), lambda x: x)))
        with self.assertRaises(ValueError):
            Model("invalid", ())
        with self.assertRaises(TypeError):
            Solver("invalid", (x,), (y,), None)
        with self.assertRaises(TypeError):
            build_model(name="invalid", inputs=("x",), solvers=(solver,), system_fn=lambda x: x)

    def test_problem_still_requires_exact_input_coverage(self):
        solver = build_solver(name="s", inputs=("x", "z"), outputs=("y",), solver_fn=lambda x: x[:, :1])
        model = Model("model", (solver,))
        for fixed_inputs in ({}, {"z": 5, "extra": 9}):
            with self.subTest(fixed_inputs=fixed_inputs), self.assertRaises(ValueError):
                build_problem(
                    model=model, variables={"x": (0, 10)},
                    fixed_inputs=fixed_inputs, objectives={"obj": "y"},
                )

    def test_duplicate_output_identifies_both_solvers(self):
        first = build_solver(name="mass", inputs=("x",), outputs=("y",), solver_fn=lambda x: x)
        second = build_solver(name="em", inputs=("x",), outputs=("y",), solver_fn=lambda x: x)
        with self.assertRaisesRegex(ValueError, "Output 'y'.*'mass'.*'em'"):
            Model("invalid", (first, second))

    def test_invalid_solver_result_shapes(self):
        for values in (np.zeros((1, 1)), np.zeros((2, 2)), np.zeros(2)):
            solver = build_solver(name="bad", inputs=("x",), outputs=("y",), solver_fn=lambda x: values)
            problem = build_problem(
                model=build_model(name="s", solvers=(solver,)),
                variables={"x": (0, 10)}, objectives={"obj": "y"},
            )
            with self.subTest(shape=values.shape), self.assertRaisesRegex(ValueError, "Solver 'bad'"):
                Evaluator(problem).evaluate(candidates(problem, [[2], [3]]))


if __name__ == "__main__":
    unittest.main()
