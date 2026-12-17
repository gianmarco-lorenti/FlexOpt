"""Swapping one solver of a model or problem, e.g. for a surrogate."""
import unittest
from unittest.mock import Mock

import numpy as np

from flexopt import Candidate, Evaluator, Log
from flexopt.build import build_model, build_problem, build_solver


class ReplaceSolverTests(unittest.TestCase):
    def setUp(self):
        self.cheap = build_solver(name="cheap", inputs=["x"], outputs=["c"],
                                  solver_fn=lambda x: 2*x[:, :1])
        self.hifi = build_solver(name="hifi", inputs=["x", "z"], outputs=["y", "w"],
                                 solver_fn=lambda x: np.column_stack((x[:, 0]+x[:, 1], x[:, 1])))
        self.model = build_model(name="m", solvers=[self.cheap, self.hifi])
        self.problem = build_problem(
            model=self.model, variables={"x": [0, 10]}, fixed_inputs={"z": 1},
            constants={"k": 2}, objectives={"f": "y*k", "g": "c"}, ineq_constraints={"h": "w-5"},
        )

    def test_model_keeps_position_name_and_original(self):
        surrogate = build_solver(name="surrogate", inputs=["z", "x"], outputs=["w", "y"],
                                 solver_fn=lambda x: x)
        model = self.model.replace_solver("hifi", surrogate)
        self.assertEqual(model.name, "m")
        self.assertEqual([s.name for s in model.solvers], ["cheap", "surrogate"])
        self.assertIs(model.solver_for_output("y"), surrogate)
        self.assertIs(self.model.solver_for_output("y"), self.hifi)

    def test_interfaces_must_match(self):
        cases = {
            "inputs": build_solver(name="s", inputs=["x"], outputs=["y", "w"], solver_fn=Mock()),
            "outputs": build_solver(name="s", inputs=["x", "z"], outputs=["y"], solver_fn=Mock()),
        }
        for label, solver in cases.items():
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, f"same {label}"):
                self.model.replace_solver("hifi", solver)
        with self.assertRaisesRegex(ValueError, "not declared"):
            self.model.replace_solver("missing", self.hifi)
        with self.assertRaises(TypeError):
            self.model.replace_solver("hifi", Mock())
        # The new name must still be unique within the model.
        clash = build_solver(name="cheap", inputs=["x", "z"], outputs=["y", "w"], solver_fn=Mock())
        with self.assertRaises(ValueError):
            self.model.replace_solver("hifi", clash)

    def test_problem_uses_the_replacement_with_the_same_formulation(self):
        predict = Mock(side_effect=lambda x: np.column_stack((10*x[:, 1], x[:, 0])))
        surrogate = build_solver(name="surrogate", inputs=["z", "x"], outputs=["y", "w"],
                                 solver_fn=predict)
        problem = self.problem.replace_solver("hifi", surrogate)
        self.assertIsNot(problem, self.problem)
        self.assertEqual(problem.targets, self.problem.targets)
        self.assertEqual(problem.constants, self.problem.constants)
        self.assertEqual([s.name for s in problem.solvers_for_target("f")], ["surrogate"])

        log = Log()
        candidate = Candidate(problem, {"x": 3})
        Evaluator(problem, log=log).evaluate([candidate])
        # The replacement receives inputs in its own declared order (z, x).
        np.testing.assert_allclose(predict.call_args.args[0], [[1, 3]])
        self.assertEqual(candidate.objectives, {"f": 60.0, "g": 6.0})
        self.assertEqual(candidate.ineq_constraints, {"h": -4.0})
        self.assertEqual(set(log.stats()), {"cheap", "surrogate"})

        # Candidates of the original problem cannot be mixed with the new one.
        with self.assertRaisesRegex(ValueError, "different problem"):
            Evaluator(problem).evaluate([Candidate(self.problem, {"x": 3})])


if __name__ == "__main__":
    unittest.main()
