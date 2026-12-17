"""Exact point lookup and preservation of candidate identity and results."""
import unittest

import numpy as np

from flexopt import Archive, Candidate, Evaluator
from flexopt.build import build_model, build_problem, build_solver


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        model = build_model(name="m", solvers=[build_solver(
            name="s", inputs=["x", "y"], outputs=["a", "b"],
            solver_fn=lambda x: np.column_stack((x[:, 0]+x[:, 1], x[:, 0]-x[:, 1])),
        )])
        self.problem = build_problem(
            model=model, variables={"x": [0, 10], "y": [0, 10]},
            objectives={"sum": "a", "difference": "b"},
        )
        self.archive = Archive(self.problem)

    def test_keys_follow_problem_order_and_distinguish_exact_values(self):
        a = Candidate(self.problem, {"x": 2, "y": 3})
        self.assertIsNone(self.archive.get(a.variables))
        self.archive.add(a)
        self.assertIs(self.archive.get({"y": 3, "x": 2}), a)
        self.assertIsNone(self.archive.get({"x": 3, "y": 2}))
        self.assertIsNone(self.archive.get({"x": np.nextafter(2.0, 3.0), "y": 3}))

    def test_partial_then_complete_results_are_visible_without_reinsertion(self):
        a = Candidate(self.problem, {"x": 2, "y": 3})
        self.archive.add(a)
        evaluator = Evaluator(self.problem)
        evaluator.evaluate([a], targets=["sum"])
        stored = self.archive.get(a.variables)
        self.assertIs(stored, a)
        self.assertEqual(stored.objectives, {"sum": 5})
        evaluator.evaluate([stored])
        self.assertEqual(self.archive.get(a.variables).objectives, {"sum": 5, "difference": -1})
        self.assertEqual(stored.evaluated["objectives"], {"sum", "difference"})

    def test_repeated_points_are_retained_and_lookup_returns_latest(self):
        a = Candidate(self.problem, {"x": 2, "y": 3})
        b = Candidate(self.problem, a.variables)
        self.archive.add(a)
        self.archive.add(a)
        self.assertEqual(len(self.archive), 1)
        self.archive.add(b)
        self.archive.add(a)
        self.assertEqual(list(self.archive), [a, b])
        self.assertIs(self.archive.get(a.variables), b)

    def test_problem_binding_and_input_validation(self):
        other = build_problem(variables={"x": [0, 10]}, objectives={"f": "x"})
        with self.assertRaisesRegex(ValueError, "different problem"):
            self.archive.add(Candidate(other, {"x": 2}))
        with self.assertRaises(TypeError):
            self.archive.add({"x": 2})
        with self.assertRaises(TypeError):
            Archive(None)
        for variables in ({"x": 2}, {"x": 2, "y": 3, "z": 4}):
            with self.subTest(variables=variables), self.assertRaises(ValueError):
                self.archive.get(variables)
        for variables in ([2, 3], {"x": "2", "y": 3}):
            with self.subTest(variables=variables), self.assertRaises(TypeError):
                self.archive.get(variables)

    def test_clear_keeps_problem_and_does_not_erase_candidate_results(self):
        a = Candidate(self.problem, {"x": 2, "y": 3})
        self.archive.add(a)
        Evaluator(self.problem).evaluate([a])
        self.archive.clear()
        self.assertEqual(len(self.archive), 0)
        self.assertEqual(list(self.archive), [])
        self.assertIs(self.archive.problem, self.problem)
        self.assertIsNone(self.archive.get(a.variables))
        self.assertEqual(a.objectives, {"sum": 5, "difference": -1})


if __name__ == "__main__":
    unittest.main()
