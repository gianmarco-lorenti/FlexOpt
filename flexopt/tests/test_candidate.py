"""Construction and independent evaluation state of individual candidates."""
import copy
import unittest

from flexopt import Candidate
from flexopt.build import build_problem


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.problem = build_problem(variables={"x": [0, 10]}, objectives={"f": "x+1"})

    def test_variables_are_copied_and_results_are_independent(self):
        variables = {"x": 2}
        a = Candidate(self.problem, variables)
        b = Candidate(self.problem, variables)
        variables["x"] = 9
        self.assertEqual(a.variables, {"x": 2.0})
        a._store_results("outputs", {"f": 3.0})
        self.assertEqual(a.evaluated["outputs"], {"f"})
        self.assertEqual(a.evaluated["objectives"], set())
        self.assertEqual(a.objectives, {})
        self.assertEqual(b.outputs, {})
        self.assertTrue(all(not names for names in b.evaluated.values()))

    def test_variable_names_and_scalar_values_are_validated(self):
        for variables in ({}, {"x": 2, "extra": 3}):
            with self.subTest(variables=variables), self.assertRaises(ValueError):
                Candidate(self.problem, variables)
        for variables in ([2], {"x": [2]}, {"x": "2"}):
            with self.subTest(variables=variables), self.assertRaises(TypeError):
                Candidate(self.problem, variables)
        with self.assertRaises(TypeError):
            Candidate(None, {"x": 2})

    def test_deepcopy_preserves_problem_binding_and_independent_results(self):
        a = Candidate(self.problem, {"x": 2})
        a._store_results("objectives", {"f": 3})
        evaluator_state = copy.deepcopy({"problem": self.problem, "candidates": [a]})
        clone = evaluator_state["candidates"][0]
        self.assertIs(clone.problem, evaluator_state["problem"])
        clone._store_results("outputs", {"f": 3})
        self.assertEqual(a.outputs, {})


if __name__ == "__main__":
    unittest.main()
