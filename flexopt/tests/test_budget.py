"""Hard per-solver point limits and their enforcement by the evaluator."""
import unittest
from unittest.mock import Mock

import numpy as np

from flexopt import Archive, Budget, BudgetExceededError, Candidate, Evaluator, Log, evaluate
from flexopt.build import build_model, build_problem, build_solver
from flexopt.integrations.pymoo import build as build_pymoo


class BudgetTests(unittest.TestCase):
    def test_limits_are_validated_and_copied(self):
        limits = {"hifi": 3}
        budget = Budget(limits)
        limits["hifi"] = 100
        self.assertEqual(budget.limits, {"hifi": 3})
        self.assertEqual(budget.used, {"hifi": 0})
        for bad in ({"hifi": -1}, {"hifi": 1.5}, {"hifi": True}, {"": 1}, {1: 1}):
            with self.subTest(limits=bad), self.assertRaises((TypeError, ValueError)):
                Budget(bad)
        with self.assertRaises(TypeError):
            Budget([("hifi", 3)])

    def test_charge_remaining_check_and_reset(self):
        budget = Budget({"hifi": 5})
        budget.charge("hifi", 3)
        budget.charge("cheap", 1000)  # unlimited solvers are not tracked
        self.assertEqual(budget.remaining("hifi"), 2)
        self.assertIsNone(budget.remaining("cheap"))
        self.assertEqual(budget.used, {"hifi": 3})
        budget.check({"hifi": 2, "cheap": 10**9})
        with self.assertRaisesRegex(BudgetExceededError, "'hifi' needs 3 points, 2 left"):
            budget.check({"hifi": 3})
        with self.assertRaises(BudgetExceededError):
            budget.charge("hifi", 3)
        self.assertEqual(budget.used, {"hifi": 3})
        budget.reset()
        self.assertEqual(budget.remaining("hifi"), 5)


class EvaluatorBudgetTests(unittest.TestCase):
    def setUp(self):
        self.hifi = Mock(side_effect=lambda x: np.column_stack((x[:, 0]**2,)))
        self.cheap = Mock(side_effect=lambda x: np.column_stack((2*x[:, 0],)))
        model = build_model(name="m", solvers=[
            build_solver(name="cheap", inputs=["x"], outputs=["c"], solver_fn=self.cheap),
            build_solver(name="hifi", inputs=["x"], outputs=["y"], solver_fn=self.hifi),
        ])
        self.problem = build_problem(
            model=model, variables={"x": [0, 10]},
            objectives={"f": "y", "g": "c"}, ineq_constraints={"geo": "c-15"},
        )

    def candidates(self, *values):
        return [Candidate(self.problem, {"x": x}) for x in values]

    def test_unknown_solver_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown solvers: typo"):
            Evaluator(self.problem, budget=Budget({"typo": 1}))
        with self.assertRaises(TypeError):
            Evaluator(self.problem, budget={"hifi": 1})

    def test_request_that_does_not_fit_is_refused_without_side_effects(self):
        log = Log()
        budget = Budget({"hifi": 2})
        candidates = self.candidates(1, 2, 3)
        with self.assertRaises(BudgetExceededError):
            Evaluator(self.problem, log=log, budget=budget).evaluate(candidates)
        # Not even the unlimited solver runs: the request is refused as a whole.
        self.hifi.assert_not_called()
        self.cheap.assert_not_called()
        self.assertEqual(budget.used, {"hifi": 0})
        self.assertTrue(all(not c.outputs for c in candidates))
        self.assertEqual(log.records, [])
        self.assertIn("BudgetExceededError", log.requests[0]["error"])

    def test_only_executed_points_are_charged(self):
        budget = Budget({"hifi": 3})
        evaluator = Evaluator(self.problem, budget=budget)
        first = self.candidates(1, 2)
        evaluator.evaluate(first)
        self.assertEqual(budget.used, {"hifi": 2})
        # Results already on a candidate are reused, so they cost nothing.
        evaluator.evaluate(first)
        # Only the new point of a mixed request is charged, even if repeated.
        new = self.candidates(3)[0]
        evaluator.evaluate([first[0], new, new])
        self.assertEqual(budget.used, {"hifi": 3})
        self.assertEqual(budget.remaining("hifi"), 0)
        with self.assertRaises(BudgetExceededError):
            evaluator.evaluate(self.candidates(4))

    def test_targets_without_the_limited_solver_are_free(self):
        budget = Budget({"hifi": 0})
        candidates = evaluate(self.problem, self.candidates(1, 9), targets=["g", "geo"],
                              budget=budget)
        self.hifi.assert_not_called()
        self.assertEqual([c.ineq_constraints["geo"] for c in candidates], [-13.0, 3.0])
        with self.assertRaises(BudgetExceededError):
            evaluate(self.problem, candidates, targets=["f"], budget=budget)

    def test_points_of_a_failing_call_are_charged(self):
        self.hifi.side_effect = RuntimeError("solver crashed")
        budget = Budget({"hifi": 5})
        with self.assertRaises(RuntimeError):
            Evaluator(self.problem, budget=budget).evaluate(self.candidates(1, 2))
        self.assertEqual(budget.used, {"hifi": 2})


class PymooBudgetTests(unittest.TestCase):
    def setUp(self):
        self.hifi = Mock(side_effect=lambda x: x[:, :1]**2)
        self.problem = build_problem(
            model=build_model(name="m", solvers=[
                build_solver(name="hifi", inputs=["x"], outputs=["y"], solver_fn=self.hifi)]),
            variables={"x": [0, 10]}, objectives={"f": "y"},
        )

    def test_cache_makes_repeated_points_free_and_overflow_raises(self):
        budget = Budget({"hifi": 3})
        pymoo_problem = build_pymoo(self.problem, use_cache=True, budget=budget)
        pymoo_problem.evaluate(np.array([[1.0], [2.0]]))
        pymoo_problem.evaluate(np.array([[1.0], [2.0], [3.0]]))
        self.assertEqual(budget.used, {"hifi": 3})
        with self.assertRaises(BudgetExceededError):
            pymoo_problem.evaluate(np.array([[4.0]]))
        self.assertEqual(self.hifi.call_count, 2)

    def test_refused_batch_leaves_the_archive_unchanged(self):
        budget = Budget({"hifi": 2})
        pymoo_problem = build_pymoo(self.problem, archive=Archive(self.problem), budget=budget)
        pymoo_problem.evaluate(np.array([[1.0], [2.0]]))
        with self.assertRaises(BudgetExceededError):
            pymoo_problem.evaluate(np.array([[3.0]]))
        self.assertEqual([c.variables["x"] for c in pymoo_problem.archive], [1.0, 2.0])

    def test_repeated_rows_of_one_batch_are_paid_once_with_cache(self):
        budget = Budget({"hifi": 2})
        pymoo_problem = build_pymoo(self.problem, use_cache=True, budget=budget)
        out = pymoo_problem.evaluate(np.array([[1.0], [2.0], [1.0]]))
        np.testing.assert_allclose(out.ravel(), [1, 4, 1])
        self.assertEqual(budget.used, {"hifi": 2})
        self.assertEqual(len(pymoo_problem.archive), 2)

    def test_results_paid_before_a_failure_are_archived(self):
        failing = build_solver(name="late", inputs=["x"], outputs=["z"],
                               solver_fn=Mock(side_effect=RuntimeError("crash")))
        problem = build_problem(
            model=build_model(name="m", solvers=[
                build_solver(name="hifi", inputs=["x"], outputs=["y"], solver_fn=self.hifi),
                failing]),
            variables={"x": [0, 10]}, objectives={"f": "y", "g": "z"},
        )
        pymoo_problem = build_pymoo(problem, archive=Archive(problem))
        with self.assertRaises(RuntimeError):
            pymoo_problem.evaluate(np.array([[3.0]]))
        (candidate,) = pymoo_problem.archive
        self.assertEqual(candidate.outputs, {"y": 9.0})

    def test_without_cache_repeated_points_are_charged(self):
        budget = Budget({"hifi": 3})
        pymoo_problem = build_pymoo(self.problem, budget=budget)
        pymoo_problem.evaluate(np.array([[1.0], [2.0]]))
        with self.assertRaises(BudgetExceededError):
            pymoo_problem.evaluate(np.array([[1.0], [2.0]]))


if __name__ == "__main__":
    unittest.main()
