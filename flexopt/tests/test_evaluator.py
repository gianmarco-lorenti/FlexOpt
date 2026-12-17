"""Partial evaluation state, solver batches and reuse on individual candidates."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from flexopt import Candidate, Evaluator, Log, evaluate
from flexopt.build import build_problem, build_solver, build_model
from flexopt.integrations.pymoo import build as build_pymoo


class SelectiveEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def mass(x):
            self.calls.append("mass")
            return np.column_stack((x[:, 0], 2*x[:, 0]))

        def em(x):
            self.calls.append("em")
            return np.column_stack((10*x[:, 0], x[:, 0]))

        self.mass = Mock(side_effect=mass)
        self.em = Mock(side_effect=em)
        self.unused = Mock(side_effect=lambda x: x[:, :1] + 100)
        model = build_model(name="motor", solvers=[
            build_solver(name="mass", inputs=["x"], outputs=["m_Cu", "m_mag"], solver_fn=self.mass),
            build_solver(name="em", inputs=["x"], outputs=["T", "TR"], solver_fn=self.em),
            build_solver(name="unused", inputs=["z"], outputs=["extra"], solver_fn=self.unused),
        ])
        self.problem = build_problem(
            model=model, variables={"x": [1, 10]}, fixed_inputs={"z": 5},
            constants={"price": 3},
            objectives={"cost": "price*m_Cu+m_mag", "torque": "-T"},
            ineq_constraints={"ripple": "TR/T-0.2", "geometry": "x-z"},
            eq_constraints={"balance": "m_Cu-TR", "constant": "price-3"},
        )
        self.candidates = [Candidate(self.problem, {"x": x}) for x in (2, 4)]
        self.evaluator = Evaluator(self.problem)

    def assert_no_solver_calls(self):
        for fn in (self.mass, self.em, self.unused):
            fn.assert_not_called()

    def matrix(self, category):
        return [list(getattr(candidate, category).values()) for candidate in self.candidates]

    def test_full_evaluation_and_pymoo_results(self):
        result = self.evaluator.evaluate(self.candidates)
        self.assertIs(result[0], self.candidates[0])
        np.testing.assert_allclose(self.matrix("objectives"), [[10, -20], [20, -40]])
        np.testing.assert_allclose(self.matrix("ineq_constraints"), [[-0.1, -3], [-0.1, -1]])
        np.testing.assert_allclose(self.matrix("eq_constraints"), [[0, 0], [0, 0]])
        for candidate in result:
            self.assertEqual(set(candidate.outputs), {"m_Cu", "m_mag", "T", "TR", "extra"})
            for category, names in candidate.evaluated.items():
                self.assertEqual(names, set(getattr(candidate, category)))
        for fn in (self.mass, self.em, self.unused):
            fn.assert_called_once()
        out = build_pymoo(self.problem).evaluate(np.array([[2], [4]]), return_as_dictionary=True)
        np.testing.assert_allclose(out["F"], self.matrix("objectives"))
        np.testing.assert_allclose(out["G"], self.matrix("ineq_constraints"))
        np.testing.assert_allclose(out["H"], self.matrix("eq_constraints"))
        np.testing.assert_allclose(out["inputs"], [[2, 5], [4, 5]])
        np.testing.assert_allclose(out["outputs"], [[2, 4, 20, 2, 105], [4, 8, 40, 4, 105]])

    def test_single_target_saves_all_solver_outputs_but_no_other_formulas(self):
        self.evaluator.evaluate(self.candidates, targets=["torque"])
        self.em.assert_called_once()
        self.mass.assert_not_called()
        self.unused.assert_not_called()
        for candidate in self.candidates:
            self.assertEqual(candidate.evaluated, {
                "outputs": {"T", "TR"}, "objectives": {"torque"},
                "ineq_constraints": set(), "eq_constraints": set(),
            })
            self.assertEqual(candidate.ineq_constraints, {})
            self.assertEqual(candidate.eq_constraints, {})

    def test_later_target_reuses_outputs_and_does_not_repeat_solver(self):
        self.evaluator.evaluate(self.candidates, targets=["torque"])
        self.evaluator.evaluate(self.candidates, targets=["ripple"])
        self.em.assert_called_once()
        np.testing.assert_allclose(self.matrix("ineq_constraints"), [[-0.1], [-0.1]])
        for candidate in self.candidates:
            self.assertEqual(candidate.evaluated["ineq_constraints"], {"ripple"})

    def test_repeated_targets_skip_solvers_and_expression_engine(self):
        with unittest.mock.patch.object(
            self.evaluator.expression_engine, "evaluate",
            wraps=self.evaluator.expression_engine.evaluate,
        ) as expressions:
            self.evaluator.evaluate(self.candidates, targets=["torque", "torque", "ripple"])
            self.evaluator.evaluate(self.candidates, targets=["ripple", "torque"])
        self.em.assert_called_once()
        self.assertEqual(expressions.call_count, 2)

    def test_batches_exclude_candidates_with_results_and_keep_rows_aligned(self):
        a, b = self.candidates
        c = Candidate(self.problem, {"x": 6})
        self.evaluator.evaluate([a], targets=["cost"])
        self.evaluator.evaluate([b], targets=["torque"])
        self.mass.reset_mock()
        self.em.reset_mock()
        result = self.evaluator.evaluate([c, b, a], targets=["cost", "ripple"])
        np.testing.assert_array_equal(self.mass.call_args.args[0], [[6], [4]])
        np.testing.assert_array_equal(self.em.call_args.args[0], [[6], [2]])
        self.mass.assert_called_once()
        self.em.assert_called_once()
        self.assertEqual([candidate.objectives["cost"] for candidate in result], [30, 20, 10])
        for candidate in result:
            self.assertAlmostEqual(candidate.ineq_constraints["ripple"], -0.1)
        self.assertNotIn("torque", a.objectives)
        self.assertNotIn("torque", c.objectives)

    def test_formula_using_two_solvers_waits_for_missing_outputs(self):
        self.evaluator.evaluate(self.candidates, targets=["cost"])
        self.evaluator.evaluate(self.candidates, targets=["balance"])
        self.mass.assert_called_once()
        self.em.assert_called_once()
        np.testing.assert_allclose(self.matrix("eq_constraints"), [[0], [0]])
        self.assertEqual(self.candidates[0].objectives, {"cost": 10})

    def test_request_order_preserves_solver_and_expression_declaration_order(self):
        self.evaluator.evaluate(self.candidates, targets=["torque", "cost", "cost"])
        self.assertEqual(self.calls, ["mass", "em"])
        self.assertEqual(tuple(self.candidates[0].objectives), ("cost", "torque"))

    def test_analytical_and_constant_targets_run_no_solver(self):
        evaluate(self.problem, self.candidates, targets=["geometry", "constant"])
        self.assert_no_solver_calls()
        self.assertEqual(self.candidates[0].ineq_constraints, {"geometry": -3})
        self.assertEqual(self.candidates[1].ineq_constraints, {"geometry": -1})
        for candidate in self.candidates:
            self.assertEqual(candidate.eq_constraints, {"constant": 0})
            self.assertEqual(candidate.outputs, {})
            self.assertEqual(candidate.objectives, {})

    def test_empty_request_and_empty_candidate_list_run_nothing(self):
        self.evaluator.evaluate(self.candidates, targets=[])
        self.assertEqual(self.evaluator.evaluate([]), [])
        self.assert_no_solver_calls()
        for candidate in self.candidates:
            self.assertTrue(all(not names for names in candidate.evaluated.values()))

    def test_same_candidate_object_enters_batch_only_once(self):
        a = self.candidates[0]
        result = self.evaluator.evaluate([a, a], targets=["cost"])
        np.testing.assert_array_equal(self.mass.call_args.args[0], [[2]])
        self.assertIs(result[0], a)
        self.assertIs(result[1], a)

    def test_invalid_requests_fail_before_any_solver_call(self):
        with self.assertRaisesRegex(ValueError, "Unknown targets: missing"):
            self.evaluator.evaluate(self.candidates, targets=["cost", "missing"])
        for targets in ("cost", 1, [1], ("cost", None)):
            with self.subTest(targets=targets), self.assertRaises(TypeError):
                self.evaluator.evaluate(self.candidates, targets=targets)
        with self.assertRaises(TypeError):
            self.evaluator.evaluate([self.candidates[0], {}], targets=["cost"])
        other = build_problem(variables={"x": [1, 10]}, objectives={"f": "x"})
        with self.assertRaisesRegex(ValueError, "different problem"):
            self.evaluator.evaluate([self.candidates[0], Candidate(other, {"x": 2})])
        self.assert_no_solver_calls()

    def test_failed_solver_does_not_mark_its_outputs_or_targets_evaluated(self):
        self.mass.side_effect = lambda x: np.zeros((1, 1))
        with self.assertRaisesRegex(ValueError, "Solver 'mass' returned shape"):
            self.evaluator.evaluate(self.candidates, targets=["cost"])
        for candidate in self.candidates:
            self.assertEqual(candidate.outputs, {})
            self.assertTrue(all(not names for names in candidate.evaluated.values()))

    def test_failed_expression_keeps_outputs_for_retry_without_marking_target(self):
        with unittest.mock.patch.object(
            self.evaluator.expression_engine, "evaluate", side_effect=ValueError("formula failed"),
        ):
            with self.assertRaisesRegex(ValueError, "formula failed"):
                self.evaluator.evaluate(self.candidates, targets=["cost"])
        self.assertEqual(self.candidates[0].evaluated["outputs"], {"m_Cu", "m_mag"})
        self.assertEqual(self.candidates[0].evaluated["objectives"], set())
        self.evaluator.evaluate(self.candidates, targets=["cost"])
        self.mass.assert_called_once()

    def test_pymoo_accepts_empty_input_batch(self):
        out = {}
        build_pymoo(self.problem)._evaluate(np.empty((0, 1)), out)
        self.assertEqual(out["F"].shape, (0, 2))
        self.assertEqual(out["G"].shape, (0, 2))
        self.assertEqual(out["H"].shape, (0, 2))
        self.assertEqual(out["inputs"].shape, (0, 2))
        self.assertEqual(out["outputs"].shape, (0, 5))
        self.assert_no_solver_calls()

    def test_log_measures_solver_calls_only_and_reuse_adds_no_record(self):
        log = Log()
        evaluator = Evaluator(self.problem, log=log)
        with patch("flexopt.core.evaluation.evaluator.perf_counter", side_effect=[10.0, 10.25]):
            evaluator.evaluate(self.candidates, targets=["torque"])
            evaluator.evaluate(self.candidates, targets=["ripple", "geometry"])
        self.assertEqual(log.records, [{
            "solver": "em", "n_points": 2, "elapsed_s": 0.25, "error": None, "request_id": 0,
        }])
        self.em.assert_called_once()
        self.assertEqual(len(log.requests), 2)
        self.assertEqual(log.requests[1]["solvers"]["em"], {
            "requested_points": 2, "executed_points": 0, "reused_points": 2,
            "duplicate_points": 0, "pending_points": 0})

    def test_log_records_only_rows_actually_sent_to_each_solver(self):
        log = Log()
        evaluator = Evaluator(self.problem, log=log)
        evaluator.evaluate(self.candidates[:1], targets=["cost"])
        evaluator.evaluate(self.candidates, targets=["cost"])
        self.assertEqual([record["n_points"] for record in log.records], [1, 1])
        self.assertEqual(log.stats()["mass"]["points"], 2)
        self.assertEqual(log.requests[1]["solvers"]["mass"], {
            "requested_points": 2, "executed_points": 1, "reused_points": 1,
            "duplicate_points": 0, "pending_points": 0})

    def test_solver_error_is_logged_and_original_exception_is_reraised(self):
        log = Log()
        error = RuntimeError("solver failed")
        self.em.side_effect = error
        with patch("flexopt.core.evaluation.evaluator.perf_counter", side_effect=[10.0, 10.5]):
            with self.assertRaises(RuntimeError) as caught:
                Evaluator(self.problem, log=log).evaluate(self.candidates, targets=["torque"])
        self.assertIs(caught.exception, error)
        self.assertEqual(log.records, [{
            "solver": "em", "n_points": 2, "elapsed_s": 0.5,
            "error": "RuntimeError: solver failed",
            "request_id": 0,
        }])
        for candidate in self.candidates:
            self.assertEqual(candidate.evaluated["outputs"], set())

    def test_failed_request_does_not_count_later_solvers_as_executed(self):
        log = Log()
        self.mass.side_effect = RuntimeError("failed")
        with self.assertRaises(RuntimeError):
            Evaluator(self.problem, log=log).evaluate(self.candidates, targets=["cost", "torque"])
        counts = log.requests[0]["solvers"]
        self.assertEqual(counts["mass"]["executed_points"], 2)
        self.assertEqual(counts["em"]["executed_points"], 0)
        self.assertEqual(counts["em"]["pending_points"], 2)
        self.assertEqual(log.requests[0]["error"], "RuntimeError: failed")

    def test_duplicate_pending_candidates_are_not_reported_as_cached(self):
        log = Log()
        candidate = self.candidates[0]
        Evaluator(self.problem, log=log).evaluate([candidate, candidate], targets=["cost"])
        self.assertEqual(log.requests[0]["solvers"]["mass"], {
            "requested_points": 2, "executed_points": 1, "reused_points": 0,
            "duplicate_points": 1, "pending_points": 0})

    def test_invalid_solver_output_is_logged_as_a_failed_call(self):
        log = Log()
        self.mass.side_effect = lambda x: np.zeros((1, 1))
        with self.assertRaisesRegex(ValueError, "returned shape"):
            Evaluator(self.problem, log=log).evaluate(self.candidates, targets=["cost"])
        self.assertEqual(len(log.records), 1)
        self.assertIn("ValueError: Solver 'mass' returned shape", log.records[0]["error"])

    def test_analytical_targets_have_no_solver_log_and_public_helper_accepts_log(self):
        log = Log()
        evaluate(self.problem, self.candidates, targets=["geometry"], log=log)
        self.assertEqual(log.records, [])
        self.assertEqual(log.requests[0]["solvers"], {})
        evaluate(self.problem, self.candidates, targets=["cost"], log=log)
        self.assertEqual(len(log.records), 1)
        self.assertEqual(log.records[0]["solver"], "mass")
        with self.assertRaises(TypeError):
            Evaluator(self.problem, log=[])


if __name__ == "__main__":
    unittest.main()
