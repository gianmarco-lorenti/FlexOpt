"""Request translation and compatibility with the unchanged pyhet wrapper."""
import unittest
from unittest.mock import Mock

import numpy as np

from flexopt import Archive, Log
from flexopt.build import build_model, build_problem, build_solver
from flexopt.integrations import build

try:
    from pyheterogeneous.core.evaluator import HeterogeneousExpensiveEvaluator
    from pyheterogeneous.core.problem import HeterogeneousExpensiveProblem
    from pyheterogeneous.core.scheduler import SynchronousScheduler
except ImportError as exc:  # pyheterogeneous is not a dependency of flexopt
    raise unittest.SkipTest(f"pyheterogeneous is not installed: {exc}") from exc
from pymoo.core.population import Population


F0, F1, G0, G1 = ("F", 0), ("F", 1), ("G", 0), ("G", 1)


class PyheterogeneousTests(unittest.TestCase):
    def setUp(self):
        self.mass = Mock(side_effect=lambda x: x*2)
        self.em = Mock(side_effect=lambda x: np.column_stack((10*x[:, 1]+x[:, 0], x[:, 1])) )
        self.problem = build_problem(
            model=build_model(name="motor", solvers=[
                build_solver(name="mass", inputs=["x"], outputs=["m"], solver_fn=self.mass),
                build_solver(name="em", inputs=["z", "x"], outputs=["T", "TR"], solver_fn=self.em),
            ]),
            variables={"x": [0, 10]}, fixed_inputs={"z": 5},
            objectives={"cost": "m", "torque": "-T"},
            ineq_constraints={"ripple": "TR/T-0.2", "geometry": "x-z"},
        )
        self.X = np.array([[2.], [4.]])

    def test_registry_full_request_and_metadata(self):
        adapter = build(self.problem, "pyheterogeneous")
        out = adapter.evaluate(self.X)
        self.assertEqual((adapter.n_var, adapter.n_obj, adapter.n_ieq_constr), (1, 2, 2))
        np.testing.assert_array_equal(adapter.xl, [0])
        np.testing.assert_array_equal(adapter.xu, [10])
        np.testing.assert_allclose(out["F"], [[4, -25], [8, -45]])
        np.testing.assert_allclose(out["G"], [[2/25-0.2, -3], [4/45-0.2, -1]])
        self.assertEqual(set(out), {"F", "G", F0, F1, G0, G1})
        self.mass.assert_called_once()
        self.em.assert_called_once()
        np.testing.assert_array_equal(self.em.call_args.args[0], [[5, 2], [5, 4]])

    def test_partial_response_contains_only_requested_tuple_keys(self):
        archive = Archive(self.problem)
        adapter = build(self.problem, "pyheterogeneous", archive=archive, use_cache=True)
        adapter.evaluate(self.X)
        out = adapter.evaluate(self.X, targets=[F1])
        self.assertEqual(set(out), {"F", "G", F1})
        np.testing.assert_array_equal(out[F1], [[-25], [-45]])
        self.assertTrue(np.isinf(out["F"][:, 0]).all())
        self.assertTrue(np.isinf(out["G"]).all())
        self.mass.assert_called_once()
        self.em.assert_called_once()

    def test_cache_reuses_outputs_for_a_later_formula_only(self):
        archive, log = Archive(self.problem), Log()
        adapter = build(self.problem, "pyheterogeneous", archive=archive, use_cache=True, log=log)
        adapter.evaluate(self.X, targets=F1)
        candidate = archive.get({"x": 2})
        self.assertEqual(candidate.evaluated["outputs"], {"T", "TR"})
        self.assertEqual(candidate.evaluated["ineq_constraints"], set())
        out = adapter.evaluate(self.X, targets=G0)
        self.em.assert_called_once()
        self.mass.assert_not_called()
        self.assertEqual(candidate.evaluated["ineq_constraints"], {"ripple"})
        self.assertEqual(log.stats()["em"]["points"], 2)
        self.assertEqual(log.stats()["em"]["calls"], 1)
        np.testing.assert_allclose(out["G"][:, 0], [2/25-0.2, 4/45-0.2])

    def test_without_cache_each_request_creates_fresh_candidates(self):
        archive = Archive(self.problem)
        adapter = build(self.problem, "pyheterogeneous", archive=archive, use_cache=False)
        adapter.evaluate(self.X, targets=F1)
        adapter.evaluate(self.X, targets=G0)
        self.assertEqual(self.em.call_count, 2)
        self.assertEqual(len(archive), 4)
        first, _, latest, _ = list(archive)
        self.assertIsNot(first, latest)
        self.assertEqual(first.objectives, {"torque": -25})
        self.assertEqual(latest.ineq_constraints, {"ripple": 2/25-0.2})
        self.assertIs(archive.get({"x": 2}), latest)

    def test_cache_without_explicit_archive_creates_one(self):
        adapter = build(self.problem, "pyheterogeneous", use_cache=True)
        adapter.evaluate(self.X, targets=F1)
        adapter.evaluate(self.X, targets=G0)
        self.assertEqual(len(adapter.archive), 2)
        self.em.assert_called_once()

    def test_duplicate_rows_reuse_candidate_only_when_use_cache_is_true(self):
        duplicates = np.array([[2.], [2.]])
        adapter = build(self.problem, "pyheterogeneous", archive=Archive(self.problem), use_cache=True)
        out = adapter.evaluate(duplicates, targets=[F0, F0])
        np.testing.assert_array_equal(self.mass.call_args.args[0], [[2.]])
        np.testing.assert_array_equal(out["F"][:, 0], [4, 4])
        self.mass.reset_mock()
        build(self.problem, "pyheterogeneous").evaluate(duplicates, targets=F0)
        np.testing.assert_array_equal(self.mass.call_args.args[0], duplicates)

    def test_mixed_cached_rows_are_batched_only_where_results_are_missing(self):
        adapter = build(self.problem, "pyheterogeneous", archive=Archive(self.problem), use_cache=True)
        adapter.evaluate(self.X[:1], targets=F0)
        adapter.evaluate(self.X[1:], targets=F1)
        self.mass.reset_mock()
        self.em.reset_mock()
        adapter.evaluate(self.X, targets=[F0, G0])
        np.testing.assert_array_equal(self.mass.call_args.args[0], [[4.]])
        np.testing.assert_array_equal(self.em.call_args.args[0], [[5., 2.]])

    def test_analytical_constraint_does_not_execute_solvers(self):
        out = build(self.problem, "pyheterogeneous").evaluate(self.X, targets=G1)
        np.testing.assert_array_equal(out["G"][:, 1], [-3, -1])
        self.mass.assert_not_called()
        self.em.assert_not_called()

    def test_empty_requests_and_empty_batches(self):
        adapter = build(self.problem, "pyheterogeneous")
        out = adapter.evaluate(self.X, targets=[])
        self.assertEqual(set(out), {"F", "G"})
        self.assertTrue(np.isinf(out["F"]).all())
        empty = adapter.evaluate(np.empty((0, 1)), targets=[F0])
        self.assertEqual(empty["F"].shape, (0, 2))
        self.assertEqual(empty[F0].shape, (0, 1))
        self.mass.assert_not_called()
        self.em.assert_not_called()

    def test_one_dimensional_input_and_pymoo_keywords_return_dictionary(self):
        out = build(self.problem, "pyheterogeneous").evaluate(
            [2.], targets=F0, return_as_dictionary=False, return_values_of=["H"],
        )
        self.assertEqual(set(out), {"F", "G", F0})
        self.assertEqual(out["F"][0], 4)

    def test_invalid_requests_are_rejected_before_solver_execution(self):
        adapter = build(self.problem, "pyheterogeneous")
        for targets in ([('F', 2)], [('G', -1)], [('H', 0)], [('F', '0')], ['F0']):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                adapter.evaluate(self.X, targets=targets)
        with self.assertRaises(TypeError):
            adapter.evaluate(self.X, targets="F0")
        with self.assertRaises(ValueError):
            adapter.evaluate(np.zeros((2, 2)), targets=F0)
        self.mass.assert_not_called()
        self.em.assert_not_called()

    def test_archive_binding_and_unsupported_equalities(self):
        other = build_problem(variables={"x": [0, 10]}, objectives={"f": "x"})
        with self.assertRaisesRegex(ValueError, "different problem"):
            build(self.problem, "pyheterogeneous", archive=Archive(other), use_cache=True)
        with self.assertRaises(TypeError):
            build(self.problem, "pyheterogeneous", archive=True)
        with self.assertRaises(TypeError):
            build(self.problem, "pyheterogeneous", use_cache="false")
        equality = build_problem(
            variables={"x": [0, 10]}, objectives={"f": "x"}, eq_constraints={"h": "x-1"},
        )
        with self.assertRaisesRegex(ValueError, "equality constraints"):
            build(equality, "pyheterogeneous")

    def test_unchanged_wrapper_and_scheduler_accept_adapter(self):
        log = Log()
        adapter = build(self.problem, "pyheterogeneous", archive=Archive(self.problem), use_cache=True, log=log)
        wrapped = HeterogeneousExpensiveProblem(
            adapter, [[F0, 1.], [F1, 3.], [G0, 3.], [G1, 0.1]],
            blocks=[[1, 2]], cache=False,
        )
        scheduler = SynchronousScheduler()
        evaluator = HeterogeneousExpensiveEvaluator(
            scheduler, set_of_solutions="batch", target_values="batch",
        )
        pop = Population.new(X=self.X)
        evaluator.eval(wrapped, pop, targets=[F1], evaluate_values_of=[F1], skip_already_evaluated=True)
        np.testing.assert_array_equal(pop.get("F")[:, 1], [-25, -45])
        self.assertEqual(pop[0].evaluated, {F1})
        # The wrapper expands its block. This remains a pyhet decision; both
        # requested-by-wrapper formulas are present on the cached candidates.
        self.em.assert_called_once()
        evaluator.eval(wrapped, pop, targets=[G0], evaluate_values_of=[G0], skip_already_evaluated=True)
        self.em.assert_called_once()
        self.assertEqual(pop[0].evaluated, {F1, G0})
        np.testing.assert_allclose(pop.get("G")[:, 0], [2/25-0.2, 4/45-0.2])
        self.assertEqual(log.stats()["em"]["calls"], 1)
        # Estimated budget belongs to pyhet: two target requests still cost
        # 12 units there, even though FlexOpt executed one physical batch.
        self.assertEqual(scheduler.time(), 12.)


if __name__ == "__main__":
    unittest.main()
