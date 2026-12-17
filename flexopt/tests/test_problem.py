"""Solver dependencies derived from objective and constraint expressions."""
import copy
import unittest
from unittest.mock import Mock

from flexopt.build import build_problem, build_solver, build_model


class ProblemDependencyTests(unittest.TestCase):
    def setUp(self):
        self.mass_fn = Mock()
        self.em_fn = Mock()
        self.mass = build_solver(
            name="mass", inputs=["x"], outputs=["m_Cu", "m_mag"],
            solver_fn=self.mass_fn,
        )
        self.em = build_solver(
            name="em", inputs=["x"], outputs=["T", "TR"],
            solver_fn=self.em_fn,
        )
        self.model = build_model(name="motor", solvers=[self.mass, self.em])

    def test_dependencies_are_ordered_deduplicated_and_include_analytic_targets(self):
        problem = build_problem(
            model=self.model, variables={"x": [0, 10]}, constants={"limit": 2},
            objectives={"cost": "11*m_Cu + 55*m_mag", "torque": "-T", "mixed": "T+m_Cu"},
            ineq_constraints={"ripple": "TR/T-0.1", "geometry": "x-limit"},
            eq_constraints={"balance": "m_mag-TR", "constant": "limit-2"},
        )
        self.assertEqual(
            problem.targets,
            ("cost", "torque", "mixed", "ripple", "geometry", "balance", "constant"),
        )
        self.assertIs(problem.targets, problem.targets)
        for name, solvers in (
            ("cost", (self.mass,)), ("torque", (self.em,)),
            ("mixed", (self.mass, self.em)), ("ripple", (self.em,)),
            ("geometry", ()), ("balance", (self.mass, self.em)), ("constant", ()),
        ):
            with self.subTest(target=name):
                self.assertEqual(problem.solvers_for_target(name), solvers)
                self.assertIs(problem.solvers_for_target(name), problem.solvers_for_target(name))
        self.mass_fn.assert_not_called()
        self.em_fn.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Target 'missing' is not declared"):
            problem.solvers_for_target("missing")
        clone = copy.deepcopy(problem)
        self.assertIs(clone.solvers_for_target("cost")[0], clone.model.solvers[0])

    def test_target_names_must_be_unique_across_categories(self):
        for constraints in (
            {"ineq_constraints": {"cost": "T-1"}},
            {"eq_constraints": {"cost": "T-1"}},
            {"ineq_constraints": {"same": "T-1"}, "eq_constraints": {"same": "TR-1"}},
        ):
            with self.subTest(constraints=constraints), self.assertRaises(ValueError):
                build_problem(
                    model=self.model, variables={"x": [0, 10]},
                    objectives={"cost": "m_Cu"}, **constraints,
                )

    def test_unknown_expression_symbols_are_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown symbols: missing"):
            build_problem(
                model=self.model, variables={"x": [0, 10]},
                objectives={"cost": "m_Cu + missing"},
            )


if __name__ == "__main__":
    unittest.main()
