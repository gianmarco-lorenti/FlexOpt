"""Lightweight solver records and aggregate measured costs."""
import unittest

from flexopt import Log


class LogTests(unittest.TestCase):
    def test_records_and_stats_include_successful_and_failed_calls(self):
        log = Log()
        log.record("mass", 5, 0.25)
        log.record("em", 2, 1.0)
        log.record("mass", 3, 0.5, error="RuntimeError: failed")
        self.assertEqual(log.records[0], {
            "solver": "mass", "n_points": 5, "elapsed_s": 0.25, "error": None, "request_id": None,
        })
        self.assertEqual(log.stats(), {
            "mass": {"calls": 2, "points": 8, "wall_time_sec": 0.75},
            "em": {"calls": 1, "points": 2, "wall_time_sec": 1.0},
        })
        self.assertEqual(log.records[2]["error"], "RuntimeError: failed")
        for record in log.records:
            self.assertEqual(set(record), {"solver", "n_points", "elapsed_s", "error", "request_id"})

    def test_requests_are_linked_to_actual_calls_and_clear_resets_both(self):
        log = Log()
        request_id = log.begin_request(5, 5, ["cost"], {"mass": {
            "requested_points": 5, "reused_points": 2, "duplicate_points": 0, "pending_points": 3}})
        log.record("mass", 3, .5, request_id=request_id)
        log.finish_request(request_id)
        self.assertEqual(log.records[0]["request_id"], request_id)
        self.assertEqual(log.requests[0]["solvers"]["mass"], {
            "requested_points": 5, "reused_points": 2, "duplicate_points": 0,
            "executed_points": 3, "pending_points": 0})
        self.assertEqual(log.stats(), {"mass": {"calls": 1, "points": 3, "wall_time_sec": .5}})
        log.clear()
        self.assertEqual(log.records, [])
        self.assertEqual(log.requests, [])

    def test_logs_are_independent_and_stats_are_fresh_snapshots(self):
        first, second = Log(), Log()
        first.record("s", 1, 0.5)
        snapshot = first.stats()
        snapshot["s"]["calls"] = 100
        self.assertEqual(first.stats()["s"]["calls"], 1)
        self.assertEqual(second.records, [])
        first.clear()
        self.assertEqual(first.records, [])
        self.assertEqual(first.stats(), {})

    def test_select_solver_names_and_metrics(self):
        log = Log()
        log.record("mass", 5, 0.25)
        log.record("em", 2, 1.0)
        self.assertEqual(log.stats("mass", metrics="calls"), {"mass": {"calls": 1}})
        self.assertEqual(log.stats(["em", "unused"], metrics=["points", "wall_time_sec"]), {
            "em": {"points": 2, "wall_time_sec": 1.0},
            "unused": {"points": 0, "wall_time_sec": 0.0},
        })
        self.assertEqual(log.stats([], metrics="calls"), {})
        with self.assertRaisesRegex(ValueError, "Unknown metrics: invalid"):
            log.stats(metrics=["invalid"])
        with self.assertRaises(TypeError):
            log.stats([1])
        with self.assertRaises(TypeError):
            log.stats(metrics=[None])


if __name__ == "__main__":
    unittest.main()
