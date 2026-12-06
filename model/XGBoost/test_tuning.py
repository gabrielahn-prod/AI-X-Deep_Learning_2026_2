import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score

import XGBoost as xb
from prepare_departure_t60 import departure_backlog, recent_airline_arrivals, recent_operations
from risk_metrics import select_threshold


class TuningTests(unittest.TestCase):
    def test_departure_backlog_respects_schedule_and_report_boundaries(self):
        scheduled = np.array(["2026-04-01T11:59", "2026-04-01T12:00", "2026-04-01T12:15",
                              "2026-04-01T12:20", "2026-04-01T12:44", "2026-04-01T12:45",
                              "2026-04-01T12:45", "2026-04-01T12:46"], dtype="datetime64[m]")
        confirmed = np.array(["NaT", "NaT", "2026-04-01T12:59", "2026-04-01T13:00",
                              "2026-04-01T13:02", "2026-04-01T12:45", "NaT", "NaT"],
                             dtype=scheduled.dtype)
        cutoffs = np.array(["2026-04-01T13:00", "2026-04-01T13:01"], dtype=scheduled.dtype)
        np.testing.assert_array_equal(departure_backlog(scheduled, confirmed, cutoffs), [4, 3])
        shifted = confirmed + np.timedelta64(5, "m")
        np.testing.assert_array_equal(departure_backlog(scheduled, shifted, cutoffs), [5, 5])

    def test_recent_operations_respect_cutoff_availability_and_airline(self):
        times = np.array(["2026-04-01T23:00", "2026-04-01T23:01", "2026-04-01T23:30",
                          "2026-04-01T23:56", "2026-04-02T00:00"], dtype="datetime64[m]")
        delayed = np.array([0, 0, 0, 1, 1])
        cutoff = np.array(["2026-04-02T00:00"], dtype="datetime64[m]")
        counts, positive, rate = recent_operations(times, delayed, cutoff, 30)
        np.testing.assert_array_equal(counts, [2])
        np.testing.assert_array_equal(positive, [1])
        np.testing.assert_allclose(rate, [0.5])
        counts, _, rate = recent_operations(times + np.timedelta64(5, "m"), delayed, cutoff, 30)
        np.testing.assert_array_equal(counts, [1])
        np.testing.assert_allclose(rate, [0])
        airline = pd.Series(["B", "B", "B", "A", "A"])
        targets = pd.Series(["A", "B", "C", None])
        counts, rate = recent_airline_arrivals(airline, times, delayed, targets, np.repeat(cutoff, 4))
        np.testing.assert_allclose(counts, [1, 3, 0, np.nan])
        np.testing.assert_allclose(rate, [1, 0, np.nan, np.nan])

    def test_weight_grid_uses_training_counts_and_has_middle_strength(self):
        y = np.r_[np.zeros(100), np.ones(4)]
        self.assertEqual(xb.class_weights(y, "compare"), [1.0, 5.0, 25.0])
        self.assertEqual(xb.class_weights(y, "sqrt"), [5.0])
        self.assertEqual(xb.class_weights(y, "none"), [1.0])

    def test_search_is_reproducible_unique_and_includes_regularisation(self):
        candidates = xb.parameter_candidates(8, 42)
        self.assertEqual(candidates, xb.parameter_candidates(8, 42))
        self.assertEqual(len({tuple(sorted(p.items())) for p in candidates}), 8)
        for name in ("reg_lambda", "reg_alpha", "gamma", "subsample", "colsample_bytree", "max_delta_step"):
            self.assertIn(name, candidates[0])

    def test_middle_validation_stages_have_separate_dates_and_ids(self):
        dates = np.repeat(pd.date_range("2025-01-01", periods=10).strftime("%Y-%m-%d"), 10)
        frame = pd.DataFrame({"id": np.arange(100), "schd_date": dates, "scored": True, "status": "on_time"})
        stages, meta = xb.validation_stages(frame)
        self.assertEqual([len(stage) for stage in stages.values()], [60, 20, 20])
        self.assertLess(meta["selection"]["dates"][1], meta["calibration"]["dates"][0])
        self.assertLess(meta["calibration"]["dates"][1], meta["threshold"]["dates"][0])
        self.assertEqual(pd.concat(stages.values()).id.nunique(), 100)

    def test_alert_budget_and_precision_match_feasible_brute_force_f2(self):
        p = np.linspace(0, 1, 100)
        y = np.zeros(100, dtype=int)
        y[[20, 70, 90, 95, 99]] = 1
        state = select_threshold(p, y, max_alert_share=0.05, min_precision=0.2)
        flag = p >= state["threshold"]
        self.assertLessEqual(flag.mean(), 0.05)
        self.assertGreaterEqual(y[flag].mean(), 0.2)
        candidates = [cut for cut in np.unique(np.r_[p, 0.5]) if 0 < (p >= cut).mean() <= 0.05
                      and y[p >= cut].mean() >= 0.2]
        self.assertAlmostEqual(state["f2"], max(fbeta_score(y, p >= cut, beta=2) for cut in candidates))

    def test_tied_scores_and_no_positives_do_not_break_budget(self):
        state = select_threshold(np.full(100, 0.5), np.tile([0, 1], 50), max_alert_share=0.05)
        self.assertEqual(state["reason"], "no_feasible_threshold")
        self.assertFalse((np.full(100, 0.5) >= state["threshold"]).any())
        state = select_threshold(np.ones(10), np.zeros(10), max_alert_share=0.05)
        self.assertFalse((np.ones(10) >= state["threshold"]).any())

    def test_calibration_cannot_invert_the_learned_risk_order(self):
        probabilities = np.array([0.01, 0.05, 0.8, 0.95])
        state = xb.fit_calibrator(probabilities, np.array([1, 1, 0, 0]), "sigmoid")
        self.assertEqual(state["method"], "none")
        np.testing.assert_array_equal(xb.calibrate(probabilities, state), probabilities)
        state = xb.fit_calibrator(probabilities, np.array([0, 0, 1, 1]), "sigmoid")
        self.assertGreaterEqual(state["slope"], 0)
        self.assertEqual(state["regularisation_c"], 1.0)


if __name__ == "__main__":
    unittest.main()
