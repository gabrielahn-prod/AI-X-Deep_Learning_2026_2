"""Synthetic checks for the T-60 cohort and checkpoint inference."""

import sys
import unittest
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import departure_t60_transformer as t60


class DepartureT60Tests(unittest.TestCase):
    def test_one_vs_rest_uses_every_labelled_class_for_each_binary_loss(self):
        batch = {"y_cancel": torch.tensor([[1, 0, 0, 0, 0]]), "y_delay": torch.tensor([[0, 1, 0, 1, 0]]),
                 "pad_mask": torch.tensor([[False, False, False, False, True]]),
                 "label_mask": torch.tensor([[False, False, False, True, False]])}
        logits = torch.tensor([[-3.0, 2.0, 1.0, 100.0, 100.0]])
        for name, truth in (("delayed", [0., 1., 0.]), ("on_time", [0., 0., 1.])):
            expected = F.binary_cross_entropy_with_logits(logits[0, :3], torch.tensor(truth))
            torch.testing.assert_close(t60.one_vs_rest_loss(name, None, (logits,), batch), expected)
        expected = t60.dt.cancel_focal_loss(logits[0, :3], torch.tensor([1., 0., 0.]))
        torch.testing.assert_close(t60.one_vs_rest_loss("cancelled", None, (logits,), batch), 5 * expected)

    def test_independent_probabilities_remain_finite_after_normalization(self):
        logits = [torch.tensor([0., -1000. - i]) for i in range(3)]
        p, separate = t60.independent_probabilities(logits, [(1., 0.)] * 3)
        torch.testing.assert_close(torch.from_numpy(p.sum(axis=1)), torch.ones(2))
        torch.testing.assert_close(torch.from_numpy(p[0]), torch.full((3,), 1 / 3))
        torch.testing.assert_close(torch.from_numpy(separate[0]), torch.full((3,), 0.5))
        self.assertGreater(p[1, 0], p[1, 1])

    def test_recent_events_and_departure_backlog_respect_each_cutoff(self):
        columns = ["id", "schd_time", "direction", "delay_min", "actual_time", "status"]
        frame = pd.DataFrame([
            ("early", "06:29", "departure", "", "", "cancelled"),
            ("backlog", "08:00", "departure", "40", "08:40", "delayed"),
            ("arrival", "08:10", "arrival", "19", "08:29", "delayed"),
            ("at_cutoff", "08:30", "arrival", "0", "08:30", "on_time"),
            ("bad_clock", "08:12", "arrival", "0", "08:13", "on_time"),
            ("target", "09:30", "departure", "0", "09:30", "on_time"),
        ], columns=columns).assign(schd_date="2026-01-01", airline_code="KE", labelled=True).set_index("id")
        now = t60.recent_features(frame, event_lag=0)
        lagged = t60.recent_features(frame, event_lag=10)
        self.assertFalse(now.loc["early", "target"])
        self.assertFalse(now.loc["arrival", "target"])
        self.assertTrue(now.loc["target", "target"])
        self.assertEqual(now.loc["target", "cutoff"], pd.Timestamp("2026-01-01 08:30"))
        self.assertEqual(now.loc["target", "t60_arr_30m_count"], 1)
        self.assertEqual(now.loc["target", "t60_arr_30m_rate"], 1)
        self.assertEqual(now.loc["target", "t60_airline_arr_60m_count"], 1)
        self.assertEqual(now.loc["target", "t60_dep_overdue_count_15_60m"], 1)
        self.assertEqual(lagged.loc["target", "t60_arr_30m_count"], 0)
        self.assertTrue(pd.isna(lagged.loc["target", "t60_arr_30m_rate"]))


if __name__ == "__main__":
    unittest.main()
