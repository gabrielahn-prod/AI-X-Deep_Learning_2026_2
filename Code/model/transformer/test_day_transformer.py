"""Synthetic checks for day_transformer.py; no project data, no training run.

python Code/model/transformer/test_day_transformer.py -v   (from the repository root)
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day_transformer as dt  # noqa: E402

SIZES = [35, 60, 1273]  # training-period dictionaries of the design (§4.2.1)


def day(n, n_ops=30, cancels=0, seed=0, unlabelled=1):
    g = torch.Generator().manual_seed(seed)
    y_c = torch.zeros(n, dtype=torch.long)
    y_c[:cancels] = 1
    labelled = torch.ones(n, dtype=torch.bool)
    labelled[n - unlabelled:] = False
    return {"date": f"2024-01-{seed + 1:02d}", "cat": torch.randint(2, 30, (n, 3), generator=g),
            "ops": torch.randn(n, n_ops, generator=g), "wx": torch.randn(n, 26, generator=g),
            "t": torch.sort(torch.randint(360, 1400, (n,), generator=g).float()).values,
            "y_cancel": y_c, "y_delay": torch.zeros(n, dtype=torch.long), "labelled": labelled, "id": np.arange(n)}


def model(n_ops=30, **kw):
    torch.manual_seed(0)
    return dt.DayEncoder(SIZES, n_ops, 26, **kw).eval()


class DayTransformerTests(unittest.TestCase):
    def test_parameter_count_matches_design(self):
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(count(model(49)), 225_051)  # design §8.4 with all 49 ops features
        self.assertEqual(count(model(30)), 225_051 - 19 * dt.D_OPS)  # confirmed only: 19 fewer ops inputs
        self.assertEqual(count(dt.DayEncoder(SIZES, 30, 33)), 225_051 - 19 * dt.D_OPS + 7 * dt.D_WX)  # + 7 warnings

    def test_padding_does_not_change_a_days_outputs(self):
        m, short, long = model(), day(5, seed=1), day(9, seed=2)
        alone, padded = m(dt.collate([short])), m(dt.collate([short, long]))
        for a, b in zip(alone[:2], padded[:2]):
            torch.testing.assert_close(a[0], b[0, :5], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(alone[2][0], padded[2][0], atol=1e-5, rtol=1e-4)

    def test_film_starts_as_identity(self):
        batch = dt.collate([day(7, seed=3)])
        with_film, without = model(film=True), model(film=False)
        for a, b in zip(with_film(batch), without(batch)):
            torch.testing.assert_close(a, b)

    def test_unidirectional_hides_later_flights(self):
        d = day(6, seed=4)
        changed = {**d, "ops": d["ops"].clone()}
        changed["ops"][5] += 10.0  # the latest flight
        m = model(unidirectional=True)
        for k in (0, 1):  # cancel and delay logits
            a, b = m(dt.collate([d]))[k][0], m(dt.collate([changed]))[k][0]
            torch.testing.assert_close(a[:5], b[:5])
        self.assertFalse(torch.allclose(model()(dt.collate([d]))[0][0, :5], model()(dt.collate([changed]))[0][0, :5]))

    def test_id_dropout_rates_and_new_airline_drops_flight(self):
        torch.manual_seed(0)
        cat = torch.randint(2, 30, (64, 500, 3))
        pad = torch.zeros(64, 500, dtype=torch.bool)
        pad[:, 400:] = True
        out = dt.id_dropout(cat, pad)
        unk = out[~pad] == dt.UNK
        self.assertAlmostEqual(unk[:, 0].float().mean().item(), dt.AIRLINE_ID_DROPOUT, delta=0.005)
        self.assertAlmostEqual(unk[:, 1].float().mean().item(), dt.AIRPORT_ID_DROPOUT, delta=0.005)
        expected = 1 - (1 - dt.FLIGHT_ID_DROPOUT) * (1 - dt.AIRLINE_ID_DROPOUT)
        self.assertAlmostEqual(unk[:, 2].float().mean().item(), expected, delta=0.005)
        self.assertTrue(unk[unk[:, 0], 2].all())  # dropped airline -> flight number dropped as well
        torch.testing.assert_close(out[pad], cat[pad])  # padding untouched

    def test_unknown_airlines_are_not_one_airline(self):
        airline = torch.tensor([[4, 4, dt.UNK, dt.UNK, 5, 0]])
        pad = torch.tensor([[False] * 5 + [True]])
        same = dt.same_airline(airline, pad)[0]
        self.assertTrue(same[0, 1])
        self.assertFalse(same[2, 3])
        self.assertFalse(same[2, 2])
        self.assertFalse(same[0, 4])
        self.assertFalse(same[5].any())

    def test_time_buckets(self):
        t = torch.tensor([[600.0, 400.0, 510.0, 540.0, 590.0, 614.0, 615.0, 650.0, 700.0, 800.0]])
        b = dt.time_buckets(t)[0]
        # Row 1 + k is flight k; the gaps from 600 are 0, -200, -90, -60, -10, 14, 15, 50, 100, 200.
        self.assertEqual(b[1, 1:].tolist(), [4, 0, 1, 2, 4, 4, 5, 6, 7, 8])
        self.assertEqual(b[2, 1:].tolist(), [8, 4, 7, 7, 8, 8, 8, 8, 8, 8])  # from 400
        self.assertEqual(b[0].tolist(), [dt.N_BUCKETS - 1] * 11)  # [DAY] row

    def test_loss_ignores_padding_and_unlabelled_flights(self):
        batch = dt.collate([day(6, cancels=2, seed=5), day(4, seed=6)])
        m = model()
        z_c, z_d, c_hat = m(batch)
        base = dt.loss_fn(m, (z_c, z_d, c_hat), batch)
        hidden = batch["pad_mask"] | batch["label_mask"]
        z_c2, z_d2 = z_c.clone(), z_d.clone()
        z_c2[hidden] += 50.0
        z_d2[hidden] -= 50.0
        torch.testing.assert_close(dt.loss_fn(m, (z_c2, z_d2, c_hat), batch), base)

    def test_batches_hold_two_or_three_storm_days(self):
        days = [day(20, cancels=dt.STORM_CANCELS if i % 10 == 0 else 0, seed=i, unlabelled=0) for i in range(100)]
        out = list(dt.batches(days, np.random.default_rng(0)))
        self.assertEqual(len(out), int(np.ceil(100 / dt.BATCH_DAYS)))
        for batch in out:
            self.assertEqual(len(batch), dt.BATCH_DAYS)
            storms = sum(int(d["y_cancel"].sum()) >= dt.STORM_CANCELS for d in batch)
            self.assertIn(storms, (2, 3))

    def test_temperature_and_platt(self):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(20000, generator=g)
        target = (torch.rand(20000, generator=g) < torch.sigmoid(logits)).float()
        scale, _ = dt.fit_scale(3 * logits, target)
        self.assertAlmostEqual(scale, 1 / 3, delta=0.03)
        scale, bias = dt.fit_scale(logits + 2, target, intercept=True)
        self.assertAlmostEqual(scale, 1.0, delta=0.1)
        self.assertAlmostEqual(bias, -2.0, delta=0.15)

    def test_evaluate_uses_cancel_delay_on_time_order(self):
        y = np.array([0, 1, 2, 0, 2, 1, 0, 0] * 30)
        p = np.tile([[0.05, 0.25, 0.70]], (len(y), 1))
        p[y == 2] = [0.7, 0.2, 0.1]
        dates = np.repeat([f"2024-02-{d:02d}" for d in range(1, 11)], 24)
        out = dt.evaluate(p, y, dates, {d: 0.0 for d in set(dates)}, np.random.default_rng(0))
        self.assertEqual(out["ap_cancel"], 1.0)
        self.assertEqual(out["flights"], len(y))
        self.assertEqual(out["recall_cancel_top5pct"], round(int(0.05 * len(y)) / (y == 2).sum(), 4))

    def test_alert_thresholds_from_validation_pr_curve(self):
        p = 1 - 0.04 * np.arange(1, 21)  # 20 flights ranked by p_cancel
        cancelled = np.isin(np.arange(20), [0, 1, 2, 8, 11])  # 5 cancellations at ranks 1, 2, 3, 9, 12
        alerts = dt.pick_alerts(p, cancelled)
        self.assertEqual(alerts["유력"], p[5])  # lowest cut with precision >= 0.5: 3 of the top 6
        self.assertEqual(alerts["주의"], p[8])  # highest cut with recall >= 0.8: 4 of 5 by rank 9
        # When 유력 already reaches the recall target, 주의 is not set above it.
        clamped = dt.pick_alerts(p, np.isin(np.arange(20), [0, 1, 3, 4, 19]))
        self.assertEqual(clamped["주의"], clamped["유력"])
        self.assertEqual(dt.pick_alerts(p, np.zeros(20, bool)), dt.ALERTS)  # nothing to learn from

    def test_base_rate_shrinks_group_rates(self):
        train = pd.DataFrame({"airline_code": ["7C"] * 10 + ["KE"] * 10, "t": [600] * 20,
                              "schd_date": ["2024-01-05"] * 20, "labelled": True,
                              "y_cancel": [1] * 5 + [0] * 15, "y_delay": [0] * 20})
        rows = pd.DataFrame({"airline_code": ["7C", "OZ"], "t": [630, 600], "schd_date": ["2025-01-09"] * 2})
        p = dt.base_rate(train, rows)
        self.assertAlmostEqual(p[0, 0], (5 + 10 * 0.25) / (10 + 10))  # 7C, 10 h, January
        self.assertAlmostEqual(p[1, 0], 0.25)  # unseen group: overall rate
        np.testing.assert_allclose(p.sum(1), 1.0)

    def test_forecast_gap_keeps_only_its_flag(self):
        n = 4
        df = pd.DataFrame({"airline_code": ["7C"] * n, "counterpart_airport_code": ["GMP"] * n,
                           "flight_number": ["7C1", "7C2", "7C3", "7C4"], "schd_date": ["2024-01-01"] * n,
                           "t": [600, 700, 800, 900], "y_cancel": 0, "y_delay": 0, "labelled": True, "id": range(n),
                           "plan_minute": [600, 700, 800, 900], "wx_tmp": [0.0, 10.0, 20.0, 0.0],
                           "wx_pop": [0.0, 0.3, 0.6, 0.0], "wx_missing": [0, 0, 0, 1], "warn_wind": 1})
        prep = dt.Prep(df.iloc[:3], ["plan_minute"], ["wx_tmp", "wx_pop", "wx_missing", "warn_wind"])
        wx = prep.days(df)[0]["wx"]
        self.assertEqual(wx[3].tolist(), [0.0, 0.0, 1.0, 1.0])  # the warning flag is not a forecast value
        self.assertAlmostEqual(wx[0, 0].item(), -1.0)  # an observed 0 °C stays a standardised value

    def test_batches_never_repeat_a_day(self):
        days = [day(5, cancels=dt.STORM_CANCELS if i < 4 else 0, seed=i, unlabelled=0) for i in range(4)]
        days += [day(5, seed=i, unlabelled=0) for i in range(4, 40)]
        for batch in dt.batches(days, np.random.default_rng(1)):
            self.assertEqual(len({b["date"] + str(b["t"].tolist()) for b in batch}), len(batch))

    def test_results_without_head_c_are_standard_json(self):
        y = np.array([0, 1] * 20)
        p = np.tile([[0.01, 0.5, 0.49]], (40, 1))
        dates = np.repeat([f"2024-03-{d:02d}" for d in range(1, 5)], 10)
        out = dt.evaluate(p, y, dates, {}, np.random.default_rng(0))  # no cancellations, no head C
        self.assertIsNone(dt.clean(out)["ap_cancel"])
        json.dumps(dt.clean(out), allow_nan=False)

    def test_final_run_saves_a_checkpoint_that_loads_safely(self):
        import argparse
        import tempfile
        rng = np.random.default_rng(0)
        n = 20 * 5
        df = pd.DataFrame({"schd_date": np.repeat([f"2024-01-{d:02d}" for d in range(1, 21)], 5),
                           "airline_code": rng.choice(["7C", "KE"], n), "counterpart_airport_code": "GMP",
                           "flight_number": [f"F{i % 7}" for i in range(n)], "t": np.tile([400, 600, 800, 1000, 1200], 20),
                           "y_cancel": (rng.random(n) < 0.05).astype(int), "y_delay": (rng.random(n) < 0.3).astype(int),
                           "labelled": True, "id": [f"id{i}" for i in range(n)], "mask": "False",
                           "plan_minute": np.tile([400, 600, 800, 1000, 1200], 20), "wx_tmp": rng.normal(10, 5, n),
                           "wx_missing": 0})
        df.loc[df["y_cancel"] == 1, "y_delay"] = 0
        args = argparse.Namespace(no_film=False, no_attn_bias=False, no_day_head=False, no_flight_emb=False,
                                  unidirectional=False)
        with tempfile.TemporaryDirectory(dir=dt.OUT.parent) as tmp:
            ref = Path(tmp) / "main.json"
            ref.write_text(json.dumps({"epochs_planned": 4, "folds": {"main": {
                "best_epoch": 2, "alerts": {"thresholds": {"주의": 0.08, "유력": 0.4}},
                "calibration": {"method": "temperature", "cancel_scale_bias": [0.5, 0.0], "delay_scale_bias": [0.9, 0.0]}}}}))
            ckpt = dt.run_final(df, ["plan_minute"], ["wx_tmp", "wx_missing"], args, "cpu", ref)
            torch.save(ckpt, Path(tmp) / "final.pt")
            loaded = torch.load(Path(tmp) / "final.pt", weights_only=True)
        self.assertEqual(loaded["epochs"], 2)
        self.assertEqual(loaded["alerts"]["유력"], 0.4)
        prep = dt.Prep.from_state(loaded["prep"])
        m = dt.DayEncoder(loaded["model"]["sizes"], 1, 2).eval()
        m.load_state_dict(loaded["state_dict"])
        before, after = dt.Prep(df, ["plan_minute"], ["wx_tmp", "wx_missing"]).days(df), prep.days(df)
        for a, b in zip(before, after):
            for k in ("cat", "ops", "wx"):
                torch.testing.assert_close(a[k], b[k])

    def test_bootstrap_skips_draws_without_cancellations(self):
        # Cancellations on one day of ten, ranked perfectly: AP is 1 in every draw that holds that day; about a third
        # of the draws miss it and must not count as AP = 0.
        y = np.zeros(100, dtype=int)
        y[:3] = 2
        p = np.tile([[0.05, 0.25, 0.70]], (100, 1))
        p[:3] = [0.7, 0.2, 0.1]
        dates = np.repeat([f"2024-02-{d:02d}" for d in range(1, 11)], 10)
        out = dt.evaluate(p, y, dates, {d: 0.0 for d in set(dates)}, np.random.default_rng(0))
        self.assertEqual(out["ci95"]["ap_cancel"], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
