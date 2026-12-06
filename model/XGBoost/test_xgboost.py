"""Leakage boundaries, missing values, probabilities and artifact round trip."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import XGBoost as xb


def flight_rows(dates):
    rows = []
    for i, day in enumerate(dates):
        state = ["on_time", "on_time", "delayed", "cancelled"][i % 4]
        rows.append({"id": str(i), "schd_date": day, "direction": "departure", "flight_number": f"F{i % 8}",
                     "airline_code": "AL", "counterpart_airport_code": "GMP", "schd_time": "12:00",
                     "mask": "False", "status": state,
                     "delay_min": "" if state == "cancelled" else "25" if state == "delayed" else "10"})
    return pd.DataFrame(rows)


def save_fixture(directory, rows, values=None):
    flights, inputs = directory / "flights.csv", directory / "inputs.csv.gz"
    rows.to_csv(flights, index=False)
    table = pd.DataFrame({"id": rows.id, "plan_minute": np.arange(len(rows)) if values is None else values})
    table.to_csv(inputs, index=False)
    return flights, inputs


class XGBoostTests(unittest.TestCase):
    def test_exact_fifteen_and_early_flights_remain_regression_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = flight_rows(["2023-01-01"] * 5)
            rows.loc[0, "delay_min"] = "15"
            rows.loc[1, "delay_min"] = "-5"
            rows.loc[2, "delay_min"] = ""  # trustworthy class, unavailable minutes
            rows.loc[4, ["mask", "status", "delay_min"]] = ["True", "", ""]
            frame = xb.load_data(*save_fixture(Path(tmp), rows), ["plan_minute"]).set_index("id")
            self.assertEqual(frame.loc["0", "delay_minutes"], 15)
            self.assertEqual(frame.loc["1", "delay_minutes"], 0)
            self.assertEqual(frame.loc["0", "y"], 0)
            self.assertTrue(frame.loc["2", "operated"])
            self.assertFalse(frame.loc["2", "regression_labelled"])
            self.assertTrue(np.isnan(frame.loc["3", "delay_minutes"]))
            self.assertFalse(frame.loc["4", "labelled"])
            self.assertEqual(len(frame), 5)
            self.assertFalse(frame.scored.any())  # masked share >= 10%

    def test_mismatched_and_duplicate_ids_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = flight_rows(["2023-01-01"] * 4)
            flights, inputs = save_fixture(Path(tmp), rows)
            pd.DataFrame({"id": ["wrong"], "plan_minute": [0]}).to_csv(inputs, index=False)
            with self.assertRaisesRegex(ValueError, "ID sets differ"):
                xb.load_data(flights, inputs, ["plan_minute"])
            rows.loc[1, "id"] = rows.loc[0, "id"]
            save_fixture(Path(tmp), rows)
            with self.assertRaisesRegex(ValueError, "unique"):
                xb.load_data(flights, inputs, ["plan_minute"])

    def test_sparse_numeric_zero_is_explicit_and_nan_is_missing(self):
        frame = pd.DataFrame({"number": [0.0, np.nan, 12.0], "airline_code": ["AL"] * 3,
                              "counterpart_airport_code": ["GMP"] * 3, "flight_number": ["F1"] * 3,
                              "weekday": ["1"] * 3})
        encoder = xb.FeatureEncoder(["number"]).fit(frame)
        matrix = encoder.transform(frame)
        self.assertEqual(matrix[0, 0], 0)
        self.assertIn(0, matrix.indices[matrix.indptr[0]:matrix.indptr[1]])
        self.assertTrue(np.isnan(matrix[1, 0]))
        self.assertEqual(matrix[2, 0], 12)

    def test_unknown_and_missing_categories_are_distinct_and_vocab_train_only(self):
        train = pd.DataFrame({"number": [0], "airline_code": ["AL"], "counterpart_airport_code": ["GMP"],
                              "flight_number": ["F1"], "weekday": ["1"]})
        encoder = xb.FeatureEncoder(["number"]).fit(train)
        test = pd.concat([train, train], ignore_index=True)
        test["airline_code"] = ["NEW", ""]
        matrix = encoder.transform(test).toarray()
        names = encoder.names()
        self.assertEqual(matrix[0, names.index("airline_code___UNKNOWN__")], 1)
        self.assertEqual(matrix[1, names.index("airline_code___MISSING__")], 1)
        self.assertNotIn("value:NEW", encoder.categories[0])
        restored = xb.FeatureEncoder.from_state(json.loads(json.dumps(encoder.state())))
        np.testing.assert_equal(matrix, restored.transform(test).toarray())

    def test_probability_composition(self):
        p = xb.compose_probabilities([0.1, 1, 0], [0.4, 1, 0])
        np.testing.assert_allclose(p[0], [0.1, 0.36, 0.54])
        np.testing.assert_allclose(p.sum(1), 1)
        with self.assertRaises(ValueError):
            xb.compose_probabilities([1.2], [0.4])

    def test_no_outcome_columns_enter_feature_groups(self):
        args = xb.parser().parse_args(["--with-proposed", "--with-warnings"])
        features = [c for group in xb.feature_groups(args).values() for c in group]
        self.assertTrue({"actual_time", "status", "delay_min", "cause", "mask"}.isdisjoint(features))
        self.assertEqual(len(features), 75)  # 49 ops minus 7 weekday one-hots + 26 weather + 7 warnings
        args.drop_group = ["weather", "propagation"]
        remaining = [c for group in xb.feature_groups(args).values() for c in group]
        self.assertNotIn("wx_wsd", remaining)
        self.assertNotIn("fl_delay_28d", remaining)
        self.assertNotIn("pair_ground_min", remaining)

    def test_evaluation_uses_only_scored_labels(self):
        frame = pd.DataFrame({"y": [0, 1, 2, -1], "scored": [True, True, True, False],
                              "operated": [True, True, False, False], "regression_labelled": [True, True, False, False],
                              "delay_minutes": [15, 20, np.nan, np.nan], "schd_date": ["2026-11-01"] * 4})
        p = np.array([[0.01, 0.01, 0.98], [0.01, 0.98, 0.01], [0.98, 0.01, 0.01], [1, 0, 0]])
        score = xb.evaluate(frame, p, np.array([0.01, 0.99, 0.5, 0.5]), np.array([15, 20, 1000, 1000]))
        self.assertEqual(score["ap_cancel"], 1)
        self.assertEqual(score["accuracy"], 1)
        self.assertEqual(score["macro_f1"], 1)
        self.assertEqual(score["confusion_matrix"]["counts"], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(score["ap_delay_conditional"], 1)
        self.assertEqual(score["flights"], 3)
        self.assertEqual(score["minutes_operated"]["n"], 2)
        self.assertEqual(score["minutes_operated"]["mae"], 0)
        self.assertEqual(score["minutes_delayed_over_15min"]["n"], 1)
        self.assertAlmostEqual(score["day_cancel"]["mae_expected"], 0)

    def test_split_audit_reports_missing_november_and_source_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = flight_rows(["2025-01-11", "2025-01-12", "2026-01-01", "2026-11-20"])
            frame = xb.load_data(*save_fixture(Path(tmp), rows), ["plan_minute"])
            self.assertFalse(frame.loc[frame.schd_date.eq("2025-01-11"), "scored"].item())
            args = xb.parser().parse_args(["--split-mode", "date"])
            parts = xb.split_data(frame, args)
            self.assertEqual(len(parts["train"]), 2)
            self.assertEqual(len(parts["valid"]), 1)
            audit = xb.dataset_audit(frame, parts, ["plan_minute"], args)
            self.assertIn("2026-11-30", audit["partitions"]["test"]["missing_dates"])
            self.assertEqual(audit["partitions"]["train"]["excluded_days"][0]["date"], "2025-01-11")

    def test_default_ratio_split_is_chronological_and_keeps_days_together(self):
        dates = np.repeat(pd.date_range("2023-01-01", periods=20).strftime("%Y-%m-%d"), 8)
        frame = pd.DataFrame({"id": np.arange(len(dates)), "schd_date": dates})
        args = xb.parser().parse_args([])
        parts = xb.split_data(frame.sample(frac=1, random_state=4), args)
        self.assertEqual([len(p) for p in parts.values()], [112, 24, 24])
        self.assertEqual(set(pd.concat(parts.values()).id), set(frame.id))
        self.assertLess(parts["train"].schd_date.max(), parts["valid"].schd_date.min())
        self.assertLess(parts["valid"].schd_date.max(), parts["test"].schd_date.min())
        self.assertTrue(set(parts["train"].id).isdisjoint(parts["valid"].id))
        self.assertTrue(set(parts["valid"].id).isdisjoint(parts["test"].id))
        description = xb.split_description(parts, args)
        self.assertAlmostEqual(description["partitions"]["train"]["actual_ratio"], 0.7)
        self.assertEqual(description["partitions"]["test"]["role"], "final_inference_holdout")

    def test_ratio_split_uses_row_counts_not_equal_day_counts(self):
        counts = [2] * 6 + [10] * 8
        dates = pd.date_range("2023-01-01", periods=len(counts)).strftime("%Y-%m-%d")
        frame = pd.DataFrame({"schd_date": np.repeat(dates, counts)})
        args = xb.parser().parse_args([])
        parts = xb.split_data(frame, args)
        self.assertLessEqual(abs(len(parts["train"]) / len(frame) - 0.7), max(counts) / len(frame))
        for left, right in (("train", "valid"), ("valid", "test")):
            self.assertTrue(set(parts[left].schd_date).isdisjoint(parts[right].schd_date))
        with self.assertRaisesRegex(ValueError, "three service days"):
            xb.split_data(frame.iloc[:2], args)
        args.train_ratio, args.valid_ratio = 0.9, 0.2
        with self.assertRaisesRegex(ValueError, "positive"):
            xb.split_data(frame, args)
        args = xb.parser().parse_args(["--valid-start", "2026-01-01"])
        with self.assertRaisesRegex(ValueError, "split-mode date"):
            xb.split_data(frame, args)

    def test_three_model_training_and_saved_inference_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rows = flight_rows(np.repeat(pd.date_range("2023-01-01", periods=20).strftime("%Y-%m-%d"), 8))
            flights, inputs = save_fixture(directory, rows)
            frame = xb.load_data(flights, inputs, ["plan_minute"])
            args = xb.parser().parse_args(["--n-estimators", "4", "--early-stopping-rounds", "2", "--n-jobs", "1",
                                          "--output-dir", str(directory), "--run-name", "trained"])
            parts = xb.split_data(frame, args)
            with contextlib.redirect_stdout(io.StringIO()):
                xb.train_run(frame, parts, ["plan_minute"], {}, args)
            result = json.loads((directory / "trained/results.json").read_text())
            self.assertEqual(len(result["selection_history"]["cancel"]), 3)
            self.assertEqual(len(result["selection_history"]["delay"]), 3)
            self.assertEqual(result["selection_history"]["cancel"][0]["criterion"], "ap")
            self.assertEqual(result["selection_history"]["cancel"][0]["valid_rows"], 8)
            self.assertEqual(result["selection_history"]["delay"][0]["train_rows"], 84)
            self.assertEqual(result["selection_history"]["minutes"][0]["train_rows"], 84)
            ids = [pd.read_csv(directory / f"trained/{name}_ids.csv.gz") for name in ("train", "valid", "test")]
            self.assertEqual([len(part) for part in ids], [112, 24, 24])
            self.assertTrue(set(ids[0].id).isdisjoint(ids[2].id))
            stage_ids = [pd.read_csv(directory / f"trained/valid_{name}_ids.csv.gz") for name in ("selection", "calibration", "threshold")]
            self.assertEqual([len(stage) for stage in stage_ids], [8, 8, 8])
            self.assertEqual(pd.concat(stage_ids).id.nunique(), 24)
            pred_args = xb.parser().parse_args(["--mode", "predict", "--flights", str(flights), "--inputs", str(inputs),
                "--artifact-dir", str(directory / "trained"), "--output-dir", str(directory), "--run-name", "restored",
                "--n-jobs", "1"])
            with contextlib.redirect_stdout(io.StringIO()):
                xb.prediction_run(pred_args)
            original = pd.read_csv(directory / "trained/test_predictions.csv.gz")
            restored = pd.read_csv(directory / "restored/inference_predictions.csv.gz")
            cols = ["p_cancel", "p_delay", "p_on_time", "expected_delay_minutes_if_operated"]
            np.testing.assert_allclose(original[cols], restored[cols])
            np.testing.assert_allclose(original[["p_cancel", "p_delay", "p_on_time"]].sum(axis=1), 1)
            metrics = json.loads((directory / "restored/inference_metrics.json").read_text())
            self.assertEqual(metrics["prediction_rows"], 24)
            self.assertIn("accuracy", metrics["metrics"])
            self.assertIn("predicted_status", restored.columns)
            self.assertIn("risk_metrics", metrics)
            self.assertIn("flag_cancel", restored.columns)
            self.assertTrue(original.flag_cancel.equals(restored.flag_cancel))
            self.assertTrue(original.flag_delay.equals(restored.flag_delay))
            # Final labels may change scores, but cannot change fitted models,
            # calibrators, candidate selection, or saved operating thresholds.
            changed_parts = {name: part.copy() for name, part in parts.items()}
            changed_parts["test"]["y"] = np.roll(changed_parts["test"].y.to_numpy(), 1)
            args.run_name = "changed_test_labels"
            with contextlib.redirect_stdout(io.StringIO()):
                xb.train_run(frame, changed_parts, ["plan_minute"], {}, args)
            old_state = json.loads((directory / "trained/artifact.json").read_text())
            new_state = json.loads((directory / "changed_test_labels/artifact.json").read_text())
            for field in ("calibration", "risk_thresholds", "validation_stages"):
                self.assertEqual(old_state[field], new_state[field])
            for name in ("cancel", "delay", "minutes"):
                self.assertEqual((directory / f"trained/{name}.ubj").read_bytes(),
                                 (directory / f"changed_test_labels/{name}.ubj").read_bytes())


if __name__ == "__main__":
    unittest.main()
