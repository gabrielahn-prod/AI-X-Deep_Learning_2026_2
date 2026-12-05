"""Jeju 05:30: cancellation A, delay-if-operated B, delay-minutes-if-operated C.

Spec: https://app.notion.com/p/42adf5f19d288047b79cd5b84d3bbe2d
Run `python Code/model/XGBoost/XGBoost.py --mode check` before training.
Only explicitly listed precomputed features enter the models. Optional T-60
features summarize other flights observed before the target cutoff.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import date as calendar_date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, log_loss, mean_absolute_error, mean_squared_error)
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import ParameterSampler

MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))
from probability_metrics import (EXCLUDED_DAYS, MASKED_SHARE, ap, calibration_bins,
                                 cancellation_by_day, probability_metrics)
from risk_metrics import risk_summary, select_threshold

ROOT = MODEL_ROOT.parents[1]
SPEC = "https://app.notion.com/p/42adf5f19d288047b79cd5b84d3bbe2d"
CATEGORICAL = ["airline_code", "counterpart_airport_code", "flight_number", "weekday"]
STATIC = ["is_departure", "is_international", "plan_minute", "tod_sin", "tod_cos", "doy_sin", "doy_cos"]
CONGESTION = ["ctx_dep_before_30", "ctx_dep_after_30", "ctx_arr_before_30", "ctx_arr_after_30",
              "ctx_all_before_180", "prev_cj_cancel_n", "prev_cj_cancel_rate", "prev_cj_delay_rate",
              "prev_cj_evening_delay_rate"]
PROPAGATION = ["fl_delay_28d", "fl_cancel_28d", "fl_n_28d", "al_delay_28d", "al_cancel_28d",
               "cj_delay_28d", "cj_cancel_28d"]
WEATHER = ["wx_wsd", "wx_wdir_sin", "wx_wdir_cos", "wx_xwind", "wx_along", "wx_tmp", "wx_reh",
           "wx_dew_dep", *[f"wx_pty_{i}" for i in range(5)], *[f"wx_sky_{i}" for i in (1, 3, 4)],
           "wx_pcp", "wx_pop", "wx_sno", "wx_day_max_wsd", "wx_day_max_xwind", "wx_day_pcp",
           "wx_day_sno", "wx_day_rain_hours", "wx_issue_age_h", "wx_missing"]
PROPOSED_STATIC = ["kr_holiday", "kr_block_len", "kr_block_day", "kr_days_to_block", "kr_days_from_block",
                   "foreign_holiday", "foreign_holiday_missing"]
PROPOSED_CONGESTION = ["route_daily_n", "next_alt_gap_min", "next_alt_missing", "gmp_curfew_margin",
                       "gmp_curfew_na", "is_last_of_route"]
INBOUND = ["pair_exists", "pair_ground_min", "al_arr_35_90_n", "al_arr_35_90_delay28", "pair_arr_delay_28d"]
RECENT_OPS = [f"t60_{direction}_{minutes}m_{stat}"
              for direction in ("arr", "dep") for minutes in (30, 60) for stat in ("count", "delayed", "rate")]
RECENT_TRENDS = ["t60_arr_delay_rate_change_30m", "t60_dep_delay_rate_change_30m"]
RECENT_AIRLINE = ["t60_airline_arr_60m_count", "t60_airline_arr_60m_rate"]
DEPARTURE_BACKLOG = "t60_dep_overdue_count_15_60m"
PROPOSED_PROPAGATION = [*INBOUND, "fl_rotation_delay_28d"]
WARNINGS = ["warn_wind", "warn_snow", "warn_rain", "warn_severe", "pre_wind", "pre_snow", "pre_rain"]
FLIGHT_COLUMNS = ["id", "schd_date", "direction", "flight_number", "airline_code", "counterpart_airport_code",
                  "schd_time", "mask", "status", "delay_min"]
MISSING, UNKNOWN = "__MISSING__", "__UNKNOWN__"


def clean(value):
    """Write standard JSON even for undefined AP / empty regression groups."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def feature_groups(args):
    groups = {"static": STATIC.copy(), "congestion": CONGESTION.copy(),
              "propagation": PROPAGATION.copy(), "weather": WEATHER.copy()}
    if args.with_proposed:
        groups["static"] += PROPOSED_STATIC
        groups["congestion"] += PROPOSED_CONGESTION
        groups["propagation"] += PROPOSED_PROPAGATION
    elif args.with_inbound:
        groups["propagation"] += INBOUND
    if args.with_warnings:
        groups["weather"] += WARNINGS
    if args.with_recent_ops:
        groups["congestion"] += RECENT_OPS
    if args.with_recent_trends:
        groups["congestion"] += RECENT_TRENDS
    if args.with_recent_airline:
        groups["propagation"] += RECENT_AIRLINE
    if args.with_departure_backlog:
        groups["congestion"].append(DEPARTURE_BACKLOG)
    if args.extra_month:
        groups["static"] += ["month"]
    return {k: v for k, v in groups.items() if k not in args.drop_group}


def load_data(flights_path, inputs_path, numeric):
    flights = pd.read_csv(flights_path, usecols=FLIGHT_COLUMNS, dtype=str, keep_default_na=False,
                          encoding="utf-8-sig")
    derived = {"month"}
    source_columns = [c for c in numeric if c not in derived]
    inputs = pd.read_csv(inputs_path, usecols=["id", *source_columns], dtype={"id": str})
    for name, frame in (("flights", flights), ("inputs", inputs)):
        if frame["id"].isna().any() or frame["id"].eq("").any() or frame["id"].duplicated().any():
            raise ValueError(f"{name}: id must be nonempty and unique")
    if set(flights.id) != set(inputs.id):
        raise ValueError("Flight and input ID sets differ; use the same common dataset version.")
    df = flights.merge(inputs, on="id", how="left", validate="one_to_one")
    dates = pd.to_datetime(df.schd_date, format="%Y-%m-%d", errors="raise")
    df["weekday"] = dates.dt.dayofweek.astype(str)
    df["month"] = dates.dt.month
    if not df["mask"].isin(["True", "False"]).all():
        raise ValueError("mask must contain only True / False")
    df["masked"] = df["mask"].eq("True")
    if not df.loc[~df.masked, "status"].isin(["on_time", "delayed", "cancelled"]).all():
        raise ValueError("Unmasked flights must have an on_time / delayed / cancelled label")
    df["labelled"] = ~df.masked
    df["y"] = df.status.map({"on_time": 0, "delayed": 1, "cancelled": 2}).fillna(-1).astype(int)
    df.loc[~df.labelled, "y"] = -1
    df["operated"] = df.labelled & df.y.isin([0, 1])
    minutes = pd.to_numeric(df.delay_min.replace("", np.nan), errors="raise")
    # Missing source values include diversions and unreliable times: never reconstruct them from clock times.
    df["delay_minutes"] = minutes.clip(lower=0).where(df.operated & np.isfinite(minutes))
    df["regression_labelled"] = df.operated & df.delay_minutes.notna()
    hm = df.schd_time.str.extract(r"^(\d{2}):(\d{2})$").astype(float)
    if hm.isna().any().any() or not (hm[0].between(0, 23) & hm[1].between(0, 59)).all():
        raise ValueError("schd_time must be a valid HH:MM")
    df["t"] = (hm[0] * 60 + hm[1]).astype(int)
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="raise")
        if np.isinf(df[c]).any():
            raise ValueError(f"Infinite feature: {c}")
    # Use NaN for unavailable values; a real zero remains a real zero.
    if "wx_missing" in df:
        cols = [c for c in numeric if c.startswith("wx_") and c != "wx_missing"]
        df.loc[df.wx_missing.eq(1), cols] = np.nan
    for col, flag, absent in [("pair_ground_min", "pair_exists", 0), ("pair_arr_delay_28d", "pair_exists", 0),
                              ("next_alt_gap_min", "next_alt_missing", 1), ("gmp_curfew_margin", "gmp_curfew_na", 1),
                              ("foreign_holiday", "foreign_holiday_missing", 1)]:
        if col in numeric and flag in df:
            df.loc[df[flag].eq(absent), col] = np.nan
    masked_share = df.groupby("schd_date").masked.mean()
    allowed = set(masked_share.index[masked_share < MASKED_SHARE]) - EXCLUDED_DAYS
    df["scored"] = df.labelled & df.schd_date.isin(allowed)
    return df.sort_values(["schd_date", "t", "id"], kind="stable").reset_index(drop=True)


def split_data(df, args):
    if args.split_mode == "ratio":
        if args.valid_start or args.test_start:
            raise ValueError("--valid-start / --test-start require --split-mode date")
        if not (0 < args.train_ratio < 1 and 0 < args.valid_ratio < 1 and args.train_ratio + args.valid_ratio < 1):
            raise ValueError("Require positive train, validation and final inference shares summing to 1")
        data = df
        for value in (args.train_start, args.test_end):
            if value:
                calendar_date.fromisoformat(value)
        if args.train_start:
            data = data[data.schd_date >= args.train_start]
        if args.test_end:
            data = data[data.schd_date <= args.test_end]
        return day_ratio_split(data, args.train_ratio, args.valid_ratio)
    starts = date_boundaries(args)
    for d in starts:
        pd.to_datetime(d, format="%Y-%m-%d", errors="raise")
    if not (starts[0] < starts[1] < starts[2] <= starts[3]):
        raise ValueError("Require train-start < valid-start < test-start <= test-end")
    d = df.schd_date
    return {"train": df[(d >= starts[0]) & (d < starts[1])].copy(),
            "valid": df[(d >= starts[1]) & (d < starts[2])].copy(),
            "test": df[(d >= starts[2]) & (d <= starts[3])].copy()}


def day_ratio_split(data, first_share, second_share):
    counts = data.groupby("schd_date", sort=True).size()
    if len(counts) < 3:
        raise ValueError("Ratio split needs at least three service days")
    cumulative = counts.cumsum().to_numpy()
    first_days = int(np.argmin(np.abs(cumulative[:-2] - first_share * len(data)))) + 1
    second_days = first_days + int(np.argmin(np.abs(
        cumulative[first_days:-1] - (first_share + second_share) * len(data)))) + 1
    second_start, third_start = counts.index[first_days], counts.index[second_days]
    return {"train": data[data.schd_date < second_start].copy(),
            "valid": data[(data.schd_date >= second_start) & (data.schd_date < third_start)].copy(),
            "test": data[data.schd_date >= third_start].copy()}


def validation_stages(valid):
    """Within the middle 15% only: selection 60%, calibration 20%, thresholds 20%."""
    stages = dict(zip(("selection", "calibration", "threshold"), day_ratio_split(valid, 0.6, 0.2).values()))
    metadata = {name: {"rows": len(frame), "dates": [frame.schd_date.min(), frame.schd_date.max()],
                       "classes_scored": frame.loc[frame.scored, "status"].value_counts().to_dict()}
                for name, frame in stages.items()}
    return stages, metadata


def date_boundaries(args):
    return [args.train_start or "2023-01-01", args.valid_start or "2026-01-01",
            args.test_start or "2026-11-01", args.test_end or "2026-11-30"]


def split_description(parts, args):
    total = sum(len(frame) for frame in parts.values())
    roles = {"train": "training", "valid": "test_for_selection_and_calibration", "test": "final_inference_holdout"}
    requested = [args.train_ratio, args.valid_ratio, 1 - args.train_ratio - args.valid_ratio]
    return {"mode": args.split_mode, "unit": "timetable_rows_grouped_by_service_day",
            "target_ratios": dict(zip(parts, requested)) if args.split_mode == "ratio" else None,
            "partitions": {name: {"role": roles[name], "rows": len(frame),
                "actual_ratio": len(frame) / total if total else 0,
                "actual_dates": [frame.schd_date.min(), frame.schd_date.max()] if len(frame) else None}
                for name, frame in parts.items()}}


def dataset_audit(df, parts, numeric, args):
    recent = args.with_recent_ops or args.with_recent_trends or args.with_recent_airline or args.with_departure_backlog
    report = {"spec": SPEC, "rows": len(df), "date_min": df.schd_date.min(), "date_max": df.schd_date.max(),
              "numeric_features": numeric, "categorical_features": CATEGORICAL,
              "groups": feature_groups(args), "split": split_description(parts, args), "partitions": {},
              "source_limitations": [
                  "Historical timetable snapshots are not verified for every day; see Data/flight build report.",
                  "Precomputed forecasts/histories use the common dataset definitions; this script does not recollect raw sources.",
              ("T-60 features use other flights' recorded events as a proxy for availability."
               if recent else "No same-day actual outcomes are added as predictors."),
              "No verified aircraft links are added as predictors."]}
    if args.split_mode == "date":
        start, valid_start, test_start, end = date_boundaries(args)
        bounds = {"train": (start, str(calendar_date.fromisoformat(valid_start) - timedelta(days=1))),
                  "valid": (valid_start, str(calendar_date.fromisoformat(test_start) - timedelta(days=1))),
                  "test": (test_start, end)}
    else:
        bounds = {name: info["actual_dates"] for name, info in report["split"]["partitions"].items()}
    for name, frame in parts.items():
        expected = pd.date_range(*bounds[name]).strftime("%Y-%m-%d") if bounds[name] else []
        by_day = frame.groupby("schd_date").agg(rows=("id", "size"), masked=("masked", "sum"), scored=("scored", "sum"))
        excluded = []
        for date, row in by_day.iterrows():
            reasons = []
            if date in EXCLUDED_DAYS:
                reasons.append("source_airline_day_missing")
            if row["masked"] / row["rows"] >= MASKED_SHARE:
                reasons.append("masked_share_at_least_10pct")
            if reasons:
                excluded.append({"date": date, "reasons": reasons, "rows": int(row["rows"])})
        report["partitions"][name] = {"requested_dates": bounds[name], "rows": len(frame),
            "labelled": int(frame.labelled.sum()), "masked": int(frame.masked.sum()),
            "regression_labelled": int(frame.regression_labelled.sum()), "scored": int(frame.scored.sum()),
            "classes_labelled": frame.loc[frame.labelled, "status"].value_counts().to_dict(),
            "classes_scored": frame.loc[frame.scored, "status"].value_counts().to_dict(),
            "missing_dates": sorted(set(expected) - set(frame.schd_date)), "excluded_days": excluded,
            "feature_missing_counts": frame[numeric].isna().sum().to_dict()}
    return report


class FeatureEncoder:
    """Training-only one-hot vocabulary with separate missing and unseen columns."""

    def __init__(self, numeric, categories=None):
        self.numeric = list(numeric)
        self.categories = categories

    @staticmethod
    def category_values(df):
        out = pd.DataFrame(index=df.index)
        for c in CATEGORICAL:
            values = df[c].fillna("").astype(str)
            out[c] = ("value:" + values).where(values.ne(""), MISSING)
        return out

    def fit(self, train):
        values = self.category_values(train)
        self.categories = [sorted(set(values[c]) | {MISSING, UNKNOWN}) for c in CATEGORICAL]
        self._make_encoder(values)
        return self

    def _make_encoder(self, values):
        self.onehot = OneHotEncoder(categories=self.categories, handle_unknown="error", sparse_output=True, dtype=np.float32)
        self.onehot.fit(values)

    def transform(self, df):
        values = self.category_values(df)
        for c, cats in zip(CATEGORICAL, self.categories):
            values[c] = values[c].where(values[c].isin(cats), UNKNOWN)
        x = df[self.numeric].to_numpy(dtype=np.float32)
        # CSR(dense) silently drops zeros. XGBoost interprets absent sparse cells
        # as missing, so store EVERY numeric cell, including 0 and NaN explicitly.
        n, width = x.shape
        numeric = sparse.csr_matrix((x.ravel(), np.tile(np.arange(width), n),
                                     np.arange(n + 1, dtype=np.int64) * width), shape=(n, width))
        return sparse.hstack([numeric, self.onehot.transform(values)], format="csr", dtype=np.float32)

    def state(self):
        return {"numeric": self.numeric, "categories": self.categories}

    @classmethod
    def from_state(cls, state):
        encoder = cls(state["numeric"], state["categories"])
        encoder._make_encoder(pd.DataFrame({c: [cats[0]] for c, cats in zip(CATEGORICAL, encoder.categories)}))
        return encoder

    def names(self):
        return self.numeric + self.onehot.get_feature_names_out(CATEGORICAL).tolist()


def compose_probabilities(cancel, delay):
    cancel, delay = np.asarray(cancel), np.asarray(delay)
    p = np.column_stack([cancel, (1 - cancel) * delay, (1 - cancel) * (1 - delay)])
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid class probabilities")
    return p


def fit_calibrator(probability, y, method, regularisation_c=1.0):
    if method == "none" or len(np.unique(y)) < 2:
        return {"method": "none", "reason": "disabled_or_single_class"}
    z = logit(np.clip(probability, 1e-7, 1 - 1e-7)).reshape(-1, 1)
    fitted = LogisticRegression(C=regularisation_c, solver="lbfgs", max_iter=1000).fit(z, y)
    if fitted.coef_[0, 0] < 0:
        return {"method": "none", "reason": "calibration_would_reverse_risk_ranking"}
    return {"method": "sigmoid", "slope": float(fitted.coef_[0, 0]), "intercept": float(fitted.intercept_[0]),
            "regularisation_c": regularisation_c, "rows": len(y), "positives": int(np.asarray(y).sum())}


def calibrate(probability, state):
    if state["method"] == "none":
        return probability
    return expit(state["slope"] * logit(np.clip(probability, 1e-7, 1 - 1e-7)) + state["intercept"])


def evaluate(frame, p, conditional_delay, minutes):
    ok = frame.scored.to_numpy()
    if not ok.any():
        return {"flights": 0, "reason": "no_scored_labels"}
    y = frame.y.to_numpy()[ok]
    probability = p[ok]
    metrics = probability_metrics(probability, y)
    predicted = np.argmax(probability[:, [2, 1, 0]], axis=1)
    metrics.update({"accuracy": float(accuracy_score(y, predicted)),
                    "macro_f1": float(f1_score(y, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
                    "classification_report": classification_report(y, predicted, labels=[0, 1, 2],
                        target_names=["on_time", "delayed", "cancelled"], output_dict=True, zero_division=0),
                    "confusion_matrix": {"labels": ["on_time", "delayed", "cancelled"],
                        "rows": "actual", "columns": "predicted", "counts": confusion_matrix(y, predicted, labels=[0, 1, 2]).tolist()}})
    operated = ok & frame.operated.to_numpy()
    top = np.argsort(-probability[:, 0], kind="stable")[:max(1, int(0.05 * len(y)))]
    metrics.update({"flights": int(ok.sum()), "days": int(frame.loc[ok, "schd_date"].nunique()),
        "ap_delay_conditional": ap(frame.y.to_numpy()[operated] == 1, conditional_delay[operated]),
        "recall_cancel_top5pct": float((y[top] == 2).sum() / max(1, (y == 2).sum())),
        "calibration": {"cancel": calibration_bins(probability[:, 0], y == 2),
                        "delay": calibration_bins(probability[:, 1], y == 1),
                        "delay_conditional": calibration_bins(conditional_delay[operated], frame.y.to_numpy()[operated] == 1)}})
    daily = cancellation_by_day(frame.loc[ok, "schd_date"], probability[:, 0], y == 2)
    metrics["day_cancel"] = {"mae_expected": float((daily.expected - daily.actual).abs().mean()),
                             "rmse_expected": float(np.sqrt(np.mean((daily.expected - daily.actual) ** 2)))}
    for name, eligible in (("operated", ok & frame.regression_labelled.to_numpy()),
                           ("delayed_over_15min", ok & frame.regression_labelled.to_numpy() & frame.delay_minutes.gt(15).to_numpy())):
        metrics[f"minutes_{name}"] = {"n": int(eligible.sum()),
            "mae": float(mean_absolute_error(frame.loc[eligible, "delay_minutes"], minutes[eligible])) if eligible.any() else None,
            "rmse": float(np.sqrt(mean_squared_error(frame.loc[eligible, "delay_minutes"], minutes[eligible]))) if eligible.any() else None}
    return metrics


def baseline(train, rows):
    """Same airline x hour x month shrinkage baseline as the day encoder (m=10)."""
    def keys(frame):
        return [frame.airline_code, frame.t // 60, frame.schd_date.str[5:7]]
    target = pd.MultiIndex.from_arrays(keys(rows))

    def group_mean(frame, values):
        global_mean = float(values.mean())
        g = values.groupby(keys(frame)).agg(["sum", "count"])
        return ((g["sum"] + 10 * global_mean) / (g["count"] + 10)).reindex(target).fillna(global_mean).to_numpy()

    labelled, operated, reg = train[train.labelled], train[train.operated], train[train.regression_labelled]
    pc = group_mean(labelled, labelled.y.eq(2).astype(float))
    pd_ = group_mean(operated, operated.y.eq(1).astype(float))
    minutes = group_mean(reg, reg.delay_minutes)
    return compose_probabilities(pc, pd_), pd_, minutes


def import_xgboost():
    try:
        import xgboost
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt; on macOS, install libomp with `brew install libomp` if the library is missing.") from exc
    return xgboost


def average_precision_metric(y_true, probability):
    return ap(np.asarray(y_true) == 1, probability)


def parameter_candidates(trials, seed):
    base = {"max_depth": 4, "min_child_weight": 5, "learning_rate": 0.05, "subsample": 0.9,
            "colsample_bytree": 0.9, "reg_lambda": 1.0, "reg_alpha": 0.0, "gamma": 0.0, "max_delta_step": 0}
    grid = {"max_depth": [2, 3, 4, 6], "min_child_weight": [1, 5, 20], "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.7, 0.9, 1.0],
            "reg_lambda": [1.0, 5.0, 20.0], "reg_alpha": [0.0, 0.1, 1.0],
            "gamma": [0.0, 0.1, 1.0], "max_delta_step": [0, 1, 5]}
    candidates = [base]
    if trials > 1:
        for sample in ParameterSampler(grid, n_iter=trials, random_state=seed):
            if sample not in candidates:
                candidates.append(sample)
            if len(candidates) >= trials:
                break
    return candidates


def class_weights(y, mode):
    ratio = float((np.asarray(y) == 0).sum() / max(1, (np.asarray(y) == 1).sum()))
    if mode == "none":
        return [1.0]
    if mode == "balanced":
        return [ratio]
    if mode == "sqrt":
        return [math.sqrt(ratio)]
    return list(dict.fromkeys([1.0, math.sqrt(ratio), ratio]))


def fit_models(parts, matrices, args, selection_ids=None, heads=("cancel", "delay", "minutes")):
    xgb = import_xgboost()
    train, valid = parts["train"], parts["valid"]
    models, history = {}, {}
    for name in heads:
        n_trials = (args.delay_trials or args.trials) if name == "delay" else args.trials
        n_estimators = (args.delay_n_estimators or args.n_estimators) if name == "delay" else args.n_estimators
        candidates = parameter_candidates(n_trials, args.seed)
        tr = train.labelled if name == "cancel" else train.operated if name == "delay" else train.regression_labelled
        va = valid.scored & (True if name == "cancel" else valid.operated if name == "delay" else valid.regression_labelled)
        if selection_ids is not None:
            va = va & valid.id.isin(selection_ids)
        yt = train.y.eq(2 if name == "cancel" else 1).astype(int) if name != "minutes" else train.delay_minutes
        yv = valid.y.eq(2 if name == "cancel" else 1).astype(int) if name != "minutes" else valid.delay_minutes
        if not tr.any() or not va.any():
            raise ValueError(f"{name}: no eligible train/validation rows")
        if name != "minutes" and yt[tr].nunique() < 2:
            raise ValueError(f"{name}: training needs both classes")
        if name != "minutes" and yv[va].nunique() < 2:
            raise ValueError(f"{name}: model-selection period needs both classes; extend its date coverage")
        weights = [1.0] if name == "minutes" else class_weights(yt[tr], args.cancel_weight if name == "cancel" else args.delay_weight)
        xt, xv = matrices["train"][tr.to_numpy()], matrices["valid"][va.to_numpy()]
        best_score, best = -np.inf, None
        trials = []
        for i, candidate in enumerate(candidates):
            for weight in weights:
                parameters = {**candidate, "n_estimators": n_estimators, "tree_method": "hist", "n_jobs": args.n_jobs,
                              "random_state": args.seed,
                              "early_stopping_rounds": args.early_stopping_rounds,
                              "objective": "reg:squarederror" if name == "minutes" else "binary:logistic",
                              "eval_metric": args.regression_metric if name == "minutes" else args.selection_metric}
                fit_parameters = dict(parameters)
                if name != "minutes" and args.selection_metric == "ap":
                    fit_parameters.pop("early_stopping_rounds")
                    fit_parameters["eval_metric"] = average_precision_metric
                    fit_parameters["callbacks"] = [xgb.callback.EarlyStopping(rounds=args.early_stopping_rounds,
                        metric_name="average_precision_metric", data_name="validation_0", maximize=True, save_best=True)]
                if name != "minutes":
                    parameters["scale_pos_weight"] = weight
                    fit_parameters["scale_pos_weight"] = weight
                estimator = (xgb.XGBRegressor if name == "minutes" else xgb.XGBClassifier)(**fit_parameters)
                estimator.fit(xt, yt[tr], eval_set=[(xv, yv[va])], verbose=False)
                pred = estimator.predict(xv) if name == "minutes" else estimator.predict_proba(xv)[:, 1]
                if name == "minutes":
                    score = -float(mean_absolute_error(yv[va], np.maximum(0, pred))) if args.regression_metric == "mae" else \
                        -float(np.sqrt(mean_squared_error(yv[va], np.maximum(0, pred))))
                else:
                    score = ap(yv[va], pred) if args.selection_metric == "ap" else -float(log_loss(yv[va], pred, labels=[0, 1]))
                trial = {"candidate": i, "parameters": parameters, "selection_score": score,
                         "best_iteration": int(estimator.best_iteration), "train_rows": int(tr.sum()), "valid_rows": int(va.sum())}
                trial["criterion"] = (args.regression_metric if name == "minutes" else args.selection_metric)
                trials.append(trial)
                print(json.dumps(clean({"model": name, **trial})), flush=True)
                if score > best_score:
                    best_score, best = score, estimator
        models[name] = best
        history[name] = trials
    return models, history


def predict_models(models, matrix, calibrators, delay_columns=None):
    raw_c = models["cancel"].predict_proba(matrix)[:, 1]
    delay_input = matrix if delay_columns is None else matrix[:, delay_columns]
    raw_d = models["delay"].predict_proba(delay_input)[:, 1]
    pc, pd_ = calibrate(raw_c, calibrators["cancel"]), calibrate(raw_d, calibrators["delay"])
    return compose_probabilities(pc, pd_), pd_, np.maximum(0, models["minutes"].predict(matrix)), raw_c, raw_d


def save_predictions(frame, outputs, directory, stem, risk_thresholds=None):
    p, pd_, minutes, raw_c, raw_d = outputs
    pred = frame[["id", "schd_date", "status", "mask", "scored", "delay_minutes"]].copy()
    pred["p_cancel"], pred["p_delay"], pred["p_on_time"] = p.T
    pred["p_delay_if_operated"], pred["expected_delay_minutes_if_operated"] = pd_, minutes
    pred["raw_p_cancel"], pred["raw_p_delay_if_operated"] = raw_c, raw_d
    pred["predicted_status"] = np.asarray(["on_time", "delayed", "cancelled"])[np.argmax(p[:, [2, 1, 0]], axis=1)]
    if risk_thresholds:
        pred["flag_cancel"] = p[:, 0] >= risk_thresholds["cancelled"]["threshold"]
        pred["flag_delay"] = p[:, 1] >= risk_thresholds["delayed"]["threshold"]
    pred.to_csv(directory / f"{stem}_predictions.csv.gz", index=False)
    daily = cancellation_by_day(frame.schd_date, p[:, 0], (frame.y.eq(2) & frame.labelled).astype(int))
    daily = daily.rename(columns={"expected": "expected_all_timetable", "actual": "actual_known_labels"})
    scored = cancellation_by_day(frame.loc[frame.scored, "schd_date"], p[frame.scored, 0], frame.loc[frame.scored, "y"].eq(2).astype(int))
    daily = daily.join(scored.rename(columns={"expected": "expected_scored", "actual": "actual_scored"}))
    daily["masked_flights"] = frame.groupby("schd_date").masked.sum()
    daily.to_csv(directory / f"{stem}_daily.csv", index_label="date")


def train_run(df, parts, numeric, audit, args):
    for name, frame in parts.items():
        if frame.empty:
            raise ValueError(f"Empty {name} partition; inspect --mode check and the date arguments")
    directory = args.output_dir / args.run_name
    if directory.exists():
        raise FileExistsError(f"{directory} already exists; choose another --run-name")
    stages, stage_metadata = validation_stages(parts["valid"])
    print(json.dumps(clean({"validation_stages": stage_metadata}), ensure_ascii=False), flush=True)
    encoder = FeatureEncoder(numeric).fit(parts["train"])
    evaluated = ("valid",) if args.validation_only else ("valid", "test")
    matrices = {k: encoder.transform(parts[k]) for k in ("train", *evaluated)}
    models, history = fit_models(parts, matrices, args, selection_ids=stages["selection"].id)
    valid = parts["valid"]
    calibrators = {}
    for name in ("cancel", "delay"):
        eligible = valid.scored & valid.id.isin(stages["calibration"].id) & (True if name == "cancel" else valid.operated)
        if not eligible.any():
            raise ValueError(f"{name}: no eligible probability-calibration rows")
        raw = models[name].predict_proba(matrices["valid"][eligible.to_numpy()])[:, 1]
        calibrators[name] = fit_calibrator(raw, valid.loc[eligible, "y"].eq(2 if name == "cancel" else 1).astype(int),
                                         args.calibration, args.calibration_c)
    valid_outputs = predict_models(models, matrices["valid"], calibrators)
    threshold_mask = valid.scored & valid.id.isin(stages["threshold"].id)
    thresholds = {label: select_threshold(valid_outputs[0][threshold_mask, column], valid.loc[threshold_mask, "y"].eq(value),
        max_alert_share=args.max_alert_share, min_precision=args.min_alert_precision)
        for label, column, value in (("cancelled", 0, 2), ("delayed", 1, 1))}
    results = {"spec": SPEC, "audit": audit, "selection_history": history, "calibration": calibrators,
               "validation_stages": stage_metadata, "risk_thresholds": thresholds,
               "validation_note": "The middle 15% is split by date into selection/calibration/threshold stages (60/20/20). Final 15% is evaluation-only; all validation metrics are development metrics.",
               "metrics": {}, "risk_metrics": {}, "baseline": {}, "features_after_encoding": len(encoder.names())}
    directory.mkdir(parents=True, exist_ok=False)
    for name in evaluated:
        outputs = valid_outputs if name == "valid" else predict_models(models, matrices[name], calibrators)
        results["metrics"][name] = evaluate(parts[name], *outputs[:3])
        results["risk_metrics"][name] = risk_summary(parts[name], outputs[0], thresholds)
        results["baseline"][name] = evaluate(parts[name], *baseline(parts["train"], parts[name]))
        save_predictions(parts[name], outputs, directory, name, thresholds)
    artifact = {"spec": SPEC, "encoder": encoder.state(), "calibration": calibrators,
                "schema_version": 2, "risk_thresholds": thresholds, "validation_stages": stage_metadata,
                "training_settings": {"selection_metric": args.selection_metric, "regression_metric": args.regression_metric,
                    "cancel_weight": args.cancel_weight, "delay_weight": args.delay_weight, "trials": args.trials,
                    "delay_trials": args.delay_trials or args.trials,
                    "seed": args.seed, "max_alert_share": args.max_alert_share, "min_alert_precision": args.min_alert_precision,
                    "calibration_c": args.calibration_c},
                "split": split_description(parts, args),
                "groups": feature_groups(args), "xgboost_version": import_xgboost().__version__,
                "models": {name: {"file": f"{name}.ubj", "best_iteration": int(model.best_iteration)} for name, model in models.items()}}
    for name, model in models.items():
        model.save_model(directory / f"{name}.ubj")
        gain = model.get_booster().get_score(importance_type="gain")
        names = encoder.names()
        pd.DataFrame([{"feature": names[int(k[1:])], "gain": v} for k, v in gain.items()],
                     columns=["feature", "gain"]).sort_values("gain", ascending=False).to_csv(directory / f"{name}_importance.csv", index=False)
    for name, frame in parts.items():
        frame[["id", "schd_date"]].to_csv(directory / f"{name}_ids.csv.gz", index=False)
    for name, frame in stages.items():
        frame[["id", "schd_date"]].to_csv(directory / f"valid_{name}_ids.csv.gz", index=False)
    write_json(directory / "artifact.json", artifact)
    write_json(directory / "results.json", results)
    last_partition = evaluated[-1]
    print(json.dumps(clean({"saved": str(directory), last_partition: results["metrics"][last_partition]}),
                     ensure_ascii=False), flush=True)


def load_model_bundle(directory, state, n_jobs):
    xgb = import_xgboost()
    models = {}
    for name, info in state["models"].items():
        model = xgb.XGBRegressor() if name == "minutes" else xgb.XGBClassifier()
        model.load_model(directory / info["file"])
        model.set_params(n_jobs=n_jobs)
        models[name] = model
    return models


def prediction_run(args):
    if args.artifact_dir is None:
        raise ValueError("--mode predict requires --artifact-dir")
    state = json.loads((args.artifact_dir / "artifact.json").read_text(encoding="utf-8"))
    encoder = FeatureEncoder.from_state(state["encoder"])
    df = load_data(args.flights, args.inputs, encoder.numeric)
    if not args.predict_from and not args.predict_to and not args.predict_all and "split" in state:
        args.predict_from, args.predict_to = state["split"]["partitions"]["test"]["actual_dates"]
        print(f"Using saved final inference holdout: {args.predict_from} to {args.predict_to}", flush=True)
    if args.predict_all and (args.predict_from or args.predict_to):
        raise ValueError("--predict-all cannot be combined with prediction date filters")
    if args.predict_from:
        df = df[df.schd_date >= args.predict_from]
    if args.predict_to:
        df = df[df.schd_date <= args.predict_to]
    if df.empty:
        raise ValueError("No prediction rows in requested dates")
    models = load_model_bundle(args.artifact_dir, state, args.n_jobs)
    directory = args.output_dir / args.run_name
    directory.mkdir(parents=True, exist_ok=False)
    outputs = predict_models(models, encoder.transform(df), state["calibration"], state.get("delay_feature_indices"))
    save_predictions(df, outputs, directory, "inference", state.get("risk_thresholds"))
    metrics = {"artifact_dir": str(args.artifact_dir.resolve()), "prediction_rows": len(df),
               "prediction_dates": [df.schd_date.min(), df.schd_date.max()],
               "classification_rule": "argmax of calibrated on_time/delayed/cancelled probabilities",
               "metrics": evaluate(df, *outputs[:3])}
    if state.get("risk_thresholds"):
        metrics["risk_thresholds"] = state["risk_thresholds"]
        metrics["risk_metrics"] = risk_summary(df, outputs[0], state["risk_thresholds"])
    write_json(directory / "inference_metrics.json", metrics)
    print(f"Predictions: {directory}", flush=True)
    print(f"Metrics: {directory / 'inference_metrics.json'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["check", "train", "predict"], default="train")
    p.add_argument("--flights", type=Path, default=ROOT / "Data/flight/dataset.csv")
    p.add_argument("--inputs", type=Path, default=ROOT / "Data/model/dl_inputs.csv.gz")
    p.add_argument("--output-dir", type=Path, default=ROOT / "Data/model/results/XGBoost")
    p.add_argument("--run-name", default="main_70_15_15")
    p.add_argument("--artifact-dir", type=Path)
    p.add_argument("--predict-from")
    p.add_argument("--predict-to")
    p.add_argument("--predict-all", action="store_true", help="Predict every input row instead of the saved final holdout")
    p.add_argument("--split-mode", choices=["ratio", "date"], default="ratio")
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--valid-ratio", type=float, default=0.15, help="Middle share used for selection/calibration; remainder is final inference")
    p.add_argument("--train-start")
    p.add_argument("--valid-start")
    p.add_argument("--test-start")
    p.add_argument("--test-end")
    p.add_argument("--with-proposed", action="store_true")
    p.add_argument("--with-inbound", action="store_true", help="Add the five scheduled inbound features only")
    p.add_argument("--with-recent-ops", action="store_true", help="Add recent recorded operations from the T-60 input table")
    p.add_argument("--with-recent-trends", action="store_true", help="Add changes in T-60 arrival and departure delay rates")
    p.add_argument("--with-recent-airline", action="store_true", help="Add T-60 arrival history for the target airline")
    p.add_argument("--with-departure-backlog", action="store_true",
                   help="Count prior departures 15 to 60 minutes past schedule with no confirmed departure")
    p.add_argument("--with-warnings", action="store_true")
    p.add_argument("--extra-month", action="store_true", help="Additional experiment; not part of the common baseline")
    p.add_argument("--drop-group", choices=["weather", "congestion", "propagation"], action="append", default=[])
    p.add_argument("--n-estimators", type=int, default=1500)
    p.add_argument("--delay-n-estimators", type=int, help="Override the tree limit for the delay classifier only")
    p.add_argument("--early-stopping-rounds", type=int, default=50)
    p.add_argument("--trials", type=int, default=1, help="Parameter candidates per model; 1 uses the documented starting values")
    p.add_argument("--delay-trials", type=int, help="Override the candidate count for the delay classifier only")
    p.add_argument("--cancel-weight", choices=["compare", "none", "sqrt", "balanced"], default="compare")
    p.add_argument("--delay-weight", choices=["compare", "none", "sqrt", "balanced"], default="compare")
    p.add_argument("--selection-metric", choices=["ap", "logloss"], default="ap")
    p.add_argument("--regression-metric", choices=["mae", "rmse"], default="mae")
    p.add_argument("--max-alert-share", type=float, default=0.05, help="Maximum alerted fraction on threshold-validation rows, per risk")
    p.add_argument("--min-alert-precision", type=float, default=0.0, help="Minimum empirical precision when choosing validation thresholds")
    p.add_argument("--calibration", choices=["none", "sigmoid"], default="sigmoid")
    p.add_argument("--calibration-c", type=float, default=1.0, help="Sigmoid calibration inverse regularisation strength")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-only", action="store_true", help="Save a model bundle without scoring the final holdout")
    return p


def main():
    args = parser().parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        raise ValueError("run-name must use only letters, digits, _ and -")
    if min(args.trials, args.n_estimators, args.early_stopping_rounds) < 1:
        raise ValueError("trials, n-estimators and early-stopping-rounds must be positive")
    if args.delay_trials is not None and args.delay_trials < 1:
        raise ValueError("delay-trials must be positive")
    if args.delay_n_estimators is not None and args.delay_n_estimators < 1:
        raise ValueError("delay-n-estimators must be positive")
    if not 0 < args.max_alert_share <= 1 or not 0 <= args.min_alert_precision <= 1:
        raise ValueError("Require max-alert-share in (0,1] and min-alert-precision in [0,1]")
    if not math.isfinite(args.calibration_c) or args.calibration_c <= 0:
        raise ValueError("calibration-c must be finite and positive")
    if args.mode == "predict":
        prediction_run(args)
        return
    numeric = [c for columns in feature_groups(args).values() for c in columns]
    df = load_data(args.flights, args.inputs, numeric)
    parts = split_data(df, args)
    audit = dataset_audit(df, parts, numeric, args)
    try:
        _, audit["validation_stages"] = validation_stages(parts["valid"])
    except ValueError as exc:
        if args.mode != "check":
            raise
        audit["validation_stages"] = {"error": str(exc)}
    if args.mode == "train":
        print(json.dumps(clean({"split": audit["split"]}), ensure_ascii=False), flush=True)
    audit["source_files"] = {}
    for name, path in (("flights", args.flights), ("inputs", args.inputs)):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        audit["source_files"][name] = {"path": str(path.resolve()), "sha256": digest}
    for name, info in audit["partitions"].items():
        if info["missing_dates"]:
            print(f"WARNING {name}: {len(info['missing_dates'])} missing dates: {info['missing_dates']}", file=sys.stderr)
    if args.mode == "check":
        print(json.dumps(clean(audit), ensure_ascii=False, indent=2, allow_nan=False))
    else:
        train_run(df, parts, numeric, audit, args)


if __name__ == "__main__":
    main()
