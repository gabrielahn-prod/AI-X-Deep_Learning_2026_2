"""Train or replay the Jeju departure T-60 Transformer on archived flight data."""

import argparse
import json
import math
import sys
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day_transformer as dt


VERSION = "t60-v1"
# Dates from the shared T-60 XGBoost artifact, including its three validation stages.
WINDOWS = {
    "train": ("2023-01-01", "2025-09-25"),
    "selection": ("2025-09-26", "2026-01-29"),
    "calibration": ("2026-01-30", "2026-03-13"),
    "threshold": ("2026-03-14", "2026-04-25"),
    "test": ("2026-04-26", "2026-11-20"),
}
P_COLUMNS = ["p_cancel", "p_delay", "p_on_time"]
CLASSES = ("cancelled", "delayed", "on_time")
RECENT = [f"t60_{direction}_{minutes}m_{stat}" for direction in ("arr", "dep")
          for minutes in (30, 60) for stat in ("count", "delayed", "rate")]
AIRLINE_COUNT, AIRLINE_RATE = "t60_airline_arr_60m_count", "t60_airline_arr_60m_rate"
BACKLOG = "t60_dep_overdue_count_15_60m"
AGE = "t60_hours_since_0530"
DYNAMIC = [*RECENT, AIRLINE_COUNT, AIRLINE_RATE, BACKLOG, AGE]


def recent_operations(times, delayed, cutoffs, minutes):
    order = np.argsort(times)
    times = times[order]
    left = np.searchsorted(times, cutoffs - np.timedelta64(minutes, "m"))
    right = np.searchsorted(times, cutoffs)
    counts = right - left
    totals = np.r_[0, np.cumsum(delayed[order])]
    late = totals[right] - totals[left]
    return counts, late, np.divide(late, counts, out=np.full(len(counts), np.nan), where=counts > 0)


def recent_features(frame, event_lag):
    """Use only events reported strictly before each target's cutoff, in KST."""
    planned = pd.to_datetime(frame.schd_date + " " + frame.schd_time, format="%Y-%m-%d %H:%M").astype("datetime64[ns]")
    cutoff = planned - pd.to_timedelta(60, unit="min")
    morning = planned.dt.normalize() + pd.to_timedelta(330, unit="min")
    actual = planned + pd.to_timedelta(pd.to_numeric(frame.delay_min, errors="coerce"), unit="min")
    reliable = (frame.labelled & frame.status.isin(["on_time", "delayed"])
                & frame.actual_time.eq(actual.dt.strftime("%H:%M")))
    available = (actual + pd.to_timedelta(event_lag, unit="min")).where(reliable)
    dep = frame.direction.eq("departure")
    target = dep & cutoff.ge(morning) & ~available.lt(cutoff)
    selected = cutoff[target]
    cutoffs = selected.to_numpy(dtype="datetime64[ns]")
    out = pd.DataFrame(index=selected.index)
    out[AGE] = (selected - morning[target]).dt.total_seconds() / 3600

    starts = planned[dep].to_numpy(dtype="datetime64[ns]") + np.timedelta64(15, "m")
    ends = np.fmin(starts + np.timedelta64(45, "m"), available[dep].to_numpy(dtype="datetime64[ns]"))
    eligible = starts <= ends
    out[BACKLOG] = (np.searchsorted(np.sort(starts[eligible]), cutoffs, side="right")
                    - np.searchsorted(np.sort(ends[eligible]), cutoffs, side="left"))

    for direction, prefix in (("arrival", "arr"), ("departure", "dep")):
        events = frame.direction.eq(direction) & reliable
        times = available[events].to_numpy(dtype="datetime64[ns]")
        late = frame.status[events].eq("delayed").to_numpy()
        for minutes in (30, 60):
            columns = [f"t60_{prefix}_{minutes}m_{stat}" for stat in ("count", "delayed", "rate")]
            out[columns] = np.column_stack(recent_operations(times, late, cutoffs, minutes))

    airline_arrivals = frame.loc[frame.direction.eq("arrival") & reliable].groupby("airline_code").groups
    for airline, targets in frame.loc[target].groupby("airline_code").groups.items():
        events = airline_arrivals.get(airline, pd.Index([]))
        count, _, rate = recent_operations(available.loc[events].to_numpy(dtype="datetime64[ns]"),
                                          frame.loc[events, "status"].eq("delayed").to_numpy(),
                                          selected.loc[targets].to_numpy(dtype="datetime64[ns]"), 60)
        out.loc[targets, [AIRLINE_COUNT, AIRLINE_RATE]] = np.column_stack([count, rate])
    return pd.DataFrame({"target": target, "cutoff": cutoff}).join(out.reindex(columns=DYNAMIC))


def load(flights_path, inputs_path, event_lag):
    frame, ops, wx = dt.load(flights_path=flights_path, inputs_path=inputs_path)
    actual = pd.read_csv(flights_path, usecols=["id", "actual_time"], encoding="utf-8-sig",
                         dtype=str, keep_default_na=False).set_index("id", verify_integrity=True)
    frame = frame.set_index("id", drop=False).join(actual, validate="one_to_one")
    frame = frame.join(recent_features(frame, event_lag), validate="one_to_one")
    frame[["labelled", "has_minutes"]] = frame[["labelled", "has_minutes"]].mul(frame.target, axis=0).astype(bool)
    targets = frame[frame.target]
    frame["scored"] = frame.labelled & frame.schd_date.isin(dt.scored_days(targets))
    return frame, ops, wx


def make_days(prep, rows):
    days = prep.days(rows)
    values = rows[DYNAMIC].copy()
    counts = [c for c in DYNAMIC if c.endswith(("_count", "_delayed")) or c == BACKLOG]
    values[counts] = np.log1p(values[counts]).fillna(0.0)
    rates = [c for c in DYNAMIC if c.endswith("_rate")]
    values[rates] = values[rates].fillna(-1.0)
    values[AGE] = values[AGE].fillna(0.0) / 24
    for day in days:
        day["recent"] = torch.from_numpy(values.loc[day["id"]].to_numpy(dtype=np.float32))
    return days


def make_model(prep, device):
    return dt.DayEncoder(prep.sizes, len(prep.ops), len(prep.wx), day_head=False, n_recent=len(DYNAMIC)).to(device)


def probabilities(z_cancel, z_delay, calibration=((1.0, 0.0), (1.0, 0.0))):
    (a, b), (c, d) = calibration
    cancel = torch.sigmoid(a * z_cancel + b)
    delay = torch.sigmoid(c * z_delay + d)
    return torch.stack([cancel, (1 - cancel) * delay, (1 - cancel) * (1 - delay)], dim=1).numpy(), delay.numpy()


def one_vs_rest_loss(label, _model, out, batch):
    valid = ~batch["pad_mask"] & ~batch["label_mask"]
    cancel = batch["y_cancel"][valid].float()
    logits = out[0][valid]
    if label == "cancelled":
        return dt.LOSS_WEIGHTS["cancel"] * dt.cancel_focal_loss(logits, cancel)
    delay = batch["y_delay"][valid].float()
    target = delay if label == "delayed" else 1 - cancel - delay
    return F.binary_cross_entropy_with_logits(logits, target, reduction="sum") / max(1, target.numel())


def independent_probabilities(logits, calibration):
    log_p = torch.stack([F.logsigmoid(z * a + b) for z, (a, b) in zip(logits, calibration, strict=True)], dim=1)
    return torch.softmax(log_p, dim=1).numpy(), log_p.exp().numpy()


def threshold(probabilities, positive):
    """Maximise F2 under a 5% validation alert cap, counting tied probabilities together."""
    order = np.argsort(-probabilities, kind="stable")
    scores = probabilities[order]
    counts = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True]) + 1
    feasible = counts[counts <= 0.05 * len(scores)]
    if not positive.any() or not len(feasible):
        return 1.0000001
    hits = np.cumsum(positive[order])[feasible - 1]
    f2 = 5 * hits / (4 * positive.sum() + feasible)
    return float(scores[feasible[np.argmax(f2)] - 1])


def measure(rows, p, minutes=None, thresholds=None):
    scored = rows.scored.to_numpy()
    n = int(scored.sum())
    result = {"flights": len(rows), "scored": n, "scored_days": int(rows.loc[scored, "schd_date"].nunique())}
    if not n:
        return result
    y = rows.loc[scored, "status"].map({name: i for i, name in enumerate(CLASSES)}).to_numpy()
    prob = p[scored]
    prediction = prob.argmax(axis=1)
    daily_delay_error = pd.Series(prob[:, 1] - (y == 1)).groupby(rows.loc[scored, "schd_date"].to_numpy()).mean()
    result.update(accuracy=float((prediction == y).mean()), log_loss=float(log_loss(y, prob, labels=[0, 1, 2])),
                  macro_f1=float(f1_score(y, prediction, labels=[0, 1, 2], average="macro", zero_division=0)),
                  daily_delay_rate_mae=float(daily_delay_error.abs().mean()))
    for column, name in enumerate(("cancel", "delay", "on_time")):
        actual = y == column
        result[f"ap_{name}"] = float(average_precision_score(actual, prob[:, column])) if actual.any() else None
        if thresholds is not None and name in thresholds:
            flagged = prob[:, column] >= thresholds[name]
            hits = int((flagged & actual).sum())
            result[f"alert_{name}"] = {"threshold": thresholds[name], "share": float(flagged.mean()),
                                      "precision": hits / max(1, int(flagged.sum())),
                                      "recall": hits / max(1, int(actual.sum()))}
    has_minutes = scored & rows.has_minutes.to_numpy()
    if minutes is not None and has_minutes.any():
        actual = np.expm1(rows.loc[has_minutes, "minutes"].to_numpy())
        result["minutes_mae"] = float(np.abs(minutes[has_minutes] - actual).mean())
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit_selected(prep, train, selection, args, device, score_predictions, criterion=dt.loss_fn, task="joint"):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = make_model(prep, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=dt.LR, weight_decay=dt.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * math.ceil(len(train) / dt.BATCH_DAYS))
    best, best_epoch, weights, scores = -1.0, 0, None, []
    for epoch in range(1, args.epochs + 1):
        dt.train_epoch(model, train, optimizer, scheduler, rng, device, criterion=criterion)
        score = float(score_predictions(dt.predict(model, selection, device)))
        scores.append(score)
        print(json.dumps({"task": task, "epoch": epoch, "selection_ap": score}), flush=True)
        if score > best:
            best, best_epoch = score, epoch
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= dt.PATIENCE:
            break
    model.load_state_dict(weights)
    return model, weights, best_epoch, scores


def fit_joint(prep, train, selection, parts, args, device):
    selected = parts["selection"]["scored"].to_numpy()
    truth = parts["selection"].loc[selected, "status"].to_numpy()

    def score(outputs):
        p, _ = probabilities(*outputs[:2])
        return np.mean([average_precision_score(truth == k, p[selected, i]) for i, k in enumerate(CLASSES[:2])])

    model, weights, best_epoch, scores = fit_selected(prep, train, selection, args, device, score)
    cal_rows = parts["calibration"]
    zc, zd, _, _ = dt.predict(model, make_days(prep, cal_rows), device)
    ok = cal_rows.scored.to_numpy()
    operated = ok & cal_rows.status.ne("cancelled").to_numpy()
    calibration = (dt.fit_scale(zc[ok], torch.from_numpy(cal_rows.y_cancel.to_numpy()[ok]).float(), intercept=True),
                   dt.fit_scale(zd[operated], torch.from_numpy(cal_rows.y_delay.to_numpy()[operated]).float(), intercept=True))

    alert_rows = parts["threshold"]
    zc, zd, _, _ = dt.predict(model, make_days(prep, alert_rows), device)
    p, _ = probabilities(zc, zd, calibration)
    return weights, p, {"best_epoch": best_epoch, "selection_mean_ap": scores, "calibration": calibration}


def fit_one_vs_rest(prep, train, selection, parts, args, device):
    selected = parts["selection"].scored.to_numpy()
    truth = parts["selection"].loc[selected, "status"].to_numpy()
    cal_rows = parts["calibration"]
    cal_days, alert_days = (make_days(prep, parts[k]) for k in ("calibration", "threshold"))
    ok = cal_rows.scored.to_numpy()
    weights, best_epoch, scores, calibration, alert_logits = {}, {}, {}, [], []
    for label in CLASSES:
        positive = truth == label

        def score(outputs):
            return average_precision_score(positive, outputs[0][selected].numpy())

        model, weights[label], best_epoch[label], scores[label] = fit_selected(
            prep, train, selection, args, device, score, criterion=partial(one_vs_rest_loss, label), task=label)
        z = dt.predict(model, cal_days, device)[0][ok]
        y = torch.from_numpy(cal_rows.loc[ok, "status"].eq(label).to_numpy()).float()
        calibration.append(dt.fit_scale(z, y, intercept=True))
        alert_logits.append(dt.predict(model, alert_days, device)[0])
    p, _ = independent_probabilities(alert_logits, calibration)
    metadata = {"objective": "one-vs-rest", "classes": CLASSES, "best_epoch": best_epoch,
                "selection_ap": scores, "calibration": calibration}
    return weights, p, metadata


def fit(frame, ops, wx, args, device):
    parts = {k: frame[frame.schd_date.between(*window)] for k, window in WINDOWS.items()}
    for name, rows in parts.items():
        if set(rows.loc[rows.scored, "status"]) != set(CLASSES):
            raise ValueError(f"{name} needs scored examples from all three classes")
    prep = dt.Prep(parts["train"], ops, wx)
    train, selection = (make_days(prep, parts[k]) for k in ("train", "selection"))
    args.output.mkdir(parents=True, exist_ok=False)
    fit_models = fit_one_vs_rest if args.one_vs_rest else fit_joint
    weights, p, metadata = fit_models(prep, train, selection, parts, args, device)
    alert_rows = parts["threshold"]
    ok = alert_rows.scored.to_numpy()
    thresholds = {name: threshold(p[ok, i], alert_rows.loc[ok, label].eq(1).to_numpy())
                  for i, (name, label) in enumerate((("cancel", "y_cancel"), ("delay", "y_delay")))}
    settings = {"version": VERSION, "event_lag_minutes": args.event_lag_minutes, "dynamic": DYNAMIC, "seed": args.seed,
                "windows": WINDOWS, "thresholds": thresholds, **metadata}
    torch.save({**settings, "weights": weights, "prep": prep.state()}, args.output / "model.pt")
    train_targets = parts["train"].loc[parts["train"].target]
    test_targets = parts["test"].loc[parts["test"].target]
    baseline = measure(test_targets, dt.base_rate(train_targets, test_targets), dt.base_minutes(train_targets, test_targets))
    coverage = {k: {"targets": int(v.target.sum()), "scored": int(v.scored.sum())} for k, v in parts.items()}
    write_json(args.output / "training.json", {**settings, "coverage": coverage, "test_base_rate": baseline})


def replay(frame, checkpoint, args, device):
    prep = dt.Prep.from_state(checkpoint["prep"])
    model = make_model(prep, device)
    window = ((args.date, args.date) if args.date else checkpoint["windows"]["test"])
    rows = frame[frame.schd_date.between(*window)]
    target = rows.target.to_numpy()
    if not target.any():
        raise ValueError(f"No T-60 target departures in {window}")
    days = make_days(prep, rows)
    rows = rows.loc[target]
    predictions = rows[["id", "schd_date", "cutoff", "status", "scored"]].copy().rename(columns={"cutoff": "prediction_cutoff_kst"})
    independent = checkpoint.get("objective") == "one-vs-rest"
    minutes = None
    if independent:
        logits = []
        for label in checkpoint["classes"]:
            model.load_state_dict(checkpoint["weights"][label])
            logits.append(dt.predict(model, days, device)[0][target])
        p, separate = independent_probabilities(logits, checkpoint["calibration"])
        extra = dict(zip((f"independent_{name}" for name in P_COLUMNS), separate.T, strict=True))
    else:
        model.load_state_dict(checkpoint["weights"])
        zc, zd, _, zm = dt.predict(model, days, device)
        p, delay = probabilities(zc[target], zd[target], checkpoint["calibration"])
        minutes = np.expm1(zm[target].numpy()).clip(min=0)
        extra = {"p_delay_if_operated": delay, "pred_delay_min_if_operated": minutes}
    predictions[P_COLUMNS] = p
    predictions = predictions.assign(**extra)
    thresholds = checkpoint["thresholds"]
    predictions["flag_cancel"] = p[:, 0] >= thresholds["cancel"]
    predictions["flag_delay"] = p[:, 1] >= thresholds["delay"]
    args.output.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(args.output / "predictions.csv.gz", index=False)
    report = {"window": window, "event_lag_minutes": args.event_lag_minutes,
              "model": str(args.checkpoint), **measure(rows, p, minutes, thresholds)}
    if independent:
        ok = rows.scored.to_numpy()
        report["independent_ap"] = {}
        for i, label in enumerate(checkpoint["classes"]):
            positive = rows.loc[ok, "status"].eq(label).to_numpy()
            report["independent_ap"][label] = float(average_precision_score(positive, separate[ok, i])) if positive.any() else None
    write_json(args.output / "metrics.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--flights", type=Path, default=dt.FLIGHTS)
    parser.add_argument("--inputs", type=Path, default=dt.INPUTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--event-lag-minutes", type=int)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--one-vs-rest", action="store_true", help="Train a separate binary Transformer for each class")
    parser.add_argument("--date", type=date.fromisoformat, help="Replay one archived service date")
    args = parser.parse_args()
    if args.epochs < 1 or (args.event_lag_minutes is not None and args.event_lag_minutes < 0):
        parser.error("epochs must be positive and event lag nonnegative")
    if args.mode == "predict" and args.checkpoint is None:
        parser.error("predict requires --checkpoint")
    if args.mode == "predict" and args.one_vs_rest:
        parser.error("predict reads the training objective from --checkpoint")
    if args.mode == "train" and (args.checkpoint is not None or args.date is not None):
        parser.error("--checkpoint and --date are for predict")
    if args.output.exists():
        parser.error("--output must be a new directory")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else None
    if checkpoint is not None and (checkpoint["version"] != VERSION or checkpoint["dynamic"] != DYNAMIC):
        parser.error("incompatible T-60 checkpoint schema")
    if checkpoint is not None and checkpoint.get("objective") == "one-vs-rest" and checkpoint["classes"] != CLASSES:
        parser.error("incompatible one-vs-rest class order")
    if args.event_lag_minutes is None:
        args.event_lag_minutes = checkpoint["event_lag_minutes"] if checkpoint else 0
    if args.date is not None:
        args.date = args.date.isoformat()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    frame, ops, wx = load(args.flights, args.inputs, args.event_lag_minutes)
    print(json.dumps({"mode": args.mode, "device": device, "t60_targets": int(frame.target.sum())}), flush=True)
    if args.mode == "train":
        fit(frame, ops, wx, args, device)
    else:
        replay(frame, checkpoint, args, device)


if __name__ == "__main__":
    main()
