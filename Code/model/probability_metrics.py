"""Shared flight probability metrics. Class order: cancel, delay, on_time."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss


EXCLUDED_DAYS = {"2025-01-11", "2025-02-15", "2025-03-09"}
MASKED_SHARE = 0.10


def ap(positive, score):
    positive = np.asarray(positive, dtype=bool)
    return float(average_precision_score(positive, score)) if positive.any() else float("nan")


def probability_metrics(p, y):
    p, y = np.asarray(p), np.asarray(y)
    cls = np.clip(p[:, [2, 1, 0]], 1e-7, 1)
    cls /= cls.sum(axis=1, keepdims=True)
    return {"log_loss": float(log_loss(y, cls, labels=[0, 1, 2])),
            "ap_cancel": ap(y == 2, p[:, 0]), "ap_delay": ap(y == 1, p[:, 1])}


def calibration_bins(probability, positive):
    probability, positive = np.asarray(probability), np.asarray(positive)
    edges = np.linspace(0, 1, 11)
    bins = np.clip(np.digitize(probability, edges) - 1, 0, 9)
    return [{"bin": f"{edges[k]:.1f}-{edges[k + 1]:.1f}", "n": int((bins == k).sum()),
             "predicted": float(probability[bins == k].mean()),
             "actual": float(positive[bins == k].mean())}
            for k in range(10) if (bins == k).any()]


def cancellation_by_day(dates, probability, positive):
    return pd.DataFrame({"date": np.asarray(dates), "expected": probability,
                         "actual": positive}).groupby("date").sum()
