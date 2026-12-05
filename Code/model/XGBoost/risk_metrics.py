"""Validation-only risk thresholds and binary alert metrics."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix


def select_threshold(probability, positive, max_alert_share=0.05, min_precision=0.0):
    p, y = np.asarray(probability, dtype=float), np.asarray(positive, dtype=int)
    if len(p) != len(y) or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Need finite probabilities in [0, 1] and matching nonempty labels")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Risk labels must be binary")
    if not 0 < max_alert_share <= 1 or not 0 <= min_precision <= 1:
        raise ValueError("Invalid alert share or minimum precision")
    policy = {"criterion": "f2", "max_alert_share_on_validation": max_alert_share,
              "min_precision_on_validation": min_precision, "rows": len(y), "positives": int(y.sum())}
    # Above one is an explicit no-alert policy, including when predicted p is one.
    disabled = {**policy, "threshold": 1.0000001, "f2": 0.0, "flagged_share": 0.0}
    if len(np.unique(y)) < 2:
        return {**disabled, "reason": "validation_single_class"}
    order = np.argsort(p, kind="stable")
    p, y = p[order], y[order]
    thresholds = np.unique(np.r_[p, 0.5])
    cut = np.searchsorted(p, thresholds, side="left")
    tp = y.sum() - np.r_[0, y.cumsum()][cut]
    fp, fn = len(y) - cut - tp, y.sum() - tp
    flagged = tp + fp
    precision = np.divide(tp, flagged, out=np.zeros(len(tp)), where=flagged > 0)
    score = 5 * tp / (5 * tp + 4 * fn + fp)
    feasible = (flagged > 0) & (flagged / len(y) <= max_alert_share) & (precision >= min_precision)
    if not feasible.any():
        return {**disabled, "reason": "no_feasible_threshold"}
    best = np.flatnonzero(feasible & np.isclose(score, score[feasible].max(), rtol=0, atol=1e-12))
    index = best[np.argmin(np.abs(thresholds[best] - 0.5))]
    return {**policy, "threshold": float(thresholds[index]), "f2": float(score[index]),
            "flagged_share": float(flagged[index] / len(y)), "precision": float(precision[index]),
            "reason": "selected_on_validation"}


def decision_metrics(positive, flagged):
    y, flag = np.asarray(positive, dtype=bool), np.asarray(flagged, dtype=bool)
    tp, fp = int((y & flag).sum()), int((~y & flag).sum())
    fn = int((y & ~flag).sum())
    return {"precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "f2": 5 * tp / (5 * tp + 4 * fn + fp) if 5 * tp + 4 * fn + fp else 0,
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "flagged": int(flag.sum()), "flagged_share": float(flag.mean()) if len(flag) else 0,
            "confusion_matrix_negative_positive": confusion_matrix(y, flag, labels=[False, True]).tolist()}


def risk_summary(frame, probabilities, thresholds):
    ok = frame.scored.to_numpy()
    if not ok.any():
        return {"flights": 0, "reason": "no_scored_labels"}
    p = probabilities[ok]
    y = frame.loc[ok, "y"].to_numpy()
    result = {}
    for label, column, value in (("cancelled", 0, 2), ("delayed", 1, 1)):
        positive = y == value
        threshold = thresholds[label]["threshold"]
        result[label] = {"ap": float(average_precision_score(positive, p[:, column])) if positive.any() else None,
                         "threshold": threshold, **decision_metrics(positive, p[:, column] >= threshold)}
    return result
