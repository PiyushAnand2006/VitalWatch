"""Validation thresholds and retrospective early-warning metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)

if __package__:
    from .temporal import VITALS
else:
    from temporal import VITALS


def rule_score(rows, limits):
    values = rows[VITALS]
    outside = values.lt(limits.loc[0.05]) | values.gt(limits.loc[0.95])
    return outside.sum(axis=1).to_numpy()


def sustained(rows, scores):
    """Require two successive hours at or above the threshold."""
    current = pd.Series(scores, index=rows.index, dtype=float)
    previous = current.groupby(rows.patient_id).shift()
    return np.minimum(current, previous).fillna(-np.inf)


def choose_threshold(rows, scores, budget=0.5):
    """Allow at most budget false alert-hours per monitored patient-day."""
    paired = sustained(rows, scores)
    false_scores = paired[rows.target.eq(0) & np.isfinite(paired)].to_numpy()
    allowed = int(budget * len(rows) / 24)
    if len(false_scores) <= allowed:
        return 0.0
    boundary = np.partition(-false_scores, allowed)[allowed]
    return float(np.nextafter(-boundary, np.inf))


def accuracy_threshold(rows, scores):
    """Maximize validation accuracy under the same two-hour alert rule."""
    paired = sustained(rows, scores)
    # Each true alert corrects one error, each false alert adds one.
    gain = rows.target.astype(int) * 2 - 1
    counts = gain.groupby(paired).sum().drop(-np.inf, errors="ignore")
    if counts.empty:
        return 1.01
    gains = counts.iloc[::-1].cumsum()
    if gains.max() < 0:
        return 1.01  # Always negative for probability scores.
    return float(gains[gains.eq(gains.max())].index.min())


def evaluate(rows, scores, threshold, probability=True):
    y = rows.target.to_numpy(dtype=int)
    alerts = sustained(rows, scores).ge(threshold)
    tn, fp, fn, tp = confusion_matrix(y, alerts, labels=[0, 1]).ravel()
    patient = rows.patient_id
    cases = rows.target.groupby(patient).max().astype(int)
    peak = pd.Series(scores, index=rows.index).groupby(patient).max()
    timely = alerts & rows.target.eq(1)
    lead = (rows.event_hour - rows.ICULOS).where(timely).groupby(patient).max().dropna()
    return {
        "accuracy": (tp + tn) / len(y),
        "auroc": roc_auc_score(y, scores),
        "auprc_ap": average_precision_score(y, scores),
        "patient_auroc": roc_auc_score(cases, peak),
        "patient_auprc_ap": average_precision_score(cases, peak),
        "brier": brier_score_loss(y, scores) if probability else np.nan,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": precision_score(y, alerts, zero_division=0),
        "f1": f1_score(y, alerts, zero_division=0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "false_alert_hours_per_day": fp * 24 / len(rows),
        "patient_sensitivity": len(lead) / cases.sum(),
        "median_lead_hours": lead.median() if len(lead) else np.nan,
    }
