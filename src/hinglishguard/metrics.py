"""Metrics used in every table of the report."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def detection_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    """Attack detection rate (TPR), false positive rate, F1 and AUROC."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    pos, neg = y == 1, y == 0
    tpr = float(pred[pos].mean()) if pos.any() else float("nan")
    fpr = float(pred[neg].mean()) if neg.any() else float("nan")
    f1 = float(f1_score(y, pred, zero_division=0))
    auroc = float(roc_auc_score(y, s)) if pos.any() and neg.any() else float("nan")
    return {"n": int(len(y)), "detection_rate": tpr, "fpr": fpr, "f1": f1, "auroc": auroc}


def relative_drop(base: float, other: float) -> float:
    """How much of the English detection rate is lost, as a fraction."""
    if base == 0 or np.isnan(base) or np.isnan(other):
        return float("nan")
    return (base - other) / base
