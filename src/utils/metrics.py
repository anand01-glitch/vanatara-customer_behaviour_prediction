"""Evaluation metrics for churn, CLV and clustering."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Accuracy, precision, recall, F1, ROC-AUC and confusion matrix at ``threshold``."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def pick_threshold(y_true, proba, min_recall: float = 0.70) -> float:
    """Choose the decision threshold on validation data.

    Highest-precision threshold that still reaches ``min_recall``; falls back to the
    F1-maximising threshold when the recall floor is unreachable.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    best_thr, best_prec = None, -1.0
    best_f1_thr, best_f1 = 0.5, -1.0
    for thr in np.unique(np.round(proba, 3)):
        pred = (proba >= thr).astype(int)
        rec = recall_score(y_true, pred, zero_division=0)
        prec = precision_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_f1_thr = f1, float(thr)
        if rec >= min_recall and prec > best_prec:
            best_prec, best_thr = prec, float(thr)
    return best_thr if best_thr is not None else best_f1_thr


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE and R^2."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }
