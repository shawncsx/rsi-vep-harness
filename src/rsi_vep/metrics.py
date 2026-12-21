"""评价指标与 bootstrap 置信区间。"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true: np.ndarray, proba: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = np.asarray(pred).astype(int)
    tp = int(((y_true == 1) & (pred == 1)).sum())
    tn = int(((y_true == 0) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "f1_pathogenic": float(f1_score(y_true, pred, pos_label=1)),
        "f1_benign": float(f1_score(y_true, pred, pos_label=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "auroc": float(roc_auc_score(y_true, proba)),
        "auprc": float(average_precision_score(y_true, proba)),
        "precision_pathogenic": float(precision_score(y_true, pred, pos_label=1, zero_division=0)),
        "recall_pathogenic": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
        "pred_pos_rate": float(pred.mean()),
        "true_pos_rate": float(y_true.mean()),
        "brier": float(brier_score_loss(y_true, proba)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n_errors": int(fp + fn),
        "error_rate": float((fp + fn) / len(y_true)),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    pred: np.ndarray,
    metric: str = "macro_f1",
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(f1_score(y_true[idx], pred[idx], average="macro"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
