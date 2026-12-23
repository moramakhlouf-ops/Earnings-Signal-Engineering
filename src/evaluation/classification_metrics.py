"""Classification metrics for the walk-forward predictions: the brief's required battery
(AUC/F1/precision/recall/confusion matrix) plus calibration (log loss, Brier score).
DeLong's test (AUC significance vs. chance) lives in its own function in this same file,
added in Task 3. See design spec Section 2: reported unconditionally, in full, never a
subset chosen after seeing results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    label: pd.Series, predicted_proba: pd.Series, predicted_label: pd.Series,
) -> dict:
    """Full classification battery. R-squared is deliberately not included -- it is a
    regression metric and has no valid interpretation for a binary classifier.
    """
    return {
        "auc": roc_auc_score(label, predicted_proba),
        "f1": f1_score(label, predicted_label),
        "precision": precision_score(label, predicted_label),
        "recall": recall_score(label, predicted_label),
        "confusion_matrix": confusion_matrix(label, predicted_label).tolist(),
        "log_loss": log_loss(label, predicted_proba),
        "brier_score": brier_score_loss(label, predicted_proba),
    }


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Average ('mid') rank for tied values, 1-indexed. Standard building block for
    the fast DeLong algorithm.
    """
    sorted_idx = np.argsort(x)
    sorted_x = x[sorted_idx]
    n = len(x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    result = np.empty(n, dtype=float)
    result[sorted_idx] = ranks
    return result


def delong_auc_variance(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Fast DeLong (Sun & Xu, 2014): returns (auc, variance_of_auc) for a single
    classifier's scores, via the structural-components method.
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    pos = y_scores[y_true == 1]
    neg = y_scores[y_true == 0]
    m, n = len(pos), len(neg)

    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(np.concatenate([pos, neg]))

    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m

    auc = v01.mean()
    s01 = np.var(v01, ddof=1)
    s10 = np.var(v10, ddof=1)
    variance = s01 / m + s10 / n
    return auc, variance


def delong_test_vs_chance(label: pd.Series, predicted_proba: pd.Series) -> tuple[float, float]:
    """Test whether AUC is significantly different from 0.5 (random chance).
    Returns (z_statistic, two_sided_p_value). Hand-implemented since neither
    scikit-learn nor statsmodels ships DeLong's test.
    """
    auc, variance = delong_auc_variance(label.to_numpy(), predicted_proba.to_numpy())
    se = variance ** 0.5
    if se == 0:
        # Perfect separation (every positive score beats every negative score) drives
        # DeLong's variance to exactly 0 -- a real, reachable edge case, not
        # hypothetical (caught via this exact scenario during this task's own tests).
        z = float("inf") if auc > 0.5 else float("-inf") if auc < 0.5 else 0.0
        return z, 0.0 if auc != 0.5 else 1.0
    z = (auc - 0.5) / se
    # norm.sf (survival function) stays numerically accurate in the tail where
    # 1 - norm.cdf loses all precision and silently underflows to exactly 0.0 -- not a
    # valid p-value for a results table (a real bug caught on the actual run: z=8.31 and
    # z=10.20 both reported p=0.0 instead of ~1e-16/~1e-24).
    p_value = 2 * norm.sf(abs(z))
    return z, p_value
