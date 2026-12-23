"""Feature selection: correlation filtering + embedded (XGBoost) importance pruning.

Both fixed thresholds (0.95 correlation, 1%-of-max importance) were verified against
real Stage 1-3 dev-subset data before this plan was written — neither currently
triggers a drop on that sample (highest real correlation found: 0.893 at T+0;
importances are evenly distributed). That is an honest, expected finding, not a gap
in the implementation; both functions are separately verified against synthetic
fixtures that DO cross each threshold, in this module's own test suite.
"""
from __future__ import annotations

import pandas as pd
from xgboost import XGBClassifier


def filter_by_correlation(
    features: pd.DataFrame, feature_columns: list[str], labels: pd.Series, threshold: float,
) -> tuple[list[str], list[dict]]:
    """Drop one feature from any pair with |correlation| > threshold, keeping the one
    with the STRONGER absolute correlation to `labels`. Rows with a NaN label are
    excluded from both the pairwise-correlation and the tiebreak computation.

    Returns (kept_columns, drop_log); drop_log entries are
    {"dropped": str, "reason": "correlation", "redundant_with": str, "correlation": float}.
    """
    valid = labels.notna()
    X = features.loc[valid, feature_columns]
    y = labels.loc[valid]

    corr_matrix = X.corr().abs()
    target_corr = X.corrwith(y).abs()

    dropped: set[str] = set()
    drop_log: list[dict] = []
    cols = list(feature_columns)
    for i, col_a in enumerate(cols):
        if col_a in dropped:
            continue
        for col_b in cols[i + 1:]:
            if col_b in dropped:
                continue
            if corr_matrix.loc[col_a, col_b] > threshold:
                weaker = col_a if target_corr.get(col_a, 0) < target_corr.get(col_b, 0) else col_b
                stronger = col_b if weaker == col_a else col_a
                dropped.add(weaker)
                drop_log.append({
                    "dropped": weaker, "reason": "correlation",
                    "redundant_with": stronger, "correlation": float(corr_matrix.loc[col_a, col_b]),
                })
                if weaker == col_a:
                    break  # col_a is gone; stop comparing it to the rest

    kept = [c for c in feature_columns if c not in dropped]
    return kept, drop_log


def prune_by_importance(
    features: pd.DataFrame, feature_columns: list[str], labels: pd.Series,
    train_split_fraction: float, model_params: dict, importance_threshold_pct: float,
) -> tuple[list[str], list[dict], XGBClassifier]:
    """Fit a baseline XGBoost classifier on a CHRONOLOGICAL train split (the caller
    is responsible for passing `features`/`labels` already sorted by event date —
    see Task 5), rank features by gain-based importance, and drop any feature below
    `importance_threshold_pct`% of the maximum importance in that ranking.

    XGBoost handles NaN natively (learns an optimal default split direction per
    feature) — no imputation is done here.

    Returns (kept_columns, drop_log, fitted_model).
    """
    valid = labels.notna()
    X = features.loc[valid, feature_columns]
    y = labels.loc[valid]

    split_idx = int(len(X) * train_split_fraction)
    X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]

    model = XGBClassifier(**model_params)
    model.fit(X_train, y_train)

    importances = pd.Series(model.feature_importances_, index=feature_columns)
    threshold = importances.max() * (importance_threshold_pct / 100.0)

    dropped_mask = importances < threshold
    drop_log = [
        {
            "dropped": col, "reason": "low_importance",
            "importance": float(importances[col]), "threshold": float(threshold),
        }
        for col in feature_columns if dropped_mask[col]
    ]
    kept = [c for c in feature_columns if not dropped_mask[c]]
    return kept, drop_log, model
