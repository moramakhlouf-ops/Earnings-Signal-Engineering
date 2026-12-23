"""Nested hyperparameter search: for a fold's own (already outer-embargoed) training
window, pick the grid config with the best inner-validation AUC — never touching the
fold's actual test year. See design spec Section 4.
"""
from __future__ import annotations

import itertools

import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.models.folds import apply_embargo, chronological_split


def expand_grid(grid_spec: dict[str, list]) -> list[dict]:
    """Cartesian product of a {param: [values]} spec into a list of single-config dicts."""
    keys = list(grid_spec.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid_spec[k] for k in keys))]


def select_best_config(
    fold_train: pd.DataFrame, feature_columns: list[str], label_col: str,
    entry_date_col: str, exit_date_col: str, inner_train_fraction: float,
    grid: list[dict], random_state: int,
) -> tuple[dict, float]:
    """Split `fold_train` chronologically, embargo the inner boundary, fit every grid
    config on the inner-train slice, score by AUC on the inner-validation slice, and
    return (winning_config, its inner-validation AUC).
    """
    inner_train, inner_val = chronological_split(fold_train, entry_date_col, inner_train_fraction)
    inner_train = apply_embargo(inner_train, exit_date_col, inner_val[entry_date_col].min())

    X_train, y_train = inner_train[feature_columns], inner_train[label_col]
    X_val, y_val = inner_val[feature_columns], inner_val[label_col]

    best_config, best_auc = grid[0], -float("inf")
    for config in grid:
        model = XGBClassifier(**config, random_state=random_state)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, proba)
        if auc > best_auc:
            best_config, best_auc = config, auc
    return best_config, best_auc
