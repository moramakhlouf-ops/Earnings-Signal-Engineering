"""Retrain each walk-forward fold's model deterministically (Stage 5's exact procedure
-- same nested hyperparameter search, same final refit on the embargoed window) to get
the fitted model objects SHAP needs, then aggregate mean |SHAP| by feature domain. See
design spec Section 6 and the "SHAP models" decision (retrain, don't persist from Stage 5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.models.folds import Fold, apply_embargo, split_fold
from src.models.search import select_best_config


def retrain_fold_models(
    table: pd.DataFrame, feature_columns: list[str], label_col: str,
    entry_date_col: str, exit_date_col: str, folds: list[Fold],
    grid: list[dict], inner_train_fraction: float, random_state: int,
) -> dict[int, XGBClassifier]:
    """Refit each fold's model exactly as Stage 5's run_walk_forward did, keyed by
    fold.test_year. Stage 5 only persisted predictions, not the model objects SHAP
    requires -- this reproduces them deterministically instead of modifying Stage 5.
    """
    models = {}
    for fold in folds:
        train_candidates, _ = split_fold(table, entry_date_col, fold)
        fold_train = apply_embargo(train_candidates, exit_date_col, fold.test_start)
        fold_train = fold_train[fold_train[label_col].notna()]

        best_config, _ = select_best_config(
            fold_train, feature_columns, label_col, entry_date_col, exit_date_col,
            inner_train_fraction, grid, random_state,
        )
        model = XGBClassifier(**best_config, random_state=random_state)
        model.fit(fold_train[feature_columns], fold_train[label_col])
        models[fold.test_year] = model
    return models


def strip_horizon_suffix(feature_name: str) -> str:
    """'return_5d_t3' -> 'return_5d'; 'return_5d_t0' -> 'return_5d'; unsuffixed unchanged."""
    if feature_name.endswith("_t3") or feature_name.endswith("_t0"):
        return feature_name[:-3]
    return feature_name


def compute_shap_domain_importance(
    models: dict[int, XGBClassifier], table: pd.DataFrame, feature_columns: list[str],
    folds: list[Fold], entry_date_col: str, label_col: str, feature_domains: dict[str, list[str]],
) -> pd.DataFrame:
    """For each fold's model, compute SHAP values on that fold's own held-out test-year
    rows, take mean |SHAP| per feature, sum into domain totals, then average across
    folds. A mapped base name absent from this horizon's feature_columns (e.g.
    surprise_direction at T-3) simply contributes nothing -- never crashes.

    Row selection is test[label_col].notna() -- exactly Stage 5's own run_walk_forward
    filter, so SHAP explains precisely the rows Stage 5 actually predicted. A prior
    version filtered on feature completeness instead (test[feature_columns].notna()),
    which is wrong on two counts: XGBoost/SHAP both handle NaN features natively via
    their own missing-value routing (no need to drop those rows), and it let rows with
    a NaN label (never actually scored by Stage 5) through -- a real bug caught on the
    full-universe run that dropped ~20% of a real fold's true rows while including ones
    Stage 5 never predicted on.
    """
    base_to_domain = {
        base: domain for domain, bases in feature_domains.items() for base in bases
    }
    domain_totals: dict[str, list[float]] = {domain: [] for domain in feature_domains}

    for fold in folds:
        _, test = split_fold(table, entry_date_col, fold)
        test = test[test[label_col].notna()]
        if len(test) == 0:
            continue
        model = models[fold.test_year]
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(test[feature_columns])
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

        fold_totals = {domain: 0.0 for domain in feature_domains}
        for col, importance in zip(feature_columns, mean_abs_shap):
            domain = base_to_domain.get(strip_horizon_suffix(col))
            if domain is not None:
                fold_totals[domain] += importance
        for domain, total in fold_totals.items():
            domain_totals[domain].append(total)

    return pd.DataFrame({
        "domain": list(domain_totals.keys()),
        "mean_abs_shap": [np.mean(v) if v else 0.0 for v in domain_totals.values()],
    })
