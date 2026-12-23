"""Primary walk-forward orchestration (design spec Section 3-4): for each annual fold,
embargo the training window, run the nested hyperparameter search on that fold's own
training data, refit the winning config on the full embargoed window, and predict the
fold's test year. Concatenated fold predictions ARE the out-of-sample prediction set
Stage 6 (backtest) and the hypotheses consume — there is no separate final refit.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.models.folds import Fold, apply_embargo, split_fold
from src.models.search import select_best_config


def run_walk_forward(
    events: pd.DataFrame, feature_columns: list[str], label_col: str,
    entry_date_col: str, exit_date_col: str, folds: list[Fold],
    grid: list[dict], inner_train_fraction: float, random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the primary annual walk-forward for one horizon.

    Returns (predictions, fold_hyperparams). predictions has one row per test-year
    event with predicted_proba/predicted_label alongside the actual label and
    forward_return_pct. fold_hyperparams has one row per fold with its chosen config
    plus inner-validation and test-year AUC — an audit trail only; Stage 7 owns
    aggregate metric reporting.
    """
    prediction_rows, hyperparam_rows = [], []
    for fold in folds:
        train_candidates, test = split_fold(events, entry_date_col, fold)
        fold_train = apply_embargo(train_candidates, exit_date_col, fold.test_start)
        fold_train = fold_train[fold_train[label_col].notna()]
        test_valid = test[test[label_col].notna()]

        best_config, inner_val_auc = select_best_config(
            fold_train, feature_columns, label_col, entry_date_col, exit_date_col,
            inner_train_fraction, grid, random_state,
        )

        model = XGBClassifier(**best_config, random_state=random_state)
        model.fit(fold_train[feature_columns], fold_train[label_col])
        proba = model.predict_proba(test_valid[feature_columns])[:, 1]
        test_auc = (
            roc_auc_score(test_valid[label_col], proba)
            if test_valid[label_col].nunique() > 1 else float("nan")
        )

        preds = test_valid[
            ["ticker", "earnings_date", entry_date_col, "forward_return_pct", label_col]
        ].copy()
        preds = preds.rename(columns={entry_date_col: "entry_date", label_col: "label"})
        preds["test_year"] = fold.test_year
        preds["predicted_proba"] = proba
        preds["predicted_label"] = (proba >= 0.5).astype(float)
        prediction_rows.append(preds)

        hyperparam_rows.append({
            "test_year": fold.test_year, **best_config,
            "inner_val_auc": inner_val_auc, "test_auc": test_auc,
        })

    predictions = pd.concat(prediction_rows, ignore_index=True)
    fold_hyperparams = pd.DataFrame(hyperparam_rows)
    return predictions, fold_hyperparams
