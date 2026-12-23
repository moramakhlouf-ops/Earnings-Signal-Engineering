"""H4 -- Macro Domain Dominance: the macro feature domain's contribution to model
predictions is significantly larger than the earnings and technical domains', for a
given signal horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.hypotheses.bootstrap import bootstrap_difference_test
from src.models.folds import Fold, split_fold


def permutation_auc_drops(
    model: XGBClassifier, test_rows: pd.DataFrame, feature_columns: list[str],
    domain_columns: list[str], label_col: str, n_resamples: int, random_state: int,
) -> np.ndarray:
    """Permute domain_columns' values and measure the resulting AUC drop, per
    resample, so two domains' distributions can be compared directly via a
    difference-of-means test.
    """
    rng = np.random.default_rng(random_state)
    X = test_rows[feature_columns]
    y = test_rows[label_col]

    real_proba = model.predict_proba(X)[:, 1]
    real_auc = roc_auc_score(y, real_proba)

    drops = np.empty(n_resamples)
    for i in range(n_resamples):
        X_permuted = X.copy()
        for col in domain_columns:
            X_permuted[col] = rng.permutation(X_permuted[col].to_numpy())
        permuted_proba = model.predict_proba(X_permuted)[:, 1]
        permuted_auc = roc_auc_score(y, permuted_proba)
        drops[i] = real_auc - permuted_auc
    return drops


def test_h4(
    models: dict[int, XGBClassifier], table: pd.DataFrame, feature_columns: list[str],
    folds: list[Fold], entry_date_col: str, label_col: str,
    macro_columns: list[str], other_columns: list[str],
    n_resamples: int, random_state: int,
) -> dict:
    """One-sided: macro's AUC-drop distribution (pooled across folds) has a
    significantly higher mean than `other_columns`'s.
    """
    macro_all, other_all = [], []
    for fold in folds:
        _, test = split_fold(table, entry_date_col, fold)
        test = test[test[label_col].notna()]
        if len(test) == 0:
            continue
        model = models[fold.test_year]
        macro_all.append(
            permutation_auc_drops(model, test, feature_columns, macro_columns, label_col, n_resamples, random_state)
        )
        other_all.append(
            permutation_auc_drops(model, test, feature_columns, other_columns, label_col, n_resamples, random_state + 1)
        )

    macro_pooled = pd.Series(np.concatenate(macro_all))
    other_pooled = pd.Series(np.concatenate(other_all))
    return bootstrap_difference_test(macro_pooled, other_pooled, n_resamples, random_state)
