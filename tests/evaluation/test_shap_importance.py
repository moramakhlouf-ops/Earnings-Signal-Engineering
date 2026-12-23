import numpy as np
import pandas as pd

from src.evaluation.shap_importance import (
    compute_shap_domain_importance,
    retrain_fold_models,
    strip_horizon_suffix,
)
from src.models.folds import Fold


def test_strip_horizon_suffix_removes_t3_or_t0_only():
    assert strip_horizon_suffix("return_5d_t3") == "return_5d"
    assert strip_horizon_suffix("return_5d_t0") == "return_5d"
    assert strip_horizon_suffix("vix_level") == "vix_level"


def _synthetic_table():
    rng = np.random.default_rng(0)
    n = 400
    macro_feat = rng.uniform(-1, 1, n)   # drives the label
    noise_feat = rng.uniform(-1, 1, n)   # unrelated to the label
    label = (macro_feat > 0).astype(float)
    dates = pd.date_range("2015-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "vix_level": macro_feat, "return_5d": noise_feat, "label": label,
        "entry_date": dates, "exit_date": dates + pd.Timedelta(days=1),
    })


def _test_fold():
    return [Fold(
        test_year=2016, test_start=pd.Timestamp("2016-01-01"), test_end=pd.Timestamp("2016-02-05"),
    )]


def test_retrain_fold_models_returns_a_fitted_model_per_fold():
    table = _synthetic_table()
    folds = _test_fold()
    grid = [
        {"max_depth": 2, "n_estimators": 20, "learning_rate": 0.3},
        {"max_depth": 3, "n_estimators": 20, "learning_rate": 0.3},
    ]

    models = retrain_fold_models(
        table, ["vix_level", "return_5d"], "label", "entry_date", "exit_date",
        folds, grid, inner_train_fraction=0.8, random_state=42,
    )

    assert set(models.keys()) == {2016}
    # A fitted model can predict.
    proba = models[2016].predict_proba(table[["vix_level", "return_5d"]].iloc[:5])
    assert proba.shape == (5, 2)


def test_compute_shap_domain_importance_attributes_more_weight_to_the_driving_domain():
    table = _synthetic_table()
    folds = _test_fold()
    grid = [{"max_depth": 3, "n_estimators": 30, "learning_rate": 0.3}]

    models = retrain_fold_models(
        table, ["vix_level", "return_5d"], "label", "entry_date", "exit_date",
        folds, grid, inner_train_fraction=0.8, random_state=42,
    )
    feature_domains = {"macro": ["vix_level"], "technical": ["return_5d"]}

    result = compute_shap_domain_importance(
        models, table, ["vix_level", "return_5d"], folds, "entry_date", "label", feature_domains,
    )

    macro_importance = result[result["domain"] == "macro"]["mean_abs_shap"].iloc[0]
    technical_importance = result[result["domain"] == "technical"]["mean_abs_shap"].iloc[0]
    assert macro_importance > technical_importance


def test_compute_shap_domain_importance_uses_label_availability_not_feature_completeness():
    # A real bug caught on the actual full-universe run: the old filter dropped any
    # row with an all-NaN feature (about 20% of a real fold), which XGBoost/SHAP both
    # handle natively via their own missing-value routing -- and it FAILED to drop
    # rows with a NaN label that Stage 5 never actually scored. The correct row set is
    # exactly test[label_col].notna(), matching Stage 5's own run_walk_forward filter.
    table = _synthetic_table()
    folds = _test_fold()
    grid = [{"max_depth": 3, "n_estimators": 30, "learning_rate": 0.3}]
    models = retrain_fold_models(
        table, ["vix_level", "return_5d"], "label", "entry_date", "exit_date",
        folds, grid, inner_train_fraction=0.8, random_state=42,
    )
    feature_domains = {"macro": ["vix_level"], "technical": ["return_5d"]}

    baseline = compute_shap_domain_importance(
        models, table, ["vix_level", "return_5d"], folds, "entry_date", "label", feature_domains,
    )

    # Add one extra test-fold row with a NaN feature but a VALID label -- must now be
    # INCLUDED (changes the result), whereas the old feature-completeness filter would
    # have silently dropped it.
    extra_valid_label = table.iloc[[0]].copy()
    extra_valid_label["entry_date"] = pd.Timestamp("2016-01-15")
    extra_valid_label["exit_date"] = pd.Timestamp("2016-01-16")
    extra_valid_label["return_5d"] = float("nan")
    table_with_nan_feature = pd.concat([table, extra_valid_label], ignore_index=True)

    with_nan_feature_row = compute_shap_domain_importance(
        models, table_with_nan_feature, ["vix_level", "return_5d"], folds, "entry_date", "label", feature_domains,
    )
    assert not with_nan_feature_row["mean_abs_shap"].equals(baseline["mean_abs_shap"])

    # Add one extra test-fold row with a NaN label but VALID features -- must be
    # EXCLUDED (result unchanged from baseline), since Stage 5 never scored it.
    extra_nan_label = table.iloc[[1]].copy()
    extra_nan_label["entry_date"] = pd.Timestamp("2016-01-20")
    extra_nan_label["exit_date"] = pd.Timestamp("2016-01-21")
    extra_nan_label["label"] = float("nan")
    table_with_nan_label = pd.concat([table, extra_nan_label], ignore_index=True)

    with_nan_label_row = compute_shap_domain_importance(
        models, table_with_nan_label, ["vix_level", "return_5d"], folds, "entry_date", "label", feature_domains,
    )
    pd.testing.assert_frame_equal(with_nan_label_row, baseline)
