import numpy as np
import pandas as pd

from src.evaluation.shap_importance import retrain_fold_models
from src.hypotheses.h4 import permutation_auc_drops
from src.hypotheses.h4 import test_h4 as run_h4
from src.models.folds import Fold


def _synthetic_table():
    rng = np.random.default_rng(0)
    n = 400
    macro_feat = rng.uniform(-1, 1, n)   # drives the label strongly
    other_feat = rng.uniform(-1, 1, n)   # unrelated to the label
    label = (macro_feat > 0).astype(float)
    dates = pd.date_range("2015-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "vix_level": macro_feat, "return_5d": other_feat, "label": label,
        "entry_date": dates, "exit_date": dates + pd.Timedelta(days=1),
    })


def _test_fold():
    return [Fold(
        test_year=2016, test_start=pd.Timestamp("2016-01-01"), test_end=pd.Timestamp("2016-02-05"),
    )]


def test_permutation_auc_drops_returns_larger_drops_for_the_driving_feature():
    table = _synthetic_table()
    folds = _test_fold()
    grid = [{"max_depth": 3, "n_estimators": 30, "learning_rate": 0.3}]
    models = retrain_fold_models(
        table, ["vix_level", "return_5d"], "label", "entry_date", "exit_date",
        folds, grid, inner_train_fraction=0.8, random_state=42,
    )
    model = models[2016]
    test_rows = table[(table["entry_date"] >= "2016-01-01") & (table["entry_date"] < "2016-02-05")]

    macro_drops = permutation_auc_drops(model, test_rows, ["vix_level", "return_5d"], ["vix_level"], "label", 200, 42)
    other_drops = permutation_auc_drops(model, test_rows, ["vix_level", "return_5d"], ["return_5d"], "label", 200, 43)

    assert macro_drops.mean() > other_drops.mean()


def test_h4_finds_the_driving_domain_significantly_dominant():
    table = _synthetic_table()
    folds = _test_fold()
    grid = [{"max_depth": 3, "n_estimators": 30, "learning_rate": 0.3}]
    models = retrain_fold_models(
        table, ["vix_level", "return_5d"], "label", "entry_date", "exit_date",
        folds, grid, inner_train_fraction=0.8, random_state=42,
    )

    result = run_h4(
        models, table, ["vix_level", "return_5d"], folds, "entry_date", "label",
        ["vix_level"], ["return_5d"], n_resamples=200, random_state=42,
    )

    assert result["mean_diff"] > 0
    assert result["bootstrap_pvalue"] < 0.05
