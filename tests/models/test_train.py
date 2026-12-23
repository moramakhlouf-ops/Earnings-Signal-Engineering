import numpy as np
import pandas as pd

from src.models.folds import generate_annual_folds
from src.models.train import run_walk_forward


def test_run_walk_forward_produces_one_prediction_row_per_test_year_event():
    rng = np.random.default_rng(0)
    n_per_year = 40
    years = [2015, 2016, 2017, 2018, 2019]
    rows = []
    for year in years:
        dates = pd.date_range(f"{year}-02-01", periods=n_per_year, freq="3D")
        for d in dates:
            rows.append(d)
    entry_dates = pd.Series(rows)
    n = len(entry_dates)
    signal = rng.normal(size=n)
    events = pd.DataFrame({
        "ticker": [f"T{i % 5}" for i in range(n)],
        "earnings_date": entry_dates,
        "entry_date": entry_dates,
        "exit_date": entry_dates + pd.Timedelta(days=1),
        "signal": signal,
        "forward_return_pct": signal,
        "label": (signal > 0).astype(float),
    })

    folds = generate_annual_folds(first_test_year=2018, last_test_year=2019)
    grid = [
        {"max_depth": 2, "n_estimators": 20, "learning_rate": 0.3},
        {"max_depth": 3, "n_estimators": 20, "learning_rate": 0.3},
    ]

    predictions, fold_hyperparams = run_walk_forward(
        events, ["signal"], "label", "entry_date", "exit_date",
        folds, grid, inner_train_fraction=0.8, random_state=42,
    )

    # One prediction per test-year event: 2018 and 2019 each contribute n_per_year rows.
    assert len(predictions) == 2 * n_per_year
    assert set(predictions["test_year"]) == {2018, 2019}
    assert set(predictions.columns) >= {
        "ticker", "earnings_date", "entry_date", "forward_return_pct", "label",
        "test_year", "predicted_proba", "predicted_label",
    }
    assert predictions["predicted_proba"].between(0, 1).all()

    # One hyperparameter row per fold.
    assert len(fold_hyperparams) == 2
    assert set(fold_hyperparams["test_year"]) == {2018, 2019}
    assert "inner_val_auc" in fold_hyperparams.columns
    assert "test_auc" in fold_hyperparams.columns
