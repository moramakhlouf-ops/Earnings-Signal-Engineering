import numpy as np
import pandas as pd

from src.models.search import expand_grid, select_best_config


def test_expand_grid_produces_the_full_cartesian_product():
    grid_spec = {"max_depth": [3, 6], "learning_rate": [0.05, 0.1]}

    grid = expand_grid(grid_spec)

    assert len(grid) == 4
    assert {"max_depth": 3, "learning_rate": 0.05} in grid
    assert {"max_depth": 3, "learning_rate": 0.1} in grid
    assert {"max_depth": 6, "learning_rate": 0.05} in grid
    assert {"max_depth": 6, "learning_rate": 0.1} in grid


def test_select_best_config_picks_the_config_that_can_actually_fit_the_data():
    # Verified before writing this test: a noiseless XOR-style label (positive iff
    # exactly one of x, y is positive) cannot be separated by any single axis-aligned
    # split, so a max_depth=1 tree is stuck near chance (AUC ~0.5). max_depth=3 easily
    # captures it (two splits: one on x, one on y within each branch) and scores far
    # higher. This gives a deterministic, non-flaky "correct" answer for the search to
    # find, unlike a fixture where both configs fit comparably well.
    rng = np.random.default_rng(0)
    n = 800
    x = rng.uniform(-1, 1, n)
    y = rng.uniform(-1, 1, n)
    label = ((x > 0) != (y > 0)).astype(float)

    entry_dates = pd.date_range("2015-01-01", periods=n, freq="D")
    fold_train = pd.DataFrame({
        "x": x, "y": y, "label": label,
        "entry_date": entry_dates,
        "exit_date": entry_dates + pd.Timedelta(days=1),
    })

    grid = [
        {"max_depth": 1, "n_estimators": 50, "learning_rate": 0.3},
        {"max_depth": 3, "n_estimators": 50, "learning_rate": 0.3},
    ]

    best_config, best_auc = select_best_config(
        fold_train, ["x", "y"], "label", "entry_date", "exit_date",
        inner_train_fraction=0.8, grid=grid, random_state=42,
    )

    assert best_config == {"max_depth": 3, "n_estimators": 50, "learning_rate": 0.3}
    assert best_auc > 0.9
