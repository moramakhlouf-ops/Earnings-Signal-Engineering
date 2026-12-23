"""Regression coverage for scripts/run_feature_selection.py's `_select_for_horizon`.

Both real defects this pipeline has already had (a boolean-column silently excluded
from BOTH the kept list and the drop log, and a non-chronological train/holdout
split) lived entirely inside `_select_for_horizon`, which otherwise had zero test
coverage. These tests pin down both fixes so a future edit can't silently
reintroduce either bug.

`scripts/run_feature_selection.py` isn't an importable package module (it's an
entry-point script under `scripts/`), so it's loaded directly via importlib.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.targets import resolve_entry_dates

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_feature_selection.py"
_spec = importlib.util.spec_from_file_location("run_feature_selection", _SCRIPT_PATH)
run_feature_selection = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_feature_selection)


def _build_fixture(n=40, holding_period_days=3, seed=7):
    """Synthetic (features, events_with_dates, prices, trading_calendar, config)
    fixture shaped like the real pipeline's inputs to `_select_for_horizon`, small
    enough to run fast but large enough for XGBoost to fit without erroring.
    """
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=150))
    tickers = ["AAA", "BBB"]
    rng = np.random.default_rng(seed)

    prices = pd.concat(
        [
            pd.DataFrame({
                "date": calendar, "ticker": ticker,
                "close": 100 + np.cumsum(rng.normal(0, 1, len(calendar))),
            })
            for ticker in tickers
        ],
        ignore_index=True,
    )

    # Positions deliberately NOT drawn in increasing order, so the events frame's
    # native row order is not already chronological by entry date (mirrors the real
    # pipeline, where ingestion's native order is ticker-clustered, not time-ordered).
    positions = rng.integers(10, len(calendar) - holding_period_days - 5, size=n)
    events = pd.DataFrame({
        "ticker": rng.choice(tickers, size=n),
        "earnings_date": calendar[positions],
        "before_open": rng.choice([True, False], size=n),
    })

    # Real resolve_entry_dates (Stage 4's own target-date logic), not a hand-rolled
    # substitute, so this fixture's events_with_dates matches what main() produces.
    events_with_dates = resolve_entry_dates(events, calendar, t_minus_offset_days=3)

    # features frame is row-for-row aligned with events by construction (same
    # positional order), satisfying the alignment guard in _select_for_horizon.
    features = pd.DataFrame({
        "ticker": events["ticker"].values,
        "earnings_date": events["earnings_date"].values,
        "numeric_feature_t3": rng.normal(size=n),
        "boolean_feature_t3": rng.choice([True, False], size=n).astype(bool),
    })

    config = {
        "target": {"holding_period_days": holding_period_days},
        "feature_selection": {
            "correlation_threshold": 0.95,
            "importance_threshold_pct": 1.0,
            "baseline_model": {"max_depth": 2, "n_estimators": 20, "learning_rate": 0.3, "random_state": 0},
            "train_split_fraction": 0.8,
        },
    }
    return features, events_with_dates, prices, calendar, config


def test_select_for_horizon_accounts_for_every_raw_feature_column():
    # Regression test for the boolean-column-exclusion bug: a boolean feature
    # (e.g. favorable_regime_t3) must end up in EITHER `kept` OR the drop_log's
    # `dropped` values -- never silently missing from both, which is exactly what
    # the original bug did (booleans were excluded from correlation filtering AND
    # never added to the importance-pruning candidate list either).
    features, events_with_dates, prices, calendar, config = _build_fixture()

    kept, labels, drop_log = run_feature_selection._select_for_horizon(
        "t3", features, events_with_dates, prices, calendar, config,
    )

    feature_columns = [c for c in features.columns if c.endswith("_t3")]
    accounted_for = set(kept) | {entry["dropped"] for entry in drop_log}
    assert accounted_for == set(feature_columns)
    assert "boolean_feature_t3" in accounted_for


def test_select_for_horizon_raises_on_misaligned_features_and_events():
    # Regression test for the row-alignment guard (finding #2): if features and
    # events_with_dates are not row-aligned by (ticker, earnings_date), the
    # function must fail loudly rather than silently pair the wrong label with the
    # wrong feature row.
    features, events_with_dates, prices, calendar, config = _build_fixture()
    misaligned_features = features.copy()
    misaligned_features["ticker"] = misaligned_features["ticker"].iloc[::-1].values

    try:
        run_feature_selection._select_for_horizon(
            "t3", misaligned_features, events_with_dates, prices, calendar, config,
        )
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_chronological_sort_order_reorders_non_chronological_entry_dates():
    # Regression test for the non-chronological-split bug: given entry dates in a
    # deliberately non-chronological order, `_chronological_sort_order` must return
    # an index that sorts them ascending.
    events_with_dates = pd.DataFrame({
        "ticker": ["AAA", "BBB", "CCC", "DDD", "EEE"],
        "t3_entry_date": pd.to_datetime(
            ["2020-03-01", "2020-01-01", "2020-05-01", "2020-02-01", "2020-04-01"]
        ),
    })

    sort_order = run_feature_selection._chronological_sort_order(events_with_dates, "t3_entry_date")
    sorted_dates = events_with_dates.loc[sort_order, "t3_entry_date"]

    assert sorted_dates.is_monotonic_increasing
    assert list(sorted_dates) == sorted(events_with_dates["t3_entry_date"])
