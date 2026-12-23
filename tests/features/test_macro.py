import pandas as pd

from src.features.macro import lookup_raw_macro_values
from src.regime.features import FEATURE_COLUMNS


def _sample_macro_features():
    return pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02", "2020-01-06", "2020-01-08"]),
        "vix_level": [14.0, 15.0, 16.0],
        "term_spread": [0.3, 0.31, 0.32],
        "credit_spread": [1.1, 1.11, 1.12],
        "inflation_yoy": [2.0, 2.0, 2.1],
        "gdp_growth": [1.5, 1.5, 1.6],
    })


def test_lookup_raw_macro_values_uses_most_recent_prior_row():
    macro = _sample_macro_features()
    # exact match, and a date strictly between two known rows (backward as-of)
    dates = pd.Series(pd.to_datetime(["2020-01-06", "2020-01-07"]))

    result = lookup_raw_macro_values(dates, macro)

    assert list(result.columns) == FEATURE_COLUMNS
    assert result.loc[0, "vix_level"] == 15.0   # exact match on 2020-01-06
    assert result.loc[1, "vix_level"] == 15.0   # 2020-01-07 -> most recent prior is 2020-01-06


def test_lookup_raw_macro_values_returns_nan_before_range_start():
    macro = _sample_macro_features()
    dates = pd.Series(pd.to_datetime(["2019-12-31"]))

    result = lookup_raw_macro_values(dates, macro)

    assert result["vix_level"].isna().all()


def test_lookup_raw_macro_values_handles_none_dates_without_crashing():
    # merge_asof RAISES on null keys rather than skipping them (verified directly) —
    # a None/NaT date (an out-of-fitted-range T-3/T0 date, which real events do have)
    # must produce a clean NaN row, not crash the whole lookup.
    macro = _sample_macro_features()
    dates = pd.Series([pd.Timestamp("2020-01-06"), None, pd.Timestamp("2020-01-08")])

    result = lookup_raw_macro_values(dates, macro)

    assert result.loc[0, "vix_level"] == 15.0
    assert pd.isna(result.loc[1, "vix_level"])
    assert result.loc[2, "vix_level"] == 16.0


def test_lookup_raw_macro_values_preserves_row_order_regardless_of_input_order():
    macro = _sample_macro_features()
    # deliberately out-of-order input dates
    dates = pd.Series(pd.to_datetime(["2020-01-08", "2020-01-02"]))

    result = lookup_raw_macro_values(dates, macro)

    assert result.loc[0, "vix_level"] == 16.0
    assert result.loc[1, "vix_level"] == 14.0
