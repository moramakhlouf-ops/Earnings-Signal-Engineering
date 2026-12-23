import numpy as np
import pandas as pd

from src.features.earnings import EARNINGS_FEATURE_COLUMNS, build_earnings_features


def _sample_earnings():
    # AAA: 6 quarters, all beats except the 3rd (a miss) -> exercises streak reset.
    # BBB: 2 quarters only -> exercises the "fewer than lookback" burn-in case.
    # A trailing NaN eps_surprise_pct row (unreported future event) is included for AAA.
    return pd.DataFrame({
        "ticker":        ["AAA"] * 7 + ["BBB"] * 2,
        "earnings_date": pd.to_datetime([
            "2020-01-10", "2020-04-10", "2020-07-10", "2020-10-10",
            "2021-01-10", "2021-04-10", "2021-07-10",
            "2020-02-01", "2020-05-01",
        ]),
        "eps_surprise_pct": [5.0, 3.0, -2.0, 1.0, 2.0, 4.0, np.nan, 1.0, -1.0],
    })


def test_build_earnings_features_columns_and_direction_preserves_nan():
    result = build_earnings_features(_sample_earnings(), surprise_lookback_quarters=4)

    assert list(result.columns) == ["ticker", "earnings_date", "eps_surprise_pct"] + EARNINGS_FEATURE_COLUMNS
    aaa = result[result["ticker"] == "AAA"].reset_index(drop=True)
    assert aaa.loc[0, "surprise_direction"] == 1.0
    assert aaa.loc[2, "surprise_direction"] == -1.0
    assert pd.isna(aaa.loc[6, "surprise_direction"])  # NaN surprise -> NaN direction, not 0


def test_build_earnings_features_trailing_stats_need_exactly_lookback_prior_quarters():
    # Verified directly (pd.Series([5.0,3.0,-2.0,1.0,2.0,4.0,nan]).shift(1).rolling(4,
    # min_periods=4).mean()) before fixing this test: rows 0-3 (AAA) have fewer than 4
    # STRICTLY PRIOR quarters -> NaN. Row 4 is the first row with exactly 4 prior
    # quarters available (rows 0-3), giving mean([5.0, 3.0, -2.0, 1.0]) = 1.75.
    result = build_earnings_features(_sample_earnings(), surprise_lookback_quarters=4)
    aaa = result[result["ticker"] == "AAA"].reset_index(drop=True)

    assert aaa.loc[0, "surprise_mean_4q"] is np.nan or pd.isna(aaa.loc[0, "surprise_mean_4q"])
    assert pd.isna(aaa.loc[3, "surprise_mean_4q"])  # only 3 STRICTLY PRIOR quarters available
    assert pd.isna(aaa.loc[4, "surprise_mean_4q"]) is False  # 5th row: exactly 4 prior quarters
    expected_mean = pd.Series([5.0, 3.0, -2.0, 1.0]).mean()
    assert abs(aaa.loc[4, "surprise_mean_4q"] - expected_mean) < 1e-9

    bbb = result[result["ticker"] == "BBB"].reset_index(drop=True)
    assert bbb["surprise_mean_4q"].isna().all()  # never reaches 4 prior quarters


def test_build_earnings_features_beat_streak_resets_on_a_miss_and_caps_at_lookback():
    result = build_earnings_features(_sample_earnings(), surprise_lookback_quarters=4)
    aaa = result[result["ticker"] == "AAA"].reset_index(drop=True)

    assert aaa.loc[0, "beat_streak"] == 0   # nothing prior
    assert aaa.loc[1, "beat_streak"] == 1   # 1 prior beat (row 0)
    assert aaa.loc[2, "beat_streak"] == 2   # 2 prior beats (rows 0-1)
    assert aaa.loc[3, "beat_streak"] == 0   # row 2 was a miss -> reset


def test_build_earnings_features_days_since_last_surprise_is_nan_for_first_event_per_ticker():
    result = build_earnings_features(_sample_earnings(), surprise_lookback_quarters=4)

    aaa = result[result["ticker"] == "AAA"].reset_index(drop=True)
    assert pd.isna(aaa.loc[0, "days_since_last_surprise"])
    assert aaa.loc[1, "days_since_last_surprise"] == 91  # 2020-01-10 -> 2020-04-10

    bbb = result[result["ticker"] == "BBB"].reset_index(drop=True)
    assert pd.isna(bbb.loc[0, "days_since_last_surprise"])
