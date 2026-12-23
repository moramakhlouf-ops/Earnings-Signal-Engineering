import numpy as np
import pandas as pd

from src.features.technical import (
    REACTION_FEATURE_COLUMNS,
    SETUP_FEATURE_COLUMNS,
    build_reaction_features,
    compute_technical_indicators,
    lookup_setup_features,
)

CONFIG = {
    "return_windows_days": [5, 10, 20, 60],
    "sma_windows_days": [20, 50, 200],
    "atr_window_days": 14,
    "rsi_window_days": 14,
    "volume_avg_window_days": 20,
}


def _synthetic_prices(n=250, ticker="AAA", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0.1, 1.0, n)
    low = close - rng.uniform(0.1, 1.0, n)
    open_ = close + rng.normal(0, 0.3, n)
    volume = rng.integers(1_000_000, 2_000_000, n)
    return pd.DataFrame({
        "date": dates, "ticker": ticker, "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })


def test_compute_technical_indicators_columns_and_burn_in():
    prices = _synthetic_prices(n=250)

    result = compute_technical_indicators(prices, CONFIG)

    for col in SETUP_FEATURE_COLUMNS:
        assert col in result.columns
    # SMA200 needs 200 prior closes (min_periods=200) -> first 199 rows are NaN
    assert result["price_vs_sma200"].iloc[:199].isna().all()
    assert result["price_vs_sma200"].iloc[199:].notna().all()


def test_compute_technical_indicators_rsi_stays_in_valid_range():
    prices = _synthetic_prices(n=250)
    result = compute_technical_indicators(prices, CONFIG)

    valid_rsi = result["rsi_14"].dropna()
    assert len(valid_rsi) > 0
    assert (valid_rsi >= 0).all() and (valid_rsi <= 100).all()


def test_compute_technical_indicators_atr_pct_is_positive():
    prices = _synthetic_prices(n=250)
    result = compute_technical_indicators(prices, CONFIG)

    valid_atr = result["atr_pct"].dropna()
    assert len(valid_atr) > 0
    assert (valid_atr > 0).all()


def test_rsi_and_atr_match_an_independently_computed_reference_value():
    # The "stays in [0,100]" / "stays positive" tests above can pass on a subtly
    # wrong formula. This test is the hand/independently-verified check the design
    # spec explicitly called for: re-implemented pandas' own ewm(alpha=1/14,
    # adjust=False) recursion (avg[t] = alpha*x[t] + (1-alpha)*avg[t-1], seeded at
    # the first value) in a plain Python loop OUTSIDE pandas, confirmed it matches
    # pandas' ewm() output at every point for this exact fixture, and used that to
    # derive these two reference values before writing this test.
    closes = [100, 102, 101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108,
              107, 109, 108, 110, 109, 111]
    dates = pd.bdate_range("2020-01-01", periods=len(closes))
    prices = pd.DataFrame({
        "date": dates, "ticker": "AAA",
        "open": closes, "high": [c + 1 for c in closes], "low": [c - 1 for c in closes],
        "close": closes, "volume": [1_000_000] * len(closes),
    })

    result = compute_technical_indicators(prices, CONFIG)

    assert abs(result.loc[14, "rsi_14"] - 79.89509328315427) < 1e-9
    assert abs(result.loc[14, "atr_pct"] - 2.159696814369742) < 1e-9


def test_lookup_setup_features_matches_most_recent_prior_row_per_ticker():
    prices = pd.concat([_synthetic_prices(n=250, ticker="AAA", seed=1),
                         _synthetic_prices(n=250, ticker="BBB", seed=2)], ignore_index=True)
    indicators = compute_technical_indicators(prices, CONFIG)
    row = indicators[indicators["ticker"] == "AAA"].iloc[220]

    result = lookup_setup_features(
        tickers=pd.Series(["AAA"]), dates=pd.Series([row["date"]]), indicators=indicators,
    )

    assert list(result.columns) == SETUP_FEATURE_COLUMNS
    assert abs(result.loc[0, "rsi_14"] - row["rsi_14"]) < 1e-9


def test_lookup_setup_features_handles_none_dates_without_crashing():
    # merge_asof RAISES on null keys (verified directly) — a None date (an event
    # outside the fitted range) must produce a clean NaN row, not crash the lookup.
    prices = _synthetic_prices(n=250, ticker="AAA", seed=4)
    indicators = compute_technical_indicators(prices, CONFIG)
    row = indicators.iloc[220]

    result = lookup_setup_features(
        tickers=pd.Series(["AAA", "AAA"]),
        dates=pd.Series([row["date"], None]),
        indicators=indicators,
    )

    assert abs(result.loc[0, "rsi_14"] - row["rsi_14"]) < 1e-9
    assert result.loc[1].isna().all()


def test_build_reaction_features_handles_none_dates_without_crashing():
    prices = _synthetic_prices(n=250, ticker="AAA", seed=5)
    indicators = compute_technical_indicators(prices, CONFIG)
    day_before = prices.iloc[220]
    reaction = prices.iloc[221]

    result = build_reaction_features(
        tickers=pd.Series(["AAA", "AAA"]),
        reaction_dates=pd.Series([reaction["date"], None]),
        day_before_dates=pd.Series([day_before["date"], None]),
        prices=prices, indicators=indicators,
    )

    assert result.loc[0].notna().all()
    assert result.loc[1].isna().all()


def test_build_reaction_features_computes_gap_return_and_volume_ratio():
    prices = _synthetic_prices(n=250, ticker="AAA", seed=3)
    indicators = compute_technical_indicators(prices, CONFIG)
    day_before = prices.iloc[220]
    reaction = prices.iloc[221]

    result = build_reaction_features(
        tickers=pd.Series(["AAA"]),
        reaction_dates=pd.Series([reaction["date"]]),
        day_before_dates=pd.Series([day_before["date"]]),
        prices=prices, indicators=indicators,
    )

    assert list(result.columns) == REACTION_FEATURE_COLUMNS
    expected_gap = (reaction["open"] / day_before["close"] - 1) * 100
    expected_day_return = (reaction["close"] / day_before["close"] - 1) * 100
    assert abs(result.loc[0, "announcement_gap_pct"] - expected_gap) < 1e-9
    assert abs(result.loc[0, "announcement_day_return_pct"] - expected_day_return) < 1e-9


def test_build_reaction_features_requires_an_exact_date_match_not_a_stale_fallback():
    # Regression test: reaction_date/day_before_date are already-resolved real
    # trading days by the time the joiner calls this function. If `prices` is
    # genuinely missing a row for one of those exact dates (a data gap), this
    # must produce NaN, never silently substitute an earlier day's OHLCV as if
    # it were that date's real value.
    prices = _synthetic_prices(n=250, ticker="AAA", seed=6)
    indicators = compute_technical_indicators(prices, CONFIG)
    day_before = prices.iloc[220]
    # +3650 days (~10 years) guarantees a date far outside this ~1-year synthetic
    # panel's actual range, regardless of which weekday `day_before` lands on —
    # a same-week "+1 day" offset would sometimes land on a real business day.
    fake_reaction_date = day_before["date"] + pd.Timedelta(days=3650)

    result = build_reaction_features(
        tickers=pd.Series(["AAA"]),
        reaction_dates=pd.Series([fake_reaction_date]),
        day_before_dates=pd.Series([day_before["date"]]),
        prices=prices, indicators=indicators,
    )

    assert result.loc[0].isna().all()
