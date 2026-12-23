import numpy as np
import pandas as pd

from src.regime.tag_events import tag_events


def _small_setup():
    feature_dates = pd.Series(pd.date_range("2020-01-06", periods=5, freq="D"))
    # states: 0,0,1,1,0 ; state 1 is "favorable"
    filtered_probs = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.3, 0.7],
        [0.1, 0.9],
        [0.6, 0.4],
    ])
    trading_calendar = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=15, freq="D"))
    return feature_dates, filtered_probs, trading_calendar


def test_tag_events_resolves_t3_via_trading_day_offset_and_flags_out_of_range_t0():
    # Verified by direct computation before writing this plan (not hand-arithmetic guessed):
    # earnings_date 2020-01-12 is trading_calendar index 11; T-3 -> index 8 -> 2020-01-09,
    # which is feature row 3 (state 1, confidence 0.9, favorable). before_open=True makes
    # T0 = earnings_date itself (2020-01-12), which is past the tiny 5-day feature range
    # used in this test (real feature ranges span years; this just exercises the "date not
    # found" path deliberately, distinct from test 3's before-calendar-start case).
    feature_dates, filtered_probs, trading_calendar = _small_setup()
    events = pd.DataFrame({
        "ticker": ["AAA"],
        "earnings_date": pd.to_datetime(["2020-01-12"]),
        "before_open": [True],
    })

    result = tag_events(
        events, feature_dates, filtered_probs, favorable_state=1,
        confidence_threshold=0.70, trading_calendar=trading_calendar, t_minus_offset_days=3,
    )

    assert result.loc[0, "regime_state_t3"] == 1
    assert abs(result.loc[0, "regime_confidence_t3"] - 0.9) < 1e-9
    assert result.loc[0, "favorable_regime_t3"] == True

    assert pd.isna(result.loc[0, "regime_state_t0"])
    assert pd.isna(result.loc[0, "regime_confidence_t0"])
    assert result.loc[0, "favorable_regime_t0"] == False


def test_tag_events_before_open_uses_same_day_for_t0():
    feature_dates, filtered_probs, trading_calendar = _small_setup()
    events = pd.DataFrame({
        "ticker": ["BBB"],
        "earnings_date": pd.to_datetime(["2020-01-08"]),  # trading_calendar[7], feature row 2
        "before_open": [True],
    })

    result = tag_events(
        events, feature_dates, filtered_probs, favorable_state=1,
        confidence_threshold=0.70, trading_calendar=trading_calendar, t_minus_offset_days=3,
    )

    assert result.loc[0, "regime_state_t0"] == 1  # feature row 2 -> state 1
    assert abs(result.loc[0, "regime_confidence_t0"] - 0.7) < 1e-9
    assert result.loc[0, "favorable_regime_t0"] == True  # exactly at threshold


def test_tag_events_before_open_snaps_forward_from_a_non_trading_day():
    # Regression test for the fix that routes before_open=True's T0 through
    # shift_trading_days(..., 0, ...) instead of using earnings_date raw. The
    # calendar here has a real gap (skips the 2020-01-11/12 weekend) so an
    # earnings_date landing on a non-trading day actually exercises the snap.
    feature_dates = pd.Series(pd.to_datetime(["2020-01-10", "2020-01-13", "2020-01-14"]))
    filtered_probs = np.array([
        [0.9, 0.1],
        [0.2, 0.8],
        [0.3, 0.7],
    ])
    trading_calendar = pd.DatetimeIndex(pd.to_datetime(
        ["2020-01-08", "2020-01-09", "2020-01-10", "2020-01-13", "2020-01-14"]
    ))
    events = pd.DataFrame({
        "ticker": ["DDD"],
        "earnings_date": pd.to_datetime(["2020-01-11"]),  # a Saturday, not a trading day
        "before_open": [True],
    })

    result = tag_events(
        events, feature_dates, filtered_probs, favorable_state=1,
        confidence_threshold=0.70, trading_calendar=trading_calendar, t_minus_offset_days=3,
    )

    # Snaps forward to the next trading day (2020-01-13, a Monday) -> feature row 1 -> state 1, conf 0.8
    assert result.loc[0, "regime_state_t0"] == 1
    assert abs(result.loc[0, "regime_confidence_t0"] - 0.8) < 1e-9
    assert result.loc[0, "favorable_regime_t0"] == True


def test_tag_events_flags_dates_outside_feature_range_without_crashing():
    feature_dates, filtered_probs, trading_calendar = _small_setup()
    events = pd.DataFrame({
        "ticker": ["CCC"],
        "earnings_date": pd.to_datetime(["2020-01-01"]),  # T-3 falls before trading_calendar start
        "before_open": [True],
    })

    result = tag_events(
        events, feature_dates, filtered_probs, favorable_state=1,
        confidence_threshold=0.70, trading_calendar=trading_calendar, t_minus_offset_days=3,
    )

    assert pd.isna(result.loc[0, "regime_state_t3"])
    assert pd.isna(result.loc[0, "regime_confidence_t3"])
    assert result.loc[0, "favorable_regime_t3"] == False
