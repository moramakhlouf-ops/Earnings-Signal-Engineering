import numpy as np
import pandas as pd

from src.evaluation.pead_baseline import construct_pead_trades


def _sample_events():
    return pd.DataFrame({
        "ticker": ["AAA", "BBB", "CCC"],
        "earnings_date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-02"]),
        "entry_date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-02"]),
        "exit_date": pd.to_datetime(["2020-01-09", "2020-01-09", "2020-01-09"]),
        "surprise_direction": [1, 0, -1],  # beat, in-line (skip), miss
        "atr_pct": [2.0, 2.0, 2.0],
    })


def _sample_prices():
    calendar = pd.bdate_range("2020-01-02", periods=10)
    rows = []
    for ticker, base in [("AAA", 100.0), ("BBB", 100.0), ("CCC", 100.0)]:
        for date in calendar:
            rows.append({"ticker": ticker, "date": date, "high": base + 1, "low": base - 1, "close": base})
    return pd.DataFrame(rows)


def test_construct_pead_trades_goes_long_on_a_beat_and_short_on_a_miss():
    events = _sample_events()
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))

    trades = construct_pead_trades(
        events, prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, flat_position_size_pct=0.02,
    )

    # BBB (in-line, surprise_direction=0) is skipped -> 2 trades remain.
    assert len(trades) == 2
    aaa = trades[trades["ticker"] == "AAA"].iloc[0]
    ccc = trades[trades["ticker"] == "CCC"].iloc[0]
    assert aaa["direction"] == "long"
    assert ccc["direction"] == "short"


def test_construct_pead_trades_uses_flat_position_size_regardless_of_surprise_size():
    events = _sample_events()
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))

    trades = construct_pead_trades(
        events, prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, flat_position_size_pct=0.02,
    )

    assert (trades["position_size_pct"] == 0.02).all()


def test_construct_pead_trades_skips_an_event_whose_exit_date_is_nat_without_crashing():
    # A real bug caught on the actual full-universe run: an event whose entry_date is
    # too close to the end of the available price history has NO valid exit_date (the
    # 20-trading-day holding period would run past the calendar's last date) --
    # compute_exit_dates correctly returns NaT for it upstream, but construct_pead_trades
    # must skip it explicitly, not hand NaT to simulate_trade_exit (which crashed with
    # an IndexError trying to index the calendar at "position 2765 of a 2765-length
    # calendar" -- NaT sorts as if it were after every real date).
    events = pd.DataFrame({
        "ticker": ["AAA"],
        "earnings_date": pd.to_datetime(["2020-01-02"]),
        "entry_date": pd.to_datetime(["2020-01-02"]),
        "exit_date": pd.to_datetime([pd.NaT]),
        "surprise_direction": [1],
        "atr_pct": [2.0],
    })
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))

    trades = construct_pead_trades(
        events, prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, flat_position_size_pct=0.02,
    )

    assert len(trades) == 0


def test_construct_pead_trades_skips_an_event_with_missing_surprise_direction():
    # A real bug caught on the actual full-universe run (30 real events): NaN
    # surprise_direction is not == 0, so the old skip check let it through, and
    # `direction = "long" if ... == 1 else "short"` silently turned every one of those
    # 30 events into a SHORT trade with no surprise information behind it at all.
    events = pd.DataFrame({
        "ticker": ["AAA"],
        "earnings_date": pd.to_datetime(["2020-01-02"]),
        "entry_date": pd.to_datetime(["2020-01-02"]),
        "exit_date": pd.to_datetime(["2020-01-09"]),
        "surprise_direction": [np.nan],
        "atr_pct": [2.0],
    })
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))

    trades = construct_pead_trades(
        events, prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, flat_position_size_pct=0.02,
    )

    assert len(trades) == 0
