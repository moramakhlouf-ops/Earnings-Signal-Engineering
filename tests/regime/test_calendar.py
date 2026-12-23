import pandas as pd

from src.regime.calendar import build_trading_calendar, shift_trading_days


def test_build_trading_calendar_dedupes_and_sorts():
    prices = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-02", "2020-01-06"]),
        "ticker": ["AAPL", "AAPL", "MSFT", "AAPL"],
    })

    calendar = build_trading_calendar(prices)

    assert list(calendar) == list(pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))


def test_shift_trading_days_moves_by_the_requested_offset():
    calendar = pd.DatetimeIndex(pd.to_datetime(
        ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"]
    ))

    result = shift_trading_days(pd.Timestamp("2020-01-07"), -3, calendar)

    assert result == pd.Timestamp("2020-01-02")


def test_shift_trading_days_snaps_forward_when_date_not_on_calendar():
    calendar = pd.DatetimeIndex(pd.to_datetime(["2020-01-02", "2020-01-06", "2020-01-07"]))

    # 2020-01-04 (Saturday) isn't in the calendar; should anchor to 2020-01-06 first, then shift.
    result = shift_trading_days(pd.Timestamp("2020-01-04"), 1, calendar)

    assert result == pd.Timestamp("2020-01-07")


def test_shift_trading_days_returns_none_past_calendar_start():
    calendar = pd.DatetimeIndex(pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))

    result = shift_trading_days(pd.Timestamp("2020-01-03"), -5, calendar)

    assert result is None


def test_shift_trading_days_returns_none_past_calendar_end():
    calendar = pd.DatetimeIndex(pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))

    result = shift_trading_days(pd.Timestamp("2020-01-06"), 5, calendar)

    assert result is None
