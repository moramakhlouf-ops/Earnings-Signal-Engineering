"""Build the trading-day calendar from observed price data and shift dates by trading days."""
from __future__ import annotations

import pandas as pd


def build_trading_calendar(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """Return the sorted, deduplicated set of trading dates observed across all tickers."""
    return pd.DatetimeIndex(sorted(prices["date"].unique()))


def shift_trading_days(
    date: pd.Timestamp, offset: int, calendar: pd.DatetimeIndex
) -> pd.Timestamp | None:
    """Shift `date` by `offset` trading days using `calendar`.

    If `date` isn't itself a trading day, first anchors to the next trading day on or
    after it, then applies the offset. Returns None if the result falls outside the
    calendar's range.
    """
    pos = calendar.searchsorted(date)
    if pos >= len(calendar):
        return None
    target = pos + offset
    if target < 0 or target >= len(calendar):
        return None
    return calendar[target]
