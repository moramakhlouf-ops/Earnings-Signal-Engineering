"""Equal-weighted passive benchmark: the mean daily close-to-close return across every
ticker in the universe. Equal-weighted (not market-cap-weighted) because this project
never ingested historical market-cap data -- a data-availability choice, not a
results-driven one (a market-cap-weighted benchmark would likely have been HARDER to
beat over 2018-2025 given mega-cap tech's outperformance). See design spec's
"Decisions fixed" section.
"""
from __future__ import annotations

import pandas as pd


def build_buy_and_hold_returns(
    prices: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp,
) -> pd.Series:
    """Equal-weighted mean daily return across all tickers, over [start_date, end_date]."""
    window = prices[(prices["date"] >= start_date) & (prices["date"] <= end_date)].copy()
    window = window.sort_values(["ticker", "date"])
    window["daily_return"] = window.groupby("ticker")["close"].pct_change()
    return window.groupby("date")["daily_return"].mean().dropna()
