"""Forward-return target labels — shared by Stage 4 (feature selection) and Stage 5
(model training). Not cost-adjusted: raw price direction only. Transaction costs and
economic significance are assessed later, in the backtest stage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.calendar import shift_trading_days


def resolve_entry_dates(
    events: pd.DataFrame, trading_calendar: pd.DatetimeIndex, t_minus_offset_days: int
) -> pd.DataFrame:
    """Resolve T-3 and T0 entry dates for every event.

    Mirrors Stage 3's own date resolution (src/features/build_features.py) exactly,
    since those dates aren't persisted in features.parquet. Adds t3_entry_date and
    t0_entry_date columns (each a Timestamp or None if outside the calendar's range).
    """
    t3_dates, t0_dates = [], []
    for _, row in events.iterrows():
        t3_dates.append(shift_trading_days(row["earnings_date"], -t_minus_offset_days, trading_calendar))
        if row["before_open"]:
            t0_dates.append(shift_trading_days(row["earnings_date"], 0, trading_calendar))
        else:
            t0_dates.append(shift_trading_days(row["earnings_date"], 1, trading_calendar))

    result = events.copy()
    result["t3_entry_date"] = t3_dates
    result["t0_entry_date"] = t0_dates
    return result


def compute_forward_return_labels(
    tickers: pd.Series, entry_dates: pd.Series, prices: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex, holding_period_days: int,
) -> pd.DataFrame:
    """Close-to-close forward return and binary direction label for each (ticker, entry_date).

    Returns a DataFrame (same row order as inputs) with columns: forward_return_pct,
    label (1.0 if the forward return is positive, 0.0 otherwise, NaN if the entry or
    exit price is unavailable — excluded from training, never fabricated).
    """
    price_lookup = {t: g.set_index("date")["close"] for t, g in prices.groupby("ticker")}

    forward_returns, labels = [], []
    for ticker, entry_date in zip(tickers, entry_dates):
        forward_returns.append(np.nan)
        labels.append(np.nan)
        if pd.isna(entry_date):
            continue
        exit_date = shift_trading_days(entry_date, holding_period_days, trading_calendar)
        if exit_date is None:
            continue
        series = price_lookup.get(ticker)
        if series is None or entry_date not in series.index or exit_date not in series.index:
            continue
        entry_close = series.loc[entry_date]
        exit_close = series.loc[exit_date]
        forward_returns[-1] = (exit_close / entry_close - 1) * 100
        labels[-1] = 1.0 if forward_returns[-1] > 0 else 0.0

    return pd.DataFrame({"forward_return_pct": forward_returns, "label": labels})
