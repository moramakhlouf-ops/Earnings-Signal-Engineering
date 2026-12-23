"""Simulate a trade's exit (ATR-based TP/SL, day-by-day, or the fixed holding-period
close), then assemble one full trade row combining ATR, sizing, and cost logic. See
design spec Section 2.
"""
from __future__ import annotations

import pandas as pd

from src.backtest.atr import compute_atr_dollars, compute_stop_target
from src.backtest.costs import apply_transaction_costs
from src.backtest.sizing import compute_position_size


def simulate_trade_exit(
    entry_date: pd.Timestamp, exit_date: pd.Timestamp, direction: str,
    stop_price: float, target_price: float,
    ticker_prices: pd.DataFrame, trading_calendar: pd.DatetimeIndex,
) -> tuple[float, pd.Timestamp, str]:
    """Walk trading days from entry_date (exclusive) through exit_date (inclusive),
    checking each day's High/Low against stop/target. First touched wins; a same-day
    double-touch resolves to the stop (conservative). Neither touched by exit_date ->
    exit at that date's close, reason "time".
    """
    start_pos = trading_calendar.searchsorted(entry_date) + 1
    end_pos = trading_calendar.searchsorted(exit_date)

    for pos in range(start_pos, end_pos + 1):
        date = trading_calendar[pos]
        if date not in ticker_prices.index:
            continue
        high, low = ticker_prices.loc[date, "high"], ticker_prices.loc[date, "low"]

        if direction == "long":
            touched_stop = low <= stop_price
            touched_target = high >= target_price
        else:
            touched_stop = high >= stop_price
            touched_target = low <= target_price

        if touched_stop:
            return stop_price, date, "stop"
        if touched_target:
            return target_price, date, "target"

    exit_close = ticker_prices.loc[exit_date, "close"]
    return exit_close, exit_date, "time"


def build_trade(
    row: pd.Series, ticker_prices: pd.DataFrame, trading_calendar: pd.DatetimeIndex,
    stop_multiplier: float, target_multiplier: float,
    cost_bps_per_side: float, position_size_cap_pct: float,
) -> dict | None:
    """Assemble one full trade row from an event row, or None if the event should be
    skipped: an exact 0.5 coinflip (no directional conviction) or a missing/NaN
    atr_pct (can't set risk levels without it).
    """
    proba = row["predicted_proba"]
    if pd.isna(proba) or proba == 0.5 or pd.isna(row["atr_pct"]):
        return None

    direction = "long" if proba > 0.5 else "short"
    entry_price = ticker_prices.loc[row["entry_date"], "close"]
    atr_dollars = compute_atr_dollars(row["atr_pct"], entry_price)
    stop_price, target_price = compute_stop_target(
        entry_price, atr_dollars, direction, stop_multiplier, target_multiplier,
    )

    exit_price, actual_exit_date, exit_reason = simulate_trade_exit(
        row["entry_date"], row["exit_date"], direction, stop_price, target_price,
        ticker_prices, trading_calendar,
    )

    raw_return = (exit_price - entry_price) / entry_price
    gross_return_pct = raw_return if direction == "long" else -raw_return
    net_return_pct = apply_transaction_costs(gross_return_pct, cost_bps_per_side)
    position_size_pct = compute_position_size(proba, position_size_cap_pct)

    return {
        "ticker": row["ticker"], "earnings_date": row["earnings_date"],
        "entry_date": row["entry_date"], "exit_date": actual_exit_date,
        "direction": direction, "entry_price": entry_price, "exit_price": exit_price,
        "exit_reason": exit_reason, "atr_dollars": atr_dollars,
        "stop_price": stop_price, "target_price": target_price,
        "position_size_pct": position_size_pct,
        "gross_return_pct": gross_return_pct, "net_return_pct": net_return_pct,
        "predicted_proba": proba, "regime_state": row["regime_state"],
        "favorable_regime": row["favorable_regime"],
        # Named distinctly from gross_return_pct/net_return_pct: this is Stage 4/5's
        # raw forward-return LABEL, carried through in PERCENT units (e.g. 1.86, not
        # 0.0186), whereas gross/net_return_pct above are FRACTIONS. Same suffix,
        # different scale -- kept apart in name, not just in a comment, so a 100x
        # unit error can't slip silently into Stage 7/8's comparisons.
        "label_forward_return_pct": row["forward_return_pct"],
    }


def construct_trades(
    events: pd.DataFrame, prices: pd.DataFrame, trading_calendar: pd.DatetimeIndex,
    stop_multiplier: float, target_multiplier: float,
    cost_bps_per_side: float, position_size_cap_pct: float,
) -> pd.DataFrame:
    """Build one trade per event in `events`, skipping events build_trade returns None
    for (logged by the caller as len(events) - len(result), not raised here).
    """
    price_groups = {
        t: g.set_index("date")[["high", "low", "close"]] for t, g in prices.groupby("ticker")
    }

    trades = []
    for _, row in events.iterrows():
        ticker_prices = price_groups.get(row["ticker"])
        if ticker_prices is None or row["entry_date"] not in ticker_prices.index:
            continue
        trade = build_trade(
            row, ticker_prices, trading_calendar,
            stop_multiplier, target_multiplier, cost_bps_per_side, position_size_cap_pct,
        )
        if trade is not None:
            trades.append(trade)

    return pd.DataFrame(trades)
