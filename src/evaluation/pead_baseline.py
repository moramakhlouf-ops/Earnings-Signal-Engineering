"""PEAD-only baseline: same trade-construction machinery as Stage 6, but direction comes
from the raw EPS-surprise direction (not the model's prediction) and every trade gets a
flat position size (not confidence-weighted). Purely a comparison point for H2 -- never
traded or deployed as this project's own strategy. See design spec Section 4.
"""
from __future__ import annotations

import pandas as pd

from src.backtest.atr import compute_atr_dollars, compute_stop_target
from src.backtest.costs import apply_transaction_costs
from src.backtest.trade_construction import simulate_trade_exit


def construct_pead_trades(
    events: pd.DataFrame, prices: pd.DataFrame, trading_calendar: pd.DatetimeIndex,
    stop_multiplier: float, target_multiplier: float,
    cost_bps_per_side: float, flat_position_size_pct: float,
) -> pd.DataFrame:
    """One row per event with a non-zero surprise_direction (in-line events are skipped,
    same "not a trade" logic as Stage 6's exact-0.5-coinflip skip).
    """
    price_groups = {
        t: g.set_index("date")[["high", "low", "close"]] for t, g in prices.groupby("ticker")
    }

    trades = []
    for _, row in events.iterrows():
        # surprise_direction must be exactly 1 (beat) or -1 (miss). A missing value
        # (NaN) is NOT == 0, so an `== 0` skip check alone lets it through -- a real
        # bug caught on the real full-universe run: 30 events with no surprise
        # information were silently traded as SHORTs. Checking membership in {1, -1}
        # explicitly (rather than skip-on-0-else-short) skips 0, NaN, and any other
        # stray value the same way.
        if row["surprise_direction"] not in (1, -1) or pd.isna(row["atr_pct"]) or pd.isna(row["exit_date"]):
            # A NaT exit_date means entry_date was too close to the end of the
            # available price history for the holding period to fit -- skip, don't
            # hand NaT to simulate_trade_exit (which indexes the trading calendar by
            # position and crashes on it).
            continue
        ticker_prices = price_groups.get(row["ticker"])
        if ticker_prices is None or row["entry_date"] not in ticker_prices.index:
            continue

        direction = "long" if row["surprise_direction"] == 1 else "short"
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

        trades.append({
            "ticker": row["ticker"], "earnings_date": row["earnings_date"],
            "entry_date": row["entry_date"], "exit_date": actual_exit_date,
            "direction": direction, "entry_price": entry_price, "exit_price": exit_price,
            "exit_reason": exit_reason, "position_size_pct": flat_position_size_pct,
            "gross_return_pct": gross_return_pct, "net_return_pct": net_return_pct,
        })

    return pd.DataFrame(trades)
