"""Turn Stage 6/7's individually-sized, overlapping trades into one daily
mark-to-market portfolio return series -- what Sharpe ratio and max drawdown are
actually computed from. See design spec Section 3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_daily_portfolio_returns(
    trades: pd.DataFrame, prices: pd.DataFrame, trading_calendar: pd.DatetimeIndex,
) -> pd.Series:
    """For each day a trade is open, contribute position_size_pct * that day's
    signed price return (long/short-adjusted). The exit day uses the trade's actual
    exit_price (not the raw close) and has the trade's total round-trip cost
    (gross_return_pct - net_return_pct) subtracted. Days with zero trades open across
    the whole observed range are filled with 0.0, not omitted -- omitting them would
    understate the true daily volatility Sharpe is meant to measure.
    """
    price_groups = {t: g.set_index("date")["close"] for t, g in prices.groupby("ticker")}
    daily_contributions: dict[pd.Timestamp, float] = {}

    for _, trade in trades.iterrows():
        ticker_close = price_groups.get(trade["ticker"])
        if ticker_close is None:
            continue
        sign = 1.0 if trade["direction"] == "long" else -1.0
        cost_fraction = trade["gross_return_pct"] - trade["net_return_pct"]

        start_pos = trading_calendar.searchsorted(trade["entry_date"]) + 1
        end_pos = trading_calendar.searchsorted(trade["exit_date"])
        prev_value = trade["entry_price"]

        for pos in range(start_pos, end_pos + 1):
            date = trading_calendar[pos]
            is_exit_day = date == trade["exit_date"]
            if is_exit_day:
                today_value = trade["exit_price"]
            elif date in ticker_close.index:
                today_value = ticker_close.loc[date]
            else:
                continue

            price_return = (today_value / prev_value) - 1
            signed_return = sign * price_return
            if is_exit_day:
                signed_return -= cost_fraction
            contribution = trade["position_size_pct"] * signed_return
            daily_contributions[date] = daily_contributions.get(date, 0.0) + contribution
            prev_value = today_value

    if not daily_contributions:
        return pd.Series(dtype=float)

    series = pd.Series(daily_contributions).sort_index()
    full_range = trading_calendar[
        (trading_calendar >= series.index.min()) & (trading_calendar <= series.index.max())
    ]
    return series.reindex(full_range, fill_value=0.0)


def build_daily_capital_deployed(trades: pd.DataFrame, trading_calendar: pd.DatetimeIndex) -> pd.Series:
    """Daily sum of the position sizes of open trades (share of capital invested), on
    the same days build_daily_portfolio_returns marks a trade to market (entry day
    exclusive, exit day inclusive). Above 1.0 means the book is levered.
    """
    pos = {d: i for i, d in enumerate(trading_calendar)}
    deployed = np.zeros(len(trading_calendar))
    for trade in trades.itertuples(index=False):
        a, b = pos.get(trade.entry_date), pos.get(trade.exit_date)
        if a is not None and b is not None:
            deployed[a + 1:b + 1] += trade.position_size_pct
    return pd.Series(deployed, trading_calendar)


def add_cash_interest(
    daily_returns: pd.Series, capital_deployed: pd.Series, daily_risk_free: pd.Series,
) -> pd.Series:
    """Total account return when capital not allocated to open trades earns the
    risk-free rate: r + (1 - deployed) * rf. Deployed above 1.0 gives a negative cash
    balance, so borrowed capital is charged the same rate.
    """
    deployed = capital_deployed.reindex(daily_returns.index).fillna(0.0)
    rf = daily_risk_free.reindex(daily_returns.index).fillna(0.0)
    return daily_returns + (1 - deployed) * rf


def excess_returns(daily_returns: pd.Series, daily_risk_free: pd.Series | None) -> pd.Series:
    if daily_risk_free is None:
        return daily_returns
    return daily_returns - daily_risk_free.reindex(daily_returns.index).fillna(0.0)


def compute_economic_metrics(
    daily_returns: pd.Series, trades: pd.DataFrame, daily_risk_free: pd.Series | None = None,
) -> dict:
    """Sharpe ratio (annualized, on daily returns in excess of the risk-free rate; 0%
    when daily_risk_free is None), max drawdown (from the cumulative equity curve), hit
    rate and mean net return per trade (from the trade-level data).
    """
    excess = excess_returns(daily_returns, daily_risk_free)
    std = excess.std(ddof=1)
    sharpe_ratio = (
        excess.mean() / std * (252 ** 0.5) if std > 0 else float("nan")
    )

    equity = (1 + daily_returns).cumprod()
    drawdown = equity / equity.cummax() - 1
    max_drawdown = drawdown.min() if len(drawdown) else float("nan")

    hit_rate = (trades["net_return_pct"] > 0).mean()
    mean_net_return_pct = trades["net_return_pct"].mean()

    return {
        "sharpe_ratio": sharpe_ratio, "max_drawdown": max_drawdown,
        "hit_rate": hit_rate, "mean_net_return_pct": mean_net_return_pct,
    }


def compute_sortino_ratio(daily_returns: pd.Series, daily_risk_free: pd.Series | None = None) -> float:
    """Annualized Sortino ratio with the risk-free rate as the minimum acceptable return
    (0% when daily_risk_free is None) -- Sharpe's downside-only counterpart. Motivated
    by this project's stop-loss-bounded trades: Sharpe penalizes upside volatility the
    stop-loss never exposes on the downside, which understates a bounded-loss
    strategy's true risk-adjusted quality. Supplementary/descriptive -- not part of the
    Benjamini-Hochberg-corrected H1-H6 hypoproject family.
    """
    excess = excess_returns(daily_returns, daily_risk_free)
    downside = np.clip(excess.to_numpy(), a_min=None, a_max=0)
    downside_deviation = np.sqrt(np.mean(downside ** 2))
    if downside_deviation == 0:
        return float("nan")
    return float(excess.mean() / downside_deviation * (252 ** 0.5))
