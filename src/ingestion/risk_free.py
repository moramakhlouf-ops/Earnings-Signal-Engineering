"""Fetch the risk-free rate (3-month U.S. Treasury bill yield) used to compute excess
returns for the Sharpe and Sortino ratios.

Source: the CBOE 13-week Treasury bill yield (^IRX) via yfinance, quoted in annual
percent -- the same 3-month T-bill rate as FRED's DTB3.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.logging_utils import get_logger

logger = get_logger(__name__)

TBILL_TICKER = "^IRX"


def fetch_risk_free(start: str, end: str, ticker: str = TBILL_TICKER, history=None) -> pd.DataFrame:
    """Daily annual T-bill yield in percent, as columns: date, rate_pct.

    `history` is injectable for testing; defaults to yfinance's Ticker.history.
    """
    history = history or (lambda: yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False))
    close = history()["Close"]
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    df = pd.DataFrame({"date": close.index, "rate_pct": close.to_numpy()}).dropna()
    logger.info("Fetched %d rows of risk-free rate (%s)", len(df), ticker)
    return df.reset_index(drop=True)


def save_risk_free(df: pd.DataFrame, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved risk-free rate with %d rows to %s", len(df), out_path)


def daily_risk_free_rate(rates: pd.DataFrame, trading_calendar: pd.DatetimeIndex) -> pd.Series:
    """Convert the annual T-bill yield to a daily rate on the trading calendar:
    (1 + y)^(1/252) - 1, carrying the last quote forward over days without one.
    """
    annual = pd.Series(rates["rate_pct"].to_numpy() / 100, index=pd.to_datetime(rates["date"]))
    annual = annual.reindex(trading_calendar.union(annual.index)).ffill().reindex(trading_calendar)
    return ((1 + annual) ** (1 / 252) - 1).fillna(0.0)


def load_daily_risk_free_rate(path: str | Path, trading_calendar: pd.DatetimeIndex) -> pd.Series:
    return daily_risk_free_rate(pd.read_csv(path, parse_dates=["date"]), trading_calendar)
