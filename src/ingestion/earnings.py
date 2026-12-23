"""Fetch per-ticker EPS earnings history via yfinance.

Only EPS estimate/actual/surprise and announcement timing are available
historically for free (verified against yfinance 1.3.0, 2026-09-18). Revenue
surprise and analyst estimate revisions/dispersion are not obtainable
historically from any free source and are intentionally not fetched here —
see the design spec, section 2.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.logging_utils import get_logger

logger = get_logger(__name__)

_EARNINGS_COLUMNS = [
    "ticker", "earnings_date", "eps_estimate", "eps_actual", "eps_surprise_pct", "before_open",
]


def _empty_earnings_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=_EARNINGS_COLUMNS)


def fetch_ticker_earnings(ticker: str, limit: int, ticker_factory=yf.Ticker) -> pd.DataFrame:
    """Fetch one ticker's EPS earnings history.

    `earnings_date` is timezone-naive, truncated to the calendar date.
    `before_open` is True when the reported timestamp's hour is before noon
    local exchange time (yfinance's index carries real time-of-day, e.g. 16:00
    for after-close reports).
    """
    ticker_obj = ticker_factory(ticker)
    raw = ticker_obj.get_earnings_dates(limit=limit)
    if raw is None or raw.empty:
        return _empty_earnings_frame()

    df = raw.reset_index().rename(columns={
        "Earnings Date": "earnings_datetime",
        "EPS Estimate": "eps_estimate",
        "Reported EPS": "eps_actual",
        "Surprise(%)": "eps_surprise_pct",
    })
    df["ticker"] = ticker
    df["before_open"] = df["earnings_datetime"].dt.hour < 12
    earnings_dt = df["earnings_datetime"]
    if earnings_dt.dt.tz is not None:
        earnings_dt = earnings_dt.dt.tz_localize(None)
    df["earnings_date"] = earnings_dt.dt.normalize()
    return df[_EARNINGS_COLUMNS]


def drop_duplicate_earnings_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Drop every row in a (ticker, earnings_date) group that has more than one row.

    yfinance sometimes returns two entries for the same ticker and date with
    different EPS figures (observed for BAX, SMCI, etc. in the full 500-ticker
    universe run) — consistent with GAAP vs. adjusted (non-GAAP) EPS captured
    as separate calendar entries, with no column to tell which is which. There
    is no principled way to pick one, so the whole ambiguous group is dropped.
    """
    dup_mask = df.duplicated(subset=["ticker", "earnings_date"], keep=False)
    return df[~dup_mask].reset_index(drop=True)


def fetch_all_earnings(
    tickers: list[str], limit: int, delay_seconds: float,
    max_retries: int, retry_backoff_seconds: float, ticker_factory=yf.Ticker,
) -> pd.DataFrame:
    """Fetch EPS earnings history for all tickers sequentially, with rate limiting.

    A ticker that still fails after max_retries attempts contributes no rows
    (logged as an error) rather than aborting the whole run.
    """
    frames = []
    for ticker in tickers:
        for attempt in range(1, max_retries + 1):
            try:
                frames.append(fetch_ticker_earnings(ticker, limit=limit, ticker_factory=ticker_factory))
                break
            except Exception:
                logger.exception("Earnings fetch failed for %s (attempt %d/%d)", ticker, attempt, max_retries)
                if attempt == max_retries:
                    logger.error("Giving up on %s after %d attempts", ticker, max_retries)
                    frames.append(_empty_earnings_frame())
                else:
                    time.sleep(retry_backoff_seconds)
        time.sleep(delay_seconds)
    result = pd.concat(frames, ignore_index=True) if frames else _empty_earnings_frame()
    return drop_duplicate_earnings_keys(result)


def save_earnings(df: pd.DataFrame, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved %d earnings rows for %d tickers to %s", len(df), df["ticker"].nunique(), out_path)
