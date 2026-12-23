"""Fetch daily OHLCV price history for a list of tickers via yfinance, in batches."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.logging_utils import get_logger

logger = get_logger(__name__)

_OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
_PRICE_COLUMNS = ["date", "ticker"] + _OHLCV_COLUMNS


def chunk_tickers(tickers: list[str], batch_size: int) -> list[list[str]]:
    """Split a ticker list into batches of at most batch_size."""
    return [tickers[i:i + batch_size] for i in range(0, len(tickers), batch_size)]


def fetch_price_batch(
    tickers: list[str], start: str, end: str, downloader=yf.download
) -> pd.DataFrame:
    """Fetch OHLCV for a batch of tickers, reshaped to long form.

    `downloader` is injectable for testing; defaults to yfinance's batch download.

    A ticker whose batched download failed is NOT absent from yfinance's result —
    it comes back as an all-NaN block of columns that is still present in the
    MultiIndex. Rows where every OHLCV field is NaN are therefore dropped here,
    and a ticker left with no valid rows is treated as a failed fetch: it is
    logged and excluded from the returned frame (so callers can detect it by
    comparing the requested tickers against the tickers actually present).
    """
    raw = downloader(
        tickers=tickers, start=start, end=end, auto_adjust=True,
        group_by="ticker", progress=False, threads=True,
    )
    frames = []
    available_tickers = set(raw.columns.get_level_values(0))
    for ticker in tickers:
        if ticker not in available_tickers:
            logger.warning("No price data returned for %s", ticker)
            continue
        sub = raw[ticker].rename(columns=str.lower).copy()
        missing_fields = [column for column in _OHLCV_COLUMNS if column not in sub.columns]
        if missing_fields:
            logger.warning("No price data returned for %s (missing fields: %s)", ticker, missing_fields)
            continue
        sub["ticker"] = ticker
        sub["date"] = sub.index
        sub = sub.reset_index(drop=True)
        sub = sub.loc[~sub[_OHLCV_COLUMNS].isna().all(axis=1)]
        if sub.empty:
            logger.warning("No price data returned for %s (all rows empty)", ticker)
            continue
        frames.append(sub)
    if not frames:
        return pd.DataFrame(columns=_PRICE_COLUMNS)
    return pd.concat(frames, ignore_index=True)[_PRICE_COLUMNS]


def fetch_all_prices(
    tickers: list[str], start: str, end: str, batch_size: int,
    retry_delay_seconds: float, max_retries: int, downloader=yf.download,
) -> pd.DataFrame:
    """Fetch OHLCV for all tickers in batches, retrying failed batches.

    A batch attempt counts as failed either when the download raises, or when
    it returns without data for some of the requested tickers (yfinance's real
    failure mode: it raises nothing and hands back all-NaN columns). Both cases
    go through the same retry-then-backoff path.

    A batch that still has missing tickers after max_retries attempts does not
    abort the run: whatever that batch did return is kept, the permanently
    failed tickers are logged (mirroring fetch_all_earnings' per-ticker
    give-up), and the remaining batches are still fetched. All permanently
    failed tickers are listed in a final log line.
    """
    all_frames = []
    failed_tickers: list[str] = []
    for batch in chunk_tickers(tickers, batch_size):
        for attempt in range(1, max_retries + 1):
            partial: pd.DataFrame | None = None
            try:
                frame = fetch_price_batch(batch, start, end, downloader=downloader)
                returned = set(frame["ticker"])
                missing = [ticker for ticker in batch if ticker not in returned]
                if missing:
                    partial = frame
                    raise RuntimeError(
                        f"No price data returned for {len(missing)} of {len(batch)} "
                        f"requested tickers: {', '.join(missing)}"
                    )
                all_frames.append(frame)
                break
            except Exception:
                logger.exception("Batch fetch failed (attempt %d/%d): %s", attempt, max_retries, batch)
                if attempt < max_retries:
                    time.sleep(retry_delay_seconds)
                    continue
                fetched = set() if partial is None else set(partial["ticker"])
                if partial is not None and not partial.empty:
                    all_frames.append(partial)
                unresolved = [ticker for ticker in batch if ticker not in fetched]
                failed_tickers.extend(unresolved)
                logger.error(
                    "Giving up on %d ticker(s) after %d attempts: %s",
                    len(unresolved), max_retries, ", ".join(unresolved),
                )
    if failed_tickers:
        logger.error(
            "Price ingestion permanently failed for %d of %d tickers: %s",
            len(failed_tickers), len(tickers), ", ".join(failed_tickers),
        )
    else:
        logger.info("Price ingestion returned data for all %d requested tickers", len(tickers))
    return pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame(columns=_PRICE_COLUMNS)


def save_prices(df: pd.DataFrame, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blank_rows = 0 if df.empty else int(df[_OHLCV_COLUMNS].isna().all(axis=1).sum())
    if blank_rows:
        logger.warning("%d of %d price rows have no OHLCV values at all", blank_rows, len(df))
    df.to_parquet(out_path, index=False)
    logger.info("Saved %d price rows for %d tickers to %s", len(df), df["ticker"].nunique(), out_path)
