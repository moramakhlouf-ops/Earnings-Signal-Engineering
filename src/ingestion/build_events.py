"""Build the master event-level table: one row per (ticker, earnings event)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.logging_utils import get_logger

logger = get_logger(__name__)


def build_events(earnings: pd.DataFrame, universe: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Join earnings events to universe/sector info and filter to the study window.

    Events for tickers not present in `universe` are dropped (out-of-universe).
    Duplicate (ticker, earnings_date) rows are dropped, keeping the first.
    """
    joined = earnings.merge(
        universe[["ticker", "company_name", "gics_sector"]], on="ticker", how="inner"
    )
    out_of_universe_rows = len(earnings) - len(joined)

    merged = joined.drop_duplicates(subset=["ticker", "earnings_date"], keep="first")
    duplicate_rows = len(joined) - len(merged)

    in_window = merged["earnings_date"].between(pd.Timestamp(start), pd.Timestamp(end))
    result = merged.loc[in_window].sort_values(["ticker", "earnings_date"]).reset_index(drop=True)

    logger.info(
        "Built %d events for %d tickers "
        "(dropped %d out-of-universe rows, %d duplicate rows, %d out-of-window rows)",
        len(result), result["ticker"].nunique(),
        out_of_universe_rows, duplicate_rows, len(merged) - len(result),
    )
    return result


def save_events(df: pd.DataFrame, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved %d events to %s", len(df), out_path)
