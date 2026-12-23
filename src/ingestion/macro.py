"""Fetch macro series from FRED's public CSV endpoint (no API key required)."""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from src.logging_utils import get_logger

logger = get_logger(__name__)


def fetch_series(
    series_id: str, start: str, end: str, base_url: str, get=requests.get
) -> pd.DataFrame:
    """Fetch one FRED series as a DataFrame with columns: date, <series_id>.

    Missing observations (FRED represents these as '.') are parsed as NaN.

    `get` is injectable for testing; defaults to `requests.get`.
    """
    response = get(
        base_url, params={"id": series_id, "cosd": start, "coed": end}, timeout=30
    )
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text), na_values=["."])
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"])
    logger.info("Fetched %d rows for FRED series %s", len(df), series_id)
    return df


def fetch_macro_table(
    series_ids: list[str], start: str, end: str, base_url: str, get=requests.get
) -> pd.DataFrame:
    """Fetch multiple FRED series and outer-join them on date.

    `get` is injectable for testing and is threaded through to `fetch_series`.
    """
    merged: pd.DataFrame | None = None
    for series_id in series_ids:
        series_df = fetch_series(series_id, start, end, base_url, get=get)
        merged = series_df if merged is None else merged.merge(series_df, on="date", how="outer")
    if merged is None:
        raise ValueError("series_ids must not be empty")
    return merged.sort_values("date").reset_index(drop=True)


def save_macro_table(df: pd.DataFrame, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved macro table with %d rows, columns=%s to %s", len(df), list(df.columns), out_path)
