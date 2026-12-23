"""Fetch the current S&P 500 constituent list and GICS sector mapping.

Uses today's constituent list applied across the full 2015-2025 study window —
this is a documented survivorship-bias limitation (see design spec, section 2),
not something this module tries to correct.
"""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from src.logging_utils import get_logger

logger = get_logger(__name__)


def fetch_universe(url: str, user_agent: str, get=requests.get) -> pd.DataFrame:
    """Fetch current S&P 500 constituents with ticker and GICS sector.

    Returns a DataFrame with columns: ticker, company_name, gics_sector.
    Tickers are normalized for yfinance compatibility (e.g. BRK.B -> BRK-B).

    `get` is injectable for testing; defaults to `requests.get`.
    """
    response = get(url, headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    tables = pd.read_html(StringIO(response.text))
    raw = tables[0]

    df = pd.DataFrame({
        "ticker": raw["Symbol"].str.replace(".", "-", regex=False),
        "company_name": raw["Security"],
        "gics_sector": raw["GICS Sector"],
    })
    df = df.drop_duplicates(subset="ticker").reset_index(drop=True)
    logger.info("Fetched %d universe tickers from %s", len(df), url)
    return df


def save_universe(df: pd.DataFrame, path: str | Path) -> None:
    """Write the universe table to CSV, creating parent dirs as needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved %d universe tickers to %s", len(df), out_path)


def load_universe(path: str | Path) -> pd.DataFrame:
    """Load a previously saved universe CSV."""
    return pd.read_csv(Path(path))
