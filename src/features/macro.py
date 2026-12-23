"""Macro/regime domain: raw macro feature values at an event's horizon date.

Regime state/confidence/favorability columns are NOT built here — Stage 2's
regime_tagged_events.parquet already carries regime_state_t3/t0,
regime_confidence_t3/t0, and favorable_regime_t3/t0 per event; the joiner
(Task 5) passes those through unchanged. This module supplies the raw macro
series values (vix_level, term_spread, etc.), which Stage 2 did not persist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.features import FEATURE_COLUMNS


def lookup_raw_macro_values(dates: pd.Series, macro_features: pd.DataFrame) -> pd.DataFrame:
    """Backward as-of lookup of FEATURE_COLUMNS for each date in `dates`.

    Returns a DataFrame with the same row order and length as `dates`. A date
    before macro_features' earliest date gets NaN in every column, and so does
    a None/NaT date (an out-of-fitted-range T-3/T0 date) — merge_asof RAISES on
    null keys rather than skipping them, so those rows are routed around it
    entirely rather than passed in.
    """
    lookup = pd.DataFrame({
        "__row_id__": range(len(dates)),
        "date": pd.to_datetime(pd.Series(dates).reset_index(drop=True)).astype("datetime64[ns]"),
    })
    macro = macro_features[["date"] + FEATURE_COLUMNS].copy()
    macro["date"] = pd.to_datetime(macro["date"]).astype("datetime64[ns]")

    valid = lookup[lookup["date"].notna()]
    invalid = lookup[lookup["date"].isna()].copy()
    for col in FEATURE_COLUMNS:
        invalid[col] = np.nan

    merged_valid = pd.merge_asof(
        valid.sort_values("date"), macro.sort_values("date"), on="date", direction="backward"
    )
    merged = pd.concat([merged_valid, invalid], ignore_index=True)
    return merged.sort_values("__row_id__")[FEATURE_COLUMNS].reset_index(drop=True)
