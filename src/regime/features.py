"""Build the daily macro feature table used to fit and query the regime HMM.

inflation_yoy and gdp_growth are derived on their NATIVE (monthly/quarterly)
frequency before being forward-filled to daily — computing a % change across
already-forward-filled (duplicated) values would silently corrupt the result.
"""
from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = ["vix_level", "term_spread", "credit_spread", "inflation_yoy", "gdp_growth"]

_RAW_TO_DAILY_FEATURE = {"VIXCLS": "vix_level", "T10Y2Y": "term_spread", "BAA10Y": "credit_spread"}


def _reindex_to_period(frame: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Place a native-frequency series on a GAPLESS PeriodIndex before differencing.

    `pct_change(12)` / `shift(1)` are POSITIONAL: they step 12 (or 1) observations,
    which only equals "12 months" / "one quarter" when the source series has no
    missing periods. FRED's CPIAUCSL genuinely does have gaps (the real macro.csv
    is missing 2025-10), which would silently turn the following months'
    inflation_yoy into a 13-month change. Reindexing onto the complete calendar
    period range inserts an explicit NaN at the missing position, so the change is
    computed over the correct calendar span or not at all.
    """
    value_col = [c for c in frame.columns if c != "date"][0]
    out = frame.dropna().reset_index(drop=True)
    period = out["date"].dt.to_period(freq)
    out = out.set_index(period).reindex(pd.period_range(period.min(), period.max(), freq=freq))
    out["date"] = out.index.to_timestamp()
    return out.reset_index(drop=True)[["date", value_col]]


def build_macro_feature_table(macro: pd.DataFrame) -> pd.DataFrame:
    """Build the 5-feature daily table from the raw FRED macro table (see FEATURE_COLUMNS).

    Rows before both inflation_yoy and gdp_growth have a defined value (burn-in) are
    dropped, not zero-filled or back-filled.
    """
    macro = macro.sort_values("date").reset_index(drop=True)

    daily = macro[["date", "VIXCLS", "T10Y2Y", "BAA10Y"]].ffill()
    daily = daily.rename(columns=_RAW_TO_DAILY_FEATURE)

    cpi = _reindex_to_period(macro[["date", "CPIAUCSL"]], "M")
    cpi["inflation_yoy"] = cpi["CPIAUCSL"].pct_change(12) * 100

    gdp = _reindex_to_period(macro[["date", "GDPC1"]], "Q")
    gdp["gdp_growth"] = ((gdp["GDPC1"] / gdp["GDPC1"].shift(1)) ** 4 - 1) * 100

    features = pd.merge_asof(daily, cpi[["date", "inflation_yoy"]], on="date", direction="backward")
    features = pd.merge_asof(features, gdp[["date", "gdp_growth"]], on="date", direction="backward")

    return features.dropna().reset_index(drop=True)[["date"] + FEATURE_COLUMNS]
