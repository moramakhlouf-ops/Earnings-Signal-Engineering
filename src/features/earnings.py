"""Earnings-context domain: surprise history features.

Most of this domain is derived from *strictly prior* quarters only, so the same value
is valid at both the T-3 and T+0 horizons (the joiner duplicates those columns with
_t3/_t0 suffixes). The exception is `surprise_direction`, which is the CURRENT event's
own realized outcome and is therefore a T+0-only feature — see EARNINGS_PRIOR_ONLY_COLUMNS
below and Section 3 of docs/superpowers/specs/2026-09-21-feature-engineering-design.md.
"""
from __future__ import annotations

import pandas as pd

EARNINGS_FEATURE_COLUMNS = [
    "surprise_direction", "surprise_mean_4q", "surprise_std_4q",
    "beat_streak", "days_since_last_surprise",
]
# Excludes surprise_direction: that is the current event's OWN outcome, not known at T-3.
EARNINGS_PRIOR_ONLY_COLUMNS = [
    "surprise_mean_4q", "surprise_std_4q", "beat_streak", "days_since_last_surprise",
]


def _beat_streak(directions: pd.Series, max_lookback: int) -> pd.Series:
    """Consecutive-beat streak going INTO each row (never including the row itself),
    capped at max_lookback, reset to 0 on any non-beat (miss, in-line, or NaN)."""
    streaks = []
    current = 0
    for d in directions:
        streaks.append(min(current, max_lookback))
        current = current + 1 if d == 1 else 0
    return pd.Series(streaks, index=directions.index)


def build_earnings_features(earnings: pd.DataFrame, surprise_lookback_quarters: int) -> pd.DataFrame:
    """Add earnings-context features to a copy of `earnings`, sorted by ticker + date."""
    df = earnings.sort_values(["ticker", "earnings_date"]).reset_index(drop=True)

    df["surprise_direction"] = df["eps_surprise_pct"].apply(
        lambda x: x if pd.isna(x) else (1.0 if x > 0 else (-1.0 if x < 0 else 0.0))
    )

    grouped_surprise = df.groupby("ticker")["eps_surprise_pct"]
    df["surprise_mean_4q"] = grouped_surprise.transform(
        lambda s: s.shift(1).rolling(surprise_lookback_quarters, min_periods=surprise_lookback_quarters).mean()
    )
    df["surprise_std_4q"] = grouped_surprise.transform(
        lambda s: s.shift(1).rolling(surprise_lookback_quarters, min_periods=surprise_lookback_quarters).std()
    )

    df["beat_streak"] = df.groupby("ticker")["surprise_direction"].transform(
        lambda s: _beat_streak(s, surprise_lookback_quarters)
    )

    df["days_since_last_surprise"] = df.groupby("ticker")["earnings_date"].diff().dt.days

    return df[["ticker", "earnings_date", "eps_surprise_pct"] + EARNINGS_FEATURE_COLUMNS]
