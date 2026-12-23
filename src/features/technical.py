"""Technical-setup and announcement-reaction domain.

Setup features use the same definitions for T-3 and T+0 (recomputed at each
horizon's own cutoff by the joiner, via lookup_setup_features). Reaction
features exist only for T+0, built from the reaction day's own OHLCV and the
day-before's close/volume baseline.

Wilder smoothing convention: RSI and ATR below use `ewm(alpha=1/window, adjust=False)`,
which seeds the recursion at the first observation, whereas the traditional Wilder/TA-Lib
convention seeds it with a simple mean of the first N values — so values here differ
marginally from TA-Lib/TradingView for roughly the first ~50 bars before the exponential
weighting washes the seed out. Both are legitimate "Wilder smoothing" implementations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SETUP_FEATURE_COLUMNS = [
    "return_5d", "return_10d", "return_20d", "return_60d",
    "price_vs_sma20", "price_vs_sma50", "price_vs_sma200", "sma20_vs_sma50",
    "atr_pct", "rsi_14", "volume_ratio_20d",
]
REACTION_FEATURE_COLUMNS = [
    "announcement_gap_pct", "announcement_day_return_pct", "announcement_volume_ratio",
]


def compute_technical_indicators(prices: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Compute every setup indicator for every (ticker, date) row in `prices`.

    Returns `prices` sorted by ticker+date with SETUP_FEATURE_COLUMNS appended, plus
    a `volume_avg_20d` raw column (used by build_reaction_features).
    """
    df = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = df.groupby("ticker")

    for window in config["return_windows_days"]:
        df[f"return_{window}d"] = g["close"].transform(lambda s, w=window: s.pct_change(w) * 100)

    sma_windows = config["sma_windows_days"]  # [20, 50, 200], fixed column names regardless
    sma20 = g["close"].transform(lambda s: s.rolling(sma_windows[0], min_periods=sma_windows[0]).mean())
    sma50 = g["close"].transform(lambda s: s.rolling(sma_windows[1], min_periods=sma_windows[1]).mean())
    sma200 = g["close"].transform(lambda s: s.rolling(sma_windows[2], min_periods=sma_windows[2]).mean())
    df["price_vs_sma20"] = (df["close"] / sma20 - 1) * 100
    df["price_vs_sma50"] = (df["close"] / sma50 - 1) * 100
    df["price_vs_sma200"] = (df["close"] / sma200 - 1) * 100
    df["sma20_vs_sma50"] = (sma20 / sma50 - 1) * 100

    atr_window = config["atr_window_days"]
    prev_close = g["close"].transform(lambda s: s.shift(1))
    true_range = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = true_range.groupby(df["ticker"]).transform(
        lambda s: s.ewm(alpha=1 / atr_window, adjust=False, min_periods=atr_window).mean()
    )
    df["atr_pct"] = atr / df["close"] * 100

    rsi_window = config["rsi_window_days"]
    delta = g["close"].transform(lambda s: s.diff())
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.groupby(df["ticker"]).transform(
        lambda s: s.ewm(alpha=1 / rsi_window, adjust=False, min_periods=rsi_window).mean()
    )
    avg_loss = loss.groupby(df["ticker"]).transform(
        lambda s: s.ewm(alpha=1 / rsi_window, adjust=False, min_periods=rsi_window).mean()
    )
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - 100 / (1 + rs)

    vol_window = config["volume_avg_window_days"]
    df["volume_avg_20d"] = g["volume"].transform(lambda s: s.rolling(vol_window, min_periods=vol_window).mean())
    df["volume_ratio_20d"] = (df["volume"] / df["volume_avg_20d"] - 1) * 100

    return df


def _asof_lookup(
    lookup: pd.DataFrame, source: pd.DataFrame, by_col: str, cols: list[str],
    tolerance: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Shared backward as-of join used by both lookup functions below.

    Splits out None/NaT dates BEFORE calling merge_asof — verified directly that
    merge_asof raises `ValueError: Merge keys contain null values` rather than
    skipping them, and real T-3/T0 dates ARE None for out-of-fitted-range events.

    `tolerance`: when set to `pd.Timedelta(0)` (used by build_reaction_features,
    below), forces an EXACT date match — no silent backward-asof degradation to
    an earlier day's data. Setup features (lookup_setup_features) intentionally
    leave this as None: falling back to the most recent prior valid trading day
    is a reasonable, documented degradation for a "setup as of this date"
    snapshot. It is NOT reasonable for reaction features, where the reaction
    day's date has already been resolved to a specific real trading day by the
    joiner — silently substituting an earlier day's OHLCV there would report a
    fabricated number as if it were the real announcement-day reaction.
    """
    valid = lookup[lookup["date"].notna()]
    invalid = lookup[lookup["date"].isna()].copy()
    for col in cols:
        invalid[col] = np.nan

    merge_kwargs = {"on": "date", "by": by_col, "direction": "backward"}
    if tolerance is not None:
        merge_kwargs["tolerance"] = tolerance
    merged_valid = pd.merge_asof(valid.sort_values("date"), source.sort_values("date"), **merge_kwargs)
    merged = pd.concat([merged_valid, invalid], ignore_index=True)
    return merged.sort_values("__row_id__").reset_index(drop=True)


def lookup_setup_features(tickers: pd.Series, dates: pd.Series, indicators: pd.DataFrame) -> pd.DataFrame:
    """Backward as-of lookup of SETUP_FEATURE_COLUMNS for each (ticker, date) pair."""
    n = len(tickers)
    lookup = pd.DataFrame({
        "__row_id__": range(n),
        "ticker": pd.Series(tickers).reset_index(drop=True),
        "date": pd.to_datetime(pd.Series(dates).reset_index(drop=True)).astype("datetime64[ns]"),
    })
    ind = indicators[["ticker", "date"] + SETUP_FEATURE_COLUMNS].copy()
    ind["date"] = pd.to_datetime(ind["date"]).astype("datetime64[ns]")

    merged = _asof_lookup(lookup, ind, "ticker", SETUP_FEATURE_COLUMNS)
    return merged[SETUP_FEATURE_COLUMNS].reset_index(drop=True)


def build_reaction_features(
    tickers: pd.Series, reaction_dates: pd.Series, day_before_dates: pd.Series,
    prices: pd.DataFrame, indicators: pd.DataFrame,
) -> pd.DataFrame:
    """Announcement-reaction features from the reaction day's own OHLCV and the
    day-before's close + 20-day average volume baseline."""
    n = len(tickers)
    tickers = pd.Series(tickers).reset_index(drop=True)
    reaction_lookup = pd.DataFrame({
        "__row_id__": range(n), "ticker": tickers,
        "date": pd.to_datetime(pd.Series(reaction_dates).reset_index(drop=True)).astype("datetime64[ns]"),
    })
    day_before_lookup = pd.DataFrame({
        "__row_id__": range(n), "ticker": tickers,
        "date": pd.to_datetime(pd.Series(day_before_dates).reset_index(drop=True)).astype("datetime64[ns]"),
    })

    price_cols = prices[["ticker", "date", "open", "close", "volume"]].copy()
    price_cols["date"] = pd.to_datetime(price_cols["date"]).astype("datetime64[ns]")

    reaction = _asof_lookup(
        reaction_lookup, price_cols, "ticker", ["open", "close", "volume"], tolerance=pd.Timedelta(0)
    )

    ind_cols = indicators[["ticker", "date", "volume_avg_20d"]].copy()
    ind_cols["date"] = pd.to_datetime(ind_cols["date"]).astype("datetime64[ns]")
    price_and_vol = price_cols.merge(ind_cols, on=["ticker", "date"], how="left")

    day_before = _asof_lookup(
        day_before_lookup, price_and_vol, "ticker", ["open", "close", "volume", "volume_avg_20d"],
        tolerance=pd.Timedelta(0),
    )

    return pd.DataFrame({
        "announcement_gap_pct": (reaction["open"].to_numpy() / day_before["close"].to_numpy() - 1) * 100,
        "announcement_day_return_pct": (reaction["close"].to_numpy() / day_before["close"].to_numpy() - 1) * 100,
        "announcement_volume_ratio": (reaction["volume"].to_numpy() / day_before["volume_avg_20d"].to_numpy() - 1) * 100,
    })
