"""Expanding-window annual fold generation and leakage-safe embargo, shared between
the primary walk-forward (train.py) and its inner hyperparameter search (search.py). The embargo rule is identical wherever a chronological train/test (or
train/validation) boundary exists: a training row whose label window (entry_date to
exit_date) crosses the boundary encodes information from at or after it, and must be
dropped, never relabeled or moved.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.regime.calendar import shift_trading_days


@dataclass(frozen=True)
class Fold:
    test_year: int
    test_start: pd.Timestamp  # inclusive
    test_end: pd.Timestamp    # exclusive


def generate_annual_folds(first_test_year: int, last_test_year: int) -> list[Fold]:
    """One fold per calendar year in [first_test_year, last_test_year], each spanning
    that year's Jan 1 (inclusive) through the following Jan 1 (exclusive).
    """
    return [
        Fold(
            test_year=year,
            test_start=pd.Timestamp(f"{year}-01-01"),
            test_end=pd.Timestamp(f"{year + 1}-01-01"),
        )
        for year in range(first_test_year, last_test_year + 1)
    ]


def split_fold(
    events: pd.DataFrame, entry_date_col: str, fold: Fold
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `events` into (train_candidates, test) for one fold.

    train_candidates is everything strictly before the fold's test year and still
    needs apply_embargo before being used to fit a model. test is exactly the fold's
    test year.
    """
    train_candidates = events[events[entry_date_col] < fold.test_start]
    test = events[
        (events[entry_date_col] >= fold.test_start) & (events[entry_date_col] < fold.test_end)
    ]
    return train_candidates, test


def apply_embargo(
    train_candidates: pd.DataFrame, exit_date_col: str, boundary: pd.Timestamp
) -> pd.DataFrame:
    """Drop any row whose exit date is on/after `boundary`. Used at both the outer
    (fold train vs. test year) and inner (hyperparameter-search train vs. validation)
    boundaries — the leakage mechanism is identical at either one.
    """
    return train_candidates[train_candidates[exit_date_col] < boundary]


def chronological_split(
    df: pd.DataFrame, entry_date_col: str, train_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort `df` ascending by `entry_date_col` and split positionally at `train_fraction`.

    Does not embargo — the caller applies apply_embargo to the returned inner-train
    slice against the inner-validation slice's earliest entry date.
    """
    sorted_df = df.sort_values(entry_date_col, kind="stable").reset_index(drop=True)
    split_idx = int(len(sorted_df) * train_fraction)
    return sorted_df.iloc[:split_idx].copy(), sorted_df.iloc[split_idx:].copy()


def compute_exit_dates(
    entry_dates: pd.Series, trading_calendar: pd.DatetimeIndex, holding_period_days: int,
) -> pd.Series:
    """Shift each entry date forward by `holding_period_days` trading days. A missing
    entry date (NaT/None) produces a missing exit date, never a fabricated one.
    """
    return entry_dates.apply(
        lambda d: shift_trading_days(d, holding_period_days, trading_calendar)
        if pd.notna(d) else pd.NaT
    )
