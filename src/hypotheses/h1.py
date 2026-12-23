"""H1 -- Pre-Signal Returns: the T-3 signal's trades earn a statistically significant
positive net return, out-of-sample, after costs. See design spec Section 3.
"""
from __future__ import annotations

import pandas as pd

from src.hypotheses.bootstrap import bootstrap_mean_test


def test_h1(t3_trades: pd.DataFrame, n_resamples: int, random_state: int) -> dict:
    return bootstrap_mean_test(t3_trades["net_return_pct"], n_resamples, random_state)
