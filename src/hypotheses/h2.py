"""H2 -- Post-Signal Returns: the T+0 signal's trades earn a statistically significant
positive net return, beating PEAD. See design spec Section 4.
"""
from __future__ import annotations

import pandas as pd

from src.hypotheses.bootstrap import bootstrap_difference_test


def test_h2(
    t0_trades: pd.DataFrame, pead_trades: pd.DataFrame, n_resamples: int, random_state: int,
) -> dict:
    return bootstrap_difference_test(
        t0_trades["net_return_pct"], pead_trades["net_return_pct"], n_resamples, random_state,
    )
