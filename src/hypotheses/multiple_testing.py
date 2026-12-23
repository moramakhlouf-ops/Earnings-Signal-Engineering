"""Benjamini-Hochberg FDR correction across the full family of hypoproject sub-tests.
Not hand-rolled -- statsmodels' implementation is well-tested. See design spec Section 10.
"""
from __future__ import annotations

import pandas as pd
from statsmodels.stats.multitest import multipletests


def apply_bh_correction(p_values: list[float], alpha: float) -> pd.DataFrame:
    reject, q_values, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
    return pd.DataFrame({"p_value": p_values, "q_value": q_values, "supported": reject})
