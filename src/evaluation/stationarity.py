"""Stationarity diagnostic (ADF, KPSS) on the macro/regime series. Purely diagnostic --
documents that non-stationarity was already handled via Stage 2/3's rate/ratio feature
transforms (inflation YoY not CPI level, GDP growth not GDP level, returns not prices);
does not change any upstream feature, model, or result. See design spec Section 2a.
"""
from __future__ import annotations

import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def run_stationarity_tests(features: pd.DataFrame, series_names: list[str]) -> pd.DataFrame:
    """Run ADF and KPSS on each named series (NaNs dropped first). One row per series:
    series, adf_statistic, adf_pvalue, kpss_statistic, kpss_pvalue.
    """
    rows = []
    for name in series_names:
        series = features[name].dropna()
        adf_stat, adf_pvalue = adfuller(series)[:2]
        kpss_stat, kpss_pvalue = kpss(series, nlags="auto")[:2]
        rows.append({
            "series": name, "adf_statistic": adf_stat, "adf_pvalue": adf_pvalue,
            "kpss_statistic": kpss_stat, "kpss_pvalue": kpss_pvalue,
        })
    return pd.DataFrame(rows)
