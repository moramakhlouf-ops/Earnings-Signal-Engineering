"""Sector breadth analysis -- supporting evidence for H1 (T-3) and H2 (T+0), outside the
Benjamini-Hochberg hypoproject family: per-sector bootstrap tests that a signal earns a
positive net return within each GICS sector, plus a Kruskal-Wallis test of whether the
size of these returns differs across sectors. Run separately for each signal.
"""
from __future__ import annotations

import pandas as pd
from scipy import stats

from src.hypotheses.bootstrap import bootstrap_mean_test


def analyze_sectors(
    trades: pd.DataFrame, sector_col: str, min_trade_count: int,
    n_resamples: int, random_state: int,
) -> dict:
    """trades must carry sector_col, net_return_pct. Per-sector bootstrap test that
    mean return exceeds zero (sectors below min_trade_count reported as inconclusive,
    never dropped), plus an overall Kruskal-Wallis test for whether sectors' return
    distributions differ from each other.
    """
    sector_results = {}
    groups_for_kruskal = []
    for sector, sector_trades in trades.groupby(sector_col):
        n_trades = len(sector_trades)
        if n_trades < min_trade_count:
            sector_results[sector] = {"inconclusive": True, "n_trades": n_trades}
            continue
        result = bootstrap_mean_test(sector_trades["net_return_pct"], n_resamples, random_state)
        sector_results[sector] = {"inconclusive": False, "n_trades": n_trades, "test_result": result}
        groups_for_kruskal.append(sector_trades["net_return_pct"].to_numpy())

    kruskal_result = None
    if len(groups_for_kruskal) >= 2:
        stat, p_value = stats.kruskal(*groups_for_kruskal)
        kruskal_result = {"statistic": float(stat), "p_value": float(p_value)}

    return {"sector_results": sector_results, "kruskal_result": kruskal_result}
