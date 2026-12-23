import pandas as pd

from src.evaluation.sector_analysis import analyze_sectors


def _fixture():
    rows = []
    for i in range(30):
        rows.append({"ticker": f"TECH{i % 5}", "gics_sector": "Information Technology", "net_return_pct": 0.05})
    for i in range(30):
        rows.append({"ticker": f"UTIL{i % 5}", "gics_sector": "Utilities", "net_return_pct": 0.001})
    return pd.DataFrame(rows)


def test_sector_analysis_finds_the_higher_return_sector_significant():
    trades = _fixture()

    result = analyze_sectors(trades, "gics_sector", min_trade_count=10, n_resamples=500, random_state=42)

    assert result["sector_results"]["Information Technology"]["inconclusive"] is False
    tech_p = result["sector_results"]["Information Technology"]["test_result"]["bootstrap_pvalue"]
    assert tech_p < 0.05


def test_sector_analysis_flags_a_sector_below_minimum_trade_count_as_inconclusive():
    trades = _fixture()

    result = analyze_sectors(trades, "gics_sector", min_trade_count=50, n_resamples=500, random_state=42)

    assert result["sector_results"]["Information Technology"]["inconclusive"] is True


def test_sector_analysis_runs_kruskal_wallis_across_sectors():
    trades = _fixture()

    result = analyze_sectors(trades, "gics_sector", min_trade_count=10, n_resamples=500, random_state=42)

    assert result["kruskal_result"] is not None
