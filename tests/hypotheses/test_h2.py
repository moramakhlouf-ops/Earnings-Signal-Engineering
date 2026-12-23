import pandas as pd

from src.hypotheses.h2 import test_h2 as run_h2


def test_h2_finds_t0_beating_pead_when_t0_returns_are_higher():
    t0_trades = pd.DataFrame({"net_return_pct": [0.05, 0.04, 0.06, 0.055, 0.045] * 20})
    pead_trades = pd.DataFrame({"net_return_pct": [0.01, 0.02, 0.005, 0.015, 0.01] * 20})

    result = run_h2(t0_trades, pead_trades, n_resamples=2000, random_state=42)

    assert result["mean_diff"] > 0.03
    assert result["bootstrap_pvalue"] < 0.01
