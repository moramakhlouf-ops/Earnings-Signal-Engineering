import pandas as pd

# Aliased on import: pytest's default collection picks up any `test_*`-named
# object in a test module, including one imported from elsewhere, and tries
# to run it as a test with fixtures for its parameters. Importing under a
# non-`test_`-prefixed alias avoids that false collection.
from src.hypotheses.h1 import test_h1 as run_h1


def test_h1_reports_significant_returns_for_clearly_positive_trades():
    trades = pd.DataFrame({"net_return_pct": [0.05, 0.04, 0.06, 0.03, 0.05] * 20})

    result = run_h1(trades, n_resamples=2000, random_state=42)

    assert result["mean"] > 0.03
    assert result["bootstrap_pvalue"] < 0.01
