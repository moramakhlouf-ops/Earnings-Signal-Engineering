import numpy as np
import pandas as pd

from src.hypotheses.h5 import test_h5 as run_h5
from src.hypotheses.h5 import winsorize_surprise


def test_winsorize_surprise_clips_extreme_values_to_the_percentile_bounds():
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 1000.0, -1000.0])

    result = winsorize_surprise(values, lower_pct=0.1, upper_pct=0.9)

    expected_lower = np.quantile(values, 0.1)
    expected_upper = np.quantile(values, 0.9)
    assert result.min() >= expected_lower - 1e-9
    assert result.max() <= expected_upper + 1e-9
    assert result.max() < 1000.0  # the extreme outlier got clipped


def _fixture():
    # Verified by direct computation: return = slope * sue exactly (deterministic, no
    # noise). risk_off group has slope 0.02, risk_on group has slope 0.01 -- the
    # interaction coefficient (extra slope for risk_off relative to risk_on) should
    # recover exactly 0.02 - 0.01 = 0.01.
    rows = []
    for slope, risk_off in [(0.02, True), (0.01, False)]:
        for i in range(3):
            ticker = f"T{int(slope * 1000)}_{i}"
            for sue in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
                rows.append({
                    "ticker": ticker, "sue": sue, "risk_off": risk_off,
                    "net_return_pct": slope * sue,
                })
    return pd.DataFrame(rows)


def test_h5_recovers_the_hand_computed_slope_difference():
    pead_trades = _fixture()

    result = run_h5(pead_trades)

    assert abs(result["coef"] - 0.01) < 1e-9
