import numpy as np
import pandas as pd
import pytest

from src.hypotheses.h3 import block_bootstrap_sharpe_diff, compute_inverse_vol_weights
from src.hypotheses.h3 import test_h3 as run_h3


def _dates(n):
    return pd.DatetimeIndex(pd.bdate_range("2018-01-02", periods=n))


def test_block_bootstrap_sharpe_diff_finds_a_clearly_better_series_significant():
    rng = np.random.default_rng(0)
    n = 252
    dates = _dates(n)
    returns_a = pd.Series(rng.normal(0.002, 0.01, n), index=dates)
    returns_b = pd.Series(rng.normal(0.0000, 0.01, n), index=dates)

    result = block_bootstrap_sharpe_diff(
        returns_a, returns_b, block_size=21, n_resamples=500, random_state=42,
    )

    assert result["sharpe_diff"] > 0
    assert result["bootstrap_pvalue"] < 0.05


def test_block_bootstrap_sharpe_diff_does_not_flag_similar_series_as_significant():
    rng = np.random.default_rng(1)
    n = 252
    dates = _dates(n)
    returns_a = pd.Series(rng.normal(0.001, 0.01, n), index=dates)
    returns_b = pd.Series(rng.normal(0.001, 0.01, n), index=dates)

    result = block_bootstrap_sharpe_diff(
        returns_a, returns_b, block_size=21, n_resamples=500, random_state=42,
    )

    assert result["bootstrap_pvalue"] > 0.05


def test_block_bootstrap_sharpe_diff_raises_a_clear_error_when_block_size_exceeds_series_length():
    returns_a = pd.Series([0.01] * 10, index=_dates(10))
    returns_b = pd.Series([0.01] * 10, index=_dates(10))

    with pytest.raises(ValueError, match="block_size"):
        block_bootstrap_sharpe_diff(returns_a, returns_b, block_size=21, n_resamples=10, random_state=42)


def test_compute_inverse_vol_weights_matches_hand_computed_values():
    # t0's values are exactly 2x t3's, elementwise -> std(t0) = 2*std(t3) exactly (std
    # scales linearly with a scalar multiplier). inv_t3 = 1/std_t3, inv_t0 = 1/(2*std_t3)
    # = inv_t3/2. weight_t3 = inv_t3 / (inv_t3 + inv_t3/2) = 1 / 1.5 = 2/3; weight_t0 = 1/3.
    dates = pd.DatetimeIndex(pd.bdate_range("2018-01-02", periods=4))
    t3_returns = pd.Series([0.01, -0.01, 0.02, -0.02], index=dates)
    t0_returns = pd.Series([0.02, -0.02, 0.04, -0.04], index=dates)

    weight_t3, weight_t0 = compute_inverse_vol_weights(t3_returns, t0_returns)

    assert abs(weight_t3 - 2 / 3) < 1e-9
    assert abs(weight_t0 - 1 / 3) < 1e-9
    assert abs(weight_t3 + weight_t0 - 1.0) < 1e-9


def test_compute_inverse_vol_weights_favors_the_less_volatile_series():
    rng = np.random.default_rng(0)
    dates = pd.DatetimeIndex(pd.bdate_range("2018-01-02", periods=500))
    t3_returns = pd.Series(rng.normal(0, 0.01, 500), index=dates)  # less volatile
    t0_returns = pd.Series(rng.normal(0, 0.02, 500), index=dates)  # more volatile

    weight_t3, weight_t0 = compute_inverse_vol_weights(t3_returns, t0_returns)

    assert weight_t3 > weight_t0


def test_h3_runs_both_comparisons():
    rng = np.random.default_rng(2)
    n = 252
    dates = _dates(n)
    blend = pd.Series(rng.normal(0.002, 0.01, n), index=dates)
    t3 = pd.Series(rng.normal(0.0005, 0.01, n), index=dates)
    t0 = pd.Series(rng.normal(0.0005, 0.01, n), index=dates)

    result = run_h3(blend, t3, t0, block_size=21, n_resamples=500, random_state=42)

    assert "blend_vs_t3" in result
    assert "blend_vs_t0" in result
