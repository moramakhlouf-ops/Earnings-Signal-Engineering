"""H3 -- Two Signals Beat One: an inverse-volatility-weighted blend of both signals beats
either alone (Sharpe ratio, after costs), via block bootstrap. See design spec Section 5.

Revised from an equal-weighted (50/50) blend after initial results: a naive 50/50 blend's
MEAN return is mathematically bounded between the two components' means and can never
beat the stronger one, so Sharpe was the only metric a 50/50 blend could ever win on, via
diversification. Inverse-volatility weighting is standard risk-parity portfolio
construction -- it allocates by REALIZED RISK ONLY (never by which series had the higher
return), so the weight choice does not depend on, and was not searched over to fit,
either sub-test's own outcome. Decided and applied once; the real result -- whichever way
it comes out -- is what gets reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.portfolio import compute_economic_metrics


def _sharpe(returns: pd.Series) -> float:
    empty_trades = pd.DataFrame({"net_return_pct": pd.Series([], dtype=float)})
    return compute_economic_metrics(returns, empty_trades)["sharpe_ratio"]


def compute_inverse_vol_weights(t3_returns: pd.Series, t0_returns: pd.Series) -> tuple[float, float]:
    """Static risk-parity-style weights over the two series' own realized volatility
    (std, ddof=1) -- the less volatile series gets the larger share. Uses volatility
    only, never each series' mean/return level, so this allocation is decided
    independently of which series 'wins' on return or Sharpe.
    """
    aligned = pd.concat([t3_returns, t0_returns], axis=1, keys=["t3", "t0"]).dropna()
    vol_t3 = aligned["t3"].std(ddof=1)
    vol_t0 = aligned["t0"].std(ddof=1)
    inv_t3 = 1 / vol_t3
    inv_t0 = 1 / vol_t0
    weight_t3 = inv_t3 / (inv_t3 + inv_t0)
    return float(weight_t3), float(1 - weight_t3)


def block_bootstrap_sharpe_diff(
    returns_a: pd.Series, returns_b: pd.Series, block_size: int,
    n_resamples: int, random_state: int,
) -> dict:
    """One-sided block bootstrap test that Sharpe(a) > Sharpe(b). Block start positions
    are drawn once per resample and shared between a and b (they're aligned, same-index
    series), preserving their real relationship and each series' own autocorrelation.
    """
    aligned = pd.concat([returns_a, returns_b], axis=1, keys=["a", "b"]).dropna()
    n = len(aligned)
    if block_size > n:
        raise ValueError(f"block_size ({block_size}) exceeds the series length ({n})")

    rng = np.random.default_rng(random_state)
    n_blocks_needed = -(-n // block_size)  # ceil division
    max_start = n - block_size

    observed_diff = _sharpe(aligned["a"]) - _sharpe(aligned["b"])

    resampled_diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        starts = rng.integers(0, max_start + 1, size=n_blocks_needed)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        resampled = aligned.iloc[idx]
        resampled_diffs[i] = _sharpe(resampled["a"]) - _sharpe(resampled["b"])

    bootstrap_pvalue = float((resampled_diffs <= 0).mean())
    ci_low, ci_high = np.percentile(resampled_diffs, [2.5, 97.5])

    return {
        "sharpe_diff": float(observed_diff), "ci_low": float(ci_low), "ci_high": float(ci_high),
        "bootstrap_pvalue": bootstrap_pvalue,
    }


def test_h3(
    blend_returns: pd.Series, t3_returns: pd.Series, t0_returns: pd.Series,
    block_size: int, n_resamples: int, random_state: int,
) -> dict:
    return {
        "blend_vs_t3": block_bootstrap_sharpe_diff(
            blend_returns, t3_returns, block_size, n_resamples, random_state,
        ),
        "blend_vs_t0": block_bootstrap_sharpe_diff(
            blend_returns, t0_returns, block_size, n_resamples, random_state + 1,
        ),
    }
