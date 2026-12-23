"""Shared bootstrap significance-testing utilities, reused across H1, H2, H6 and the sector analysis. See
design spec Section 2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_mean_test(values: pd.Series, n_resamples: int, random_state: int) -> dict:
    """One-sided bootstrap test that mean(values) > 0, plus a one-sample t-test as a
    robustness cross-check (not a second hypoproject test -- see design spec decisions).
    """
    rng = np.random.default_rng(random_state)
    arr = values.to_numpy()
    n = len(arr)
    observed_mean = arr.mean()

    resampled_means = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = rng.choice(arr, size=n, replace=True)
        resampled_means[i] = sample.mean()

    bootstrap_pvalue = float((resampled_means <= 0).mean())
    ci_low, ci_high = np.percentile(resampled_means, [2.5, 97.5])
    ttest_pvalue = stats.ttest_1samp(arr, 0, alternative="greater").pvalue

    return {
        "mean": float(observed_mean), "ci_low": float(ci_low), "ci_high": float(ci_high),
        "bootstrap_pvalue": bootstrap_pvalue, "ttest_pvalue": float(ttest_pvalue),
    }


def bootstrap_difference_test(
    values_a: pd.Series, values_b: pd.Series, n_resamples: int, random_state: int,
) -> dict:
    """One-sided bootstrap test that mean(values_a) > mean(values_b), independently
    resampling both series.
    """
    rng = np.random.default_rng(random_state)
    arr_a, arr_b = values_a.to_numpy(), values_b.to_numpy()
    n_a, n_b = len(arr_a), len(arr_b)
    observed_diff = arr_a.mean() - arr_b.mean()

    resampled_diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        sample_a = rng.choice(arr_a, size=n_a, replace=True)
        sample_b = rng.choice(arr_b, size=n_b, replace=True)
        resampled_diffs[i] = sample_a.mean() - sample_b.mean()

    bootstrap_pvalue = float((resampled_diffs <= 0).mean())
    ci_low, ci_high = np.percentile(resampled_diffs, [2.5, 97.5])
    ttest_pvalue = stats.ttest_ind(arr_a, arr_b, alternative="greater", equal_var=False).pvalue

    return {
        "mean_diff": float(observed_diff), "ci_low": float(ci_low), "ci_high": float(ci_high),
        "bootstrap_pvalue": bootstrap_pvalue, "ttest_pvalue": float(ttest_pvalue),
    }
