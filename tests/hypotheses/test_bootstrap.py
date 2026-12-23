import numpy as np
import pandas as pd

from src.hypotheses.bootstrap import bootstrap_difference_test, bootstrap_mean_test


def test_bootstrap_mean_test_finds_a_clearly_positive_mean_significant():
    rng = np.random.default_rng(0)
    values = pd.Series(rng.normal(0.05, 0.01, 500))

    result = bootstrap_mean_test(values, n_resamples=2000, random_state=42)

    assert result["mean"] > 0.04
    assert result["bootstrap_pvalue"] < 0.01
    assert result["ttest_pvalue"] < 0.01
    assert result["ci_low"] > 0


def test_bootstrap_mean_test_does_not_flag_a_zero_centered_series_as_significant():
    rng = np.random.default_rng(1)
    values = pd.Series(rng.normal(0.0, 1.0, 500))

    result = bootstrap_mean_test(values, n_resamples=2000, random_state=42)

    assert result["bootstrap_pvalue"] > 0.05


def test_bootstrap_difference_test_finds_a_and_b_significantly_different():
    rng = np.random.default_rng(2)
    values_a = pd.Series(rng.normal(0.05, 0.02, 300))
    values_b = pd.Series(rng.normal(0.01, 0.02, 300))

    result = bootstrap_difference_test(values_a, values_b, n_resamples=2000, random_state=42)

    assert result["mean_diff"] > 0.03
    assert result["bootstrap_pvalue"] < 0.01
