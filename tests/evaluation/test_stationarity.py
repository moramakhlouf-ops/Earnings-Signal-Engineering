import numpy as np
import pandas as pd

from src.evaluation.stationarity import run_stationarity_tests


def test_run_stationarity_tests_correctly_classifies_a_stationary_series():
    rng = np.random.default_rng(0)
    # White noise: stationary by construction (no trend, no unit root).
    features = pd.DataFrame({"stationary_series": rng.normal(0, 1, 300)})

    result = run_stationarity_tests(features, ["stationary_series"])

    row = result[result["series"] == "stationary_series"].iloc[0]
    # ADF rejects the unit-root null (stationary) at a low p-value.
    assert row["adf_pvalue"] < 0.05


def test_run_stationarity_tests_correctly_classifies_a_non_stationary_series():
    rng = np.random.default_rng(1)
    # Random walk: the canonical non-stationary series (unit root by construction).
    steps = rng.normal(0, 1, 300)
    features = pd.DataFrame({"random_walk": np.cumsum(steps)})

    result = run_stationarity_tests(features, ["random_walk"])

    row = result[result["series"] == "random_walk"].iloc[0]
    # ADF fails to reject the unit-root null (non-stationary) at a high p-value.
    assert row["adf_pvalue"] > 0.05


def test_run_stationarity_tests_drops_nan_before_testing():
    rng = np.random.default_rng(2)
    values = list(rng.normal(0, 1, 300))
    values[5] = np.nan
    features = pd.DataFrame({"series_with_gap": values})

    result = run_stationarity_tests(features, ["series_with_gap"])

    assert len(result) == 1  # ran without crashing on the NaN
