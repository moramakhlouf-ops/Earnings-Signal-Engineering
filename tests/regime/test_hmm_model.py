import numpy as np
import pandas as pd
import pytest

from src.regime.features import FEATURE_COLUMNS
from src.regime.hmm_model import fit_hmm, standardize_features


def test_standardize_features_zscores_each_column():
    features = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=4),
        "vix_level": [10.0, 20.0, 30.0, 40.0],
        "term_spread": [1.0, 1.5, 1.0, 1.5],
        "credit_spread": [2.0, 2.2, 2.4, 2.6],
        "inflation_yoy": [0.0, 0.1, 0.2, 0.3],
        "gdp_growth": [1.0, 1.0, 2.0, 2.0],
    })

    X, mean, std = standardize_features(features)

    assert X.shape == (4, len(FEATURE_COLUMNS))
    np.testing.assert_allclose(mean[0], 25.0)
    np.testing.assert_allclose(X[:, 0].mean(), 0.0, atol=1e-10)
    np.testing.assert_allclose(X[:, 0].std(), 1.0, atol=1e-10)


def test_standardize_features_raises_on_zero_variance_column():
    features = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=4),
        "vix_level": [10.0, 20.0, 30.0, 40.0],
        "term_spread": [1.0, 1.0, 1.0, 1.0],
        "credit_spread": [2.0, 2.2, 2.4, 2.6],
        "inflation_yoy": [0.0, 0.1, 0.2, 0.3],
        "gdp_growth": [1.0, 1.0, 1.0, 1.0],
    })

    with pytest.raises(ValueError, match="zero-variance"):
        standardize_features(features)


def test_fit_hmm_recovers_two_well_separated_clusters():
    rng = np.random.default_rng(42)
    n_per_state = 200
    state_a = rng.normal(loc=[5, 0, 0, 0, 0], scale=0.3, size=(n_per_state, 5))
    state_b = rng.normal(loc=[-5, 0, 0, 0, 0], scale=0.3, size=(n_per_state, 5))
    # Blocks (not interleaved) so the sequence has the kind of persistence a real regime has.
    X = np.vstack([state_a, state_b, state_a, state_b])

    model = fit_hmm(X, n_components=2, covariance_type="diag", n_iter=1000, random_state=42)

    # hmmlearn's own `.monitor_.converged` is true whenever `iter == n_iter` OR the
    # log-likelihood improvement dropped below tol — reaching the iteration cap counts
    # as "converged" by that property's own definition, so it can't distinguish a good
    # fit from one that merely ran out of budget. `iter < n_iter` is the real signal
    # that EM found an early, stable optimum instead of being cut off (verified: this
    # data set converges via tol at iter=8, far short of the 1000-iteration budget).
    assert model.monitor_.iter < 1000
    means_sorted = sorted(model.means_[:, 0])
    assert means_sorted[0] < -4.0
    assert means_sorted[1] > 4.0


def test_fit_hmm_raises_when_iteration_budget_is_exhausted():
    # n_iter=1 forces `iter == n_iter` on data with nothing to learn from — this is the
    # only reliable way to exercise the "exhausted budget" failure path (hmmlearn has no
    # separate "genuinely failed" state; verified this data/n_iter combination hits
    # iter=1 exactly, matching n_iter, before writing this test).
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 5))

    with pytest.raises(RuntimeError, match="exhausted"):
        fit_hmm(X, n_components=2, covariance_type="diag", n_iter=1, random_state=0)
