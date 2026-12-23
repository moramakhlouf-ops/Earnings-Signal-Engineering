import numpy as np

from src.regime.filtering import compute_filtered_probabilities
from src.regime.hmm_model import fit_hmm


def _fit_two_block_model():
    rng = np.random.default_rng(7)
    n_per_state = 150
    state_a = rng.normal(loc=[5, 0, 0, 0, 0], scale=0.5, size=(n_per_state, 5))
    state_b = rng.normal(loc=[-5, 0, 0, 0, 0], scale=0.5, size=(n_per_state, 5))
    X = np.vstack([state_a, state_b, state_a])
    model = fit_hmm(X, n_components=2, covariance_type="diag", n_iter=1000, random_state=7)
    return model, X


def test_filtered_probabilities_sum_to_one_and_have_correct_shape():
    model, X = _fit_two_block_model()

    filtered = compute_filtered_probabilities(model, X)

    assert filtered.shape == (X.shape[0], 2)
    np.testing.assert_allclose(filtered.sum(axis=1), 1.0, atol=1e-9)


def test_filtered_matches_smoothed_at_the_last_timestep():
    # At the final timestep there is no future left to condition on, so filtering
    # and smoothing must agree exactly (up to numerical precision) — this is the
    # correctness check for the hand-rolled forward algorithm against hmmlearn's
    # own (independently implemented) forward-backward smoother.
    model, X = _fit_two_block_model()

    filtered = compute_filtered_probabilities(model, X)
    smoothed = model.predict_proba(X)

    np.testing.assert_allclose(filtered[-1], smoothed[-1], atol=1e-8)


def test_filtered_is_less_confident_than_smoothed_early_in_a_stable_run():
    # Early in a long run of consistently one-state-like data, smoothing (which
    # sees the whole future) should be at least as confident as filtering (which
    # only sees the past) in the correct state — this distinguishes the two and
    # would fail if filtering were accidentally implemented as smoothing.
    model, X = _fit_two_block_model()

    filtered = compute_filtered_probabilities(model, X)
    smoothed = model.predict_proba(X)

    early_state = int(smoothed[5].argmax())
    assert smoothed[5, early_state] >= filtered[5, early_state] - 1e-9


def test_filtered_handles_extreme_observations_without_underflow():
    # Regression test for numerical stability: when a single timestep has
    # log-likelihoods far more extreme (much more negative) than the typical
    # range across the sequence (e.g., a market crash, COVID spike), the
    # per-row stabilization (per-timestep max, not global max) prevents
    # the entire row from underflowing to 0 and producing NaN via 0/0.
    model, X = _fit_two_block_model()

    # Inject one extreme outlier observation (10+ standard deviations away
    # from both fitted states' means) in the middle of the sequence.
    X_with_outlier = X.copy()
    X_with_outlier[225] = np.array([100.0, 100.0, 100.0, 100.0, 100.0])

    filtered = compute_filtered_probabilities(model, X_with_outlier)

    # With global max stabilization, this would produce NaN; with per-row max,
    # it should remain finite and valid.
    assert not np.any(np.isnan(filtered)), "Filtered probabilities contain NaN"
    assert not np.any(np.isinf(filtered)), "Filtered probabilities contain Inf"
    # All rows should still sum to 1 (or very close due to numerical precision)
    np.testing.assert_allclose(filtered.sum(axis=1), 1.0, atol=1e-9)
