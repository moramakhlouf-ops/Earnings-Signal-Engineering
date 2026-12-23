"""Fit the fixed 2-state Gaussian HMM on standardized macro features."""
from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM

from src.regime.features import FEATURE_COLUMNS


def standardize_features(features) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score FEATURE_COLUMNS. Returns (X_scaled, mean, std), both length-5 arrays."""
    X_raw = features[FEATURE_COLUMNS].to_numpy()
    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0)
    # Without this guard a constant column divides by zero, which numpy reports only
    # as a RuntimeWarning and propagates as inf/NaN into an opaque sklearn error
    # deep inside hmmlearn's EM. Fail loudly at the source instead.
    zero_variance = std == 0
    if zero_variance.any():
        bad_features = [FEATURE_COLUMNS[i] for i in np.where(zero_variance)[0]]
        raise ValueError(f"zero-variance feature(s), cannot standardize: {bad_features}")
    return (X_raw - mean) / std, mean, std


def fit_hmm(
    X: np.ndarray, n_components: int, covariance_type: str, n_iter: int, random_state: int
) -> GaussianHMM:
    """Fit a GaussianHMM on already-standardized features.

    Raises RuntimeError if EM exhausted the full n_iter budget without an earlier
    tol-based convergence. hmmlearn's own `monitor_.converged` property is true
    whenever `iter == n_iter` too (reaching the cap counts as "converged" by its own
    definition), so it cannot distinguish a good fit from one merely cut off at the
    budget — `monitor_.iter < n_iter` is the actual signal checked here.
    """
    model = GaussianHMM(
        n_components=n_components, covariance_type=covariance_type,
        n_iter=n_iter, random_state=random_state,
    )
    model.fit(X)
    if model.monitor_.iter >= n_iter:
        raise RuntimeError(
            f"GaussianHMM exhausted all {n_iter} iterations without early convergence "
            "(log-likelihood may not be stable) — increase n_iter in config/regime.yaml"
        )
    return model
