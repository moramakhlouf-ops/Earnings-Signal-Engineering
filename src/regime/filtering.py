"""Compute filtered (causal) posterior state probabilities via the scaled forward algorithm.

hmmlearn's own predict_proba()/score_samples() return SMOOTHED posteriors (computed via
forward-backward over the ENTIRE sequence), which would leak future macro information
into a past date's regime tag. This module implements the forward pass only, so each
date's probability uses solely observations up to and including that date — the standard
"filtering" distribution in HMM terminology, computed with the numerically-stable scaled
forward recursion (Rabiner, 1989).
"""
from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM


def compute_filtered_probabilities(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """Return an (n_samples, n_states) array of filtered posteriors P(state_t | x_1..x_t)."""
    # PRIVATE API: `_compute_log_likelihood` is hmmlearn internal (pinned to
    # hmmlearn==0.3.3 in requirements). It is the only way to get per-timestep
    # emission log-likelihoods without triggering the smoothed forward-backward pass.
    # A hmmlearn version bump must re-verify this method's name and return shape.
    log_frameprob = model._compute_log_likelihood(X)
    # Use per-timestep max (not global) to prevent underflow on extreme observations:
    # with a per-row max, the best-fitting state at any given timestep is shifted to 0,
    # so that row can never fully underflow to all-zero. This matters for tail events
    # (market crashes, COVID spikes, etc.) common in real macro data.
    raw_like = np.exp(log_frameprob - log_frameprob.max(axis=1, keepdims=True))

    n_samples, n_states = X.shape[0], model.n_components
    alpha = np.zeros((n_samples, n_states))

    a = model.startprob_ * raw_like[0]
    alpha[0] = a / a.sum()
    for t in range(1, n_samples):
        a = (alpha[t - 1] @ model.transmat_) * raw_like[t]
        alpha[t] = a / a.sum()
    return alpha
