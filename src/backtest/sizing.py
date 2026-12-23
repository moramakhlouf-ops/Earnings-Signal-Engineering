"""Confidence-weighted position sizing, capped at a fixed % of capital. See design
spec's "Position sizing" decision: linear scaling to the cap, no minimum threshold, so
every event remains a trade (maximizing statistical power for later hypoproject tests)
while a near-coinflip prediction still gets a near-zero position.
"""
from __future__ import annotations


def compute_position_size(predicted_proba: float, cap_pct: float) -> float:
    """confidence = |predicted_proba - 0.5| * 2, in [0, 1]. position_size = cap_pct * confidence."""
    confidence = abs(predicted_proba - 0.5) * 2
    return cap_pct * confidence
