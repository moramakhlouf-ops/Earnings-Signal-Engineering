"""H6 -- Asymmetric Response to Misses: negative earnings surprises generate
significantly larger announcement-day price reactions than positive surprises.
"""
from __future__ import annotations

import pandas as pd

from src.hypotheses.bootstrap import bootstrap_difference_test


def test_h6(events: pd.DataFrame, n_resamples: int, random_state: int) -> dict:
    """events must carry surprise_direction (1.0 beat / -1.0 miss) and
    reaction_magnitude (e.g. |announcement_day_return_pct|). One-sided: mean reaction
    magnitude for misses > mean reaction magnitude for beats.
    """
    misses = events.loc[events["surprise_direction"] == -1.0, "reaction_magnitude"]
    beats = events.loc[events["surprise_direction"] == 1.0, "reaction_magnitude"]
    return bootstrap_difference_test(misses, beats, n_resamples, random_state)
