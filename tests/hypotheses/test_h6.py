import numpy as np
import pandas as pd

from src.hypotheses.h6 import test_h6 as run_h6


def test_h6_finds_misses_have_a_larger_reaction_than_beats():
    rng = np.random.default_rng(0)
    misses = pd.Series(rng.normal(0.08, 0.02, 300))  # bigger reaction
    beats = pd.Series(rng.normal(0.04, 0.02, 300))   # smaller reaction
    events = pd.concat([
        pd.DataFrame({"surprise_direction": -1.0, "reaction_magnitude": misses}),
        pd.DataFrame({"surprise_direction": 1.0, "reaction_magnitude": beats}),
    ], ignore_index=True)

    result = run_h6(events, n_resamples=2000, random_state=42)

    assert result["mean_diff"] > 0.03
    assert result["bootstrap_pvalue"] < 0.01
