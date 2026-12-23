import numpy as np
from hmmlearn.hmm import GaussianHMM

from src.regime.labeling import identify_favorable_state


def test_identify_favorable_state_picks_the_lower_vix_mean():
    model = GaussianHMM(n_components=2)
    model.means_ = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0],
    ])

    assert identify_favorable_state(model, favorable_feature="vix_level") == 1


def test_identify_favorable_state_uses_the_named_feature_column():
    model = GaussianHMM(n_components=2)
    # vix_level says state 0 is favorable, but term_spread (index 1) says state 1 is
    model.means_ = np.array([
        [-1.0, 5.0, 0.0, 0.0, 0.0],
        [1.0, -5.0, 0.0, 0.0, 0.0],
    ])

    assert identify_favorable_state(model, favorable_feature="term_spread") == 1
