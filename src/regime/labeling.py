"""Identify which fitted HMM state is 'favorable', from the model's own fitted
parameters alone — never from realized trade returns."""
from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM

from src.regime.features import FEATURE_COLUMNS


def identify_favorable_state(model: GaussianHMM, favorable_feature: str) -> int:
    """Return the index of the state with the LOWER fitted mean on `favorable_feature`
    (compared in standardized units, since the model was fit on standardized data)."""
    col_idx = FEATURE_COLUMNS.index(favorable_feature)
    return int(np.argmin(model.means_[:, col_idx]))
